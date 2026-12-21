"""Scalar targets, chain-rule projections and bounded query execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from jax.typing import ArrayLike
from numpy.typing import NDArray
import jax
import jax.numpy as jnp
import numpy as np

from nudge.sensitivity import derivatives
from nudge.sensitivity.implicit_derivatives import (
    mixed_path_derivative,
    project_path,
    second_directional,
    taylor_coefficient,
)
from nudge.sensitivity.inputs import INPUT_NAMES, complete_inputs
from nudge.sensitivity.snapshot import FittedSnapshot
from nudge.validation import real_scalar

if TYPE_CHECKING:
    from nudge.sensitivity.baseline import FittedBaseline


ScalarTargetFunction = Callable[[Mapping[str, jax.Array]], ArrayLike]
"""Scalar callback of one mapping: state blocks beta, u, theta, b and every input."""

STATE_BLOCKS: tuple[str, ...] = ("beta", "u", "theta", "b")
TARGET_KEYS: tuple[str, ...] = STATE_BLOCKS + INPUT_NAMES


def _input_matrix(like: jax.Array, directions: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    """Complete (K,N) direction rows for every registered input, zero when omitted."""
    return complete_inputs(directions, like)


def project_mode_first(snapshot: FittedSnapshot, coordinates: jax.Array) -> jax.Array:
    """Project fitted-coordinate columns into first derivatives of Lambda(theta)u."""
    p, q = snapshot.design.p, snapshot.design.q
    state = snapshot.state
    return jax.vmap(lambda du, dt: jax.jvp(
        snapshot.ops.apply_lambda, (state.theta, state.u), (dt, du),
    )[1])(coordinates[p:p + q].T, coordinates[p + q:].T).T


def prepare_first_response(baseline: FittedBaseline) -> Callable[..., tuple[jax.Array, jax.Array | None]]:
    """Compile complete first responses once per fitted owner and input shape."""
    def evaluate(
        *,
        include_b: bool = True,
        indices: jax.Array | None = None,
        index_input: str = "weights",
        directions: Mapping[str, jax.Array] | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        coordinates = derivatives.first_state_derivatives(
            baseline, indices, index_input=index_input, directions=directions,
        )
        b = project_mode_first(baseline.snapshot, coordinates) if include_b else None
        return coordinates, b
    return jax.jit(evaluate, static_argnames=("include_b", "index_input"))


def project_mode_mixed(
    snapshot: FittedSnapshot,
    left: jax.Array,
    right: jax.Array,
    mixed: jax.Array,
) -> jax.Array:
    """Project mixed coordinates with both covariance/mode cross terms."""
    p, q = snapshot.design.p, snapshot.design.q
    state = snapshot.state
    return jax.vmap(lambda s, t, st: mixed_path_derivative(
        snapshot.ops.apply_lambda, (state.theta, state.u),
        (s[p + q:], s[p:p + q]), (t[p + q:], t[p:p + q]),
        (st[p + q:], st[p:p + q]),
    ))(left.T, right.T, mixed.T).T


def prepare_second_response(baseline: FittedBaseline) -> Callable[..., tuple[
    tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array],
]]:
    """Compile paired state solves and mode projections within one fitted owner."""
    snapshot = baseline.snapshot
    first_response = baseline._first_order_response

    def evaluate(
        inputs: dict[str, jax.Array],
        other_inputs: dict[str, jax.Array] | None,
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        supplied = inputs or other_inputs
        assert supplied
        count = next(iter(supplied.values())).shape[0]
        zeros = jnp.zeros((count, snapshot.design.n_obs), dtype=jnp.float64)
        zero_response = (jnp.zeros((snapshot.point[0].size, count)),
                         jnp.zeros((snapshot.design.q, count)))

        def first(directions: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            if not directions:
                return zero_response
            coordinates, b = first_response(directions=directions)
            assert b is not None
            return coordinates, b

        left = first(inputs)
        right = left if other_inputs is None else first(other_inputs)
        if inputs and (other_inputs is None or other_inputs):
            other = inputs if other_inputs is None else other_inputs
            mixed = baseline.solve(-derivatives.mixed_equation_rhs(
                baseline, left[0], right[0],
                _input_matrix(zeros, inputs), _input_matrix(zeros, other),
            ))
            second = mixed, project_mode_mixed(snapshot, left[0], right[0], mixed)
        else:
            second = zero_response
        return left, right, second

    return jax.jit(evaluate)


def callback_arguments(
    snapshot: FittedSnapshot,
    beta: jax.Array,
    u: jax.Array,
    theta: jax.Array,
    inputs: Mapping[str, jax.Array],
) -> dict[str, jax.Array]:
    """Construct the target mapping: state blocks, model-scale modes and every input."""
    return {"beta": beta, "u": u, "theta": theta,
            "b": snapshot.ops.apply_lambda(theta, u), **inputs}


def prepare_series_projection(
    snapshot: FittedSnapshot,
    function: ScalarTargetFunction | None = None,
) -> Callable[..., jax.Array]:
    """Compile mode and optional target derivatives along a state path."""
    point = snapshot.point
    p, q = snapshot.design.p, snapshot.design.q
    def evaluate(
        coordinates: jax.Array,
        directions: dict[str, jax.Array],
        *,
        include_b: bool,
    ) -> jax.Array:
        coefficients = jnp.stack([taylor_coefficient(value, k)
                                  for k, value in enumerate(coordinates, 1)])

        def outputs(Psi: jax.Array, inputs: dict[str, jax.Array]) -> jax.Array:
            values = callback_arguments(snapshot, Psi[:p], Psi[p:p + q], Psi[p + q:], inputs)
            b = values["b"]
            if function is None:
                return b
            h = real_scalar(function(values))
            return jnp.concatenate((b, h[None])) if include_b else h

        return project_path(outputs, point, coefficients, directions)
    return jax.jit(evaluate, static_argnames=("include_b",))


def project_derivative_series(
    baseline: FittedBaseline,
    coordinates: jax.Array,
    directions: Mapping[str, jax.Array | NDArray[np.float64]],
    *,
    target: PreparedTarget | None = None,
    include_b: bool = True,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Project b=Lambda(theta)u and an optional scalar through every order."""
    b: jax.Array | None
    h: jax.Array | None
    values: jax.Array | None
    if not any(bool(np.any(value)) for value in directions.values()):
        order = coordinates.shape[0]
        return (jnp.zeros((order, baseline.snapshot.design.q), dtype=jnp.float64) if include_b else None,
                None if target is None else jnp.zeros(order, dtype=jnp.float64))
    complete = complete_inputs({name: jnp.asarray(value, dtype=jnp.float64)
                                for name, value in directions.items()},
                               baseline.snapshot.design.offset)
    query = baseline._mode_series if target is None else target._series
    values = query(coordinates, complete, include_b=include_b)
    if target is None:
        b, h = values, None
    elif include_b:
        b, h = values[:, :baseline.snapshot.design.q], values[:, baseline.snapshot.design.q]
    else:
        b, h = None, values
    for name, values in (("model-scale modes", b), ("target", h)):
        if values is None:
            continue
        finite = jnp.isfinite(values)
        by_order = jnp.all(finite, axis=tuple(range(1, finite.ndim)))
        failed = np.flatnonzero(~np.asarray(by_order))
        if failed.size:
            raise ValueError(f"Non-finite {name} directional derivative at order {failed[0] + 1}.")
    return b, h


@dataclass(frozen=True, eq=False)
class PreparedTarget:
    """Retain a checked scalar value and its fitted baseline for projections."""

    baseline: FittedBaseline
    function: ScalarTargetFunction
    value: float

    @cached_property
    def gradients(self) -> tuple[jax.Array, dict[str, jax.Array]]:
        """(h_Psi, {input name: direct input gradient})."""
        # First access may occur during another trace; retain concrete arrays.
        with jax.ensure_compile_time_eval():
            gradients = jax.grad(self.evaluate, argnums=(0, 1))(*self.baseline.snapshot.point)
            finite = jnp.stack([jnp.all(jnp.isfinite(value))
                                for value in jax.tree_util.tree_leaves(gradients)])
            if not bool(jnp.all(finite)):
                raise ValueError("Target gradients must be finite.")
            return gradients

    @cached_property
    def adjoint(self) -> jax.Array:
        # Keep the cached solve concrete even if first requested during a trace.
        with jax.ensure_compile_time_eval():
            return self.baseline.solve_transpose(self.gradients[0])

    @cached_property
    def _series(self) -> Callable[..., jax.Array]:
        return prepare_series_projection(self.baseline.snapshot, self.function)

    @cached_property
    def _curvature(self) -> Callable[..., jax.Array]:
        """Compile scalar mixed derivatives once, using the retained adjoint.

        Call with (left, right, left_inputs, right_inputs): state columns and
        complete (K,N) input direction mappings.
        """
        baseline, adjoint = self.baseline, self.adjoint

        def contracted_output(Psi: jax.Array, inputs: dict[str, jax.Array]) -> jax.Array:
            return self.evaluate(Psi, inputs) - adjoint @ baseline.equations(Psi, inputs)

        def curvature(
            left: jax.Array,
            right: jax.Array,
            left_inputs: dict[str, jax.Array],
            right_inputs: dict[str, jax.Array],
        ) -> jax.Array:
            return jax.vmap(lambda s, t: second_directional(
                contracted_output, baseline.snapshot.point, s, t,
            ))((left.T, left_inputs), (right.T, right_inputs))

        return jax.jit(curvature)

    @cached_property
    def _batch_curvature(self) -> Callable[..., tuple[jax.Array, jax.Array]]:
        """Retain complete scalar batches; absent components skip their partials."""
        baseline = self.baseline

        def evaluate(directions: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            first, _ = baseline._first_order_response(include_b=False, directions=directions)
            complete = _input_matrix(next(iter(directions.values())), directions)
            return self.project_first(first, complete), self._curvature(first, first, complete, complete)

        return jax.jit(evaluate)

    def evaluate(self, Psi: jax.Array, inputs: Mapping[str, jax.Array]) -> jax.Array:
        snapshot = self.baseline.snapshot
        p, q = snapshot.design.p, snapshot.design.q
        return real_scalar(self.function(callback_arguments(
            snapshot, Psi[:p], Psi[p:p + q], Psi[p + q:], inputs,
        )))

    def input_gradient(self, *, input: str = "weights") -> jax.Array:
        """Apply h_x - G_x.T lambda without constructing casewise state columns."""
        return self.gradients[1][input] - self.baseline._input_transpose(self.adjoint, input=input)

    def _direct(self, directions: Mapping[str, jax.Array]) -> jax.Array:
        direct = self.gradients[1]
        total = None
        for name, value in directions.items():
            term = value @ direct[name]
            total = term if total is None else total + term
        assert total is not None
        return total

    def project_first(
        self,
        response: jax.Array,
        directions: Mapping[str, jax.Array],
    ) -> jax.Array:
        """Total first derivative from state columns and (K,N) input directions."""
        return self.gradients[0] @ response + self._direct(directions)

    def project_input(
        self,
        partial: jax.Array,
        directions: Mapping[str, jax.Array],
    ) -> jax.Array:
        """Contract input actions with the adjoint, including direct dependence."""
        return -self.adjoint @ partial + self._direct(directions)


Components = Mapping[str, "NDArray[np.float64] | None"]


def _rows(components: Components, start: int, stop: int, count: int, n: int) -> dict[str, NDArray[np.float64]]:
    """Complete (count,N) rows of every registered input for one block."""
    zero = np.zeros((count, n), dtype=np.float64)
    return {name: zero if components.get(name) is None else
            np.asarray(components[name])[start:stop]  # type: ignore[index]
            for name in INPUT_NAMES}


def target_curvature_matrix(
    target: PreparedTarget,
    components: Components,
) -> NDArray[np.float64]:
    """Compute each first response once, then evaluate bounded upper-triangle pairs.

    ``components`` maps input names to (K,N) direction rows; omitted inputs are zero.
    """
    baseline = target.baseline
    supplied = [value for value in components.values() if value is not None]
    assert supplied
    k, n = supplied[0].shape
    if not any(np.any(value) for value in supplied):
        return np.zeros((k, k), dtype=np.float64)
    curvature = target._curvature
    matrix = np.zeros((k, k), dtype=np.float64)
    size = baseline.snapshot.settings.second_order_batch_size
    responses = np.empty((k, baseline.snapshot.point[0].size), dtype=np.float64)
    for start in range(0, k, size):
        stop = min(start + size, k)
        block = derivatives.first_response_batch(baseline, components, start, stop)
        responses[start:stop] = np.asarray(block).T

    for i in range(k):
        row = _rows(components, i, i + 1, 1, n)
        if not any(np.any(value) for value in row.values()):
            continue
        for start in range(i, k, size):
            stop = min(start + size, k)
            count = stop - start
            other = _rows(components, start, stop, count, n)
            if not any(np.any(value) for value in other.values()):
                continue
            values = curvature(
                np.broadcast_to(responses[i], (count, responses.shape[1])).T,
                responses[start:stop].T,
                {name: np.broadcast_to(value, (count, n)) for name, value in row.items()},
                other,
            )
            matrix[i, start:stop] = matrix[start:stop, i] = values

    return matrix


def target_case_response(
    target: PreparedTarget,
    indices: NDArray[np.int32] | None,
    *,
    input: str = "weights",
) -> jax.Array:
    if indices is None:
        return target.input_gradient(input=input)
    baseline = target.baseline
    selected, inverse = np.unique(indices, return_inverse=True)
    if len(selected) == baseline.snapshot.design.n_obs:
        values = target.input_gradient(input=input)
    else:
        batches = []
        direct = target.gradients[1][input]
        for start, stop, inputs in derivatives.input_batches(baseline, indices=selected, input=input):
            partial = baseline._input_partials(**inputs)
            batches.append(-target.adjoint @ partial + direct[selected[start:stop]])
        values = jnp.concatenate(batches) if batches else jnp.empty(0, dtype=jnp.float64)
    return values if np.array_equal(indices, selected) else values[inverse]


def _direction_input_partials(
    baseline: FittedBaseline,
    directions: Mapping[str, NDArray[np.float64]],
) -> tuple[jax.Array | None, dict[str, jax.Array]]:
    """Assemble input actions for one direction; None denotes an all-zero input path."""
    n = baseline.snapshot.design.n_obs
    complete = {name: jnp.asarray(directions[name][None, :]) if name in directions
                else jnp.zeros((1, n), dtype=jnp.float64) for name in INPUT_NAMES}
    active = {name: complete[name] for name in INPUT_NAMES
              if name in directions and np.any(directions[name])}
    if not active:
        return None, complete
    return baseline._input_partials(directions=active), complete


def target_direction_response(
    target: PreparedTarget,
    directions: Mapping[str, NDArray[np.float64]],
) -> jax.Array:
    partial, complete = _direction_input_partials(target.baseline, directions)
    if partial is None:
        return jnp.asarray(0., dtype=jnp.float64)
    return target.project_input(partial, complete)[0]


def target_mixed_response(
    target: PreparedTarget,
    directions: Mapping[str, NDArray[np.float64]],
    other: Mapping[str, NDArray[np.float64]],
    *,
    same: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    baseline = target.baseline

    left, d = _direction_input_partials(baseline, directions)
    right, e = (left, d) if same else _direction_input_partials(baseline, other)
    if left is None or right is None:
        zero = jnp.asarray(0., dtype=jnp.float64)
        first = zero if left is None else target.project_input(left, d)[0]
        other_first = first if same else (
            zero if right is None else target.project_input(right, e)[0]
        )
        return first, other_first, zero
    left = baseline.solve(-left)
    right = left if same else baseline.solve(-right)
    curvature = target._curvature
    first = target.project_first(left, d)[0]
    other_first = first if same else target.project_first(right, e)[0]
    second = curvature(left, right, d, e)[0]
    return first, other_first, second
