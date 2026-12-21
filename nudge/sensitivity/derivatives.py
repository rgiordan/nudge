"""Input partials, scalar adjoints and bounded first/mixed state derivatives."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING

from numpy.typing import ArrayLike, NDArray
import jax
import jax.numpy as jnp
import numpy as np

from nudge.sensitivity.implicit_derivatives import second_directional
from nudge.sensitivity.estimating_equations import inner_equations

if TYPE_CHECKING:
    from nudge.sensitivity.baseline import FittedBaseline


def _inner_weight_equation(
    baseline: FittedBaseline,
) -> tuple[Callable[[jax.Array], jax.Array], jax.Array]:
    """Return inner equations as a function of weights, with state and offsets fixed."""
    snapshot = baseline.snapshot
    state = snapshot.state

    def inner(raw: jax.Array) -> jax.Array:
        return inner_equations(state.theta, state.beta, state.u, raw, snapshot,
                               offset=snapshot.design.offset)

    return inner, snapshot.design.weights


def linearize_case_weights(
    baseline: FittedBaseline,
    indices: ArrayLike | None,
    *,
    directions: jax.Array | None = None,
) -> jax.Array:
    """Unique selected G_w columns; reuse retained outer partials without state arrays."""
    inner, weights = _inner_weight_equation(baseline)
    if directions is None:
        assert indices is not None
        indices = jnp.asarray(indices, dtype=jnp.int32)
        inner_partial = jax.jacfwd(
            lambda selected: inner(weights.at[indices].set(selected))
        )(weights[indices])
        outer_partial = baseline.outer.S_out_weights[:, indices]
    else:
        inner_partial = jax.vmap(lambda v: jax.jvp(inner, (weights,), (v,))[1])(directions).T
        outer_partial = baseline.outer.S_out_weights @ directions.T
    return jnp.concatenate((inner_partial, outer_partial), axis=0)


def linearize_inputs(baseline: FittedBaseline, name: str, directions: jax.Array) -> jax.Array:
    """G_x actions along rows of additive directions for one named input."""
    Psi, inputs = baseline.snapshot.point

    def equation(value: jax.Array) -> jax.Array:
        return baseline.equations(Psi, {**inputs, name: value})

    return jax.vmap(lambda d: jax.jvp(equation, (inputs[name],), (d,))[1])(directions).T


def linearize_offsets(baseline: FittedBaseline, directions: jax.Array) -> jax.Array:
    """G_o actions along rows of additive offset directions."""
    return linearize_inputs(baseline, "offsets", directions)


def transpose_inputs(
    baseline: FittedBaseline,
    equation_cotangent: jax.Array,
    *,
    input: str = "weights",
) -> jax.Array:
    """Apply G_x.T for one named input without constructing casewise state columns."""
    if input != "weights":
        Psi, inputs = baseline.snapshot.point
        _, pullback = jax.vjp(lambda value: baseline.equations(Psi, {**inputs, input: value}),
                              inputs[input])
        return pullback(equation_cotangent)[0]
    inner, weights = _inner_weight_equation(baseline)
    _, pullback = jax.vjp(inner, weights)
    size = baseline.inner_size
    return (pullback(equation_cotangent[:size])[0]
            + baseline.outer.S_out_weights.T @ equation_cotangent[size:])


def _basis(indices: jax.Array, n_obs: int) -> jax.Array:
    basis = jnp.zeros((len(indices), n_obs), dtype=jnp.float64)
    return basis.at[jnp.arange(len(indices)), indices].set(1.)


def input_partials(
    baseline: FittedBaseline,
    indices: jax.Array | NDArray[np.int32] | None = None,
    *,
    index_input: str = "weights",
    directions: Mapping[str, jax.Array] | None = None,
) -> jax.Array:
    """Return selected unit G_x columns for ``index_input``, or summed directional actions.

    ``directions`` maps input names to (K,N) additive direction rows; the
    actions of all supplied inputs are combined before any solve.
    """
    snapshot = baseline.snapshot
    if indices is not None:
        if index_input == "weights":
            directions = None
        else:
            directions = {index_input: _basis(jnp.asarray(indices), snapshot.design.n_obs)}
            indices = None
    directions = {} if directions is None else dict(directions)
    k = len(indices) if indices is not None else (
        next(iter(directions.values())).shape[0] if directions else 0)
    if k == 0:
        return jnp.zeros((snapshot.point[0].size, 0))
    partial = None
    if indices is not None or "weights" in directions:
        partial = linearize_case_weights(baseline, indices, directions=directions.get("weights"))
    for name, value in directions.items():
        if name == "weights":
            continue
        action = linearize_offsets(baseline, value) if name == "offsets" else linearize_inputs(baseline, name, value)
        partial = action if partial is None else partial + action
    assert partial is not None
    return partial


def first_state_derivatives(
    baseline: FittedBaseline,
    indices: jax.Array | NDArray[np.int32] | None = None,
    *,
    index_input: str = "weights",
    directions: Mapping[str, jax.Array] | None = None,
) -> jax.Array:
    """Solve G_Psi dPsi = -G_x dx, combining input partials before one solve."""
    partial = baseline._input_partials(indices, index_input=index_input, directions=directions)
    return baseline.solve(-partial) if partial.shape[1] else partial


def mixed_equation_rhs(
    baseline: FittedBaseline,
    left: jax.Array,
    right: jax.Array,
    left_inputs: Mapping[str, jax.Array],
    right_inputs: Mapping[str, jax.Array],
) -> jax.Array:
    """Shared second-directional fitted-equation term before any state solve.

    ``left_inputs`` and ``right_inputs`` hold (K,N) rows for every registered input.
    """
    point = baseline.snapshot.point
    return jax.vmap(lambda s, t: second_directional(
        baseline.equations, point, s, t,
    ))((left.T, dict(left_inputs)), (right.T, dict(right_inputs))).T


def input_batches(
    baseline: FittedBaseline,
    *,
    indices: NDArray[np.int32] | None = None,
    directions: NDArray[np.float64] | None = None,
    input: str = "weights",
) -> Iterator[tuple[int, int, dict[str, object]]]:
    """Slice validated inputs; numerical work stays inside the retained kernels."""
    values = indices if indices is not None else directions
    assert values is not None
    count = len(values)
    size = baseline.snapshot.settings.first_order_batch_size
    for start in range(0, count, size):
        stop = min(start + size, count)
        block = jnp.asarray(values[start:stop])
        if indices is not None:
            yield start, stop, {"indices": block, "index_input": input}
        else:
            yield start, stop, {"directions": {input: block}}


def _direction_slice(
    components: Mapping[str, NDArray[np.float64] | None],
    start: int,
    stop: int,
) -> dict[str, jax.Array]:
    """Omit inactive components before tracing a bounded direction block."""
    inputs = {}
    for name, value in components.items():
        if value is not None:
            block = value[start:stop]
            if np.any(block):
                inputs[name] = jnp.asarray(block)
    return inputs


def first_response_batch(
    baseline: FittedBaseline,
    components: Mapping[str, NDArray[np.float64] | None],
    start: int,
    stop: int,
) -> jax.Array:
    """Compute a bounded first state response without separate mode outputs."""
    inputs = _direction_slice(components, start, stop)
    if inputs:
        return baseline._first_order_response(include_b=False, directions=inputs)[0]
    snapshot = baseline.snapshot
    return jnp.zeros((snapshot.point[0].size, stop - start), dtype=jnp.float64)


def second_order_batch(
    baseline: FittedBaseline,
    components: Mapping[str, NDArray[np.float64] | None],
    other_components: Mapping[str, NDArray[np.float64] | None] | None,
    *,
    count: int,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Evaluate one paired batch through the retained coordinate/mode kernel.

    ``other_components=None`` repeats the primary direction.
    """
    inputs = _direction_slice(components, 0, count)
    other_inputs = None if other_components is None else _direction_slice(other_components, 0, count)
    if inputs or other_inputs:
        return baseline._second_order_response(inputs, other_inputs)
    snapshot = baseline.snapshot
    zero = (jnp.zeros((snapshot.point[0].size, count)),
            jnp.zeros((snapshot.design.q, count)))
    return zero, zero, zero
