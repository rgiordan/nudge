"""Validated array queries and result conversion at the public boundary."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from weakref import ref

from jax import Array
from numpy.typing import ArrayLike, NDArray
import jax.numpy as jnp
import numpy as np

from nudge.api.model import SensitivityModel
from nudge.api.changes import Change
from nudge.api.targets import Target
from nudge.api.validation import (
    _direction_array, _direction_arrays, require_case_weights, require_model_owner,
)
from nudge.sensitivity import derivatives
from nudge.sensitivity.baseline import FittedBaseline
from nudge.sensitivity.inputs import INPUT_NAMES
from nudge.validation import _validated_indices


@dataclass(frozen=True)
class CasewiseSensitivity:
    """Casewise derivatives with one row per requested observation."""

    indices: NDArray[np.int32]
    beta: NDArray[np.float64]
    u: NDArray[np.float64]
    theta: NDArray[np.float64]
    b: NDArray[np.float64]


@dataclass(frozen=True)
class DirectionalSensitivity:
    """Fitted-state derivatives with one row per supplied input direction."""

    beta: NDArray[np.float64]
    u: NDArray[np.float64]
    theta: NDArray[np.float64]
    b: NDArray[np.float64]


@dataclass(frozen=True)
class SecondOrderSensitivity:
    """Paired first derivatives and the mixed second derivative, one row per pair.

    When both other-direction inputs are omitted, ``other_first is first``.
    Their NumPy arrays are shared and writable; copy an array before modifying
    it independently.
    """

    first: DirectionalSensitivity
    other_first: DirectionalSensitivity
    second: DirectionalSensitivity


@dataclass(frozen=True)
class ScalarSensitivity:
    """Scalar baseline value and derivatives in raw observation-weight order."""

    value: float
    weight_gradient: NDArray[np.float64]


def _require_prepared(model: SensitivityModel) -> None:
    if not isinstance(model, SensitivityModel):
        raise TypeError("prepared must come from prepare_sensitivity_model(...).")


def _validate_changes(model: SensitivityModel, changes: Sequence[Change]) -> None:
    if not len(changes):
        raise ValueError("Supply at least one Change.")
    for change in changes:
        require_model_owner(model, change, Change)
    if any(delta != 0 for change in changes for _, delta in change._weights):
        require_case_weights(model.design)


Components = dict[str, "NDArray[np.float64] | None"]


def _direction_batches(
    components: Mapping[str, NDArray[np.float64] | None],
    *,
    count: int,
    batch_size: int,
    changes: Sequence[Change] | None = None,
) -> Iterator[tuple[int, int, Components]]:
    """Expand sparse changes only for the current batch; batches map input names to rows."""
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        batch: Components = {name: None if value is None else value[start:stop]
                             for name, value in components.items()}
        if changes is not None:
            packed = [change.directions() for change in changes[start:stop]]
            batch = {name: np.asarray([value[name] for value in packed]) for name in INPUT_NAMES}
        yield start, stop, batch


def _result_arrays(baseline: FittedBaseline, count: int) -> dict[str, NDArray[np.float64]]:
    return {name: np.empty((count, size), dtype=np.float64)
            for name, size in (("beta", baseline.snapshot.design.p), ("u", baseline.snapshot.design.q),
                               ("theta", baseline.snapshot.state.theta.size), ("b", baseline.snapshot.design.q))}


def _put_blocks(
    destination: Mapping[str, NDArray[np.float64]],
    coordinates: Array | NDArray[np.float64],
    b: Array | NDArray[np.float64],
    start: int,
    stop: int,
) -> None:
    p, q = destination["beta"].shape[1], destination["u"].shape[1]
    coordinate_rows = np.asarray(coordinates, dtype=np.float64).T
    modes = np.asarray(b, dtype=np.float64).T
    for name, value in (("beta", coordinate_rows[:, :p]), ("u", coordinate_rows[:, p:p + q]),
                        ("theta", coordinate_rows[:, p + q:]), ("b", modes)):
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite sensitivity result in {name}.")
        destination[name][start:stop] = value


def _first_order_arrays(
    baseline: FittedBaseline,
    *,
    indices: NDArray[np.int32] | None = None,
    directions: NDArray[np.float64] | None = None,
    input: str = "weights",
    changes: Sequence[Change] | None = None,
) -> dict[str, NDArray[np.float64]]:
    selected = indices
    if selected is not None:
        query_indices, inverse = np.unique(selected, return_inverse=True)
        count = len(query_indices)
    elif changes is not None:
        count = len(changes)
    else:
        assert directions is not None
        count = len(directions)
    arrays = _result_arrays(baseline, count)
    if directions is not None and not np.any(directions):
        for value in arrays.values():
            value.fill(0.)
        return arrays
    batches: Iterator[tuple[int, int, dict[str, object]]]
    if changes is None:
        batches = derivatives.input_batches(baseline,
            indices=None if selected is None else query_indices,
            directions=directions, input=input,
        )
    else:
        def change_batches() -> Iterator[tuple[int, int, dict[str, object]]]:
            for start, stop, batch in _direction_batches({}, count=count,
                    batch_size=baseline.snapshot.settings.first_order_batch_size, changes=changes):
                active = derivatives._direction_slice(batch, 0, stop - start)
                yield start, stop, ({"directions": active} if active else {})
        batches = change_batches()
    for start, stop, inputs in batches:
        if inputs:
            coordinates, b = baseline._first_order_response(**inputs)
            assert b is not None
            _put_blocks(arrays, coordinates, b, start, stop)
        else:
            for value in arrays.values():
                value[start:stop] = 0.
    if selected is not None and not np.array_equal(selected, query_indices):
        arrays = {name: value[inverse] for name, value in arrays.items()}
    return arrays


def compute_casewise_sensitivity(
    prepared: SensitivityModel,
    indices: ArrayLike | None = None,
) -> CasewiseSensitivity:
    """Return raw-weight derivatives; omitted indices select all fitted rows."""
    _require_prepared(prepared)
    selected = _validated_indices(np.arange(prepared.design.n_obs) if indices is None else indices,
                                  prepared.design.n_obs)
    if selected.size:
        require_case_weights(prepared.design)
    return CasewiseSensitivity(indices=selected.copy(), **_first_order_arrays(prepared._baseline, indices=selected))


def compute_directional_sensitivity(
    prepared: SensitivityModel,
    directions: ArrayLike | None = None,
    *,
    changes: Sequence[Change] | None = None,
) -> DirectionalSensitivity:
    """Return state derivatives for weight arrays or joint changes of any inputs."""
    _require_prepared(prepared)
    if changes is not None:
        if directions is not None:
            raise ValueError("Supply changes or directions, not both.")
        _validate_changes(prepared, changes)
        return DirectionalSensitivity(**_first_order_arrays(prepared._baseline, changes=changes))
    if directions is None:
        raise ValueError("Supply changes or directions.")
    directions = _direction_array(directions, n_observations=prepared.design.n_obs, name="directions")
    if np.any(directions):
        require_case_weights(prepared.design)
    return DirectionalSensitivity(**_first_order_arrays(prepared._baseline, directions=directions))


def _input_sensitivity(
    prepared: SensitivityModel,
    input: str,
    *,
    indices: ArrayLike | None = None,
    directions: ArrayLike | None = None,
) -> CasewiseSensitivity | DirectionalSensitivity:
    """Differentiate one named input; omitted selectors select all rows."""
    _require_prepared(prepared)
    if indices is not None and directions is not None:
        raise ValueError("Supply indices or directions, not both.")
    if indices is None and directions is None:
        indices = np.arange(prepared.design.n_obs)
    if indices is not None:
        selected = _validated_indices(indices, prepared.design.n_obs)
        arrays = _first_order_arrays(prepared._baseline, indices=selected, input=input)
        return CasewiseSensitivity(indices=selected.copy(), **arrays)
    assert directions is not None
    direction_array = _direction_array(directions, n_observations=prepared.design.n_obs, name="directions")
    return DirectionalSensitivity(**_first_order_arrays(prepared._baseline, directions=direction_array,
                                                        input=input))


def compute_offset_sensitivity(
    prepared: SensitivityModel,
    *,
    indices: ArrayLike | None = None,
    directions: ArrayLike | None = None,
) -> CasewiseSensitivity | DirectionalSensitivity:
    """Differentiate total additive offsets; omitted selectors select all rows."""
    return _input_sensitivity(prepared, "offsets", indices=indices, directions=directions)


def compute_response_sensitivity(
    prepared: SensitivityModel,
    *,
    indices: ArrayLike | None = None,
    directions: ArrayLike | None = None,
) -> CasewiseSensitivity | DirectionalSensitivity:
    """Differentiate model-frame responses (binomial: per success, trials fixed).

    Omitted selectors select all rows.
    """
    return _input_sensitivity(prepared, "responses", indices=indices, directions=directions)


def compute_scalar_sensitivity(
    prepared: SensitivityModel,
    target: Target,
) -> ScalarSensitivity:
    """Return a same-model target's value and all raw-weight derivatives."""
    _require_prepared(prepared)
    require_model_owner(prepared, target, Target)
    baseline = prepared._baseline
    require_case_weights(baseline.snapshot.design)
    target_derivatives = target._derivatives
    gradient = target_derivatives.input_gradient()
    result = np.array(gradient, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("Scalar weight derivatives must be finite.")
    return ScalarSensitivity(target_derivatives.value, result)


_PRIMARY = {"weights": "weight_directions", "offsets": "offset_directions",
            "responses": "response_directions"}
_OTHER = {name: f"other_{keyword}" for name, keyword in _PRIMARY.items()}


def compute_second_order_sensitivity(
    prepared: SensitivityModel,
    *,
    changes: Sequence[Change] | None = None,
    weight_directions: ArrayLike | None = None,
    offset_directions: ArrayLike | None = None,
    response_directions: ArrayLike | None = None,
    other_weight_directions: ArrayLike | None = None,
    other_offset_directions: ArrayLike | None = None,
    other_response_directions: ArrayLike | None = None,
) -> SecondOrderSensitivity:
    """Differentiate jointly in additive weight/offset/response directions.

    Supply model-owned changes in result-row order, or direction arrays with
    shape (k, n). Changes cannot be combined with primary direction arrays.
    Missing components are zero.
    If all other_* inputs are omitted, compute directional second derivatives.
    Otherwise pair corresponding rows; do not form all pair combinations.
    The `second` result contains the derivative, not half the Taylor correction.
    Safeguard and boundary activity is reported in prepared.diagnostics().
    """
    _require_prepared(prepared)
    primary = {"weights": weight_directions, "offsets": offset_directions,
               "responses": response_directions}
    other_supplied = {"weights": other_weight_directions, "offsets": other_offset_directions,
                      "responses": other_response_directions}
    has_primary = any(value is not None for value in primary.values())
    same = all(value is None for value in other_supplied.values())
    if changes is not None:
        if has_primary:
            raise ValueError("Supply changes or primary direction arrays, not both.")
        _validate_changes(prepared, changes)
    elif not has_primary:
        raise ValueError("Supply at least one primary weight, offset or response direction array.")
    n = int(prepared.design.n_obs)
    names = [_PRIMARY[name] for name in INPUT_NAMES] + [_OTHER[name] for name in INPUT_NAMES]
    values = [primary[name] for name in INPUT_NAMES] + [other_supplied[name] for name in INPUT_NAMES]
    components: Components
    other: Components | None
    if changes is None:
        arrays, shape = _direction_arrays(values, names, n_observations=n)
        k = shape[0]
        components = dict(zip(INPUT_NAMES, arrays[:len(INPUT_NAMES)], strict=True))
        other = None if same else dict(zip(INPUT_NAMES, arrays[len(INPUT_NAMES):], strict=True))
    else:
        k = len(changes)
        components = {}
        other = None
        if not same:
            other_arrays, shape = _direction_arrays(values[len(INPUT_NAMES):], names[len(INPUT_NAMES):],
                                                    n_observations=n)
            if shape[0] != k:
                raise ValueError("Other direction arrays must have one row per Change.")
            other = dict(zip(INPUT_NAMES, other_arrays, strict=True))
    weight_arrays = [components.get("weights"), None if other is None else other.get("weights")]
    if any(value is not None and np.any(value != 0) for value in weight_arrays):
        require_case_weights(prepared.design)
    baseline = prepared._baseline
    first_arrays = _result_arrays(baseline, k)
    other_arrays_out = first_arrays if same else _result_arrays(baseline, k)
    second_arrays = _result_arrays(baseline, k)
    size = baseline.snapshot.settings.second_order_batch_size
    width = min(size, k)
    other_batches = (None if other is None else
                     (batch for _, _, batch in _direction_batches(other, count=k, batch_size=size)))
    for start, stop, batch in _direction_batches(components, count=k, batch_size=size, changes=changes):
        other_batch = None if other_batches is None else next(other_batches)
        # Reuse the compiled shape for a short last batch. Only real rows are copied out.
        padding = width - (stop - start)
        if padding:
            def pad(values: Components) -> Components:
                return {name: None if a is None else np.pad(a, ((0, padding), (0, 0)))
                        for name, a in values.items()}
            batch = pad(batch)
            other_batch = None if other_batch is None else pad(other_batch)
        left, right, mixed = derivatives.second_order_batch(baseline, batch, other_batch, count=width)
        outputs = [(first_arrays, left), (second_arrays, mixed)]
        if not same:
            outputs.append((other_arrays_out, right))
        for destination, (coordinates, modes) in outputs:
            if padding:
                coordinates = np.asarray(coordinates)[:, :-padding]
                modes = np.asarray(modes)[:, :-padding]
            _put_blocks(destination, coordinates, modes, start, stop)
    first = DirectionalSensitivity(**first_arrays)
    other_result = first if same else DirectionalSensitivity(**other_arrays_out)
    second = DirectionalSensitivity(**second_arrays)
    return SecondOrderSensitivity(first=first, other_first=other_result, second=second)


class TargetCurvature:
    """Retained batch queries for a same-model scalar Target.

    ``evaluate(directions)`` returns first and second derivatives along each
    row of directions, including the target's gradient and Hessian terms.
    """

    def __init__(
        self,
        model: SensitivityModel,
        target: Target,
        *,
        batch_size: int | np.integer | None = None,
    ) -> None:
        _require_prepared(model)
        require_model_owner(model, target, Target)
        batch_size = model.settings.second_order_batch_size if batch_size is None else batch_size
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
            raise TypeError("batch_size must be a positive integer.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        baseline = model._baseline
        target_derivatives = target._derivatives
        # Own the factor's lifetime; the compiled callback keeps a weak reference.
        self._snapshot = baseline.snapshot
        self._model = ref(model)
        self._query = target_derivatives._batch_curvature
        self.n = baseline.snapshot.design.n_obs
        self.batch_size = int(batch_size)

    def diagonal(self, indices: ArrayLike | None = None) -> NDArray[np.float64]:
        """Return raw-weight second derivatives in requested row order."""
        selected = _validated_indices(np.arange(self.n) if indices is None else indices, self.n)
        if len(selected):
            require_case_weights(self._snapshot.design)
        result = np.empty(len(selected), dtype=np.float64)
        for start in range(0, len(selected), self.batch_size):
            rows = selected[start:start + self.batch_size]
            basis = np.zeros((len(rows), self.n))
            basis[np.arange(len(rows)), rows] = 1.
            _, result[start:start + len(rows)] = self.evaluate(basis)
        return result

    def evaluate(
        self,
        directions: ArrayLike | None = None,
        *,
        changes: Sequence[Change] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return float64 (first, second) arrays for weight arrays or joint changes.

        N counts fitted rows; second has no Taylor factor of one half.
        """
        components: Components
        if changes is not None:
            if directions is not None:
                raise ValueError("Supply changes or directions, not both.")
            model = self._model()
            if model is None:
                raise ValueError("Changes must belong to this query's prepared model.")
            _validate_changes(model, changes)
            count, components = len(changes), {}
        else:
            if directions is None:
                raise ValueError("Supply changes or directions.")
            directions = _direction_array(directions, n_observations=self.n, name="directions")
            if np.any(directions):
                require_case_weights(self._snapshot.design)
            count, components = len(directions), {"weights": directions}
        first, second = np.zeros(count), np.zeros(count)
        for start, stop, batch in _direction_batches(components, count=count,
            batch_size=self.batch_size, changes=changes,
        ):
            inputs = derivatives._direction_slice(batch, 0, stop - start)
            if not inputs:
                continue
            padding = self.batch_size - (stop - start)
            if padding:
                inputs = {name: jnp.pad(value, ((0, padding), (0, 0))) for name, value in inputs.items()}
            slope, curvature = self._query(inputs)
            first[start:stop] = np.asarray(slope)[:stop - start]
            second[start:stop] = np.asarray(curvature)[:stop - start]
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise ValueError("Curvature results must be finite.")
        return first, second
