"""Validated additive changes relative to the original fitted inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from numpy.typing import ArrayLike, NDArray
import numpy as np

from nudge.api.validation import _keep_fraction, _real, _rows, require_case_weights
from nudge.sensitivity.inputs import INPUT_NAMES, INPUT_SPECS, baseline_inputs, input_spec
from nudge.validation import float_vector

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel

Entries = tuple[tuple[int, float], ...]

# Public keyword for each input's deltas in model.change(...).
DELTA_KEYWORDS: Mapping[str, str] = {
    "weights": "weight_deltas", "offsets": "offset_deltas", "responses": "response_deltas",
}


@dataclass(frozen=True, eq=False)
class Change:
    """Factory-created edit; construct through the owning model's change methods."""
    _owner: SensitivityModel = field(repr=False)
    _deltas: tuple[tuple[str, Entries], ...] = field(repr=False)
    _weight_values: Entries = field(default=(), repr=False)

    def _entries(self, name: str) -> Entries:
        input_spec(name)
        return dict(self._deltas).get(name, ())

    @property
    def _weights(self) -> Entries:
        return self._entries("weights")

    @property
    def _offsets(self) -> Entries:
        return self._entries("offsets")

    @property
    def _responses(self) -> Entries:
        return self._entries("responses")

    def __repr__(self) -> str:
        counts = ", ".join(f"{name[:-1]}_rows={len(self._entries(name))}" for name in INPUT_NAMES)
        return f"Change({counts})"

    def directions(self) -> dict[str, NDArray[np.float64]]:
        """Copy additive deltas for every registered input, keyed by input name.

        Keys are "weights", "offsets" and "responses" (binomial: successes);
        unchanged inputs are zero vectors in fitted-row order.
        """
        n = self._owner.design.n_obs
        result = {}
        for name in INPUT_NAMES:
            array = np.zeros(n, dtype=np.float64)
            for i, delta in self._entries(name):
                array[i] = delta
            result[name] = array
        return result

    def inputs(self) -> dict[str, NDArray[np.float64]]:
        """Copy changed inputs keyed by input name, retaining exact keep endpoints.

        Values are raw weights, total offsets and responses (binomial: successes).
        """
        baseline = baseline_inputs(self._owner.design)
        result = {name: np.asarray(baseline[name], dtype=np.float64) + delta
                  for name, delta in self.directions().items()}
        for row, value in self._weight_values:
            result["weights"][row] = value
        return result


def _entries_from(model: SensitivityModel, values: Mapping[int | np.integer, ArrayLike] | ArrayLike,
                  name: str) -> Entries:
    if not isinstance(values, Mapping):
        if np.asarray(values).dtype.kind == "b":
            raise TypeError(f"{name} must be real numeric deltas, not booleans.")
        array = float_vector(values, name, model.design.n_obs)
        indices = np.flatnonzero(array)
        # Keep an explicit zero edit valid, just as with sparse mappings.
        if not indices.size and array.size:
            indices = np.array([0])
        return tuple((int(i), float(array[i])) for i in indices)
    items = tuple(values.items())
    indices = _rows(model, [cast(int, i) for i, _ in items], unique=True)
    return tuple((int(i), _real(value, name)) for i, (_, value) in zip(indices, items, strict=True))


def change(
    model: SensitivityModel,
    *,
    weight_deltas: Mapping[int | np.integer, ArrayLike] | ArrayLike | None = None,
    offset_deltas: Mapping[int | np.integer, ArrayLike] | ArrayLike | None = None,
    response_deltas: Mapping[int | np.integer, ArrayLike] | ArrayLike | None = None,
) -> Change:
    """Describe additive deltas as {fitted_row: delta} or dense fitted-row vectors.

    Response deltas are on the model-frame response scale; binomial responses
    change by successes with trials fixed.
    """
    supplied = {"weights": weight_deltas, "offsets": offset_deltas, "responses": response_deltas}
    components = {name: _entries_from(model, values, DELTA_KEYWORDS[name])
                  for name, values in supplied.items() if values is not None}
    return _build_change(model, components)


def _build_change(
    model: SensitivityModel,
    components: Mapping[str, Entries],
    *,
    weight_values: Entries = (),
) -> Change:
    """Check endpoints of normalized entries and build one additive change."""
    if not any(components.values()):
        raise ValueError("Supply at least one row edit; an explicit zero delta is allowed.")
    baseline = baseline_inputs(model.design)
    for name, entries in components.items():
        spec = INPUT_SPECS[name]
        values = np.asarray(baseline[name])
        for i, delta in entries:
            endpoint = float(values[i]) + delta
            if not np.isfinite(endpoint) or (spec.nonnegative and endpoint < 0):
                raise ValueError(f"Invalid finite endpoint for {DELTA_KEYWORDS[name]} at row {i}.")
        if spec.requires_case_weights and any(v != 0 for _, v in entries):
            require_case_weights(model.design)
    deltas = tuple((name, components[name]) for name in INPUT_NAMES if components.get(name))
    return Change(model, deltas, weight_values)


def weight_change(model: SensitivityModel, *, rows: ArrayLike, keep: ArrayLike) -> Change:
    """Retain a fraction of each selected row's ORIGINAL weight (0 <= keep <= 1).

    rows uses zero-based fitted positions. keep=0 is zero weighting, not
    literal row deletion for Gaussian models. The selected rows change jointly.
    """
    keep = _keep_fraction(keep)
    selected = _rows(model, rows, unique=True, nonempty=True)
    w = np.asarray(model.design.weights)
    return _build_change(model, {"weights": tuple((int(i), (keep - 1.) * float(w[i])) for i in selected)},
                         weight_values=tuple((int(i), keep * float(w[i])) for i in selected))


def offset_change(model: SensitivityModel, *, rows: ArrayLike, add: ArrayLike) -> Change:
    """Describe a joint additive offset change on the linear-predictor scale."""
    add = _real(add, "add")
    selected = _rows(model, rows, unique=True, nonempty=True)
    return _build_change(model, {"offsets": tuple((int(i), add) for i in selected)})


def response_change(model: SensitivityModel, *, rows: ArrayLike, add: ArrayLike) -> Change:
    """Describe a joint additive change to the model-frame response.

    Binomial responses change by ``add`` successes with trials fixed. Endpoints
    need only be finite; they are not checked against the family's support.
    """
    add = _real(add, "add")
    selected = _rows(model, rows, unique=True, nonempty=True)
    return _build_change(model, {"responses": tuple((int(i), add) for i in selected)})
