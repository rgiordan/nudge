"""Registry of differentiable fitted inputs and their packed numerical form.

Every input that sensitivity queries can perturb is named here. Numerical
code carries inputs as a dict ``{name: (N,) array}``; JAX differentiates such
dicts directly, so adding an input means registering its name, its baseline
value and its validation rule, then reading it in the fitted equations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from nudge.fitted.design import FittedDesign
    from nudge.fitted.family import NormalizedResponse


@dataclass(frozen=True)
class InputSpec:
    """One differentiable input: its public name and endpoint rule."""

    name: str
    nonnegative: bool = False
    requires_case_weights: bool = False


INPUTS: tuple[InputSpec, ...] = (
    InputSpec("weights", nonnegative=True, requires_case_weights=True),
    InputSpec("offsets"),
    InputSpec("responses"),
)
INPUT_NAMES: tuple[str, ...] = tuple(spec.name for spec in INPUTS)
INPUT_SPECS: Mapping[str, InputSpec] = {spec.name: spec for spec in INPUTS}

Inputs = dict[str, jax.Array]


def input_spec(name: str) -> InputSpec:
    """Return a registered input, or raise naming the supported inputs."""
    try:
        return INPUT_SPECS[name]
    except (KeyError, TypeError):
        supported = ", ".join(repr(value) for value in INPUT_NAMES)
        raise ValueError(f"Unknown input {name!r}; supported inputs are {supported}.") from None


def response_scale(response: NormalizedResponse) -> jax.Array:
    """Factor from the normalized response to its public input units.

    Binomial responses are differentiated per success with trials fixed;
    other families use their response directly (their trials are ones).
    Zero-trial rows keep a unit scale; they contribute no likelihood.
    """
    return jnp.where(response.trials > 0, response.trials, 1.)


def normalized_response(responses: jax.Array, response: NormalizedResponse) -> jax.Array:
    """Map public response inputs (successes for binomial) to per-trial values."""
    return responses / response_scale(response)


def baseline_inputs(design: FittedDesign) -> Inputs:
    """Baseline values of every registered input, in fitted-row order."""
    response = design.response
    return {
        "weights": design.weights,
        "offsets": design.offset,
        "responses": response.y * response_scale(response),
    }


def zero_inputs(n_obs: int) -> Inputs:
    return {name: jnp.zeros(n_obs, dtype=jnp.float64) for name in INPUT_NAMES}


def complete_inputs(partial: Mapping[str, jax.Array], like: jax.Array) -> Inputs:
    """Fill omitted inputs with zeros shaped like ``like``; names are validated."""
    for name in partial:
        input_spec(name)
    return {name: partial[name] if name in partial else jnp.zeros_like(like) for name in INPUT_NAMES}
