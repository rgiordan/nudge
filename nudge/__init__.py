"""Public numerical API, with R fitting imports deferred until requested."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nudge.api.array_queries import (
    CasewiseSensitivity,
    DirectionalSensitivity,
    ScalarSensitivity,
    SecondOrderSensitivity,
    TargetCurvature,
    compute_casewise_sensitivity,
    compute_directional_sensitivity,
    compute_offset_sensitivity,
    compute_response_sensitivity,
    compute_scalar_sensitivity,
    compute_second_order_sensitivity,
)
from nudge.api.model import SensitivityModel, prepare_sensitivity_model
from nudge.api.model_queries import DerivativeSeries
from nudge.api.targets import Target
from nudge.constants import CalculationSettings
from nudge.runtime import configure as configure_runtime

if TYPE_CHECKING:
    from nudge.lme4.fitting import (
        fit_bundle as fit_bundle,
        make_fit_control as make_fit_control,
    )
    from nudge.lme4.refitting import WeightedRefitter as WeightedRefitter

__all__ = [
    "CalculationSettings", "configure_runtime", "SensitivityModel",
    "prepare_sensitivity_model", "DerivativeSeries", "Target",
    "CasewiseSensitivity", "DirectionalSensitivity", "ScalarSensitivity",
    "SecondOrderSensitivity", "TargetCurvature",
    "compute_casewise_sensitivity", "compute_directional_sensitivity",
    "compute_offset_sensitivity", "compute_response_sensitivity",
    "compute_scalar_sensitivity",
    "compute_second_order_sensitivity",
    "fit_bundle", "make_fit_control", "WeightedRefitter",
]


def __getattr__(name: str) -> object:
    if name == "WeightedRefitter":
        from nudge.lme4.refitting import WeightedRefitter
        value: object = WeightedRefitter
    elif name in ("fit_bundle", "make_fit_control"):
        from nudge.lme4 import fitting
        value = getattr(fitting, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
