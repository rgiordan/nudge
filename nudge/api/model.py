"""Public fitted-state model, labeled queries and source-selecting preparation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from os import PathLike
from typing import TYPE_CHECKING

from jax import Array
from numpy.typing import ArrayLike, NDArray
import jax.numpy as jnp
import numpy as np

from nudge.api import changes, model_queries, reporting, targets
from nudge.constants import CalculationSettings
from nudge.fitted.design import FittedDesign
from nudge.fitted.family import _normalize_mode, _validate_n_agq
from nudge.fitted.state import FittedState
from nudge.lme4.results import Lme4FitResult, Lme4ModelBundle
from nudge.sensitivity.baseline import FittedBaseline, prepare_fitted_baseline
from nudge.validation import _validated_indices, float_vector

if TYPE_CHECKING:
    from nudge.sparse.cholesky import SparseFactor
    from rpy2.robjects import ListVector
    from rpy2.robjects.methods import RS4
    import pandas as pd
    import scipy.sparse as sp


@dataclass(frozen=True, eq=False)
class SensitivityModel:
    """Query owner; targets and changes belong to this model instance."""
    bundle: Lme4ModelBundle
    _baseline: FittedBaseline = field(repr=False, compare=False)

    @property
    def design(self) -> FittedDesign:
        return self.bundle.design

    @property
    def n_agq(self) -> int | None:
        return self._baseline.snapshot.n_agq

    @property
    def settings(self) -> CalculationSettings:
        """Return the immutable settings captured when this model was prepared."""
        return self._baseline.snapshot.settings

    @property
    def _state(self) -> FittedState:
        return self._baseline.snapshot.state

    @property
    def theta(self) -> NDArray[np.float64]:
        """Return an independent copy of the fitted covariance parameters."""
        return np.array(self._state.theta, dtype=np.float64, copy=True)

    # Reuse each implementation directly as a bound method.
    summary = reporting.summary
    rows = reporting.rows
    parameters = reporting.parameters
    group_rows = reporting.group_rows
    target = targets.target
    custom_target = targets.custom_target
    combine = targets.combine
    change = changes.change
    weight_change = changes.weight_change
    offset_change = changes.offset_change
    response_change = changes.response_change
    sensitivity = model_queries.sensitivity
    rank = model_queries.rank
    effect = model_queries.effect
    derivatives = model_queries.derivatives
    curvature = model_queries.curvature
    curvature_matrix = model_queries.curvature_matrix
    evaluate = model_queries.evaluate

    def synchronize(self) -> None:
        """Wait for preparation and its retained derivative arrays to complete."""
        self._baseline.synchronize()

    def state(self) -> dict[str, NDArray[np.float64]]:
        """Return independent baseline arrays in sensitivity coordinate order.

        These copy the imported beta, spherical modes and covariance parameters.
        Preparation does not refine or refit the imported state.
        """
        return self._state_arrays(self._state)

    def _state_arrays(self, state: FittedState) -> dict[str, NDArray[np.float64]]:
        b = self.design.random_effects.apply_lambda(state.theta, state.u)
        return {"beta": np.array(state.beta, copy=True), "u": np.array(state.u, copy=True),
                "theta": np.array(state.theta, copy=True), "b": np.array(b, copy=True)}

    def model_scale_modes(self, theta: ArrayLike, u: ArrayLike) -> Array:
        """Apply the fitted design's covariance factor to spherical modes.

        Preserves JAX differentiation for derived scalar targets. Coordinates
        follow the original fitted design, including correlated random effects.
        """
        return self.design.random_effects.apply_lambda(theta, u)

    def fit_state(self, fit: Lme4FitResult | None = None) -> dict[str, NDArray[np.float64]]:
        """Copy imported/refitted parameters in this model's coordinate order.

        A supplied fit must use the same formula, rows, and random-effect levels.
        Shape checks detect incompatible coordinate counts; callers must preserve
        the design's level identities when refitting.
        """
        if fit is None:
            return self.state()
        state = fit.state
        for block, value, size in (("beta", state.beta, self.design.p),
                                   ("u", state.u, self.design.q),
                                   ("theta", state.theta, self._state.theta.size)):
            if value.size != size:
                raise ValueError(f"Incompatible {block} coordinate count")
            if not bool(jnp.all(jnp.isfinite(value))):
                raise ValueError(f"Non-finite {block} parameters")
        return self._state_arrays(state)

    def at_state(self, state: Mapping[str, ArrayLike]) -> SensitivityModel:
        """Prepare a new model at supplied estimates, without fitting or refining.

        Supply beta, u and theta in fitted order for the same weights and offsets.
        The optional b from fit_state() is ignored and recomputed from theta and u.
        The caller is responsible for supplying a solution of the fitted equations.
        """
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping of fitted coordinates.")
        required = {"beta", "u", "theta"}
        if set(state) not in (required, required | {"b"}):
            raise ValueError("state must contain beta, u and theta, with optional b.")

        def coordinate(name: str, size: int) -> Array:
            value = state[name]
            if value is None or np.asarray(value).dtype.kind == "b":
                raise ValueError(f"{name} must contain real fitted coordinates.")
            return jnp.array(float_vector(value, name, size), copy=True)

        # A fresh state carries neither the old factor nor the optimizer's diagnostics.
        estimates = FittedState(beta=coordinate("beta", self.design.p),
                                u=coordinate("u", self.design.q),
                                theta=coordinate("theta", self._state.theta.size))
        fit = Lme4FitResult(state=estimates, deviance=float("nan"), converged=None, n_agq=self.n_agq)
        return _build_sensitivity_model(replace(self.bundle, fit=fit), settings=self.settings)

    def random_effect_design(
        self,
        theta: ArrayLike | None = None,
        *,
        indices: ArrayLike | None = None,
    ) -> sp.csc_matrix:
        """Return an independent sparse Z, or Z Lambda(theta), in fitted order.

        Select fitted-position rows with indices before applying Lambda.
        """
        if indices is not None:
            indices = _validated_indices(indices, self.design.n_obs)
        return self.design.random_effects.export_design(theta, indices)

    def outer_hessian(self) -> NDArray[np.float64]:
        """Copy the outer Hessian in the public sensitivity coordinate order.

        Joint nAGQ=1 order is beta then theta; profiled models use theta.
        """
        return np.array(self._baseline.outer_hessian, copy=True)

    def weight_safeguards(self) -> dict[str, NDArray[np.bool_] | NDArray[np.float64]]:
        """Copy the baseline active-row mask and IRLS weight cap for audits."""
        working = self._baseline.snapshot.working_state
        return dict(weight_mask=np.array(working.mask, copy=True),
                    limiter_cap=np.array(self.settings.working_curvature_cap, copy=True))

    def diagnostics(self) -> dict[str, NDArray[np.float64] | float]:
        """Return numerical quality measurements and recorded optimizer status."""
        result = self._baseline.diagnostics()
        fit = self.bundle.fit
        result["optimizer_code"] = float("nan") if fit.optimizer_code is None else float(fit.optimizer_code)
        result["convergence_message_count"] = (float("nan") if fit.convergence_message_count is None
                                               else float(fit.convergence_message_count))
        return result


def _build_sensitivity_model(
    bundle: Lme4ModelBundle,
    *,
    settings: CalculationSettings,
) -> SensitivityModel:
    def factorize(matrix: sp.csc_matrix) -> SparseFactor:
        from nudge.lme4.factors import _factor_fixed_matrix
        return _factor_fixed_matrix(matrix)

    baseline = prepare_fitted_baseline(
        bundle.fit.state, bundle.design, bundle.family,
        n_agq=bundle.fit.n_agq, settings=settings, factorize=factorize,
    )
    state = baseline.snapshot.state
    if bundle.fit.state is not state:
        bundle = replace(bundle, fit=replace(bundle.fit, state=state))
    return SensitivityModel(
        bundle=bundle,
        _baseline=baseline,
    )


def prepare_sensitivity_model(
    *,
    bundle: Lme4ModelBundle | None = None,
    formula: str | None = None,
    data: pd.DataFrame | None = None,
    family: str | None = None,
    fit: RS4 | None = None,
    rds_path: str | PathLike[str] | None = None,
    mode: str | None = None,
    weights: ArrayLike | None = None,
    control: ListVector | None = None,
    start_theta: ArrayLike | None = None,
    start_beta: ArrayLike | None = None,
    n_agq: int | None = None,
    settings: CalculationSettings = CalculationSettings(),
) -> SensitivityModel:
    """Prepare weight/offset queries from fit, rds_path, bundle or formula/data/family.

    Imported mode and n_agq are retained; explicit values must match the fit.
    Imported beta/u/theta are used without refinement. The settings' factor
    consistency tolerance controls rebuilding a factor at those parameters.
    """
    if not isinstance(settings, CalculationSettings):
        raise TypeError("settings must be CalculationSettings.")
    if bundle is None:
        from nudge.lme4.fitting import fit_bundle

        bundle = fit_bundle(
            formula=formula,
            data=data,
            family=family,
            mode=mode,
            weights=weights,
            control=control,
            start_theta=start_theta,
            start_beta=start_beta,
            n_agq=n_agq,
            fit=fit,
            rds_path=rds_path,
        )
    else:
        if any(arg is not None for arg in (
            formula, data, family, fit, rds_path, weights, control, start_theta, start_beta,
        )):
            raise TypeError("Do not combine `bundle=` with formula/data or fitted-model source arguments.")
        _normalize_mode(mode)
        n_agq = _validate_n_agq(n_agq)
        if n_agq is not None and n_agq != bundle.fit.n_agq:
            raise ValueError(
                f"n_agq={n_agq!r} does not match fitted bundle nAGQ={bundle.fit.n_agq!r}."
            )

    return _build_sensitivity_model(bundle, settings=settings)
