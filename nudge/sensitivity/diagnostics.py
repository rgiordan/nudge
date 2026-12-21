"""Numerical residual and safeguard diagnostics at the fitted point."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from numpy.typing import NDArray
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jla
import numpy as np

from nudge.sensitivity.likelihood import (
    _family_curvature, compute_pwrss, conditional_deviance, linear_predictor,
    guarded_mean, likelihood_weights,
)
from nudge.sensitivity.random_effect_precision import apply_hu
from nudge.sensitivity.snapshot import FittedSnapshot
from nudge.sparse.cholesky import SparseFactor

if TYPE_CHECKING:
    from nudge.sensitivity.baseline import FittedBaseline


def fitted_branch(snapshot: FittedSnapshot) -> str:
    if snapshot.family.name == "gaussian":
        return "gaussian ML"
    return f"{snapshot.family.name} nAGQ={snapshot.n_agq}"


def factor_residual(snapshot: FittedSnapshot) -> float:
    """Measure the sparse factor against the current Hu on fixed probes."""
    coordinates = jnp.arange(snapshot.design.q, dtype=jnp.float64)
    rhs = jnp.column_stack((jnp.ones(snapshot.design.q), jnp.sin(coordinates + 1),
                           jnp.cos(coordinates + 1), (coordinates + 1) / snapshot.design.q))
    solution = jnp.asarray(cast(SparseFactor, snapshot.state.factor).solve(np.asarray(rhs)))
    action = apply_hu(snapshot.state.theta, snapshot.working_state.effective_curvature, snapshot, solution)
    residual = jnp.linalg.norm(action - rhs, axis=0) / jnp.maximum(jnp.linalg.norm(rhs, axis=0), 1.0)
    return float(jnp.max(residual, initial=0.))


def equation_diagnostics(baseline: FittedBaseline) -> tuple[jax.Array, float, float]:
    """Evaluate G and measure full G_Psi and transpose solves with bounded JVPs."""
    Psi, inputs = baseline.snapshot.point
    p, q = baseline.snapshot.design.p, baseline.snapshot.design.q
    scores, action = jax.linearize(lambda state: baseline.equations(state, inputs), Psi)

    # Three block-supported state probes plus one dense probe exercise coupling.
    positions = jnp.arange(Psi.size)
    values = jnp.sin(positions + 1.)
    probes = jnp.column_stack((values * (positions < p),
                              values * ((positions >= p) & (positions < p + q)),
                              values * (positions >= p + q),
                              jnp.cos(positions + .5)))
    solved = baseline.solve(probes)
    direct = jax.vmap(action, in_axes=1, out_axes=1)(solved)
    transpose = jax.linear_transpose(action, Psi)
    adjoint = baseline.solve_transpose(probes)
    transposed = jax.vmap(lambda v: transpose(v)[0], in_axes=1, out_axes=1)(adjoint)
    scale = jnp.maximum(jnp.linalg.norm(probes, axis=0), jnp.finfo(jnp.float64).tiny)
    return (
        scores,
        float(jnp.max(jnp.linalg.norm(direct - probes, axis=0) / scale, initial=0.)),
        float(jnp.max(jnp.linalg.norm(transposed - probes, axis=0) / scale, initial=0.)),
    )


def numerical_diagnostics(self: FittedBaseline) -> dict[str, NDArray[np.float64] | float]:
    snapshot = self.snapshot
    beta, u, theta = snapshot.state.beta, snapshot.state.u, snapshot.state.theta
    weights, offsets = snapshot.design.weights, snapshot.design.offset
    p = snapshot.design.p
    scores, solve_residual, transpose_residual = self._equation_diagnostics
    inner, outer = scores[:self.inner_size], scores[self.inner_size:]
    diagonal = jnp.asarray(cast(SparseFactor, snapshot.state.factor).diagonal())
    if not snapshot.outer_includes_beta:
        beta_diagonal = jnp.sum(snapshot.working_state.effective_curvature[:, None] * snapshot.design.X**2, axis=0)
        diagonal = jnp.concatenate((beta_diagonal, diagonal))
    scaled_inner = inner / jnp.sqrt(jnp.maximum(diagonal, jnp.finfo(jnp.float64).tiny))
    scaled_outer = jla.solve_triangular(self.outer.profile_cholesky, outer, lower=True)
    hessian = self.outer_hessian
    if snapshot.outer_includes_beta:
        tail = self.outer.profile_cholesky[p:, p:]
        theta_hessian = tail @ tail.T
    else:
        theta_hessian = hessian
    objective = conditional_deviance(theta, beta, u, weights, snapshot, offset=offsets) + cast(SparseFactor, snapshot.state.factor).logdet
    result: dict[str, NDArray[np.float64] | float] = dict(
        inner_score=np.array(inner), outer_score=np.array(outer), objective=float(objective),
        inner_stationarity_residual=float(jnp.max(jnp.abs(scaled_inner), initial=0.)),
        outer_stationarity_residual=float(jnp.max(jnp.abs(scaled_outer), initial=0.)),
        outer_hessian=np.array(hessian), theta_hessian=np.array(theta_hessian),
        outer_hessian_asymmetry=self.outer.hessian_asymmetry,
        factor_residual=snapshot.factor_residual,
        full_solve_residual=solve_residual, transpose_solve_residual=transpose_residual,
    )
    if snapshot.inner_system is not None:
        result["inner_hessian_asymmetry"] = snapshot.inner_system.hessian_asymmetry
    eta = linear_predictor(theta, beta, u, offsets, snapshot)
    mu = guarded_mean(snapshot.family.name, eta, settings=snapshot.settings)
    raw = likelihood_weights(snapshot.design, weights) * _family_curvature(snapshot.family.name, mu)
    lt = snapshot.ops.Lambdat_csc
    diagonal_theta = np.unique(np.asarray(snapshot.ops.Lind)[np.asarray(lt.indices) == np.asarray(lt.col_ids)])
    result.update(
        nonpositive_weight_count=int(jnp.count_nonzero(weights <= 0)),
        nonpositive_covariance_diagonal_count=int(jnp.count_nonzero(theta[diagonal_theta] <= 0)),
        working_floor_count=int(jnp.count_nonzero(raw <= snapshot.settings.working_curvature_floor)),
        working_cap_count=int(jnp.count_nonzero(raw >= cast(float, snapshot.settings.working_curvature_cap))),
        working_masked_count=int(jnp.count_nonzero(~snapshot.working_state.mask)),
        nonfinite_working_curvature_count=int(jnp.count_nonzero(~jnp.isfinite(raw))),
    )
    if snapshot.family.name == "binomial":
        guarded = (mu <= snapshot.settings.binomial_mean_margin) | (mu >= 1. - snapshot.settings.binomial_mean_margin)
        result["mean_guarded_count"] = int(jnp.count_nonzero(guarded))
    elif snapshot.family.name == "poisson":
        guarded = ((eta <= -snapshot.settings.poisson_eta_limit) | (eta >= snapshot.settings.poisson_eta_limit)
                   | (mu <= snapshot.settings.poisson_mean_floor))
        result["mean_guarded_count"] = int(jnp.count_nonzero(guarded))
    else:
        result["gaussian_pwrss"] = float(compute_pwrss(snapshot.design.response.y - eta, weights, u))
    return result
