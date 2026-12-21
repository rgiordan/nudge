"""Predictors, row likelihoods, scores and conditional deviance."""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy.typing import ArrayLike
import jax
import jax.numpy as jnp

from nudge.constants import CalculationSettings
from nudge.fitted.design import FittedDesign

if TYPE_CHECKING:
    from nudge.sensitivity.snapshot import FittedSnapshot


def likelihood_weights(design: FittedDesign, w_raw: jax.Array) -> jax.Array:
    return w_raw * design.response.weight_scale


def linear_predictor(
    theta: jax.Array,
    beta: jax.Array,
    u: jax.Array,
    offsets: jax.Array,
    snapshot: FittedSnapshot,
) -> jax.Array:
    """Return X beta + Z Lambda(theta) u + the total additive offset."""
    design, ops = snapshot.design, snapshot.ops
    return design.X @ beta + ops.apply_z(ops.apply_lambda(theta, u)) + offsets


def _family_curvature(family_name: str, mu: jax.Array) -> jax.Array | float:
    """Unweighted row curvature on the linear-predictor scale."""
    match family_name:
        case "gaussian":
            return 1.0
        case "binomial":
            return mu * (1.0 - mu)
        case "poisson":
            return mu
        case _:
            raise ValueError(f"Unsupported family: {family_name}")


def guarded_mean(
    family: str,
    eta: jax.Array,
    *,
    settings: CalculationSettings,
) -> jax.Array:
    """Map linear predictor ``eta`` to guarded mean ``mu`` for each family."""
    if family == "gaussian":
        return eta
    if family == "binomial":
        mu = jnp.exp(-jnp.logaddexp(0.0, -eta))
        return jnp.clip(mu, settings.binomial_mean_margin, 1.0 - settings.binomial_mean_margin)
    if family == "poisson":
        mu = jnp.exp(jnp.clip(eta, -settings.poisson_eta_limit, settings.poisson_eta_limit))
        return jnp.maximum(mu, settings.poisson_mean_floor)
    raise ValueError(f"Unsupported family: {family}")


def _response(snapshot: FittedSnapshot, response: jax.Array | None) -> jax.Array:
    """Return the live normalized response, or the fitted one when omitted."""
    return snapshot.design.response.y if response is None else response


def row_loglikelihood_from_mean(
    mu: jax.Array,
    snapshot: FittedSnapshot,
    response: jax.Array | None = None,
) -> jax.Array:
    """Likelihood per effective trial/weight; response constants stay fixed.

    ``response`` is the normalized (per-trial) response; omitted uses the fit's.
    """
    y = _response(snapshot, response)
    constant = snapshot.design.response.likelihood_constant
    if snapshot.family.name == "binomial":
        mu = jnp.clip(mu, snapshot.settings.binomial_mean_margin, 1 - snapshot.settings.binomial_mean_margin)
        return y * jnp.log(mu) + (1 - y) * jnp.log1p(-mu) + constant
    if snapshot.family.name == "poisson":
        mu = jnp.maximum(mu, snapshot.settings.poisson_mean_floor)
        return y * jnp.log(mu) - mu - constant
    raise ValueError("Gaussian likelihood requires profiled scale assembly.")


def likelihood_score(
    eta: jax.Array,
    weights_raw: jax.Array,
    snapshot: FittedSnapshot,
    response: jax.Array | None = None,
) -> jax.Array:
    """Weighted row likelihood derivative in eta, including both mean guards.

    Vector JVPs use the existing row formulas. Explicit design-transpose
    products avoid reverse-differentiating sparse predictor assembly inside
    every nested fitted-equation derivative.
    """
    if snapshot.family.name == "gaussian":
        return weights_raw * (_response(snapshot, response) - eta)
    def row_value(value: jax.Array) -> jax.Array:
        mu = guarded_mean(snapshot.family.name, value, settings=snapshot.settings)
        return row_loglikelihood_from_mean(mu, snapshot, response)

    _, score = jax.jvp(row_value, (eta,), (jnp.ones_like(eta),))
    return likelihood_weights(snapshot.design, weights_raw) * score



def compute_pwrss(residual: ArrayLike, weights: ArrayLike, u: ArrayLike) -> jax.Array:
    """Return penalised weighted residual sum of squares."""
    residual_arr = jnp.asarray(residual, dtype=jnp.float64)
    weights_arr = jnp.asarray(weights, dtype=jnp.float64)
    u_arr = jnp.asarray(u, dtype=jnp.float64)
    penalty = jnp.dot(u_arr, u_arr)
    wrss = jnp.dot(weights_arr, residual_arr * residual_arr)
    return wrss + penalty


def conditional_deviance(
    theta_arr: jax.Array,
    beta_arr: jax.Array,
    u_arr: jax.Array,
    obs_weights_arr: jax.Array,
    snapshot: FittedSnapshot,
    *,
    offset: jax.Array,
    response: jax.Array | None = None,
) -> jax.Array:
    """GLMM -2 joint log-likelihood, or Gaussian scale-profiled deviance."""
    eta = linear_predictor(theta_arr, beta_arr, u_arr, offset, snapshot)
    mu = guarded_mean(snapshot.family.name, eta, settings=snapshot.settings)
    weights = likelihood_weights(snapshot.design, obs_weights_arr)
    if snapshot.family.name == "gaussian":
        pwrss = jnp.maximum(compute_pwrss(_response(snapshot, response) - mu, weights, u_arr),
                           snapshot.settings.pwrss_floor)
        return snapshot.design.n_obs * (1 + jnp.log(2 * jnp.pi) + jnp.log(pwrss / snapshot.design.n_obs))
    return -2 * jnp.sum(weights * row_loglikelihood_from_mean(mu, snapshot, response)) + jnp.vdot(u_arr, u_arr)


def scale_variance(
    beta: jax.Array,
    u: jax.Array,
    theta: jax.Array,
    weights: jax.Array,
    offsets: jax.Array,
    snapshot: FittedSnapshot,
    response: jax.Array | None = None,
) -> jax.Array:
    """Recover Gaussian ML residual variance, or unit GLMM dispersion."""
    if snapshot.family.name != "gaussian":
        return jnp.asarray(1., dtype=jnp.float64)
    eta = linear_predictor(theta, beta, u, offsets, snapshot)
    return compute_pwrss(_response(snapshot, response) - eta, weights, u) / snapshot.design.n_obs
