"""Gaussian and nAGQ-specific fitted inner and outer equations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import jax
import jax.numpy as jnp

from nudge.sensitivity.inputs import normalized_response
from nudge.sensitivity.likelihood import conditional_deviance, likelihood_score, linear_predictor
from nudge.sensitivity.linear_solve import InnerSystem
from nudge.sensitivity.random_effect_precision import logdet_hu_gradients, solve_hu
from nudge.sensitivity.snapshot import FittedSnapshot
from nudge.sensitivity.working import _effective_curvature_from_eta


def inner_equations(
    theta: jax.Array,
    beta: jax.Array,
    u: jax.Array,
    weights_raw: jax.Array,
    snapshot: FittedSnapshot,
    *,
    offset: jax.Array,
    response: jax.Array | None = None,
) -> jax.Array:
    """Negative joint log-likelihood scores in the fitted inner row order.

    Gaussian uses half PWRSS. Gaussian/nAGQ=0 rows are (beta,u);
    nAGQ=1 rows are u. Mode-response solves use the negative of these scores.
    """
    eta = linear_predictor(theta, beta, u, offset, snapshot)
    score = likelihood_score(eta, weights_raw, snapshot, response)
    u_score = u - snapshot.ops.apply_lambda_t(theta, snapshot.ops.apply_z_transpose(score))
    if snapshot.outer_includes_beta:
        return u_score
    return jnp.concatenate((-snapshot.design.X.T @ score, u_score))


def conditional_outer_score(
    theta: jax.Array,
    beta: jax.Array,
    u: jax.Array,
    weights_raw: jax.Array,
    snapshot: FittedSnapshot,
    *,
    offset: jax.Array,
    response: jax.Array | None = None,
) -> jax.Array:
    """Full-deviance score in outer coordinate order, with u held fixed."""
    ops = snapshot.ops
    if snapshot.family.name == "gaussian":
        return jax.grad(lambda th: conditional_deviance(
            th, beta, u, weights_raw, snapshot, offset=offset, response=response,
        ))(theta)
    eta = linear_predictor(theta, beta, u, offset, snapshot)
    score = likelihood_score(eta, weights_raw, snapshot, response)
    _, pullback = jax.vjp(lambda th: ops.apply_lambda(th, u), theta)
    theta_score = pullback(-2 * ops.apply_z_transpose(score))[0]
    if snapshot.outer_includes_beta:
        return jnp.concatenate((-2 * snapshot.design.X.T @ score, theta_score))
    return theta_score


def _inner_adjoint_correction(
    theta: jax.Array,
    beta: jax.Array,
    u: jax.Array,
    weights_raw: jax.Array,
    snapshot: FittedSnapshot,
    logdet_beta: jax.Array,
    logdet_u: jax.Array,
    curvature: jax.Array,
    *,
    offset: jax.Array,
    response: jax.Array | None = None,
) -> jax.Array:
    """Contract the inner response through one derivative-aware symmetric solve.

    -F_c.T K^{-T} C_a replaces C_a @ (-K^{-1} F_c). Cotangents remain
    live for subsequent derivatives of this profiled score.
    """
    if snapshot.outer_includes_beta:
        adjoint = solve_hu(theta, curvature, logdet_u, snapshot)
        _, pullback = jax.vjp(
            lambda beta, theta: inner_equations(theta, beta, u, weights_raw, snapshot, offset=offset, response=response),
            beta, theta,
        )
        return jnp.concatenate(pullback(-adjoint))
    adjoint_beta, adjoint_u = cast(InnerSystem, snapshot.inner_system).solve(
        theta, curvature, logdet_beta, logdet_u, snapshot,
    )
    _, pullback = jax.vjp(
        lambda th: inner_equations(th, beta, u, weights_raw, snapshot, offset=offset, response=response), theta,
    )
    return pullback(-jnp.concatenate((adjoint_beta, adjoint_u)))[0]


def _working_curvature_at_state(
    theta: jax.Array,
    beta: jax.Array,
    u: jax.Array,
    weights_raw: jax.Array,
    snapshot: FittedSnapshot,
    *,
    offset: jax.Array,
    response: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute live effective curvature and its predictor derivative once."""
    eta = linear_predictor(theta, beta, u, offset, snapshot)

    def from_eta(value: jax.Array) -> jax.Array:
        return _effective_curvature_from_eta(value, weights_raw, snapshot)

    if snapshot.family.name == "gaussian":
        dynamic, dcurvature_deta = from_eta(eta), None
    else:
        dynamic, dcurvature_deta = jax.jvp(from_eta, (eta,), (jnp.ones_like(eta),))
    # Anchor the primal to the factor while retaining every curvature derivative.
    curvature = cast(jax.Array, snapshot.state.factor_curvature) + (dynamic - jax.lax.stop_gradient(dynamic))
    return curvature, dcurvature_deta


def outer_equation(
    theta: jax.Array,
    beta: jax.Array,
    u: jax.Array,
    weights_raw: jax.Array,
    snapshot: FittedSnapshot,
    *,
    offset: jax.Array,
    response: jax.Array | None = None,
) -> jax.Array:
    """Profiled score in theta or (beta,theta) outer coordinate order."""
    direct = conditional_outer_score(theta, beta, u, weights_raw, snapshot, offset=offset, response=response)
    curvature, dcurvature_deta = _working_curvature_at_state(theta, beta, u, weights_raw, snapshot, offset=offset)
    logdet_theta, logdet_beta, logdet_u = logdet_hu_gradients(
        theta, u, curvature, dcurvature_deta, snapshot,
    )
    if snapshot.family.name == "gaussian":
        # Gaussian working curvature is independent of beta/u.
        return direct + logdet_theta
    correction = _inner_adjoint_correction(
        theta, beta, u, weights_raw, snapshot, logdet_beta, logdet_u, curvature,
        offset=offset, response=response,
    )
    logdet_outer = (jnp.concatenate((logdet_beta, logdet_theta))
                    if snapshot.outer_includes_beta else logdet_theta)
    return direct + logdet_outer + correction


def fitted_equations(
    Psi: jax.Array,
    inputs: Mapping[str, jax.Array],
    snapshot: FittedSnapshot,
) -> jax.Array:
    """Return G for Psi=(beta,u,theta) and registered inputs, inner rows then outer rows.

    ``inputs`` maps every registered input name to its (N,) value; responses are
    in public units (binomial successes). G_in is the negative joint log-likelihood
    score (Gaussian: half PWRSS). G_out uses -2 log-likelihood scaling, including
    the profiled correction. Rows are (beta,u,theta) for Gaussian/nAGQ=0 and
    (u,beta,theta) for nAGQ=1.
    """
    p, q = snapshot.design.p, snapshot.design.q
    beta, u, theta = Psi[:p], Psi[p:p + q], Psi[p + q:]
    weights_raw, offset = inputs["weights"], inputs["offsets"]
    response = normalized_response(inputs["responses"], snapshot.design.response)
    inner = inner_equations(theta, beta, u, weights_raw, snapshot, offset=offset, response=response)

    outer = outer_equation(theta, beta, u, weights_raw, snapshot, offset=offset, response=response)
    return jnp.concatenate([inner, outer])
