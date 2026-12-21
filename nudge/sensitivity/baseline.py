"""Retained derivative resources and their construction at one fitted point."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import cast

from numpy.typing import ArrayLike
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from nudge.constants import CalculationSettings
from nudge.fitted.design import FittedDesign
from nudge.fitted.family import GLMMFamily
from nudge.fitted.state import FittedState
from nudge.sensitivity.estimating_equations import inner_equations, outer_equation
from nudge.sensitivity.implicit_derivatives import ResidualDerivative
from nudge.sensitivity.inputs import complete_inputs
from nudge.sensitivity.likelihood import likelihood_weights
from nudge.sensitivity.linear_solve import InnerSystem
from nudge.sensitivity.random_effect_precision import solve_hu
from nudge.sensitivity.snapshot import FittedSnapshot
from nudge.sensitivity.diagnostics import (
    fitted_branch,
    factor_residual,
    equation_diagnostics,
    numerical_diagnostics,
)
from nudge.sensitivity.working import working_state
from nudge.sparse.cholesky import SparseFactor
import nudge.sensitivity.estimating_equations as estimating_equations
import nudge.sensitivity.derivatives as derivatives
import nudge.sensitivity.implicit_derivatives as implicit_derivatives
import nudge.sensitivity.linear_solve as linear_solve
import nudge.sensitivity.target_projection as target_projection


@dataclass(frozen=True, eq=False)
class OuterLinearization:
    """Outer partials, inner responses and the profiled Hessian factor.

    H_out_in differentiates outer rows with respect to inner coordinates;
    S_out_weights varies raw weights at fixed state. Inner rows are
    (beta,u) for Gaussian/nAGQ=0, and u for nAGQ=1.
    """

    profile_cholesky: jax.Array
    dPsi_in_dPsi_out: jax.Array
    H_out_in: jax.Array
    S_out_weights: jax.Array
    hessian_asymmetry: float


@dataclass(frozen=True, eq=False)
class FittedBaseline:
    """Retain prepared derivative blocks and factors for reusable G solves."""

    snapshot: FittedSnapshot
    outer: OuterLinearization

    @property
    def inner_size(self) -> int:
        return self.snapshot.design.q if self.snapshot.outer_includes_beta else self.snapshot.design.p + self.snapshot.design.q

    @property
    def outer_hessian(self) -> jax.Array:
        return self.outer.profile_cholesky @ self.outer.profile_cholesky.T

    def equations(self, Psi: jax.Array, inputs: Mapping[str, jax.Array]) -> jax.Array:
        """Evaluate G in inner/outer row order for Psi=(beta,u,theta) and named inputs."""
        return estimating_equations.fitted_equations(Psi, inputs, self.snapshot)

    solve = linear_solve.solve
    solve_transpose = linear_solve.solve_transpose

    def directional_derivatives(
        self,
        directions: Mapping[str, ArrayLike],
        *,
        order: int,
    ) -> jax.Array:
        """Derivatives along additive input directions; omitted inputs stay fixed."""
        complete = complete_inputs({name: jnp.asarray(value, dtype=jnp.float64)
                                    for name, value in directions.items()},
                                   self.snapshot.design.offset)
        return implicit_derivatives.directional_derivatives(
            self.equations, self.solve, self.snapshot.point,
            complete, order=order, kernels=self._directional_kernels,
        )

    _equation_diagnostics = cached_property(equation_diagnostics)

    @cached_property
    def _input_partials(self) -> Callable[..., jax.Array]:
        return jax.jit(partial(derivatives.input_partials, self), static_argnames=("index_input",))

    @cached_property
    def _input_transpose(self) -> Callable[..., jax.Array]:
        return jax.jit(partial(derivatives.transpose_inputs, self), static_argnames=("input",))

    @cached_property
    def _first_order_response(self) -> Callable[..., tuple[jax.Array, jax.Array | None]]:
        return target_projection.prepare_first_response(self)

    @cached_property
    def _second_order_response(self) -> Callable[..., tuple[
        tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array],
    ]]:
        return target_projection.prepare_second_response(self)

    @cached_property
    def _directional_kernels(self) -> dict[int, ResidualDerivative]:
        # Model-local functions keep JAX caches from retaining static owners.
        return {}

    @cached_property
    def _mode_series(self) -> Callable[..., jax.Array]:
        return target_projection.prepare_series_projection(self.snapshot)

    diagnostics = numerical_diagnostics

    def synchronize(self) -> None:
        profile = self.outer
        inner = self.snapshot.inner_system
        inner_blocks = () if inner is None else (inner.Hu_inv_R, inner.beta_schur_cholesky)
        jax.block_until_ready((
            profile.profile_cholesky, profile.dPsi_in_dPsi_out,
            profile.H_out_in, profile.S_out_weights,
            inner_blocks,
        ))


def _factor_symmetric_block(
    matrix: ArrayLike,
    *,
    name: str,
) -> tuple[jax.Array, float]:
    """Factor a finite symmetric block and report its original relative skew."""
    matrix_arr = jnp.asarray(matrix, dtype=jnp.float64)
    skew = float(jnp.linalg.norm(matrix_arr - matrix_arr.T))
    scale = max(float(jnp.linalg.norm(matrix_arr)), 1.0)
    if not bool(jnp.all(jnp.isfinite(matrix_arr))):
        raise ValueError(
            f"{name} is not finite before numerical symmetrization."
        )
    matrix = 0.5 * (matrix_arr + matrix_arr.T)
    factor = jnp.linalg.cholesky(matrix, symmetrize_input=False)
    if not bool(jnp.all(jnp.isfinite(factor))):
        minimum = float(jnp.min(jnp.linalg.eigvalsh(matrix)))
        raise ValueError(
            f"Unsupported fitted point: {name} is not numerically SPD; "
            f"minimum eigenvalue={minimum:.3e}, required > 0. Imported coordinates were not refined."
        )
    return factor, skew / scale


def _build_fitted_snapshot(
    state: FittedState,
    design: FittedDesign,
    family: GLMMFamily,
    *,
    n_agq: int | None,
    settings: CalculationSettings,
    factorize: Callable[[sp.csc_matrix], SparseFactor] | None,
) -> FittedSnapshot:
    """Reuse owned parameters and rebuild their sparse factor when needed."""
    if not isinstance(design, FittedDesign):
        raise TypeError("design must be a FittedDesign instance.")
    theta, beta, u = state.theta, state.beta, state.u
    if theta.size == 0:
        raise ValueError("Full-state sensitivity requires at least one covariance parameter.")
    ops = design.random_effects
    if theta.size != ops.n_theta or beta.size != design.p or u.size != design.q:
        raise ValueError("Imported beta/u/theta shape mismatch for the fitted design.")
    if not all(bool(jnp.all(jnp.isfinite(v))) for v in (theta, beta, u)):
        raise ValueError("Imported beta/u/theta must be finite.")
    if design.q <= 0:
        raise ValueError("Full-state sensitivity requires random effects.")
    eta = design.X @ beta + ops.apply_z(ops.apply_lambda(theta, u)) + design.offset
    working = working_state(
        family_name=family.name, eta=eta, obs_weights=likelihood_weights(design, design.weights),
        y=design.response.y, settings=settings,
    )
    if not bool(jnp.all(jnp.isfinite(working.effective_curvature))):
        raise ValueError("Non-finite fitted working curvature.")
    effective = np.asarray(working.effective_curvature)
    factor_matches = (
        state.factor is not None
        and cast(jax.Array, state.factor_curvature).shape == effective.shape
        and np.allclose(cast(jax.Array, state.factor_curvature), effective,
                        rtol=settings.factor_roundoff_multiplier*np.finfo(np.float64).eps, atol=0.0)
    )
    snapshot = FittedSnapshot(state, design, working, family, n_agq=n_agq, settings=settings)
    threshold = max(settings.factor_consistency_tolerance,
                    settings.factor_roundoff_multiplier * float(np.finfo(np.float64).eps))
    residual = None
    needs_factor = not factor_matches
    if factor_matches:
        residual = factor_residual(snapshot)
        needs_factor = not np.isfinite(residual) or residual > threshold
    if needs_factor:
        U = ops.export_design(theta)
        if factorize is None:
            raise ValueError("A factorization function is required for missing or changed fitted factors.")
        Hu = sp.eye(design.q, format="csc") + U.T @ sp.diags(effective) @ U
        state = state.with_factor(factorize(Hu.tocsc()), working.effective_curvature)
        snapshot = replace(snapshot, state=state)
        residual = factor_residual(snapshot)
    assert residual is not None
    snapshot = replace(snapshot, factor_residual=residual)
    if not snapshot.outer_includes_beta:
        snapshot = replace(snapshot, inner_system=_prepare_inner_system(snapshot))
    return snapshot


def _prepare_inner_system(snapshot: FittedSnapshot) -> InnerSystem:
    """Assemble fixed-effect Schur blocks once, without fitting parameters."""
    ops = snapshot.ops
    X = snapshot.design.X
    WX = snapshot.working_state.effective_curvature[:, None] * X
    H_beta_beta = X.T @ WX
    R = ops.apply_lambda_t(snapshot.state.theta, ops.apply_z_transpose(WX))
    Hu_inv_R = solve_hu(snapshot.state.theta, snapshot.working_state.effective_curvature, R, snapshot)
    name = f"inner beta Schur Hessian ({fitted_branch(snapshot)})"
    beta_schur_cholesky, asymmetry = _factor_symmetric_block(H_beta_beta - R.T @ Hu_inv_R, name=name)
    return InnerSystem(Hu_inv_R=Hu_inv_R, beta_schur_cholesky=beta_schur_cholesky, hessian_asymmetry=asymmetry)


def _prepare_outer_linearization(snapshot: FittedSnapshot) -> OuterLinearization:
    """Differentiate explicit coordinates, then eliminate their inner response."""
    state = snapshot.state
    beta, u, theta = state.beta, state.u, state.theta
    weights_raw, offsets = snapshot.design.weights, snapshot.design.offset
    p = snapshot.design.p
    nagq1 = snapshot.outer_includes_beta

    def negative_inner(theta: jax.Array, beta: jax.Array) -> jax.Array:
        return -inner_equations(theta, beta, u, weights_raw, snapshot, offset=offsets)

    if nagq1:
        theta_partial, beta_partial = jax.jit(jax.jacfwd(negative_inner, argnums=(0, 1)))(theta, beta)
        inner_outer = solve_hu(
            theta, cast(jax.Array, state.factor_curvature),
            jnp.concatenate((beta_partial, theta_partial), axis=1), snapshot,
        )
    else:
        partials = jax.jit(jax.jacfwd(lambda theta: negative_inner(theta, beta)))(theta)
        beta_outer, u_outer = cast(InnerSystem, snapshot.inner_system).solve_block_system(
            partials[:p], partials[p:], snapshot,
        )
        inner_outer = jnp.concatenate((beta_outer, u_outer), axis=0)

    def G_out(theta: jax.Array, beta: jax.Array, u: jax.Array, weights: jax.Array) -> jax.Array:
        return outer_equation(theta, beta, u, weights, snapshot, offset=offsets)

    H_out_theta, H_out_beta, H_out_u, S_out_weights = jax.jit(jax.jacrev(
        G_out, argnums=(0, 1, 2, 3),
    ))(theta, beta, u, weights_raw)
    H_out_in = H_out_u if nagq1 else jnp.concatenate((H_out_beta, H_out_u), axis=1)
    H_profile = (jnp.concatenate((H_out_beta, H_out_theta), axis=1) if nagq1 else H_out_theta)
    H_profile = H_profile + H_out_in @ inner_outer
    name = f"Profiled outer Hessian ({fitted_branch(snapshot)})"
    profile_cholesky, asymmetry = _factor_symmetric_block(H_profile, name=name)
    return OuterLinearization(
        profile_cholesky=profile_cholesky,
        dPsi_in_dPsi_out=inner_outer, H_out_in=H_out_in,
        S_out_weights=S_out_weights,
        hessian_asymmetry=asymmetry,
    )


def prepare_fitted_baseline(
    state: FittedState,
    design: FittedDesign,
    family: GLMMFamily,
    *,
    n_agq: int | None = None,
    settings: CalculationSettings,
    factorize: Callable[[sp.csc_matrix], SparseFactor] | None = None,
) -> FittedBaseline:
    """Prepare the fixed factors and equation linearization once."""
    snapshot = _build_fitted_snapshot(
        state, design, family, n_agq=n_agq,
        settings=settings, factorize=factorize,
    )
    profile = _prepare_outer_linearization(snapshot)
    for name, value in (
        ("profile_cholesky", profile.profile_cholesky),
        ("dPsi_in_dPsi_out", profile.dPsi_in_dPsi_out),
        ("H_out_in", profile.H_out_in),
        ("S_out_weights", profile.S_out_weights),
    ):
        if not bool(jnp.all(jnp.isfinite(value))):
            raise ValueError(f"Non-finite prepared derivative block {name}.")
    return FittedBaseline(snapshot, profile)
