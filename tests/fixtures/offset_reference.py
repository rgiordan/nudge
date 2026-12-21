"""Independent ordinary-branch equations for numerical derivative references."""

import jax
import jax.numpy as jnp
import numpy as np

def dense_offset_equation(prepared):
    """Test-only ordinary-branch equations; no production derivative helpers."""
    import scipy.sparse as sp

    design = prepared.bundle.design
    snapshot = prepared._baseline.snapshot
    X = jnp.asarray(design.X, dtype=jnp.float64)
    zt = design.Zt
    Z = jnp.asarray(sp.csc_matrix(
        (np.asarray(zt.data), np.asarray(zt.indices), np.asarray(zt.indptr)),
        shape=(zt.n_rows, zt.n_cols),
    ).toarray().T)
    lt = design.Lambdat
    row = jnp.asarray(lt.indices, dtype=jnp.int32)
    col = jnp.asarray(np.repeat(np.arange(lt.n_cols), np.diff(lt.indptr)), dtype=jnp.int32)
    lind = jnp.asarray(design.Lind, dtype=jnp.int32)
    n, p, q = int(X.shape[0]), int(X.shape[1]), int(Z.shape[1])
    w0 = jnp.asarray(snapshot.design.weights, dtype=jnp.float64)
    family = snapshot.family.name
    gaussian = family == "gaussian"
    nagq1 = not gaussian and snapshot.n_agq == 1
    dof = n
    # Decode original model-frame values independently of production normalization.
    column = prepared.bundle.model_frame.iloc[:, 0]
    if hasattr(column.dtype, "categories"):
        raw = np.asarray(column.cat.codes != 0, dtype=float)
    else:
        raw = np.asarray(column.tolist(), dtype=float)
    trial_weights = False
    if family == "binomial" and raw.ndim == 2:
        y = jnp.asarray(raw[:, 0])
        trials = jnp.asarray(raw.sum(axis=1))
    elif family == "binomial" and not np.all((raw == 0) | (raw == 1)):
        trials = jnp.asarray(design.weights)
        y = jnp.asarray(raw) * trials
        trial_weights = True
    else:
        y = jnp.asarray(raw)
        trials = jnp.ones_like(w0)

    def covariance_factor(theta):
        return jnp.zeros((q, q), dtype=jnp.float64).at[row, col].add(theta[lind]).T

    def random_effects(Psi):
        return covariance_factor(Psi[p + q:]) @ Psi[p:p + q]

    def terms(a, c, offset, w, y=y):
        beta, u, theta = (c[:p], a, c[p:]) if nagq1 else (a[:p], a[p:], c)
        B = Z @ covariance_factor(theta)
        eta = X @ beta + B @ u + offset
        if gaussian:
            D = jnp.sum(w * (y - eta)**2) + u @ u
            curvature = w
        elif family == "poisson":
            mu = jnp.exp(eta)
            D = 2 * jnp.sum(w * (mu - y * eta)) + u @ u
            curvature = w * mu
        else:
            case_w = jnp.ones_like(w) if trial_weights else w
            mu = jax.nn.sigmoid(eta)
            D = 2 * jnp.sum(case_w * (trials * jnp.logaddexp(0., eta) - y * eta)) + u @ u
            curvature = case_w * trials * mu * (1 - mu)
        H = jnp.eye(q) + B.T @ (curvature[:, None] * B)
        correction = jnp.linalg.slogdet(H)[1]
        return D, correction

    def conditional(a, c, offset, w, y):
        return terms(a, c, offset, w, y)[0]

    def correction(a, c, offset, w, y):
        return terms(a, c, offset, w, y)[1]

    def outer_base(a, c, offset, w, y):
        D = conditional(a, c, offset, w, y)
        return dof * jnp.log(D / dof) if gaussian else D

    def equation(Psi, offset, weights=None, responses=None):
        # responses: model-frame response, binomial successes with trials fixed.
        w = w0 if weights is None else weights
        r = y if responses is None else responses
        beta, u, theta = Psi[:p], Psi[p:p + q], Psi[p + q:]
        a, c = (u, jnp.concatenate([beta, theta])) if nagq1 else (jnp.concatenate([beta, u]), theta)
        inner_grad = jax.grad(conditional, argnums=0)
        g = inner_grad(a, c, offset, w, r)
        P = (jax.grad(outer_base, 1)(a, c, offset, w, r)
             + jax.grad(correction, 1)(a, c, offset, w, r))
        if not gaussian:
            K = jax.jacfwd(inner_grad, 0)(a, c, offset, w, r)
            E = jax.jacfwd(inner_grad, 1)(a, c, offset, w, r)
            inner_outer = -jnp.linalg.solve(K, E)
            P = P + jax.grad(correction, 0)(a, c, offset, w, r) @ inner_outer
        return jnp.concatenate([g, P])

    equation.responses = y

    return equation, random_effects
