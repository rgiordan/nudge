"""Independent Decimal polynomial-root oracle for small native mixed fits.

Newton solves the whole truncated polynomial system, including a live dense
Jacobian at each iteration. No JAX, production equations or retained factors
are used. Coefficients use 60 decimal digits, not seventh finite differences.
"""

from decimal import Decimal, localcontext
import math

import numpy as np
import scipy.sparse as sp


class Polynomial:
    def __init__(self, values, order):
        if isinstance(values, Polynomial):
            values = values.c
        elif not isinstance(values, (tuple, list)):
            values = [values]
        self.c = [value if isinstance(value, Decimal) else Decimal(str(value)) for value in values]
        self.c += [Decimal(0)] * (order + 1 - len(self.c))
        self.order = order

    def cast(self, value):
        return value if isinstance(value, Polynomial) else Polynomial(value, self.order)

    def __add__(self, other):
        other = self.cast(other)
        return Polynomial([a + b for a, b in zip(self.c, other.c, strict=True)], self.order)

    __radd__ = __add__

    def __neg__(self):
        return Polynomial([-a for a in self.c], self.order)

    def __sub__(self, other):
        return self + -self.cast(other)

    def __rsub__(self, other):
        return self.cast(other) + -self

    def __mul__(self, other):
        other = self.cast(other)
        return Polynomial([sum((self.c[j] * other.c[k - j] for j in range(k + 1)), Decimal(0))
                           for k in range(self.order + 1)], self.order)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.cast(other)
        out = []
        for k in range(self.order + 1):
            out.append((self.c[k] - sum((other.c[j] * out[k - j] for j in range(1, k + 1)),
                                        Decimal(0))) / other.c[0])
        return Polynomial(out, self.order)

    def __rtruediv__(self, other):
        return self.cast(other) / self

    def exp(self):
        out = [self.c[0].exp()]
        for k in range(1, self.order + 1):
            out.append(sum((Decimal(j) * self.c[j] * out[k - j] for j in range(1, k + 1)),
                           Decimal(0)) / Decimal(k))
        return Polynomial(out, self.order)

    def log(self):
        derivative = Polynomial([Decimal(j) * self.c[j] for j in range(1, self.order + 1)]
                                + [Decimal(0)], self.order) / self
        return Polynomial([self.c[0].ln()] + [derivative.c[j - 1] / Decimal(j)
                                             for j in range(1, self.order + 1)], self.order)


def dense_solve(matrix, rhs):
    """Pivoted Gaussian elimination in the polynomial ring."""
    a = [list(row) for row in matrix]
    b = list(rhs)
    n = len(b)
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k].c[0]))
        a[k], a[pivot] = a[pivot], a[k]
        b[k], b[pivot] = b[pivot], b[k]
        for i in range(k + 1, n):
            ratio = a[i][k] / a[k][k]
            for j in range(k + 1, n):
                a[i][j] = a[i][j] - ratio * a[k][j]
            b[i] = b[i] - ratio * b[k]
    out = [None] * n
    for i in range(n - 1, -1, -1):
        out[i] = (b[i] - sum((a[i][j] * out[j] for j in range(i + 1, n)), 0)) / a[i][i]
    return out


def reference_inputs(model):
    """Read raw imported designs and responses, independently of sensitivity."""
    design = model.bundle.design
    zt = design.Zt
    Z = sp.csc_matrix((zt.data, zt.indices, zt.indptr), shape=(zt.n_rows, zt.n_cols)).toarray().T
    if design.p == 2:
        assert model.bundle.family.name == 'gaussian' and design.q == 8
        np.testing.assert_array_equal(design.X[:, 0], 1)
        x = np.asarray(design.X[:, 1])
        group = np.argmax(Z[:, ::2], axis=1)
        expected = np.zeros_like(Z)
        expected[np.arange(len(group)), 2*group] = 1
        expected[np.arange(len(group)), 2*group+1] = x
        np.testing.assert_array_equal(Z, expected)
        lt = design.Lambdat
        # Lambda = blockdiag([[theta0,0],[theta1,theta2]]); validate the
        # imported sparse layout independently before using its closed form.
        np.testing.assert_array_equal(lt.indptr, [0, 1, 3, 4, 6, 7, 9, 10, 12])
        np.testing.assert_array_equal(lt.indices, [0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7])
        np.testing.assert_array_equal(design.Lind, np.tile([0, 1, 2], 4))
        return dict(family='gaussian', nagq=model.bundle.fit.n_agq, structure='correlated',
                    group=group, x=x, q=design.q, y=np.asarray(design.response.y),
                    w=np.asarray(design.weights), o=np.asarray(design.offset))
    assert design.p == 1 and np.array_equal(np.asarray(design.X), np.ones((design.n_obs, 1)))
    np.testing.assert_array_equal(np.sum(Z, axis=1), 1)
    assert np.all((Z == 0) | (Z == 1)) and np.all(np.asarray(design.Lind) == 0)
    lt = design.Lambdat
    np.testing.assert_array_equal(lt.indices, np.arange(design.q))
    response = design.response
    if model.bundle.family.name == 'binomial':
        counts = np.asarray(model.bundle.model_frame.iloc[:, 0].tolist(), dtype=float)
        trials = counts.sum(axis=1)
        y = np.divide(counts[:, 0], trials, out=np.zeros(len(trials)), where=trials > 0)
    else:
        y = np.asarray(response.y)
        trials = np.ones(design.n_obs)
    return dict(family=model.bundle.family.name, nagq=model.bundle.fit.n_agq,
                group=np.argmax(Z, axis=1), q=design.q, y=y, trials=trials,
                w=np.asarray(design.weights), o=np.asarray(design.offset))


def equations(Psi, w, o, data):
    """Explicit likelihood and Laplace score formulas for diagonal Hu."""
    if data.get('structure') == 'correlated':
        return correlated_gaussian_equations(Psi, w, o, data)
    beta, u, theta = Psi[0], Psi[1:-1], Psi[-1]
    q, family = data['q'], data['family']
    score = [beta.cast(0) for _ in range(q)]
    curvature = [beta.cast(0) for _ in range(q)]
    curvature_eta = [beta.cast(0) for _ in range(q)]
    pwrss = sum((value * value for value in u), 0)
    for i, group in enumerate(data['group']):
        eta = beta + theta * u[group] + o[i]
        if family == 'gaussian':
            mu, variance, third = eta, beta.cast(1), beta.cast(0)
            pwrss = pwrss + w[i] * (data['y'][i] - eta) * (data['y'][i] - eta)
        elif family == 'poisson':
            mu = eta.exp()
            variance, third = mu, mu
        else:
            mu = 1 / (1 + (-eta).exp())
            variance = mu * (1 - mu)
            third = variance * (1 - 2 * mu)
        effective = w[i] * data['trials'][i]
        score[group] = score[group] + effective * (data['y'][i] - mu)
        curvature[group] = curvature[group] + effective * variance
        curvature_eta[group] = curvature_eta[group] + effective * third
    hu = [1 + theta * theta * v for v in curvature]
    inner_u = [value - theta * s for value, s in zip(u, score, strict=True)]
    direct_theta = -2 * sum((value * s for value, s in zip(u, score, strict=True)), 0)
    if family == 'gaussian':
        outer = direct_theta * len(w) / pwrss + sum((2 * theta * v / h
                                                    for v, h in zip(curvature, hu, strict=True)), 0)
        return [-sum(score, 0)] + inner_u + [outer]
    laplace_beta = sum((theta * theta * v / h for v, h in zip(curvature_eta, hu, strict=True)), 0)
    laplace_u = [theta * theta * theta * v / h for v, h in zip(curvature_eta, hu, strict=True)]
    laplace_theta = sum(((2 * theta * v + theta * theta * value * ve) / h
                         for value, v, ve, h in zip(u, curvature, curvature_eta, hu, strict=True)), 0)
    u_theta_rhs = [s - theta * value * v for s, value, v in zip(score, u, curvature, strict=True)]
    if data['nagq'] == 1:
        u_beta = [-theta * v / h for v, h in zip(curvature, hu, strict=True)]
        u_theta = [r / h for r, h in zip(u_theta_rhs, hu, strict=True)]
        beta_outer = (-2 * sum(score, 0) + laplace_beta
                      + sum((l * value for l, value in zip(laplace_u, u_beta, strict=True)), 0))
        theta_outer = direct_theta + laplace_theta + sum((l * value for l, value in zip(laplace_u, u_theta, strict=True)), 0)
        return inner_u + [beta_outer, theta_outer]
    K = [[beta.cast(0) for _ in range(q + 1)] for _ in range(q + 1)]
    K[0][0] = sum(curvature, 0)
    for g in range(q):
        K[0][g + 1] = K[g + 1][0] = theta * curvature[g]
        K[g + 1][g + 1] = hu[g]
    rhs = [-sum((value * v for value, v in zip(u, curvature, strict=True)), 0)] + u_theta_rhs
    inner_theta = dense_solve(K, rhs)
    outer = (direct_theta + laplace_theta + laplace_beta * inner_theta[0]
             + sum((l * value for l, value in zip(laplace_u, inner_theta[1:], strict=True)), 0))
    return [-sum(score, 0)] + inner_u + [outer]


def correlated_gaussian_equations(Psi, w, o, data):
    """Full Gaussian ML score using explicit bivariate Hu inverses."""
    beta, u, theta = Psi[:2], Psi[2:-3], Psi[-3:]
    zero = beta[0].cast(0)
    hu = [[zero+1, zero, zero+1] for _ in range(data['q']//2)]
    inner_beta, inner_u = [zero, zero], list(u)
    direct_theta = [zero, zero, zero]
    pwrss = sum((value*value for value in u), 0)
    rows = []
    for i, (group, x) in enumerate(zip(data['group'], data['x'], strict=True)):
        a, b = theta[0] + x*theta[1], x*theta[2]
        residual = data['y'][i] - beta[0] - x*beta[1] - a*u[2*group] - b*u[2*group+1] - o[i]
        score = w[i]*residual
        pwrss = pwrss + score*residual
        inner_beta = [inner_beta[0] - score, inner_beta[1] - x*score]
        inner_u[2*group] = inner_u[2*group] - a*score
        inner_u[2*group+1] = inner_u[2*group+1] - b*score
        direct_theta = [direct_theta[0] - 2*score*u[2*group],
                        direct_theta[1] - 2*x*score*u[2*group],
                        direct_theta[2] - 2*x*score*u[2*group+1]]
        h00, h01, h11 = hu[group]
        hu[group] = [h00 + w[i]*a*a, h01 + w[i]*a*b, h11 + w[i]*b*b]
        rows.append((group, x, a, b, w[i]))
    inverses = [(h11/(h00*h11-h01*h01), -h01/(h00*h11-h01*h01), h00/(h00*h11-h01*h01))
                for h00, h01, h11 in hu]
    trace = [zero, zero, zero]
    for group, x, a, b, weight in rows:
        h00, h01, h11 = inverses[group]
        first, second = h00*a + h01*b, h01*a + h11*b
        trace = [trace[0] + 2*weight*first,
                 trace[1] + 2*weight*x*first, trace[2] + 2*weight*x*second]
    outer = [len(w)*direct/pwrss + value for direct, value in zip(direct_theta, trace, strict=True)]
    return inner_beta + inner_u + outer


def polynomial_root(initial, w, o, data, *, residual_level=None):
    """Newton on all coefficients; its matrix varies with the current path."""
    Psi = list(initial)
    epsilon = Decimal('1e-25')
    for _ in range(12):
        values = equations(Psi, w, o, data)
        if residual_level is not None:
            values = [value - level for value, level in zip(values, residual_level, strict=True)]
        if max(abs(c) for value in values for c in value.c) < Decimal('1e-40'):
            return Psi
        columns = []
        for j in range(len(Psi)):
            plus, minus = list(Psi), list(Psi)
            plus[j], minus[j] = Psi[j] + epsilon, Psi[j] - epsilon
            gp, gm = equations(plus, w, o, data), equations(minus, w, o, data)
            columns.append([(a - b) / (2 * epsilon) for a, b in zip(gp, gm, strict=True)])
        jacobian = [[column[i] for column in columns] for i in range(len(Psi))]
        update = dense_solve(jacobian, [-value for value in values])
        Psi = [value + delta for value, delta in zip(Psi, update, strict=True)]
    raise AssertionError('Independent 60-digit polynomial root did not converge.')


def derivative_reference(model, dw, do, order=7, dy=None):
    """Derivatives along weights, offsets and optional responses (binomial: successes)."""
    data = reference_inputs(model)
    fitted = model.bundle.fit
    coordinates = np.concatenate((fitted.beta, fitted.u, fitted.theta))
    with localcontext() as context:
        context.prec = 60
        Psi = [Polynomial(value, order) for value in coordinates]
        w = [Polynomial([value, delta], order) for value, delta in zip(data['w'], dw, strict=True)]
        o = [Polynomial([value, delta], order) for value, delta in zip(data['o'], do, strict=True)]
        baseline_data = data
        if dy is not None:
            # Reference responses are per trial; public response directions count successes.
            trials = data.get('trials', np.ones(len(data['y'])))
            data = dict(data, y=[Polynomial([value, delta / scale], order) for value, delta, scale
                                 in zip(data['y'], dy, np.where(trials > 0, trials, 1.), strict=True)])
        # Imported fits are approximate roots. Match their exact point for the
        # derivative comparison and report the discrepancy to an actual root.
        baseline_values = equations(Psi, [Polynomial(v, order) for v in baseline_data['w']],
                                    [Polynomial(v, order) for v in baseline_data['o']], baseline_data)
        levels = [Polynomial(value.c[0], order) for value in baseline_values]
        solution = polynomial_root(Psi, w, o, data, residual_level=levels)
        zero_order = [Polynomial(v, 0) for v in coordinates]
        exact_root = polynomial_root(zero_order, [Polynomial(v, 0) for v in baseline_data['w']],
                                     [Polynomial(v, 0) for v in baseline_data['o']], baseline_data)
        if data.get('structure') == 'correlated':
            betas, u, thetas = solution[:2], solution[2:-3], solution[-3:]
            beta, theta = betas[0], thetas[0]
            b = [value for g in range(len(u)//2) for value in
                 (thetas[0]*u[2*g], thetas[1]*u[2*g] + thetas[2]*u[2*g+1])]
        else:
            beta, u, theta = solution[0], solution[1:-1], solution[-1]
            betas, thetas = [beta], [theta]
            b = [theta * value for value in u]
        target = beta.exp() + theta.log() + w[0] * o[1]
        if data['family'] == 'gaussian':
            residuals = ([data['y'][i] - betas[0] - data['x'][i]*betas[1]
                          - b[2*g] - data['x'][i]*b[2*g+1] - o[i]
                          for i, g in enumerate(data['group'])]
                         if data.get('structure') == 'correlated' else
                         [data['y'][i] - beta - b[g] - o[i] for i, g in enumerate(data['group'])])
            scale = (sum((weight * value * value for weight, value in zip(w, residuals, strict=True)), 0)
                     + sum((value * value for value in u), 0)) / len(w)
            target = target + scale.log() / 2
        def actual_derivatives(values):
            return np.array([[float(value.c[k] * Decimal(math.factorial(k))) for value in values]
                             for k in range(1, order + 1)])
        return dict(beta=actual_derivatives(betas), u=actual_derivatives(u),
                    theta=actual_derivatives(thetas), b=actual_derivatives(b),
                    target=actual_derivatives([target])[:, 0],
                    stationarity=np.array([float(value.c[0]) for value in baseline_values]),
                    root_difference=np.array([float(value.c[0]) for value in exact_root]) - coordinates)


def dense_jacobian_reference(model):
    """60-digit centered state partials of the independent equations."""
    data = reference_inputs(model)
    fit = model.bundle.fit
    with localcontext() as context:
        context.prec = 60
        Psi = [Polynomial(value, 0) for value in np.concatenate((fit.beta, fit.u, fit.theta))]
        w, o = ([Polynomial(value, 0) for value in data[name]] for name in ('w', 'o'))
        epsilon = Decimal('1e-25')
        columns = []
        for j in range(len(Psi)):
            plus, minus = list(Psi), list(Psi)
            plus[j], minus[j] = Psi[j] + epsilon, Psi[j] - epsilon
            gp, gm = equations(plus, w, o, data), equations(minus, w, o, data)
            columns.append([float((a.c[0]-b.c[0])/(2*epsilon)) for a, b in zip(gp, gm, strict=True)])
        return np.asarray(columns).T
