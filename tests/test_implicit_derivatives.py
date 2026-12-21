"""Analytic derivatives through a retained callback solve."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from nudge.runtime import configure
from nudge.sensitivity.implicit_derivatives import directional_derivatives

configure()


def test_callback_solve_retains_live_matrix_derivatives_through_seven():
    w0 = jnp.array([.3])
    z0 = -jnp.log1p(w0) - 2. / (1. + w0)
    dw, do = jnp.array([-.11]), jnp.zeros(1)
    calls = []

    def retained(_, rhs):
        def callback(value):
            calls.append(1)
            return np.asarray(value / 1.3, dtype=np.float64)
        return jax.pure_callback(callback, jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
                                 rhs, vmap_method="sequential")

    def equation(z, inputs):
        w = inputs["weights"]
        inverse = jax.lax.custom_linear_solve(
            lambda v: (1. + w) * v, jnp.array([2.]), retained, retained, symmetric=True,
        )
        return z + jnp.log1p(w) + inverse

    result = directional_derivatives(equation, lambda rhs: rhs,
                                    (z0, {"weights": w0, "offsets": jnp.zeros(1)}),
                                    {"weights": dw, "offsets": do}, order=7)
    expected = [float(dw[0])**k * (
        (-1)**k * math.factorial(k - 1) / 1.3**k
        + (-1)**(k + 1) * 2. * math.factorial(k) / 1.3**(k + 1)
    ) for k in range(1, 8)]
    np.testing.assert_allclose(result[:, 0], expected, rtol=2e-10, atol=2e-13)
    assert calls
