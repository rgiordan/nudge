"""Scalar target projection and batched weight curvature."""

import gc
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.fixtures.sensitivity_models import make_sensitivity_model

import nudge
from tests.fixtures.higher_order_models import make_higher_order_model, joint_path, composed_target


def test_norm_curvature_across_batches(monkeypatch):
    model, _, _ = make_sensitivity_model("binomial", 1, representation="binary", structure="crossed")
    assert model.theta.size == 2
    directions = np.random.default_rng(82).normal(size=(3, model.design.n_obs))
    public = nudge.compute_second_order_sensitivity(model, weight_directions=directions)
    theta = np.asarray(model.theta)
    gradient = theta / np.linalg.norm(theta)
    hessian = (np.eye(2) - np.outer(gradient, gradient)) / np.linalg.norm(theta)
    tangent = np.asarray(public.first.theta)
    transformation = np.einsum("ki,ij,kj->k", tangent, hessian, tangent)
    assert np.max(np.abs(transformation)) > 1e-6
    expected = np.asarray(public.second.theta) @ gradient + transformation

    import nudge.sensitivity.target_projection as target_projection

    def unused_modes(*args, **kwargs):
        raise AssertionError("compiled target query computed separate model-scale mode derivatives")

    monkeypatch.setattr(target_projection, "project_mode_first", unused_modes)
    monkeypatch.setattr(target_projection, "project_mode_mixed", unused_modes)
    import nudge.sensitivity.derivatives as derivatives
    monkeypatch.setattr(derivatives, "linearize_offsets", lambda *args:
                        pytest.fail("weight-only compiled query differentiated offsets"))
    target = model.custom_target(
        lambda v: jnp.linalg.norm(v["theta"]), label="norm")
    prepared_target = target._derivatives
    traced_adjoint = jax.jit(lambda multiplier: prepared_target.adjoint * multiplier)(1.)
    assert not isinstance(prepared_target.adjoint, jax.core.Tracer)
    np.testing.assert_allclose(traced_adjoint,
                               model._baseline.solve_transpose(prepared_target.gradients[0]),
                               rtol=1e-12, atol=1e-12)
    query = nudge.TargetCurvature(model, target, batch_size=2)
    assert target._derivatives is prepared_target
    assert nudge.TargetCurvature(model, target, batch_size=2)._query is query._query
    first, second = query.evaluate(directions)
    np.testing.assert_allclose(first, tangent @ gradient, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(second, expected, rtol=1e-8, atol=1e-10)

    general = target + model.custom_target(
        lambda v: .1 * jnp.dot(v["b"], v["b"]) + v["weights"][0]**2 + v["weights"][0]*v["offsets"][1],
        label="mode and direct input terms")
    b0 = model.state()["b"]
    b1, b2 = public.first.b, public.second.b
    w0, o1 = float(model.design.weights[0]), float(model.design.offset[1])
    general_first, general_second = nudge.TargetCurvature(model, general, batch_size=2).evaluate(directions)
    np.testing.assert_allclose(general_first, first + .2 * (b1 @ b0) + (2*w0 + o1)*directions[:, 0],
                               rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(general_second, expected + .2*(np.sum(b1*b1, axis=1) + b2 @ b0)
                               + 2*directions[:, 0]**2, rtol=1e-8, atol=1e-10)

    # Finite value/gradient, but no finite second derivative at the baseline.
    coordinate = float(model.theta[0])
    invalid = nudge.TargetCurvature(model, model.combine(lambda theta: (theta - coordinate)**1.5,
        model.target("theta", 0), label="nonfinite curvature"),
                                   batch_size=2)
    with pytest.raises(ValueError, match="Curvature results must be finite"):
        invalid.evaluate(directions)
    jax.clear_caches()


def test_query_owners_are_collectible_with_another_model_alive():
    """Compilation belongs to the released model, including callback factors."""
    retained, _, _ = make_higher_order_model('gaussian', 'ML')
    target = composed_target(retained)
    dw, do, change = joint_path(retained)
    original = retained.derivatives(change, order=2, target=target)
    factor = retained._baseline.snapshot.state.factor

    def release_one():
        model, _, _ = make_higher_order_model('gaussian', 'ML')
        output = composed_target(model)
        _, _, perturbation = joint_path(model)
        model.derivatives(perturbation, order=2, target=output)
        directions = .02 * np.stack([np.sin(np.arange(model.design.n_obs) + k) for k in (.2, .4, .7)])
        response = nudge.compute_directional_sensitivity(model, directions)
        mixed = nudge.compute_second_order_sensitivity(model, weight_directions=directions,
            offset_directions=.3 * directions, other_offset_directions=.2 * directions)
        kernel = model._baseline._second_order_response
        changed_mixed = nudge.compute_second_order_sensitivity(model, weight_directions=.7 * directions,
            offset_directions=.21 * directions, other_offset_directions=.14 * directions)
        assert model._baseline._second_order_response is kernel
        del kernel
        for part, scale in (("first", .7), ("other_first", .7), ("second", .7**2)):
            for name in ("beta", "u", "theta", "b"):
                np.testing.assert_allclose(getattr(getattr(changed_mixed, part), name),
                                           scale * getattr(getattr(mixed, part), name), rtol=2e-9, atol=2e-11)
        nudge.compute_offset_sensitivity(model, indices=[3, 1, 3])
        nudge.compute_casewise_sensitivity(model, [3, 1, 3])
        model.sensitivity(target=output, rows=[3, 1, 3])
        model.sensitivity(target=output)
        model.sensitivity(target=output, wrt="offsets")
        matrix = model.curvature_matrix(directions, target=output, offset_directions=.3 * directions)
        changed_matrix = model.curvature_matrix(.7 * directions, target=output, offset_directions=.21 * directions)
        np.testing.assert_allclose(changed_matrix, .7**2 * matrix, rtol=2e-9, atol=2e-11)
        repeated = nudge.compute_directional_sensitivity(model, .7 * directions)
        for name in ("beta", "u", "theta", "b"):
            np.testing.assert_allclose(getattr(repeated, name), .7 * getattr(response, name), rtol=2e-9, atol=2e-11)
        compiled = nudge.TargetCurvature(model, model.combine(jnp.exp, model.target("theta", 0), label="exp(theta)"), batch_size=2)
        expected = compiled.evaluate(directions)
        compiled.evaluate(changes=[perturbation])
        owners = (model, model._baseline, model._baseline.snapshot, model._baseline.snapshot.state.factor,
                  output, output._derivatives, compiled)
        references = [weakref.ref(owner) for owner in owners]
        del owners, perturbation, model, output
        gc.collect()
        assert references[0]() is None
        assert references[2]() is not None
        assert references[3]() is not None  # The compiled query owns its factor.
        actual = compiled.evaluate(.7 * directions)
        np.testing.assert_allclose(actual[0], .7 * expected[0], rtol=2e-9, atol=2e-11)
        np.testing.assert_allclose(actual[1], .7**2 * expected[1], rtol=2e-9, atol=2e-11)
        first, second = compiled.evaluate(np.empty((0, compiled.n)))
        assert first.shape == second.shape == (0,) and first.dtype == second.dtype == np.float64
        actual[0][:] = 0.; actual[1][:] = 0.
        for got, want in zip(compiled.evaluate(directions), expected, strict=True):
            np.testing.assert_allclose(got, want, rtol=2e-9, atol=2e-11)
        del compiled
        gc.collect()
        assert all(reference() is None for reference in references)
        return references

    references = release_one()
    gc.collect()
    assert all(reference() is None for reference in references)
    repeated = retained.derivatives(change, order=2, target=target)
    for name in ('beta', 'u', 'theta', 'b', 'target'):
        np.testing.assert_array_equal(getattr(repeated, name), getattr(original, name))
    assert retained._baseline.snapshot.state.factor is factor
