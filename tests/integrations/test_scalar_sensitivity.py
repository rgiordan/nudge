"""Scalar adjoint sensitivities."""

import jax.numpy as jnp
import pytest
import numpy as np

import nudge
from nudge.sensitivity.baseline import FittedBaseline
from tests.fixtures.higher_order_models import make_higher_order_model, joint_path, composed_target
from tests.fixtures.directional_reference import derivative_reference


def test_binomial_nagq0_scalar_adjoint_and_combined_direction_match_series(monkeypatch):
    import nudge.sensitivity.derivatives as derivatives
    import nudge.sensitivity.target_projection as target_projection

    model, _, _ = make_higher_order_model("binomial", 0)
    target = (composed_target(model) + model.custom_target(
        lambda v: .1 * jnp.dot(v["b"], v["b"]), label="mode norm",
    )).named("exp+log+direct inputs+mode norm")
    dw, do, change = joint_path(model)

    def unused_modes(*args, **kwargs):
        raise AssertionError("scalar query computed separate model-scale mode derivatives")

    monkeypatch.setattr(target_projection, "project_mode_first", unused_modes)
    monkeypatch.setattr(target_projection, "project_mode_mixed", unused_modes)
    factor = model._baseline.snapshot.state.factor
    transpose = FittedBaseline.solve_transpose
    solve = FittedBaseline.solve
    solves = []
    def tracked_transpose(baseline, rhs):
        solves.append("transpose")
        return transpose(baseline, rhs)
    def tracked_solve(baseline, rhs):
        solves.append("forward")
        return solve(baseline, rhs)
    monkeypatch.setattr(FittedBaseline, "solve_transpose", tracked_transpose)
    monkeypatch.setattr(FittedBaseline, "solve", tracked_solve)
    with monkeypatch.context() as adjoint_only:
        def no_forward_columns(*args, **kwargs):
            raise AssertionError("scalar adjoint constructed forward casewise columns")
        adjoint_only.setattr(derivatives, "first_state_derivatives", no_forward_columns)
        selected = model.sensitivity(target=target, rows=np.arange(model.design.n_obs))
        assert solves == ["transpose"]
        cached_adjoint = target._derivatives.adjoint
        solves.clear()
        with monkeypatch.context() as all_case_adjoint:
            all_case_adjoint.setattr(derivatives, "linearize_case_weights", no_forward_columns)
            all_rows = model.sensitivity(target=target)
        first = model.effect(change, target=target).iloc[0]['first_order_change']
        assert solves == []
        assert target._derivatives.adjoint is cached_adjoint
    np.testing.assert_allclose(all_rows['derivative'], selected['derivative'], rtol=2e-9, atol=2e-11)
    series = model.derivatives(change, order=2, target=target)
    reference = derivative_reference(model, dw, do, order=2)
    b0 = model._state.theta[0] * model._state.u
    b1, b2 = reference["b"]
    reference["target"] += .2 * np.array([b0 @ b1, b1 @ b1 + b0 @ b2])
    np.testing.assert_allclose(series.target, reference['target'], rtol=3e-8, atol=2e-11)
    assert first == pytest.approx(series.target[0], rel=2e-9, abs=2e-11)

    prediction = model.effect(change, target=target, order=2).iloc[0]
    assert prediction["first_order_change"] == pytest.approx(reference["target"][0], rel=3e-8, abs=2e-11)
    assert prediction["second_order_correction"] == pytest.approx(reference["target"][1] / 2, rel=3e-8, abs=2e-11)
    expected_change = reference["target"][0] + reference["target"][1] / 2
    assert prediction["predicted_change"] == pytest.approx(expected_change, rel=3e-8, abs=2e-11)
    assert prediction["predicted_value"] == pytest.approx(series.target_value + expected_change, rel=3e-8, abs=2e-11)
    assert prediction["result_type"] == "taylor_prediction"
    solves.clear()
    curvature = model.curvature(change, target=target).loc[0, "mixed_second_derivative"]
    assert solves == ["forward"]
    np.testing.assert_allclose(curvature, reference["target"][1], rtol=3e-8, atol=2e-11)
    solves.clear()
    matrix = model.curvature_matrix(dw[None, :], target=target, offset_directions=do[None, :])
    assert solves == ["forward"]
    np.testing.assert_allclose(matrix, [[reference["target"][1]]], rtol=3e-8, atol=2e-11)
    assert model._baseline.snapshot.state.factor is factor
