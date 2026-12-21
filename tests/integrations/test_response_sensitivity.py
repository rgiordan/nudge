"""Response (y) derivatives against dense references and native lme4 refits."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import nudge
from tests.fixtures.higher_order_models import BRANCHES, composed_target, make_higher_order_model
from tests.fixtures.offset_reference import dense_offset_equation
from tests.fixtures.sensitivity_models import make_sensitivity_model

jax.config.update("jax_enable_x64", True)


def _dense_response_problem(prepared):
    """Dense G(Psi, y), its state Jacobian and G_y, independent of production code."""
    snapshot = prepared._baseline.snapshot
    Psi, inputs = snapshot.point
    reference, modes = dense_offset_equation(prepared)
    inner = prepared.design.q if snapshot.outer_includes_beta else prepared.design.p + prepared.design.q
    scale = jnp.concatenate((jnp.full(inner, .5), jnp.ones(Psi.size - inner)))
    y = reference.responses

    def equation(state, responses):
        return scale * reference(state, inputs["offsets"], weights=inputs["weights"], responses=responses)

    A = np.asarray(jax.jacfwd(equation, 0)(Psi, y))
    G_y = np.asarray(jax.jacfwd(equation, 1)(Psi, y))
    return Psi, y, A, G_y, modes


@pytest.mark.parametrize("family,approximation,representation", [
    ("binomial", 1, "proportion"), ("binomial", 0, "binary"), ("poisson", 1, "cbind"),
])
def test_response_units_match_dense_reference(family, approximation, representation):
    prepared, frame, _ = make_sensitivity_model(family, approximation, representation)
    Psi, y, A, G_y, modes = _dense_response_problem(prepared)
    np.testing.assert_allclose(prepared._baseline.snapshot.point[1]["responses"], y, rtol=1e-12, atol=1e-12)
    response = np.linalg.solve(A, -G_y)
    p, q = prepared.design.p, prepared.design.q
    rows = np.array([5, 0, 5, 11])
    actual = nudge.compute_response_sensitivity(prepared, indices=rows)
    np.testing.assert_allclose(actual.beta, response[:p, rows].T, rtol=3e-5, atol=3e-7)
    np.testing.assert_allclose(actual.theta, response[p + q:, rows].T, rtol=3e-5, atol=3e-7)
    if family == "binomial":
        # Per success with trials fixed: proportions divide the per-trial derivative by trials.
        trials = np.asarray(prepared.design.response.trials)
        assert representation != "proportion" or np.any(trials > 1)
    target = prepared.target("fixed", "x")
    expected = response[1]
    np.testing.assert_allclose(prepared.sensitivity(target=target, wrt="responses", as_array=True),
                               expected, rtol=3e-5, atol=3e-7)
    change = prepared.response_change(rows=[3, 4], add=.5)
    effect = prepared.effect(change, target=target).iloc[0]
    np.testing.assert_allclose(effect["first_order_change"], .5 * (expected[3] + expected[4]),
                               rtol=3e-5, atol=3e-7)


def test_gaussian_residual_sd_includes_direct_response_dependence():
    prepared, _, _ = make_sensitivity_model("gaussian", "ML")
    Psi, y, A, G_y, modes = _dense_response_problem(prepared)
    p, q = prepared.design.p, prepared.design.q
    weights = jnp.asarray(prepared.design.weights)
    offsets = jnp.asarray(prepared.design.offset)
    X = jnp.asarray(prepared.design.X)
    Z = jnp.asarray(prepared.random_effect_design().toarray())

    def residual_sd(state, responses):
        beta, u = state[:p], state[p:p + q]
        residual = responses - X @ beta - Z @ modes(state) - offsets
        return jnp.sqrt((weights @ residual**2 + u @ u) / len(responses))

    h_state, h_y = jax.grad(residual_sd, argnums=(0, 1))(Psi, y)
    expected = np.asarray(h_y) - np.asarray(h_state) @ np.linalg.solve(A, G_y)
    target = prepared.target("residual_sd")
    actual = prepared.sensitivity(target=target, wrt="responses")
    assert set(actual["wrt"]) == {"responses"}
    np.testing.assert_allclose(actual["derivative"], expected, rtol=3e-5, atol=3e-7)
    assert np.max(np.abs(h_y)) > 1e-3  # The direct term matters for this target.


def test_response_changes_and_mappings():
    prepared, _, _ = make_higher_order_model("binomial", 1)
    trials = np.asarray(prepared.design.response.trials)
    change = prepared.change(response_deltas={0: 20., 1: -5.})  # Endpoints outside [0, trials].
    assert repr(change) == "Change(weight_rows=0, offset_rows=0, response_rows=2)"
    directions = change.directions()
    assert list(directions) == ["weights", "offsets", "responses"]
    np.testing.assert_array_equal(directions["responses"][:3], [20., -5., 0.])
    inputs = change.inputs()
    successes = np.asarray(prepared.bundle.model_frame.iloc[:, 0].tolist())[:, 0]
    np.testing.assert_allclose(inputs["responses"], successes + directions["responses"])
    assert inputs["responses"][0] > trials[0]
    with pytest.raises(ValueError, match="response_deltas"):
        prepared.change(response_deltas={0: np.inf})
    with pytest.raises(ValueError, match="wrt must be one of"):
        prepared.sensitivity(target=prepared.target("fixed", 0), wrt="y")
    value = prepared.custom_target(lambda v: v["responses"][0] / 10., label="first proportion")
    assert prepared.evaluate(value, change=change) == pytest.approx(inputs["responses"][0] / 10.)
    # A response-only change has no direct weight or offset motion.
    gradient = prepared.sensitivity(target=value, wrt="responses", as_array=True)
    np.testing.assert_allclose(gradient, np.eye(len(gradient))[0] / 10., atol=1e-12)


@pytest.mark.parametrize("family,approximation", [("gaussian", "ML"), ("binomial", 1), ("poisson", 0)])
def test_response_change_refit_replaces_formula_response(family, approximation, monkeypatch):
    """Integer count changes refit like a standard lme4 fit of the edited data."""
    model, frame, options = make_higher_order_model(family, approximation)
    refitter = nudge.WeightedRefitter.from_model(model, data=frame, control=options["control"])
    change = model.change(response_deltas={1: 1., 6: -1.}, offset_deltas={2: .1})
    import nudge.lme4.refitting as native
    raw_fit, seen = native.calls._fit_lme4_raw, []

    def audit(formula, family, **kwargs):
        seen.append(dict(formula=formula, weights=np.asarray(kwargs["r_weights"]),
                         continuous=kwargs["continuous_family"],
                         data=pd.DataFrame({name: np.asarray(kwargs["r_data"].rx2(name))
                                            for name in kwargs["r_data"].names})))
        return raw_fit(formula, family, **kwargs)

    monkeypatch.setattr(native.calls, "_fit_lme4_raw", audit)
    actual = refitter.fit(change)
    monkeypatch.undo()
    changed = np.asarray(model._baseline.snapshot.point[1]["responses"]) + change.directions()["responses"]
    trials = np.asarray(model.design.response.trials)
    (call,) = seen
    assert call["continuous"] == (family != "gaussian")
    if family == "binomial":
        assert call["formula"].startswith(".nudge_response ~")
        np.testing.assert_allclose(call["data"][".nudge_response"] * trials, changed, rtol=1e-12)
        np.testing.assert_allclose(call["weights"], np.asarray(model.design.weights) * trials, rtol=1e-12)
    else:
        assert call["formula"] == model.bundle.formula
        np.testing.assert_allclose(call["data"]["y"], changed, rtol=1e-12)
    expected_frame = frame.copy()
    if family == "binomial":
        expected_frame["successes"] = changed
        expected_frame["failures"] = trials - changed
    else:
        expected_frame["y"] = changed
    expected_frame["off"] = frame["off"] + change.directions()["offsets"]
    starts = dict(start_theta=model.theta)
    if model.n_agq == 1:
        starts["start_beta"] = model.state()["beta"]
    expected = nudge.fit_bundle(data=expected_frame, **options, **starts).fit
    for block in ("beta", "u", "theta"):
        np.testing.assert_allclose(getattr(actual, block), getattr(expected, block), rtol=1e-6, atol=1e-8)
    pd.testing.assert_frame_equal(refitter.data, frame)


def test_transformed_response_refit_is_rejected():
    frame = pd.DataFrame(dict(y=np.exp(np.linspace(-1, 1, 12)),
                              g=pd.Categorical(np.repeat(["a", "b", "c", "d"], 3))))
    model = nudge.prepare_sensitivity_model(formula="log(y) ~ 1 + (1 | g)", data=frame,
                                            family="gaussian", mode="ML")
    refitter = nudge.WeightedRefitter.from_model(model, data=frame)
    with pytest.raises(ValueError, match="transformed responses"):
        refitter.fit(model.response_change(rows=[0], add=.1))


@pytest.mark.slow
@pytest.mark.parametrize("family,approximation", BRANCHES)
def test_shrinking_response_native_refits(family, approximation):
    """Central differences of native refits approach first and second response derivatives."""
    model, frame, options = make_higher_order_model(family, approximation, fixed_slope=True)
    rows, sizes = [1, 6, 11], np.array([.6, -.4, .5])
    deltas = {row: float(size) for row, size in zip(rows, sizes, strict=True)}
    change = model.change(response_deltas=deltas)
    target = composed_target(model)
    predicted = model.derivatives(change, order=2, target=target)
    joint_glmm = model._baseline.snapshot.outer_includes_beta
    control = nudge.make_fit_control(family=options["family"], strict=True,
                                     optimizer="bobyqa" if joint_glmm else "nloptwrap",
                                     trust_region_tolerance=1e-8, pwrss_tolerance=1e-14)
    refitter = nudge.WeightedRefitter.from_model(model, data=frame, control=control)

    def refit(t):
        scaled = model.change(response_deltas={row: t * value for row, value in deltas.items()})
        fitted = refitter.fit(scaled)
        assert fitted.converged, dict(step=t, message=fitted.message)
        state = model.fit_state(fitted)
        value = model.evaluate(target, fit=fitted, change=scaled)
        return np.concatenate((state["beta"], state["u"], state["theta"], state["b"], [value]))

    center = refit(0.)
    wanted = np.concatenate((predicted.beta, predicted.u, predicted.theta, predicted.b,
                             predicted.target[:, None]), axis=1)
    first_errors, second_errors = [], []
    for step in (.8, .4, .2, .1):
        plus, minus = refit(step), refit(-step)
        first = (plus - minus) / (2 * step)
        second = (plus + minus - 2 * center) / step**2
        scale = np.maximum(np.max(np.abs(wanted), axis=0), 1e-4)
        first_errors.append(np.max(np.abs(first - wanted[0]) / scale))
        second_errors.append(np.max(np.abs(second - wanted[1]) / scale))
    assert min(first_errors[1:]) < .02, first_errors
    assert min(second_errors[1:]) < .05, second_errors
    assert min(first_errors[1:]) < first_errors[0], first_errors
