"""Public query validation and dispatch without fitting an R model."""

from types import SimpleNamespace
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nudge
from nudge.fitted.state import FittedState
from nudge.runtime import configure
from nudge.sensitivity.baseline import FittedBaseline
from nudge.sensitivity.snapshot import FittedSnapshot


def _dispatch_model(n=5):
    configure()
    design = SimpleNamespace(n_obs=n, p=2, q=3, weights=np.ones(n), offset=np.zeros(n), labels=None,
                             response=SimpleNamespace(binomial_trials_from_weights=False,
                                                      y=np.zeros(n), trials=np.ones(n)),
                             random_effects=SimpleNamespace(apply_lambda=lambda theta, u: u))
    snapshot = FittedSnapshot(FittedState(beta=np.zeros(2), u=np.zeros(3), theta=np.zeros(1)),
                              design, None, SimpleNamespace(name="poisson"), n_agq=1)
    baseline = FittedBaseline(snapshot=snapshot, outer=None)
    return nudge.SensitivityModel(bundle=SimpleNamespace(design=design), _baseline=baseline)


def test_trial_count_weight_policy_is_enforced_at_every_public_query():
    model = _dispatch_model()
    model._baseline.snapshot.family.name = "binomial"
    model.design.response.binomial_trials_from_weights = True
    target = model.custom_target(lambda v: v["beta"][0], label="beta")
    weights = np.ones((1, 5))
    queries = (
        lambda: model.change(weight_deltas={0: -.1}),
        lambda: model.weight_change(rows=[0], keep=.5),
        lambda: nudge.compute_casewise_sensitivity(model, [0]),
        lambda: nudge.compute_directional_sensitivity(model, weights),
        lambda: model.sensitivity(rows=[0]),
        lambda: model.sensitivity(directions=weights),
        lambda: nudge.compute_scalar_sensitivity(model, target),
        lambda: nudge.compute_second_order_sensitivity(model, weight_directions=weights),
        lambda: nudge.compute_second_order_sensitivity(
            model, offset_directions=weights, other_weight_directions=weights),
        lambda: model.sensitivity(target=target),
        lambda: model.sensitivity(target=target, as_array=True),
        lambda: model.sensitivity(target=target, rows=[0]),
        lambda: model.rank(target=target),
        lambda: model.curvature_matrix(weights, target=target),
        lambda: nudge.TargetCurvature(model, target).evaluate(weights),
        lambda: nudge.TargetCurvature(model, target).diagonal([0]),
    )
    for query in queries:
        with pytest.raises(ValueError, match="trial-count weights"):
            query()
    zero = model.weight_change(rows=[0], keep=1.)
    assert zero._weights == ((0, 0.),)
    assert nudge.compute_casewise_sensitivity(model, []).theta.shape == (0, 1)


def test_state_sensitivity_rejects_ambiguous_queries():
    model = _dispatch_model()
    target = model.custom_target(lambda v: v["beta"][0], label="beta")
    directions = np.ones((2, 5))
    with pytest.raises(ValueError, match="directions"):
        model.sensitivity(rows=[0], directions=directions)
    with pytest.raises(ValueError, match="directions"):
        model.sensitivity(target=target, directions=directions)
    with pytest.raises(ValueError, match="wrt"):
        model.sensitivity(wrt="other")
    with pytest.raises(ValueError, match="target"):
        model.sensitivity(as_array=True)
    with pytest.raises(TypeError, match="boolean"):
        model.sensitivity(target=target, as_array="False")
    with pytest.raises(ValueError, match="model"):
        _dispatch_model().sensitivity(target=target, as_array=True)
    assert model.sensitivity(target=target, rows=[], as_array=True).shape == (0,)


def test_derivative_series_shapes_factorials_direct_inputs_and_copies(monkeypatch):
    import nudge.sensitivity.target_projection as numeric_targets
    import nudge.api.model_queries as series_queries
    model = _dispatch_model()
    velocity = jnp.array([.2, -.1, .3, .4, .5, .6])

    def coordinates(baseline, directions, *, order):
        np.testing.assert_array_equal(directions["weights"], [-.2, 0, 0, 0, 0])
        np.testing.assert_array_equal(directions["offsets"], [0, .3, 0, 0, 0])
        np.testing.assert_array_equal(directions["responses"], 0.)
        return jnp.zeros((order, 6)).at[0].set(velocity)

    monkeypatch.setattr(FittedBaseline, "directional_derivatives", coordinates)
    monkeypatch.setattr(numeric_targets.jax, "grad", lambda *args, **kwargs:
                        pytest.fail("series computed unused target gradients"))
    @dataclass
    class Output:
        intercept: float = 0.

        def __call__(self, values):
            return self.intercept + jnp.exp(values["beta"][0]) + values["weights"][0] * values["offsets"][1]

    # A pure callable object need not be hashable for the public target API.
    target = model.custom_target(Output(), label="exp(beta)+direct inputs")
    change = model.change(weight_deltas={0: -.2}, offset_deltas={1: .3})
    result = model.derivatives(change, order=np.int64(7), target=target)
    assert isinstance(result, nudge.DerivativeSeries) and result.order == 7
    for name, dimension in (("beta", 2), ("u", 3), ("theta", 1), ("b", 3)):
        assert getattr(result, name).shape == (7, dimension)
        assert getattr(result, name).dtype == np.float64
    expected = .2**np.arange(1, 8)
    expected[0] += .3
    expected[1] += 2 * -.2 * .3
    np.testing.assert_allclose(result.target, expected, rtol=1e-12, atol=1e-14)
    assert result.target_value == 1.
    assert result.beta[0, 0] == .2  # actual first derivative, baseline omitted
    with monkeypatch.context() as scalar_query:
        scalar_query.setattr(series_queries, "DerivativeSeries", lambda *args, **kwargs:
                             pytest.fail("scalar effect formatted unused state arrays"))
        projection = numeric_targets.project_derivative_series
        def target_only(*args, **kwargs):
            assert kwargs["include_b"] is False
            return projection(*args, **kwargs)
        scalar_query.setattr(series_queries, "project_derivative_series", target_only)
        prediction = model.effect(change, target=target, order=7).iloc[0]
    import math
    correction = sum(expected[k - 1] / math.factorial(k) for k in range(3, 8))
    assert prediction["second_order_correction"] == pytest.approx(expected[1] / 2)
    assert prediction["higher_order_correction"] == pytest.approx(correction)
    assert prediction["predicted_change"] == pytest.approx(sum(expected[k - 1] / math.factorial(k) for k in range(1, 8)))
    assert prediction["result_type"] == "taylor_prediction"
    result.beta[:] = 100
    result.target[:] = 100
    other = model.derivatives(change, order=8)
    assert other.order == 8 and other.target is other.target_value is None
    np.testing.assert_array_equal(other.beta[0], velocity[:2])
    np.testing.assert_array_equal(model.state()["beta"], 0.)


def test_public_queries_reject_wrong_types_and_foreign_owners_before_execution():
    model, other = _dispatch_model(), _dispatch_model()
    with pytest.raises(ValueError, match="Target"):
        nudge.compute_scalar_sensitivity(model, lambda v: v["beta"][0])
    local = model.offset_change(rows=[0], add=.1)
    foreign = other.offset_change(rows=[0], add=.1)
    target = model.custom_target(lambda v: v["beta"][0], label="local")
    foreign_target = other.custom_target(lambda v: v["beta"][0], label="foreign")
    queries = (
        lambda: nudge.compute_scalar_sensitivity(model, foreign_target),
        lambda: nudge.TargetCurvature(model, foreign_target),
        lambda: model.derivatives(local, order=3, target=foreign_target),
        lambda: model.sensitivity(target=foreign_target, rows=[]),
        lambda: model.curvature_matrix(np.empty((0, 5)), target=foreign_target),
        lambda: model.sensitivity(target=foreign_target),
        lambda: model.rank(target=foreign_target),
        lambda: model.effect(local, target=foreign_target),
        lambda: model.curvature(local, target=foreign_target),
        lambda: model.curvature_matrix(np.ones((1, 5)), target=foreign_target),
    )
    for query in queries:
        with pytest.raises(ValueError, match="Target.*this prepared model"):
            query()
    queries = (
        lambda: model.derivatives(foreign, order=3),
        lambda: model.effect(foreign, target=target),
        lambda: model.curvature(foreign, target=target),
        lambda: model.curvature(local, target=target, other=foreign),
        lambda: nudge.compute_directional_sensitivity(model, changes=[local, foreign]),
        lambda: nudge.compute_second_order_sensitivity(model, changes=[local, foreign]),
        lambda: nudge.TargetCurvature(model, target).evaluate(changes=[local, foreign]),
    )
    for query in queries:
        with pytest.raises(ValueError, match="Change.*this prepared model"):
            query()


def test_change_batch_queries_reject_conflicting_and_empty_inputs():
    model = _dispatch_model()
    changes = [model.offset_change(rows=[0], add=0.)]
    directions = np.zeros((1, model.design.n_obs))
    target = model.custom_target(lambda v: v["beta"][0], label="beta")
    query = nudge.TargetCurvature(model, target)
    for call in (
        lambda: nudge.compute_directional_sensitivity(model, directions, changes=changes),
        lambda: nudge.compute_second_order_sensitivity(model, weight_directions=directions, changes=changes),
        lambda: query.evaluate(directions, changes=changes),
        lambda: nudge.compute_offset_sensitivity(model, indices=[0], directions=directions),
    ):
        with pytest.raises(ValueError, match="not both"):
            call()
    for call in (
        lambda: nudge.compute_directional_sensitivity(model, changes=[]),
        lambda: nudge.compute_second_order_sensitivity(model, changes=[]),
        lambda: query.evaluate(changes=[]),
    ):
        with pytest.raises(ValueError, match="at least one Change"):
            call()
    for call in (lambda: nudge.compute_directional_sensitivity(model), lambda: query.evaluate()):
        with pytest.raises(ValueError, match="Supply"):
            call()
    with pytest.raises(ValueError, match="one row per Change"):
        nudge.compute_second_order_sensitivity(model, changes=changes,
            other_offset_directions=np.zeros((2, model.design.n_obs)))


def test_zero_paths_preserve_domain_validation_and_skip_unused_derivatives(monkeypatch):
    import nudge.sensitivity.target_projection as numeric_targets
    model = _dispatch_model()
    monkeypatch.setattr(FittedBaseline, "directional_derivatives",
                        lambda baseline, directions, order: jnp.zeros((order, 6)))
    monkeypatch.setattr(numeric_targets, "prepare_series_projection",
                        lambda *args: pytest.fail("zero change traced a constant polynomial path"))
    monkeypatch.setattr(numeric_targets.jax, "grad",
                        lambda *args, **kwargs: pytest.fail("zero series prepared unused target gradients"))
    monkeypatch.setattr(numeric_targets.PreparedTarget, "_curvature", property(
        lambda target: pytest.fail("zero direction prepared unused curvature")))
    monkeypatch.setattr(FittedBaseline, "solve", lambda *args:
                        pytest.fail("zero mixed direction solved for full state responses"))
    change = model.offset_change(rows=[0], add=0.)
    valid = model.custom_target(lambda v: jnp.exp(v["beta"][0]), label="valid")
    for target in (None, valid):
        result = model.derivatives(change, order=8, target=target)
        assert result.order == 8
        for name in ("beta", "u", "theta", "b"):
            np.testing.assert_array_equal(getattr(result, name), 0.)
        if target is not None:
            assert result.target_value == 1.
            np.testing.assert_array_equal(result.target, 0.)
    invalid = model.combine(lambda value: jnp.log(-value), valid, label="invalid")
    with pytest.raises(ValueError, match="not finite"):
        model.derivatives(change, order=8, target=invalid)
    for order in (1, 2):
        zero_effect = model.effect(change, target=valid, order=order).iloc[0]
        assert zero_effect['first_order_change'] == 0. and zero_effect['predicted_value'] == 1.
        with pytest.raises(ValueError, match="not finite"):
            model.effect(change, target=invalid, order=order)
    zero_curvature = model.curvature(change, target=valid).iloc[0]
    for name in ('first_derivative', 'other_first_derivative', 'mixed_second_derivative'):
        assert zero_curvature[name] == 0.
    with pytest.raises(ValueError, match="not finite"):
        model.curvature(change, target=invalid)
    for response in (nudge.compute_directional_sensitivity(model, changes=[change, change]),
                     nudge.compute_second_order_sensitivity(model, changes=[change, change]).second):
        for name in ("beta", "u", "theta", "b"):
            np.testing.assert_array_equal(getattr(response, name), 0.)
    scalar = nudge.TargetCurvature(model, valid)
    first, second = scalar.evaluate(changes=[change, change])
    np.testing.assert_array_equal(first, 0.)
    np.testing.assert_array_equal(second, 0.)
    with pytest.raises(ValueError, match="not finite"):
        nudge.TargetCurvature(model, invalid)

    with monkeypatch.context() as zero_arrays:
        zero_arrays.setattr(numeric_targets.derivatives, "input_partials", lambda *args, **kwargs:
                            pytest.fail("zero array query differentiated inputs"))
        zero_arrays.setattr(numeric_targets.derivatives, "mixed_equation_rhs", lambda *args:
                            pytest.fail("zero paired query computed mixed equations"))
        for count in (0, model.settings.second_order_batch_size + 1):
            zeros = np.zeros((count, model.design.n_obs))
            responses = [nudge.compute_directional_sensitivity(model, zeros),
                         nudge.compute_offset_sensitivity(model, directions=zeros)]
            for inputs in (dict(weight_directions=zeros), dict(offset_directions=zeros),
                           dict(weight_directions=zeros, other_offset_directions=zeros)):
                result = nudge.compute_second_order_sensitivity(model, **inputs)
                assert (result.other_first is result.first) == ("other_offset_directions" not in inputs)
                responses.extend((result.first, result.other_first, result.second))
            for response in responses:
                for name, size in (("beta", 2), ("u", 3), ("theta", 1), ("b", 3)):
                    array = getattr(response, name)
                    assert array.shape == (count, size) and array.dtype == np.float64
                    np.testing.assert_array_equal(array, 0.)
            for inputs in (dict(weight_directions=zeros), dict(offset_directions=zeros),
                           dict(weight_directions=zeros, offset_directions=zeros)):
                matrix = model.curvature_matrix(target=valid, **inputs)
                assert matrix.shape == (count, count) and matrix.dtype == np.float64
                np.testing.assert_array_equal(matrix, 0.)
        with pytest.raises(ValueError, match="not finite"):
            model.curvature_matrix(np.zeros((1, model.design.n_obs)), target=invalid)
        with pytest.raises(ValueError, match="shape"):
            model.curvature_matrix(np.zeros((1, 4)), target=valid)

    with monkeypatch.context() as zero_pairs:
        zero_pairs.setattr(numeric_targets.derivatives, "mixed_equation_rhs", lambda *args:
                           pytest.fail("zero paired direction computed mixed equations"))
        zero_pairs.setattr(FittedBaseline, "solve", lambda baseline, rhs: rhs)
        zero_pairs.setattr(numeric_targets.derivatives, "linearize_case_weights", lambda *args, **kwargs:
                           pytest.fail("zero weight component differentiated inputs"))
        zero_pairs.setattr(numeric_targets.derivatives, "linearize_offsets", lambda baseline, directions:
                           jnp.broadcast_to(directions.sum(axis=1), (6, len(directions))))
        offsets = np.zeros((2, model.design.n_obs))
        offsets[:, 0] = [.1, -.2]
        zeros = np.zeros_like(offsets)
        for left, right in ((zeros, offsets), (offsets, zeros)):
            result = nudge.compute_second_order_sensitivity(
                model, weight_directions=zeros, offset_directions=left,
                other_weight_directions=zeros, other_offset_directions=right,
            )
            for response, direction in ((result.first, left), (result.other_first, right)):
                for name in ("beta", "u", "theta", "b"):
                    values = getattr(response, name)
                    np.testing.assert_allclose(values, np.broadcast_to(-direction.sum(axis=1)[:, None], values.shape))
            for name in ("beta", "u", "theta", "b"):
                np.testing.assert_array_equal(getattr(result.second, name), 0.)


def test_callable_composition_nesting_constants_ownership_and_domains(monkeypatch):
    model = _dispatch_model()
    evaluations = []

    def a_value(values):
        evaluations.append("a")
        return jnp.exp(values["beta"][0])

    def b_value(values):
        evaluations.append("b")
        return values["beta"][1] + 2

    a = model.custom_target(a_value, label="a")
    b = model.custom_target(b_value, label="b")
    combined = model.combine(lambda a, b, c: jnp.exp(a) + jnp.log(b) * c,
                             a, b, np.float64(.5), label="combined")
    nested = model.combine(lambda x: jnp.log(x), combined + 1, label="nested").named("named")
    with monkeypatch.context() as baseline_values:
        baseline_values.setattr(FittedSnapshot, "point", property(lambda snapshot:
                                pytest.fail("target baseline packed coordinates")))
        derivatives = nested._derivatives
    assert derivatives.value == pytest.approx(np.log(np.e + np.log(2) / 2 + 1))
    assert nested._derivatives is derivatives
    assert nested.named("another name")._derivatives is derivatives
    unprepared = a.named("unprepared")
    assert "_derivatives" not in a.__dict__ and "_derivatives" not in unprepared.__dict__
    assert evaluations == ["a", "b"]
    assert nested.label == "named" and nested._owner is model
    foreign = _dispatch_model().custom_target(lambda v: v["beta"][0], label="foreign")
    with pytest.raises(ValueError, match="Target.*this prepared model"):
        model.combine(lambda x, y: x + y, a, foreign, label="foreign")
    with pytest.raises(ValueError, match="at least one Target"):
        model.combine(lambda: 1., label="empty")
    with pytest.raises(ValueError, match="at least one Target"):
        model.combine(lambda c: c, 1., label="constant only")
    for invalid in ([1.], np.array(1.), True, 1j):
        with pytest.raises(TypeError, match="operands"):
            model.combine(lambda x, c: x + c, a, invalid, label="invalid")
    for function, error in ((lambda x: jnp.array([x]), TypeError),
                            (lambda x: x + 1j, TypeError),
                            (lambda x: jnp.log(-x), ValueError),
                            (lambda x: x * jnp.nan, ValueError)):
        invalid = model.combine(function, a, label="invalid domain")
        change = model.offset_change(rows=[0], add=.1)
        with pytest.raises(error, match="scalar|finite"):
            model.derivatives(change, order=3, target=invalid)

    # The final ratio could conceal an invalid intermediate denominator.
    invalid = 1 / (a / (a - a))
    direction = np.zeros((1, model.design.n_obs))
    direction[0, 0] = .1
    for query in (
        lambda: model.sensitivity(target=invalid),
        lambda: model.sensitivity(target=invalid, rows=[0], wrt="offsets"),
        lambda: model.rank(target=invalid),
        lambda: model.effect(change, target=invalid, order=2),
        lambda: model.derivatives(change, order=3, target=invalid),
        lambda: model.curvature(change, target=invalid),
        lambda: model.curvature_matrix(target=invalid, offset_directions=direction),
        lambda: nudge.compute_scalar_sensitivity(model, invalid),
        lambda: nudge.TargetCurvature(model, invalid),
    ):
        with pytest.raises(ValueError, match="Denominator.*zero"):
            query()


def test_scalar_curvature_includes_direct_weight_and_offset_terms(monkeypatch):
    import nudge.sensitivity.derivatives as response_batches
    import nudge.api.model_queries as user_api
    import nudge.api.changes as user_api_changes
    model = _dispatch_model()
    n, k = model.design.n_obs, 17
    monkeypatch.setattr(FittedBaseline, "equations", lambda baseline, *args: jnp.zeros(6))
    monkeypatch.setattr(FittedBaseline, "solve_transpose", lambda baseline, rhs: rhs)
    explicit = model.custom_target(
        lambda v: .3 * (v["weights"] @ v["weights"]) + .2 * (v["weights"] @ v["offsets"]) + .4 * (v["offsets"] @ v["offsets"]),
        label="input polynomial")
    dw, do = np.zeros((k, n)), np.zeros((k, n))
    dw[0, 0], dw[1, 2], dw[2, 3] = -.1, -.2, .04
    do[0, 1], do[1, 0], do[3, 2] = .07, -.03, -.06
    dw[5], do[5] = dw[0], do[0]
    dw[8], do[8] = dw[1], do[1]
    dw[-1], do[-1] = dw[0], do[0]
    response_batches_used = []
    def polynomial_response(baseline, indices=None, *, index_input="weights", directions=None):
        assert indices is None and directions
        assert set(directions) <= {"weights", "offsets"}
        supplied = next(iter(directions.values()))
        jax.debug.callback(lambda batch: response_batches_used.append(len(batch)), supplied, ordered=True)
        return jnp.zeros((6, len(supplied)))
    monkeypatch.setattr(response_batches, "first_state_derivatives", polynomial_response)
    for weights, offsets in ((dw, do), (dw, None), (None, do)):
        response_batches_used.clear()
        w = np.zeros_like(dw) if weights is None else weights
        o = np.zeros_like(do) if offsets is None else offsets
        expected = .6 * w @ w.T + .2 * (w @ o.T + o @ w.T) + .8 * o @ o.T
        actual = user_api.curvature_matrix(model, weights, target=explicit, offset_directions=offsets)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
        size = model.settings.second_order_batch_size
        assert response_batches_used == [min(size, k - start) for start in range(0, k, size)]
        kernel = explicit._derivatives._curvature
        changed = user_api.curvature_matrix(model, None if weights is None else .7 * weights,
            target=explicit, offset_directions=None if offsets is None else .7 * offsets)
        np.testing.assert_allclose(changed, .7**2 * expected, rtol=1e-12, atol=1e-14)
        assert explicit._derivatives._curvature is kernel
    left = user_api_changes.change(model, weight_deltas={0: -.2})
    right = user_api_changes.change(model, offset_deltas={0: .1})
    monkeypatch.setattr(response_batches, "input_partials", polynomial_response)
    monkeypatch.setattr(FittedBaseline, "solve", lambda baseline, rhs: rhs)
    result = user_api.curvature(model, left, target=explicit, other=right).iloc[0]
    assert result["first_derivative"] == pytest.approx(-.12)
    assert result["other_first_derivative"] == pytest.approx(.02)
    assert result["mixed_second_derivative"] == pytest.approx(.2 * -.2 * .1)
    assert result["result_type"] == "local_derivative"
    zero = user_api_changes.offset_change(model, rows=[0], add=0.)
    monkeypatch.setattr(FittedBaseline, "solve", lambda *args:
                        pytest.fail("zero mixed direction solved for state responses"))
    import nudge.sensitivity.target_projection as projection
    monkeypatch.setattr(projection.PreparedTarget, "_curvature", property(
        lambda target: pytest.fail("zero mixed direction prepared curvature")))
    for change, other, first, other_first in ((left, zero, -.12, 0.), (zero, right, 0., .02)):
        result = user_api.curvature(model, change, target=explicit, other=other).iloc[0]
        assert result["first_derivative"] == pytest.approx(first)
        assert result["other_first_derivative"] == pytest.approx(other_first)
        assert result["mixed_second_derivative"] == 0.
    with pytest.raises(ValueError, match="shape"):
        user_api.curvature_matrix(model, dw.T[:, :2], target=explicit)
