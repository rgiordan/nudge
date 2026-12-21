"""Change interoperability and concrete target evaluation without native fits."""

from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import nudge
from nudge.fitted.state import FittedState
from nudge.lme4.results import Lme4FitResult
from tests.test_query_contracts import _dispatch_model


def test_dense_changes_share_sparse_semantics_and_copy_directions():
    model = _dispatch_model()
    dw, do = np.array([-.2, 0, 0, 0, 0]), np.array([0, .3, 0, 0, 0])
    dense = model.change(weight_deltas=dw, offset_deltas=do)
    sparse = model.change(weight_deltas={0: -.2}, offset_deltas={1: .3})
    dw[0] = 100
    assert list(dense.directions()) == ["weights", "offsets", "responses"]
    for (name, actual), (other, expected) in zip(dense.directions().items(), sparse.directions().items(),
                                                 strict=True):
        assert name == other
        np.testing.assert_array_equal(actual, expected)
        actual[:] = 100
    np.testing.assert_array_equal(dense.directions()["weights"], [-.2, 0, 0, 0, 0])
    for value in model.change(offset_deltas=np.zeros(5)).directions().values():
        np.testing.assert_array_equal(value, np.zeros(5))


@pytest.mark.parametrize('keep', [.2, 1e-8])
def test_weight_change_preserves_exact_requested_endpoint(keep):
    model = _dispatch_model()
    change = model.weight_change(rows=[0, 3], keep=keep)
    weights = change.inputs()["weights"]
    np.testing.assert_array_equal(weights, [keep, 1., 1., keep, 1.])
    weights[:] = 100
    assert change.inputs()["weights"][0] == keep
    target = model.custom_target(lambda v: v["weights"][0], label='raw weight')
    assert model.evaluate(target, change=change) == keep


@pytest.mark.parametrize('deltas', [np.zeros(4), np.zeros((1, 5)), [0, 0, np.nan, 0, 0],
                                    np.ones(5, dtype=complex), np.ones(5, dtype=bool), [-2, 0, 0, 0, 0]])
def test_dense_changes_reject_invalid_inputs(deltas):
    with pytest.raises((ValueError, TypeError)):
        _dispatch_model().change(weight_deltas=deltas)


def test_dense_changes_preserve_fixed_trial_weight_policy():
    model = _dispatch_model()
    model.design.response.binomial_trials_from_weights = True
    with pytest.raises(ValueError, match='trial-count weights'):
        model.change(weight_deltas=[-.1, 0, 0, 0, 0])
    np.testing.assert_array_equal(model.change(weight_deltas=np.zeros(5)).directions()["weights"], np.zeros(5))
    model.change(offset_deltas=np.ones(5))


def test_evaluate_refitted_target_includes_changed_inputs_without_derivative_queries(monkeypatch):
    model = _dispatch_model()
    target = model.custom_target(lambda v: v["beta"][0] + jnp.sum(v["b"]) + v["weights"][0]*v["offsets"][1], label='joint')
    change = model.change(weight_deltas={0: -.2}, offset_deltas={1: .3})
    fit = SimpleNamespace(state=FittedState(beta=np.array([2., 0.]), u=np.array([1., 2., 3.]), theta=np.array([.5])))
    monkeypatch.setattr(type(model._baseline), 'solve', lambda *a, **k: pytest.fail('evaluation prepared derivatives'))
    assert model.evaluate(target) == 0.
    assert model.evaluate(target, fit=fit, change=change) == pytest.approx(8.24)
    assert '_derivatives' not in target.__dict__
    np.testing.assert_array_equal(model.state()['beta'], [0., 0.])
    other = replace(model)
    with pytest.raises(ValueError, match='Target'):
        other.evaluate(target)
    with pytest.raises(ValueError, match='Change'):
        model.evaluate(target, change=other.offset_change(rows=[0], add=.1))


def test_curvature_diagonal_preserves_order_duplicates_and_bounded_batches():
    query = nudge.TargetCurvature.__new__(nudge.TargetCurvature)
    query.n, query.batch_size = 5, 2
    query._snapshot = _dispatch_model()._baseline.snapshot
    batches = []
    def evaluate(directions):
        assert set(directions) == {"weights"}
        batch = directions["weights"]
        batches.append(np.asarray(batch))
        return batch.sum(axis=1), (batch**2) @ jnp.arange(1., 6.)
    query._query = evaluate
    np.testing.assert_array_equal(query.diagonal([4, 0, 4]), [5., 1., 5.])
    assert all(batch.shape == (2, 5) for batch in batches)
    np.testing.assert_array_equal(query.diagonal(), [1., 2., 3., 4., 5.])
    assert query.diagonal([]).shape == (0,)
    with pytest.raises(IndexError):
        query.diagonal([5])


def test_change_directions_are_packed_only_as_each_batch_runs(monkeypatch):
    from nudge.api.changes import Change
    from nudge.sensitivity.baseline import FittedBaseline
    from nudge.constants import CalculationSettings

    model = _dispatch_model()
    snapshot = replace(model._baseline.snapshot,
        settings=CalculationSettings(first_order_batch_size=2, second_order_batch_size=2))
    model = replace(model, _baseline=replace(model._baseline, snapshot=snapshot))
    changes = [model.offset_change(rows=[0], add=float(i + 1)) for i in range(5)]
    expanded = []
    directions = Change.directions
    def expand(change):
        expanded.append(change)
        return directions(change)
    monkeypatch.setattr(Change, 'directions', expand)
    def respond(*, directions, **kwargs):
        count = len(directions['offsets'])
        assert len(expanded) <= count
        expanded.clear()
        return np.ones((6, count)), np.ones((3, count))
    monkeypatch.setattr(FittedBaseline, '_first_order_response', property(lambda _: respond))
    result = nudge.compute_directional_sensitivity(model, changes=changes)
    np.testing.assert_array_equal(result.beta, np.ones((5, 2)))
    assert not expanded
    batch_sizes = []
    def second(inputs, other):
        batch_sizes.append(len(inputs['offsets']))
        first = respond(directions=inputs)
        return first, first, first
    monkeypatch.setattr(FittedBaseline, '_second_order_response', property(lambda _: second))
    result = model.derivatives(changes, order=2)
    assert batch_sizes == [2, 2, 2]
    np.testing.assert_array_equal(result.second.beta, np.ones((5, 2)))
    assert result.other_first is result.first
    assert not expanded
    target = model.custom_target(lambda v: v["beta"][0], label='beta')
    with pytest.raises(ValueError, match='order=2'):
        model.derivatives(changes, order=1)
    with pytest.raises(ValueError, match='no target'):
        model.derivatives(changes, order=2, target=target)
    query = nudge.TargetCurvature(model, target, batch_size=2)
    query._query = lambda inputs: (respond(directions=inputs)[0][0], np.zeros(2))
    np.testing.assert_array_equal(query.evaluate(changes=changes)[0], np.ones(5))


@pytest.mark.parametrize('message,theta,beta,finite,boundary', [
    (None, 0., 1., True, False),
    ('BOUNDARY (SINGULAR) FIT', .5, 1., True, True),
    ('optimizer failed', .5, np.nan, False, False),
])
def test_fit_metadata_keeps_finiteness_warning_and_convergence_distinct(message, theta, beta, finite, boundary):
    fit = Lme4FitResult(state=FittedState(beta=[beta], u=[0.], theta=[theta]),
                       deviance=0., converged=False, message=message)
    assert fit.finite_parameters == finite
    assert fit.has_boundary_warning == boundary
    assert not fit.converged
