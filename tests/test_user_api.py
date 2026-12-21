"""Bounded projection work for the user-facing scalar API."""

from types import SimpleNamespace

from nudge.constants import CalculationSettings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nudge
from nudge.fitted.state import FittedState
from nudge.sensitivity.baseline import FittedBaseline
from nudge.sensitivity.snapshot import FittedSnapshot
from nudge.runtime import configure
import nudge.sensitivity.derivatives as response_batches
import nudge.api.changes as user_api_changes
import nudge.api.model_queries as user_api
import nudge.api.targets as user_api_expressions


def test_casewise_projection_preserves_order_in_bounded_batches(monkeypatch):
    n = 7
    design = SimpleNamespace(n_obs=n, response=SimpleNamespace(binomial_trials_from_weights=False, y=np.zeros(n), trials=np.ones(n)), p=1, q=0,
                          weights=np.ones(n), offset=np.zeros(n))
    settings = CalculationSettings(first_order_batch_size=3)
    snapshot = FittedSnapshot(FittedState(beta=[2.], u=[], theta=[]), design, None,
                              SimpleNamespace(name="gaussian"), settings=settings)
    design.random_effects = SimpleNamespace(apply_lambda=lambda theta, u: u)
    design.labels = None
    model = nudge.SensitivityModel(bundle=SimpleNamespace(design=design),
                                   _baseline=FittedBaseline(snapshot, None))
    target = user_api_expressions.Target(model,
        lambda v: v["beta"][0] + jnp.arange(n) @ (v["weights"] - 1.), "test output")
    batches = []

    def casewise(baseline, indices=None, *, index_input="weights", directions=None):
        assert baseline is model._baseline
        assert directions is None and index_input in ("weights", "offsets")
        jax.debug.callback(lambda rows: batches.append(np.array(rows, copy=True)), indices, ordered=True)
        size = len(indices)
        return -jnp.ones((1, size))

    monkeypatch.setattr(response_batches, 'input_partials', casewise)
    monkeypatch.setattr(FittedBaseline, 'solve_transpose', lambda baseline, rhs: rhs)
    monkeypatch.setattr(FittedBaseline, 'solve', lambda *args:
                        pytest.fail("selected scalar query solved for state columns"))
    rows = np.array([6, 2, 0, 4, 2, 1, 6, 5])
    result = user_api.sensitivity(model, target=target, rows=rows)
    assert all(0 < len(batch) <= 3 for batch in batches)
    assert len(batches) > 1
    np.testing.assert_array_equal(np.concatenate(batches), np.unique(rows))
    np.testing.assert_array_equal(result["row"], rows)
    np.testing.assert_allclose(result["derivative"], rows + 1.)
    batches.clear()
    offsets = user_api.sensitivity(model, target=target, rows=rows, wrt="offsets")
    assert all(0 < len(batch) <= 3 for batch in batches)
    np.testing.assert_array_equal(np.concatenate(batches), np.unique(rows))
    np.testing.assert_array_equal(offsets["row"], rows)
    np.testing.assert_allclose(offsets["derivative"], 1.)
    with monkeypatch.context() as state_queries:
        state_queries.setattr(FittedBaseline, 'solve', lambda baseline, rhs: rhs)
        for query in (lambda: nudge.compute_casewise_sensitivity(model, rows),
                      lambda: nudge.compute_offset_sensitivity(model, indices=rows)):
            batches.clear()
            state = query()
            assert all(0 < len(batch) <= 3 for batch in batches)
            np.testing.assert_array_equal(np.concatenate(batches), np.unique(rows))
            np.testing.assert_array_equal(state.indices, rows)
            np.testing.assert_allclose(state.beta, 1.)


def test_group_rank_sums_signed_effects_before_sorting(monkeypatch):
    codes = np.array([2, 2, 7, 7, 19, 19])
    model = SimpleNamespace(design=SimpleNamespace(n_obs=6, weights=np.ones(6),
                                                  grouping_factors={"group": codes}, labels=None))
    target = user_api_expressions.Target(model, lambda v: v["beta"][0], "screened output")
    values = (np.arange(6), 2., np.array([2., -2., -1., -1., 1., 1.]))
    monkeypatch.setattr(user_api, "_sensitivity_values", lambda *_args, **_kwargs: values)

    ranked = user_api.rank(model, target=target, by="group", top=None)
    assert ranked["group_code"].tolist() == [7, 19, 2]
    np.testing.assert_allclose(ranked["predicted_change"], [2., -2., 0.])
    assert user_api.rank(model, target=target, by="group", direction="increase", top=None)["group_code"].tolist() == [7]
    assert user_api.rank(model, target=target, by="group", direction="decrease", top=None)["group_code"].tolist() == [19]


def test_curvature_matrix_reuses_bounded_first_responses(monkeypatch):
    configure()
    n, k = 5, 5
    state = FittedState(beta=np.zeros(1), u=np.zeros(1), theta=np.zeros(1))
    design = SimpleNamespace(n_obs=n, p=1, q=1,
                          response=SimpleNamespace(binomial_trials_from_weights=False, y=np.zeros(n), trials=np.ones(n)),
                          weights=np.ones(n), offset=np.zeros(n))
    design.random_effects = SimpleNamespace(apply_lambda=lambda theta, u: u)
    snapshot = FittedSnapshot(state, design, None, SimpleNamespace(name="gaussian"),
                              settings=CalculationSettings(second_order_batch_size=2))
    model = SimpleNamespace(
        _baseline=FittedBaseline(snapshot, None), design=design, _state=state,
    )
    target = user_api_expressions.Target(model, lambda v: v["beta"][0], "beta")
    first_sizes = []
    pair_sizes = []

    def blocks(values):
        values = jnp.asarray(values)
        return jnp.zeros((3, len(values))).at[0].set(values)

    def first(baseline, indices=None, *, index_input="weights", directions=None):
        assert indices is None and set(directions) == {"weights"}
        values = directions["weights"][:, 0]
        jax.debug.callback(lambda batch: first_sizes.append(len(batch)), values, ordered=True)
        return blocks(values)

    monkeypatch.setattr(response_batches, 'first_state_derivatives', first)
    import nudge.sensitivity.target_projection as projections
    monkeypatch.setattr(projections, 'project_mode_first', lambda *args:
                        pytest.fail("curvature matrix computed separate mode derivatives"))
    monkeypatch.setattr(FittedBaseline, 'equations',
                        lambda baseline, state, inputs: jnp.array([-.5 * inputs["weights"][0]**2, 0., 0.]))
    monkeypatch.setattr(FittedBaseline, 'solve_transpose', lambda baseline, rhs: rhs)
    prepared = target._derivatives
    evaluate = prepared._curvature

    def tracked_curvature(left, right, *directions):
        pair_sizes.append(left.shape[1])
        return evaluate(left, right, *directions)

    monkeypatch.setitem(prepared.__dict__, '_curvature', tracked_curvature)
    directions = np.zeros((k, n))
    directions[:, 0] = np.arange(1, k + 1)
    matrix = user_api.curvature_matrix(model, directions, target=target,
                                       offset_directions=np.zeros_like(directions))
    expected = directions[:, :1] * directions[:, :1].T
    np.testing.assert_allclose(matrix, expected)
    assert first_sizes == [2, 2, 1]
    assert all(0 < size <= 2 for size in first_sizes + pair_sizes)
    assert sum(pair_sizes) == k * (k + 1) // 2
