"""Model-owned native refits preserve fitted inputs and independent starts."""

from dataclasses import replace

import jax
import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro

import nudge
from tests.fixtures.higher_order_models import make_higher_order_model, joint_path


@pytest.fixture(params=[('gaussian', 'ML'), ('binomial', 1), ('poisson', 1), ('poisson', 0)],
                ids=lambda branch: f'{branch[0]}-{branch[1]}')
def fitted(request):
    yield make_higher_order_model(*request.param, fixed_slope=True)
    jax.clear_caches()


def test_change_refit_matches_native_formula_refit(fitted, monkeypatch):
    model, frame, options = fitted
    original, before = frame.copy(deep=True), model.state()
    refitter = nudge.WeightedRefitter.from_model(model, data=frame, control=options['control'])
    dw, do, change = joint_path(model)
    import nudge.lme4.refitting as native
    extract = native._extract_fit_result
    def audit(raw, **kwargs):
        fitted = nudge.fit_bundle(fit=raw)
        np.testing.assert_array_equal(fitted.design.X, model.design.X)
        for field in ('data', 'indices', 'indptr'):
            np.testing.assert_array_equal(getattr(fitted.design.Zt, field), getattr(model.design.Zt, field))
        for field in ('y', 'trials', 'weight_scale', 'likelihood_constant'):
            np.testing.assert_array_equal(getattr(fitted.design.response, field), getattr(model.design.response, field))
        np.testing.assert_array_equal(fitted.design.weights, np.asarray(model.design.weights) + dw)
        np.testing.assert_array_equal(fitted.design.offset, np.asarray(model.design.offset) + do)
        return extract(raw, **kwargs)
    monkeypatch.setattr(native, '_extract_fit_result', audit)
    actual = refitter.fit(change)
    starts = dict(start_theta=model.theta)
    if model.n_agq == 1:
        starts['start_beta'] = before['beta']
    expected = nudge.fit_bundle(data=frame.assign(off=frame.off + do),
                               **dict(options, weights=np.asarray(model.design.weights) + dw), **starts).fit
    assert actual.converged == expected.converged and actual.n_agq == expected.n_agq
    for block in ('beta', 'u', 'theta'):
        np.testing.assert_allclose(getattr(actual, block), getattr(expected, block), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(actual.deviance, expected.deviance, rtol=1e-12, atol=1e-10)
    target = model.target('link', 1)
    state = model.fit_state(expected)
    eta = model.design.X @ state['beta'] + model.random_effect_design() @ state['b'] + model.design.offset + do
    assert model.evaluate(target, fit=actual, change=change) == pytest.approx(float(eta[1]), abs=1e-9)
    pd.testing.assert_frame_equal(frame, original)
    for block in before:
        np.testing.assert_array_equal(model.state()[block], before[block])
    with pytest.raises(ValueError, match='Change'):
        refitter.fit(replace(model).weight_change(rows=[0], keep=.8))
    with pytest.raises(ValueError, match='fitted rows'):
        nudge.WeightedRefitter.from_model(model, data=frame.iloc[:-1])


def test_model_defaults_explicit_none_and_control_override(monkeypatch):
    import nudge.lme4.refitting as native
    model, frame, options = make_higher_order_model('poisson', 1)
    refitter = nudge.WeightedRefitter.from_model(model, data=frame, control=options['control'])
    calls = []
    monkeypatch.setattr(native.calls, '_fit_lme4_raw', lambda *a, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(native, '_extract_fit_result', lambda *a, **k: None)
    change = model.weight_change(rows=[0], keep=.8)
    refitter.fit(change)
    refitter.fit(change, start_beta=None, control=None)
    np.testing.assert_array_equal(calls[0]['start_theta'], model.theta)
    np.testing.assert_array_equal(calls[0]['start_beta'], model.state()['beta'])
    assert calls[0]['control'] is options['control']
    assert calls[1]['start_beta'] is calls[1]['control'] is None
    assert calls[0]['r_data'] is calls[1]['r_data']
    for keep in (.2, 1e-8):
        refitter.fit(model.weight_change(rows=[0], keep=keep))
        assert np.asarray(calls[-1]['r_weights'])[0] == np.asarray(model.design.weights)[0]*keep
    raw = native.WeightedRefitter(data=frame, formula=options['formula'], family='poisson', mode='ML')
    raw.fit(np.ones(len(frame)))
    assert calls[-1]['start_theta'] is calls[-1]['start_beta'] is calls[-1]['r_offset'] is None
    with pytest.raises(ValueError, match='from_model'):
        raw.fit(change)
    bundle_refitter = nudge.WeightedRefitter.from_model(model.bundle, data=frame, control=options['control'])
    bundle_refitter.fit(change.inputs()["weights"])
    for key in ('start_theta', 'start_beta', 'r_weights', 'r_offset'):
        np.testing.assert_array_equal(calls[-1][key], calls[0][key])
    assert calls[-1]['control'] is options['control']
    with pytest.raises(ValueError, match='prepared model'):
        bundle_refitter.fit(change)


def test_refitter_preserves_offsets_supplied_outside_imported_formula():
    frame = pd.DataFrame(dict(y=[-1.2, -.8, -1., .2, .4, .1, 1.2, 1.4, 1., 2.1, 2.4, 2.],
                              g=pd.Categorical(np.repeat(['a', 'b', 'c', 'd'], 3)), off1=np.linspace(-.1, .1, 12)))
    extra = .05*np.cos(np.arange(12))
    raw = ro.r('function(data, extra) lme4::lmer(y ~ 1 + (1 | g) + offset(off1), data=data, offset=extra, REML=FALSE)')
    from nudge.lme4.calls import _to_r_data
    model = nudge.prepare_sensitivity_model(fit=raw(_to_r_data(frame), ro.FloatVector(extra)))
    refitter = nudge.WeightedRefitter.from_model(model, data=frame)
    delta = np.linspace(.01, -.01, 12)
    fit = refitter.fit(model.change(offset_deltas=delta))
    expected = nudge.fit_bundle(formula='y ~ 1 + (1 | g) + offset(total)', data=frame.assign(total=frame.off1 + extra + delta),
                                family='gaussian', start_theta=model.theta).fit
    for block in ('beta', 'u', 'theta'):
        np.testing.assert_allclose(getattr(fit, block), getattr(expected, block), rtol=1e-7, atol=1e-9)
