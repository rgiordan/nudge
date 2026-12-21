"""Fitted-equation derivatives against independent dense references."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.fixtures.sensitivity_models import make_sensitivity_model
from tests.fixtures.offset_reference import dense_offset_equation
from tests.fixtures.higher_order_models import make_higher_order_model, composed_target

import nudge

jax.config.update("jax_enable_x64", True)
MODES = [("gaussian", "ML"),
         ("poisson", 0), ("poisson", 1), ("binomial", 0), ("binomial", 1)]


@pytest.fixture(scope="module", params=MODES, ids=lambda v: f"{v[0]}-{v[1]}")
def model(request):
    return make_sensitivity_model(*request.param)


def test_compiled_first_order_batches_match_dense_equations(model):
    original, _, _ = model
    prepared = nudge.prepare_sensitivity_model(bundle=original.bundle,
        settings=replace(original.settings, first_order_batch_size=2))
    rows = np.array([8, 1, 5, 3, 7, 5], dtype=np.int32)
    # Query offsets first: baseline caches must remain concrete across traces.
    offsets = nudge.compute_offset_sensitivity(prepared, indices=rows)
    snapshot = prepared._baseline.snapshot
    Psi, inputs = snapshot.point
    assert all(not isinstance(value, jax.core.Tracer) for value in (Psi, *inputs.values()))
    assert list(inputs) == ["weights", "offsets", "responses"]
    weights, offset, responses = inputs["weights"], inputs["offsets"], inputs["responses"]
    reference, modes = dense_offset_equation(prepared)
    np.testing.assert_allclose(responses, reference.responses, rtol=1e-12, atol=1e-12)
    inner_size = prepared.design.q if snapshot.outer_includes_beta else prepared.design.p + prepared.design.q
    scale = jnp.concatenate((jnp.full(inner_size, .5), jnp.ones(Psi.size - inner_size)))

    def equation(state, weights, offset, responses):
        return scale * reference(state, offset, weights=weights, responses=responses)

    point = (Psi, weights, offset, responses)
    matrix = np.asarray(jax.jacfwd(equation, 0)(*point))
    p, q, n = prepared.design.p, prepared.design.q, prepared.design.n_obs

    def check(result, dw, do, dy=None):
        dy = jnp.zeros_like(dw) if dy is None else dy
        partial = jax.vmap(lambda w, o, y: jax.jvp(equation, point, (jnp.zeros_like(Psi), w, o, y))[1])(
            dw, do, dy).T
        response = jnp.asarray(np.linalg.solve(matrix, -np.asarray(partial)))
        b = jax.vmap(lambda value: jax.jvp(modes, (Psi,), (value,))[1])(response.T)
        for name, expected in (("beta", response[:p].T), ("u", response[p:p + q].T),
                               ("theta", response[p + q:].T), ("b", b)):
            actual = getattr(result, name)
            assert actual.flags.writeable and actual.dtype == np.float64
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-7)

    basis = jnp.eye(n)[rows]
    check(offsets, jnp.zeros_like(basis), basis)
    check(prepared.sensitivity(rows=rows, wrt="offsets"), jnp.zeros_like(basis), basis)
    for result in (nudge.compute_response_sensitivity(prepared, indices=rows),
                   prepared.sensitivity(rows=rows, wrt="responses")):
        np.testing.assert_array_equal(result.indices, rows)
        check(result, jnp.zeros_like(basis), jnp.zeros_like(basis), basis)
    for selected in (rows, np.array([9, 2, 6, 4, 10, 6], dtype=np.int32), np.arange(5, dtype=np.int32)):
        result = nudge.compute_casewise_sensitivity(prepared, selected)
        np.testing.assert_array_equal(result.indices, selected)
        basis = jnp.eye(n)[selected]
        check(result, basis, jnp.zeros_like(basis))
        batch = prepared.sensitivity(rows=selected)
        np.testing.assert_array_equal(batch.indices, selected)
        check(batch, basis, jnp.zeros_like(basis))
    directions = jnp.asarray(.1 * np.random.default_rng(81).normal(size=(5, n)))
    for multiplier in (1., .7):
        moving = multiplier * directions
        zeros = jnp.zeros_like(moving)
        check(nudge.compute_directional_sensitivity(prepared, moving), moving, zeros)
        check(nudge.compute_offset_sensitivity(prepared, directions=moving), zeros, moving)
        check(prepared.sensitivity(directions=moving), moving, zeros)
        check(prepared.sensitivity(directions=moving, wrt="offsets"), zeros, moving)
        check(nudge.compute_response_sensitivity(prepared, directions=moving), zeros, zeros, moving)
        check(prepared.sensitivity(directions=moving, wrt="responses"), zeros, zeros, moving)

    target = prepared.custom_target(
        lambda v: v["beta"][0] + .1 * jnp.sum(v["b"]) + v["weights"][0] * v["offsets"][1]
        + .2 * v["responses"][2] * v["offsets"][0],
        label="state and inputs")
    def output(state, w, o, y):
        return state[0] + .1 * jnp.sum(modes(state)) + w[0] * o[1] + .2 * y[2] * o[0]
    gradients = jax.grad(output, argnums=(0, 1, 2, 3))(*point)
    ordering = np.concatenate((np.arange(n - 1, -1, -1), [3, 1, 3]))
    for wrt, argument in (("weights", 1), ("offsets", 2), ("responses", 3)):
        partial = np.asarray(jax.jacfwd(equation, argument)(*point))
        expected = np.asarray(gradients[argument]) - np.asarray(gradients[0]) @ np.linalg.solve(matrix, partial)
        all_rows = prepared.sensitivity(target=target, wrt=wrt)
        requested = prepared.sensitivity(target=target, rows=ordering, wrt=wrt)
        np.testing.assert_allclose(all_rows.derivative, expected, rtol=3e-5, atol=3e-7)
        np.testing.assert_allclose(requested.derivative, expected[ordering], rtol=3e-5, atol=3e-7)
        np.testing.assert_array_equal(requested.row, ordering)
        gradient = prepared.sensitivity(target=target, wrt=wrt, as_array=True)
        assert gradient.flags.writeable and gradient.dtype == np.float64
        np.testing.assert_allclose(gradient, expected, rtol=3e-5, atol=3e-7)
        gradient[:] = np.nan
        subset = prepared.sensitivity(target=target, wrt=wrt, rows=rows, as_array=True)
        np.testing.assert_allclose(subset, expected[rows], rtol=3e-5, atol=3e-7)


def _assert_second_order_matches_dense(prepared, dw, do, ew=None, eo=None, *, dy=None, ey=None,
                                       check_contract=False):
    snap = prepared._baseline.snapshot
    p, q = int(snap.state.beta.size), int(snap.state.u.size)
    state = jnp.concatenate([snap.state.beta, snap.state.u, jnp.asarray(prepared.theta)])
    weights, offsets = jnp.asarray(snap.design.weights), jnp.asarray(snap.design.offset)
    responses = snap.point[1]["responses"]
    point = (state, weights, offsets, responses)
    dw, do = jnp.asarray(dw), jnp.asarray(do)
    dy = jnp.zeros_like(dw) if dy is None else jnp.asarray(dy)
    same = ew is None and eo is None and ey is None
    if same:
        ew, eo, ey = dw, do, dy
    else:
        ew = jnp.zeros_like(dw) if ew is None else jnp.asarray(ew)
        eo = jnp.zeros_like(do) if eo is None else jnp.asarray(eo)
        ey = jnp.zeros_like(dw) if ey is None else jnp.asarray(ey)
    reference, random_effects = dense_offset_equation(prepared)
    inner_dim = q if snap.family.name != "gaussian" and snap.n_agq == 1 else p + q
    # Reference inner rows use D_a; production uses D_a / 2.
    row_scale = jnp.concatenate([
        jnp.full((inner_dim,), 0.5), jnp.ones((state.size - inner_dim,))
    ])
    def G(Psi, w, o, y):
        return row_scale * reference(Psi, o, weights=w, responses=y)

    A = np.asarray(jax.jacfwd(G, 0)(*point))
    if check_contract:
        def actual_G(Psi, w, o, y):
            return prepared._baseline.equations(Psi, {"weights": w, "offsets": o, "responses": y})
        check_solves = snap.family.name == "gaussian" or (snap.family.name == "binomial" and snap.n_agq == 1)
        np.testing.assert_allclose(actual_G(*point), G(*point),
                                   rtol=2e-9 if check_solves else 3e-5,
                                   atol=2e-10 if check_solves else 3e-7)
        np.testing.assert_allclose(jax.jacfwd(actual_G, 0)(*point), A, rtol=3e-5, atol=3e-7)
        for wd, od, yd in ((dw, do, dy), (ew, eo, ey)):
            tangents = (jnp.zeros_like(state), wd[0], od[0], yd[0])
            np.testing.assert_allclose(jax.jvp(actual_G, point, tangents)[1],
                                       jax.jvp(G, point, tangents)[1], rtol=3e-5, atol=3e-7)
        if check_solves:
            assert np.linalg.norm(A - A.T) > 1e-3
            rhs = np.column_stack((np.sin(np.arange(state.size) + .3),
                                   np.cos(np.arange(state.size) + .5), np.ones(state.size)))
            for value in (rhs[:, 0], rhs):
                np.testing.assert_allclose(prepared._baseline.solve(value), np.linalg.solve(A, value),
                                           rtol=2e-9, atol=2e-10)
                np.testing.assert_allclose(prepared._baseline.solve_transpose(value), np.linalg.solve(A.T, value),
                                           rtol=2e-9, atol=2e-10)
            assert prepared._baseline.solve(np.empty((state.size, 0))).shape == (state.size, 0)
            assert prepared._baseline.solve_transpose(np.empty((state.size, 0))).shape == (state.size, 0)

    def first(wd, od, yd=None):
        yd = jnp.zeros_like(wd) if yd is None else yd
        rhs = jax.vmap(lambda x, z, r: jax.jvp(
            G, point, (jnp.zeros_like(state), x, z, r)
        )[1])(wd, od, yd).T
        return jnp.asarray(np.linalg.solve(A, -np.asarray(rhs)))
    s = first(dw, do, dy)
    t = s if same else first(ew, eo, ey)
    def mixed_rhs(sv, wv, ov, yv, tv, wz, oz, yz, *, equation=G):
        def along(Psi, w, o, y):
            return jax.jvp(equation, (Psi, w, o, y), (sv, wv, ov, yv))[1]
        return jax.jvp(along, point, (tv, wz, oz, yz))[1]
    rhs = jax.vmap(mixed_rhs)(s.T, dw, do, dy, t.T, ew, eo, ey).T
    mixed = jnp.asarray(np.linalg.solve(A, -np.asarray(rhs)))
    if check_contract:
        actual_rhs = jax.vmap(lambda *args:
            mixed_rhs(*args, equation=actual_G))(s.T, dw, do, dy, t.T, ew, eo, ey).T
        np.testing.assert_allclose(actual_rhs, rhs, rtol=3e-5, atol=3e-7)


    def b_first(v):
        return jax.jvp(random_effects, (state,), (v,))[1]
    def b_second(sv, tv, av):
        def along(Psi):
            return jax.jvp(random_effects, (Psi,), (sv,))[1]
        return b_first(av) + jax.jvp(along, (state,), (tv,))[1]
    expected_b = (
        jax.vmap(b_first)(s.T),
        jax.vmap(b_first)(t.T),
        jax.vmap(b_second)(s.T, t.T, mixed.T),
    )
    actual = nudge.compute_second_order_sensitivity(
        prepared, weight_directions=dw, offset_directions=do, response_directions=dy,
        other_weight_directions=None if same else ew,
        other_offset_directions=None if same else eo,
        other_response_directions=None if same else ey,
    )
    assert (actual.other_first is actual.first) == same
    for label, got, want, want_b in zip(
        ('first', 'other_first', 'second'),
        (actual.first, actual.other_first, actual.second),
        (s, t, mixed), expected_b,
    ):
        expected = {'beta': want[:p].T, 'u': want[p:p + q].T,
                    'theta': want[p + q:].T, 'b': want_b}
        for name, value in expected.items():
            ref = np.asarray(value)
            result = np.asarray(getattr(got, name))
            assert result.flags.writeable and result.dtype == np.float64
            np.testing.assert_allclose(result, ref, rtol=3e-5, atol=3e-7,
                                       err_msg=f'{label}.{name}', equal_nan=False)
    if check_contract:
        # Keep the selected-case beta/u/theta/b oracle formerly confined to Poisson nAGQ=1.
        indices = np.array([1, len(weights) // 2, len(weights) - 2], dtype=np.int32)
        case_directions = jnp.eye(len(weights))[indices]
        selected_response = first(case_directions, jnp.zeros_like(case_directions))
        selected = nudge.compute_casewise_sensitivity(prepared, indices)
        for name, value in (("beta", selected_response[:p].T),
                            ("u", selected_response[p:p + q].T),
                            ("theta", selected_response[p + q:].T),
                            ("b", jax.vmap(b_first)(selected_response.T))):
            np.testing.assert_allclose(getattr(selected, name), value, rtol=3e-5, atol=3e-7)
    actual_mixed = np.concatenate([actual.second.beta.T, actual.second.u.T,
                                   actual.second.theta.T])
    residual = A @ actual_mixed + np.asarray(rhs)
    scale = np.maximum(np.maximum(np.linalg.norm(A @ actual_mixed, axis=0),
                                  np.linalg.norm(rhs, axis=0)), 1e-8)
    assert np.all(np.linalg.norm(residual, axis=0) / scale <= 1e-6)
    return actual


def _mixed_directions(n):
    i = np.arange(n)
    return (
        0.1 * np.cos(i + 1),
        0.1 * np.sin(i + 0.3),
        0.07 * np.cos(2 * i + 0.2),
        0.08 * np.sin(2 * i + 0.4),
    )


@pytest.mark.parametrize('family,approximation', [('gaussian', 'ML'), ('binomial', 0), ('binomial', 1)])
def test_change_batches_match_dense_equations(family, approximation):
    original, _, _ = make_higher_order_model(family, approximation)
    prepared = nudge.prepare_sensitivity_model(bundle=original.bundle,
        settings=replace(original.settings, first_order_batch_size=2, second_order_batch_size=2))
    joint = prepared.change(weight_deltas={2: -.03}, offset_deltas={3: .04}, response_deltas={6: .2})
    changes = [prepared.weight_change(rows=[0, 5], keep=.8),
               prepared.offset_change(rows=[1, 9], add=.05), joint,
               prepared.offset_change(rows=[0], add=0.), joint,
               prepared.response_change(rows=[4, 7], add=-.3)]
    packed = [change.directions() for change in changes]
    dw, do, dy = (np.asarray([value[name] for value in packed]) for name in ("weights", "offsets", "responses"))
    expected = _assert_second_order_matches_dense(prepared, dw, do, dy=dy)
    first = nudge.compute_directional_sensitivity(prepared, changes=changes)
    actual = nudge.compute_second_order_sensitivity(prepared, changes=changes)
    assert actual.other_first is actual.first
    for name in ('beta', 'u', 'theta', 'b'):
        np.testing.assert_allclose(getattr(first, name), getattr(expected.first, name), rtol=3e-5, atol=3e-7)
        for part in ('first', 'second'):
            np.testing.assert_allclose(getattr(getattr(actual, part), name),
                                       getattr(getattr(expected, part), name), rtol=3e-5, atol=3e-7)
    other = .6 * dw
    expected = _assert_second_order_matches_dense(prepared, dw, do, eo=other, dy=dy)
    actual = nudge.compute_second_order_sensitivity(prepared, changes=changes,
        other_weight_directions=np.zeros_like(dw), other_offset_directions=other)
    assert actual.other_first is not actual.first
    for part in ('first', 'other_first', 'second'):
        for name in ('beta', 'u', 'theta', 'b'):
            np.testing.assert_allclose(getattr(getattr(actual, part), name),
                                       getattr(getattr(expected, part), name), rtol=3e-5, atol=3e-7)
    target = composed_target(prepared)
    query = nudge.TargetCurvature(prepared, target, batch_size=2)
    first, second = query.evaluate(changes=changes)
    scalar = [prepared.curvature(change, target=target).iloc[0] for change in changes]
    np.testing.assert_allclose(first, [row.first_derivative for row in scalar], rtol=2e-9, atol=2e-11)
    np.testing.assert_allclose(second, [row.mixed_second_derivative for row in scalar], rtol=2e-9, atol=2e-11)
    assert query._query is nudge.TargetCurvature(prepared, target, batch_size=2)._query
    assert target._derivatives._batch_curvature is query._query
    for default, explicit in (
        (nudge.compute_casewise_sensitivity(prepared),
         nudge.compute_casewise_sensitivity(prepared, np.arange(prepared.design.n_obs))),
        (nudge.compute_offset_sensitivity(prepared),
         nudge.compute_offset_sensitivity(prepared, indices=np.arange(prepared.design.n_obs))),
    ):
        np.testing.assert_array_equal(default.indices, explicit.indices)
        for name in ('beta', 'u', 'theta', 'b'):
            np.testing.assert_array_equal(getattr(default, name), getattr(explicit, name))
    jax.clear_caches()


def test_second_order_equations_and_dense_outputs(model):
    prepared, frame, _ = model
    state = prepared.state()
    eta = (np.asarray(prepared.design.X) @ state["beta"]
           + prepared.random_effect_design() @ state["b"]
           + np.asarray(prepared.design.offset))
    family = prepared.bundle.family.name
    mean = (1. / (1. + np.exp(-eta[0])) if family == "binomial" else
            np.exp(eta[0]) if family == "poisson" else eta[0])
    zero = prepared.offset_change(rows=[0], add=0.)
    value = prepared.effect(zero, target=prepared.target("mean", 0)).loc[0, "baseline"]
    np.testing.assert_allclose(value, mean, rtol=1e-8, atol=1e-9)
    directions = _mixed_directions(len(frame))
    count = prepared.settings.second_order_batch_size + 1
    scales = np.linspace(.4, 1.1, count)
    weight_left, offset_left, weight_right, offset_right = [scales[:, None] * value for value in directions]
    for value in (weight_left, offset_left, weight_right, offset_right):
        value[1] = 0.
        value[-1] = value[0]
    response_left, response_right = .5 * weight_right, .4 * offset_left
    _assert_second_order_matches_dense(
        prepared, weight_left, offset_left, weight_right, offset_right,
        dy=response_left, ey=response_right, check_contract=True,
    )
    _assert_second_order_matches_dense(prepared, weight_left, offset_left, dy=response_left)


def test_second_order_binomial_proportion_offsets():
    prepared, frame, _ = make_sensitivity_model("binomial", 1, 'proportion')
    n = len(frame)
    z = np.zeros((1, n))
    b = .1 * np.sin(np.arange(n) + .3)[None, :]
    d = .08 * np.sin(2 * np.arange(n) + .4)[None, :]
    _assert_second_order_matches_dense(prepared, z, b, eo=d)
    changes = [prepared.change(offset_deltas=b[0]), prepared.offset_change(rows=[1], add=.03)]
    target = prepared.custom_target(lambda v: jnp.exp(v["beta"][0]) + v["offsets"][1]**2,
                                   label='offset target')
    first, second = nudge.TargetCurvature(prepared, target, batch_size=2).evaluate(changes=changes)
    expected = [prepared.curvature(change, target=target).iloc[0] for change in changes]
    np.testing.assert_allclose(first, [row.first_derivative for row in expected], rtol=3e-5, atol=3e-7)
    np.testing.assert_allclose(second, [row.mixed_second_derivative for row in expected], rtol=3e-5, atol=3e-7)
    response = nudge.compute_directional_sensitivity(prepared, changes=changes)
    offsets = nudge.compute_offset_sensitivity(prepared, directions=np.asarray([c.directions()["offsets"] for c in changes]))
    for name in ('beta', 'u', 'theta', 'b'):
        np.testing.assert_allclose(getattr(response, name), getattr(offsets, name), rtol=3e-5, atol=3e-7)
    with pytest.raises(ValueError, match="trial-count weights"):
        nudge.compute_second_order_sensitivity(prepared, weight_directions=np.ones((1, n)))
    for count in (0, 1, 3):
        result = nudge.compute_directional_sensitivity(prepared, np.zeros((count, n)))
        for name in ("beta", "u", "theta", "b"):
            assert getattr(result, name).shape[0] == count
            np.testing.assert_array_equal(getattr(result, name), 0.)
    with pytest.raises(ValueError, match="trial-count weights"):
        nudge.compute_directional_sensitivity(prepared, np.ones((1, n)))
