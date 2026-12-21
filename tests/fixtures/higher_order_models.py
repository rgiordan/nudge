"""Small native fits with interior random-intercept covariance parameters."""

from nudge.constants import CalculationSettings

import jax.numpy as jnp
import numpy as np
import pandas as pd

import nudge


BRANCHES = [("gaussian", "ML"), ("binomial", 0), ("binomial", 1),
            ("poisson", 0), ("poisson", 1)]


def make_higher_order_model(family, approximation, *, fixed_slope=False):
    groups = np.repeat(np.arange(4), 4)
    frame = pd.DataFrame({"group": pd.Categorical(groups.astype(str)),
                          "off": .05 * np.cos(np.arange(16))})
    if fixed_slope:
        frame["x"] = np.tile([-1., -.3, .4, 1.2], 4)
    weights = .8 + .1 * (np.arange(16) % 3)
    response = "y"
    if family == "gaussian":
        frame["y"] = [-1.2, -.8, -1.4, -1., -.1, .2, -.3, .1,
                      .9, 1.3, .8, 1.1, 2.2, 2., 2.6, 2.4]
    elif family == "binomial":
        frame["successes"] = [1, 2, 1, 2, 3, 4, 3, 5, 6, 7, 6, 7, 8, 9, 8, 9]
        frame["failures"] = 10 - frame["successes"]
        response = "cbind(successes, failures)"
    else:
        frame["y"] = [0, 1, 1, 0, 1, 2, 1, 2, 3, 4, 4, 3, 7, 9, 8, 10]
    fixed = "x" if fixed_slope else "1"
    options = dict(formula=f"{response} ~ {fixed} + (1 | group) + offset(off)",
                   family=family, mode="ML", weights=weights,
                   control=nudge.make_fit_control(family=family, strict=True))
    if family != "gaussian":
        options["n_agq"] = approximation
    model = nudge.prepare_sensitivity_model(data=frame, settings=CalculationSettings(factor_consistency_tolerance=1e-10), **options)
    return model, frame, options


def make_correlated_higher_order_model():
    """Four independent bivariate groups, with an interior ML covariance."""
    groups = np.repeat(np.arange(4), 4)
    x = np.tile([-1., -.3, .4, 1.2], 4)
    offsets = .05 * np.cos(np.arange(16))
    intercepts = np.array([-1.4, -.4, .7, 1.5])
    slopes = np.array([-.5, .8, -.9, .6])
    errors = np.array([.2, -.15, .08, -.13, -.12, .18, -.2, .1,
                       .1, -.2, .17, -.11, -.18, .09, -.08, .2])
    frame = pd.DataFrame(dict(group=pd.Categorical(groups.astype(str)), x=x, off=offsets,
                              y=.3 + .5*x + intercepts[groups] + slopes[groups]*x + offsets + errors))
    options = dict(formula='y ~ x + (1 + x | group) + offset(off)', family='gaussian', mode='ML',
                   weights=.8 + .1*(np.arange(16) % 3),
                   control=nudge.make_fit_control(family='gaussian', strict=True))
    return nudge.prepare_sensitivity_model(data=frame, settings=CalculationSettings(factor_consistency_tolerance=1e-10), **options), frame, options


def joint_path(model):
    w = np.asarray(model.design.weights)
    dw, do = np.zeros(len(w)), np.zeros(len(w))
    dw[0], dw[5] = -.3 * w[0], -.3 * w[5]
    do[1], do[9] = .15, -.06
    change = model.change(weight_deltas={int(i): float(dw[i]) for i in np.flatnonzero(dw)},
                          offset_deltas={int(i): float(do[i]) for i in np.flatnonzero(do)})
    return dw, do, change


def response_path(model):
    """A joint path that moves weights, offsets and responses together."""
    dw, do, _ = joint_path(model)
    dy = np.zeros(len(dw))
    dy[2], dy[7], dy[12] = .4, -.25, .3
    change = model.change(weight_deltas={int(i): float(dw[i]) for i in np.flatnonzero(dw)},
                          offset_deltas={int(i): float(do[i]) for i in np.flatnonzero(do)},
                          response_deltas={int(i): float(dy[i]) for i in np.flatnonzero(dy)})
    return dw, do, dy, change


def composed_target(model):
    beta, sd = model.target("fixed", 0), model.target("sd", 0)
    direct = model.custom_target(lambda v: v["weights"][0] * v["offsets"][1], label="direct inputs")
    return model.combine(lambda beta, sd, direct: jnp.exp(beta) + jnp.log(sd) + direct,
                         beta, sd, direct, label="exp(beta)+log(sd)+w[0]o[1]")
