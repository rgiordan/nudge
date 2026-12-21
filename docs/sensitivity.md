# Sensitivity user guide

## R to Python

Save a Gaussian ML fit or a binomial/Poisson fit with `nAGQ=0` or `1` in R:

```r
library(lme4)
fit <- lmer(Reaction ~ Days + (Days | Subject), data=sleepstudy, REML=FALSE)
saveRDS(fit, "sleepstudy_fit.rds")
```

Run in Python from the directory containing that RDS:

```python
import nudge

model = nudge.prepare_sensitivity_model(rds_path="sleepstudy_fit.rds")
print(model.summary().to_string(index=False))
print(model.parameters("fixed").to_string(index=False))

target = model.target("fixed", "Days")
ranking = model.rank(target=target, keep=0.5, top=10)
print(ranking.to_string(index=False))
ranking.to_csv("ranking.csv", index=False)
# Top cases are ranked individually; their joint effects may cancel.
leading_rows = ranking["row"].head(3).tolist()
leading_change = model.weight_change(rows=leading_rows, keep=0.5)
print(model.effect(leading_change, target=target).to_string(index=False))

subject_rows = model.group_rows("Subject", "308")
change = model.weight_change(rows=subject_rows, keep=0.5)
print(model.effect(change, target=target).to_string(index=False))
print(model.effect(change, target=target, order=2).to_string(index=False))
```

### lme4 correspondence

Use `model.state()` for copies of fitted parameters and `model.diagnostics()`
to inspect optimizer status, stationarity, solve accuracy and safeguard activity.
See the [API reference](api.md#prepare-a-model) for preparation options and
[backend](backend.md#preparation-and-solves) for factor repair and failure conditions.

| In R | In this API |
|---|---|
| [`fixef(fit)`][fixef-doc] | `model.parameters("fixed")` |
| [`ranef(fit, condVar=FALSE)`][ranef-doc] | `model.parameters("random")` (long table, separate block IDs) |
| [`VarCorr(fit)`][varcorr-doc] random-effect SDs, variances, correlations | `model.parameters("sd")`, `"variance"`, `"correlation"` |
| `sigma(fit)` for Gaussian fits | `model.parameters("residual_sd")` |
| [`getME(fit,"theta")`, `getME(fit,"u")`][getme-doc] | `model.parameters("theta")`, `"spherical"` |
| [`predict(fit,type="response",re.form=NULL)`][predict-doc] at a fitted row | `model.target("mean", row)` |
| [`predict(fit,type="link",re.form=NULL)`][predict-doc] at a fitted row | `model.target("link", row)` |

`random` gives conditional deviations `b`; `coef(fit)` adds fixed effects.
`sd` gives VarCorr distribution SDs, including Gaussian scale. These are
parameter estimates, not standard errors, confidence intervals, or conditional
SDs from `ranef(..., condVar=TRUE)`.

### Selection and interpretation

`model.rows()` maps zero-based fitted positions (`row`) to original R row names
(`source_row`). Select positions from the `row` column, including in rankings.
After NA removal or subsetting, subtracting one from R row names will not recover
these positions. Factor levels use exact strings, such as `"308"`.

Select outputs using names actually shown by the catalogs:

```python
print(model.parameters("sd").to_string(index=False))
subject_sd = model.target("sd", "Subject / (Intercept)")
subject_mode = model.target("random", "Subject / 308 / (Intercept)")
print(model.rank(target=subject_sd, by="Subject", keep=0.5).to_string(index=False))
```

`keep=0.5` halves original weights; `keep=0` sets them to zero. Selected rows
change jointly relative to the original fit. Gaussian zero weighting retains
the original row count, so it differs from deleting rows.

For binomial proportions with trial-count weights, use offset queries.
Case-weight derivatives and nonzero weight changes require fixed counts,
such as a `cbind(successes, failures)` response fitted in R. Zero-trial rows
have zero contribution. For R factors, the first level represents failure and
other levels success; plain numeric binomial values must lie in `[0,1]`.

`sensitivity` returns local derivatives, `rank` screens first-order predictions,
and `effect` gives a Taylor prediction. Check selected finite changes by refitting
in R. Predictions and second-order corrections do not establish causal effects
or confidence bounds.

### Arithmetic targets

Combine targets from one model with `+`, `-`, `*`, `/`, unary signs, or `sum`.
Finite Python and NumPy real scalar constants work in either operand order.
Use `.named(...)` to label the result.

```python
fixed_slope = model.target("fixed", "Days")
a = fixed_slope + model.target("random", "Subject / 308 / Days")
b = fixed_slope + model.target("random", "Subject / 309 / Days")
c = model.target("residual_sd")
contrast = ((a - b) / c).named("Subject slope difference / residual SD")

print(model.sensitivity(target=contrast, wrt="weights").to_string(index=False))
print(model.rank(target=contrast, keep=0.8, top=5).to_string(index=False))
change = model.offset_change(rows=[0, 2], add=0.01)
print(model.effect(change, target=contrast, order=2).to_string(index=False))
```

The complete expression is differentiated, including changes to fitted
denominators and product/quotient curvature. Target operands vary with the fit;
numeric constants, including captured values from `model.state()`, stay fixed.
Combine targets before querying effects.

Zero literal denominators fail at construction. Zero target denominators or
nonfinite intermediate values raise `ValueError` at baseline evaluation. Small
nonzero denominators are not clipped and can produce large sensitivities;
ratios valid at baseline can fail under finite changes.

Arrays, booleans, complex constants, NumPy ufunc calls, and targets from another
model are unsupported operands. Use `float(value)` to freeze a scalar array
as a constant.

Use `custom_target` for full parameter arrays or direct weight, offset or response dependence.

```python
squared_days = model.custom_target(
    lambda v: v["beta"][1] ** 2,
    label="Squared Days coefficient",  # beta[1] is Days in this specific fit.
)
print(model.effect(change, target=squared_days, order=2).to_string(index=False))
```

### Callable combinations and directional orders

`combine` applies a pure JAX scalar function to targets from the same model.
Finite real constants are also accepted, with at least one Target operand.
For example, with a positive random-effect SD:

```python
import jax.numpy as jnp

combined = model.combine(
    lambda a, s, c: jnp.exp(c * a) + jnp.log(s),
    model.target("fixed", 0), model.target("sd", 0), 0.3,
    label="exp(0.3 * beta[0]) + log(sd[0])",
)
change = model.weight_change(rows=[0, 2, 5], keep=0.5)
series = model.derivatives(change, order=7, target=combined)
seventh_beta = series.beta[6]
seventh_target = series.target[6]
```

Each series entry is the actual derivative: index 0 is first order, and the
baseline is available separately as `target_value`. Derivative results are
writable NumPy arrays.

When only a Taylor prediction is needed, use `effect` instead of `derivatives`:

```python
prediction = model.effect(change, target=combined, order=7)
```

`effect` divides the kth derivative by k! and sums the
terms at t=1. For orders above two, `higher_order_correction` contains
terms 3 onward, alongside `first_order_change` and `second_order_correction`.

The function must be traceable and smooth through the requested order at the
baseline. Non-scalar, complex or nonfinite values and invalid baseline domains
raise errors. Smoothness of an arbitrary callback remains the caller's
responsibility. A positive integral order is required; booleans and floating
values are rejected. There is no fixed order cap; native tests cover orders
1 through 7. See [accuracy checks and cost](backend.md#accuracy-checks-and-cost)
for tested workloads and first-use cost.

## Offset sensitivity

Offsets add on the link scale: `add=0.1` is not a probability increment, and
`offset(log(exposure))` changes log exposure. Responses, weights, and trial counts
stay fixed.

```python
change = model.offset_change(rows=[0, 2], add=0.1)
print(model.sensitivity(target=target, rows=[0, 2], wrt="offsets"))
print(model.effect(change, target=target))
```

## Response sensitivity

`wrt="responses"` differentiates with respect to the model-frame response, the
left-hand side after formula transformations: for `log(Reaction) ~ ...` it is
log Reaction. Binomial responses are differentiated per success with each row's
trials fixed, whether the fit used `cbind(successes, failures)`, 0/1 outcomes or
proportions with trial weights. Weights and offsets stay fixed.

```python
change = model.response_change(rows=[0, 2], add=1.0)
print(model.sensitivity(target=target, rows=[0, 2], wrt="responses"))
print(model.effect(change, target=target, order=2))
```

Binomial and Poisson responses are counts, but all three supported families
use canonical links, so the fitted equations are defined for any real response.
A response derivative is the local linearization of those equations; for
example, the first-order effect of one more Poisson count in a row. Response
changes need only finite endpoints, and they are not checked against the
family's support. Derivatives keep the baseline working-residual mask fixed,
as for weights and offsets. Targets such as `residual_sd`, and Gaussian `sd`
and `variance`, depend directly on the response; that direct term is included.
`custom_target` callbacks read the response as `v["responses"]`.

## Mixed second-order sensitivity

```python
weights = model.weight_change(rows=[0, 2], keep=0.8)
offsets = model.offset_change(rows=[1], add=0.01)
joint = model.change(weight_deltas={0: -0.2, 2: -0.2},
                     offset_deltas={1: 0.01})
print(model.effect(joint, target=target, order=2))
print(model.curvature(weights, other=offsets, target=target))
```

The deltas above assume unit weights; use `weight_change` for fractional changes.
`curvature` returns a derivative; `effect(order=2)` includes half the directional
second derivative as the Taylor correction.

### Second-order limitations

Queries above first order remain available with zero baseline weights, boundary
covariance coordinates and active safeguards. Diagnostics report their counts
and raw Gaussian PWRSS. Derivatives follow the implemented guarded equations and
the frozen baseline residual mask. At a safeguard boundary, the reported local
derivative need not describe a perturbation that crosses into another branch.
Nonfinite results and failed required factorizations still raise errors without
refitting or reducing the requested order.

Higher order need not improve a large-change prediction, including when the
endpoint sets weights to zero. These are local Taylor approximations. See the
[derivative equations](backend.md).

[fixef-doc]: https://lme4.github.io/lme4/reference/fixef.html
[ranef-doc]: https://lme4.github.io/lme4/reference/ranef.html
[varcorr-doc]: https://lme4.github.io/lme4/reference/VarCorr.html
[getme-doc]: https://lme4.github.io/lme4/reference/getME.html
[predict-doc]: https://lme4.github.io/lme4/reference/predict.merMod.html
