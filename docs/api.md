# API reference

Rows are zero-based positions retained by the fit.

## Prepare a model

Supply one source: `fit=`, `rds_path=`, `bundle=`, or `formula=`, `data=`, `family=`.
`data` is a pandas DataFrame; formula/data models are fitted by lme4. Supported
models use Gaussian identity (ML), binomial logit or Poisson log; REML and other
links are rejected. Imports retain fitted parameters and nAGQ.
See [preparation and solves](backend.md#preparation-and-solves) for factor repair,
finite-block requirements and diagnostic interpretation.

| Argument | Meaning |
|---|---|
| `mode` | `"ML"`; an imported fit's mode must match. |
| `n_agq` | Non-Gaussian approximation, integer 0 or 1; must match an imported fit. |
| `weights` | Raw weights in input-data order, for a new fit. |
| `control` | lme4 control for a new fit. |
| `start_theta` | Real, finite covariance starting values for a new fit. |
| `start_beta` | Real, finite fixed-effect starting values for a new non-Gaussian `n_agq=1` fit. |
| `settings` | Immutable `CalculationSettings` for factor consistency, numerical safeguards and batch sizes. |

Returns a `SensitivityModel`. `nudge.fit_bundle(...)` extracts a fit and design
without sensitivity preparation.

`WeightedRefitter.fit(weights, start_theta=None, start_beta=None)` reuses source
data for native weighted fits. `WeightedRefitter.from_model(model, data=frame,
control=control)` captures the model's options and original starts, and accepts
`fit(change)` for a change owned by that model. Supply source data containing
exactly the fitted rows, in fitted order, with unchanged formula inputs and
random-effect level identities. Formula offsets and offsets supplied outside
an imported formula are retained. Each refit starts independently; explicit
`start_beta=None` or `start_theta=None` omits that start. A per-fit `control=`
overrides the captured control; explicit `None` uses lme4 defaults.
A change with response deltas writes the changed response into a copy of the
source data. This requires the formula response to be a numeric data column,
or `cbind(successes, failures)` of two columns for binomial models (trials
stay fixed); transformed responses such as `log(y)` are rejected.
Binomial and Poisson response refits use a copy of the family whose `aic`
uses `lgamma`, because lme4's built-in `aic` is infinite (Poisson) or rounds
the counts (binomial) at non-integer counts, which stalls or distorts the fit.
At integer counts it matches the standard fit. lme4 accepts this family only
with a vector response, so `cbind(s, f)` is refit as the proportion
`s / (s + f)` with prior weights multiplied by `s + f`, as `glm()` does
internally.

For native refits alone, pass a `fit_bundle()` result to
`WeightedRefitter.from_model(bundle, data=frame, control=control)`.
This keeps the same starts and offsets without preparing sensitivity calculations.
Use `refitter.fit(weights)` with raw weights in fitted-row order. Passing a
`Change` requires the prepared model that created it.

```python
refitter = nudge.WeightedRefitter.from_model(model, data=frame, control=control)
change = model.weight_change(rows=[3, 7], keep=.8)
prediction = model.effect(change, target=target, order=2)
fit = refitter.fit(change)
actual = model.evaluate(target, fit=fit, change=change) - model.evaluate(target)
```

Pass calculation limits in one immutable settings record, for example
`prepare_sensitivity_model(rds_path="model.rds", settings=nudge.CalculationSettings(hu_trace_block_size=128))`.
`factor_consistency_tolerance` defaults to `1e-6` and controls rebuilding an
inconsistent imported sparse factor at unchanged parameters.
Available settings and defaults are documented in [constants.py](../nudge/constants.py).
Settings are fixed for each prepared model.
`first_order_batch_size` defaults to 32 and bounds temporary derivative and
solve columns. Larger batches use more temporary memory. First-order batch
calculations compile on first use and reuse the compiled function for later
inputs of the same shape; each call computes new results.
Second-order batches similarly retain a compiled calculation, including mode
projections, and use `second_order_batch_size` (default 8). Curvature matrices
reuse the first-response kernel while omitting separate mode outputs.
`make_fit_control(...)` separately accepts optimizer evaluation and stopping limits.

`model.design` is the immutable fitted design.
`bundle.model_frame` contains the R model frame after formula transformations
and row omission. Refitting requires the caller's source data.

## Inspect and select

| Method | Return value and selection |
|---|---|
| `summary()` | One-row DataFrame of model metadata and label availability. |
| `rows()` | DataFrame: `row`, original R `source_row`, `weight`, `offset`, and group codes/labels. |
| `parameters(kind="fixed")` | DataFrame: `index`, `name`, `estimate`, and group/block/term columns. |
| `group_rows(group, level)` | Fitted-row list for an exact level string, e.g. `("Subject", "308")`. |
| `target(kind, key=None)` | Scalar target selected by parameter name or zero-based catalog index. |
| `custom_target(function, label=...)` | Target from a pure JAX scalar callback of one mapping with keys `beta`, `u`, `theta`, `b`, `weights`, `offsets` and `responses`. |
| `combine(function, *targets, label=...)` | Smooth JAX scalar function of same-model targets and finite real constants; at least one target is required. |
| `evaluate(target, fit=None, change=None)` | Scalar target value at baseline or supplied fitted parameters, using baseline or changed inputs. |

Kinds are `fixed`, `random`, `theta`, `spherical`, `sd`, `variance`, `correlation`,
and Gaussian-only `residual_sd`. `random` gives conditional deviations;
SD/variance/correlation describe random-effect distributions, not standard errors.
`combine` accepts any real scalar JAX function differentiable through the
requested order. Target operands vary along the fitted path; numeric constants
and numerically captured baseline parameters stay fixed. Use `custom_target`
for scalar functions of parameter arrays or direct dependence on weights, offsets
and responses. Read callback values by key, for example
`model.custom_target(lambda v: v["beta"][1] ** 2, label="squared slope")`;
later inputs add keys without changing existing ones.
Nonscalar callbacks raise `TypeError`.

`target("mean", row)` and `target("link", row)` select the fitted mean or linear
predictor, including random effects. Binomial means are probabilities.
`target("residual_sd")` takes no key.

Targets from the same model support `+`, `-`, `*`, `/`, unary signs, and finite
real constants. Use `.named(label)` for a readable name.

For a binomial model:

```python
import jax.numpy as jnp

probability = model.target("mean", 0)
entropy = model.combine(
    lambda p: -p * jnp.log(p) - (1 - p) * jnp.log1p(-p),
    probability,
    label="Prediction entropy",
)
entropy_effect = model.effect(change, target=entropy, order=2)
```

## Changes and queries

| Method | Arguments and result |
|---|---|
| `weight_change(rows=..., keep=...)` | Retain a fraction `[0, 1]` of original weights; rows must be nonempty and unique. |
| `offset_change(rows=..., add=...)` | Finite additive offset change on the linear-predictor scale. |
| `response_change(rows=..., add=...)` | Finite additive change to the model-frame response; binomial responses change by successes with trials fixed. |
| `change(weight_deltas=..., offset_deltas=..., response_deltas=...)` | Additive `{row: delta}` mappings or dense fitted-row vectors; resulting weights must be nonnegative. |
| `sensitivity(target=..., rows=None, wrt="weights", as_array=False)` | Select weight, offset or response (`wrt="responses"`) derivatives. Omit rows for all cases. Explicit rows retain order and duplicates. Use `as_array=True` for just the derivative vector. |
| `sensitivity(rows=None, wrt="weights")` | Without a target, return a `CasewiseSensitivity` with one row per selected observation for each parameter block. |
| `sensitivity(directions=..., wrt="weights")` | Return a `DirectionalSensitivity` with one row per joint direction in a `(K, N)` matrix. |
| `rank(target=..., by=None, keep=0, direction="absolute", top=10)` | First-order row/group screening; direction is absolute/increase/decrease. `top=None` returns all. |
| `derivatives(change, order=..., target=None)` | `DerivativeSeries` of actual directional derivatives through the requested positive integral order. |
| `derivatives(changes, order=2)` | For a sequence of changes, return `SecondOrderSensitivity`. Each block in `first` and `second` has one row per change in input order. The second derivative excludes the Taylor factor of one half. |
| `effect(change, target=..., order=1)` | One-row Taylor prediction through the requested positive integral order. |
| `curvature(change, target=..., other=None)` | Mixed derivative; omitted `other` repeats the direction. |
| `curvature_matrix(weight_directions=None, target=..., offset_directions=None, response_directions=None)` | Symmetric NumPy `(K, K)` array for `(K, N)` direction rows. |

`N` counts fitted rows. Directions are additive deltas; omitted components are
zero. Changes use original weights, offsets and responses and leave the model unchanged.
Create changes through these model factories; constructing their private records
is unsupported. Explicit zero deltas and `keep=1` are valid.
An explicitly supplied `(0,N)` direction collection returns a float64 `(0,0)`
curvature matrix. Omitting every direction argument is invalid. A zero
direction still validates its target baseline.
Scalar curvature kernels are compiled lazily and reused by the target.
`curvature_matrix` computes each first response once and retains it only for
that query, using `O(K * (p + q + dim(theta)))` additional memory. Pair
evaluations are bounded by `second_order_batch_size`.
`change.directions()` returns a dictionary of dense additive vectors keyed by
input name, `"weights"`, `"offsets"` and `"responses"`, with zeros for unchanged
inputs, for array queries or independent reference calculations.
`change.inputs()` returns the changed raw weights, total offsets and responses
(binomial: successes) under the same keys. Read entries by key; later inputs add
keys without changing existing ones. Weight
changes preserve the requested `keep * original_weight` endpoint exactly;
reconstructing it from a delta can introduce floating-point cancellation.

For first derivatives of the whole fitted state, omit the target. Both batch
forms return `beta`, `u`, `theta`, and `b` arrays with one derivative per row.
Use `rows` for separate unit changes and `directions` for additive changes to
one or more inputs together. Each call uses the model's first-order batch size.

```python
import numpy as np

cases = model.sensitivity(rows=[2, 9, 2])
theta_derivatives = cases.theta[:, 0]
directions = np.zeros((2, len(model.rows())))
directions[0, [2, 9]] = -0.2
directions[1, [3, 4]] = -0.5
joint = model.sensitivity(directions=directions)
```

By default, `sensitivity(target=...)`, `rank`, `effect`, and `curvature` return pandas DataFrames.
For repeated numerical work, `model.sensitivity(target=target, as_array=True)` returns
an independent, writable float64 vector without constructing the table. This option
requires a scalar target and supports weights, offsets and responses.
`effect` reports `baseline`, `predicted_change`, and `predicted_value`;
`second_order_correction` is missing for order 1. Curvature includes both first
derivatives and the mixed second derivative.
For order 3 and above, `effect` retains `first_order_change` and
`second_order_correction`, and adds `higher_order_correction` for terms 3 through
the requested order. Each kth derivative is divided by k! in the prediction.

`derivatives` returns independent float64 NumPy arrays: `beta (order,p)`,
`u (order,q)`, `theta (order,m)`, and `b (order,q)`. With a target, it also returns
`target (order,)` and the scalar `target_value`; otherwise both are `None`.
`series.order` is the leading array dimension. Index 0 is derivative one and
index 6 is derivative seven; the baseline is not an array entry and these arrays
are not divided by factorials. Orders reject booleans, floating values and
nonpositive integers. There is no fixed order cap. See
[accuracy checks and cost](backend.md#accuracy-checks-and-cost) for tested orders
and workloads.

Weight derivatives use raw weights. Gaussian zero weighting retains the fitted
row count. See [binomial weight restrictions](sensitivity.md#selection-and-interpretation)
and [second-order limitations](sensitivity.md#second-order-limitations).

## Raw-array APIs

`p`, `q`, and `m` denote fixed-effect, random-effect, and covariance dimensions.
These queries support Gaussian ML and binomial/Poisson `nAGQ=0` or `1`.
For binomial models whose weights encode trial counts, supplied raw-weight
directions may be all zero. Nonzero trial-count-weight movement, independent
case-weight columns and the full weight gradient remain unsupported.
See the [fixed-trial restriction](sensitivity.md#selection-and-interpretation).

| Function | Inputs and returned arrays |
|---|---|
| `compute_casewise_sensitivity(model, indices=None)` | Integer indices, or all fitted rows when omitted; `CasewiseSensitivity` with `indices` and `beta (K,p)`, `u (K,q)`, `theta (K,m)`, `b (K,q)`. |
| `compute_directional_sensitivity(model, directions=None, changes=None)` | Weight directions `(K,N)` or model-owned changes of any inputs; `DirectionalSensitivity` with the same blocks. |
| `compute_offset_sensitivity(model, indices=None, directions=None)` | All fitted rows when neither selector is supplied; otherwise casewise indices or directional arrays, with the same block shapes. |
| `compute_response_sensitivity(model, indices=None, directions=None)` | As `compute_offset_sensitivity`, for model-frame responses (binomial: per success, trials fixed). |
| `compute_second_order_sensitivity(model, weight_directions=..., offset_directions=..., response_directions=..., other_weight_directions=..., other_offset_directions=..., other_response_directions=...)` | Paired `(K,N)` directions; `first`, `other_first`, `second`. Omitted `other_*` repeats the primary direction; `second` is the unscaled derivative. |
| `compute_second_order_sensitivity(model, changes=[change, ...])` | Model-owned changes replace the primary direction arrays; output rows preserve their order and duplicates. The same batch computation is reused. |
| `compute_scalar_sensitivity(model, target)` | Same-model `Target`; `value` and all-case `weight_gradient (N,)`. |
| `TargetCurvature(model, target, batch_size=None).evaluate(directions=None, changes=None)` | Weight directions `(K,N)` or model-owned changes of any inputs; two arrays `(K,)` of first and second derivatives. Batch size defaults to the model's `second_order_batch_size`. |
| `TargetCurvature(...).diagonal(indices=None)` | Raw-weight second derivatives `(K,)` in requested row order, including duplicates. Omitted indices select all fitted rows; basis directions use bounded batches. |

Derivative arrays are float64. `compute_scalar_sensitivity` also returns the
baseline target `value`.

`changes=` is keyword-only. Supply a nonempty sequence instead of primary
direction arrays; result rows preserve its order and duplicates. Changes are
expanded only within each batch. First-order queries use `first_order_batch_size`;
second-order queries use `second_order_batch_size`.

`TargetCurvature` checks the target baseline at construction and retains the
target's lazily compiled scalar batch kernel. Weight-only queries skip offset
partials. Offset-only changes support fixed-trial binomial models; nonzero weight
movement and nonempty raw-weight diagonals require independent case weights.
The `second` array is a derivative, without the Taylor factor of one half.

## Numerical state and audits

`state()` and `fit_state(fit=None)` return independent beta/u/theta/b arrays in
fitted coordinate order. `model_scale_modes(theta, u)` applies Lambda and supports
JAX targets. `random_effect_design(theta=None, indices=None)` returns a copied
sparse Z, or Z Lambda(theta), with optional fitted-row selection.

`model.at_state(state)` prepares a new model at externally supplied estimates
for the original design, weights and offsets. Pass `beta`, `u` and `theta` in
fitted order, or a dictionary from `fit_state()`. Nudge recomputes `b` from
`theta` and `u`, ignoring any supplied `b`. It keeps the calculation settings
and rebuilds the factor and derivatives without running an optimizer.

```python
refined = model.at_state({"beta": beta, "u": u, "theta": theta})
change = refined.weight_change(rows=[3], keep=0.8)
prediction = refined.effect(change, target=refined.target("fixed", 0))
```

Create targets and changes on the new model. Check stationarity with
`refined.diagnostics()` when using external estimates. Optimizer convergence
is unknown (`None`) and the native deviance is unavailable (`NaN`).

`outer_hessian()` copies the prepared Hessian: theta coordinates for Gaussian
ML/nAGQ=0, beta then theta for nAGQ=1. `diagnostics()` returns objective,
inner/outer scores, outer Hessian and the beta-profiled theta Hessian.
Numeric quality measures have no rejection thresholds:

- `inner_stationarity_residual` and `outer_stationarity_residual`: maximum absolute
  inner score scaled by its Hessian diagonal, and outer score scaled by its Cholesky factor.
- `outer_hessian_asymmetry` and, when beta is an inner coordinate, `inner_hessian_asymmetry`:
  relative Hessian skew before symmetrization.
- `factor_residual`, `full_solve_residual`, `transpose_solve_residual`: maximum
  relative residual over fixed sparse-factor and full-Jacobian action probes.
- `optimizer_code`, `convergence_message_count`: recorded native return code and
  count of lme4 convergence messages, excluding singular-fit boundary notices.
  Missing metadata is `NaN`.
- `nonpositive_weight_count`, `nonpositive_covariance_diagonal_count`,
  `working_floor_count`, `working_cap_count`, `working_masked_count`,
  `nonfinite_working_curvature_count`: numbers of affected rows or diagonal coordinates.
  Non-Gaussian fits also report `mean_guarded_count`; Gaussian fits report raw `gaussian_pwrss`.

`weight_safeguards()` copies the active-row mask and cap. `synchronize()` waits
for preparation. `model.design` contains immutable float64 JAX arrays for
`X`, raw case `weights` and total `offset`.
Its `response` record contains arrays for `y`, fixed trials, weight scaling and
likelihood constants, plus a flag indicating whether weights encode trials.
The design also contains int32 JAX `Lind`, sparse designs and labels.
The lme4 adapter fills missing weights with ones and missing offsets with zeros.
Calculation policy is available as `model.settings`.

### Manual numerical records

Manual `FittedDesign` construction supplies a `NormalizedResponse` created by
`nudge.fitted.family.normalize_response(raw, GLMMFamily(family), n_obs=N, weights=weights)`.
Normalize the response with the original raw weights before replacing absent
weights with ones; this preserves whether binomial weights encode trial counts.
The design requires explicit numerical `weights` and `offset` arrays. Fill absent
weights with ones and absent offsets with zeros.
The raw input is a response vector or binomial two-column count array. Decode R
factors at import; plain numeric binomial values must lie in `[0,1]`.

`Lme4FitResult(state=FittedState(beta=..., u=..., theta=...), deviance=..., n_agq=...)`
contains fitted beta/u/theta parameters and optimizer metadata.
`finite_parameters` reports finiteness of beta/u/theta. `has_boundary_warning`
reports lme4's boundary warning independently of convergence and parameter values.
Spherical modes `u` are required, including parameter-only refits; the sparse
factor and its effective curvature are optional.
For an existing model, use `model.at_state(state)` to change parameters.
Parameter accessors return independent writable copies. Manual non-Gaussian
results must supply the actual fitted `n_agq=0` or `1`.

Use `bundle.family.name` for the family string. Set
`CalculationSettings(working_curvature_cap=None)` to disable the curvature cap.
