"""Model-bound scalar target expressions, selection and construction."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from numbers import Integral
from typing import Never, Self, TYPE_CHECKING, cast
import operator

from jax import Array
from jax.typing import ArrayLike
import jax.numpy as jnp
import numpy as np

from nudge.api.parameters import _parameter_value, parameter_entries
from nudge.api.validation import require_model_owner
from nudge.sensitivity.inputs import baseline_inputs, normalized_response
from nudge.sensitivity.likelihood import guarded_mean, scale_variance
from nudge.sensitivity.target_projection import (
    PreparedTarget,
    callback_arguments,
    ScalarTargetFunction as ScalarTargetFunction,
)
from nudge.validation import _validated_indices, real_scalar

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel


@dataclass(frozen=True, eq=False)
class Target:
    """One model-bound scalar output, composable with +, -, *, and /."""

    _owner: SensitivityModel = field(repr=False)
    _function: ScalarTargetFunction = field(repr=False)
    label: str
    _checked_function: ScalarTargetFunction | None = field(default=None, repr=False)

    # Let reflected Python operators validate NumPy scalars; reject ufuncs.
    __array_ufunc__ = None

    @cached_property
    def _derivatives(self) -> PreparedTarget:
        baseline = self._owner._baseline
        snapshot = baseline.snapshot
        state, design = snapshot.state, snapshot.design
        value = self._checked_value(callback_arguments(
            snapshot, state.beta, state.u, state.theta, baseline_inputs(design),
        ))
        return PreparedTarget(baseline, self._function, float(value))

    def _checked_value(self, values: Mapping[str, Array]) -> Array:
        """Evaluate concrete values only; never call inside a JAX transform."""
        function = self._function if self._checked_function is None else self._checked_function
        value = real_scalar(function(values))
        if not np.isfinite(np.asarray(value)):
            raise ValueError(f"Target {self.label!r} is not finite at the baseline.")
        return value

    def _binary(
        self,
        other: TargetOperand,
        operation: Callable[..., ArrayLike],
        symbol: str,
        *,
        reverse: bool = False,
    ) -> Target:
        operand = _target_operand(self._owner, other)
        left, right = (operand, self) if reverse else (self, operand)
        if symbol == "/" and not reverse and not isinstance(other, Target):
            if float(other) == 0.:
                raise ValueError("A literal target denominator must be nonzero.")
        return _composition(
            self._owner, operation, (left, right), f"({left.label} {symbol} {right.label})",
            denominator=1 if symbol == "/" else None,
        )

    def __add__(self, other: TargetOperand) -> Target:
        return self._binary(other, operator.add, "+")

    def __radd__(self, other: TargetOperand) -> Target:
        return self._binary(other, operator.add, "+", reverse=True)

    def __sub__(self, other: TargetOperand) -> Target:
        return self._binary(other, operator.sub, "-")

    def __rsub__(self, other: TargetOperand) -> Target:
        return self._binary(other, operator.sub, "-", reverse=True)

    def __mul__(self, other: TargetOperand) -> Target:
        return self._binary(other, operator.mul, "*")

    def __rmul__(self, other: TargetOperand) -> Target:
        return self._binary(other, operator.mul, "*", reverse=True)

    def __truediv__(self, other: TargetOperand) -> Target:
        return self._binary(other, operator.truediv, "/")

    def __rtruediv__(self, other: TargetOperand) -> Target:
        return self._binary(other, operator.truediv, "/", reverse=True)

    def __neg__(self) -> Target:
        return _composition(self._owner, operator.neg, (self,), f"(-{self.label})")

    def __pos__(self) -> Self:
        return self

    def __bool__(self) -> Never:
        raise TypeError("A Target is an expression, not a Boolean value.")

    def named(self, label: str) -> Self:
        """Return this output with a new display label; do not mutate it."""
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label must be a nonempty string.")
        renamed = replace(self, label=label)
        prepared = self.__dict__.get("_derivatives")
        if prepared is not None:
            object.__setattr__(renamed, "_derivatives", prepared)
        return renamed


TargetOperand = Target | int | float | np.integer | np.floating


def _target_operand(model: SensitivityModel, value: TargetOperand) -> Target:
    """Normalize a same-model target or a finite Python/NumPy real constant."""
    if isinstance(value, Target):
        require_model_owner(model, value, Target)
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            "Target operands must be targets from the same prepared model "
            "or finite Python/NumPy real numeric scalars; arrays are unsupported."
        )
    try:
        constant = float(value)
    except OverflowError as exc:
        raise ValueError("Target constants must be finite float64 values.") from exc
    if not np.isfinite(constant):
        raise ValueError("Target constants must be finite float64 values.")
    return Target(model, lambda values: jnp.asarray(constant, dtype=jnp.float64), repr(constant))


def _composition(
    model: SensitivityModel,
    function: Callable[..., ArrayLike],
    operands: tuple[Target, ...],
    label: str,
    *,
    denominator: int | None = None,
) -> Target:
    """Construct one expression, with separate traced and concrete evaluation."""
    functions = tuple(operand._function for operand in operands)

    def evaluate(arguments: Mapping[str, Array]) -> Array:
        values = tuple(real_scalar(function(arguments)) for function in functions)
        return real_scalar(function(*values))

    def checked_evaluate(arguments: Mapping[str, Array]) -> ArrayLike:
        values = tuple(operand._checked_value(arguments) for operand in operands)
        if denominator is not None and float(values[denominator]) == 0.:
            raise ValueError(f"Denominator {operands[denominator].label!r} is zero at the baseline.")
        return function(*values)

    return Target(model, evaluate, label, _checked_function=checked_evaluate)


def combine(
    model: SensitivityModel,
    function: Callable[..., ArrayLike],
    *targets: TargetOperand,
    label: str,
) -> Target:
    """Compose a pure smooth JAX scalar function over same-model targets."""
    if not callable(function):
        raise TypeError("function must be callable.")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a nonempty string.")
    if not any(isinstance(value, Target) for value in targets):
        raise ValueError("combine requires at least one Target from this prepared model.")
    operands = tuple(_target_operand(model, value) for value in targets)
    return _composition(model, function, operands, label)


def builtin_target_function(
    model: SensitivityModel,
    kind: str,
    args: tuple[int, ...],
) -> ScalarTargetFunction:
    snapshot = model._baseline.snapshot
    design, ops = snapshot.design, snapshot.ops
    family, settings = snapshot.family.name, snapshot.settings
    if kind in ("mean", "link"):
        i = args[0]
        rows, values = ops.Zt_csc.column_entries([i])
        x_row, z_indices, z_values = design.X[i], rows[0], values[0]

        def predictor(values: Mapping[str, Array]) -> Array:
            eta = x_row @ values["beta"] + z_values @ values["b"][z_indices] + values["offsets"][i]
            return eta if kind == "link" else guarded_mean(family, eta, settings=settings)

        return predictor
    def evaluate(values: Mapping[str, Array]) -> Array:
        beta, u, theta, b = values["beta"], values["u"], values["theta"], values["b"]
        rows = (tuple(ops.lambda_row(theta, i) for i in args)
                if kind in ("sd", "variance", "correlation") else ())
        scale2 = (scale_variance(beta, u, theta, values["weights"], values["offsets"], snapshot,
                                 normalized_response(values["responses"], design.response))
                  if kind in ("residual_sd", "sd", "variance") else None)
        return _parameter_value(kind, args, beta, u, theta, b,
                                lambda_rows=rows, scale2=scale2)
    return evaluate

def target(model: SensitivityModel, kind: str, key: int | np.integer | str | None = None) -> Target:
    """Choose one scalar output, e.g. target("fixed", "Days").

    Parameter keys come from parameters(kind): exact name or zero-based index.
    mean/link require a zero-based fitted-row key from rows(); they include
    all fitted random effects. residual_sd takes no key (Gaussian only).
    """
    if not isinstance(kind, str):
        raise TypeError("kind must be a supported string.")
    if kind in ("mean", "link"):
        if not isinstance(key, Integral) or isinstance(key, (bool, np.bool_)):
            raise TypeError("key must be a zero-based fitted-row position; inspect model.rows().")
        i = int(_validated_indices([key], int(model.design.n_obs))[0])
        return Target(model, builtin_target_function(model, kind, (i,)), f"{kind}[{i}]")
    catalog = parameter_entries(model, kind)
    if key is None and kind != "residual_sd":
        raise ValueError(f"Supply an index or exact name from model.parameters({kind!r}).")
    if kind == "residual_sd":
        if key is not None:
            raise ValueError("residual_sd does not take a key.")
        record = catalog[0]
    elif isinstance(key, str):
        matches = [r for r in catalog if r["name"] == key]
        if len(matches) != 1:
            indices = [r["index"] for r in matches]
            raise ValueError(f"Name {key!r} must have one match; matched indices: {indices}. "
                             f"Inspect parameters({kind!r}); names may be unavailable.")
        record = matches[0]
    else:
        i = int(_validated_indices([cast(int, key)], len(catalog))[0])
        record = catalog[i]
    label = f"{kind}[{record['index']}]"
    if record["name"] is not None:
        label += f": {record['name']}"
    return Target(model, builtin_target_function(model, kind, record["_coordinate_indices"]), label)

def custom_target(model: SensitivityModel, function: ScalarTargetFunction, *, label: str) -> Target:
    """Create a target from a pure, JAX-differentiable scalar callback.

    The callback receives one mapping. Its keys are the state blocks "beta",
    "u", "theta" and "b" (b = Lambda(theta) @ u), in fitted coordinate order,
    and every differentiable input: "weights", "offsets" and "responses"
    (binomial: successes). Future inputs add keys, so read values by name.
    Return one real scalar. Use JAX operations for value-dependent
    computation; do not mutate inputs.
    """
    if not callable(function):
        raise TypeError("function must be callable.")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a nonempty string.")
    return Target(model, function, label)
