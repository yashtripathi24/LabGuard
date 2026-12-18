"""Restricted scalar expressions used by configuration-based workflows."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np


MAX_SCALAR_EXPRESSION_LENGTH = 500
MAX_SCALAR_AST_NODES = 80
MAX_SCALAR_AST_DEPTH = 15
_FUNCTIONS = frozenset({"fit", "constant", "sqrt", "abs", "log", "exp"})
_PROPERTIES = frozenset({"slope", "intercept", "r_squared", "rmse", "sse"})
_BINARY = {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow}
_UNARY = {ast.UAdd, ast.USub}


class ScalarExpressionError(ValueError):
    """Raised when a final-result expression is invalid or unavailable."""


@dataclass(frozen=True)
class ScalarExpressionInfo:
    tree: ast.Expression
    fit_references: tuple[tuple[str, str], ...]


def parse_scalar_expression(expression: str, constant_names: tuple[str, ...] = ()) -> ScalarExpressionInfo:
    if not isinstance(expression, str) or not expression.strip():
        raise ScalarExpressionError("Final-result expression must not be empty.")
    if len(expression) > MAX_SCALAR_EXPRESSION_LENGTH:
        raise ScalarExpressionError("Final-result expression is too long.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ScalarExpressionError(f"Final-result expression syntax is invalid: {exc.msg}.") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_SCALAR_AST_NODES:
        raise ScalarExpressionError("Final-result expression exceeds the complexity limit.")
    allowed_names = {"pi", "e", *constant_names}
    fit_references: list[tuple[str, str]] = []
    for node in nodes:
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
                raise ScalarExpressionError("Only fit, constant, sqrt, abs, log, and exp calls are allowed.")
            if node.keywords:
                raise ScalarExpressionError("Keyword arguments are not allowed.")
            if node.func.id == "fit":
                if len(node.args) != 2 or not all(isinstance(arg, ast.Constant) and isinstance(arg.value, str) for arg in node.args):
                    raise ScalarExpressionError('fit() requires two quoted strings: fit("id", "property").')
                if node.args[1].value not in _PROPERTIES:
                    raise ScalarExpressionError(f"Unsupported regression property: {node.args[1].value}.")
                fit_references.append((node.args[0].value, node.args[1].value))
            elif node.func.id == "constant":
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                    raise ScalarExpressionError('constant() requires one quoted constant name.')
            elif len(node.args) != 1:
                raise ScalarExpressionError(f"{node.func.id}() requires one argument.")
        elif isinstance(node, ast.Name):
            called = any(isinstance(call, ast.Call) and call.func is node for call in ast.walk(tree))
            if not called and node.id not in allowed_names:
                raise ScalarExpressionError(f"Name '{node.id}' is not an allowed constant.")
            if called and node.id not in _FUNCTIONS:
                raise ScalarExpressionError(f"Function '{node.id}' is not allowed.")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float, str)):
                raise ScalarExpressionError("Only finite numeric constants and quoted function arguments are allowed.")
            if isinstance(node.value, (int, float)) and not np.isfinite(node.value):
                raise ScalarExpressionError("Numeric constants must be finite.")
            if isinstance(node.value, str):
                allowed_string = any(
                    isinstance(call, ast.Call)
                    and call.func is not None
                    and node in call.args
                    and isinstance(call.func, ast.Name)
                    and call.func.id in {"fit", "constant"}
                    for call in ast.walk(tree)
                )
                if not allowed_string:
                    raise ScalarExpressionError("String constants are only allowed in fit() or constant().")
        elif isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load, *tuple(_BINARY), *tuple(_UNARY))):
            continue
        else:
            raise ScalarExpressionError(f"Unsupported scalar syntax: {type(node).__name__}.")

    depth = 0

    def walk(node: ast.AST, current: int = 0) -> None:
        nonlocal depth
        depth = max(depth, current)
        for child in ast.iter_child_nodes(node):
            walk(child, current + 1)

    walk(tree)
    if depth > MAX_SCALAR_AST_DEPTH:
        raise ScalarExpressionError("Final-result expression exceeds the depth limit.")
    return ScalarExpressionInfo(tree, tuple(dict.fromkeys(fit_references)))


def _finite(value: float, context: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ScalarExpressionError(f"{context} produced a nonfinite result.")
    return value


def evaluate_scalar_expression(
    expression: str,
    *,
    fits: Mapping[str, object],
    constants: Mapping[str, float] | None = None,
) -> tuple[float, tuple[tuple[str, float], ...]]:
    """Evaluate a safe scalar expression and return value plus substitutions."""

    constants = dict(constants or {})
    info = parse_scalar_expression(expression, tuple(constants))
    substitutions: list[tuple[str, float]] = []

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return math.pi
            if node.id == "e":
                return math.e
            if node.id in constants:
                value = _finite(constants[node.id], f"constant '{node.id}'")
                substitutions.append((node.id, value))
                return value
            raise ScalarExpressionError(f"Undefined constant '{node.id}'.")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            value = evaluate(node.operand)
            return _finite(+value if isinstance(node.op, ast.UAdd) else -value, "Unary operation")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left = evaluate(node.left)
            right = evaluate(node.right)
            try:
                if isinstance(node.op, ast.Add):
                    result = left + right
                elif isinstance(node.op, ast.Sub):
                    result = left - right
                elif isinstance(node.op, ast.Mult):
                    result = left * right
                elif isinstance(node.op, ast.Div):
                    if right == 0:
                        raise ScalarExpressionError("Division by zero in final-result expression.")
                    result = left / right
                else:
                    result = left**right
            except ScalarExpressionError:
                raise
            except (OverflowError, ZeroDivisionError, ValueError) as exc:
                raise ScalarExpressionError("Arithmetic operation failed or overflowed.") from exc
            return _finite(result, "Arithmetic operation")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = node.func.id
            if function == "fit":
                fit_id, property_name = node.args[0].value, node.args[1].value
                if fit_id not in fits:
                    raise ScalarExpressionError(f"Regression fit '{fit_id}' is unavailable.")
                fit = fits[fit_id]
                value = getattr(fit, property_name, None)
                if value is None:
                    raise ScalarExpressionError(f"Regression property '{property_name}' is unavailable.")
                value = _finite(value, f"fit('{fit_id}', '{property_name}')")
                substitutions.append((f"fit('{fit_id}', '{property_name}')", value))
                return value
            if function == "constant":
                name = node.args[0].value
                if name not in constants:
                    raise ScalarExpressionError(f"Undefined constant '{name}'.")
                value = _finite(constants[name], f"constant '{name}'")
                substitutions.append((f"constant('{name}')", value))
                return value
            value = evaluate(node.args[0])
            try:
                if function == "sqrt":
                    if value < 0:
                        raise ScalarExpressionError("sqrt() requires a nonnegative value.")
                    result = math.sqrt(value)
                elif function == "abs":
                    result = abs(value)
                elif function == "log":
                    if value <= 0:
                        raise ScalarExpressionError("log() requires a positive value.")
                    result = math.log(value)
                else:
                    result = math.exp(value)
            except OverflowError as exc:
                raise ScalarExpressionError(f"{function}() overflowed.") from exc
            return _finite(result, f"{function}()")
        raise ScalarExpressionError(f"Unsupported scalar syntax: {type(node).__name__}.")

    return _finite(evaluate(info.tree), "Final-result expression"), tuple(substitutions)
