"""Restricted, vectorized mathematical formulas for derived observation columns."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd


MAX_EXPRESSION_LENGTH = 500
MAX_AST_NODES = 100
MAX_AST_DEPTH = 20
ALLOWED_FUNCTIONS = frozenset({"col", "sqrt", "abs", "log", "exp"})
_BINARY_OPERATORS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.Pow: np.power,
}
_UNARY_OPERATORS = {ast.UAdd: np.positive, ast.USub: np.negative}


@dataclass(frozen=True)
class FormulaDefinition:
    """User-supplied definition for one calculated column."""

    name: str
    expression: str
    unit: str = ""


@dataclass(frozen=True)
class CalculationStep:
    """Representative row-level inputs and result for a derived calculation."""

    row: int
    inputs: tuple[tuple[str, float], ...]
    result: float | None


@dataclass(frozen=True)
class FormulaProvenance:
    """Resolved formula metadata and representative calculation steps."""

    name: str
    expression: str
    unit: str
    dependencies: tuple[str, ...]
    steps: tuple[CalculationStep, ...]


@dataclass(frozen=True)
class FormulaIssue:
    """Actionable formula problem, optionally tied to one-based observation rows."""

    kind: str
    message: str
    formula: str = ""
    rows: tuple[int, ...] = ()


@dataclass
class FormulaEvaluation:
    """Derived data, provenance, and all formula validation issues."""

    data: pd.DataFrame
    definitions: tuple[FormulaDefinition, ...]
    provenance: tuple[FormulaProvenance, ...]
    issues: list[FormulaIssue]

    @property
    def is_valid(self) -> bool:
        return not self.issues

    @property
    def derived_names(self) -> tuple[str, ...]:
        return tuple(definition.name for definition in self.definitions)


@dataclass(frozen=True)
class _ParsedFormula:
    tree: ast.Expression
    references: tuple[str, ...]


def _row_numbers(mask: pd.Series | np.ndarray) -> tuple[int, ...]:
    values = np.asarray(mask, dtype=bool)
    return tuple((np.flatnonzero(values) + 1).tolist())


def _parse_formula(expression: str) -> _ParsedFormula:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Formula must not be empty.")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Formula exceeds the {MAX_EXPRESSION_LENGTH}-character limit.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Formula syntax is invalid: {exc.msg}.") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise ValueError(f"Formula exceeds the {MAX_AST_NODES}-node complexity limit.")
    if max((getattr(node, "col_offset", 0) for node in nodes), default=0) > MAX_EXPRESSION_LENGTH:
        raise ValueError("Formula is too complex.")

    references: list[str] = []
    for node in nodes:
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
                raise ValueError("Only col, sqrt, abs, log, and exp calls are allowed.")
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed in formulas.")
            if node.func.id == "col":
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                    raise ValueError('col() requires exactly one quoted column name.')
                references.append(node.args[0].value)
            elif len(node.args) != 1:
                raise ValueError(f"{node.func.id}() requires exactly one argument.")
        elif isinstance(node, ast.Name):
            is_function_name = any(
                isinstance(call, ast.Call) and call.func is node for call in ast.walk(tree)
            )
            if node.id not in ALLOWED_FUNCTIONS or not is_function_name:
                raise ValueError("Bare names are not allowed; use col(\"column name\").")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float, str)):
                raise ValueError("Only finite numeric constants are allowed.")
            if isinstance(node.value, (int, float)) and not np.isfinite(node.value):
                raise ValueError("Numeric constants must be finite.")
        elif isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub, ast.Call)):
            continue
        elif isinstance(node, ast.Load):
            continue
        else:
            raise ValueError(f"Unsupported syntax: {type(node).__name__}.")

    # A string literal anywhere other than col("...") is rejected explicitly.
    for parent in ast.walk(tree):
        if isinstance(parent, ast.Constant) and isinstance(parent.value, str):
            if not isinstance(getattr(parent, "_col_argument", None), bool):
                allowed = any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "col"
                    and parent in call.args
                    for call in ast.walk(tree)
                )
                if not allowed:
                    raise ValueError("String constants are only allowed inside col().")

    depth = 0

    def visit(node: ast.AST, current: int = 0) -> None:
        nonlocal depth
        depth = max(depth, current)
        for child in ast.iter_child_nodes(node):
            visit(child, current + 1)

    visit(tree)
    if depth > MAX_AST_DEPTH:
        raise ValueError(f"Formula exceeds the {MAX_AST_DEPTH}-level depth limit.")
    return _ParsedFormula(tree=tree, references=tuple(dict.fromkeys(references)))


def _numeric_column(frame: pd.DataFrame, name: str) -> tuple[pd.Series, np.ndarray]:
    raw = frame[name]
    numeric = pd.to_numeric(raw, errors="coerce").astype(float)
    invalid = numeric.isna().to_numpy() | ~np.isfinite(numeric.to_numpy())
    return numeric, invalid


def _evaluate_node(
    node: ast.AST,
    columns: dict[str, pd.Series],
    issues: list[FormulaIssue],
    formula_name: str,
    index: pd.Index,
) -> pd.Series:
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, columns, issues, formula_name, index)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return pd.Series(float(node.value), index=index)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        value = _evaluate_node(node.operand, columns, issues, formula_name, index)
        with np.errstate(all="ignore"):
            return pd.Series(_UNARY_OPERATORS[type(node.op)](value), index=value.index)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left, columns, issues, formula_name, index)
        right = _evaluate_node(node.right, columns, issues, formula_name, index)
        if isinstance(node.op, ast.Div):
            zero_rows = _row_numbers(right == 0)
            if zero_rows:
                issues.append(FormulaIssue("division_by_zero", "Division by zero occurred.", formula_name, zero_rows))
        with np.errstate(all="ignore"):
            result = _BINARY_OPERATORS[type(node.op)](left, right)
        return pd.Series(result, index=left.index)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        function = node.func.id
        if function == "col":
            return columns[node.args[0].value]
        value = _evaluate_node(node.args[0], columns, issues, formula_name, index)
        if function == "sqrt":
            invalid_rows = _row_numbers(value < 0)
            if invalid_rows:
                issues.append(FormulaIssue("invalid_domain", "sqrt() requires a nonnegative input.", formula_name, invalid_rows))
            operation = np.sqrt
        elif function == "log":
            invalid_rows = _row_numbers(value <= 0)
            if invalid_rows:
                issues.append(FormulaIssue("invalid_domain", "log() requires a positive input.", formula_name, invalid_rows))
            operation = np.log
        elif function == "abs":
            operation = np.abs
        elif function == "exp":
            operation = np.exp
        else:
            raise ValueError(f"Unsupported function: {function}.")
        with np.errstate(all="ignore"):
            return pd.Series(operation(value), index=value.index)
    raise ValueError(f"Unsupported syntax: {type(node).__name__}.")


def _steps(
    frame: pd.DataFrame,
    references: Iterable[str],
    values: pd.Series,
    limit: int = 3,
) -> tuple[CalculationStep, ...]:
    references = tuple(references)
    output: list[CalculationStep] = []
    for index in range(min(limit, len(frame))):
        inputs: list[tuple[str, float]] = []
        for reference in references:
            if reference not in frame.columns:
                continue
            value = pd.to_numeric(pd.Series([frame.iloc[index][reference]]), errors="coerce").iloc[0]
            if pd.notna(value) and np.isfinite(float(value)):
                inputs.append((reference, float(value)))
        result = values.iloc[index]
        output.append(CalculationStep(index + 1, tuple(inputs), float(result) if np.isfinite(result) else None))
    return tuple(output)


def evaluate_formulas(
    frame: pd.DataFrame,
    definitions: Iterable[FormulaDefinition],
) -> FormulaEvaluation:
    """Evaluate derived columns in dependency order without mutating ``frame``."""

    definitions = tuple(definitions)
    result = frame.copy(deep=True)
    issues: list[FormulaIssue] = []
    provenance: list[FormulaProvenance] = []
    by_name: dict[str, FormulaDefinition] = {}
    parsed: dict[str, _ParsedFormula] = {}

    for definition in definitions:
        if not isinstance(definition.name, str) or not definition.name.strip():
            issues.append(FormulaIssue("invalid_name", "Calculated column name must not be empty."))
            continue
        if definition.name in frame.columns or definition.name in by_name:
            issues.append(FormulaIssue("duplicate_name", f"Calculated column '{definition.name}' already exists."))
            continue
        try:
            parsed[definition.name] = _parse_formula(definition.expression)
        except ValueError as exc:
            issues.append(FormulaIssue("invalid_formula", str(exc), definition.name))
            continue
        by_name[definition.name] = definition

    dependencies: dict[str, tuple[str, ...]] = {}
    for name, parsed_formula in parsed.items():
        missing = tuple(reference for reference in parsed_formula.references if reference not in frame.columns and reference not in by_name)
        if missing:
            issues.append(FormulaIssue("undefined_column", f"Undefined column reference(s): {', '.join(missing)}.", name))
        dependencies[name] = parsed_formula.references

    order: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str, path: tuple[str, ...] = ()) -> None:
        if name in visited:
            return
        if name in visiting:
            cycle = " -> ".join(path + (name,))
            issues.append(FormulaIssue("circular_reference", f"Circular calculated-column dependency: {cycle}.", name))
            return
        visiting.add(name)
        for dependency in dependencies.get(name, ()):
            if dependency in by_name:
                visit(dependency, path + (name,))
        visiting.remove(name)
        visited.add(name)
        order.append(name)

    for name in by_name:
        visit(name)

    numeric_cache: dict[str, pd.Series] = {}
    for name in frame.columns:
        numeric_cache[name], _ = _numeric_column(frame, name)

    for name in order:
        definition = by_name[name]
        parsed_formula = parsed[name]
        reference_columns: dict[str, pd.Series] = {}
        for reference in parsed_formula.references:
            if reference in numeric_cache:
                numeric = numeric_cache[reference]
                invalid = numeric.isna().to_numpy() | ~np.isfinite(numeric.to_numpy())
                if invalid.any() and reference in frame.columns:
                    issues.append(
                        FormulaIssue(
                            "invalid_input",
                            f"Referenced column '{reference}' contains nonnumeric or nonfinite values.",
                            name,
                            _row_numbers(invalid),
                        )
                    )
                reference_columns[reference] = numeric
            elif reference in frame.columns:
                reference_columns[reference], _ = _numeric_column(frame, reference)
            else:
                reference_columns[reference] = pd.Series(np.nan, index=result.index)
        try:
            values = _evaluate_node(parsed_formula.tree, reference_columns, issues, name, result.index)
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(FormulaIssue("evaluation_error", str(exc), name))
            values = pd.Series(np.nan, index=result.index, dtype=float)
        values = pd.to_numeric(values, errors="coerce").astype(float)
        nonfinite = ~np.isfinite(values.to_numpy())
        if nonfinite.any():
            issues.append(
                FormulaIssue(
                    "nonfinite_result",
                    f"Calculated column '{name}' produced nonfinite results.",
                    name,
                    _row_numbers(nonfinite),
                )
            )
        result[name] = values
        numeric_cache[name] = values
        provenance.append(
            FormulaProvenance(
                name=name,
                expression=definition.expression,
                unit=definition.unit,
                dependencies=parsed_formula.references,
                steps=_steps(result, parsed_formula.references, values),
            )
        )

    return FormulaEvaluation(result, definitions, tuple(provenance), issues)
