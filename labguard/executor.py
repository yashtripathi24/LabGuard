"""Deterministic execution of validated declarative experiment configurations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .configuration import ExperimentConfiguration, FinalResultDefinition, validate_configuration
from .formula_engine import CalculationStep, FormulaEvaluation, evaluate_formulas
from .regression import RegressionResult, linear_regression
from .safe_expressions import ScalarExpressionError, evaluate_scalar_expression
from .validation import ValidationIssue, drop_unused_rows, validate_observations


@dataclass(frozen=True)
class ExecutionIssue:
    kind: str
    message: str
    rows: tuple[int, ...] = ()
    columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScalarCalculationStep:
    name: str
    expression: str
    substitutions: tuple[tuple[str, float], ...]
    result: float | None


@dataclass(frozen=True)
class FinalScalarResult:
    name: str
    value: float | None
    unit: str
    expression: str
    description: str = ""
    uncertainty: float | None = None
    uncertainty_note: str = "Unavailable: no uncertainty propagation is defined for this configured result."
    note: str = ""


@dataclass(frozen=True)
class PlotSpecification:
    id: str
    x: str
    y: str
    title: str
    x_label: str
    y_label: str
    x_unit: str = ""
    y_unit: str = ""
    regression_id: str | None = None
    residual: bool = False


@dataclass
class ExperimentResult:
    configuration: ExperimentConfiguration
    original_observations: pd.DataFrame
    normalized_observations: pd.DataFrame
    derived_observations: pd.DataFrame
    regressions: dict[str, RegressionResult]
    final_results: tuple[FinalScalarResult, ...]
    formula_evaluation: FormulaEvaluation | None
    scalar_steps: tuple[ScalarCalculationStep, ...]
    plot_specs: tuple[PlotSpecification, ...]
    warnings: tuple[str, ...]
    errors: tuple[ExecutionIssue, ...]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    @property
    def regression(self) -> RegressionResult | None:
        """Convenience access for configurations with one primary fit."""

        if self.configuration.regression is None:
            return None
        return self.regressions.get(self.configuration.regression.id)

    @property
    def unavailable_uncertainties(self) -> tuple[str, ...]:
        return tuple(
            f"{result.name}: {result.uncertainty_note}"
            for result in self.final_results
            if result.uncertainty is None
        )


class WorkflowExecutor:
    """Execute one linear-regression-or-calculation workflow without Streamlit."""

    def execute(self, configuration: ExperimentConfiguration, observations: pd.DataFrame) -> ExperimentResult:
        validate_configuration(configuration)
        if not isinstance(observations, pd.DataFrame):
            raise TypeError("observations must be a pandas DataFrame.")

        original = observations.copy(deep=True)
        # Empty editor rows are placeholders, not measurements. Keep the
        # untouched table in ``original`` while executing only entered rows.
        entered = drop_unused_rows(original)
        normalized = entered.copy(deep=True)
        errors: list[ExecutionIssue] = []
        warnings: list[str] = []

        for variable in configuration.inputs:
            if variable.column not in entered.columns:
                issue = ExecutionIssue(
                    "missing_column",
                    f"Required input column '{variable.column}' is missing." if variable.required else f"Optional input column '{variable.column}' is missing.",
                    columns=(variable.column,),
                )
                (errors if variable.required else warnings).append(issue if variable.required else issue.message)
                normalized[variable.identifier] = np.nan
                continue
            numeric = pd.to_numeric(entered[variable.column], errors="coerce").astype(float)
            invalid = numeric.isna().to_numpy() | ~np.isfinite(numeric.to_numpy())
            if invalid.any() and "finite" in variable.validation:
                errors.append(
                    ExecutionIssue(
                        "invalid_input",
                        f"Input '{variable.identifier}' contains missing, nonnumeric, or nonfinite observations.",
                        tuple((np.flatnonzero(invalid) + 1).tolist()),
                        (variable.column,),
                    )
                )
            converted = numeric * variable.conversion_factor + variable.conversion_offset
            normalized[variable.identifier] = converted
            self._check_rules(variable.identifier, variable.column, converted, variable.validation, errors)

        formula_evaluation = evaluate_formulas(normalized, configuration.derived_columns)
        normalized = formula_evaluation.data
        errors.extend(self._formula_issues(formula_evaluation))

        regressions: dict[str, RegressionResult] = {}
        if configuration.regression is not None and not errors:
            regression_config = configuration.regression
            validation = validate_observations(normalized, regression_config.x, regression_config.y)
            errors.extend(self._validation_issues(validation.issues))
            if not errors:
                fit = linear_regression(
                    validation.numeric_data[regression_config.x],
                    validation.numeric_data[regression_config.y],
                )
                regressions[regression_config.id] = fit
                if regression_config.slope_sign == "positive" and fit.slope <= 0:
                    errors.append(ExecutionIssue("invalid_slope", "Configured regression slope must be positive."))
                elif regression_config.slope_sign == "negative" and fit.slope >= 0:
                    errors.append(ExecutionIssue("invalid_slope", "Configured regression slope must be negative."))

        final_results: list[FinalScalarResult] = []
        scalar_steps: list[ScalarCalculationStep] = []
        for definition in configuration.final_results:
            if errors:
                final_results.append(
                    FinalScalarResult(
                        definition.name,
                        None,
                        definition.unit,
                        definition.expression,
                        definition.description,
                        note="Unavailable because workflow validation errors remain.",
                    )
                )
                continue
            try:
                value, substitutions = evaluate_scalar_expression(
                    definition.expression,
                    fits=regressions,
                    constants=configuration.constants,
                )
            except ScalarExpressionError as exc:
                errors.append(ExecutionIssue("final_result", f"{definition.name}: {exc}"))
                final_results.append(
                    FinalScalarResult(
                        definition.name,
                        None,
                        definition.unit,
                        definition.expression,
                        definition.description,
                        note=str(exc),
                    )
                )
                continue
            final_results.append(
                FinalScalarResult(
                    definition.name,
                    value,
                    definition.unit,
                    definition.expression,
                    definition.description,
                )
            )
            scalar_steps.append(ScalarCalculationStep(definition.name, definition.expression, substitutions, value))

        available = set(normalized.columns)
        plot_specs = tuple(
            PlotSpecification(
                graph.id,
                graph.x,
                graph.y,
                graph.title or graph.id,
                graph.x_label or graph.x,
                graph.y_label or graph.y,
                graph.x_unit,
                graph.y_unit,
                graph.regression_id,
                graph.residual,
            )
            for graph in configuration.graphs
            if graph.x in available and graph.y in available
        )
        derived = normalized.loc[:, [item.name for item in configuration.derived_columns if item.name in normalized.columns]].copy()
        return ExperimentResult(
            configuration,
            original,
            normalized,
            derived,
            regressions,
            tuple(final_results),
            formula_evaluation,
            tuple(scalar_steps),
            plot_specs,
            tuple(warnings),
            tuple(errors),
        )

    @staticmethod
    def _check_rules(
        identifier: str,
        column: str,
        values: pd.Series,
        rules: tuple[str, ...],
        errors: list[ExecutionIssue],
    ) -> None:
        numeric = values.to_numpy(dtype=float)
        if "positive" in rules:
            invalid = np.isfinite(numeric) & (numeric <= 0)
            if invalid.any():
                errors.append(ExecutionIssue("physical_constraint", f"Input '{identifier}' must be positive.", tuple((np.flatnonzero(invalid) + 1).tolist()), (column,)))
        if "nonnegative" in rules:
            invalid = np.isfinite(numeric) & (numeric < 0)
            if invalid.any():
                errors.append(ExecutionIssue("physical_constraint", f"Input '{identifier}' must be nonnegative.", tuple((np.flatnonzero(invalid) + 1).tolist()), (column,)))
        if "integer" in rules:
            invalid = np.isfinite(numeric) & (numeric != np.floor(numeric))
            if invalid.any():
                errors.append(ExecutionIssue("physical_constraint", f"Input '{identifier}' must contain integer values.", tuple((np.flatnonzero(invalid) + 1).tolist()), (column,)))

    @staticmethod
    def _formula_issues(evaluation: FormulaEvaluation) -> list[ExecutionIssue]:
        return [
            ExecutionIssue(issue.kind, issue.message, issue.rows)
            for issue in evaluation.issues
        ]

    @staticmethod
    def _validation_issues(issues: list[ValidationIssue]) -> list[ExecutionIssue]:
        return [ExecutionIssue(issue.kind, issue.message, issue.rows, issue.columns) for issue in issues]


def execute_workflow(configuration: ExperimentConfiguration, observations: pd.DataFrame) -> ExperimentResult:
    """Convenience entry point for deterministic configuration execution."""

    return WorkflowExecutor().execute(configuration, observations)
