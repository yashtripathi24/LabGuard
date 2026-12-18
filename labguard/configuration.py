"""Validated, JSON-serializable schemas for declarative experiments."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .formula_engine import FormulaDefinition, evaluate_formulas
from .safe_expressions import parse_scalar_expression


CONFIGURATION_VERSION = "1.0"
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INPUT_RULES = frozenset({"finite", "positive", "nonnegative", "integer"})


class ConfigurationError(ValueError):
    """Raised when a declarative experiment configuration is unsafe or inconsistent."""


def _text(value: Any, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ConfigurationError(f"{field} must be a non-empty string.")
    return value


def _tuple_text(values: Any, field: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if not isinstance(values, (list, tuple)) or not all(isinstance(value, str) and value.strip() for value in values):
        raise ConfigurationError(f"{field} must be a list of non-empty strings.")
    return tuple(values)


@dataclass(frozen=True)
class InputVariable:
    identifier: str
    column: str
    unit: str = ""
    required: bool = True
    conversion_factor: float = 1.0
    conversion_offset: float = 0.0
    validation: tuple[str, ...] = ("finite",)

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.identifier):
            raise ConfigurationError(f"Input identifier '{self.identifier}' is not a valid identifier.")
        _text(self.column, "Input column")
        if not isinstance(self.required, bool):
            raise ConfigurationError("Input required must be boolean.")
        for rule in self.validation:
            if rule not in _INPUT_RULES:
                raise ConfigurationError(f"Unsupported input validation rule: {rule}.")
        try:
            finite_conversion = np.isfinite(self.conversion_factor) and np.isfinite(self.conversion_offset)
        except TypeError as exc:
            raise ConfigurationError("Input conversion factors must be numeric.") from exc
        if not finite_conversion:
            raise ConfigurationError("Input conversion factors must be finite.")


@dataclass(frozen=True)
class RegressionConfiguration:
    id: str
    x: str
    y: str
    x_unit: str = ""
    y_unit: str = ""
    x_label: str = ""
    y_label: str = ""
    fit_type: str = "linear"
    include_intercept: bool = True
    slope_sign: str = "any"

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.id):
            raise ConfigurationError(f"Regression ID '{self.id}' is not a valid identifier.")
        _text(self.x, "Regression X")
        _text(self.y, "Regression Y")
        if self.fit_type != "linear":
            raise ConfigurationError("Only linear regression is supported.")
        if self.include_intercept is not True:
            raise ConfigurationError("The current regression engine requires an intercept.")
        if self.slope_sign not in {"any", "positive", "negative"}:
            raise ConfigurationError("Regression slope_sign must be any, positive, or negative.")


@dataclass(frozen=True)
class FinalResultDefinition:
    name: str
    expression: str
    unit: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        _text(self.name, "Final result name")
        _text(self.expression, "Final result expression")


@dataclass(frozen=True)
class GraphConfiguration:
    id: str
    x: str
    y: str
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    x_unit: str = ""
    y_unit: str = ""
    regression_id: str | None = None
    residual: bool = False

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.id):
            raise ConfigurationError(f"Graph ID '{self.id}' is not a valid identifier.")
        _text(self.x, "Graph X")
        _text(self.y, "Graph Y")


@dataclass(frozen=True)
class ReportSection:
    id: str
    title: str
    description: str = ""

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.id):
            raise ConfigurationError(f"Report section ID '{self.id}' is not a valid identifier.")
        _text(self.title, "Report section title")


@dataclass(frozen=True)
class ExperimentConfiguration:
    schema_version: str
    experiment_id: str
    title: str
    aim: str
    theory: str
    assumptions: tuple[str, ...]
    inputs: tuple[InputVariable, ...]
    constants: dict[str, float]
    derived_columns: tuple[FormulaDefinition, ...]
    regression: RegressionConfiguration | None
    final_results: tuple[FinalResultDefinition, ...]
    graphs: tuple[GraphConfiguration, ...]
    report_sections: tuple[ReportSection, ...]
    calculation_descriptions: tuple[str, ...] = ()
    apparatus: str = ""
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_configuration(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExperimentConfiguration":
        if not isinstance(raw, Mapping):
            raise ConfigurationError("Experiment configuration must be a JSON object.")
        inputs = tuple(InputVariable(**item) for item in _list_of_mappings(raw.get("inputs", []), "inputs"))
        derived = tuple(
            FormulaDefinition(
                name=_text(item.get("name"), "Derived column name"),
                expression=_text(item.get("expression"), "Derived column expression"),
                unit=item.get("unit", ""),
            )
            for item in _list_of_mappings(raw.get("derived_columns", []), "derived_columns")
        )
        regression_raw = raw.get("regression")
        if regression_raw is not None and not isinstance(regression_raw, Mapping):
            raise ConfigurationError("regression must be a JSON object or null.")
        try:
            if regression_raw is not None:
                regression_values = dict(regression_raw)
                # Older saved configurations may contain execution controls
                # that are no longer part of the schema. They do not affect
                # deterministic regression and can be safely ignored.
                for obsolete in ("simulations", "simulation_count", "seed", "random_seed"):
                    regression_values.pop(obsolete, None)
                regression = RegressionConfiguration(**regression_values)
            else:
                regression = None
        except TypeError as exc:
            raise ConfigurationError(f"Invalid regression schema: {exc}.") from exc
        final_results = tuple(
            FinalResultDefinition(**item)
            for item in _list_of_mappings(raw.get("final_results", []), "final_results")
        )
        graphs = tuple(GraphConfiguration(**item) for item in _list_of_mappings(raw.get("graphs", []), "graphs"))
        sections = tuple(
            ReportSection(**item) for item in _list_of_mappings(raw.get("report_sections", []), "report_sections")
        )
        constants = raw.get("constants", {})
        if not isinstance(constants, Mapping):
            raise ConfigurationError("constants must be a JSON object.")
        try:
            parsed_constants = {str(name): float(value) for name, value in constants.items()}
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("constants must contain only numeric values.") from exc
        return cls(
            schema_version=_text(raw.get("schema_version"), "schema_version"),
            experiment_id=_text(raw.get("experiment_id"), "experiment_id"),
            title=_text(raw.get("title"), "title"),
            aim=_text(raw.get("aim", ""), "aim", allow_empty=True),
            theory=_text(raw.get("theory", ""), "theory", allow_empty=True),
            assumptions=_tuple_text(raw.get("assumptions", []), "assumptions"),
            inputs=inputs,
            constants=parsed_constants,
            derived_columns=derived,
            regression=regression,
            final_results=final_results,
            graphs=graphs,
            report_sections=sections,
            calculation_descriptions=_tuple_text(raw.get("calculation_descriptions", []), "calculation_descriptions"),
            apparatus=_text(raw.get("apparatus", ""), "apparatus", allow_empty=True),
            limitations=_tuple_text(raw.get("limitations", []), "limitations"),
        )

    @classmethod
    def from_json(cls, text: str) -> "ExperimentConfiguration":
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Configuration JSON is invalid: {exc.msg}.") from exc
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def _list_of_mappings(value: Any, field: str) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
        raise ConfigurationError(f"{field} must be a list of JSON objects.")
    return value


def validate_configuration(configuration: ExperimentConfiguration) -> None:
    if configuration.schema_version != CONFIGURATION_VERSION:
        raise ConfigurationError(f"Unsupported configuration version: {configuration.schema_version}.")
    if not _IDENTIFIER.fullmatch(configuration.experiment_id):
        raise ConfigurationError("experiment_id must be a valid identifier.")
    if len({item.identifier for item in configuration.inputs}) != len(configuration.inputs):
        raise ConfigurationError("Input identifiers must be unique.")
    if len({item.column for item in configuration.inputs}) != len(configuration.inputs):
        raise ConfigurationError("Input column mappings must be unique.")
    for name, value in configuration.constants.items():
        if not _IDENTIFIER.fullmatch(name) or not np.isfinite(value):
            raise ConfigurationError(f"Invalid numerical constant: {name}.")
    input_names = {item.identifier for item in configuration.inputs}
    derived_names = [item.name for item in configuration.derived_columns]
    if len(set(derived_names)) != len(derived_names) or input_names.intersection(derived_names):
        raise ConfigurationError("Derived column names must be unique and must not shadow inputs.")
    dummy = pd.DataFrame({name: pd.Series(dtype=float) for name in input_names})
    formula_check = evaluate_formulas(dummy, configuration.derived_columns)
    if formula_check.issues:
        details = "; ".join(issue.message for issue in formula_check.issues)
        raise ConfigurationError(f"Invalid derived-column configuration: {details}")
    available = input_names | set(derived_names)
    if configuration.regression is not None:
        if configuration.regression.x not in available or configuration.regression.y not in available:
            raise ConfigurationError("Regression X and Y must reference configured inputs or derived columns.")
    if len({item.id for item in configuration.graphs}) != len(configuration.graphs):
        raise ConfigurationError("Graph IDs must be unique.")
    if len({item.id for item in configuration.report_sections}) != len(configuration.report_sections):
        raise ConfigurationError("Report section IDs must be unique.")
    fit_ids = {configuration.regression.id} if configuration.regression else set()
    for result in configuration.final_results:
        info = parse_scalar_expression(result.expression, tuple(configuration.constants))
        missing = [fit_id for fit_id, _ in info.fit_references if fit_id not in fit_ids]
        if missing:
            raise ConfigurationError(f"Final result references undefined regression fit(s): {', '.join(missing)}.")
    for graph in configuration.graphs:
        if graph.x not in available or graph.y not in available:
            raise ConfigurationError(f"Graph '{graph.id}' references an undefined column.")
        if graph.regression_id is not None and graph.regression_id not in fit_ids:
            raise ConfigurationError(f"Graph '{graph.id}' references an undefined regression fit.")
