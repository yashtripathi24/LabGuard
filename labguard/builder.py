"""Pure builder state and configuration generation helpers.

The Streamlit layer edits these simple values; execution still goes through the
Phase 6 ``ExperimentConfiguration`` and ``WorkflowExecutor`` APIs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import pandas as pd

from .configuration import (
    CONFIGURATION_VERSION,
    ExperimentConfiguration,
    FinalResultDefinition,
    GraphConfiguration,
    InputVariable,
    RegressionConfiguration,
    ReportSection,
)
from .formula_engine import FormulaDefinition


@dataclass
class BuilderInput:
    identifier: str = ""
    column: str = ""
    unit: str = ""
    required: bool = True
    conversion_factor: float = 1.0
    conversion_offset: float = 0.0
    validation: tuple[str, ...] = ("finite",)


@dataclass
class BuilderState:
    experiment_id: str = "custom_experiment"
    title: str = "Custom engineering experiment"
    aim: str = ""
    theory: str = ""
    apparatus: str = ""
    assumptions: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    inputs: list[BuilderInput] = field(default_factory=list)
    constants: dict[str, float] = field(default_factory=dict)
    derived_columns: list[FormulaDefinition] = field(default_factory=list)
    regression_enabled: bool = False
    regression_id: str = "primary"
    regression_x: str = ""
    regression_y: str = ""
    regression_x_unit: str = ""
    regression_y_unit: str = ""
    regression_x_label: str = ""
    regression_y_label: str = ""
    slope_sign: str = "any"
    graph_enabled: bool = True
    graph_id: str = "primary_graph"
    graph_x: str = ""
    graph_y: str = ""
    graph_title: str = "Experimental relationship"
    graph_x_label: str = ""
    graph_y_label: str = ""
    final_results: list[FinalResultDefinition] = field(default_factory=list)
    calculation_descriptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BuilderState":
        values = dict(raw)
        values["inputs"] = [
            item if isinstance(item, BuilderInput) else BuilderInput(**item)
            for item in values.get("inputs", [])
        ]
        values["derived_columns"] = [
            item if isinstance(item, FormulaDefinition) else FormulaDefinition(**item)
            for item in values.get("derived_columns", [])
        ]
        values["final_results"] = [
            item if isinstance(item, FinalResultDefinition) else FinalResultDefinition(**item)
            for item in values.get("final_results", [])
        ]
        values["assumptions"] = list(values.get("assumptions", []))
        values["limitations"] = list(values.get("limitations", []))
        values["calculation_descriptions"] = list(values.get("calculation_descriptions", []))
        return cls(**values)


def default_builder_state(columns: list[str] | None = None) -> BuilderState:
    state = BuilderState()
    if columns:
        state.inputs = [BuilderInput(identifier=f"x{i + 1}", column=column) for i, column in enumerate(columns)]
        if len(columns) >= 2:
            state.regression_enabled = True
            state.regression_x = state.inputs[0].identifier
            state.regression_y = state.inputs[1].identifier
            state.graph_x_label = columns[0]
            state.graph_y_label = columns[1]
            state.graph_x = state.inputs[0].identifier
            state.graph_y = state.inputs[1].identifier
    return state


def builder_state_from_configuration(configuration: ExperimentConfiguration) -> BuilderState:
    """Rehydrate editable builder state from a validated configuration."""

    regression = configuration.regression
    graph = configuration.graphs[0] if configuration.graphs else None
    state = BuilderState(
        experiment_id=configuration.experiment_id,
        title=configuration.title,
        aim=configuration.aim,
        theory=configuration.theory,
        apparatus=configuration.apparatus,
        assumptions=list(configuration.assumptions),
        limitations=list(configuration.limitations),
        inputs=[
            BuilderInput(
                identifier=item.identifier,
                column=item.column,
                unit=item.unit,
                required=item.required,
                conversion_factor=item.conversion_factor,
                conversion_offset=item.conversion_offset,
                validation=item.validation,
            )
            for item in configuration.inputs
        ],
        constants=dict(configuration.constants),
        derived_columns=list(configuration.derived_columns),
        regression_enabled=regression is not None,
        regression_id=regression.id if regression else "primary",
        regression_x=regression.x if regression else "",
        regression_y=regression.y if regression else "",
        regression_x_unit=regression.x_unit if regression else "",
        regression_y_unit=regression.y_unit if regression else "",
        regression_x_label=regression.x_label if regression else "",
        regression_y_label=regression.y_label if regression else "",
        slope_sign=regression.slope_sign if regression else "any",
        graph_enabled=graph is not None,
        graph_id=graph.id if graph else "primary_graph",
        graph_x=graph.x if graph else "",
        graph_y=graph.y if graph else "",
        graph_title=graph.title if graph else "Experimental relationship",
        graph_x_label=graph.x_label if graph else "",
        graph_y_label=graph.y_label if graph else "",
        final_results=list(configuration.final_results),
        calculation_descriptions=list(configuration.calculation_descriptions),
    )
    return state


def build_configuration(state: BuilderState) -> ExperimentConfiguration:
    """Convert builder state into the exact Phase 6 configuration schema."""

    inputs = tuple(
        InputVariable(
            identifier=item.identifier.strip(),
            column=item.column.strip(),
            unit=item.unit.strip(),
            required=bool(item.required),
            conversion_factor=float(item.conversion_factor),
            conversion_offset=float(item.conversion_offset),
            validation=tuple(item.validation),
        )
        for item in state.inputs
    )
    regression = None
    if state.regression_enabled:
        regression = RegressionConfiguration(
            id=state.regression_id.strip(),
            x=state.regression_x.strip(),
            y=state.regression_y.strip(),
            x_unit=state.regression_x_unit.strip(),
            y_unit=state.regression_y_unit.strip(),
            x_label=state.regression_x_label.strip(),
            y_label=state.regression_y_label.strip(),
            slope_sign=state.slope_sign,
        )
    graphs = ()
    if state.graph_enabled:
        graph_x = (state.regression_x if state.regression_enabled else state.graph_x).strip()
        graph_y = (state.regression_y if state.regression_enabled else state.graph_y).strip()
        if graph_x and graph_y:
            graphs = (
                GraphConfiguration(
                    id=state.graph_id.strip(),
                    x=graph_x,
                    y=graph_y,
                    title=state.graph_title.strip(),
                    x_label=state.graph_x_label.strip() or graph_x,
                    y_label=state.graph_y_label.strip() or graph_y,
                    x_unit=state.regression_x_unit.strip(),
                    y_unit=state.regression_y_unit.strip(),
                    regression_id=state.regression_id.strip() if state.regression_enabled else None,
                ),
            )
    sections = (
        ReportSection(
            id="workflow",
            title="Configured calculation workflow",
            description="This report was generated from the visual experiment builder.",
        ),
    )
    return ExperimentConfiguration(
        schema_version=CONFIGURATION_VERSION,
        experiment_id=state.experiment_id.strip(),
        title=state.title.strip(),
        aim=state.aim.strip(),
        theory=state.theory.strip(),
        assumptions=tuple(item.strip() for item in state.assumptions if item.strip()),
        apparatus=state.apparatus.strip(),
        limitations=tuple(item.strip() for item in state.limitations if item.strip()),
        inputs=inputs,
        constants={str(name).strip(): float(value) for name, value in state.constants.items()},
        derived_columns=tuple(state.derived_columns),
        regression=regression,
        final_results=tuple(state.final_results),
        graphs=graphs,
        report_sections=sections,
        calculation_descriptions=tuple(item.strip() for item in state.calculation_descriptions if item.strip()),
    )


def configuration_fingerprint(configuration: ExperimentConfiguration, observations: pd.DataFrame) -> str:
    """Return a deterministic token for invalidating stale builder results."""

    digest = hashlib.sha256(configuration.to_json().encode("utf-8"))
    digest.update(json.dumps([str(column) for column in observations.columns]).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(observations, index=True).to_numpy().tobytes())
    return digest.hexdigest()
