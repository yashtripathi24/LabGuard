import numpy as np
import pandas as pd
import pytest

from labguard.builder import BuilderInput, BuilderState, build_configuration, configuration_fingerprint
from labguard.configuration import ConfigurationError, FinalResultDefinition
from labguard.executor import WorkflowExecutor
from labguard.report import generate_html_report
from labguard.validation import ValidationResult
from labguard.formula_engine import FormulaDefinition
from labguard.builder_ui import blank_observation_frame


def test_custom_builder_starts_with_blank_observation_rows():
    frame = blank_observation_frame("X", "Y")

    assert list(frame.columns) == ["X", "Y"]
    assert len(frame) == 4
    assert frame.isna().all().all()


def resistivity_builder_state() -> BuilderState:
    return BuilderState(
        experiment_id="wire_resistivity",
        title="Wire resistivity",
        aim="Estimate material resistivity from resistance and length.",
        theory="R = rho L/A.",
        apparatus="DC supply, ammeter, voltmeter, and wire.",
        assumptions=["The wire area is constant."],
        limitations=["Contact resistance is not modelled."],
        inputs=[
            BuilderInput("length", "Length (m)", "m"),
            BuilderInput("voltage", "Voltage (V)", "V"),
            BuilderInput("current", "Current (A)", "A", validation=("finite", "positive")),
        ],
        constants={"area": 1e-6},
        derived_columns=[FormulaDefinition("resistance", 'col("voltage") / col("current")', "ohm")],
        regression_enabled=True,
        regression_id="primary",
        regression_x="length",
        regression_y="resistance",
        regression_x_unit="m",
        regression_y_unit="ohm",
        regression_x_label="Length",
        regression_y_label="Resistance",
        graph_enabled=True,
        graph_id="resistance_length",
        graph_x="length",
        graph_y="resistance",
        graph_title="Resistance versus length",
        graph_x_label="Length",
        graph_y_label="Resistance",
        final_results=[
            FinalResultDefinition(
                "Resistivity",
                'fit("primary", "slope") * constant("area")',
                "ohm m",
                "Material resistivity.",
            )
        ],
        calculation_descriptions=["Resistance is calculated from voltage divided by current."],
    )


def test_builder_generates_the_phase_six_configuration_schema():
    config = build_configuration(resistivity_builder_state())
    assert config.experiment_id == "wire_resistivity"
    assert config.apparatus.startswith("DC supply")
    assert config.inputs[0].identifier == "length"
    assert config.derived_columns[0].name == "resistance"
    assert config.regression is not None
    assert config.regression.y == "resistance"
    assert config.graphs[0].title == "Resistance versus length"
    assert config.final_results[0].expression.startswith('fit("primary"')


def test_builder_rejects_incomplete_or_invalid_forms():
    state = BuilderState(inputs=[BuilderInput("length", "Length")], regression_enabled=True)
    with pytest.raises(ConfigurationError):
        build_configuration(state)


def test_builder_can_generate_a_regression_free_constant_workflow():
    state = BuilderState(
        experiment_id="constant_builder",
        title="Constant builder test",
        constants={"reference": 12.5},
        regression_enabled=False,
        graph_enabled=False,
        final_results=[FinalResultDefinition("Reference", 'constant("reference")', "unit")],
    )
    config = build_configuration(state)
    result = WorkflowExecutor().execute(config, pd.DataFrame({"Observation": [1, 2]}))
    assert result.is_valid
    assert result.regression is None
    assert result.final_results[0].value == pytest.approx(12.5)


def test_builder_formula_edit_delete_and_fingerprint_invalidation():
    state = resistivity_builder_state()
    observations = pd.DataFrame({"Length (m)": [1.0], "Voltage (V)": [0.1], "Current (A)": [1.0]})
    first = configuration_fingerprint(build_configuration(state), observations)
    state.derived_columns = []
    with pytest.raises(ConfigurationError):
        build_configuration(state)
    state = resistivity_builder_state()
    state.title = "Edited title"
    second = configuration_fingerprint(build_configuration(state), observations)
    assert first != second
    changed_observations = observations.copy()
    changed_observations.loc[0, "Voltage (V)"] = 0.2
    assert second != configuration_fingerprint(build_configuration(state), changed_observations)


def test_end_to_end_custom_resistivity_uses_only_generic_executor():
    config = build_configuration(resistivity_builder_state())
    resistivity = 1.7e-8
    area = 1e-6
    lengths = np.array([0.5, 1.0, 1.5, 2.0])
    resistance = resistivity * lengths / area
    current = np.full_like(lengths, 0.1)
    observations = pd.DataFrame(
        {"Length (m)": lengths, "Voltage (V)": resistance * current, "Current (A)": current}
    )
    original = observations.copy(deep=True)
    result = WorkflowExecutor().execute(config, observations)
    assert result.is_valid
    assert result.final_results[0].value == pytest.approx(resistivity)
    assert result.plot_specs[0].regression_id == "primary"
    pd.testing.assert_frame_equal(observations, original)
    report = generate_html_report(
        title=config.title,
        observations=result.normalized_observations,
        x_column="length",
        y_column="resistance",
        validation=ValidationResult(result.normalized_observations, []),
        result=result.regression,
        original_observations=result.original_observations,
        configuration_result=result,
    )
    assert "Wire resistivity" in report
    assert "Resistivity" in report
    assert "Resistance is calculated" in report
