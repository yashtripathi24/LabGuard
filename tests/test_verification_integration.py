from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labguard.builder import BuilderInput, BuilderState, build_configuration
from labguard.configuration import FinalResultDefinition, ExperimentConfiguration
from labguard.executor import WorkflowExecutor
from labguard.formula_engine import FormulaDefinition
from labguard.pdf_report import generate_pdf_report
from labguard.report import generate_html_report
from labguard.validation import ValidationResult


ROOT = Path(__file__).parents[1]


def test_custom_hydrostatic_builder_workflow_matches_water_reference():
    depth = np.array([0.10, 0.20, 0.30, 0.40, 0.50])
    observations = pd.DataFrame(
        {
            "Depth (m)": depth,
            "Gauge pressure (kPa)": 1000.0 * 9.81 * depth / 1000.0,
        }
    )
    state = BuilderState(
        experiment_id="hydrostatic_pressure",
        title="Hydrostatic pressure",
        aim="Estimate fluid density from pressure and depth.",
        theory="P = rho g h",
        inputs=[
            BuilderInput("depth", "Depth (m)", "m"),
            BuilderInput("pressure_kpa", "Gauge pressure (kPa)", "kPa"),
        ],
        constants={"g": 9.81},
        derived_columns=[FormulaDefinition("pressure_pa", 'col("pressure_kpa") * 1000', "Pa")],
        regression_enabled=True,
        regression_x="depth",
        regression_y="pressure_pa",
        regression_x_unit="m",
        regression_y_unit="Pa",
        regression_x_label="Depth",
        regression_y_label="Pressure",
        graph_enabled=True,
        graph_x="depth",
        graph_y="pressure_pa",
        graph_title="Pressure versus depth",
        graph_x_label="Depth (m)",
        graph_y_label="Pressure (Pa)",
        final_results=[
            FinalResultDefinition(
                "Fluid density",
                'fit("primary", "slope") / constant("g")',
                "kg/m^3",
                "Density from P = rho g h.",
            )
        ],
    )

    configuration = build_configuration(state)
    original = observations.copy(deep=True)
    result = WorkflowExecutor().execute(configuration, observations)

    assert result.is_valid
    assert result.final_results[0].value == 1000.0
    assert result.plot_specs[0].x_label == "Depth (m)"
    assert result.plot_specs[0].y_label == "Pressure (Pa)"
    assert [item.name for item in result.formula_evaluation.provenance] == ["pressure_pa"]
    pd.testing.assert_frame_equal(observations, original)

    validation = ValidationResult(result.normalized_observations, [])
    html = generate_html_report(
        title=configuration.title,
        observations=result.normalized_observations,
        x_column="depth",
        y_column="pressure_pa",
        validation=validation,
        result=result.regression,
        original_observations=result.original_observations,
        configuration_result=result,
    )
    pdf = generate_pdf_report(
        title=configuration.title,
        observations=result.normalized_observations,
        x_column="depth",
        y_column="pressure_pa",
        validation=validation,
        result=result.regression,
        original_observations=result.original_observations,
        configuration_result=result,
    )
    assert "Fluid density" in html
    assert pdf.startswith(b"%PDF-")


def test_rc_sample_matches_independent_time_constant_reference():
    config = ExperimentConfiguration.from_json(
        (ROOT / "configurations" / "rc_discharge.json").read_text(encoding="utf-8")
    )
    observations = pd.read_csv(ROOT / "data" / "rc_discharge.csv")
    result = WorkflowExecutor().execute(config, observations)

    times = observations["Time (s)"].to_numpy(dtype=float)
    voltages = observations["Voltage (V)"].to_numpy(dtype=float)
    slope = np.sum((times - times.mean()) * (np.log(voltages) - np.log(voltages).mean())) / np.sum((times - times.mean()) ** 2)
    expected_tau = -1.0 / slope
    assert result.final_results[0].value == pytest.approx(expected_tau)
    assert expected_tau == pytest.approx(1.9995932319376548)

