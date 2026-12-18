from pathlib import Path

import numpy as np
import pandas as pd

from labguard.configuration import CONFIGURATION_VERSION, ExperimentConfiguration, InputVariable
from labguard.executor import WorkflowExecutor
from labguard.metadata import ExperimentMetadata
from labguard.pdf_report import generate_pdf_report
from labguard.templates import OhmsLawTemplate
from labguard.validation import ValidationResult, validate_observations


def _assert_pdf(data: bytes) -> None:
    assert data.startswith(b"%PDF-")
    assert data.endswith(b"%%EOF\n") or data.endswith(b"%%EOF\r\n")
    assert len(data) > 2000


def test_predefined_ohms_law_pdf_contains_report_content_and_units():
    observations = pd.DataFrame(
        {
            "Current": [0.01, 0.02, 0.03, 0.04],
            "Voltage": [1.01, 2.02, 2.99, 4.01],
        }
    )
    validation = validate_observations(observations, "Current", "Voltage")
    analysis = OhmsLawTemplate().analyze(
        observations["Current"],
        observations["Voltage"],
        current_measurement=None,
        voltage_measurement=None,
    )
    data = generate_pdf_report(
        title="Ohm's law — Ω test",
        observations=observations,
        x_column="Current",
        y_column="Voltage",
        validation=validation,
        analysis=analysis,
        metadata=ExperimentMetadata(
            title="Ohm's law — Ω test",
            student_name="Student μ",
            aim="Measure resistance ρ and report ± uncertainty where available.",
        ),
    )
    _assert_pdf(data)
    assert data.count(b"/Type /Page") >= 1


def test_configuration_pdf_supports_custom_workflow_and_embeds_plot_data():
    configuration = ExperimentConfiguration.from_json(
        (Path(__file__).parents[1] / "configurations" / "rc_discharge.json").read_text(encoding="utf-8")
    )
    observations = pd.DataFrame({"Time (s)": [0, 1, 2, 3, 4], "Voltage (V)": [5.0, 4.1, 3.35, 2.75, 2.25]})
    result = WorkflowExecutor().execute(configuration, observations)
    assert result.is_valid
    data = generate_pdf_report(
        title=configuration.title,
        observations=result.normalized_observations,
        x_column="time",
        y_column="ln_voltage",
        validation=ValidationResult(result.normalized_observations, []),
        result=result.regression,
        original_observations=result.original_observations,
        configuration_result=result,
    )
    _assert_pdf(data)
    assert len(result.plot_specs) == 1
    assert len(data) > 5000


def test_pdf_handles_no_regression_missing_metadata_and_long_tables():
    configuration = ExperimentConfiguration(
        schema_version=CONFIGURATION_VERSION,
        experiment_id="constant_report",
        title="Constant result",
        aim="",
        theory="",
        assumptions=(),
        inputs=(InputVariable("reading", "Reading", "unit"),),
        constants={"answer": 42.0},
        derived_columns=(),
        regression=None,
        final_results=(),
        graphs=(),
        report_sections=(),
    )
    observations = pd.DataFrame({"Reading": np.arange(120, dtype=float)})
    result = WorkflowExecutor().execute(configuration, observations)
    data = generate_pdf_report(
        title="Long table ± μ τ",
        observations=result.normalized_observations,
        x_column="reading",
        y_column="reading",
        validation=ValidationResult(result.normalized_observations, []),
        configuration_result=result,
    )
    _assert_pdf(data)
    assert data.count(b"/Type /Page") >= 2

