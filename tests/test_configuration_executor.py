import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labguard.configuration import ConfigurationError, ExperimentConfiguration
from labguard.executor import WorkflowExecutor
from labguard.report import generate_html_report
from labguard.safe_expressions import ScalarExpressionError, evaluate_scalar_expression


ROOT = Path(__file__).parents[1]


def load_config(name: str) -> ExperimentConfiguration:
    return ExperimentConfiguration.from_json((ROOT / "configurations" / name).read_text(encoding="utf-8"))


def test_schema_rejects_bad_version_and_undefined_derived_input():
    raw = json.loads((ROOT / "configurations" / "rc_discharge.json").read_text(encoding="utf-8"))
    raw["schema_version"] = "9.0"
    with pytest.raises(ConfigurationError, match="Unsupported configuration version"):
        ExperimentConfiguration.from_dict(raw)

    raw["schema_version"] = "1.0"
    raw["derived_columns"][0]["expression"] = 'log(col("missing"))'
    with pytest.raises(ConfigurationError, match="Undefined column"):
        ExperimentConfiguration.from_dict(raw)


def test_scalar_evaluator_supports_fit_and_rejects_code_execution():
    class Fit:
        slope = -0.5

    value, substitutions = evaluate_scalar_expression(
        "-1 / fit(\"primary\", \"slope\")",
        fits={"primary": Fit()},
    )
    assert value == pytest.approx(2.0)
    assert substitutions == (("fit('primary', 'slope')", -0.5),)
    with pytest.raises(ScalarExpressionError):
        evaluate_scalar_expression('__import__("os")', fits={})
    with pytest.raises(ScalarExpressionError, match="Division by zero"):
        evaluate_scalar_expression("1 / fit(\"primary\", \"slope\")", fits={"primary": type("Fit", (), {"slope": 0})()})


def test_legacy_regression_execution_controls_are_ignored_on_load():
    raw = json.loads((ROOT / "configurations" / "ohms_law.json").read_text(encoding="utf-8"))
    raw["regression"].update({"simulations": 3000, "simulation_count": 3000, "seed": 0, "random_seed": 0})

    configuration = ExperimentConfiguration.from_dict(raw)

    assert configuration.regression is not None
    assert configuration.regression.fit_type == "linear"


def test_ohm_configuration_converts_units_and_calculates_resistance():
    config = load_config("ohms_law.json")
    observations = pd.read_csv(ROOT / "data" / "ohms_law.csv")
    result = WorkflowExecutor().execute(config, observations)
    assert result.is_valid
    assert result.regression is not None
    assert result.regression.x[1] == pytest.approx(0.005)
    assert result.final_results[0].value == pytest.approx(219.45714285714283)
    assert result.final_results[1].value == pytest.approx(0.011285714285714121)


def test_configuration_executor_ignores_entirely_blank_editor_rows():
    config = load_config("ohms_law.json")
    observations = pd.DataFrame(
        {
            "Current (mA)": [5.0, 10.0, None, None],
            "Voltage (mV)": [1.0, 2.0, None, None],
        }
    )

    result = WorkflowExecutor().execute(config, observations)

    assert result.is_valid
    assert len(result.original_observations) == 4
    assert len(result.normalized_observations) == 2


def test_pendulum_configuration_preserves_data_and_calculates_g():
    config = load_config("simple_pendulum.json")
    observations = pd.read_csv(ROOT / "data" / "simple_pendulum.csv")
    original = observations.copy(deep=True)
    result = WorkflowExecutor().execute(config, observations)
    assert result.is_valid
    assert result.final_results[0].value == pytest.approx(9.791143076049439)
    assert list(result.derived_observations.columns) == ["period", "period_squared"]
    pd.testing.assert_frame_equal(observations, original)
    assert result.formula_evaluation is not None
    assert {item.name for item in result.formula_evaluation.provenance} == {"period", "period_squared"}


def test_rc_configuration_runs_without_rc_specific_python_code():
    config = load_config("rc_discharge.json")
    tau = 2.0
    times = np.arange(0.0, 6.0)
    observations = pd.DataFrame({"Time (s)": times, "Voltage (V)": 5.0 * np.exp(-times / tau)})
    result = WorkflowExecutor().execute(config, observations)
    assert result.is_valid
    assert result.final_results[0].value == pytest.approx(2.0, rel=1e-10)


def test_rc_rejects_nonpositive_voltage_and_nonnegative_slope():
    config = load_config("rc_discharge.json")
    invalid_voltage = pd.DataFrame({"Time (s)": [0, 1, 2], "Voltage (V)": [1.0, 0.0, 0.5]})
    result = WorkflowExecutor().execute(config, invalid_voltage)
    assert not result.is_valid
    assert any(issue.kind in {"physical_constraint", "invalid_domain"} for issue in result.errors)

    increasing_voltage = pd.DataFrame({"Time (s)": [0, 1, 2], "Voltage (V)": [1.0, 2.0, 4.0]})
    result = WorkflowExecutor().execute(config, increasing_voltage)
    assert not result.is_valid
    assert any(issue.kind == "invalid_slope" for issue in result.errors)
    assert result.final_results[0].value is None


def test_workflow_without_regression_can_calculate_a_constant():
    config = ExperimentConfiguration.from_dict(
        {
            "schema_version": "1.0",
            "experiment_id": "constant_demo",
            "title": "Constant demo",
            "aim": "Check scalar execution",
            "theory": "",
            "assumptions": [],
            "inputs": [],
            "constants": {"answer": 42.0},
            "derived_columns": [],
            "regression": None,
            "final_results": [{"name": "Answer", "expression": "constant(\"answer\")", "unit": ""}],
            "graphs": [],
            "report_sections": []
        }
    )
    result = WorkflowExecutor().execute(config, pd.DataFrame({"Raw": [1, 2]}))
    assert result.is_valid
    assert result.regression is None
    assert result.final_results[0].value == pytest.approx(42.0)


def test_configured_report_contains_workflow_details():
    config = load_config("rc_discharge.json")
    observations = pd.DataFrame({"Time (s)": [0, 1, 2], "Voltage (V)": [5.0, 3.032653, 1.839397]})
    workflow = WorkflowExecutor().execute(config, observations)
    report = generate_html_report(
        title=config.title,
        observations=workflow.normalized_observations,
        x_column="time",
        y_column="ln_voltage",
        validation=type("Validation", (), {"is_valid": workflow.is_valid, "issues": []})(),
        result=workflow.regression,
        configuration_result=workflow,
        original_observations=workflow.original_observations,
    )
    assert "Configuration-based workflow" in report
    assert "Time constant" in report
    assert "log-linearized" in report.lower()
