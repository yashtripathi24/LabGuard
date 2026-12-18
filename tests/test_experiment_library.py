import numpy as np
import pytest

from labguard.report import generate_html_report
from labguard.templates import (
    OhmsLawTemplate,
    SimplePendulumTemplate,
    get_experiment_registry,
    get_template,
)
from labguard.validation import validate_observations
import pandas as pd


def test_registry_contains_all_phase_five_modes():
    registry = get_experiment_registry()
    assert set(registry) == {"generic_regression", "hookes_law", "ohms_law", "simple_pendulum"}
    assert isinstance(get_template("ohms_law"), OhmsLawTemplate)
    assert isinstance(get_template("simple_pendulum"), SimplePendulumTemplate)


def test_ohms_law_converts_milliamps_and_millivolts():
    analysis = OhmsLawTemplate().analyze(
        [0, 10, 20, 30], [50, 2250, 4450, 6650],
        current_unit="mA", voltage_unit="mV",
    )
    assert analysis.result.slope == pytest.approx(220.0)
    assert analysis.result.intercept == pytest.approx(0.05)
    np.testing.assert_allclose(analysis.result.x, [0, 0.01, 0.02, 0.03])
    assert analysis.final_results[0].unit == "Ω"
    assert analysis.final_results[0].value == pytest.approx(220.0)


def test_pendulum_calculates_period_squared_and_gravity():
    lengths = np.array([0.20, 0.30, 0.40, 0.50])
    slope = 4 * np.pi**2 / 9.81
    periods = np.sqrt(slope * lengths)
    analysis = SimplePendulumTemplate().analyze(
        lengths * 100, periods * 10, [10, 10, 10, 10], length_unit="cm",
    )
    assert analysis.result.slope == pytest.approx(slope)
    assert analysis.final_results[0].value == pytest.approx(9.81)
    assert analysis.final_results[0].uncertainty is not None
    np.testing.assert_allclose(analysis.calculation_table["Period (s)"], periods)
    np.testing.assert_allclose(analysis.calculation_table["Period² (s²)"], periods**2)


def test_pendulum_gravity_uncertainty_matches_independent_delta_calculation():
    lengths = np.array([0.20, 0.30, 0.40, 0.50])
    true_periods = np.sqrt((4 * np.pi**2 / 9.81) * lengths)
    measured_periods = true_periods + np.array([0.002, -0.001, 0.003, -0.002])
    analysis = SimplePendulumTemplate().analyze(lengths, measured_periods, [1, 1, 1, 1])

    x_bar = lengths.mean()
    y_values = measured_periods**2
    y_bar = y_values.mean()
    sxx = np.sum((lengths - x_bar) ** 2)
    slope = np.sum((lengths - x_bar) * (y_values - y_bar)) / sxx
    residuals = y_values - (slope * lengths + (y_bar - slope * x_bar))
    slope_se = np.sqrt(np.sum(residuals**2) / (len(lengths) - 2) / sxx)
    expected = 4 * np.pi**2 * slope_se / slope**2
    assert analysis.final_results[0].uncertainty == pytest.approx(expected)


@pytest.mark.parametrize(
    "length,time,counts,match",
    [([0, 1], [1, 1], [1, 1], "positive"), ([1, 2], [0, 1], [1, 1], "positive"), ([1, 2], [1, 1], [1.5, 2], "integers")],
)
def test_pendulum_rejects_invalid_physical_observations(length, time, counts, match):
    with pytest.raises(ValueError, match=match):
        SimplePendulumTemplate().analyze(length, time, counts)


def test_pendulum_does_not_calculate_g_for_nonpositive_slope():
    analysis = SimplePendulumTemplate().analyze([1, 2, 3], [3, 2, 1], [1, 1, 1])
    assert analysis.final_results[0].value is None
    assert "slope" in analysis.final_results[0].note


def test_report_contains_experiment_specific_pendulum_sections():
    frame = pd.DataFrame({"Length": [0.2, 0.3, 0.4], "Time": [0.9, 1.1, 1.3], "N": [1, 1, 1]})
    analysis = SimplePendulumTemplate().analyze(frame["Length"], frame["Time"], frame["N"])
    validation = validate_observations(frame, "Length", "Time")
    report = generate_html_report(
        title="Pendulum report", observations=frame, x_column="Length", y_column="Time",
        validation=validation, analysis=analysis,
    )
    assert "Simple Pendulum experiment template" in report
    assert "Gravitational acceleration" in report
    assert "small angular amplitudes" in report
    assert "Instrument uncertainty note" in report
    assert "Instrument uncertainty visualization" not in report
