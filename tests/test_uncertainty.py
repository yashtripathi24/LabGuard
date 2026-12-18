import numpy as np
import pytest
from scipy.stats import t

from labguard.regression import linear_regression


def test_uncertainty_matches_independent_ols_reference():
    x = np.array([1.0, 2.0, 4.0, 7.0, 11.0])
    y = np.array([2.8, 5.0, 8.9, 14.2, 22.1])
    result = linear_regression(x, y)

    x_mean = x.mean()
    y_mean = y.mean()
    sxx = np.sum((x - x_mean) ** 2)
    slope = np.sum((x - x_mean) * (y - y_mean)) / sxx
    intercept = y_mean - slope * x_mean
    residuals = y - (slope * x + intercept)
    sse = np.sum(residuals**2)
    df = len(x) - 2
    residual_sd = np.sqrt(sse / df)
    slope_se = residual_sd / np.sqrt(sxx)
    intercept_se = residual_sd * np.sqrt(1 / len(x) + x_mean**2 / sxx)
    t_critical = t.ppf(0.975, df)

    assert result.sse == pytest.approx(sse)
    assert result.degrees_of_freedom == df
    assert result.residual_standard_deviation == pytest.approx(residual_sd)
    assert result.slope_standard_error == pytest.approx(slope_se)
    assert result.intercept_standard_error == pytest.approx(intercept_se)
    assert result.slope_confidence_interval_95 == pytest.approx(
        (slope - t_critical * slope_se, slope + t_critical * slope_se)
    )
    assert result.intercept_confidence_interval_95 == pytest.approx(
        (intercept - t_critical * intercept_se, intercept + t_critical * intercept_se)
    )


def test_uncertainty_is_unavailable_without_residual_degrees_of_freedom():
    result = linear_regression([0, 1], [2, 4])

    assert result.degrees_of_freedom == 0
    assert result.residual_standard_deviation is None
    assert result.slope_standard_error is None
    assert result.slope_confidence_interval_95 is None
    assert "three observations" in result.uncertainty.note


def test_perfect_fit_reports_zero_statistical_uncertainty_but_not_measurement_uncertainty():
    result = linear_regression([0, 1, 2, 3], [1, 3, 5, 7])

    assert result.sse == pytest.approx(0)
    assert result.slope_standard_error == pytest.approx(0)
    assert result.intercept_standard_error == pytest.approx(0)
    assert result.slope_confidence_interval_95 == pytest.approx((2, 2))
    assert "instrument measurement uncertainty" in result.uncertainty.note
