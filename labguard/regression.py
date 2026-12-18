"""Ordinary least-squares linear regression."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class RegressionUncertainty:
    """Residual-based statistical uncertainty for a fitted straight line."""

    degrees_of_freedom: int
    sse: float
    residual_standard_deviation: float | None
    slope_standard_error: float | None
    intercept_standard_error: float | None
    t_critical_95: float | None
    slope_confidence_interval_95: tuple[float, float] | None
    intercept_confidence_interval_95: tuple[float, float] | None
    note: str


@dataclass(frozen=True)
class RegressionResult:
    """Linear fit and the intermediate values used to explain it."""

    slope: float
    intercept: float
    r_squared: float
    rmse: float
    x: np.ndarray
    y: np.ndarray
    predicted: np.ndarray
    residuals: np.ndarray
    x_mean: float
    y_mean: float
    sum_squared_x_deviation: float
    sum_cross_deviation: float
    sum_squared_residuals: float
    sum_squared_y_deviation: float

    @property
    def sse(self) -> float:
        """Residual sum of squares (SSE)."""

        return self.sum_squared_residuals

    @property
    def degrees_of_freedom(self) -> int:
        """Residual degrees of freedom for a line with an intercept."""

        return len(self.x) - 2

    @property
    def uncertainty(self) -> RegressionUncertainty:
        return calculate_uncertainty(self)

    @property
    def residual_standard_deviation(self) -> float | None:
        return self.uncertainty.residual_standard_deviation

    @property
    def slope_standard_error(self) -> float | None:
        return self.uncertainty.slope_standard_error

    @property
    def intercept_standard_error(self) -> float | None:
        return self.uncertainty.intercept_standard_error

    @property
    def slope_confidence_interval_95(self) -> tuple[float, float] | None:
        return self.uncertainty.slope_confidence_interval_95

    @property
    def intercept_confidence_interval_95(self) -> tuple[float, float] | None:
        return self.uncertainty.intercept_confidence_interval_95


def linear_regression(x: Sequence[float], y: Sequence[float]) -> RegressionResult:
    """Fit ``y = slope*x + intercept`` using ordinary least squares."""

    try:
        x_values = np.asarray(x, dtype=float)
        y_values = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X and Y must contain only numeric values.") from exc

    if x_values.ndim != 1 or y_values.ndim != 1:
        raise ValueError("X and Y must be one-dimensional sequences.")
    if len(x_values) != len(y_values):
        raise ValueError("X and Y must contain the same number of observations.")
    if len(x_values) < 2:
        raise ValueError("At least two observations are required.")
    if not np.isfinite(x_values).all() or not np.isfinite(y_values).all():
        raise ValueError("X and Y must contain only finite numeric values.")

    x_mean = float(np.mean(x_values))
    y_mean = float(np.mean(y_values))
    centered_x = x_values - x_mean
    centered_y = y_values - y_mean
    sum_squared_x_deviation = float(np.sum(centered_x**2))
    if sum_squared_x_deviation == 0:
        raise ValueError("The independent variable X must not be constant.")

    sum_cross_deviation = float(np.sum(centered_x * centered_y))
    slope = sum_cross_deviation / sum_squared_x_deviation
    intercept = y_mean - slope * x_mean
    predicted = slope * x_values + intercept
    residuals = y_values - predicted
    sum_squared_residuals = float(np.sum(residuals**2))
    sum_squared_y_deviation = float(np.sum(centered_y**2))

    if sum_squared_y_deviation == 0:
        r_squared = 1.0 if sum_squared_residuals == 0 else 0.0
    else:
        r_squared = 1.0 - sum_squared_residuals / sum_squared_y_deviation

    return RegressionResult(
        slope=float(slope),
        intercept=float(intercept),
        r_squared=float(r_squared),
        rmse=float(np.sqrt(np.mean(residuals**2))),
        x=x_values,
        y=y_values,
        predicted=predicted,
        residuals=residuals,
        x_mean=x_mean,
        y_mean=y_mean,
        sum_squared_x_deviation=sum_squared_x_deviation,
        sum_cross_deviation=sum_cross_deviation,
        sum_squared_residuals=sum_squared_residuals,
        sum_squared_y_deviation=sum_squared_y_deviation,
    )


def calculate_uncertainty(
    result: RegressionResult,
    *,
    confidence_level: float = 0.95,
) -> RegressionUncertainty:
    """Calculate residual-based standard errors and Student-t confidence intervals.

    These values describe statistical variation around this fitted dataset. They do
    not estimate instrument resolution, calibration error, or other measurement
    uncertainty.
    """

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    degrees_of_freedom = result.degrees_of_freedom
    if degrees_of_freedom <= 0:
        return RegressionUncertainty(
            degrees_of_freedom=degrees_of_freedom,
            sse=result.sse,
            residual_standard_deviation=None,
            slope_standard_error=None,
            intercept_standard_error=None,
            t_critical_95=None,
            slope_confidence_interval_95=None,
            intercept_confidence_interval_95=None,
            note="Unavailable: at least three observations are required for residual degrees of freedom.",
        )

    from scipy.stats import t

    residual_standard_deviation = float(np.sqrt(result.sse / degrees_of_freedom))
    slope_standard_error = float(
        residual_standard_deviation / np.sqrt(result.sum_squared_x_deviation)
    )
    intercept_standard_error = float(
        residual_standard_deviation
        * np.sqrt(1 / len(result.x) + result.x_mean**2 / result.sum_squared_x_deviation)
    )
    alpha = 1 - confidence_level
    t_critical = float(t.ppf(1 - alpha / 2, degrees_of_freedom))
    slope_margin = t_critical * slope_standard_error
    intercept_margin = t_critical * intercept_standard_error
    if result.sse == 0:
        note = (
            "Residual-based statistical uncertainty is zero because the fit is perfect; "
            "instrument measurement uncertainty is not included."
        )
    else:
        note = (
            "These are regression-derived statistical uncertainties from residual scatter; "
            "instrument measurement uncertainty is not included."
        )

    return RegressionUncertainty(
        degrees_of_freedom=degrees_of_freedom,
        sse=result.sse,
        residual_standard_deviation=residual_standard_deviation,
        slope_standard_error=slope_standard_error,
        intercept_standard_error=intercept_standard_error,
        t_critical_95=t_critical,
        slope_confidence_interval_95=(result.slope - slope_margin, result.slope + slope_margin),
        intercept_confidence_interval_95=(
            result.intercept - intercept_margin,
            result.intercept + intercept_margin,
        ),
        note=note,
    )
