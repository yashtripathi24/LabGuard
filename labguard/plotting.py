"""Plotly figures for a regression result."""

from typing import Any

import numpy as np

from .regression import RegressionResult


def axis_label(name: str, unit: str) -> str:
    return f"{name} ({unit})" if unit.strip() else name


def build_regression_figure(
    result: RegressionResult,
    x_name: str,
    y_name: str,
    x_unit: str = "",
    y_unit: str = "",
) -> Any:
    """Return observations and the fitted line in one interactive figure."""

    import plotly.graph_objects as go

    line_x = np.linspace(float(np.min(result.x)), float(np.max(result.x)), 100)
    figure = go.Figure()
    figure.add_scatter(x=result.x, y=result.y, mode="markers", name="Observations")
    figure.add_scatter(
        x=line_x,
        y=result.slope * line_x + result.intercept,
        mode="lines",
        name="Regression line",
    )
    figure.update_layout(
        title="Experimental observations and linear regression",
        xaxis_title=axis_label(x_name, x_unit),
        yaxis_title=axis_label(y_name, y_unit),
        template="plotly_white",
    )
    return figure


def build_residual_figure(
    result: RegressionResult,
    x_name: str,
    y_unit: str = "",
    x_unit: str = "",
) -> Any:
    """Return residuals against X with a zero reference line."""

    import plotly.graph_objects as go

    figure = go.Figure()
    figure.add_scatter(x=result.x, y=result.residuals, mode="markers", name="Residuals")
    figure.add_hline(y=0, line_dash="dash", line_color="gray")
    figure.update_layout(
        title="Residual plot",
        xaxis_title=axis_label(x_name, x_unit),
        yaxis_title=axis_label("Residual", y_unit),
        template="plotly_white",
    )
    return figure


