"""HTML report generation."""

from html import escape
from typing import Any

import pandas as pd

from .metadata import ExperimentMetadata
from .formula_engine import FormulaEvaluation
from .executor import ExperimentResult
from .regression import RegressionResult, RegressionUncertainty
from .templates import TemplateAnalysis
from .validation import ValidationResult


def _number(value: float) -> str:
    return f"{value:.8g}"


def _optional_number(value: float | None) -> str:
    return "Unavailable" if value is None else _number(value)


def _interval(value: tuple[float, float] | None) -> str:
    return "Unavailable" if value is None else f"[{_number(value[0])}, {_number(value[1])}]"


def _figure_html(figure: Any, *, include_plotlyjs: bool = False) -> str:
    if figure is None:
        return "<p>No graph is available because regression did not run.</p>"
    import plotly.io as pio

    return pio.to_html(figure, full_html=False, include_plotlyjs=include_plotlyjs)


def _metadata_html(metadata: ExperimentMetadata | None) -> str:
    if metadata is None:
        return ""
    details = [
        ("Aim", metadata.aim),
        ("Apparatus", metadata.apparatus),
        ("Methodology", metadata.methodology),
        ("Student", metadata.student_name),
        ("Student ID", metadata.student_id),
        ("Course", metadata.course),
        ("Date", metadata.date),
    ]
    rows = "".join(
        f"<tr><th>{escape(label)}</th><td>{escape(value) or 'Not provided'}</td></tr>"
        for label, value in details
    )
    return f"<section><h2>Experiment metadata</h2><table class='metrics'>{rows}</table></section>"


def _uncertainty_html(uncertainty: RegressionUncertainty) -> str:
    rows = [
        ("Degrees of freedom", str(uncertainty.degrees_of_freedom)),
        ("SSE", _number(uncertainty.sse)),
        ("Residual standard deviation", _optional_number(uncertainty.residual_standard_deviation)),
        ("Standard error of slope", _optional_number(uncertainty.slope_standard_error)),
        ("Standard error of intercept", _optional_number(uncertainty.intercept_standard_error)),
        ("95% Student-t critical value", _optional_number(uncertainty.t_critical_95)),
        ("95% slope confidence interval", _interval(uncertainty.slope_confidence_interval_95)),
        ("95% intercept confidence interval", _interval(uncertainty.intercept_confidence_interval_95)),
    ]
    row_html = "".join(
        f"<tr><th>{escape(label)}</th><td>{escape(value)}</td></tr>" for label, value in rows
    )
    return f"""
    <h3>Regression-derived statistical uncertainty</h3>
    <p>{escape(uncertainty.note)}</p>
    <table class="metrics">{row_html}</table>
    <p>For a line with an intercept: <code>s = sqrt(SSE / df)</code>,
    <code>SE(m) = s / sqrt(Sxx)</code>,
    <code>SE(c) = s sqrt(1/n + x&#772;²/Sxx)</code>, and
    <code>estimate &plusmn; t*SE</code>. These are not instrument measurement uncertainties.</p>
    """


def _measurement_html(analysis: TemplateAnalysis | None) -> str:
    if analysis is None:
        return ""
    specs = [analysis.x_measurement, analysis.y_measurement]
    if not any(spec is not None for spec in specs):
        return ""
    rows = []
    for spec in specs:
        if spec is None:
            continue
        resolution = "Not specified" if spec.resolution is None else _number(spec.resolution)
        standard = "Not specified" if spec.standard_uncertainty is None else _number(spec.standard_uncertainty)
        rows.append(
            f"<tr><th>{escape(spec.quantity)}</th><td>{escape(spec.unit)}</td>"
            f"<td>{resolution}</td><td>{standard}</td></tr>"
        )
    return f"""
    <h3>Instrument specifications</h3>
    <table class="metrics">
      <tr><th>Quantity</th><th>Unit</th><th>Resolution</th><th>Standard uncertainty</th></tr>
      {''.join(rows)}
    </table>
    <p>Rounding is modelled as a uniform distribution over &plusmn;resolution/2,
    so <code>u<sub>B</sub> = resolution / sqrt(12)</code>. Missing resolution is
    unspecified, not zero uncertainty.</p>
    """


def _formula_html(evaluation: FormulaEvaluation | None) -> str:
    if evaluation is None:
        return ""
    if not evaluation.definitions:
        return "<section><h2>Calculated columns</h2><p>No calculated columns were defined.</p></section>"
    rows = []
    for definition in evaluation.definitions:
        provenance = next((item for item in evaluation.provenance if item.name == definition.name), None)
        dependencies = ", ".join(provenance.dependencies) if provenance else "Unavailable"
        rows.append(
            f"<tr><th>{escape(definition.name)}</th><td><code>{escape(definition.expression)}</code></td>"
            f"<td>{escape(definition.unit) or 'Not specified'}</td><td>{escape(dependencies)}</td></tr>"
        )
    warning_html = ""
    if evaluation.issues:
        warning_items = "".join(
            f"<li><strong>{escape(issue.kind)}</strong>: {escape(issue.message)}"
            + (f" (rows {', '.join(map(str, issue.rows))})" if issue.rows else "")
            + "</li>"
            for issue in evaluation.issues
        )
        warning_html = f"<h3>Calculation validation warnings</h3><ul>{warning_items}</ul>"
    step_html = []
    for provenance in evaluation.provenance:
        for step in provenance.steps:
            inputs = ", ".join(f"{escape(name)} = {value:.8g}" for name, value in step.inputs) or "No numeric inputs"
            result = "Unavailable" if step.result is None else _number(step.result)
            step_html.append(
                f"<li><strong>{escape(provenance.name)}, row {step.row}:</strong> "
                f"{inputs} &rarr; result {result}</li>"
            )
    return f"""
    <section><h2>Calculated columns</h2>
    <p>Expressions are evaluated by a restricted AST interpreter using vectorized
    NumPy/Pandas operations. Units are descriptive labels supplied by the user; no
    physical-unit consistency is inferred.</p>
    <table class="metrics">
      <tr><th>Name</th><th>Formula</th><th>Output unit</th><th>Dependencies</th></tr>
      {''.join(rows)}
    </table>
    {warning_html}
    <h3>Representative substitutions</h3><ul>{''.join(step_html) or '<li>Unavailable</li>'}</ul>
    </section>
    """


def _experiment_html(analysis: TemplateAnalysis | None) -> str:
    if analysis is None or analysis.definition is None:
        return ""
    definition = analysis.definition
    calculation_table = ""
    if analysis.calculation_table is not None:
        calculation_table = (
            "<h3>Experiment calculation table</h3>"
            + analysis.calculation_table.to_html(index=False, classes="observations", border=0)
        )
    formula_rows = "".join(
        f"<li><code>{escape(formula)}</code></li>" for formula in analysis.calculation_formulas
    )
    final_rows = "".join(
        f"<tr><th>{escape(item.name)}</th><td>{'Unavailable' if item.value is None else _number(item.value)}"
        f" {escape(item.unit)}</td><td>{'Unavailable' if item.uncertainty is None else _number(item.uncertainty)}</td>"
        f"<td>{escape(item.description)} {escape(item.note)}</td></tr>"
        for item in analysis.final_results
    )
    step_items = []
    if analysis.calculation_evaluation is not None:
        for provenance in analysis.calculation_evaluation.provenance:
            for step in provenance.steps[:1]:
                inputs = ", ".join(f"{escape(name)} = {_number(value)}" for name, value in step.inputs)
                value = "Unavailable" if step.result is None else _number(step.result)
                step_items.append(
                    f"<li><strong>{escape(provenance.name)}</strong>, row {step.row}: "
                    f"{inputs or 'no numeric inputs'} &rarr; {value}</li>"
                )
    assumptions = "".join(f"<li>{escape(item)}</li>" for item in analysis.assumptions)
    limitations = "".join(f"<li>{escape(item)}</li>" for item in analysis.limitations)
    instrument_note = (
        f"<p><strong>Instrument uncertainty note:</strong> {escape(analysis.instrument_uncertainty_note)}</p>"
        if analysis.instrument_uncertainty_note else ""
    )
    return f"""
    <section><h2>{escape(definition.title)} experiment template</h2>
      <p><strong>Aim:</strong> {escape(definition.aim)}</p>
      <p><strong>Theoretical background:</strong> {escape(definition.theoretical_background)}</p>
      <p><strong>Expected relationship:</strong> <code>{escape(definition.expected_relationship)}</code></p>
      {calculation_table}
      <h3>Formulas and representative substitutions</h3>
      <ul>{formula_rows or '<li>None</li>'}</ul>
      <ul>{''.join(step_items) or '<li>Unavailable</li>'}</ul>
      <h3>Final physical quantities</h3>
      <table class="metrics"><tr><th>Quantity</th><th>Value</th><th>Regression uncertainty</th><th>Meaning / note</th></tr>{final_rows}</table>
      <h3>Assumptions</h3><ul>{assumptions or '<li>None stated</li>'}</ul>
      <h3>Limitations</h3><ul>{limitations or '<li>None stated</li>'}</ul>
      {instrument_note}
    </section>
    """


def _configuration_html(workflow: ExperimentResult | None) -> str:
    if workflow is None:
        return ""
    config = workflow.configuration
    errors = "".join(
        f"<li><strong>{escape(issue.kind)}</strong>: {escape(issue.message)}"
        + (f" (rows {', '.join(map(str, issue.rows))})" if issue.rows else "")
        + "</li>"
        for issue in workflow.errors
    )
    warnings = "".join(f"<li>{escape(item)}</li>" for item in workflow.warnings)
    formulas = ""
    derived_table = ""
    formula_steps = ""
    if workflow.formula_evaluation is not None and workflow.formula_evaluation.definitions:
        rows = "".join(
            f"<tr><th>{escape(item.name)}</th><td><code>{escape(item.expression)}</code></td><td>{escape(item.unit) or 'Not specified'}</td></tr>"
            for item in workflow.formula_evaluation.definitions
        )
        formulas = f"<h3>Derived-column formulas</h3><table class='metrics'><tr><th>Name</th><th>Expression</th><th>Unit</th></tr>{rows}</table>"
        derived_table = f"<h3>Derived observations</h3>{workflow.derived_observations.to_html(index=False, classes='observations', border=0)}"
        steps = []
        for provenance in workflow.formula_evaluation.provenance:
            if provenance.steps:
                step = provenance.steps[0]
                inputs = ", ".join(f"{escape(name)} = {_number(value)}" for name, value in step.inputs)
                steps.append(f"<li><strong>{escape(provenance.name)}</strong>, row {step.row}: {inputs or 'no inputs'} &rarr; {'Unavailable' if step.result is None else _number(step.result)}</li>")
        formula_steps = f"<h3>Derived calculation provenance</h3><ul>{''.join(steps) or '<li>Unavailable</li>'}</ul>"
    scalar_rows = "".join(
        f"<tr><th>{escape(item.name)}</th><td><code>{escape(item.expression)}</code></td><td>{'Unavailable' if item.value is None else _number(item.value)} {escape(item.unit)}</td><td>{escape(item.uncertainty_note)}</td></tr>"
        for item in workflow.final_results
    )
    substitutions = "".join(
        f"<li><strong>{escape(step.name)}</strong>: "
        + (", ".join(f"{escape(name)} = {_number(value)}" for name, value in step.substitutions) or "no substitutions")
        + f" &rarr; {'Unavailable' if step.result is None else _number(step.result)}</li>"
        for step in workflow.scalar_steps
    )
    sections = "".join(
        f"<h3>{escape(section.title)}</h3><p>{escape(section.description)}</p>"
        for section in config.report_sections
    )
    descriptions = "".join(f"<li>{escape(item)}</li>" for item in config.calculation_descriptions)
    assumptions = "".join(f"<li>{escape(item)}</li>" for item in config.assumptions)
    limitations = "".join(f"<li>{escape(item)}</li>" for item in config.limitations)
    plot_rows = "".join(
        f"<tr><th>{escape(plot.id)}</th><td>{escape(plot.x_label)}</td><td>{escape(plot.y_label)}</td><td>{escape(plot.regression_id or 'None')}</td></tr>"
        for plot in workflow.plot_specs
    )
    return f"""
    <section><h2>Configuration-based workflow</h2>
      <p><strong>Configuration ID:</strong> {escape(config.experiment_id)}<br>
      <strong>Aim:</strong> {escape(config.aim)}<br>
      <strong>Theory:</strong> {escape(config.theory)}<br>
      <strong>Apparatus:</strong> {escape(config.apparatus) or 'Not provided'}</p>
      <h3>Assumptions</h3><ul>{assumptions or '<li>None stated</li>'}</ul>
      <h3>Limitations</h3><ul>{limitations or '<li>None stated</li>'}</ul>
      {sections}
      <h3>Normalized observations</h3>{workflow.normalized_observations.to_html(index=False, classes='observations', border=0)}
      {derived_table}{formulas}{formula_steps}
      <h3>Calculation descriptions</h3><ul>{descriptions or '<li>None stated</li>'}</ul>
      <h3>Final configured quantities</h3>
      <table class="metrics"><tr><th>Name</th><th>Expression</th><th>Value</th><th>Uncertainty status</th></tr>{scalar_rows or '<tr><td colspan="4">None</td></tr>'}</table>
      <h3>Scalar substitutions</h3><ul>{substitutions or '<li>Unavailable</li>'}</ul>
      <h3>Configured graphs</h3>
      <table class="metrics"><tr><th>ID</th><th>X axis</th><th>Y axis</th><th>Regression overlay</th></tr>{plot_rows or '<tr><td colspan="4">None</td></tr>'}</table>
      <h3>Warnings and validation errors</h3>
      <ul>{errors or warnings or '<li>None</li>'}</ul>
    </section>
    """


def generate_html_report(
    *,
    title: str,
    observations: pd.DataFrame,
    x_column: str,
    y_column: str,
    validation: ValidationResult,
    result: RegressionResult | None = None,
    x_unit: str = "",
    y_unit: str = "",
    regression_figure: Any = None,
    residual_figure: Any = None,
    metadata: ExperimentMetadata | None = None,
    analysis: TemplateAnalysis | None = None,
    original_observations: pd.DataFrame | None = None,
    formula_evaluation: FormulaEvaluation | None = None,
    configuration_result: ExperimentResult | None = None,
) -> str:
    """Build a self-contained report body suitable for Streamlit download."""

    if analysis is not None:
        result = analysis.result
        x_unit = analysis.x_unit
        y_unit = analysis.y_unit

    issue_items = "".join(
        f"<li><strong>{escape(issue.kind)}</strong>: {escape(issue.message)}"
        + (f" (rows {', '.join(map(str, issue.rows))})" if issue.rows else "")
        + "</li>"
        for issue in validation.issues
    )
    validation_html = (
        "<p class='ok'>No validation issues were found.</p>"
        if validation.is_valid
        else f"<ul>{issue_items}</ul>"
    )
    observations_html = observations.to_html(index=False, classes="observations", border=0)
    metadata_html = _metadata_html(metadata)
    formula_html = _formula_html(formula_evaluation)
    experiment_html = _experiment_html(analysis)
    configuration_html = _configuration_html(configuration_result)
    derived_observations_html = (
        f"<section><h2>Observation table with derived columns</h2>{observations_html}</section>"
        if original_observations is not None
        and formula_evaluation is not None
        and formula_evaluation.definitions
        else ""
    )
    measurement_html = _measurement_html(analysis)
    if result is None:
        calculations_html = "<p>Regression was not calculated because validation issues remain.</p>"
        results_html = "<p>Not available.</p>"
    else:
        uncertainty = result.uncertainty
        calculations_html = f"""
        <p><code>m = &Sigma;((x - x&#772;)(y - y&#772;)) / &Sigma;((x - x&#772;)²)</code></p>
        <p><code>c = y&#772; - m x&#772;</code></p>
        <table class="metrics">
          <tr><th>x&#772;</th><td>{_number(result.x_mean)}</td><th>y&#772;</th><td>{_number(result.y_mean)}</td></tr>
          <tr><th>Sxx = &Sigma;((x - x&#772;)²)</th><td>{_number(result.sum_squared_x_deviation)}</td><th>Sxy = &Sigma;((x - x&#772;)(y - y&#772;))</th><td>{_number(result.sum_cross_deviation)}</td></tr>
          <tr><th>SSE = &Sigma;(y - y&#770;)²</th><td>{_number(result.sse)}</td><th>n</th><td>{len(result.x)}</td></tr>
          <tr><th>slope m</th><td>{_number(result.slope)}</td><th>intercept c</th><td>{_number(result.intercept)}</td></tr>
        </table>
        {_uncertainty_html(uncertainty)}
        {measurement_html}
        """
        slope_name = analysis.slope_name if analysis else "Slope (m)"
        slope_unit = analysis.slope_unit if analysis else ""
        intercept_name = analysis.intercept_name if analysis else "Intercept (c)"
        intercept_unit = analysis.intercept_unit if analysis else ""
        explanation = f"<p>{escape(analysis.explanation)}</p>" if analysis and analysis.explanation else ""
        dependent_symbol = "F" if analysis and analysis.mode == "Hooke's Law" else "V" if analysis and analysis.mode == "Ohm's Law" else "T²" if analysis and analysis.mode == "Simple Pendulum" else "y"
        results_html = f"""
        {explanation}
        <table class="metrics">
          <tr><th>Equation</th><td>{dependent_symbol} = {_number(result.slope)}x + {_number(result.intercept)}</td></tr>
          <tr><th>{escape(slope_name)}</th><td>{_number(result.slope)} {escape(slope_unit)}</td></tr>
          <tr><th>{escape(intercept_name)}</th><td>{_number(result.intercept)} {escape(intercept_unit)}</td></tr>
          <tr><th>R²</th><td>{_number(result.r_squared)}</td></tr>
          <tr><th>RMSE</th><td>{_number(result.rmse)}</td></tr>
          <tr><th>Observations used</th><td>{len(result.x)}</td></tr>
        </table>
        """

    regression_graph_html = _figure_html(regression_figure, include_plotlyjs=True)
    residual_graph_html = _figure_html(residual_figure)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 1100px; margin: 2rem auto; color: #1f2937; }}
h1, h2 {{ color: #123b5d; }} section {{ margin: 1.5rem 0; }}
table {{ border-collapse: collapse; width: 100%; margin: .75rem 0; }}
th, td {{ border: 1px solid #d1d5db; padding: .45rem; text-align: left; }}
th {{ background: #eef4f8; }} .ok {{ color: #147d50; }} code {{ background: #f3f4f6; padding: .2rem; }}
</style></head><body>
<h1>{escape(title)}</h1>
{metadata_html}
<p><strong>Experiment mode:</strong> {escape(analysis.mode if analysis else configuration_result.configuration.title if configuration_result else 'Generic Regression')}<br>
<strong>Independent variable:</strong> {escape(x_column)} {escape(f'({x_unit})' if x_unit else '')}<br>
<strong>Dependent variable:</strong> {escape(y_column)} {escape(f'({y_unit})' if y_unit else '')}</p>
<section><h2>Original observation table</h2>{(original_observations if original_observations is not None else observations).to_html(index=False, classes="observations", border=0)}</section>
{derived_observations_html}
{formula_html}
{experiment_html}
{configuration_html}
<section><h2>Validation summary</h2>{validation_html}</section>
<section><h2>Regression calculations and uncertainty</h2>{calculations_html}</section>
<section><h2>Final results</h2>{results_html}</section>
<section><h2>Regression graph</h2>{regression_graph_html}</section>
<section><h2>Residual graph</h2>{residual_graph_html}</section>
</body></html>"""
