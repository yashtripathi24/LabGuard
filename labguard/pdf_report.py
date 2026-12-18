"""Programmatic A4 laboratory reports.

The PDF layer only presents already-computed LabGuard models.  It deliberately
does not call the regression, formula, validation, or experiment engines.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    TableStyle,
)
from reportlab.graphics.shapes import Circle, Drawing, Line, String

from .executor import ExperimentResult, PlotSpecification
from .formula_engine import FormulaEvaluation
from .metadata import ExperimentMetadata
from .regression import RegressionResult
from .templates import TemplateAnalysis
from .validation import ValidationResult


_FONT_NAME = "Helvetica"
_FONT_READY = False


def _font_name() -> str:
    """Use a Unicode-capable local font when available, otherwise Helvetica."""

    global _FONT_READY, _FONT_NAME
    if _FONT_READY:
        return _FONT_NAME
    candidates = (
        ("LabGuardSans", "C:/Windows/Fonts/arial.ttf"),
        ("LabGuardSans", "C:/Windows/Fonts/segoeui.ttf"),
        ("LabGuardSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    for name, filename in candidates:
        if not Path(filename).is_file():
            continue
        try:
            pdfmetrics.registerFont(TTFont(name, filename))
        except (OSError, ValueError):
            continue
        _FONT_NAME = name
        break
    _FONT_READY = True
    return _FONT_NAME


def _number(value: Any) -> str:
    if value is None:
        return "Unavailable"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(numeric):
        return "Unavailable"
    return f"{numeric:.8g}"


def _text(value: Any) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, (float, np.floating, int, np.integer)) and not isinstance(value, bool):
        return _number(value)
    try:
        if pd.isna(value):
            return "Unavailable"
    except (TypeError, ValueError):
        pass
    return str(value)


def _paragraph(value: Any, style: ParagraphStyle) -> Paragraph:
    content = escape(_text(value)).replace("\n", "<br/>")
    return Paragraph(content, style)


def _styles() -> tuple[dict[str, ParagraphStyle], str]:
    font = _font_name()
    base = getSampleStyleSheet()
    styles = {
        "body": ParagraphStyle("LabGuardBody", parent=base["BodyText"], fontName=font, fontSize=9, leading=12, spaceAfter=4),
        "small": ParagraphStyle("LabGuardSmall", parent=base["BodyText"], fontName=font, fontSize=7.2, leading=9),
        "title": ParagraphStyle("LabGuardTitle", parent=base["Title"], fontName=font, fontSize=19, leading=23, alignment=TA_CENTER, textColor=colors.HexColor("#123b5d"), spaceAfter=12),
        "section": ParagraphStyle("LabGuardSection", parent=base["Heading2"], fontName=font, fontSize=13, leading=16, textColor=colors.HexColor("#123b5d"), spaceBefore=10, spaceAfter=6),
        "subsection": ParagraphStyle("LabGuardSubsection", parent=base["Heading3"], fontName=font, fontSize=10.5, leading=13, textColor=colors.HexColor("#1f4e79"), spaceBefore=7, spaceAfter=4),
        "table_header": ParagraphStyle("LabGuardTableHeader", parent=base["BodyText"], fontName=font, fontSize=7.2, leading=8.5, textColor=colors.white),
        "table_cell": ParagraphStyle("LabGuardTableCell", parent=base["BodyText"], fontName=font, fontSize=7.1, leading=8.5),
    }
    return styles, font


def _section(number: int, title: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph(f"{number}. {escape(title)}", styles["section"])


def _table(frame: pd.DataFrame, styles: dict[str, ParagraphStyle], *, max_columns: int | None = None) -> LongTable:
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    data_frame = frame.copy(deep=True)
    if max_columns is not None and len(data_frame.columns) > max_columns:
        data_frame = data_frame.iloc[:, :max_columns]
    headers = [_paragraph(column, styles["table_header"]) for column in data_frame.columns]
    rows = [[_paragraph(value, styles["table_cell"]) for value in row] for row in data_frame.itertuples(index=False, name=None)]
    if not headers:
        headers = [_paragraph("No data", styles["table_header"])]
    table = LongTable([headers, *rows], repeatRows=1, splitByRow=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#245b7a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c5cc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f7f9")]),
            ]
        )
    )
    return table


def _key_value_table(rows: Iterable[tuple[str, Any]], styles: dict[str, ParagraphStyle]) -> LongTable:
    frame = pd.DataFrame([(label, _text(value)) for label, value in rows], columns=["Quantity", "Value"])
    return _table(frame, styles)


def _issue_rows(validation: ValidationResult | None, workflow: ExperimentResult | None) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    if validation is not None:
        rows.extend((issue.kind, issue.message + (f" (rows {', '.join(map(str, issue.rows))})" if issue.rows else "")) for issue in validation.issues)
    if workflow is not None:
        rows.extend((issue.kind, issue.message + (f" (rows {', '.join(map(str, issue.rows))})" if issue.rows else "")) for issue in workflow.errors)
        rows.extend(("warning", warning) for warning in workflow.warnings)
    return rows


def _graph(
    x: Iterable[float],
    y: Iterable[float],
    *,
    predicted: Iterable[float] | None = None,
    title: str,
    x_label: str,
    y_label: str,
    residual: bool = False,
    font: str,
) -> Drawing | Paragraph:
    x_values = np.asarray(list(x), dtype=float)
    y_values = np.asarray(list(y), dtype=float)
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    x_values, y_values = x_values[finite], y_values[finite]
    if len(x_values) == 0:
        return Paragraph(f"{escape(title)}: graph unavailable.", ParagraphStyle("UnavailableGraph", fontName=font, fontSize=9))

    width, height = 500, 260
    left, right, bottom, top = 58, 18, 42, 28
    drawing = Drawing(width, height)
    xmin, xmax = float(np.min(x_values)), float(np.max(x_values))
    ymin, ymax = float(np.min(y_values)), float(np.max(y_values))
    if np.isclose(xmin, xmax):
        xmin, xmax = xmin - 0.5, xmax + 0.5
    if np.isclose(ymin, ymax):
        pad = max(abs(ymin) * 0.05, 0.5)
        ymin, ymax = ymin - pad, ymax + pad
    xscale = (width - left - right) / (xmax - xmin)
    yscale = (height - bottom - top) / (ymax - ymin)

    def point(x_value: float, y_value: float) -> tuple[float, float]:
        return left + (x_value - xmin) * xscale, bottom + (y_value - ymin) * yscale

    drawing.add(String(width / 2, height - 15, title, fontName=font, fontSize=10, textAnchor="middle"))
    drawing.add(Line(left, bottom, width - right, bottom, strokeColor=colors.black))
    drawing.add(Line(left, bottom, left, height - top, strokeColor=colors.black))
    drawing.add(String(width / 2, 10, x_label, fontName=font, fontSize=8, textAnchor="middle"))
    drawing.add(String(10, height / 2, y_label, fontName=font, fontSize=8, angle=90, textAnchor="middle"))
    drawing.add(String(left, bottom - 13, _number(xmin), fontName=font, fontSize=6, textAnchor="middle"))
    drawing.add(String(width - right, bottom - 13, _number(xmax), fontName=font, fontSize=6, textAnchor="middle"))
    drawing.add(String(left - 5, bottom, _number(ymin), fontName=font, fontSize=6, textAnchor="end"))
    drawing.add(String(left - 5, height - top, _number(ymax), fontName=font, fontSize=6, textAnchor="end"))
    for x_value, y_value in zip(x_values, y_values):
        px, py = point(float(x_value), float(y_value))
        drawing.add(Circle(px, py, 2.5, fillColor=colors.HexColor("#1f77b4"), strokeColor=colors.HexColor("#1f77b4")))

    if residual:
        zero_y = bottom + (0 - ymin) * yscale if ymin <= 0 <= ymax else None
        if zero_y is not None:
            drawing.add(Line(left, zero_y, width - right, zero_y, strokeColor=colors.grey, strokeDashArray=[3, 2]))
    elif predicted is not None:
        predicted_values = np.asarray(list(predicted), dtype=float)[finite]
        order = np.argsort(x_values)
        points = [point(float(x_values[index]), float(predicted_values[index])) for index in order if np.isfinite(predicted_values[index])]
        for first, second in zip(points, points[1:]):
            drawing.add(Line(first[0], first[1], second[0], second[1], strokeColor=colors.HexColor("#d35400"), strokeWidth=1.4))
    return drawing


def _regression_story(result: RegressionResult, styles: dict[str, ParagraphStyle]) -> list[Any]:
    uncertainty = result.uncertainty
    rows = [
        ("x̄", result.x_mean),
        ("ȳ", result.y_mean),
        ("Sxx = Σ(x − x̄)²", result.sum_squared_x_deviation),
        ("Sxy = Σ(x − x̄)(y − ȳ)", result.sum_cross_deviation),
        ("SSE = Σ(y − ŷ)²", result.sse),
        ("Slope m", result.slope),
        ("Intercept c", result.intercept),
        ("R²", result.r_squared),
        ("RMSE", result.rmse),
        ("Degrees of freedom", result.degrees_of_freedom),
    ]
    story: list[Any] = [
        Paragraph("For y = mx + c: m = Sxy / Sxx and c = ȳ − mx̄.", styles["body"]),
        _key_value_table(rows, styles),
        Spacer(1, 4),
        Paragraph("Regression-derived statistical uncertainty", styles["subsection"]),
        Paragraph(escape(uncertainty.note), styles["body"]),
        _key_value_table(
            [
                ("Residual standard deviation s", uncertainty.residual_standard_deviation),
                ("Standard error of slope SE(m)", uncertainty.slope_standard_error),
                ("Standard error of intercept SE(c)", uncertainty.intercept_standard_error),
                ("95% Student-t critical value", uncertainty.t_critical_95),
                ("95% slope confidence interval", uncertainty.slope_confidence_interval_95),
                ("95% intercept confidence interval", uncertainty.intercept_confidence_interval_95),
            ],
            styles,
        ),
        Paragraph("s = √(SSE / df); SE(m) = s / √Sxx; SE(c) = s√(1/n + x̄²/Sxx); interval = estimate ± t*SE. These are statistical regression quantities, not instrument uncertainty.", styles["small"]),
    ]
    return story


def _formula_story(evaluation: FormulaEvaluation | None, styles: dict[str, ParagraphStyle]) -> list[Any]:
    if evaluation is None:
        return [Paragraph("No derived-column evaluation was supplied.", styles["body"])]
    if not evaluation.definitions:
        return [Paragraph("No derived columns were defined.", styles["body"])]
    story: list[Any] = []
    if evaluation.definitions:
        frame = pd.DataFrame(
            [(item.name, item.expression, item.unit or "Not specified") for item in evaluation.definitions],
            columns=["Name", "Formula", "Output unit"],
        )
        story.extend([_table(frame, styles), Spacer(1, 4)])
        story.append(Paragraph("Representative substitutions", styles["subsection"]))
        substitution_rows: list[tuple[str, str]] = []
        for provenance in evaluation.provenance:
            if provenance.steps:
                step = provenance.steps[0]
                inputs = ", ".join(f"{name} = {_number(value)}" for name, value in step.inputs) or "No numeric inputs"
                substitution_rows.append((f"{provenance.name}, row {step.row}", f"{inputs} → {_number(step.result)}"))
        story.append(_key_value_table(substitution_rows or [("Status", "Unavailable")], styles))
    if evaluation.issues:
        story.append(Paragraph("Calculation validation warnings", styles["subsection"]))
        story.extend(Paragraph(f"• {escape(issue.kind)}: {escape(issue.message)}", styles["body"]) for issue in evaluation.issues)
    return story


def generate_pdf_report(
    *,
    title: str,
    observations: pd.DataFrame,
    x_column: str,
    y_column: str,
    validation: ValidationResult | None = None,
    result: RegressionResult | None = None,
    x_unit: str = "",
    y_unit: str = "",
    metadata: ExperimentMetadata | None = None,
    analysis: TemplateAnalysis | None = None,
    original_observations: pd.DataFrame | None = None,
    formula_evaluation: FormulaEvaluation | None = None,
    configuration_result: ExperimentResult | None = None,
) -> bytes:
    """Generate an A4 PDF from existing LabGuard result models."""

    styles, font = _styles()
    if analysis is not None:
        result = analysis.result
        x_unit, y_unit = analysis.x_unit, analysis.y_unit
    if configuration_result is not None and result is None:
        result = configuration_result.regression
    original = original_observations if original_observations is not None else observations
    story: list[Any] = [Paragraph(escape(title), styles["title"]), Paragraph("Engineering laboratory report", styles["body"])]

    metadata_rows: list[tuple[str, Any]] = []
    if metadata is not None:
        metadata_rows.extend(
            [
                ("Student", metadata.student_name or "Not provided"),
                ("Student ID", metadata.student_id or "Not provided"),
                ("Course", metadata.course or "Not provided"),
                ("Date", metadata.date or "Not provided"),
                ("Aim", metadata.aim or "Not provided"),
                ("Apparatus", metadata.apparatus or "Not provided"),
                ("Methodology", metadata.methodology or "Not provided"),
            ]
        )
    if configuration_result is not None:
        config = configuration_result.configuration
        metadata_rows.extend(
            [
                ("Experiment ID", config.experiment_id),
                ("Aim", config.aim or "Not provided"),
                ("Apparatus", config.apparatus or "Not provided"),
                ("Theory", config.theory or "Not provided"),
            ]
        )
    if metadata_rows:
        story.extend([_section(1, "Experiment details", styles), _key_value_table(metadata_rows, styles)])

    section_number = 2 if metadata_rows else 1
    if analysis is not None and analysis.definition is not None:
        definition = analysis.definition
        story.extend(
            [
                _section(section_number, "Aim and theoretical background", styles),
                Paragraph(escape(definition.aim), styles["body"]),
                Paragraph(escape(definition.theoretical_background), styles["body"]),
                Paragraph(f"Expected relationship: {escape(definition.expected_relationship)}", styles["body"]),
            ]
        )
        section_number += 1
        assumptions, limitations = definition.assumptions, definition.limitations
    elif configuration_result is not None:
        config = configuration_result.configuration
        story.extend([_section(section_number, "Aim and theoretical background", styles), Paragraph(escape(config.aim or "Not provided"), styles["body"]), Paragraph(escape(config.theory or "Not provided"), styles["body"])])
        section_number += 1
        assumptions, limitations = config.assumptions, config.limitations
    else:
        assumptions, limitations = (), ()

    story.append(_section(section_number, "Assumptions and limitations", styles))
    story.append(Paragraph("Assumptions: " + ("; ".join(escape(item) for item in assumptions) if assumptions else "None supplied."), styles["body"]))
    story.append(Paragraph("Limitations: " + ("; ".join(escape(item) for item in limitations) if limitations else "None supplied."), styles["body"]))
    section_number += 1

    story.extend([_section(section_number, "Original observations", styles), _table(original, styles)])
    section_number += 1

    if analysis is not None and analysis.calculation_table is not None:
        story.extend([_section(section_number, "Derived calculations", styles), _table(analysis.calculation_table, styles)])
        section_number += 1
    elif configuration_result is not None:
        story.extend([_section(section_number, "Derived calculations", styles), *_formula_story(configuration_result.formula_evaluation, styles)])
        if not configuration_result.derived_observations.empty:
            story.append(_table(configuration_result.derived_observations, styles))
        section_number += 1
    elif formula_evaluation is not None:
        story.extend([_section(section_number, "Derived calculations", styles), *_formula_story(formula_evaluation, styles)])
        section_number += 1

    if analysis is not None:
        story.append(Paragraph("Template formulas", styles["subsection"]))
        story.extend(Paragraph(escape(formula), styles["body"]) for formula in analysis.calculation_formulas)
        if analysis.calculation_evaluation is not None:
            story.extend(_formula_story(analysis.calculation_evaluation, styles))

    issue_rows = _issue_rows(validation, configuration_result)
    story.append(_section(section_number, "Validation summary", styles))
    if issue_rows:
        story.append(_table(pd.DataFrame(issue_rows, columns=["Type", "Message"]), styles))
    else:
        story.append(Paragraph("No validation issues were reported.", styles["body"]))
    section_number += 1

    if result is not None:
        regression_story = _regression_story(result, styles)
        story.append(KeepTogether([_section(section_number, "Regression calculations and uncertainty", styles), regression_story[0]]))
        story.extend(regression_story[1:])
        section_number += 1
        if analysis is not None and analysis.explanation:
            story.append(Paragraph(escape(analysis.explanation), styles["body"]))
        if analysis is not None and any(item is not None for item in (analysis.x_measurement, analysis.y_measurement)):
            story.append(Paragraph("Instrument-resolution uncertainty", styles["subsection"]))
            measurement_rows = []
            for measurement in (analysis.x_measurement, analysis.y_measurement):
                if measurement is not None:
                    measurement_rows.append((measurement.quantity, f"{measurement.resolution if measurement.is_specified else 'Not specified'} {measurement.unit}; uB = {_number(measurement.standard_uncertainty) if measurement.is_specified else 'Not specified'}"))
            story.append(_key_value_table(measurement_rows, styles))
            story.append(Paragraph("Rounding is modelled as an independent uniform distribution over ±resolution/2, with uB = resolution / √12. This is separate from regression standard errors and confidence intervals.", styles["small"]))
    else:
        story.extend([_section(section_number, "Regression calculations and uncertainty", styles), Paragraph("Regression was not configured or was unavailable.", styles["body"])])
        section_number += 1

    if analysis is not None and analysis.final_results:
        story.append(_section(section_number, "Final experimental results", styles))
        story.append(_table(pd.DataFrame([(item.name, item.value, item.unit, item.uncertainty, item.note or item.description) for item in analysis.final_results], columns=["Quantity", "Value", "Unit", "Uncertainty", "Meaning / status"]), styles))
        section_number += 1
    elif configuration_result is not None:
        story.append(_section(section_number, "Final experimental results", styles))
        story.append(_table(pd.DataFrame([(item.name, item.value, item.unit, item.uncertainty_note, item.note) for item in configuration_result.final_results], columns=["Quantity", "Value", "Unit", "Uncertainty status", "Status"]), styles))
        if configuration_result.scalar_steps:
            story.append(Paragraph("Representative scalar substitutions", styles["subsection"]))
            story.append(_table(pd.DataFrame([(step.name, step.expression, ", ".join(f"{name} = {_number(value)}" for name, value in step.substitutions), step.result) for step in configuration_result.scalar_steps], columns=["Result", "Expression", "Substitutions", "Value"]), styles))
        section_number += 1
    elif result is not None:
        story.append(_section(section_number, "Final experimental results", styles))
        story.append(_key_value_table([("Slope", f"{_number(result.slope)} {y_unit}/{x_unit}".strip("/")), ("Intercept", f"{_number(result.intercept)} {y_unit}".strip())], styles))
        section_number += 1

    if result is not None:
        graph_spec: PlotSpecification | None = None
        if configuration_result is not None:
            graph_spec = next((spec for spec in configuration_result.plot_specs if spec.regression_id), None)
        graph_x = graph_spec.x_label if graph_spec else x_column
        graph_y = graph_spec.y_label if graph_spec else y_column
        graph_x_unit = graph_spec.x_unit if graph_spec else x_unit
        graph_y_unit = graph_spec.y_unit if graph_spec else y_unit
        story.append(_section(section_number, "Graphs and regression analysis", styles))
        story.append(_graph(result.x, result.y, predicted=result.predicted, title=graph_spec.title if graph_spec else "Observations and regression line", x_label=f"{graph_x} ({graph_x_unit})" if graph_x_unit else graph_x, y_label=f"{graph_y} ({graph_y_unit})" if graph_y_unit else graph_y, font=font))
        story.append(Spacer(1, 8))
        story.append(_graph(result.x, result.residuals, title="Residual plot", x_label=graph_x, y_label="Residual", residual=True, font=font))
        section_number += 1
    elif configuration_result is not None and configuration_result.plot_specs:
        story.append(_section(section_number, "Graphs", styles))
        for spec in configuration_result.plot_specs:
            if spec.x not in configuration_result.normalized_observations or spec.y not in configuration_result.normalized_observations:
                continue
            story.append(_graph(configuration_result.normalized_observations[spec.x], configuration_result.normalized_observations[spec.y], title=spec.title, x_label=spec.x_label, y_label=spec.y_label, font=font))
            story.append(Spacer(1, 8))
        section_number += 1

    story.append(_section(section_number, "Conclusion and report status", styles))
    if issue_rows:
        story.append(Paragraph("The report preserves the validation and execution issues above. Unavailable values have not been replaced or inferred.", styles["body"]))
    else:
        story.append(Paragraph("No warnings were supplied. No qualitative conclusion was inferred beyond the displayed calculations.", styles["body"]))

    buffer = __import__("io").BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=17 * mm,
        bottomMargin=16 * mm,
        title=title,
        author="LabGuard",
    )

    def footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(font, 7)
        canvas.setFillColor(colors.HexColor("#5f6b72"))
        canvas.drawString(16 * mm, 9 * mm, "LabGuard laboratory report")
        canvas.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()

