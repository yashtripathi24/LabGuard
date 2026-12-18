"""Streamlit user interface for LabGuard."""

from pathlib import Path

import pandas as pd
import streamlit as st

from labguard.metadata import ExperimentMetadata
from labguard.configuration import ConfigurationError, ExperimentConfiguration
from labguard.builder_ui import render_custom_builder
from labguard.library_ui import render_experiment_library
from labguard.executor import ExperimentResult, WorkflowExecutor
from labguard.instrument import MeasurementSpec
from labguard.formula_engine import FormulaDefinition, FormulaEvaluation, evaluate_formulas
from labguard.plotting import (
    build_regression_figure,
    build_residual_figure,
)
from labguard.report import generate_html_report
from labguard.pdf_report import generate_pdf_report
from labguard.storage import MAX_OBSERVATION_BYTES, MAX_RECORD_BYTES
from labguard.templates import (
    GenericRegressionTemplate,
    HookesLawTemplate,
    OhmsLawTemplate,
    SimplePendulumTemplate,
    TemplateAnalysis,
)
from labguard.validation import ValidationIssue, ValidationResult, drop_unused_rows, validate_observations


ROOT = Path(__file__).parent
SAMPLE_PATHS = {
    "Hooke's Law": ROOT / "data" / "hookes_law.csv",
    "Ohm's Law": ROOT / "data" / "ohms_law.csv",
    "Simple Pendulum": ROOT / "data" / "simple_pendulum.csv",
}
CONFIGURATION_MODE = "Configuration-Based Experiment"
CUSTOM_BUILDER_MODE = "Custom Experiment Builder"
LIBRARY_MODE = "My Experiments"
CONFIGURATION_PATHS = {
    path.stem: path for path in (ROOT / "configurations").glob("*.json")
}
MODES = ["Generic Regression", "Hooke's Law", "Ohm's Law", "Simple Pendulum", CONFIGURATION_MODE, CUSTOM_BUILDER_MODE, LIBRARY_MODE]


def _read_upload(uploaded_file) -> pd.DataFrame:
    if hasattr(uploaded_file, "getvalue") and len(uploaded_file.getvalue()) > MAX_OBSERVATION_BYTES:
        raise ValueError("Observation file exceeds the 10 MB size limit.")
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in {".xls", ".xlsx"}:
        return pd.read_excel(uploaded_file)
    raise ValueError("Upload a CSV, XLS, or XLSX file.")


def _issue_table(validation: ValidationResult) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Type": [issue.kind for issue in validation.issues],
            "Message": [issue.message for issue in validation.issues],
            "Rows": [", ".join(map(str, issue.rows)) or "-" for issue in validation.issues],
            "Columns": [", ".join(issue.columns) or "-" for issue in validation.issues],
        }
    )


def _uncertainty_table(analysis: TemplateAnalysis) -> pd.DataFrame:
    uncertainty = analysis.result.uncertainty

    def display(value) -> object:
        if value is None:
            return "Unavailable"
        if isinstance(value, tuple):
            return f"[{value[0]:.8g}, {value[1]:.8g}]"
        return f"{value:.8g}" if isinstance(value, (int, float)) else str(value)

    return pd.DataFrame(
        {
            "Statistic": [
                "Degrees of freedom",
                "SSE",
                "Residual standard deviation",
                "Standard error of slope",
                "Standard error of intercept",
                "95% Student-t critical value",
                "95% slope confidence interval",
                "95% intercept confidence interval",
            ],
            "Value": [
                display(uncertainty.degrees_of_freedom),
                display(uncertainty.sse),
                display(uncertainty.residual_standard_deviation),
                display(uncertainty.slope_standard_error),
                display(uncertainty.intercept_standard_error),
                display(uncertainty.t_critical_95),
                display(uncertainty.slope_confidence_interval_95),
                display(uncertainty.intercept_confidence_interval_95),
            ],
        }
    )


def _manual_frame(mode: str) -> pd.DataFrame:
    rows = 4

    def blank_columns(*names: str) -> pd.DataFrame:
        return pd.DataFrame({name: pd.Series([None] * rows, dtype="float64") for name in names})

    if mode == "Hooke's Law":
        return blank_columns("Extension", "Force")
    if mode == "Ohm's Law":
        return blank_columns("Current", "Voltage")
    if mode == "Simple Pendulum":
        return blank_columns("Length", "Time", "Oscillations")
    return blank_columns("X", "Y")


def _formula_issue_table(evaluation: FormulaEvaluation) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Type": [issue.kind for issue in evaluation.issues],
            "Formula": [issue.formula or "-" for issue in evaluation.issues],
            "Message": [issue.message for issue in evaluation.issues],
            "Rows": [", ".join(map(str, issue.rows)) or "-" for issue in evaluation.issues],
        }
    )


def _formula_definitions(table: pd.DataFrame) -> list[FormulaDefinition]:
    definitions: list[FormulaDefinition] = []
    for _, row in table.iterrows():
        values = [row.get(column) for column in ("Name", "Formula", "Unit")]
        if all(value is None or pd.isna(value) or not str(value).strip() for value in values):
            continue
        definitions.append(
            FormulaDefinition(
                name="" if pd.isna(row.get("Name")) else str(row.get("Name")),
                expression="" if pd.isna(row.get("Formula")) else str(row.get("Formula")),
                unit="" if pd.isna(row.get("Unit")) else str(row.get("Unit")),
            )
        )
    return definitions


def _run_analysis(
    mode: str,
    frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    x_unit: str,
    y_unit: str,
    extension_unit: str,
    current_unit: str,
    voltage_unit: str,
    length_unit: str,
    oscillations_column: str,
    x_measurement: MeasurementSpec,
    y_measurement: MeasurementSpec,
) -> tuple[ValidationResult, TemplateAnalysis | None]:
    validation = validate_observations(frame, x_column, y_column)
    if not validation.is_valid:
        return validation, None

    if mode == "Hooke's Law":
        analysis = HookesLawTemplate().analyze(
            validation.numeric_data[y_column],
            validation.numeric_data[x_column],
            force_name=y_column,
            extension_name=x_column,
            extension_unit=extension_unit,
            extension_measurement=x_measurement,
            force_measurement=y_measurement,
        )
    elif mode == "Ohm's Law":
        analysis = OhmsLawTemplate().analyze(
            validation.numeric_data[x_column],
            validation.numeric_data[y_column],
            current_name=x_column,
            voltage_name=y_column,
            current_unit=current_unit,
            voltage_unit=voltage_unit,
            current_measurement=x_measurement,
            voltage_measurement=y_measurement,
        )
    elif mode == "Simple Pendulum":
        if oscillations_column not in frame:
            raise ValueError("Select an oscillation-count column.")
        try:
            oscillations = pd.to_numeric(frame[oscillations_column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("Oscillation counts must be numeric positive integers.") from exc
        analysis = SimplePendulumTemplate().analyze(
            validation.numeric_data[x_column],
            validation.numeric_data[y_column],
            oscillations,
            length_name=x_column,
            time_name=y_column,
            oscillations_name=oscillations_column,
            length_unit=length_unit,
            length_measurement=x_measurement,
            time_measurement=y_measurement,
        )
    else:
        analysis = GenericRegressionTemplate().analyze(
            validation.numeric_data[x_column],
            validation.numeric_data[y_column],
            x_name=x_column,
            y_name=y_column,
            x_unit=x_unit,
            y_unit=y_unit,
            x_measurement=x_measurement,
            y_measurement=y_measurement,
        )
    return validation, analysis


def _configuration_validation(result: ExperimentResult) -> ValidationResult:
    issues = [
        ValidationIssue(issue.kind, issue.message, issue.rows, issue.columns)
        for issue in result.errors
    ]
    return ValidationResult(result.normalized_observations.copy(deep=True), issues)


def _configuration_scatter(result: ExperimentResult, spec):
    import plotly.graph_objects as go

    frame = result.normalized_observations
    figure = go.Figure()
    figure.add_scatter(
        x=frame[spec.x],
        y=frame[spec.y],
        mode="markers",
        name="Observations",
    )
    figure.update_layout(
        title=spec.id,
        xaxis_title=f"{spec.x_label} ({spec.x_unit})" if spec.x_unit else spec.x_label,
        yaxis_title=f"{spec.y_label} ({spec.y_unit})" if spec.y_unit else spec.y_label,
        template="plotly_white",
    )
    return figure


def _render_configuration_mode() -> None:
    st.header("Configuration-Based Experiment")
    st.caption("Upload a versioned JSON workflow and a CSV/Excel observation table. The configuration is validated before execution.")
    config_source = st.radio(
        "Configuration source",
        ["Upload JSON", "Bundled example"],
        horizontal=True,
        key="configuration_source",
    )
    configuration = None
    config_error = None
    if config_source == "Upload JSON":
        uploaded_config = st.file_uploader("Experiment configuration JSON", type=["json"], key="configuration_json")
        if uploaded_config is not None:
            try:
                if len(uploaded_config.getvalue()) > MAX_RECORD_BYTES:
                    raise ValueError("Configuration JSON exceeds the 10 MB size limit.")
                configuration = ExperimentConfiguration.from_json(uploaded_config.getvalue().decode("utf-8"))
            except (ConfigurationError, UnicodeDecodeError, ValueError) as exc:
                config_error = str(exc)
    else:
        example_name = st.selectbox("Bundled configuration", sorted(CONFIGURATION_PATHS), key="configuration_example")
        try:
            configuration = ExperimentConfiguration.from_json(CONFIGURATION_PATHS[example_name].read_text(encoding="utf-8"))
        except (OSError, ConfigurationError) as exc:
            config_error = str(exc)
    if config_error:
        st.error(config_error)
    if configuration is None:
        st.info("Choose a valid JSON configuration to continue.")
        return

    st.subheader("Interpreted workflow")
    st.json(configuration.to_dict())
    observation_file = st.file_uploader("Workflow observations (CSV or Excel)", type=["csv", "xls", "xlsx"], key="configuration_observations")
    if observation_file is None:
        st.info("Upload the observation table specified by the configuration.")
        return
    try:
        observations = _read_upload(observation_file)
    except (OSError, ValueError, ImportError) as exc:
        st.error(str(exc))
        return
    st.subheader("Original observations")
    st.dataframe(observations, use_container_width=True, hide_index=True)
    if not st.checkbox("I have reviewed the configuration and observations", key="configuration_confirm"):
        st.info("Confirm the workflow to enable execution.")
        return
    if not st.button("Execute configured workflow", key="execute_configuration"):
        return

    workflow = WorkflowExecutor().execute(configuration, observations)
    if workflow.errors:
        st.error("The configured workflow has validation errors; affected results are unavailable.")
        st.dataframe(_issue_table(_configuration_validation(workflow)), use_container_width=True, hide_index=True)
    else:
        st.success("Configuration executed successfully.")
    st.subheader("Normalized observations")
    st.dataframe(workflow.normalized_observations, use_container_width=True, hide_index=True)
    if not workflow.derived_observations.empty:
        st.subheader("Derived observations")
        st.dataframe(workflow.derived_observations, use_container_width=True, hide_index=True)
    for final in workflow.final_results:
        if final.value is None:
            st.warning(f"{final.name}: unavailable. {final.note}")
        else:
            st.metric(final.name, f"{final.value:.8g} {final.unit}")
            st.caption(final.uncertainty_note)
    if workflow.scalar_steps:
        st.subheader("Final-result substitutions")
        st.dataframe(
            pd.DataFrame(
                {
                    "Result": [step.name for step in workflow.scalar_steps],
                    "Expression": [step.expression for step in workflow.scalar_steps],
                    "Substitutions": [", ".join(f"{name}={value:.8g}" for name, value in step.substitutions) for step in workflow.scalar_steps],
                    "Value": [step.result for step in workflow.scalar_steps],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    regression_figure = None
    residual_figure = None
    for spec in workflow.plot_specs:
        fit = workflow.regressions.get(spec.regression_id) if spec.regression_id else None
        if fit is not None and not spec.residual:
            figure = build_regression_figure(fit, spec.x_label, spec.y_label, spec.x_unit, spec.y_unit)
            if regression_figure is None:
                regression_figure = figure
        elif fit is not None and spec.residual:
            figure = build_residual_figure(fit, spec.x_label, spec.y_unit, spec.x_unit)
            if residual_figure is None:
                residual_figure = figure
        else:
            figure = _configuration_scatter(workflow, spec)
        st.plotly_chart(figure, use_container_width=True)

    fit = next(iter(workflow.regressions.values()), None)
    if configuration.regression is not None:
        report_x = configuration.regression.x
        report_y = configuration.regression.y
        report_x_unit = configuration.regression.x_unit
        report_y_unit = configuration.regression.y_unit
    else:
        report_x = configuration.graphs[0].x if configuration.graphs else observations.columns[0]
        report_y = configuration.graphs[0].y if configuration.graphs else observations.columns[min(1, len(observations.columns) - 1)]
        report_x_unit = report_y_unit = ""
    report = generate_html_report(
        title=configuration.title,
        observations=workflow.normalized_observations,
        x_column=report_x,
        y_column=report_y,
        x_unit=report_x_unit,
        y_unit=report_y_unit,
        validation=_configuration_validation(workflow),
        result=fit,
        regression_figure=regression_figure,
        residual_figure=residual_figure,
        metadata=metadata,
        original_observations=workflow.original_observations,
        configuration_result=workflow,
    )
    st.download_button("Download configured HTML report", report, "labguard_configured_report.html", "text/html")
    pdf_report = generate_pdf_report(
        title=configuration.title,
        observations=workflow.normalized_observations,
        x_column=report_x,
        y_column=report_y,
        x_unit=report_x_unit,
        y_unit=report_y_unit,
        validation=_configuration_validation(workflow),
        result=fit,
        original_observations=workflow.original_observations,
        configuration_result=workflow,
        metadata=metadata,
    )
    st.download_button("Download configured PDF report", pdf_report, "labguard_configured_report.pdf", "application/pdf")


st.set_page_config(page_title="LabGuard", page_icon="🧪", layout="wide")
st.title("LabGuard")
st.caption("Engineering laboratory data auditor — validate observations, fit a line, and export a report.")

mode = st.selectbox("Experiment mode", MODES, key="labguard_mode")

with st.sidebar:
    st.header("Experiment metadata")
    default_titles = {
        "Generic Regression": "Engineering laboratory regression",
        "Hooke's Law": "Hooke's law — spring calibration",
        "Ohm's Law": "Ohm's law — resistance measurement",
        "Simple Pendulum": "Simple pendulum — gravitational acceleration",
        CONFIGURATION_MODE: "Configured engineering experiment",
        CUSTOM_BUILDER_MODE: "Custom engineering experiment",
        LIBRARY_MODE: "My saved experiments",
    }
    title = st.text_input("Experiment title", default_titles[mode])
    aim = st.text_area("Aim")
    apparatus = st.text_area("Apparatus")
    methodology = st.text_area("Methodology")
    st.subheader("Student details (optional)")
    student_name = st.text_input("Student name")
    student_id = st.text_input("Student ID")
    course = st.text_input("Course")
    experiment_date = st.text_input("Date")
    metadata = ExperimentMetadata(
        title=title,
        aim=aim,
        apparatus=apparatus,
        methodology=methodology,
        student_name=student_name,
        student_id=student_id,
        course=course,
        date=experiment_date,
    )

if mode == CONFIGURATION_MODE:
    _render_configuration_mode()
    st.stop()
if mode == CUSTOM_BUILDER_MODE:
    render_custom_builder(_read_upload, metadata=metadata)
    st.stop()
if mode == LIBRARY_MODE:
    render_experiment_library()
    st.stop()

if mode == "Generic Regression":
    with st.sidebar:
        st.header("Variable units")
        generic_x_unit = st.text_input("X unit", "")
        generic_y_unit = st.text_input("Y unit", "")
    current_unit = voltage_unit = length_unit = ""
elif mode == "Ohm's Law":
    with st.sidebar:
        st.header("Electrical units")
        current_unit = st.selectbox("Current input unit", ["A", "mA"])
        voltage_unit = st.selectbox("Voltage input unit", ["V", "mV"])
    generic_x_unit = current_unit
    generic_y_unit = voltage_unit
    length_unit = ""
elif mode == "Simple Pendulum":
    with st.sidebar:
        st.header("Pendulum units")
        length_unit = st.selectbox("Length input unit", ["m", "cm"])
    generic_x_unit = length_unit
    generic_y_unit = "s"
    current_unit = voltage_unit = ""
else:
    generic_x_unit = ""
    generic_y_unit = "N"
    current_unit = voltage_unit = length_unit = ""

source_options = ["Upload CSV or Excel", "Manual entry"]
if mode in SAMPLE_PATHS:
    source_options.append("Experiment sample")
source = st.radio("Observation source", source_options, horizontal=True)
frame = None
load_error = None

try:
    if source == "Upload CSV or Excel":
        uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xls", "xlsx"])
        if uploaded_file is not None:
            frame = _read_upload(uploaded_file)
    elif source == "Manual entry":
        frame = st.data_editor(
            _manual_frame(mode),
            num_rows="dynamic",
            use_container_width=True,
            key=f"manual_observations_{mode}",
        )
    else:
        frame = pd.read_csv(SAMPLE_PATHS[mode])
except (OSError, ValueError, ImportError) as exc:
    load_error = str(exc)

if load_error:
    st.error(load_error)
elif frame is None:
    st.info("Upload a file to begin, or choose manual entry/sample data.")
elif frame.shape[1] < 2:
    st.error("The observation table needs at least two columns.")
else:
    frame = frame.reset_index(drop=True)
    original_frame = frame.copy(deep=True)
    st.subheader("Calculated columns")
    st.caption('Use col("Column name") for references. Rows can be added or removed in the editor; formulas are evaluated in dependency order.')
    formula_editor = st.data_editor(
        pd.DataFrame({"Name": pd.Series(dtype="string"), "Formula": pd.Series(dtype="string"), "Unit": pd.Series(dtype="string")}),
        num_rows="dynamic",
        use_container_width=True,
        key="calculated_columns",
    )
    formula_definitions = _formula_definitions(formula_editor)
    formula_evaluation = evaluate_formulas(drop_unused_rows(original_frame), formula_definitions)
    if formula_evaluation.issues:
        st.error("Some calculated columns are invalid. They remain visible for review and cannot be used safely in regression.")
        st.dataframe(_formula_issue_table(formula_evaluation), use_container_width=True, hide_index=True)
    if formula_evaluation.provenance:
        selected_formula = st.selectbox(
            "Inspect calculation",
            [item.name for item in formula_evaluation.provenance],
            key="formula_inspection_name",
        )
        selected_provenance = next(item for item in formula_evaluation.provenance if item.name == selected_formula)
        if selected_provenance.steps:
            selected_step = st.selectbox(
                "Observation row",
                [step.row for step in selected_provenance.steps],
                key="formula_inspection_row",
            )
            step = next(step for step in selected_provenance.steps if step.row == selected_step)
            substitutions = ", ".join(f'{name}={value:.8g}' for name, value in step.inputs) or "no numeric inputs"
            st.code(
                f"{selected_provenance.expression}\nSubstitution: {substitutions}\nResult: "
                + ("Unavailable" if step.result is None else f"{step.result:.8g}")
            )
    frame = formula_evaluation.data
    st.subheader("Observations")
    st.dataframe(frame, use_container_width=True, hide_index=False)
    columns = list(frame.columns)

    oscillations_column = ""
    if mode == "Hooke's Law":
        extension_column = st.selectbox("Extension column", columns, index=0)
        force_column = st.selectbox("Force column", columns, index=min(1, len(columns) - 1))
        extension_unit = st.selectbox("Extension input unit", ["m", "cm", "mm"], index=2)
        x_column, y_column = extension_column, force_column
    elif mode == "Ohm's Law":
        current_column = st.selectbox("Current column", columns, index=0)
        voltage_column = st.selectbox("Voltage column", columns, index=min(1, len(columns) - 1))
        x_column, y_column = current_column, voltage_column
        extension_unit = ""
    elif mode == "Simple Pendulum":
        length_column = st.selectbox("Pendulum length column", columns, index=0)
        time_column = st.selectbox("Measured time column", columns, index=min(1, len(columns) - 1))
        oscillations_column = st.selectbox("Complete oscillations column", columns, index=min(2, len(columns) - 1))
        x_column, y_column = length_column, time_column
        extension_unit = ""
    else:
        x_column = st.selectbox("Independent variable (X)", columns, index=0)
        y_column = st.selectbox("Dependent variable (Y)", columns, index=min(1, len(columns) - 1))
        extension_unit = ""

    st.subheader("Measurement uncertainty (optional)")
    st.caption("Resolution means rounding to the nearest instrument increment. Leave a resolution unspecified when the instrument details are unavailable.")
    x_spec_unit = extension_unit if mode == "Hooke's Law" else generic_x_unit or "data units"
    y_spec_unit = "N" if mode == "Hooke's Law" else ("s" if mode == "Simple Pendulum" else generic_y_unit or "data units")
    x_quantity = "Extension" if mode == "Hooke's Law" else ("Current" if mode == "Ohm's Law" else "Length" if mode == "Simple Pendulum" else x_column)
    y_quantity = "Force" if mode == "Hooke's Law" else ("Voltage" if mode == "Ohm's Law" else "Time" if mode == "Simple Pendulum" else y_column)
    uncertainty_columns = st.columns(2)
    with uncertainty_columns[0]:
        specify_x = st.checkbox(f"Specify {x_quantity} resolution ({x_spec_unit})", key=f"specify_x_{mode}")
        x_resolution = (
            st.number_input(
                f"{x_quantity} resolution ({x_spec_unit})",
                min_value=0.0,
                value=0.0,
                step=0.001,
                format="%.8g",
                key=f"x_resolution_{mode}",
            )
            if specify_x
            else None
        )
    with uncertainty_columns[1]:
        specify_y = st.checkbox(f"Specify {y_quantity} resolution ({y_spec_unit})", key=f"specify_y_{mode}")
        y_resolution = (
            st.number_input(
                f"{y_quantity} resolution ({y_spec_unit})",
                min_value=0.0,
                value=0.0,
                step=0.001,
                format="%.8g",
                key=f"y_resolution_{mode}",
            )
            if specify_y
            else None
        )
    resolution_error = None
    try:
        x_measurement = MeasurementSpec.from_resolution(x_quantity, x_spec_unit, x_resolution)
        y_measurement = MeasurementSpec.from_resolution(y_quantity, y_spec_unit, y_resolution)
    except ValueError as exc:
        x_measurement = MeasurementSpec.from_resolution(x_quantity, x_spec_unit, None)
        y_measurement = MeasurementSpec.from_resolution(y_quantity, y_spec_unit, None)
        resolution_error = str(exc)
    if resolution_error:
        st.error(resolution_error)

    if resolution_error:
        validation = validate_observations(frame, x_column, y_column)
        analysis = None
        analysis_error = resolution_error
    else:
        try:
            validation, analysis = _run_analysis(
                mode,
                frame,
                x_column=x_column,
                y_column=y_column,
                x_unit=generic_x_unit,
                y_unit=generic_y_unit,
                extension_unit=extension_unit,
                current_unit=current_unit,
                voltage_unit=voltage_unit,
                length_unit=length_unit,
                oscillations_column=oscillations_column,
                x_measurement=x_measurement,
                y_measurement=y_measurement,
            )
            analysis_error = None
        except ValueError as exc:
            validation = validate_observations(frame, x_column, y_column)
            validation.issues.append(ValidationIssue("experiment", str(exc), columns=(x_column, y_column)))
            analysis = None
            analysis_error = str(exc)

    if analysis_error:
        st.error(analysis_error)

    st.subheader("Validation")
    if validation.is_valid:
        st.success(f"{len(validation.numeric_data)} observations are ready for regression.")
    else:
        st.error("Regression is blocked until every validation issue is resolved.")
        st.dataframe(_issue_table(validation), use_container_width=True, hide_index=True)
        st.caption("Rows are one-based and refer to the observation table above. No invalid rows were silently removed.")

    regression_figure = None
    residual_figure = None
    if analysis is not None:
        result = analysis.result
        regression_figure = build_regression_figure(
            result,
            analysis.x_name,
            analysis.y_name,
            analysis.x_unit,
            analysis.y_unit,
        )
        residual_figure = build_residual_figure(result, analysis.x_name, analysis.y_unit, analysis.x_unit)

        st.subheader("Regression results")
        metric_columns = st.columns(4)
        metric_columns[0].metric(analysis.slope_name, f"{result.slope:.6g} {analysis.slope_unit}")
        metric_columns[1].metric(analysis.intercept_name, f"{result.intercept:.6g} {analysis.intercept_unit}")
        metric_columns[2].metric("R²", f"{result.r_squared:.6g}")
        metric_columns[3].metric("RMSE", f"{result.rmse:.6g}")
        if mode == "Hooke's Law":
            st.latex(r"F = kx + c")
            st.caption(analysis.explanation)
        elif mode == "Ohm's Law":
            st.latex(r"V = RI + c")
            st.caption(analysis.explanation)
        elif mode == "Simple Pendulum":
            st.latex(r"T^2 = \frac{4\pi^2}{g}L + c")
            st.caption(analysis.explanation)
        else:
            st.latex(r"y = mx + c,\quad m = \frac{\sum (x - \bar{x})(y - \bar{y})}{\sum (x - \bar{x})^2},\quad c = \bar{y} - m\bar{x}")
        dependent_symbol = "F" if mode == "Hooke's Law" else "V" if mode == "Ohm's Law" else "T²" if mode == "Simple Pendulum" else "y"
        st.latex(f"{dependent_symbol} = {result.slope:.6g}x + {result.intercept:.6g}")
        if analysis.calculation_table is not None:
            st.subheader("Experiment calculations")
            st.dataframe(analysis.calculation_table, use_container_width=True, hide_index=True)
        if analysis.final_results:
            st.subheader("Experiment result")
            for final_result in analysis.final_results:
                if final_result.value is None:
                    st.warning(f"{final_result.name}: unavailable. {final_result.note}")
                else:
                    uncertainty_text = ""
                    if final_result.uncertainty is not None:
                        uncertainty_text = f" ± {final_result.uncertainty:.6g}"
                    st.metric(final_result.name, f"{final_result.value:.6g}{uncertainty_text} {final_result.unit}")
                    if final_result.note:
                        st.caption(final_result.note)
        st.dataframe(
            pd.DataFrame(
                {
                    "Intermediate calculation": ["x̄", "ȳ", "Sxx", "Sxy", "SSE"],
                    "Value": [
                        result.x_mean,
                        result.y_mean,
                        result.sum_squared_x_deviation,
                        result.sum_cross_deviation,
                        result.sse,
                    ],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.subheader("Statistical uncertainty")
        st.caption(analysis.result.uncertainty.note)
        st.dataframe(_uncertainty_table(analysis), use_container_width=True, hide_index=True)
        st.info("The preceding values are regression-derived. Instrument resolution is reported separately and is not combined with regression uncertainty.")
        st.subheader("Measurement uncertainty")
        instrument_rows = []
        for measurement in (analysis.x_measurement, analysis.y_measurement):
            instrument_rows.append(
                {
                    "Quantity": measurement.quantity,
                    "Unit": measurement.unit,
                    "Resolution": measurement.resolution if measurement.is_specified else "Unspecified",
                    "Standard uncertainty": measurement.standard_uncertainty if measurement.is_specified else "Unspecified",
                }
            )
        st.dataframe(pd.DataFrame(instrument_rows), use_container_width=True, hide_index=True)
        st.caption("Assumption: independent uniform rounding error over ±resolution/2, so u = resolution / √12. These are not instrument calibration uncertainties.")
        if analysis.instrument_uncertainty_note:
            st.info(analysis.instrument_uncertainty_note)
        st.dataframe(
            pd.DataFrame(
                {"x": result.x, "y": result.y, "Predicted y": result.predicted, "Residual": result.residuals}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.plotly_chart(regression_figure, use_container_width=True)
        st.plotly_chart(residual_figure, use_container_width=True)
    else:
        result = None

    report = generate_html_report(
        title=title,
        observations=frame,
        x_column=x_column,
        y_column=y_column,
        x_unit=generic_x_unit,
        y_unit=generic_y_unit,
        validation=validation,
        result=result,
        regression_figure=regression_figure,
        residual_figure=residual_figure,
        metadata=metadata,
        analysis=analysis,
        original_observations=original_frame,
        formula_evaluation=formula_evaluation,
    )
    st.download_button(
        "Download HTML report",
        data=report,
        file_name="labguard_report.html",
        mime="text/html",
    )
    pdf_report = generate_pdf_report(
        title=title,
        observations=frame,
        x_column=x_column,
        y_column=y_column,
        x_unit=generic_x_unit,
        y_unit=generic_y_unit,
        validation=validation,
        result=result,
        metadata=metadata,
        analysis=analysis,
        original_observations=original_frame,
    )
    st.download_button(
        "Download PDF report",
        data=pdf_report,
        file_name="labguard_report.pdf",
        mime="application/pdf",
    )
