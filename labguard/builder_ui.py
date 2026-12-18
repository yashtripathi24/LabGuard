"""Streamlit presentation layer for the visual custom experiment builder."""

from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st

from .builder import BuilderInput, BuilderState, build_configuration, configuration_fingerprint, default_builder_state
from .configuration import ConfigurationError, ExperimentConfiguration
from .executor import ExperimentResult, WorkflowExecutor
from .formula_engine import FormulaDefinition, evaluate_formulas
from .metadata import ExperimentMetadata
from .plotting import build_regression_figure, build_residual_figure
from .pdf_report import generate_pdf_report
from .report import generate_html_report
from .storage import ExperimentLibrary, StorageError, MAX_OBSERVATION_BYTES
from .validation import ValidationIssue, ValidationResult, drop_unused_rows


STATE_KEY = "labguard_builder_state"
DATA_KEY = "labguard_builder_observations"
RESULT_KEY = "labguard_builder_result"
FINGERPRINT_KEY = "labguard_builder_result_fingerprint"
LIBRARY_ID_KEY = "labguard_builder_library_id"
SAVED_FINGERPRINT_KEY = "labguard_builder_saved_fingerprint"
_WIDGET_PREFIX = "builder_"


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value)) or not str(value).strip()


def blank_observation_frame(*columns: str, rows: int = 4) -> pd.DataFrame:
    """Create an editable observation table without fabricated measurements."""

    return pd.DataFrame({column: pd.Series([None] * rows, dtype="float64") for column in columns})


def _state() -> BuilderState:
    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = default_builder_state()
    return st.session_state[STATE_KEY]


def clear_builder_widgets() -> None:
    """Clear widget keys whose values belong to the previous builder draft."""

    for key in list(st.session_state):
        if key.startswith(_WIDGET_PREFIX) and key not in {"builder_reset"}:
            del st.session_state[key]


def _text(state: BuilderState, attribute: str, label: str, *, area: bool = False) -> str:
    key = f"{_WIDGET_PREFIX}{attribute}"
    if key not in st.session_state:
        st.session_state[key] = getattr(state, attribute)
    value = (st.text_area if area else st.text_input)(label, key=key)
    setattr(state, attribute, value)
    return value


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _input_table(state: BuilderState) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Identifier": item.identifier,
                "Column": item.column,
                "Unit": item.unit,
                "Required": item.required,
                "Conversion factor": item.conversion_factor,
                "Conversion offset": item.conversion_offset,
                "Validation rules": ",".join(item.validation),
            }
            for item in state.inputs
        ],
        columns=["Identifier", "Column", "Unit", "Required", "Conversion factor", "Conversion offset", "Validation rules"],
    )


def _read_input_table(table: pd.DataFrame) -> list[BuilderInput]:
    output = []
    for _, row in table.iterrows():
        if all(_blank(row.get(column)) for column in ("Identifier", "Column", "Unit")):
            continue
        rules = tuple(rule.strip() for rule in str(row.get("Validation rules", "finite")).split(",") if rule.strip())
        output.append(
            BuilderInput(
                identifier="" if _blank(row.get("Identifier")) else str(row.get("Identifier")).strip(),
                column="" if _blank(row.get("Column")) else str(row.get("Column")).strip(),
                unit="" if _blank(row.get("Unit")) else str(row.get("Unit")).strip(),
                required=bool(row.get("Required", True)),
                conversion_factor=float(row.get("Conversion factor", 1.0)),
                conversion_offset=float(row.get("Conversion offset", 0.0)),
                validation=rules or ("finite",),
            )
        )
    return output


def _formula_table(state: BuilderState) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Name": item.name, "Formula": item.expression, "Unit": item.unit} for item in state.derived_columns],
        columns=["Name", "Formula", "Unit"],
    )


def _read_formula_table(table: pd.DataFrame) -> list[FormulaDefinition]:
    output = []
    for _, row in table.iterrows():
        if all(_blank(row.get(column)) for column in ("Name", "Formula", "Unit")):
            continue
        output.append(
            FormulaDefinition(
                name="" if _blank(row.get("Name")) else str(row.get("Name")).strip(),
                expression="" if _blank(row.get("Formula")) else str(row.get("Formula")).strip(),
                unit="" if _blank(row.get("Unit")) else str(row.get("Unit")).strip(),
            )
        )
    return output


def _final_table(state: BuilderState) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Name": item.name, "Expression": item.expression, "Unit": item.unit, "Description": item.description}
            for item in state.final_results
        ],
        columns=["Name", "Expression", "Unit", "Description"],
    )


def _read_final_table(table: pd.DataFrame):
    from .configuration import FinalResultDefinition

    output = []
    for _, row in table.iterrows():
        if all(_blank(row.get(column)) for column in ("Name", "Expression", "Unit", "Description")):
            continue
        output.append(
            FinalResultDefinition(
                name="" if _blank(row.get("Name")) else str(row.get("Name")).strip(),
                expression="" if _blank(row.get("Expression")) else str(row.get("Expression")).strip(),
                unit="" if _blank(row.get("Unit")) else str(row.get("Unit")).strip(),
                description="" if _blank(row.get("Description")) else str(row.get("Description")).strip(),
            )
        )
    return output


def _constant_table(state: BuilderState) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Name": name, "Value": value} for name, value in state.constants.items()],
        columns=["Name", "Value"],
    )


def _read_constant_table(table: pd.DataFrame) -> dict[str, float]:
    output = {}
    for _, row in table.iterrows():
        if _blank(row.get("Name")) and _blank(row.get("Value")):
            continue
        output[str(row.get("Name")).strip()] = float(row.get("Value"))
    return output


def _preview_frame(state: BuilderState, observations: pd.DataFrame) -> tuple[pd.DataFrame, object]:
    normalized = observations.copy(deep=True)
    for item in state.inputs:
        if item.column in observations.columns:
            numeric = pd.to_numeric(observations[item.column], errors="coerce")
            normalized[item.identifier] = numeric * item.conversion_factor + item.conversion_offset
        else:
            normalized[item.identifier] = np.nan
    evaluation = evaluate_formulas(drop_unused_rows(normalized), state.derived_columns)
    return evaluation.data, evaluation


def _validation(result: ExperimentResult) -> ValidationResult:
    return ValidationResult(
        result.normalized_observations.copy(deep=True),
        [ValidationIssue(item.kind, item.message, item.rows, item.columns) for item in result.errors],
    )


def _issue_table(result: ExperimentResult) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Type": [item.kind for item in result.errors],
            "Message": [item.message for item in result.errors],
            "Rows": [", ".join(map(str, item.rows)) or "-" for item in result.errors],
        }
    )


def _render_result(result: ExperimentResult) -> tuple[object | None, object | None]:
    if result.errors:
        st.error("The experiment has validation errors; affected calculations are unavailable.")
        st.dataframe(_issue_table(result), use_container_width=True, hide_index=True)
    else:
        st.success("Experiment executed successfully.")
    st.subheader("Original observations")
    st.dataframe(result.original_observations, use_container_width=True, hide_index=True)
    st.subheader("Normalized observations")
    st.dataframe(result.normalized_observations, use_container_width=True, hide_index=True)
    if not result.derived_observations.empty:
        st.subheader("Derived calculations")
        st.dataframe(result.derived_observations, use_container_width=True, hide_index=True)
    for final in result.final_results:
        if final.value is None:
            st.warning(f"{final.name}: unavailable. {final.note}")
        else:
            st.metric(final.name, f"{final.value:.8g} {final.unit}")
            st.caption(final.uncertainty_note)
    if result.regressions:
        st.subheader("Regression results")
        for fit_id, fit in result.regressions.items():
            st.write(f"**{fit_id}**: slope={fit.slope:.8g}, intercept={fit.intercept:.8g}, R²={fit.r_squared:.8g}, RMSE={fit.rmse:.8g}")
    if result.formula_evaluation is not None and result.formula_evaluation.provenance:
        st.subheader("Calculation provenance")
        st.dataframe(
            pd.DataFrame(
                {
                    "Formula": [item.name for item in result.formula_evaluation.provenance],
                    "Expression": [item.expression for item in result.formula_evaluation.provenance],
                    "Dependencies": [", ".join(item.dependencies) for item in result.formula_evaluation.provenance],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    regression_figure = None
    residual_figure = None
    for spec in result.plot_specs:
        fit = result.regressions.get(spec.regression_id) if spec.regression_id else None
        if fit is not None and spec.residual:
            figure = build_residual_figure(fit, spec.x_label, spec.y_unit, spec.x_unit)
            if residual_figure is None:
                residual_figure = figure
        elif fit is not None:
            figure = build_regression_figure(fit, spec.x_label, spec.y_label, spec.x_unit, spec.y_unit)
            if regression_figure is None:
                regression_figure = figure
        else:
            import plotly.graph_objects as go

            figure = go.Figure()
            figure.add_scatter(x=result.normalized_observations[spec.x], y=result.normalized_observations[spec.y], mode="markers", name="Observations")
            figure.update_layout(title=spec.id, xaxis_title=spec.x_label, yaxis_title=spec.y_label, template="plotly_white")
        st.plotly_chart(figure, use_container_width=True)
    return regression_figure, residual_figure


def render_custom_builder(
    read_upload: Callable[[object], pd.DataFrame],
    *,
    metadata: ExperimentMetadata | None = None,
) -> None:
    """Render the six-step builder and keep all editable values in session state."""

    st.header("Custom Experiment Builder")
    st.caption("Build a validated configuration visually. The final run uses the same universal executor as uploaded JSON workflows.")
    if st.button("Reset builder", key="builder_reset"):
        st.session_state[STATE_KEY] = default_builder_state()
        st.session_state.pop(DATA_KEY, None)
        st.session_state.pop("builder_upload_signature", None)
        st.session_state.pop(RESULT_KEY, None)
        st.session_state.pop(FINGERPRINT_KEY, None)
        st.session_state.pop(LIBRARY_ID_KEY, None)
        st.session_state.pop(SAVED_FINGERPRINT_KEY, None)
        clear_builder_widgets()
        st.rerun()
    state = _state()
    if DATA_KEY not in st.session_state:
        st.session_state[DATA_KEY] = blank_observation_frame("X", "Y")

    tabs = st.tabs([
        "1. Experiment Details",
        "2. Observation Setup",
        "3. Mathematical Calculations",
        "4. Regression and Graphs",
        "5. Final Results",
        "6. Review, Execute, Report",
    ])
    with tabs[0]:
        _text(state, "experiment_id", "Experiment identifier")
        _text(state, "title", "Experiment title")
        _text(state, "aim", "Aim", area=True)
        _text(state, "theory", "Theoretical background", area=True)
        _text(state, "apparatus", "Apparatus", area=True)
        assumptions = st.text_area("Assumptions (one per line)", "\n".join(state.assumptions), key="builder_assumptions")
        limitations = st.text_area("Limitations (one per line)", "\n".join(state.limitations), key="builder_limitations")
        state.assumptions = _lines(assumptions)
        state.limitations = _lines(limitations)

    with tabs[1]:
        source = st.radio("Observation source", ["Manual entry", "Upload CSV or Excel"], horizontal=True, key="builder_observation_source")
        if source == "Upload CSV or Excel":
            uploaded = st.file_uploader("Observation file", type=["csv", "xls", "xlsx"], key="builder_observation_upload")
            if uploaded is not None:
                try:
                    if len(uploaded.getvalue()) > MAX_OBSERVATION_BYTES:
                        raise ValueError("Observation file exceeds the 10 MB size limit.")
                    upload_signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
                    if st.session_state.get("builder_upload_signature") != upload_signature:
                        st.session_state[DATA_KEY] = read_upload(uploaded).reset_index(drop=True)
                        st.session_state["builder_upload_signature"] = upload_signature
                        st.session_state.pop("builder_observation_editor", None)
                        st.session_state.pop(RESULT_KEY, None)
                except (OSError, ValueError, ImportError) as exc:
                    st.error(str(exc))
        observations = st.session_state[DATA_KEY]
        edited = st.data_editor(observations, num_rows="dynamic", use_container_width=True, key="builder_observation_editor")
        st.session_state[DATA_KEY] = edited.copy(deep=True)
        state = _state()
        if not state.inputs:
            state.inputs = [BuilderInput(identifier=f"x{i + 1}", column=column) for i, column in enumerate(edited.columns)]
        input_editor = st.data_editor(_input_table(state), num_rows="dynamic", use_container_width=True, key="builder_input_editor")
        try:
            state.inputs = _read_input_table(input_editor)
        except (TypeError, ValueError) as exc:
            st.error(f"Input setup error: {exc}")
        missing_columns = [item.column for item in state.inputs if item.column and item.column not in edited.columns]
        if missing_columns:
            st.warning(f"Mapped observation columns not found: {', '.join(missing_columns)}")
        st.caption("Validation rules: finite, positive, nonnegative, integer. Conversion is normalized = raw × factor + offset.")

    with tabs[2]:
        constants = st.data_editor(_constant_table(state), num_rows="dynamic", use_container_width=True, key="builder_constant_editor")
        try:
            state.constants = _read_constant_table(constants)
        except (TypeError, ValueError) as exc:
            st.error(f"Constant error: {exc}")
        st.markdown('Derived formulas use `col("column")`, `sqrt`, `abs`, `log`, `exp`, arithmetic, and `**`.')
        formulas = st.data_editor(_formula_table(state), num_rows="dynamic", use_container_width=True, key="builder_formula_editor")
        state.derived_columns = _read_formula_table(formulas)
        preview, evaluation = _preview_frame(state, st.session_state[DATA_KEY])
        if evaluation.issues:
            st.error("Calculation preview contains errors.")
            st.dataframe(pd.DataFrame({"Type": [item.kind for item in evaluation.issues], "Message": [item.message for item in evaluation.issues]}), use_container_width=True, hide_index=True)
        if state.derived_columns:
            st.dataframe(preview[list(preview.columns[-len(state.derived_columns):])], use_container_width=True, hide_index=True)

    with tabs[3]:
        available = [item.identifier for item in state.inputs] + [item.name for item in state.derived_columns]
        state.regression_enabled = st.checkbox("Enable one linear regression", value=state.regression_enabled, key="builder_regression_enabled")
        if state.regression_enabled:
            if available:
                state.regression_x = st.selectbox("Regression X", available, index=available.index(state.regression_x) if state.regression_x in available else 0, key="builder_regression_x")
                state.regression_y = st.selectbox("Regression Y", available, index=available.index(state.regression_y) if state.regression_y in available else min(1, len(available) - 1), key="builder_regression_y")
            state.regression_id = _text(state, "regression_id", "Regression identifier")
            state.regression_x_unit = _text(state, "regression_x_unit", "X unit")
            state.regression_y_unit = _text(state, "regression_y_unit", "Y unit")
            state.regression_x_label = _text(state, "regression_x_label", "X axis label")
            state.regression_y_label = _text(state, "regression_y_label", "Y axis label")
            state.slope_sign = st.selectbox("Expected slope sign", ["any", "positive", "negative"], index=["any", "positive", "negative"].index(state.slope_sign), key="builder_slope_sign")
        state.graph_enabled = st.checkbox("Add graph specification", value=state.graph_enabled, key="builder_graph_enabled")
        if state.graph_enabled and available:
            state.graph_x = st.selectbox("Graph X", available, index=available.index(state.graph_x) if state.graph_x in available else 0, key="builder_graph_x")
            state.graph_y = st.selectbox("Graph Y", available, index=available.index(state.graph_y) if state.graph_y in available else min(1, len(available) - 1), key="builder_graph_y")
            state.graph_id = _text(state, "graph_id", "Graph identifier")
            state.graph_title = _text(state, "graph_title", "Graph title")
            state.graph_x_label = _text(state, "graph_x_label", "Graph X label")
            state.graph_y_label = _text(state, "graph_y_label", "Graph Y label")

    with tabs[4]:
        st.markdown('Final expressions may use `pi`, `e`, constants, `sqrt`, `abs`, `log`, `exp`, and `fit("primary", "slope")` or other supported fit properties.')
        final_editor = st.data_editor(_final_table(state), num_rows="dynamic", use_container_width=True, key="builder_final_editor")
        try:
            state.final_results = _read_final_table(final_editor)
        except (TypeError, ValueError) as exc:
            st.error(f"Final-result error: {exc}")

    with tabs[5]:
        observations = st.session_state[DATA_KEY]
        try:
            configuration = build_configuration(state)
        except (ConfigurationError, TypeError, ValueError) as exc:
            configuration = None
            st.session_state.pop(RESULT_KEY, None)
            st.session_state.pop(FINGERPRINT_KEY, None)
            st.error(f"Configuration is incomplete or invalid: {exc}")
        if configuration is not None:
            st.success("Configuration is valid.")
            st.write(f"**{configuration.title}** — {len(configuration.inputs)} inputs, {len(configuration.derived_columns)} derived columns, {len(configuration.final_results)} final results")
            current_id = st.session_state.get(LIBRARY_ID_KEY)
            current_fingerprint = configuration_fingerprint(configuration, observations)
            saved_fingerprint = st.session_state.get(SAVED_FINGERPRINT_KEY)
            if current_id and saved_fingerprint == current_fingerprint:
                st.success(f"Saved experiment: {current_id} (no unsaved changes)")
            elif current_id:
                st.warning(f"Saved experiment: {current_id} — unsaved changes")
            else:
                st.info("This is a new unsaved experiment.")
            st.json(configuration.to_dict())
            st.download_button("Download generated JSON", configuration.to_json(), "custom_experiment.json", "application/json")
            fingerprint = current_fingerprint
            if st.session_state.get(FINGERPRINT_KEY) != fingerprint:
                st.session_state.pop(RESULT_KEY, None)
            library = ExperimentLibrary()
            if library.used_fallback:
                st.info(f"Home storage is unavailable; using local experiment storage at {library.root}.")
            save_columns = st.columns(3)
            include_observations = save_columns[0].checkbox("Save original observations", value=True, key="builder_save_observations")
            if save_columns[1].button("Save experiment", key="builder_save_experiment"):
                try:
                    saved = library.save(
                        configuration,
                        observations if include_observations else None,
                        storage_id=st.session_state.get(LIBRARY_ID_KEY),
                        display_name=configuration.title,
                    )
                    st.session_state[LIBRARY_ID_KEY] = saved.storage_id
                    st.session_state[SAVED_FINGERPRINT_KEY] = configuration_fingerprint(
                        configuration,
                        observations if include_observations else observations.iloc[0:0],
                    )
                    st.success("Experiment saved.")
                except StorageError as exc:
                    st.error(str(exc))
            if save_columns[2].button("Save as new copy", key="builder_save_copy"):
                try:
                    saved = library.save(configuration, observations if include_observations else None, display_name=f"Copy of {configuration.title}")
                    st.session_state[LIBRARY_ID_KEY] = saved.storage_id
                    st.session_state[SAVED_FINGERPRINT_KEY] = configuration_fingerprint(
                        configuration,
                        observations if include_observations else observations.iloc[0:0],
                    )
                    st.success("New experiment copy saved.")
                except StorageError as exc:
                    st.error(str(exc))
            if st.button("Run Experiment", type="primary", key="builder_run"):
                st.session_state[RESULT_KEY] = WorkflowExecutor().execute(configuration, observations)
                st.session_state[FINGERPRINT_KEY] = fingerprint
            result = st.session_state.get(RESULT_KEY)
            if result is not None and st.session_state.get(FINGERPRINT_KEY) == fingerprint:
                regression_figure, residual_figure = _render_result(result)
                report = generate_html_report(
                    title=configuration.title,
                    observations=result.normalized_observations,
                    x_column=configuration.regression.x if configuration.regression else (configuration.graphs[0].x if configuration.graphs else observations.columns[0]),
                    y_column=configuration.regression.y if configuration.regression else (configuration.graphs[0].y if configuration.graphs else observations.columns[min(1, len(observations.columns) - 1)]),
                    x_unit=configuration.regression.x_unit if configuration.regression else "",
                    y_unit=configuration.regression.y_unit if configuration.regression else "",
                    validation=_validation(result),
                    result=result.regression,
                    regression_figure=regression_figure,
                    residual_figure=residual_figure,
                    original_observations=result.original_observations,
                    configuration_result=result,
                    metadata=metadata,
                )
                st.download_button("Download HTML report", report, "custom_experiment_report.html", "text/html", key="builder_report")
                pdf_report = generate_pdf_report(
                    title=configuration.title,
                    observations=result.normalized_observations,
                    x_column=configuration.regression.x if configuration.regression else (configuration.graphs[0].x if configuration.graphs else observations.columns[0]),
                    y_column=configuration.regression.y if configuration.regression else (configuration.graphs[0].y if configuration.graphs else observations.columns[min(1, len(observations.columns) - 1)]),
                    x_unit=configuration.regression.x_unit if configuration.regression else "",
                    y_unit=configuration.regression.y_unit if configuration.regression else "",
                    validation=_validation(result),
                    result=result.regression,
                    original_observations=result.original_observations,
                    configuration_result=result,
                    metadata=metadata,
                )
                st.download_button("Download PDF report", pdf_report, "custom_experiment_report.pdf", "application/pdf", key="builder_pdf_report")
