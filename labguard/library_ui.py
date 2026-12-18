"""Streamlit controls for the local saved-experiment library."""

from __future__ import annotations

import streamlit as st

from .builder import builder_state_from_configuration, build_configuration, configuration_fingerprint, default_builder_state
from .builder_ui import (
    DATA_KEY,
    FINGERPRINT_KEY,
    LIBRARY_ID_KEY,
    SAVED_FINGERPRINT_KEY,
    STATE_KEY,
    clear_builder_widgets,
    blank_observation_frame,
)
from .storage import ExperimentLibrary, StorageError, MAX_RECORD_BYTES


def _load_into_builder(saved) -> None:
    observations = saved.observations
    if observations is None:
        observations = blank_observation_frame("X", "Y")
    state = builder_state_from_configuration(saved.configuration)
    st.session_state[STATE_KEY] = state
    st.session_state[DATA_KEY] = observations.copy(deep=True)
    st.session_state[LIBRARY_ID_KEY] = saved.storage_id
    st.session_state[SAVED_FINGERPRINT_KEY] = configuration_fingerprint(saved.configuration, saved.observations if saved.observations is not None else observations.iloc[0:0])
    st.session_state.pop(FINGERPRINT_KEY, None)
    st.session_state.pop("labguard_builder_result", None)
    clear_builder_widgets()


def _start_new_builder() -> None:
    st.session_state[STATE_KEY] = default_builder_state()
    st.session_state[DATA_KEY] = blank_observation_frame("X", "Y")
    st.session_state.pop(LIBRARY_ID_KEY, None)
    st.session_state.pop(SAVED_FINGERPRINT_KEY, None)
    st.session_state.pop(FINGERPRINT_KEY, None)
    st.session_state.pop("labguard_builder_result", None)
    clear_builder_widgets()


def _builder_has_unsaved_changes() -> bool:
    state = st.session_state.get(STATE_KEY)
    observations = st.session_state.get(DATA_KEY)
    if state is None or observations is None:
        return False
    try:
        configuration = build_configuration(state)
    except (TypeError, ValueError):
        return True
    current = configuration_fingerprint(configuration, observations)
    saved = st.session_state.get(SAVED_FINGERPRINT_KEY)
    return st.session_state.get(LIBRARY_ID_KEY) is None or saved != current


def render_experiment_library() -> None:
    library = ExperimentLibrary()
    st.header("My Experiments")
    st.caption("Saved experiments are local JSON files for this single-user installation. Calculated results are recomputed when you run an experiment.")
    if library.used_fallback:
        st.warning(f"Home storage is unavailable; using local experiment storage at {library.root}.")
    if st.button("Create new custom experiment", type="primary", key="library_new"):
        _start_new_builder()
        st.session_state["labguard_mode"] = "Custom Experiment Builder"
        st.rerun()

    st.subheader("Import a configuration")
    imported = st.file_uploader("Phase 6/7 configuration JSON", type=["json"], key="library_import_json")
    if imported is not None and st.button("Import and open", key="library_import_button"):
        if len(imported.getvalue()) > MAX_RECORD_BYTES:
            st.error("The imported configuration exceeds the 10 MB size limit.")
        else:
            try:
                saved = library.import_configuration(imported.getvalue().decode("utf-8"))
                _load_into_builder(saved)
                st.session_state["labguard_mode"] = "Custom Experiment Builder"
                st.rerun()
            except (UnicodeDecodeError, StorageError) as exc:
                st.error(str(exc))

    summaries = library.list_experiments()
    for warning in library.scan_errors:
        st.warning(warning)
    if not summaries:
        st.info("No saved experiments yet.")
        return

    st.subheader(f"Saved experiments ({len(summaries)})")
    for summary in summaries:
        with st.expander(f"{summary.display_name} — updated {summary.updated_at}"):
            st.write(summary.description or "No aim supplied.")
            st.caption(f"Storage ID: {summary.storage_id} · Configuration {summary.schema_version} · " + ("observations saved" if summary.has_observations else "configuration only"))
            columns = st.columns(4)
            if columns[0].button("Open", key=f"library_open_{summary.storage_id}"):
                if _builder_has_unsaved_changes():
                    st.session_state["library_pending_load"] = summary.storage_id
                else:
                    try:
                        _load_into_builder(library.load(summary.storage_id))
                        st.session_state["labguard_mode"] = "Custom Experiment Builder"
                        st.rerun()
                    except StorageError as exc:
                        st.error(str(exc))
            if columns[1].button("Duplicate", key=f"library_duplicate_{summary.storage_id}"):
                try:
                    duplicate = library.duplicate(summary.storage_id)
                    st.success(f"Duplicated as {duplicate.display_name}.")
                except StorageError as exc:
                    st.error(str(exc))
            if columns[2].button("Delete", key=f"library_delete_{summary.storage_id}"):
                st.session_state[f"library_confirm_delete_{summary.storage_id}"] = True
            if columns[3].download_button(
                "Export JSON",
                data=library.export_configuration(summary.storage_id),
                file_name=f"{summary.display_name.replace(' ', '_')}.json",
                mime="application/json",
                key=f"library_export_{summary.storage_id}",
            ):
                pass
            if st.session_state.get("library_pending_load") == summary.storage_id:
                st.warning("The current builder draft has unsaved changes. Confirm before replacing it.")
                if st.checkbox("Discard current draft and open this experiment", key=f"library_discard_{summary.storage_id}") and st.button("Confirm open", key=f"library_confirm_open_{summary.storage_id}"):
                    try:
                        _load_into_builder(library.load(summary.storage_id))
                        st.session_state.pop("library_pending_load", None)
                        st.session_state["labguard_mode"] = "Custom Experiment Builder"
                        st.rerun()
                    except StorageError as exc:
                        st.error(str(exc))
            if st.session_state.get(f"library_confirm_delete_{summary.storage_id}"):
                st.warning("Deleting is permanent for this local file.")
                if st.checkbox("Confirm deletion", key=f"library_delete_confirm_{summary.storage_id}") and st.button("Delete permanently", key=f"library_delete_final_{summary.storage_id}"):
                    try:
                        library.delete(summary.storage_id)
                        st.session_state.pop(f"library_confirm_delete_{summary.storage_id}", None)
                        st.rerun()
                    except StorageError as exc:
                        st.error(str(exc))
            rename = st.text_input("Display name", summary.display_name, key=f"library_rename_{summary.storage_id}")
            if st.button("Save name", key=f"library_rename_button_{summary.storage_id}"):
                try:
                    library.rename(summary.storage_id, rename)
                    st.success("Name updated.")
                    st.rerun()
                except StorageError as exc:
                    st.error(str(exc))

