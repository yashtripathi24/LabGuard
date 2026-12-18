import json
import shutil
import uuid
from pathlib import Path

import pandas as pd
import pytest

from labguard.builder import BuilderInput, BuilderState, builder_state_from_configuration, build_configuration
from labguard.configuration import FinalResultDefinition
from labguard.formula_engine import FormulaDefinition
from labguard.executor import WorkflowExecutor
from labguard.report import generate_html_report
from labguard.validation import ValidationIssue, ValidationResult
from labguard.storage import (
    CorruptExperimentError,
    ExperimentLibrary,
    ExperimentNotFoundError,
    StorageError,
    UnsupportedStorageVersionError,
)


@pytest.fixture
def storage_root():
    path = Path.cwd() / f".labguard-storage-test-{uuid.uuid4().hex}"
    path.mkdir()
    yield path
    shutil.rmtree(path, ignore_errors=True)


def resistivity_builder_state() -> BuilderState:
    return BuilderState(
        experiment_id="wire_resistivity",
        title="Wire resistivity",
        inputs=[
            BuilderInput("length", "Length (m)", "m"),
            BuilderInput("voltage", "Voltage (V)", "V"),
            BuilderInput("current", "Current (A)", "A", validation=("finite", "positive")),
        ],
        constants={"area": 1e-6},
        derived_columns=[FormulaDefinition("resistance", 'col("voltage") / col("current")', "ohm")],
        regression_enabled=True,
        regression_x="length",
        regression_y="resistance",
        regression_x_unit="m",
        regression_y_unit="ohm",
        final_results=[FinalResultDefinition("Resistivity", 'fit("primary", "slope") * constant("area")', "ohm m")],
    )


def test_save_load_round_trip_preserves_configuration_and_observations(storage_root):
    library = ExperimentLibrary(storage_root)
    configuration = build_configuration(resistivity_builder_state())
    observations = pd.DataFrame({"Length (m)": [1.0, 2.0], "Voltage (V)": [0.2, 0.4], "Current (A)": [0.1, 0.1]})

    saved = library.save(configuration, observations, display_name="Wire experiment")
    loaded = library.load(saved.storage_id)

    assert saved.storage_id != configuration.experiment_id
    assert loaded.display_name == "Wire experiment"
    assert loaded.configuration.to_json() == configuration.to_json()
    pd.testing.assert_frame_equal(loaded.observations, observations)
    assert library.list_experiments()[0].storage_id == saved.storage_id


def test_configuration_only_and_crud_operations(storage_root):
    library = ExperimentLibrary(storage_root)
    configuration = build_configuration(resistivity_builder_state())
    saved = library.save(configuration)
    assert library.load(saved.storage_id).observations is None

    renamed = library.rename(saved.storage_id, "Renamed")
    assert renamed.display_name == "Renamed"
    duplicate = library.duplicate(saved.storage_id)
    assert duplicate.storage_id != saved.storage_id
    assert library.load(duplicate.storage_id).configuration.to_json() == configuration.to_json()
    library.delete(saved.storage_id)
    with pytest.raises(ExperimentNotFoundError):
        library.load(saved.storage_id)


def test_default_library_falls_back_when_home_storage_is_unavailable(storage_root, monkeypatch):
    blocked_home = storage_root / "home-blocker"
    blocked_home.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: blocked_home)
    monkeypatch.chdir(storage_root)

    library = ExperimentLibrary()

    assert library.used_fallback is True
    assert library.root == storage_root / ".labguard" / "experiments"


def test_corrupt_incompatible_and_traversal_files_are_rejected(storage_root):
    library = ExperimentLibrary(storage_root)
    with pytest.raises(StorageError):
        library.load("../outside")

    bad_id = "a" * 32
    (storage_root / f"{bad_id}.json").write_text("not json", encoding="utf-8")
    with pytest.raises(CorruptExperimentError):
        library.load(bad_id)
    (storage_root / f"{bad_id}.json").write_text(json.dumps({"storage_format_version": "9.0"}), encoding="utf-8")
    with pytest.raises(UnsupportedStorageVersionError):
        library.load(bad_id)


def test_phase_six_configuration_import_and_builder_restoration(storage_root):
    library = ExperimentLibrary(storage_root)
    original = build_configuration(resistivity_builder_state())
    imported = library.import_configuration(original.to_json())
    restored = builder_state_from_configuration(imported.configuration)
    rebuilt = build_configuration(restored)

    assert rebuilt.to_json() == original.to_json()
    assert imported.observations is None


def test_resistivity_save_reload_execute_and_report_round_trip(storage_root):
    library = ExperimentLibrary(storage_root)
    configuration = build_configuration(resistivity_builder_state())
    observations = pd.DataFrame(
        {
            "Length (m)": [0.5, 1.0, 1.5, 2.0],
            "Voltage (V)": [0.00085, 0.00170, 0.00255, 0.00340],
            "Current (A)": [0.1, 0.1, 0.1, 0.1],
        }
    )
    saved = library.save(configuration, observations)
    reloaded = ExperimentLibrary(storage_root).load(saved.storage_id)
    result = WorkflowExecutor().execute(reloaded.configuration, reloaded.observations)

    assert result.is_valid
    assert result.final_results[0].value == pytest.approx(1.7e-8)
    report = generate_html_report(
        title=reloaded.configuration.title,
        observations=result.normalized_observations,
        x_column="length",
        y_column="resistance",
        validation=ValidationResult(result.normalized_observations, []),
        result=result.regression,
        original_observations=result.original_observations,
        configuration_result=result,
    )
    assert "Wire resistivity" in report

