"""Local, versioned persistence for LabGuard experiments.

Storage deliberately knows nothing about Streamlit or numerical execution.  A
saved item contains a validated configuration and, optionally, the original
observation table.  Derived columns and results are never persisted as an
authoritative cache.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .configuration import ConfigurationError, ExperimentConfiguration


STORAGE_FORMAT_VERSION = "1.0"
MAX_RECORD_BYTES = 10 * 1024 * 1024
MAX_OBSERVATION_BYTES = 10 * 1024 * 1024
_STORAGE_ID = re.compile(r"^[0-9a-f]{32}$")
_UNSET = object()


class StorageError(ValueError):
    """Base class for local experiment-storage errors."""


class ExperimentNotFoundError(StorageError):
    """Raised when a storage identifier does not exist."""


class CorruptExperimentError(StorageError):
    """Raised when a saved JSON envelope cannot be trusted."""


class UnsupportedStorageVersionError(StorageError):
    """Raised for an envelope format this version of LabGuard cannot read."""


@dataclass(frozen=True)
class SavedExperiment:
    storage_id: str
    display_name: str
    configuration: ExperimentConfiguration
    observations: pd.DataFrame | None
    created_at: str
    updated_at: str

    @property
    def id(self) -> str:
        """Short alias useful to UI callers."""

        return self.storage_id

    @property
    def has_observations(self) -> bool:
        return self.observations is not None


@dataclass(frozen=True)
class ExperimentSummary:
    storage_id: str
    display_name: str
    title: str
    description: str
    schema_version: str
    created_at: str
    updated_at: str
    has_observations: bool

    @property
    def id(self) -> str:
        return self.storage_id


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ExperimentLibrary:
    """Filesystem-backed library for one local user.

    The default directory is ``~/.labguard/experiments``.  Tests and local
    deployments can inject another directory without changing application code.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        requested_root = Path(root).expanduser() if root is not None else Path.home() / ".labguard" / "experiments"
        self.used_fallback = False
        try:
            requested_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            if root is not None:
                raise StorageError(f"Could not create experiment library directory '{requested_root}'.") from exc
            # Local deployments can run with a restricted or unavailable home
            # directory. Keep the default usable without changing explicit
            # storage roots supplied by callers.
            requested_root = Path.cwd() / ".labguard" / "experiments"
            try:
                requested_root.mkdir(parents=True, exist_ok=True)
            except OSError as fallback_exc:
                raise StorageError("Could not create a writable local experiment library directory.") from fallback_exc
            self.used_fallback = True
        self.root = requested_root
        self._scan_errors: list[str] = []

    @property
    def scan_errors(self) -> tuple[str, ...]:
        return tuple(self._scan_errors)

    def _path(self, storage_id: str) -> Path:
        if not isinstance(storage_id, str) or not _STORAGE_ID.fullmatch(storage_id):
            raise StorageError("Experiment storage ID is invalid.")
        path = (self.root / f"{storage_id}.json").resolve()
        root = self.root.resolve()
        if path.parent != root:
            raise StorageError("Experiment path is outside the library directory.")
        return path

    @staticmethod
    def _observation_payload(observations: pd.DataFrame | None) -> dict[str, Any] | None:
        if observations is None:
            return None
        if not isinstance(observations, pd.DataFrame):
            raise StorageError("Observations must be a pandas DataFrame or None.")
        try:
            payload = json.loads(observations.to_json(orient="split", date_format="iso"))
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise StorageError(f"Observations cannot be serialized as JSON: {exc}.") from exc
        if len(encoded.encode("utf-8")) > MAX_OBSERVATION_BYTES:
            raise StorageError("Observation data exceeds the local storage size limit.")
        return payload

    @staticmethod
    def _observations(payload: Any) -> pd.DataFrame | None:
        if payload is None:
            return None
        if not isinstance(payload, dict) or not isinstance(payload.get("columns"), list) or not isinstance(payload.get("data"), list):
            raise CorruptExperimentError("Saved observations have an invalid JSON shape.")
        try:
            return pd.DataFrame(payload["data"], columns=payload["columns"])
        except (TypeError, ValueError) as exc:
            raise CorruptExperimentError(f"Saved observations are invalid: {exc}.") from exc

    def _read_envelope(self, storage_id: str) -> dict[str, Any]:
        path = self._path(storage_id)
        if not path.is_file():
            raise ExperimentNotFoundError(f"Saved experiment '{storage_id}' was not found.")
        try:
            if path.stat().st_size > MAX_RECORD_BYTES:
                raise CorruptExperimentError("Saved experiment exceeds the storage size limit.")
            raw = json.loads(path.read_text(encoding="utf-8"))
        except CorruptExperimentError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise CorruptExperimentError(f"Saved experiment '{storage_id}' is unreadable: {exc}.") from exc
        if not isinstance(raw, dict):
            raise CorruptExperimentError("Saved experiment must be a JSON object.")
        if raw.get("storage_format_version") != STORAGE_FORMAT_VERSION:
            raise UnsupportedStorageVersionError(
                f"Unsupported storage format: {raw.get('storage_format_version')!r}. Expected {STORAGE_FORMAT_VERSION}."
            )
        if raw.get("storage_id") != storage_id:
            raise CorruptExperimentError("Saved experiment ID does not match its filename.")
        return raw

    @staticmethod
    def _validate_configuration(configuration: ExperimentConfiguration) -> None:
        try:
            ExperimentConfiguration.from_json(configuration.to_json())
        except (ConfigurationError, TypeError, ValueError) as exc:
            raise StorageError(f"Configuration is invalid and was not saved: {exc}") from exc

    def save(
        self,
        configuration: ExperimentConfiguration,
        observations: pd.DataFrame | None = None,
        *,
        storage_id: str | None = None,
        display_name: str | None = None,
    ) -> SavedExperiment:
        self._validate_configuration(configuration)
        identifier = storage_id or uuid.uuid4().hex
        path = self._path(identifier)
        existing: dict[str, Any] | None = None
        if path.exists():
            existing = self._read_envelope(identifier)
        now = _now()
        name = (display_name if display_name is not None else configuration.title).strip()
        if not name:
            raise StorageError("Display name cannot be empty.")
        envelope = {
            "storage_format_version": STORAGE_FORMAT_VERSION,
            "storage_id": identifier,
            "display_name": name,
            "schema_version": configuration.schema_version,
            "created_at": existing.get("created_at", now) if existing else now,
            "updated_at": now,
            "configuration": configuration.to_dict(),
            "observations": self._observation_payload(observations),
        }
        self._atomic_write(path, envelope)
        return SavedExperiment(identifier, name, configuration, observations.copy(deep=True) if observations is not None else None, envelope["created_at"], now)

    def load(self, storage_id: str) -> SavedExperiment:
        raw = self._read_envelope(storage_id)
        try:
            configuration = ExperimentConfiguration.from_dict(raw["configuration"])
            observations = self._observations(raw.get("observations"))
            display_name = raw["display_name"]
            created_at = raw["created_at"]
            updated_at = raw["updated_at"]
            if not all(isinstance(value, str) and value for value in (display_name, created_at, updated_at)):
                raise ValueError("metadata is incomplete")
        except (KeyError, TypeError, ValueError, ConfigurationError, CorruptExperimentError) as exc:
            if isinstance(exc, CorruptExperimentError):
                raise
            raise CorruptExperimentError(f"Saved experiment '{storage_id}' is invalid: {exc}.") from exc
        return SavedExperiment(storage_id, display_name, configuration, observations, created_at, updated_at)

    def update(
        self,
        saved: SavedExperiment | str,
        configuration: ExperimentConfiguration | None = None,
        observations: pd.DataFrame | None | object = _UNSET,
        *,
        display_name: str | None = None,
    ) -> SavedExperiment:
        """Update an item, accepting either a loaded item or its storage ID."""

        source = self.load(saved) if isinstance(saved, str) else saved
        next_configuration = configuration or source.configuration
        next_observations = source.observations if observations is _UNSET else observations
        if next_observations is not None and not isinstance(next_observations, pd.DataFrame):
            raise StorageError("Observations must be a pandas DataFrame or None.")
        return self.save(next_configuration, next_observations, storage_id=source.storage_id, display_name=display_name or source.display_name)

    def duplicate(self, storage_id: str, *, display_name: str | None = None) -> SavedExperiment:
        source = self.load(storage_id)
        name = display_name or f"Copy of {source.display_name}"
        return self.save(source.configuration, source.observations, display_name=name)

    def rename(self, storage_id: str, display_name: str) -> SavedExperiment:
        source = self.load(storage_id)
        return self.save(source.configuration, source.observations, storage_id=storage_id, display_name=display_name)

    def delete(self, storage_id: str) -> None:
        path = self._path(storage_id)
        if not path.is_file():
            raise ExperimentNotFoundError(f"Saved experiment '{storage_id}' was not found.")
        try:
            path.unlink()
        except OSError as exc:
            raise StorageError(f"Could not delete saved experiment '{storage_id}': {exc}.") from exc

    def list_experiments(self) -> list[ExperimentSummary]:
        self._scan_errors = []
        summaries: list[ExperimentSummary] = []
        for path in sorted(self.root.glob("*.json")):
            if not _STORAGE_ID.fullmatch(path.stem):
                self._scan_errors.append(f"Ignored unsupported library file: {path.name}")
                continue
            try:
                saved = self.load(path.stem)
            except StorageError as exc:
                self._scan_errors.append(f"{path.name}: {exc}")
                continue
            summaries.append(
                ExperimentSummary(
                    saved.storage_id,
                    saved.display_name,
                    saved.configuration.title,
                    saved.configuration.aim,
                    saved.configuration.schema_version,
                    saved.created_at,
                    saved.updated_at,
                    saved.has_observations,
                )
            )
        return sorted(summaries, key=lambda item: item.updated_at, reverse=True)

    def import_configuration(
        self,
        text: str,
        *,
        observations: pd.DataFrame | None = None,
        display_name: str | None = None,
    ) -> SavedExperiment:
        if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_RECORD_BYTES:
            raise StorageError("Imported configuration exceeds the size limit.")
        try:
            configuration = ExperimentConfiguration.from_json(text)
        except (ConfigurationError, UnicodeError) as exc:
            raise StorageError(f"Imported configuration is invalid: {exc}") from exc
        return self.save(configuration, observations, display_name=display_name)

    def export_configuration(self, storage_id: str) -> str:
        return self.load(storage_id).configuration.to_json()

    # Explicit aliases make the storage API readable at call sites.
    load_experiment = load
    save_experiment = save
    update_experiment = update
    duplicate_experiment = duplicate
    rename_experiment = rename
    delete_experiment = delete
    list_saved = list_experiments

    @staticmethod
    def _atomic_write(path: Path, envelope: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".labguard-", suffix=".tmp", delete=False) as handle:
                temporary = handle.name
                json.dump(envelope, handle, indent=2, ensure_ascii=False, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except (OSError, TypeError, ValueError) as exc:
            raise StorageError(f"Could not save experiment: {exc}.") from exc
        finally:
            if temporary is not None:
                try:
                    Path(temporary).unlink(missing_ok=True)
                except OSError:
                    pass


ExperimentStorage = ExperimentLibrary

