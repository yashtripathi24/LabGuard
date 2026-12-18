"""Validation for tabular laboratory observations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ValidationIssue:
    """A user-facing validation problem, using one-based data row numbers."""

    kind: str
    message: str
    rows: tuple[int, ...] = ()
    columns: tuple[str, ...] = ()


@dataclass
class ValidationResult:
    """Validation output, including rows that can be converted to numbers."""

    numeric_data: pd.DataFrame
    issues: list[ValidationIssue]

    @property
    def is_valid(self) -> bool:
        return not self.issues


def _missing_mask(series: pd.Series) -> pd.Series:
    """Treat nulls and whitespace-only text as missing."""

    return series.isna() | series.astype("string").str.strip().eq("")


def drop_unused_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return entered observations while treating entirely blank rows as unused."""

    data = frame.copy(deep=True)
    if data.empty:
        return data.reset_index(drop=True)
    blank_rows = pd.DataFrame({column: _missing_mask(data[column]) for column in data.columns}).all(axis=1)
    return data.loc[~blank_rows].reset_index(drop=True)


def validate_observations(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    *,
    minimum_observations: int = 2,
) -> ValidationResult:
    """Validate selected X/Y columns without silently dropping bad rows."""

    issues: list[ValidationIssue] = []
    data = frame.copy(deep=True)
    blank_rows = pd.DataFrame({column: _missing_mask(data[column]) for column in data.columns}).all(axis=1)
    data = data.loc[~blank_rows].copy()

    if x_column == y_column:
        issues.append(
            ValidationIssue(
                "selection",
                "Independent and dependent variables must be different columns.",
                columns=(x_column,),
            )
        )

    missing_columns = [column for column in (x_column, y_column) if column not in data]
    if missing_columns:
        issues.append(
            ValidationIssue(
                "selection",
                "Selected variable is not present in the observation table.",
                columns=tuple(missing_columns),
            )
        )
        return ValidationResult(pd.DataFrame(columns=[x_column, y_column]), issues)

    numeric_columns: dict[str, pd.Series] = {}
    eligible = pd.Series(True, index=data.index)

    for column in (x_column, y_column):
        missing = _missing_mask(data[column])
        if missing.any():
            rows = tuple((missing[missing].index + 1).tolist())
            issues.append(
                ValidationIssue(
                    "missing",
                    f"{column} contains missing observations.",
                    rows=rows,
                    columns=(column,),
                )
            )
            eligible &= ~missing

        numeric = pd.to_numeric(data[column], errors="coerce")
        nonnumeric = ~missing & numeric.isna()
        if nonnumeric.any():
            rows = tuple((nonnumeric[nonnumeric].index + 1).tolist())
            issues.append(
                ValidationIssue(
                    "nonnumeric",
                    f"{column} contains nonnumeric observations.",
                    rows=rows,
                    columns=(column,),
                )
            )
            eligible &= ~nonnumeric

        nonfinite = numeric.notna() & ~np.isfinite(numeric)
        if nonfinite.any():
            rows = tuple((nonfinite[nonfinite].index + 1).tolist())
            issues.append(
                ValidationIssue(
                    "nonfinite",
                    f"{column} contains infinite values; use finite measurements.",
                    rows=rows,
                    columns=(column,),
                )
            )
            eligible &= ~nonfinite

        numeric_columns[column] = numeric

    duplicate_rows = data.duplicated(keep=False)
    if duplicate_rows.any():
        rows = tuple((duplicate_rows[duplicate_rows].index + 1).tolist())
        issues.append(
            ValidationIssue(
                "duplicate",
                "Duplicate observation rows were found; review them before fitting.",
                rows=rows,
            )
        )

    numeric_data = pd.DataFrame(numeric_columns).loc[eligible].reset_index(drop=True)
    if len(numeric_data) < minimum_observations:
        issues.append(
            ValidationIssue(
                "insufficient",
                f"At least {minimum_observations} valid observations are required; "
                f"{len(numeric_data)} are available.",
            )
        )
    elif numeric_data[x_column].nunique() < 2:
        issues.append(
            ValidationIssue(
                "constant_x",
                "The independent variable X must contain at least two distinct values.",
                columns=(x_column,),
            )
        )

    return ValidationResult(numeric_data, issues)
