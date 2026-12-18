import pandas as pd

from labguard.validation import drop_unused_rows, validate_observations


def test_entirely_blank_rows_are_unused_but_partial_rows_are_invalid():
    frame = pd.DataFrame({"x": [None, 1.0, None], "y": [None, 2.0, 3.0]})

    result = validate_observations(frame, "x", "y")

    assert result.numeric_data.to_dict("list") == {"x": [1.0], "y": [2.0]}
    assert any(issue.kind == "missing" and issue.rows == (3,) for issue in result.issues)
    active = drop_unused_rows(frame)
    assert active["x"].iloc[0] == 1.0 and pd.isna(active["x"].iloc[1])
    assert active["y"].tolist() == [2.0, 3.0]


def test_validation_reports_missing_nonnumeric_and_duplicates():
    frame = pd.DataFrame({"x": [1, "bad", None, 1], "y": [2, 3, 4, 2]})

    result = validate_observations(frame, "x", "y")
    kinds = {issue.kind for issue in result.issues}

    assert not result.is_valid
    assert {"missing", "nonnumeric", "duplicate"}.issubset(kinds)
    assert len(result.numeric_data) == 2


def test_validation_rejects_constant_x():
    result = validate_observations(pd.DataFrame({"x": [2, 2, 2], "y": [1, 2, 3]}), "x", "y")

    assert not result.is_valid
    assert any(issue.kind == "constant_x" for issue in result.issues)


def test_validation_rejects_infinite_values():
    result = validate_observations(pd.DataFrame({"x": [1, float("inf")], "y": [3, 5]}), "x", "y")

    assert not result.is_valid
    assert any(issue.kind == "nonfinite" for issue in result.issues)


def test_valid_observations_are_numeric_and_preserved():
    result = validate_observations(pd.DataFrame({"x": [1, 2], "y": [3, 5]}), "x", "y")

    assert result.is_valid
    assert result.numeric_data.to_dict("list") == {"x": [1, 2], "y": [3, 5]}
