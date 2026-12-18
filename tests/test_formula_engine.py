import numpy as np
import pandas as pd
import pytest

from labguard.formula_engine import FormulaDefinition, evaluate_formulas
from labguard.validation import validate_observations
from labguard.regression import linear_regression


def test_arithmetic_functions_and_constant_formulas_are_vectorized():
    frame = pd.DataFrame({"x (m)": [1.0, 4.0], "negative": [-2.0, -3.0]})
    evaluation = evaluate_formulas(
        frame,
        [
            FormulaDefinition("root", "sqrt(col(\"x (m)\"))"),
            FormulaDefinition("combined", "abs(col(\"negative\")) + log(exp(col(\"x (m)\")))"),
            FormulaDefinition("constant", "2 + 3 * 4"),
        ],
    )

    assert evaluation.is_valid
    np.testing.assert_allclose(evaluation.data["root"], [1, 2])
    np.testing.assert_allclose(evaluation.data["combined"], [3, 7])
    np.testing.assert_allclose(evaluation.data["constant"], [14, 14])


def test_dependencies_resolve_in_order_and_keep_provenance():
    frame = pd.DataFrame({"Voltage (V)": [10.0, 12.0], "Current (A)": [2.0, 3.0]})
    evaluation = evaluate_formulas(
        frame,
        [
            FormulaDefinition("Power (W)", 'col("Resistance (ohm)") * col("Current (A)")', "W"),
            FormulaDefinition("Resistance (ohm)", 'col("Voltage (V)") / col("Current (A)")', "ohm"),
        ],
    )

    assert evaluation.is_valid
    np.testing.assert_allclose(evaluation.data["Resistance (ohm)"], [5, 4])
    np.testing.assert_allclose(evaluation.data["Power (W)"], [10, 12])
    assert [item.name for item in evaluation.provenance] == ["Resistance (ohm)", "Power (W)"]
    assert evaluation.provenance[1].steps[0].inputs == (("Resistance (ohm)", 5.0), ("Current (A)", 2.0))


def test_circular_and_undefined_dependencies_are_reported():
    evaluation = evaluate_formulas(
        pd.DataFrame({"x": [1.0]}),
        [FormulaDefinition("a", 'col("b") + 1'), FormulaDefinition("b", 'col("a") + 1')],
    )
    undefined = evaluate_formulas(pd.DataFrame({"x": [1.0]}), [FormulaDefinition("a", 'col("missing") + 1')])

    assert any(issue.kind == "circular_reference" for issue in evaluation.issues)
    assert any(issue.kind == "undefined_column" for issue in undefined.issues)


def test_numeric_safety_reports_rows_without_silent_replacement():
    frame = pd.DataFrame({"x": [2.0, 1.0, -1.0], "y": [1.0, 0.0, 2.0]})
    evaluation = evaluate_formulas(
        frame,
        [
            FormulaDefinition("ratio", 'col("x") / col("y")'),
            FormulaDefinition("root", 'sqrt(col("y") - 1)'),
            FormulaDefinition("log_value", 'log(col("x"))'),
        ],
    )
    kinds = {issue.kind for issue in evaluation.issues}

    assert {"division_by_zero", "invalid_domain", "nonfinite_result"}.issubset(kinds)
    assert np.isinf(evaluation.data.loc[1, "ratio"])
    assert np.isnan(evaluation.data.loc[1, "root"])


@pytest.mark.parametrize(
    "expression",
    [
        '__import__("os")',
        'col("x").mean()',
        'col("x")[0]',
        'open("file")',
        'x + 1',
        '1 if col("x") else 0',
    ],
)
def test_unsupported_or_malicious_syntax_is_rejected(expression):
    evaluation = evaluate_formulas(pd.DataFrame({"x": [1.0]}), [FormulaDefinition("bad", expression)])

    assert not evaluation.is_valid
    assert any(issue.kind == "invalid_formula" for issue in evaluation.issues)


def test_original_data_is_preserved_and_derived_column_can_be_regressed():
    original = pd.DataFrame({"distance (m)": [1.0, 2.0, 3.0], "time (s)": [1.0, 2.0, 3.0]})
    snapshot = original.copy(deep=True)
    evaluation = evaluate_formulas(
        original,
        [FormulaDefinition("speed (m/s)", 'col("distance (m)") / col("time (s)")', "m/s")],
    )
    validation = validate_observations(evaluation.data, "time (s)", "speed (m/s)")
    result = linear_regression(validation.numeric_data["time (s)"], validation.numeric_data["speed (m/s)"])

    pd.testing.assert_frame_equal(original, snapshot)
    assert evaluation.is_valid
    assert validation.is_valid
    assert result.slope == pytest.approx(0)
    assert result.intercept == pytest.approx(1)
