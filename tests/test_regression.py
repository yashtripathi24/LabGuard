import numpy as np
import pytest

from labguard.regression import linear_regression


def test_linear_regression_accuracy():
    result = linear_regression([1, 2, 3, 4], [3, 5, 7, 9])

    assert result.slope == pytest.approx(2)
    assert result.intercept == pytest.approx(1)
    assert result.r_squared == pytest.approx(1)
    assert result.rmse == pytest.approx(0)
    np.testing.assert_allclose(result.predicted, [3, 5, 7, 9])


def test_perfect_fit_has_zero_residuals():
    result = linear_regression([0, 5, 10], [12, 12, 12])

    assert result.slope == pytest.approx(0)
    assert result.intercept == pytest.approx(12)
    assert result.r_squared == pytest.approx(1)
    np.testing.assert_allclose(result.residuals, 0)


@pytest.mark.parametrize(
    "x, y, message",
    [([1], [2], "At least two"), ([1, 1], [2, 3], "constant"), ([1, 2], ["bad", 3], "numeric")],
)
def test_regression_rejects_invalid_inputs(x, y, message):
    with pytest.raises(ValueError, match=message):
        linear_regression(x, y)
