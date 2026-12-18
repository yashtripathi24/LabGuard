import numpy as np
import pytest

from labguard.templates import HookesLawTemplate
from labguard.instrument import MeasurementSpec


@pytest.mark.parametrize(
    "unit, values",
    [("m", [0.0, 0.01, 0.02]), ("cm", [0.0, 1.0, 2.0]), ("mm", [0.0, 10.0, 20.0])],
)
def test_hookes_law_converts_extension_to_metres(unit, values):
    result = HookesLawTemplate().analyze([0.0, 2.0, 4.0], values, extension_unit=unit)

    assert result.result.slope == pytest.approx(200.0)
    assert result.result.intercept == pytest.approx(0.0)
    np.testing.assert_allclose(result.result.x, [0.0, 0.01, 0.02])
    assert result.slope_name == "Spring constant (k)"
    assert result.slope_unit == "N/m"


def test_hookes_law_rejects_unknown_extension_unit():
    with pytest.raises(ValueError, match="m, cm, or mm"):
        HookesLawTemplate().analyze([0, 1], [0, 1], extension_unit="inch")


def test_hookes_law_propagates_extension_resolution_in_si_units():
    extension_spec = MeasurementSpec.from_resolution("Extension", "cm", 0.1)
    force_spec = MeasurementSpec.from_resolution("Force", "N", 0.1)

    analysis = HookesLawTemplate().analyze(
        [0.0, 2.0, 4.0, 6.0],
        [0.0, 1.0, 2.0, 3.0],
        extension_unit="cm",
        extension_measurement=extension_spec,
        force_measurement=force_spec,
    )

    assert analysis.x_measurement.resolution == pytest.approx(0.001)
    assert analysis.x_measurement.unit == "m"
    assert analysis.x_measurement.standard_uncertainty == pytest.approx(0.001 / np.sqrt(12))
    assert analysis.y_measurement.standard_uncertainty == pytest.approx(0.1 / np.sqrt(12))
    assert analysis.result.slope == pytest.approx(200.0)
