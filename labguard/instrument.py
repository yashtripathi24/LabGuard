"""Instrument resolution metadata and Type B rounding uncertainty."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeasurementSpec:
    """Resolution and standard uncertainty for one measured quantity.

    ``resolution=None`` means that the instrument resolution was not supplied.
    It is intentionally different from zero and never treated as zero uncertainty.
    """

    quantity: str
    unit: str
    resolution: float | None
    standard_uncertainty: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.quantity, str) or not self.quantity.strip():
            raise ValueError("Measurement quantity must not be empty.")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("Measurement unit must not be empty.")
        if self.resolution is None:
            if self.standard_uncertainty is not None:
                raise ValueError("Unspecified resolution must have unspecified standard uncertainty.")
            return
        if isinstance(self.resolution, bool):
            raise ValueError("Measurement resolution must be a positive finite number.")
        try:
            resolution = float(self.resolution)
            standard_uncertainty = float(self.standard_uncertainty)
        except (TypeError, ValueError) as exc:
            raise ValueError("Measurement resolution must be a positive finite number.") from exc
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("Measurement resolution must be a positive finite number.")
        if not np.isfinite(standard_uncertainty) or not np.isclose(
            standard_uncertainty, resolution / np.sqrt(12)
        ):
            raise ValueError("Standard uncertainty must equal resolution / sqrt(12).")

    @classmethod
    def from_resolution(
        cls,
        quantity: str,
        unit: str,
        resolution: float | int | None,
    ) -> "MeasurementSpec":
        if not str(quantity).strip():
            raise ValueError("Measurement quantity must not be empty.")
        if not str(unit).strip():
            raise ValueError("Measurement unit must not be empty.")
        if resolution is None:
            return cls(quantity=str(quantity), unit=str(unit), resolution=None, standard_uncertainty=None)
        if isinstance(resolution, bool):
            raise ValueError("Measurement resolution must be a positive finite number.")
        try:
            value = float(resolution)
        except (TypeError, ValueError) as exc:
            raise ValueError("Measurement resolution must be a positive finite number.") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Measurement resolution must be a positive finite number.")
        return cls(
            quantity=str(quantity),
            unit=str(unit),
            resolution=value,
            standard_uncertainty=float(value / np.sqrt(12)),
        )

    @property
    def is_specified(self) -> bool:
        return self.resolution is not None

    def converted(self, unit: str, scale: float) -> "MeasurementSpec":
        """Convert resolution and standard uncertainty by a positive scale."""

        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Unit conversion scale must be a positive finite number.")
        if not self.is_specified:
            return MeasurementSpec.from_resolution(self.quantity, unit, None)
        return MeasurementSpec.from_resolution(self.quantity, unit, self.resolution * scale)
