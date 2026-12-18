"""Extensible experiment definitions built on the generic numerical engines."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import pandas as pd

from .formula_engine import FormulaDefinition, FormulaEvaluation, evaluate_formulas
from .instrument import MeasurementSpec
from .regression import RegressionResult, linear_regression


@dataclass(frozen=True)
class ObservationVariable:
    key: str
    label: str
    supported_units: tuple[str, ...]


@dataclass(frozen=True)
class FinalQuantityDefinition:
    name: str
    formula: str
    unit: str
    description: str


@dataclass(frozen=True)
class ExperimentDefinition:
    """Declarative metadata for one registered engineering experiment."""

    experiment_id: str
    title: str
    aim: str
    theoretical_background: str
    variables: tuple[ObservationVariable, ...]
    validation_rules: tuple[str, ...]
    derived_calculations: tuple[str, ...]
    regression_x: str
    regression_y: str
    expected_relationship: str
    final_quantities: tuple[FinalQuantityDefinition, ...]
    formulas: tuple[str, ...]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class FinalQuantityResult:
    name: str
    value: float | None
    unit: str
    uncertainty: float | None = None
    description: str = ""
    note: str = ""


@dataclass(frozen=True)
class TemplateAnalysis:
    """A regression plus experiment-specific calculations and interpretation."""

    mode: str
    result: RegressionResult
    x_name: str
    y_name: str
    x_unit: str
    y_unit: str
    slope_name: str = "Slope (m)"
    slope_unit: str = ""
    intercept_name: str = "Intercept (c)"
    intercept_unit: str = ""
    explanation: str = ""
    x_measurement: MeasurementSpec | None = None
    y_measurement: MeasurementSpec | None = None
    definition: ExperimentDefinition | None = None
    calculation_table: pd.DataFrame | None = None
    calculation_evaluation: FormulaEvaluation | None = None
    final_results: tuple[FinalQuantityResult, ...] = ()
    calculation_formulas: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    instrument_uncertainty_note: str = ""


GENERIC_DEFINITION = ExperimentDefinition(
    experiment_id="generic_regression",
    title="Generic Regression",
    aim="Fit an ordinary least-squares straight line to selected observations.",
    theoretical_background="The relationship is modelled as y = mx + c.",
    variables=(ObservationVariable("x", "Independent variable X", ("user supplied",)), ObservationVariable("y", "Dependent variable Y", ("user supplied",))),
    validation_rules=("Selected X and Y must be numeric, finite, nonconstant in X, and contain enough observations.",),
    derived_calculations=(),
    regression_x="X",
    regression_y="Y",
    expected_relationship="y = mx + c",
    final_quantities=(FinalQuantityDefinition("Slope", "m", "user supplied", "Fitted change in Y per unit X."),),
    formulas=("m = Sxy / Sxx", "c = ȳ - mx̄"),
    assumptions=("The observations are appropriate for an ordinary least-squares line with an intercept.",),
    limitations=("No physical-unit or causal interpretation is inferred.",),
)

HOOKES_LAW_DEFINITION = ExperimentDefinition(
    experiment_id="hookes_law",
    title="Hooke's Law",
    aim="Estimate a spring constant from force and extension observations.",
    theoretical_background="For small elastic extensions, force is approximately F = kx + c.",
    variables=(
        ObservationVariable("extension", "Extension", ("m", "cm", "mm")),
        ObservationVariable("force", "Force", ("N",)),
    ),
    validation_rules=("Extension and force must be numeric and finite; extension must vary.",),
    derived_calculations=("Convert extension to metres before regression.",),
    regression_x="Extension x in metres",
    regression_y="Force F in newtons",
    expected_relationship="F = kx + c",
    final_quantities=(
        FinalQuantityDefinition("Spring constant (k)", "k = slope", "N/m", "Force change per metre of extension."),
        FinalQuantityDefinition("Fitted intercept (c)", "c = intercept", "N", "Force offset at zero extension."),
    ),
    formulas=("x_m = x_input × unit_scale", "k = Sxy / Sxx", "c = F̄ - kx̄"),
    assumptions=("The spring response is adequately linear over the measured range.",),
    limitations=("No elastic-limit or hysteresis analysis is performed.",),
)

OHMS_LAW_DEFINITION = ExperimentDefinition(
    experiment_id="ohms_law",
    title="Ohm's Law",
    aim="Estimate electrical resistance from voltage and current observations.",
    theoretical_background="For an ohmic component, voltage is approximately V = RI + c.",
    variables=(
        ObservationVariable("current", "Current", ("A", "mA")),
        ObservationVariable("voltage", "Voltage", ("V", "mV")),
    ),
    validation_rules=("Current and voltage must be numeric and finite; current must vary.",),
    derived_calculations=("Convert current to amperes and voltage to volts before regression." ,),
    regression_x="Current I in amperes",
    regression_y="Voltage V in volts",
    expected_relationship="V = RI + c",
    final_quantities=(
        FinalQuantityDefinition("Resistance (R)", "R = slope", "Ω", "Voltage change per ampere."),
        FinalQuantityDefinition("Fitted intercept (c)", "c = intercept", "V", "Voltage offset at zero current."),
    ),
    formulas=("I_A = I_input × current_scale", "V_V = V_input × voltage_scale", "R = SVI / SII"),
    assumptions=("The component is adequately described by a linear V-I relationship.",),
    limitations=("A nonzero intercept indicates an offset in this model; it is not automatically an instrument fault.",),
)

SIMPLE_PENDULUM_DEFINITION = ExperimentDefinition(
    experiment_id="simple_pendulum",
    title="Simple Pendulum",
    aim="Estimate gravitational acceleration from pendulum length and period observations.",
    theoretical_background="For small angular amplitudes, T² = (4π²/g)L + c.",
    variables=(
        ObservationVariable("length", "Pendulum length", ("m", "cm")),
        ObservationVariable("time", "Measured time", ("s",)),
        ObservationVariable("oscillations", "Complete oscillations", ("count",)),
    ),
    validation_rules=("Length, time, and oscillation count must be positive; count must be an integer; length must vary.",),
    derived_calculations=("Convert length to metres, calculate T = t/N, then calculate T²." ,),
    regression_x="Length L in metres",
    regression_y="Squared period T² in seconds²",
    expected_relationship="T² = (4π²/g)L + c",
    final_quantities=(
        FinalQuantityDefinition("Gravitational acceleration (g)", "g = 4π² / slope", "m/s²", "Acceleration inferred from the fitted slope."),
    ),
    formulas=("L_m = L_input × unit_scale", "T = t / N", "T² = T × T", "g = 4π² / m"),
    assumptions=("Small-angle motion, a simple pendulum, and negligible air resistance and amplitude dependence.",),
    limitations=("Raw length/time instrument uncertainty is not propagated through T and T².",),
)

EXPERIMENT_REGISTRY: dict[str, ExperimentDefinition] = {
    item.experiment_id: item
    for item in (GENERIC_DEFINITION, HOOKES_LAW_DEFINITION, OHMS_LAW_DEFINITION, SIMPLE_PENDULUM_DEFINITION)
}


def register_experiment(definition: ExperimentDefinition, template=None) -> None:
    """Register an experiment definition and, optionally, its analysis class."""

    if definition.experiment_id in EXPERIMENT_REGISTRY:
        raise ValueError(f"Experiment ID already registered: {definition.experiment_id}.")
    EXPERIMENT_REGISTRY[definition.experiment_id] = definition
    if template is not None:
        TEMPLATE_REGISTRY[definition.experiment_id] = template


def get_experiment_registry() -> dict[str, ExperimentDefinition]:
    return dict(EXPERIMENT_REGISTRY)


def _quoted_column(name: str) -> str:
    return json.dumps(name)


def _template_calculations(
    frame: pd.DataFrame,
    definitions: list[FormulaDefinition],
    display_columns: dict[str, str],
) -> tuple[pd.DataFrame, FormulaEvaluation]:
    evaluation = evaluate_formulas(frame, definitions)
    if evaluation.issues:
        details = "; ".join(issue.message for issue in evaluation.issues)
        raise ValueError(f"Experiment calculation failed: {details}")
    selected = list(frame.columns) + list(display_columns)
    calculation_table = evaluation.data[selected].rename(columns=display_columns)
    return calculation_table, evaluation


class GenericRegressionTemplate:
    """The default template for any numeric X/Y pair."""

    mode = "Generic Regression"
    definition = GENERIC_DEFINITION

    def analyze(
        self,
        x: Sequence[float],
        y: Sequence[float],
        *,
        x_name: str,
        y_name: str,
        x_unit: str = "",
        y_unit: str = "",
        x_measurement: MeasurementSpec | None = None,
        y_measurement: MeasurementSpec | None = None,
    ) -> TemplateAnalysis:
        analysis = TemplateAnalysis(
            mode=self.mode,
            result=linear_regression(x, y),
            x_name=x_name,
            y_name=y_name,
            x_unit=x_unit,
            y_unit=y_unit,
            slope_unit=f"{y_unit}/{x_unit}" if x_unit and y_unit else "",
            intercept_unit=y_unit,
            explanation="The slope is the fitted change in Y per unit change in X.",
            definition=self.definition,
            assumptions=self.definition.assumptions,
            limitations=self.definition.limitations,
        )
        return _attach_measurement_specs(analysis, x_measurement, y_measurement)


class HookesLawTemplate:
    """Hooke's law template: fit force in newtons against extension in metres."""

    mode = "Hooke's Law"
    definition = HOOKES_LAW_DEFINITION
    EXTENSION_TO_METRES = {"m": 1.0, "cm": 0.01, "mm": 0.001}

    def analyze(
        self,
        force: Sequence[float],
        extension: Sequence[float],
        *,
        force_name: str = "Force",
        extension_name: str = "Extension",
        extension_unit: str = "mm",
        extension_measurement: MeasurementSpec | None = None,
        force_measurement: MeasurementSpec | None = None,
    ) -> TemplateAnalysis:
        try:
            scale = self.EXTENSION_TO_METRES[extension_unit]
        except KeyError as exc:
            raise ValueError("Extension unit must be m, cm, or mm.") from exc
        raw = pd.DataFrame({extension_name: extension, force_name: force})
        extension_formula = f'col({_quoted_column(extension_name)}) * {scale}'
        calculation_table, calculation_evaluation = _template_calculations(
            raw,
            [FormulaDefinition("__labguard_extension_m", extension_formula, "m")],
            {"__labguard_extension_m": "Extension (m)"},
        )
        extension_metres = calculation_evaluation.data["__labguard_extension_m"]
        analysis = TemplateAnalysis(
            mode=self.mode,
            result=linear_regression(extension_metres, force),
            x_name=extension_name,
            y_name=force_name,
            x_unit="m",
            y_unit="N",
            slope_name="Spring constant (k)",
            slope_unit="N/m",
            intercept_name="Fitted intercept (c)",
            intercept_unit="N",
            explanation=(
                "For F = kx + c, the slope k is the spring constant: the force change "
                "per metre of extension. The fitted intercept represents the force offset "
                "at zero extension."
            ),
            definition=self.definition,
            calculation_table=calculation_table,
            calculation_evaluation=calculation_evaluation,
            final_results=(
                FinalQuantityResult("Spring constant (k)", None, "N/m", description="Force change per metre of extension."),
                FinalQuantityResult("Fitted intercept (c)", None, "N", description="Force offset at zero extension."),
            ),
            calculation_formulas=(extension_formula, "F = kx + c"),
            assumptions=self.definition.assumptions,
            limitations=self.definition.limitations,
        )
        analysis = replace(
            analysis,
            final_results=(
                replace(analysis.final_results[0], value=analysis.result.slope, uncertainty=analysis.result.slope_standard_error),
                replace(analysis.final_results[1], value=analysis.result.intercept, uncertainty=analysis.result.intercept_standard_error),
            ),
        )
        si_extension_measurement = extension_measurement.converted("m", scale) if extension_measurement is not None else None
        return _attach_measurement_specs(analysis, si_extension_measurement, force_measurement)


class OhmsLawTemplate:
    """Ohm's law template: fit voltage in volts against current in amperes."""

    mode = "Ohm's Law"
    definition = OHMS_LAW_DEFINITION
    CURRENT_TO_AMPERES = {"A": 1.0, "mA": 0.001}
    VOLTAGE_TO_VOLTS = {"V": 1.0, "mV": 0.001}

    def analyze(
        self,
        current: Sequence[float],
        voltage: Sequence[float],
        *,
        current_name: str = "Current",
        voltage_name: str = "Voltage",
        current_unit: str = "A",
        voltage_unit: str = "V",
        current_measurement: MeasurementSpec | None = None,
        voltage_measurement: MeasurementSpec | None = None,
    ) -> TemplateAnalysis:
        try:
            current_scale = self.CURRENT_TO_AMPERES[current_unit]
            voltage_scale = self.VOLTAGE_TO_VOLTS[voltage_unit]
        except KeyError as exc:
            raise ValueError("Ohm's law units must be A or mA for current and V or mV for voltage.") from exc
        raw = pd.DataFrame({current_name: current, voltage_name: voltage})
        current_formula = f'col({_quoted_column(current_name)}) * {current_scale}'
        voltage_formula = f'col({_quoted_column(voltage_name)}) * {voltage_scale}'
        calculation_table, calculation_evaluation = _template_calculations(
            raw,
            [
                FormulaDefinition("__labguard_current_a", current_formula, "A"),
                FormulaDefinition("__labguard_voltage_v", voltage_formula, "V"),
            ],
            {"__labguard_current_a": "Current (A)", "__labguard_voltage_v": "Voltage (V)"},
        )
        current_amperes = calculation_evaluation.data["__labguard_current_a"]
        voltage_volts = calculation_evaluation.data["__labguard_voltage_v"]
        analysis = TemplateAnalysis(
            mode=self.mode,
            result=linear_regression(current_amperes, voltage_volts),
            x_name=current_name,
            y_name=voltage_name,
            x_unit="A",
            y_unit="V",
            slope_name="Resistance (R)",
            slope_unit="Ω",
            intercept_name="Fitted intercept (c)",
            intercept_unit="V",
            explanation=(
                "For V = RI + c, the slope R is resistance in ohms: voltage change per ampere. "
                "A nonzero intercept may indicate an experimental offset, but is not automatically an instrument fault."
            ),
            definition=self.definition,
            calculation_table=calculation_table,
            calculation_evaluation=calculation_evaluation,
            final_results=(
                FinalQuantityResult("Resistance (R)", None, "Ω", description="Voltage change per ampere."),
                FinalQuantityResult("Fitted intercept (c)", None, "V", description="Voltage offset at zero current."),
            ),
            calculation_formulas=(current_formula, voltage_formula, "V = RI + c"),
            assumptions=self.definition.assumptions,
            limitations=self.definition.limitations,
        )
        analysis = replace(
            analysis,
            final_results=(
                replace(analysis.final_results[0], value=analysis.result.slope, uncertainty=analysis.result.slope_standard_error),
                replace(analysis.final_results[1], value=analysis.result.intercept, uncertainty=analysis.result.intercept_standard_error),
            ),
        )
        si_current_measurement = current_measurement.converted("A", current_scale) if current_measurement is not None else None
        si_voltage_measurement = voltage_measurement.converted("V", voltage_scale) if voltage_measurement is not None else None
        return _attach_measurement_specs(analysis, si_current_measurement, si_voltage_measurement)


class SimplePendulumTemplate:
    """Simple pendulum template with T² versus length regression."""

    mode = "Simple Pendulum"
    definition = SIMPLE_PENDULUM_DEFINITION
    LENGTH_TO_METRES = {"m": 1.0, "cm": 0.01}

    def analyze(
        self,
        length: Sequence[float],
        time: Sequence[float],
        oscillations: Sequence[float],
        *,
        length_name: str = "Length",
        time_name: str = "Time",
        oscillations_name: str = "Oscillations",
        length_unit: str = "m",
        length_measurement: MeasurementSpec | None = None,
        time_measurement: MeasurementSpec | None = None,
    ) -> TemplateAnalysis:
        try:
            length_scale = self.LENGTH_TO_METRES[length_unit]
        except KeyError as exc:
            raise ValueError("Pendulum length unit must be m or cm.") from exc
        try:
            length_values = np.asarray(length, dtype=float)
            time_values = np.asarray(time, dtype=float)
            oscillation_values = np.asarray(oscillations, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Pendulum length, time, and oscillation values must be numeric.") from exc
        if any(values.ndim != 1 for values in (length_values, time_values, oscillation_values)):
            raise ValueError("Pendulum observations must be one-dimensional columns.")
        if not (len(length_values) == len(time_values) == len(oscillation_values)):
            raise ValueError("Pendulum length, time, and oscillation columns must have the same number of observations.")
        for label, values in (("length", length_values), ("time", time_values), ("oscillations", oscillation_values)):
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(f"Pendulum {label} values must be finite numeric observations.")
        if np.any(length_values <= 0) or np.any(time_values <= 0):
            raise ValueError("Pendulum lengths and measured times must be positive.")
        if np.any(oscillation_values <= 0) or np.any(oscillation_values != np.floor(oscillation_values)):
            raise ValueError("Oscillation counts must be positive integers.")
        raw = pd.DataFrame({length_name: length_values, time_name: time_values, oscillations_name: oscillation_values})
        length_formula = f'col({_quoted_column(length_name)}) * {length_scale}'
        period_formula = f'col({_quoted_column(time_name)}) / col({_quoted_column(oscillations_name)})'
        squared_formula = 'col("__labguard_period_s") ** 2'
        calculation_table, calculation_evaluation = _template_calculations(
            raw,
            [
                FormulaDefinition("__labguard_length_m", length_formula, "m"),
                FormulaDefinition("__labguard_period_s", period_formula, "s"),
                FormulaDefinition("__labguard_period_squared_s2", squared_formula, "s²"),
            ],
            {
                "__labguard_length_m": "Length (m)",
                "__labguard_period_s": "Period (s)",
                "__labguard_period_squared_s2": "Period² (s²)",
            },
        )
        length_metres = calculation_evaluation.data["__labguard_length_m"]
        squared_period = calculation_evaluation.data["__labguard_period_squared_s2"]
        result = linear_regression(length_metres, squared_period)
        final_note = ""
        gravity = None
        gravity_uncertainty = None
        if result.slope > 0 and np.isfinite(result.slope):
            gravity = float(4 * np.pi**2 / result.slope)
            if result.slope_standard_error is not None and np.isfinite(result.slope_standard_error):
                gravity_uncertainty = float(4 * np.pi**2 / result.slope**2 * result.slope_standard_error)
            else:
                final_note = "Regression-derived uncertainty for g is unavailable because slope uncertainty is unavailable."
        else:
            final_note = "g is unavailable because the fitted T²-versus-L slope is not positive and finite."
        analysis = TemplateAnalysis(
            mode=self.mode,
            result=result,
            x_name=length_name,
            y_name="Period² (s²)",
            x_unit="m",
            y_unit="s²",
            slope_name="T² slope",
            slope_unit="s²/m",
            intercept_name="Fitted intercept (c)",
            intercept_unit="s²",
            explanation=(
                "The graph tests T² proportional to length. Under the small-angle assumption, "
                "its slope is 4π²/g and therefore gives gravitational acceleration."
            ),
            definition=self.definition,
            calculation_table=calculation_table,
            calculation_evaluation=calculation_evaluation,
            final_results=(
                FinalQuantityResult(
                    "Gravitational acceleration (g)",
                    gravity,
                    "m/s²",
                    gravity_uncertainty,
                    description="g = 4π² / slope using the T²-versus-L regression.",
                    note=final_note,
                ),
            ),
            calculation_formulas=(length_formula, period_formula, squared_formula, "g = 4π² / slope"),
            assumptions=self.definition.assumptions,
            limitations=self.definition.limitations,
            instrument_uncertainty_note=(
                "Instrument uncertainty for g is unavailable: pendulum Y = T² is derived from raw time and oscillation count "
                "and no propagation model is defined for the derived quantity."
            ),
            x_measurement=(length_measurement.converted("m", length_scale) if length_measurement is not None else None),
            y_measurement=time_measurement,
        )
        return analysis


def _attach_measurement_specs(
    analysis: TemplateAnalysis,
    x_measurement: MeasurementSpec | None,
    y_measurement: MeasurementSpec | None,
) -> TemplateAnalysis:
    return replace(analysis, x_measurement=x_measurement, y_measurement=y_measurement)


TEMPLATE_REGISTRY = {
    GENERIC_DEFINITION.experiment_id: GenericRegressionTemplate,
    HOOKES_LAW_DEFINITION.experiment_id: HookesLawTemplate,
    OHMS_LAW_DEFINITION.experiment_id: OhmsLawTemplate,
    SIMPLE_PENDULUM_DEFINITION.experiment_id: SimplePendulumTemplate,
}


def get_template(experiment_id: str):
    try:
        return TEMPLATE_REGISTRY[experiment_id]()
    except KeyError as exc:
        raise KeyError(f"Unknown experiment ID: {experiment_id}.") from exc
