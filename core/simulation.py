"""Runs both models for one set of inputs, plus sweeps and design warnings.

The models stay independent: this module passes the same raw inputs to each and
never feeds the result of one into the other.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from core import filtration, fluid_properties, hydraulics, units
from core.checks import InputError
from core.media import load_library


@dataclass(frozen=True)
class SimulationInputs:
    """Everything needed for one run, in SI units unless noted."""

    particle_diameter: float = 0.7e-3  # m
    sphericity: float = 0.80
    porosity: float = 0.42
    bed_height: float = 0.30  # m
    column_diameter: float = 0.05  # m
    flow: float = 0.2 / 60_000.0  # m³/s
    temperature_c: float = 20.0  # °C
    pump_efficiency: float = 0.50
    extra_loss: float = 0.0  # Pa
    ergun_a: float = hydraulics.ERGUN_A
    ergun_b: float = hydraulics.ERGUN_B
    wall_correction: bool = False
    hydraulic_porosity_factor: float = 1.0  # fitted to dP; used by the hydraulic model only
    influent_ntu: float = 20.0  # NTU
    suspended_diameter: float = 5.0e-6  # m
    suspended_density: float = 2650.0  # kg/m³
    filtration_model: str = filtration.TUFENKJI_ELIMELECH
    attachment: float = 0.3
    hamaker: float = 1.0e-20  # J
    contact_rate: float = 0.3 / 60.0  # 1/s
    contact_media_factor: float = 1.0
    contact_size_exponent: float = 1.0


@dataclass(frozen=True)
class SimulationResult:
    """Outputs of both models and the water properties used."""

    density: float  # kg/m³
    viscosity: float  # Pa·s
    hydraulics: hydraulics.HydraulicResult
    filtration: filtration.FiltrationResult


def run(inputs: SimulationInputs) -> SimulationResult:
    """Run both models. Any numeric input may be an array; arrays broadcast."""
    density = fluid_properties.water_density(inputs.temperature_c)
    viscosity = fluid_properties.water_viscosity(inputs.temperature_c)
    hydraulic = hydraulics.solve(
        flow=inputs.flow,
        column_diameter=inputs.column_diameter,
        bed_height=inputs.bed_height,
        particle_diameter=inputs.particle_diameter,
        sphericity=inputs.sphericity,
        porosity=inputs.porosity * inputs.hydraulic_porosity_factor,
        density=density,
        viscosity=viscosity,
        pump_efficiency=inputs.pump_efficiency,
        extra_loss=inputs.extra_loss,
        a=inputs.ergun_a,
        b=inputs.ergun_b,
        wall_correction=inputs.wall_correction,
    )
    removal = filtration.solve(
        model=inputs.filtration_model,
        velocity=inputs.flow / (np.pi * inputs.column_diameter**2 / 4.0),
        bed_height=inputs.bed_height,
        collector_diameter=inputs.particle_diameter,
        porosity=inputs.porosity,
        density=density,
        viscosity=viscosity,
        temperature_k=inputs.temperature_c + 273.15,
        influent_ntu=inputs.influent_ntu,
        suspended_diameter=inputs.suspended_diameter,
        suspended_density=inputs.suspended_density,
        attachment=inputs.attachment,
        hamaker=inputs.hamaker,
        contact_rate=inputs.contact_rate,
        contact_media_factor=inputs.contact_media_factor,
        contact_size_exponent=inputs.contact_size_exponent,
    )
    return SimulationResult(density, viscosity, hydraulic, removal)


def for_media(base: SimulationInputs, base_media: str, key: str) -> SimulationInputs:
    """Inputs with another material's library properties.

    The material already described by ``base`` keeps its (possibly edited) values.
    """
    if key == base_media:
        return base
    medium = load_library()[key]
    return replace(
        base, particle_diameter=units.mm_to_m(medium.diameter_mm), porosity=medium.porosity,
        sphericity=medium.sphericity, contact_media_factor=medium.contact_factor,
    )


def fluidization_velocity(inputs: SimulationInputs, solid_density: float) -> float:
    """Upward velocity [m/s] at which the bed starts to lift, for one design."""
    return hydraulics.minimum_fluidization_velocity(
        inputs.particle_diameter, inputs.sphericity, inputs.porosity * inputs.hydraulic_porosity_factor,
        fluid_properties.water_density(inputs.temperature_c), fluid_properties.water_viscosity(inputs.temperature_c),
        solid_density, inputs.ergun_a, inputs.ergun_b,
    )


def upflow_warning(inputs: SimulationInputs, solid_density: float) -> str | None:
    """Warning if upward flow would lift the bed, or come close to it."""
    limit = fluidization_velocity(inputs, solid_density)
    velocity = inputs.flow / (np.pi * inputs.column_diameter**2 / 4.0)
    if velocity < 0.8 * limit:
        return None
    if velocity >= limit:
        state = "The bed will fluidize: upward flow lifts the grains, and Ergun and the removal models no longer apply."
    else:
        state = "The bed is close to fluidizing."
    flow = units.m3s_to_lpm(limit * np.pi * inputs.column_diameter**2 / 4.0)
    return f"{state} It starts to lift at about {flow:.3g} L/min in this column."


@dataclass(frozen=True)
class Variable:
    """An input that can be swept, with its display unit and allowed range."""

    field: str
    label: str
    unit: str
    to_display: float  # display value = SI value * to_display
    low: float  # display units
    high: float  # display units

    @property
    def title(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


VARIABLES = {
    v.field: v
    for v in (
        Variable("flow", "Flow rate", "L/min", 60_000.0, 0.005, 20.0),
        Variable("particle_diameter", "Particle diameter", "mm", 1000.0, 0.05, 20.0),
        Variable("bed_height", "Bed height", "cm", 100.0, 1.0, 300.0),
        Variable("column_diameter", "Column diameter", "cm", 100.0, 1.0, 50.0),
        Variable("temperature_c", "Water temperature", "°C", 1.0,
                 fluid_properties.T_MIN_C, fluid_properties.T_MAX_C),
        Variable("porosity", "Bed porosity", "", 1.0, 0.20, 0.80),
    )
}

OUTPUTS = {
    "dp_bed_kpa": "Pressure drop (kPa)",
    "dp_viscous_kpa": "Viscous part (kPa)",
    "dp_inertial_kpa": "Inertial part (kPa)",
    "power_shaft_w": "Pump input power (W)",
    "reynolds_particle": "Particle Reynolds number",
    "reynolds_modified": "Modified Reynolds number",
    "removal_pct": "Estimated removal (%)",
}


def _output_arrays(result: SimulationResult, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    h = result.hydraulics
    values = {
        "dp_bed_kpa": units.pa_to_kpa(h.dp_bed),
        "dp_viscous_kpa": units.pa_to_kpa(h.dp_viscous),
        "dp_inertial_kpa": units.pa_to_kpa(h.dp_inertial),
        "power_shaft_w": h.power_shaft,
        "reynolds_particle": h.reynolds_particle,
        "reynolds_modified": h.reynolds_modified,
        "removal_pct": 100.0 * result.filtration.removal,
    }
    arrays = {k: np.broadcast_to(np.asarray(v, dtype=float), shape) for k, v in values.items()}
    if not all(np.all(np.isfinite(a)) for a in arrays.values()):
        raise InputError("These settings give results too extreme to calculate. Narrow the range.")
    return arrays


def _linspace(variable: Variable, low: float, high: float, points: int) -> np.ndarray:
    if not low < high:
        raise InputError(f"{variable.label}: the minimum must be below the maximum.")
    if low < variable.low or high > variable.high:
        raise InputError(
            f"{variable.label} must stay between {variable.low:g} and "
            f"{variable.high:g} {variable.unit}".rstrip() + "."
        )
    return np.linspace(low, high, points)


def sweep(
    inputs: SimulationInputs, field: str, low: float, high: float, points: int = 121
) -> pd.DataFrame:
    """Vary one input between two values given in display units.

    Returns the swept variable (column named ``field``, display units) and
    every entry of ``OUTPUTS``.
    """
    variable = VARIABLES[field]
    x = _linspace(variable, low, high, points)
    result = run(replace(inputs, **{field: x / variable.to_display}))
    return pd.DataFrame({field: x, **_output_arrays(result, x.shape)})


def grid(
    inputs: SimulationInputs,
    x_field: str, x_low: float, x_high: float,
    y_field: str, y_low: float, y_high: float,
    output: str, points: int = 60,
) -> pd.DataFrame:
    """Vary two inputs; returns one output as a table (rows = y, columns = x)."""
    if x_field == y_field:
        raise InputError("Choose two different variables for the map.")
    vx, vy = VARIABLES[x_field], VARIABLES[y_field]
    x = _linspace(vx, x_low, x_high, points)
    y = _linspace(vy, y_low, y_high, points)
    xx, yy = np.meshgrid(x, y)
    result = run(replace(inputs, **{x_field: xx / vx.to_display, y_field: yy / vy.to_display}))
    return pd.DataFrame(_output_arrays(result, xx.shape)[output], index=y, columns=x)


def warnings(inputs: SimulationInputs, result: SimulationResult) -> list[str]:
    """Plain-language warnings about one (scalar) design."""
    notes = []
    h = result.hydraulics
    if h.wall_ratio < 10:
        fix = "" if inputs.wall_correction else " Turn on the wall correction, or use a wider column or finer media."
        notes.append(
            f"Wall effect: the column is only {h.wall_ratio:.1f} grain diameters wide. "
            f"Below about 10, water channels along the wall and Ergun is less reliable.{fix}"
        )
    if not 0.30 <= inputs.porosity <= 0.60:
        notes.append(
            f"Porosity {inputs.porosity:.2f} is unusual for a randomly packed bed (typically 0.35–0.55). "
            "Pressure drop is very sensitive to it, so check the measurement."
        )
    if h.reynolds_modified > hydraulics.RE_TURBULENT_MIN:
        notes.append("Flow is turbulent. The particle-removal models assume slow, creeping flow.")
    elif h.reynolds_modified > hydraulics.RE_LAMINAR_MAX:
        notes.append(
            "Flow is above the creeping regime that the colloid filtration models assume. "
            "Treat the removal estimate with extra caution."
        )
    if inputs.suspended_diameter / inputs.particle_diameter > 0.05:
        notes.append(
            "Suspended particles are more than 5% of the grain size, so straining is likely. "
            "The models do not include it."
        )
    if inputs.filtration_model != filtration.CONTACT_TIME and inputs.suspended_density <= result.density:
        notes.append("The suspended particles are not denser than water, so settling is set to zero.")
    if h.dp_bed < 500:
        notes.append(
            f"The predicted pressure drop is only {h.dp_bed:.0f} Pa. "
            "Many low-cost sensors cannot resolve this; choose a low-range one or increase flow or bed height."
        )
    return notes
