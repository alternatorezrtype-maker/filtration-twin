"""Model 1: hydraulics (velocity, Reynolds numbers, Ergun pressure drop, power).

This module says nothing about particle removal and must never import
``core.filtration``. All arguments and results are in SI units, and every
function except ``flow_regime`` accepts scalars or NumPy arrays.

Reference: Ergun, S. (1952), Chem. Eng. Prog. 48(2), 89-94.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core import checks, units

ERGUN_A = 150.0
ERGUN_B = 1.75

RE_LAMINAR_MAX = 10.0
RE_TURBULENT_MIN = 1000.0

REGIME_LAMINAR = "Laminar (Blake–Kozeny)"
REGIME_TRANSITIONAL = "Transitional (Ergun)"
REGIME_TURBULENT = "Turbulent (Burke–Plummer)"


@dataclass(frozen=True)
class HydraulicResult:
    """Hydraulic outputs in SI units (scalars or arrays)."""

    superficial_velocity: float  # m/s
    interstitial_velocity: float  # m/s
    reynolds_particle: float  # rho v (phi d_p) / mu
    reynolds_nominal: float  # rho v d_p / mu
    reynolds_modified: float  # Re_p / (1 - eps)
    dp_viscous: float  # Pa
    dp_inertial: float  # Pa
    dp_bed: float  # Pa, viscous + inertial
    dp_system: float  # Pa, bed + fittings
    head_bed: float  # m of water
    gradient: float  # Pa/m
    power_hydraulic: float  # W
    power_shaft: float  # W
    specific_energy_kwh_m3: float  # kWh/m³, from shaft power
    wall_ratio: float  # D / d_p


def column_area(column_diameter):
    """Cross-sectional area [m²] from inner diameter [m]."""
    checks.positive("Column diameter", column_diameter)
    return np.pi * column_diameter**2 / 4.0


def superficial_velocity(flow, column_diameter):
    """Superficial velocity [m/s] from flow [m³/s] and column diameter [m]."""
    checks.non_negative("Flow rate", flow)
    return flow / column_area(column_diameter)


def particle_reynolds(density, velocity, diameter, viscosity):
    """rho·v·d/mu [-]. SI inputs: kg/m³, m/s, m, Pa·s.

    Pass the effective diameter (phi·d_p) for the app's main Re_p.
    """
    checks.positive("Viscosity", viscosity)
    return density * velocity * diameter / viscosity


def flow_regime(reynolds_modified: float) -> str:
    """Regime label from the modified Reynolds number Re_mod = Re_p/(1 - eps).

    The thresholds 10 and 1000 apply to Re_mod, not to Re_p.
    """
    if reynolds_modified < RE_LAMINAR_MAX:
        return REGIME_LAMINAR
    if reynolds_modified <= RE_TURBULENT_MIN:
        return REGIME_TRANSITIONAL
    return REGIME_TURBULENT


def wall_factor(effective_diameter, column_diameter, porosity):
    """Mehta-Hawley wall factor M [-]; diameters in m.

    M = 1 + 4·d_eff / (6·D·(1 - eps)). It adds the column wall to the wetted
    surface. The viscous term scales with M² and the inertial term with M.
    Mehta & Hawley (1969), Ind. Eng. Chem. Process Des. Dev. 8(2), 280-282.
    """
    return 1.0 + 4.0 * effective_diameter / (6.0 * column_diameter * (1.0 - porosity))


def ergun_pressure_drop(
    velocity,
    bed_height,
    particle_diameter,
    sphericity,
    porosity,
    density,
    viscosity,
    a=ERGUN_A,
    b=ERGUN_B,
    wall=1.0,
):
    """Viscous and inertial pressure drop [Pa] across a packed bed.

    SI inputs: superficial velocity [m/s], bed height [m], particle diameter
    [m], density [kg/m³], viscosity [Pa·s]. ``a`` and ``b`` are the Ergun
    constants and ``wall`` is the Mehta-Hawley factor (1 = no correction).
    """
    checks.non_negative("Superficial velocity", velocity)
    checks.positive("Bed height", bed_height)
    checks.positive("Particle diameter", particle_diameter)
    checks.fraction("Sphericity", sphericity, allow_one=True)
    checks.fraction("Porosity", porosity)
    checks.positive("Density", density)
    checks.positive("Viscosity", viscosity)
    checks.non_negative("Ergun constant A", a)
    checks.non_negative("Ergun constant B", b)

    d_eff = sphericity * particle_diameter
    solid = 1.0 - porosity
    viscous = a * solid**2 / porosity**3 * viscosity * bed_height * velocity / d_eff**2
    inertial = b * solid / porosity**3 * density * bed_height * velocity**2 / d_eff
    return viscous * wall**2, inertial * wall


def minimum_fluidization_velocity(particle_diameter, sphericity, porosity, density, viscosity,
                                  solid_density, a=ERGUN_A, b=ERGUN_B) -> float:
    """Superficial velocity [m/s] at which upward drag equals the bed's buoyant weight.

    Solves Ergun's dP/L = (1 - eps)(rho_solid - rho)·g. SI inputs, scalars.
    """
    checks.positive("Solid density", solid_density)
    if solid_density <= density:
        return 0.0
    c1, c2 = (float(x) for x in ergun_pressure_drop(
        1.0, 1.0, particle_diameter, sphericity, porosity, density, viscosity, a, b))
    weight = (1.0 - porosity) * (solid_density - density) * units.G
    # c2·v² + c1·v = weight, in the form that stays accurate when c2 is small.
    return float(2.0 * weight / (c1 + np.sqrt(c1**2 + 4.0 * c2 * weight)))


def solve(    *,
    flow,
    column_diameter,
    bed_height,
    particle_diameter,
    sphericity,
    porosity,
    density,
    viscosity,
    pump_efficiency,
    extra_loss=0.0,
    a=ERGUN_A,
    b=ERGUN_B,
    wall_correction: bool = False,
) -> HydraulicResult:
    """Run the whole hydraulic model.

    SI inputs: flow [m³/s], lengths [m], density [kg/m³], viscosity [Pa·s],
    extra_loss [Pa] for fittings and tubing; pump_efficiency is a fraction.
    """
    checks.positive("Flow rate", flow)
    checks.fraction("Pump efficiency", pump_efficiency, allow_one=True)
    checks.non_negative("Fittings loss", extra_loss)
    checks.fraction("Porosity", porosity)
    checks.positive("Particle diameter", particle_diameter)
    velocity = superficial_velocity(flow, column_diameter)
    if np.any(np.asarray(particle_diameter) >= np.asarray(column_diameter)):
        raise checks.InputError("Particle diameter must be smaller than the column diameter.")

    d_eff = sphericity * particle_diameter
    wall = wall_factor(d_eff, column_diameter, porosity) if wall_correction else 1.0
    viscous, inertial = ergun_pressure_drop(
        velocity, bed_height, particle_diameter, sphericity, porosity,
        density, viscosity, a, b, wall,
    )
    dp_bed = viscous + inertial
    dp_system = dp_bed + extra_loss
    power_hydraulic = flow * dp_system
    re_p = particle_reynolds(density, velocity, d_eff, viscosity)
    return HydraulicResult(
        superficial_velocity=velocity,
        interstitial_velocity=velocity / porosity,
        reynolds_particle=re_p,
        reynolds_nominal=particle_reynolds(density, velocity, particle_diameter, viscosity),
        reynolds_modified=re_p / (1.0 - porosity),
        dp_viscous=viscous,
        dp_inertial=inertial,
        dp_bed=dp_bed,
        dp_system=dp_system,
        head_bed=units.pa_to_m_water(dp_bed, density),
        gradient=dp_bed / bed_height,
        power_hydraulic=power_hydraulic,
        power_shaft=power_hydraulic / pump_efficiency,
        specific_energy_kwh_m3=units.joule_per_m3_to_kwh_per_m3(dp_system / pump_efficiency),
        wall_ratio=column_diameter / particle_diameter,
    )
