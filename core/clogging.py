"""Optional clogging model: deposit build-up and the resulting head loss.

This is the only module that couples removal to pressure drop, and it runs only
when asked. Depth filtration follows Iwasaki (1937), J. AWWA 29(10), 1591-1602:

    dC/dz = -lambda·C          (capture along the bed)
    d(sigma)/dt = -v·dC/dz     (deposit mass per bed volume)

The clean-bed coefficient lambda0 comes from the removal model and falls as
pores fill: lambda = lambda0·(1 - sigma/sigma_u). The deposit narrows the pores,
eps = eps0 - sigma/rho_deposit, and Ergun is summed over the layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core import checks, hydraulics, units
from core.checks import InputError
from core.simulation import SimulationInputs, run

LAYERS = 100
MIN_POROSITY = 0.05


@dataclass(frozen=True)
class CloggingResult:
    """Time series and final deposit profile."""

    hours: np.ndarray
    dp_kpa: np.ndarray
    effluent_ntu: np.ndarray
    depth_cm: np.ndarray  # layer centres, from the inlet
    deposit: np.ndarray  # kg/m³ of bed, at the end
    porosity: np.ndarray  # per layer, at the end
    mass_in: float  # kg/m² of column
    mass_out: float  # kg/m²
    mass_held: float  # kg/m²


def simulate(inputs: SimulationInputs, mgl_per_ntu: float, hours: float,
             capacity: float = 5.0, deposit_density: float = 50.0, steps: int = 400) -> CloggingResult:
    """Run the clogging model at constant flow.

    ``capacity`` is the deposit the bed can hold, sigma_u [kg per m³ of bed].
    ``deposit_density`` is dry solids per volume of wet deposit [kg/m³]; loose
    flocs are far lighter than the solid itself. Both are rig-specific.
    """
    checks.positive("Run time", hours)
    checks.positive("Deposit capacity", capacity)
    checks.positive("Deposit density", deposit_density)
    checks.positive("NTU to mg/L factor", mgl_per_ntu)
    clean = run(inputs)
    eps0 = inputs.porosity * inputs.hydraulic_porosity_factor
    if eps0 - capacity / deposit_density < MIN_POROSITY:
        raise InputError("A full bed would have almost no open pores left. Lower the deposit capacity or raise "
                         "the deposit density.")

    velocity = float(clean.hydraulics.superficial_velocity)
    inlet = units.ntu_to_mgl(inputs.influent_ntu, mgl_per_ntu) / 1000.0  # kg/m³
    lambda0 = float(clean.filtration.log_removal) * np.log(10.0) / inputs.bed_height  # 1/m
    dz, seconds = inputs.bed_height / LAYERS, hours * 3600.0
    # Keep the fastest layer from filling by more than 2 % of capacity per step.
    needed = int(np.ceil(seconds * velocity * inlet * lambda0 / capacity / 0.02))
    steps = max(steps, needed)
    if steps > 50_000:
        raise InputError("The bed would clog far sooner than this run time. Shorten the run.")
    dt = seconds / steps

    wall = (hydraulics.wall_factor(inputs.sphericity * inputs.particle_diameter, inputs.column_diameter, eps0)
            if inputs.wall_correction else 1.0)

    def pressure(sigma: np.ndarray) -> float:
        viscous, inertial = hydraulics.ergun_pressure_drop(
            velocity, dz, inputs.particle_diameter, inputs.sphericity, eps0 - sigma / deposit_density,
            clean.density, clean.viscosity, inputs.ergun_a, inputs.ergun_b, wall)
        return float(np.sum(viscous + inertial))

    sigma = np.zeros(LAYERS)
    dp, outlet = np.empty(steps + 1), np.empty(steps + 1)
    mass_out = 0.0
    for i in range(steps + 1):
        pass_through = np.exp(-np.cumsum(lambda0 * (1.0 - sigma / capacity) * dz))
        entering = inlet * np.concatenate([[1.0], pass_through])
        dp[i], outlet[i] = pressure(sigma), entering[-1]
        if i < steps:
            sigma = np.minimum(sigma + velocity * dt * -np.diff(entering) / dz, capacity)
            mass_out += velocity * dt * entering[-1]

    keep = np.unique(np.linspace(0, steps, min(steps, 400) + 1).astype(int))
    return CloggingResult(
        hours=keep * dt / 3600.0,
        dp_kpa=units.pa_to_kpa(dp[keep]),
        effluent_ntu=units.mgl_to_ntu(outlet[keep] * 1000.0, mgl_per_ntu),
        depth_cm=units.m_to_cm((np.arange(LAYERS) + 0.5) * dz),
        deposit=sigma,
        porosity=eps0 - sigma / deposit_density,
        mass_in=velocity * seconds * inlet,
        mass_out=mass_out,
        mass_held=float(sigma.sum() * dz),
    )


def time_to_reach(hours: np.ndarray, values: np.ndarray, limit: float) -> float | None:
    """First time a rising series reaches ``limit`` (interpolated), or None."""
    above = np.flatnonzero(np.asarray(values) >= limit)
    if above.size == 0:
        return None
    i = int(above[0])
    if i == 0:
        return float(hours[0])
    share = (limit - values[i - 1]) / (values[i] - values[i - 1])
    return float(hours[i - 1] + share * (hours[i] - hours[i - 1]))
