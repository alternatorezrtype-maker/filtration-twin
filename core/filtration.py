"""Model 2: clean-bed particle removal.

The Ergun equation predicts pressure drop only. Capture depends on transport
(diffusion, interception, sedimentation) and on attachment, so this module is
independent and must never import ``core.hydraulics``. Results are estimates
until they are calibrated with measured turbidity.

Three models are available:

* ``tufenkji_elimelech``: colloid filtration theory, Tufenkji & Elimelech
  (2004), Environ. Sci. Technol. 38(2), 529-536.
* ``yao``: colloid filtration theory, Yao, Habibian & O'Melia (1971),
  Environ. Sci. Technol. 5(11), 1105-1112.
* ``contact_time``: first-order empirical model in empty-bed contact time.

All arguments are in SI units; functions accept scalars or NumPy arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core import checks, units

BOLTZMANN = 1.380649e-23  # J/K

TUFENKJI_ELIMELECH = "tufenkji_elimelech"
YAO = "yao"
CONTACT_TIME = "contact_time"
MODEL_NAMES = {
    TUFENKJI_ELIMELECH: "Tufenkji–Elimelech (2004)",
    YAO: "Yao et al. (1971)",
    CONTACT_TIME: "Contact time (empirical)",
}

CONTACT_REFERENCE_DIAMETER = 0.7e-3  # m


@dataclass(frozen=True)
class CollectorEfficiency:
    """Single-collector contact efficiency by transport mechanism [-]."""

    diffusion: float
    interception: float
    gravity: float

    @property
    def total(self):
        """Sum of the mechanisms, capped at 1."""
        return np.minimum(self.diffusion + self.interception + self.gravity, 1.0)


@dataclass(frozen=True)
class FiltrationResult:
    """Removal outputs (scalars or arrays)."""

    collector: CollectorEfficiency | None  # None for the contact-time model
    contact_time: float  # s, empty-bed contact time L/v
    penetration: float  # C/C0 [-]
    removal: float  # fraction
    log_removal: float  # LRV [-]
    effluent_ntu: float  # NTU


def happel_parameter(porosity):
    """Happel's porosity parameter A_s [-]."""
    checks.fraction("Porosity", porosity)
    g = (1.0 - porosity) ** (1.0 / 3.0)
    return 2.0 * (1.0 - g**5) / (2.0 - 3.0 * g + 3.0 * g**5 - 2.0 * g**6)


def _check_particles(velocity, collector_diameter, suspended_diameter) -> None:
    checks.positive("Superficial velocity", velocity)
    checks.positive("Collector diameter", collector_diameter)
    checks.positive("Suspended-particle size", suspended_diameter)
    if np.any(np.asarray(suspended_diameter) >= np.asarray(collector_diameter)):
        raise checks.InputError("Suspended particles must be smaller than the media grains.")


def collector_tufenkji_elimelech(
    velocity, collector_diameter, porosity, suspended_diameter, suspended_density,
    density, viscosity, temperature_k, hamaker,
) -> CollectorEfficiency:
    """Tufenkji-Elimelech (2004) contact efficiency.

    SI inputs: superficial velocity [m/s], diameters [m], densities [kg/m³],
    viscosity [Pa·s], temperature [K], Hamaker constant [J].
    Particles lighter than water get no gravity contribution.
    """
    _check_particles(velocity, collector_diameter, suspended_diameter)
    checks.positive("Hamaker constant", hamaker)
    radius = suspended_diameter / 2.0
    a_s = happel_parameter(porosity)
    kt = BOLTZMANN * temperature_k
    diffusivity = kt / (3.0 * np.pi * viscosity * suspended_diameter)
    n_r = suspended_diameter / collector_diameter
    n_pe = velocity * collector_diameter / diffusivity
    n_vdw = hamaker / kt
    n_a = hamaker / (12.0 * np.pi * viscosity * radius**2 * velocity)
    excess = np.maximum(suspended_density - density, 0.0)
    n_g = 2.0 / 9.0 * radius**2 * excess * units.G / (viscosity * velocity)
    return CollectorEfficiency(
        diffusion=2.4 * a_s ** (1 / 3) * n_r**-0.081 * n_pe**-0.715 * n_vdw**0.052,
        interception=0.55 * a_s * n_r**1.675 * n_a**0.125,
        gravity=0.22 * n_r**-0.24 * n_g**1.11 * n_vdw**0.053,
    )


def collector_yao(
    velocity, collector_diameter, suspended_diameter, suspended_density,
    density, viscosity, temperature_k,
) -> CollectorEfficiency:
    """Yao et al. (1971) contact efficiency. SI inputs as above."""
    _check_particles(velocity, collector_diameter, suspended_diameter)
    kt = BOLTZMANN * temperature_k
    excess = np.maximum(suspended_density - density, 0.0)
    return CollectorEfficiency(
        diffusion=0.9 * (kt / (viscosity * suspended_diameter * collector_diameter * velocity)) ** (2 / 3),
        interception=1.5 * (suspended_diameter / collector_diameter) ** 2,
        gravity=excess * units.G * suspended_diameter**2 / (18.0 * viscosity * velocity),
    )


def cft_exponent(collector_efficiency, attachment, porosity, bed_height, collector_diameter):
    """-ln(C/C0) [-] from colloid filtration theory; lengths in m."""
    checks.fraction("Attachment efficiency", attachment, allow_one=True)
    checks.positive("Bed height", bed_height)
    return 1.5 * (1.0 - porosity) * attachment * collector_efficiency * bed_height / collector_diameter


def contact_time_exponent(contact_time, rate, media_factor, collector_diameter, size_exponent):
    """-ln(C/C0) [-] from the empirical contact-time model.

    k·f_media·(0.7 mm/d_p)^n·EBCT, with EBCT [s], k [1/s] and d_p [m].
    """
    checks.positive("Contact time", contact_time)
    checks.positive("Contact-time rate constant", rate)
    checks.positive("Media factor", media_factor)
    checks.positive("Collector diameter", collector_diameter)
    checks.non_negative("Grain-size exponent", size_exponent)
    size_factor = (CONTACT_REFERENCE_DIAMETER / collector_diameter) ** size_exponent
    return rate * media_factor * size_factor * contact_time


def solve(
    *,
    model: str,
    velocity,
    bed_height,
    collector_diameter,
    porosity,
    density,
    viscosity,
    temperature_k,
    influent_ntu,
    suspended_diameter,
    suspended_density,
    attachment,
    hamaker,
    contact_rate,
    contact_media_factor,
    contact_size_exponent,
) -> FiltrationResult:
    """Run the chosen removal model. SI inputs; turbidity in NTU."""
    checks.non_negative("Influent turbidity", influent_ntu)
    checks.positive("Superficial velocity", velocity)
    checks.positive("Bed height", bed_height)
    ebct = bed_height / velocity
    collector = None
    if model == CONTACT_TIME:
        exponent = contact_time_exponent(
            ebct, contact_rate, contact_media_factor, collector_diameter, contact_size_exponent
        )
    elif model in (TUFENKJI_ELIMELECH, YAO):
        if model == YAO:
            collector = collector_yao(
                velocity, collector_diameter, suspended_diameter, suspended_density,
                density, viscosity, temperature_k,
            )
        else:
            collector = collector_tufenkji_elimelech(
                velocity, collector_diameter, porosity, suspended_diameter, suspended_density,
                density, viscosity, temperature_k, hamaker,
            )
        exponent = cft_exponent(collector.total, attachment, porosity, bed_height, collector_diameter)
    else:
        raise checks.InputError(f"Unknown filtration model: {model}")

    penetration = np.exp(-exponent)
    return FiltrationResult(
        collector=collector,
        contact_time=ebct,
        penetration=penetration,
        removal=-np.expm1(-exponent),
        # Taken from the exponent so it stays finite when C/C0 underflows.
        log_removal=exponent / np.log(10.0),
        effluent_ntu=influent_ntu * penetration,
    )
