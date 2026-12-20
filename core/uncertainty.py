"""Monte Carlo propagation of input tolerances through both models."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from core import checks, units
from core.simulation import SimulationInputs, run

FIELDS = {
    "porosity": "Porosity",
    "particle_diameter": "Particle diameter",
    "sphericity": "Sphericity",
    "flow": "Flow rate",
}

# Samples are kept inside these limits so that no draw is unphysical.
_LIMITS = {"porosity": (0.15, 0.90), "sphericity": (0.10, 1.0)}


@dataclass(frozen=True)
class Band:
    """Summary of one sampled output."""

    nominal: float
    low: float  # 2.5th percentile
    median: float
    high: float  # 97.5th percentile


@dataclass(frozen=True)
class UncertaintyResult:
    """Monte Carlo outputs. Pressure drop in kPa, removal in %."""

    dp_samples: np.ndarray
    removal_samples: np.ndarray
    dp: Band
    removal: Band
    dp_width_by_input: dict[str, float]  # 95 % width, varying one input alone
    removal_width_by_input: dict[str, float]


def _outputs(inputs: SimulationInputs, size: int) -> tuple[np.ndarray, np.ndarray]:
    result = run(inputs)
    dp = np.broadcast_to(units.pa_to_kpa(result.hydraulics.dp_bed), size)
    removal = np.broadcast_to(100.0 * result.filtration.removal, size)
    return dp, removal


def _band(nominal: float, samples: np.ndarray) -> Band:
    low, median, high = np.percentile(samples, [2.5, 50.0, 97.5])
    return Band(float(nominal), float(low), float(median), float(high))


def _width(samples: np.ndarray) -> float:
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(high - low)


def monte_carlo(
    inputs: SimulationInputs, tolerances: dict[str, float], samples: int = 1000, seed: int = 0
) -> UncertaintyResult:
    """Propagate relative tolerances through both models.

    ``tolerances`` maps names in ``FIELDS`` to fractions (0.05 = ±5 %), read as
    95 % limits of independent normal distributions. Draws outside physical
    limits are set to the limit, e.g. sphericity never exceeds 1.
    """
    if samples < 100:
        raise checks.InputError("Use at least 100 samples.")
    rng = np.random.default_rng(seed)
    draws = {}
    for field, label in FIELDS.items():
        tolerance = tolerances.get(field, 0.0)
        checks.in_range(f"{label} tolerance", tolerance, 0.0, 0.5)
        nominal = getattr(inputs, field)
        values = nominal * (1.0 + tolerance / 1.96 * rng.standard_normal(samples))
        low, high = _LIMITS.get(field, (0.05 * nominal, np.inf))
        if field == "porosity":
            high = min(high, 0.95 / inputs.hydraulic_porosity_factor)
        draws[field] = np.clip(values, low, high)

    nominal_dp, nominal_removal = _outputs(inputs, 1)
    dp, removal = _outputs(replace(inputs, **draws), samples)
    dp_width, removal_width = {}, {}
    for field in FIELDS:
        one_dp, one_removal = _outputs(replace(inputs, **{field: draws[field]}), samples)
        dp_width[field] = _width(one_dp)
        removal_width[field] = _width(one_removal)
    return UncertaintyResult(
        dp_samples=np.array(dp),
        removal_samples=np.array(removal),
        dp=_band(nominal_dp[0], dp),
        removal=_band(nominal_removal[0], removal),
        dp_width_by_input=dp_width,
        removal_width_by_input=removal_width,
    )
