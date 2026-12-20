"""Experiment planning: test matrix, rig limits and sensor sizing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import pandas as pd

from core import units
from core.checks import InputError
from core.simulation import SimulationInputs, for_media, run

MAX_RUNS = 500
_SENSOR_RANGES_KPA = (0.25, 0.5, 1, 2, 5, 10, 20, 35, 50, 100, 200, 350, 700)


@dataclass(frozen=True)
class RigLimits:
    """What the pump and pressure sensor can handle (L/min and kPa)."""

    pump_flow_lpm: float
    pump_pressure_kpa: float
    sensor_min_kpa: float
    sensor_max_kpa: float


def parse_levels(text: str, name: str) -> list[float]:
    """Read '0.2, 0.4, 0.6' into sorted unique numbers."""
    parts = [p for p in text.replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise InputError(f"{name}: enter at least one value.")
    try:
        values = sorted({float(p) for p in parts})
    except ValueError:
        raise InputError(f"{name}: use numbers separated by commas, for example 0.2, 0.4, 0.6.") from None
    if not all(0 < v < float("inf") for v in values):
        raise InputError(f"{name}: every value must be greater than zero.")
    return values


def recommended_sensor_kpa(highest_dp_kpa: float) -> float | None:
    """Smallest common sensor range that leaves 30 % headroom, or None if none does."""
    return next((r for r in _SENSOR_RANGES_KPA if r >= 1.3 * highest_dp_kpa), None)


def test_matrix(
    base: SimulationInputs, base_media: str, media: list[str], diameters_mm: list[float] | None,
    heights_cm: list[float], flows_lpm: list[float], replicates: int, limits: RigLimits,
    up_and_down: bool = True,
) -> pd.DataFrame:
    """Build the run list with predictions and limit checks.

    The result has the import columns, blank where the rig must fill them in.
    ``diameters_mm`` of None uses each material's own default size. With
    ``up_and_down`` the flow is stepped up and then back down in each replicate.
    """
    if not media:
        raise InputError("Choose at least one material.")
    ordered = flows_lpm + flows_lpm[-2::-1] if up_and_down else flows_lpm
    count = len(media) * len(diameters_mm or [0]) * len(heights_cm) * len(ordered) * replicates
    if count > MAX_RUNS:
        raise InputError(f"This makes {count} runs; the limit is {MAX_RUNS}. Use fewer levels or repeats.")

    rows = []
    for key in media:
        bed = for_media(base, base_media, key)
        for d_mm, height, rep in product(diameters_mm or [units.m_to_mm(bed.particle_diameter)], heights_cm, range(1, replicates + 1)):
            for step, q in enumerate(ordered):
                case = replace(
                    bed, particle_diameter=units.mm_to_m(d_mm), bed_height=units.cm_to_m(height),
                    flow=units.lpm_to_m3s(q),
                )
                row = {
                    "run_id": f"R{len(rows) + 1:03d}", "media": key, "d_p_mm": d_mm, "L_cm": height,
                    "D_cm": units.m_to_cm(base.column_diameter), "porosity": case.porosity,
                    "sphericity": case.sphericity, "T_C": None, "Q_lpm": q, "replicate": rep,
                    "flow_step": "up" if step < len(flows_lpm) else "down",
                    "dP_measured_kPa": None, "dP_baseline_kPa": None, "NTU_in": None, "NTU_out": None,
                    "timestamp": None,
                }
                try:
                    result = run(case)
                except InputError as exc:
                    row |= {"predicted_dP_kPa": None, "predicted_removal_pct": None, "check": f"Cannot run: {exc}"}
                else:
                    h = result.hydraulics
                    dp, system = units.pa_to_kpa(h.dp_bed), units.pa_to_kpa(h.dp_system)
                    flags = []
                    if q > limits.pump_flow_lpm:
                        flags.append("flow above pump maximum")
                    if system > limits.pump_pressure_kpa:
                        flags.append("pressure above pump maximum")
                    if system > limits.sensor_max_kpa:
                        flags.append("above sensor range")
                    if dp < limits.sensor_min_kpa:
                        flags.append("too small for sensor")
                    if h.wall_ratio < 10:
                        flags.append("column under 10 grains wide")
                    row |= {"predicted_dP_kPa": round(dp, 4),
                            "predicted_removal_pct": round(100 * result.filtration.removal, 1),
                            "check": "; ".join(flags) or "OK"}
                rows.append(row)
    return pd.DataFrame(rows)


# pytest would otherwise collect this function when a test module imports it.
test_matrix.__test__ = False
