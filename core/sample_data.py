"""Synthetic demo experiment. These are simulated readings, not lab data.

The "true" rig below differs from the app's defaults, so validation shows a
visible error and calibration has something to find. Run
``python -m core.sample_data`` to rewrite ``data/sample_experiment.csv``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from core import units
from core.media import load_library
from core.simulation import SimulationInputs, run

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_experiment.csv"
TRUE_A, TRUE_B, TRUE_ALPHA = 175.0, 2.1, 0.22

_PLAN = {
    "silica_sand": (0.1, 0.2, 0.3, 0.45, 0.6),
    "glass_beads": (0.2, 0.5, 1.0, 1.5, 2.0),
    "gravel": (0.5, 1.0, 1.5, 2.0, 3.0),
}


def generate(seed: int = 7, replicates: int = 3, dp_noise: float = 0.03,
             sensor_noise_kpa: float = 0.005, ntu_noise: float = 0.02) -> pd.DataFrame:
    """Simulated readings with relative and fixed sensor noise."""
    rng = np.random.default_rng(seed)
    library, rows = load_library(), []
    for key, flows in _PLAN.items():
        medium = library[key]
        for rep in range(1, replicates + 1):
            temperature = round(21.0 + rng.normal(0, 0.6), 1)
            for q in flows:
                truth = run(replace(
                    SimulationInputs(), particle_diameter=units.mm_to_m(medium.diameter_mm),
                    porosity=medium.porosity, sphericity=medium.sphericity, flow=units.lpm_to_m3s(q),
                    temperature_c=temperature, ergun_a=TRUE_A, ergun_b=TRUE_B, attachment=TRUE_ALPHA,
                ))
                baseline = 0.05 * q + 0.08 * q**2
                bed = units.pa_to_kpa(truth.hydraulics.dp_bed)
                measured = bed * (1 + rng.normal(0, dp_noise)) + baseline + rng.normal(0, sensor_noise_kpa)
                ntu_in = 20.0 * (1 + rng.normal(0, 0.05))
                ntu_out = ntu_in * truth.filtration.penetration * (1 + rng.normal(0, ntu_noise))
                rows.append({
                    "run_id": f"DEMO-{len(rows) + 1:02d}", "media": key, "d_p_mm": medium.diameter_mm,
                    "L_cm": 30.0, "D_cm": 5.0, "T_C": temperature, "Q_lpm": q,
                    "porosity": medium.porosity, "sphericity": medium.sphericity,
                    "dP_measured_kPa": round(measured, 4), "dP_baseline_kPa": round(baseline, 4),
                    "NTU_in": round(ntu_in, 2), "NTU_out": round(ntu_out, 2), "replicate": rep,
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    generate().to_csv(SAMPLE_PATH, index=False)
    print(f"Wrote {SAMPLE_PATH}")
