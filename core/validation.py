"""Comparison of predictions with measurements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core import units
from core.lab_data import batch_inputs
from core.simulation import SimulationInputs, run


@dataclass(frozen=True)
class Metrics:
    """Error metrics. ``None`` means the value cannot be defined for this data."""

    count: int
    mae: float | None = None
    rmse: float | None = None
    bias: float | None = None  # mean of predicted − measured
    mape: float | None = None  # %
    r2: float | None = None
    within_10: float | None = None  # % of points
    within_20: float | None = None  # % of points


def metrics(measured, predicted) -> Metrics:
    """Error metrics over the pairs where both values are finite.

    R² needs at least two points and some variation in the measurements. MAPE
    and the ±10/20 % shares leave out measurements equal to zero.
    """
    m, p = np.asarray(measured, dtype=float), np.asarray(predicted, dtype=float)
    ok = np.isfinite(m) & np.isfinite(p)
    m, p = m[ok], p[ok]
    if m.size == 0:
        return Metrics(0)
    error = p - m
    nonzero = m != 0
    relative = np.abs(error[nonzero] / m[nonzero]) * 100.0
    spread = float(np.sum((m - m.mean()) ** 2))
    has_r2 = m.size >= 2 and spread > 1e-12 * max(float(np.sum(m**2)), 1e-300)
    return Metrics(
        count=int(m.size),
        mae=float(np.mean(np.abs(error))),
        rmse=float(np.sqrt(np.mean(error**2))),
        bias=float(np.mean(error)),
        mape=float(relative.mean()) if relative.size else None,
        r2=1.0 - float(np.sum(error**2)) / spread if has_r2 else None,
        within_10=float(100.0 * np.mean(relative <= 10.0)) if relative.size else None,
        within_20=float(100.0 * np.mean(relative <= 20.0)) if relative.size else None,
    )


def compare(rows: pd.DataFrame, settings: SimulationInputs) -> pd.DataFrame:
    """Add predictions and errors to checked lab rows.

    Model settings (Ergun constants, α, …) come from ``settings``; the bed and
    operating conditions come from each row.
    """
    result = run(batch_inputs(rows, settings))
    out = rows.copy()
    out["dP_predicted_kPa"] = units.pa_to_kpa(result.hydraulics.dp_bed)
    out["dP_error_kPa"] = out["dP_predicted_kPa"] - out["dP_bed_kPa"]
    out["dP_abs_error_kPa"] = out["dP_error_kPa"].abs()
    out["dP_error_pct"] = 100.0 * out["dP_error_kPa"] / out["dP_bed_kPa"]
    out["removal_predicted_pct"] = 100.0 * result.filtration.removal
    out["removal_error_points"] = out["removal_predicted_pct"] - out["removal_pct"]
    return out
