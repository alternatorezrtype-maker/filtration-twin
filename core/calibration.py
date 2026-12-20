"""Fitting model constants to lab data.

Pressure drop and removal are fitted separately, each to its own measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from core import filtration
from core.checks import InputError
from core.lab_data import batch_inputs
from core.simulation import SimulationInputs, run
from core.validation import Metrics, compare, metrics

AB = "ab"
A_ONLY = "a"
POROSITY = "porosity"
HYDRAULIC_FITS = {
    AB: "Ergun constants A and B",
    A_ONLY: "Ergun constant A only (keep B)",
    POROSITY: "Effective porosity (keep A and B)",
}


@dataclass(frozen=True)
class _Spec:
    label: str
    low: float
    high: float
    to_display: float = 1.0


_SPECS = {
    "ergun_a": _Spec("Ergun A", 1.0, 1000.0),
    "ergun_b": _Spec("Ergun B", 0.0, 20.0),
    "hydraulic_porosity_factor": _Spec("Porosity factor", 0.7, 1.3),
    "attachment": _Spec("Attachment efficiency α", 0.001, 1.0),
    "contact_rate": _Spec("Rate constant k (1/min)", 0.001 / 60.0, 50.0 / 60.0, 60.0),
}


@dataclass(frozen=True)
class Parameter:
    """A fitted value with its 95 % confidence interval, in display units."""

    field: str
    label: str
    before: float
    value: float
    low: float
    high: float


@dataclass(frozen=True)
class Fit:
    """Result of one calibration."""

    settings: SimulationInputs  # input settings with the fitted values
    parameters: list[Parameter]
    count: int
    before: Metrics
    after: Metrics
    warnings: list[str]


def _solve(fields: list[str], settings: SimulationInputs,
           residuals: Callable[[SimulationInputs], np.ndarray], count: int):
    """Bounded least squares with 95 % intervals from the Jacobian."""
    if count < len(fields) + 2:
        raise InputError(f"This fit needs at least {len(fields) + 2} usable runs; there are {count}.")
    low = np.array([_SPECS[f].low for f in fields])
    high = np.array([_SPECS[f].high for f in fields])
    start = np.clip([getattr(settings, f) for f in fields], low + 1e-6 * (high - low), high - 1e-6 * (high - low))
    scale = np.maximum(np.abs(start), 1e-3 * (high - low))

    def function(x):
        return residuals(replace(settings, **dict(zip(fields, map(float, x)))))

    solution = least_squares(function, start, bounds=(low, high), x_scale=scale,
                             xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if not solution.success:
        raise InputError("The fit did not converge. Check the data for outliers.")
    freedom = count - len(fields)
    variance = 2.0 * solution.cost / freedom
    scaled = solution.jac * scale
    covariance = np.linalg.pinv(scaled.T @ scaled) * variance
    half = student_t.ppf(0.975, freedom) * np.sqrt(np.diag(covariance)) * scale

    parameters, warnings = [], []
    for i, name in enumerate(fields):
        spec, value = _SPECS[name], float(solution.x[i])
        parameters.append(Parameter(
            name, spec.label, getattr(settings, name) * spec.to_display, value * spec.to_display,
            float(max(value - half[i], spec.low) * spec.to_display),
            float(min(value + half[i], spec.high) * spec.to_display),
        ))
        near = 1e-4 * (spec.high - spec.low)
        if value - spec.low < near or spec.high - value < near:
            warnings.append(f"{spec.label} stopped at the edge of its allowed range, so the model does not "
                            "describe this data well. Check the units and bed properties.")
        elif half[i] > 0.3 * abs(value):
            hint = (" Pressure drop here is almost all viscous. Add runs with higher flow or larger grains, "
                    "or fit A only.") if name == "ergun_b" else " Add more runs, or spread them over a wider range."
            warnings.append(f"{spec.label} is poorly determined (95% interval wider than ±30%).{hint}")
    fitted = replace(settings, **{f: float(v) for f, v in zip(fields, solution.x)})
    return fitted, parameters, warnings


def fit_hydraulics(rows: pd.DataFrame, settings: SimulationInputs, mode: str = AB,
                   relative: bool = True) -> Fit:
    """Fit the pressure-drop model to net bed pressure drop.

    ``relative`` weights every run by its own reading, so small and large
    pressure drops count equally; otherwise errors in kPa are minimised.

    Porosity cannot be fitted together with A and B: raising A or lowering the
    porosity changes the curve in the same way, so the answer would be arbitrary.
    """
    data = rows[rows["dP_bed_kPa"] > 0]
    fields = {AB: ["ergun_a", "ergun_b"], A_ONLY: ["ergun_a"], POROSITY: ["hydraulic_porosity_factor"]}[mode]
    if mode == AB and data["Q_lpm"].nunique() < 2:
        raise InputError("Fitting A and B needs runs at two or more different flow rates.")
    if mode == POROSITY:
        highest = data["porosity"].max() if len(data) else 0.0
        if highest * _SPECS["hydraulic_porosity_factor"].high >= 1.0:
            raise InputError("The porosity in this data is too high for a porosity fit.")
    measured = data["dP_bed_kPa"].to_numpy(float)
    weight = measured if relative else np.full(measured.shape, measured.mean() if measured.size else 1.0)
    batch = batch_inputs(data, settings) if len(data) else None

    def residuals(candidate: SimulationInputs) -> np.ndarray:
        values = replace(batch, **{f: getattr(candidate, f) for f in fields})
        return (run(values).hydraulics.dp_bed / 1000.0 - measured) / weight

    fitted, parameters, warnings = _solve(fields, settings, residuals, len(data))
    return Fit(
        fitted, parameters, len(data),
        metrics(measured, compare(data, settings)["dP_predicted_kPa"]),
        metrics(measured, compare(data, fitted)["dP_predicted_kPa"]),
        warnings,
    )


def fit_filtration(rows: pd.DataFrame, settings: SimulationInputs) -> Fit:
    """Fit α (or k for the contact-time model) to turbidity readings.

    Works on ln(inlet/outlet), where a turbidity error of a given percentage
    has the same weight in every run.
    """
    field = "contact_rate" if settings.filtration_model == filtration.CONTACT_TIME else "attachment"
    data = rows[np.isfinite(rows["log_ratio"])]
    measured = data["log_ratio"].to_numpy(float)
    batch = batch_inputs(data, settings) if len(data) else None

    def residuals(candidate: SimulationInputs) -> np.ndarray:
        values = replace(batch, **{field: getattr(candidate, field)})
        return run(values).filtration.log_removal * np.log(10.0) - measured

    fitted, parameters, warnings = _solve([field], settings, residuals, len(data))
    return Fit(
        fitted, parameters, len(data),
        metrics(data["removal_pct"], compare(data, settings)["removal_predicted_pct"]),
        metrics(data["removal_pct"], compare(data, fitted)["removal_predicted_pct"]),
        warnings,
    )
