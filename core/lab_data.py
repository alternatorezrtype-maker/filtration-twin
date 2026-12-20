"""Reading and checking lab measurements.

Units are written into the column names (``Q_lpm``, ``dP_measured_kPa``) so a
file can never be misread. Only flow and pressure drop are needed; blank bed
properties are filled from the app's current settings or the media library.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from core import simulation, units
from core.checks import InputError
from core.media import CUSTOM_KEY, load_library
from core.simulation import SimulationInputs

# Column name -> description. The first two are required.
SCHEMA = {
    "Q_lpm": "Flow rate, L/min (required; Q_mlpm in mL/min also works)",
    "dP_measured_kPa": "Measured pressure drop, kPa (required; dP_measured_Pa also works)",
    "NTU_in": "Inlet turbidity, NTU",
    "NTU_out": "Outlet turbidity, NTU",
    "run_id": "Any label for the run",
    "media": "silica_sand, gravel, activated_carbon, ceramic_beads, glass_beads or custom",
    "d_p_mm": "Grain diameter, mm",
    "L_cm": "Bed height, cm",
    "D_cm": "Column inner diameter, cm (D_mm also works)",
    "T_C": "Water temperature, °C",
    "porosity": "Measured bed porosity, 0 to 1",
    "sphericity": "Grain sphericity, 0 to 1",
    "dP_baseline_kPa": "Empty-column reading at the same flow, kPa",
    "replicate": "Repeat number",
    "timestamp": "Date and time of the reading",
}
REQUIRED = ("Q_lpm", "dP_measured_kPa")
TEXT_COLUMNS = ("run_id", "media", "replicate", "timestamp")

# Normalised header -> (standard column, multiplier)
_ALIASES = {
    "qlpm": ("Q_lpm", 1.0), "qlmin": ("Q_lpm", 1.0), "flowratelmin": ("Q_lpm", 1.0),
    "qmlpm": ("Q_lpm", 1e-3), "qmlmin": ("Q_lpm", 1e-3), "flowratemlmin": ("Q_lpm", 1e-3),
    "dpmeasuredkpa": ("dP_measured_kPa", 1.0), "measureddpkpa": ("dP_measured_kPa", 1.0),
    "dpmeasuredpa": ("dP_measured_kPa", 1e-3), "measureddppa": ("dP_measured_kPa", 1e-3),
    "ntuin": ("NTU_in", 1.0), "inletturbidityntu": ("NTU_in", 1.0),
    "ntuout": ("NTU_out", 1.0), "outletturbidityntu": ("NTU_out", 1.0),
    "dpmm": ("d_p_mm", 1.0), "lcm": ("L_cm", 1.0), "lmm": ("L_cm", 0.1),
    "dcm": ("D_cm", 1.0), "dmm": ("D_cm", 0.1), "tc": ("T_C", 1.0),
    "porosity": ("porosity", 1.0), "sphericity": ("sphericity", 1.0),
    "dpbaselinekpa": ("dP_baseline_kPa", 1.0), "dpbaselinepa": ("dP_baseline_kPa", 1e-3),
    "runid": ("run_id", 1.0), "media": ("media", 1.0), "material": ("media", 1.0),
    "replicate": ("replicate", 1.0), "timestamp": ("timestamp", 1.0),
}
# Headers that are recognisable but carry no unit.
_NO_UNIT = {
    "q": "Q_lpm or Q_mlpm", "flowrate": "Q_lpm or Q_mlpm", "dpmeasured": "dP_measured_kPa or dP_measured_Pa",
    "dp": "d_p_mm (grain diameter) or dP_measured_kPa (pressure drop)",
    "l": "L_cm or L_mm", "d": "D_cm or D_mm", "t": "T_C",
}


@dataclass(frozen=True)
class LabData:
    """Checked measurements: usable rows, rejected rows and remarks."""

    rows: pd.DataFrame
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _normalise(header: str) -> str:
    text = str(header).replace("Δ", "d").replace("∆", "d").replace("°", "").lower()
    return re.sub(r"[^a-z0-9]", "", text)


def read_csv(content: bytes) -> pd.DataFrame:
    """Read an uploaded CSV, accepting comma or semicolon separators."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise InputError("This file is not a readable text CSV.")
    if not text.strip():
        raise InputError("This file is empty.")
    semicolons = text.lstrip().splitlines()[0].count(";") > 0
    options = dict(sep=";", decimal=",") if semicolons else {}
    try:
        return pd.read_csv(io.StringIO(text), skipinitialspace=True, **options)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise InputError(f"This file could not be read as a CSV: {exc}") from exc


def standardise_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename known headers and convert them to the standard units.

    Raises :class:`InputError` for missing, duplicate or unit-less columns.
    """
    result, unitless = {}, []
    for header in raw.columns:
        key = _normalise(header)
        if key in _NO_UNIT:
            unitless.append(f"'{header}' has no unit; rename it to {_NO_UNIT[key]}")
            continue
        if key not in _ALIASES:
            continue  # extra columns, such as the planner's predictions, are ignored
        name, factor = _ALIASES[key]
        if name in result:
            raise InputError(f"Two columns both give {name}. Keep only one.")
        column = raw[header]
        if factor != 1.0:
            numbers = pd.to_numeric(column, errors="coerce")
            column = (numbers * factor).where(numbers.notna(), column)
        result[name] = column
    if unitless:
        raise InputError("Some columns are unclear. " + "; ".join(unitless) + ".")
    missing = [name for name in REQUIRED if name not in result]
    if missing:
        raise InputError(f"Missing required column: {', '.join(missing)}. Compare your file with the template.")
    return pd.DataFrame(result, index=raw.index)


def fit_baseline(flow_lpm, dp_kpa) -> tuple[float, float]:
    """Fit an empty-column curve dP = c1·Q + c2·Q² (kPa, L/min; c1, c2 >= 0)."""
    q, dp = np.asarray(flow_lpm, dtype=float), np.asarray(dp_kpa, dtype=float)
    ok = np.isfinite(q) & np.isfinite(dp) & (q > 0)
    q, dp = q[ok], dp[ok]
    if np.unique(q).size < 2:
        raise InputError("The empty-column curve needs readings at two or more different flows.")
    if np.any(dp < 0):
        raise InputError("Empty-column readings cannot be negative. Check the sensor zero.")
    (c1, c2), _ = nnls(np.column_stack([q, q**2]), dp)
    return float(c1), float(c2)


def _is_blank(value) -> bool:
    return value is None or (not isinstance(value, str) and pd.isna(value)) or str(value).strip() == ""


def _number(row: pd.Series, name: str) -> float | None:
    value = row.get(name)
    if _is_blank(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InputError(f"{name} is '{value}', which is not a number.") from None
    if not np.isfinite(number):
        raise InputError(f"{name} must be a finite number.")
    return number


def _media_key(value, default: str) -> str:
    if _is_blank(value):
        return default
    wanted = _normalise(value)
    for key, medium in load_library().items():
        if wanted in (_normalise(key), _normalise(medium.name)):
            return key
    raise InputError(f"media '{value}' is not in the library. Use one of: {', '.join(load_library())}.")


def _check_row(row: pd.Series, base: SimulationInputs, base_media: str,
               baseline: tuple[float, float] | None) -> dict:
    key = _media_key(row.get("media"), base_media)
    medium = load_library()[key]
    number = {name: _number(row, name) for name in SCHEMA if name not in TEXT_COLUMNS}
    if number["Q_lpm"] is None:
        raise InputError("Q_lpm is blank.")

    if key == base_media:  # the sidebar describes this material
        bed = {"d_p_mm": units.m_to_mm(base.particle_diameter), "porosity": base.porosity,
               "sphericity": base.sphericity, "contact_factor": base.contact_media_factor}
    else:
        bed = {"d_p_mm": medium.diameter_mm, "porosity": medium.porosity,
               "sphericity": medium.sphericity, "contact_factor": medium.contact_factor}
        if key == CUSTOM_KEY and any(number[n] is None for n in ("d_p_mm", "porosity", "sphericity")):
            raise InputError("a custom material needs d_p_mm, porosity and sphericity.")
    filled = bed | {"L_cm": units.m_to_cm(base.bed_height), "D_cm": units.m_to_cm(base.column_diameter),
                    "T_C": base.temperature_c}
    used = {name: filled[name] if number.get(name) is None else number[name] for name in filled}

    measured, offset = number["dP_measured_kPa"], number["dP_baseline_kPa"]
    if offset is None:
        offset = 0.0 if baseline is None else baseline[0] * number["Q_lpm"] + baseline[1] * number["Q_lpm"] ** 2
    if offset < 0:
        raise InputError("dP_baseline_kPa cannot be negative.")
    ntu_in, ntu_out = number["NTU_in"], number["NTU_out"]
    if (ntu_in is not None and ntu_in < 0) or (ntu_out is not None and ntu_out < 0):
        raise InputError("turbidity cannot be negative.")

    nan = float("nan")
    return {
        "run_id": "" if _is_blank(row.get("run_id")) else str(row["run_id"]),
        "media": key, "Q_lpm": number["Q_lpm"], **used,
        "dP_measured_kPa": nan if measured is None else measured,
        "dP_baseline_kPa": offset,
        "dP_bed_kPa": nan if measured is None else measured - offset,
        "NTU_in": nan if ntu_in is None else ntu_in,
        "NTU_out": nan if ntu_out is None else ntu_out,
        "replicate": "" if _is_blank(row.get("replicate")) else str(row["replicate"]),
        "timestamp": "" if _is_blank(row.get("timestamp")) else str(row["timestamp"]),
    }


def removal_from_turbidity(ntu_in, ntu_out):
    """Measured removal [%] = 100·(in − out)/in.

    Returns NaN where it has no physical meaning: inlet <= 0, or outlet above inlet.
    """
    a, b = np.asarray(ntu_in, dtype=float), np.asarray(ntu_out, dtype=float)
    valid = (a > 0) & (b >= 0) & (b <= a)
    return np.where(valid, 100.0 * (a - b) / np.where(valid, a, 1.0), np.nan)[()]


def batch_inputs(rows: pd.DataFrame, base: SimulationInputs) -> SimulationInputs:
    """Model inputs for all rows at once (arrays), keeping model settings from ``base``."""
    return replace(
        base,
        particle_diameter=units.mm_to_m(rows["d_p_mm"].to_numpy(float)),
        sphericity=rows["sphericity"].to_numpy(float),
        porosity=rows["porosity"].to_numpy(float),
        bed_height=units.cm_to_m(rows["L_cm"].to_numpy(float)),
        column_diameter=units.cm_to_m(rows["D_cm"].to_numpy(float)),
        flow=units.lpm_to_m3s(rows["Q_lpm"].to_numpy(float)),
        temperature_c=rows["T_C"].to_numpy(float),
        contact_media_factor=rows["contact_factor"].to_numpy(float),
    )


def prepare(raw: pd.DataFrame, base: SimulationInputs, base_media: str,
            baseline: tuple[float, float] | None = None) -> LabData:
    """Check every row and work out net pressure drop and measured removal.

    ``baseline`` holds (c1, c2) from :func:`fit_baseline`; a value in the
    ``dP_baseline_kPa`` column takes priority over it.
    """
    table = standardise_columns(raw)
    good, problems, notes, unmeasured = [], [], [], 0
    for position, (_, row) in enumerate(table.iterrows(), start=1):
        if all(_is_blank(v) for v in row):
            continue
        if all(_is_blank(row.get(name)) for name in ("dP_measured_kPa", "NTU_out")):
            unmeasured += 1
            continue
        try:
            checked = _check_row(row, base, base_media, baseline)
            simulation.run(batch_inputs(pd.DataFrame([checked]), base))
        except InputError as exc:
            problems.append(f"Row {position}: {exc}")
        else:
            good.append({"row": position, **checked})
    rows = pd.DataFrame(good)
    if unmeasured:
        notes.append(f"{unmeasured} planned run(s) have no measurements yet and are skipped.")
    if rows.empty:
        return LabData(rows, problems, notes)

    def listed(mask: pd.Series) -> str:
        return ", ".join(str(r) for r in rows.loc[mask, "row"])

    too_low = rows["dP_bed_kPa"] <= 0
    if too_low.any():
        rows.loc[too_low, "dP_bed_kPa"] = np.nan
        notes.append(f"Row {listed(too_low)}: the pressure reading is zero or no higher than the empty column, "
                     "so pressure drop is not used. Check the sensor zero and range.")
    rows["removal_pct"] = removal_from_turbidity(rows["NTU_in"], rows["NTU_out"])
    higher = rows["NTU_out"] > rows["NTU_in"]
    if higher.any():
        notes.append(f"Row {listed(higher)}: outlet turbidity is above the inlet, so no removal is shown. The "
                     "calibration still uses these rows, because dropping them would make the filter look better than it is.")
    zero_out = (rows["NTU_out"] == 0) & (rows["NTU_in"] > 0)
    if zero_out.any():
        notes.append(f"Row {listed(zero_out)}: outlet turbidity is zero, so the calibration skips it. "
                     "Enter the meter's detection limit instead.")
    usable = (rows["NTU_in"] > 0) & (rows["NTU_out"] > 0)
    ratio = rows["NTU_in"].where(usable) / rows["NTU_out"].where(usable)
    rows["log_ratio"] = np.log(ratio)
    return LabData(rows, problems, notes)


def bed_label(row) -> str:
    """Readable description of the packed bed in one row."""
    return (f"{load_library()[row['media']].name}, {row['d_p_mm']:g} mm, {row['L_cm']:g} cm deep, "
            f"{row['D_cm']:g} cm column, ε {row['porosity']:.3g}")
