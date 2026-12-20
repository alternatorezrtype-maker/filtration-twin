"""Lab data shared by the validation and calibration pages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import lab_data
from core.checks import InputError
from core.media import load_library
from core.sample_data import SAMPLE_PATH
from core.validation import Metrics
from ui import charts
from ui.sidebar import Design

DEMO = "synthetic demo data"
MINE = "your own data"

_SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "star"]
EDITOR_COLUMNS = ["run_id", "media", "Q_lpm", "dP_measured_kPa", "dP_baseline_kPa", "NTU_in", "NTU_out",
                  "T_C", "d_p_mm", "L_cm", "D_cm", "porosity", "sphericity", "replicate", "timestamp"]


def blank_table(rows: int = 8) -> pd.DataFrame:
    """Empty table with every column of the import format."""
    return pd.DataFrame({
        c: pd.Series([None] * rows, dtype="object" if c in lab_data.TEXT_COLUMNS else "float64")
        for c in EDITOR_COLUMNS
    })


def set_table(table: pd.DataFrame, source: str) -> None:
    """Replace the shared lab table and start a fresh editor."""
    s = st.session_state
    s["lab_table"], s["lab_current"], s["lab_source"] = table, table, source
    s["lab_version"] = s.get("lab_version", 0) + 1


def ensure_table() -> None:
    """Load the demo data on first use."""
    if "lab_table" not in st.session_state:
        set_table(pd.read_csv(SAMPLE_PATH), DEMO)


def for_editor(raw: pd.DataFrame) -> pd.DataFrame:
    """Arrange an imported table for editing: standard names and column types."""
    table = lab_data.standardise_columns(raw).dropna(how="all").reset_index(drop=True)
    for column in EDITOR_COLUMNS:
        if column not in table:
            table[column] = None
        if column in lab_data.TEXT_COLUMNS:
            table[column] = [None if pd.isna(v) else str(v) for v in table[column]]
        else:
            numbers = pd.to_numeric(table[column], errors="coerce")
            bad = table[column].notna() & numbers.isna() & (table[column].astype(str).str.strip() != "")
            if bad.any():
                row = int(np.flatnonzero(bad)[0])
                raise InputError(f"Row {row + 1}: {column} is '{table[column].iloc[row]}', which is not a number.")
            table[column] = numbers.astype(float)
    return table[EDITOR_COLUMNS]


def checked(design: Design) -> lab_data.LabData | None:
    """Check the shared table; shows messages and returns None if unusable."""
    ensure_table()
    s = st.session_state
    try:
        data = lab_data.prepare(s["lab_current"], design.inputs, design.media.key, s.get("lab_baseline"))
    except InputError as exc:
        st.error(str(exc))
        return None
    if data.problems:
        shown = data.problems[:8]
        more = f"\n- …and {len(data.problems) - 8} more" if len(data.problems) > 8 else ""
        st.error("These rows are left out:\n" + "\n".join(f"- {p}" for p in shown) + more)
    for note in data.notes:
        st.warning(note)
    if data.rows.empty:
        st.info("There are no usable measurements yet. Enter flow and pressure drop for at least one run.")
        return None
    return data


def demo_banner() -> None:
    """Make clear when results come from the synthetic demo data."""
    ensure_table()
    if st.session_state.get("lab_source") == DEMO:
        st.warning("You are looking at synthetic demo data, not lab measurements. "
                   "Use the Data Import & Validation page to enter or upload your own readings.")


def metric_table(items: dict[str, Metrics], unit: str) -> pd.DataFrame:
    """Metrics side by side, with a dash where a value is undefined."""
    def text(value, pattern):
        return "–" if value is None else pattern.format(value)

    return pd.DataFrame({
        "Metric": ["Runs", f"MAE ({unit})", f"RMSE ({unit})", f"Bias ({unit})", "MAPE (%)", "R²",
                   "Within ±10%", "Within ±20%"],
        **{name: [str(m.count), text(m.mae, "{:.3g}"), text(m.rmse, "{:.3g}"), text(m.bias, "{:+.3g}"),
                  text(m.mape, "{:.1f}"), text(m.r2, "{:.3f}"), text(m.within_10, "{:.0f}%"),
                  text(m.within_20, "{:.0f}%")] for name, m in items.items()},
    })


def _points(fig: go.Figure, df: pd.DataFrame, x: str, y: str) -> None:
    """One marker style per material; colour and shape stay with the material."""
    library = load_library()
    for i, (key, medium) in enumerate(library.items()):
        part = df[df["media"] == key]
        if part.empty:
            continue
        fig.add_scatter(
            x=part[x], y=part[y], mode="markers", name=medium.name, text=part["run_id"],
            marker=dict(size=9, symbol=_SYMBOLS[i], color=charts.palette()[i],
                        line=dict(width=1, color=charts.surface())),
            hovertemplate="%{text}<br>%{x:.3g}, %{y:.3g}<extra>" + medium.name + "</extra>",
        )


def parity(df: pd.DataFrame, measured: str, predicted: str, *, title: str, unit: str, log: bool) -> go.Figure:
    """Predicted against measured, with ±10 % and ±20 % bands."""
    df = df[np.isfinite(df[measured]) & np.isfinite(df[predicted])]
    if log:
        df = df[(df[measured] > 0) & (df[predicted] > 0)]
    fig = go.Figure()
    if df.empty:
        return fig
    top = float(df[[measured, predicted]].to_numpy().max()) * (1.4 if log else 1.08)
    low = float(df[[measured, predicted]].to_numpy().min()) / 1.4 if log else 0.0
    line = np.geomspace(low, top, 50) if log else np.linspace(low, top, 50)
    ink = charts.ink()
    for share, opacity in ((0.2, 0.07), (0.1, 0.10)):
        fig.add_scatter(x=np.concatenate([line, line[::-1]]),
                        y=np.concatenate([line * (1 + share), line[::-1] * (1 - share)]),
                        fill="toself", mode="none", fillcolor=charts.with_alpha(ink, opacity),
                        name=f"±{share:.0%}", hoverinfo="skip")
    fig.add_scatter(x=line, y=line, mode="lines", line=dict(color=ink, width=1.5, dash="dot"),
                    name="Perfect match", hoverinfo="skip")
    _points(fig, df, measured, predicted)
    charts.layout(fig, title, f"Measured ({unit})", f"Predicted ({unit})", 460)
    charts.legend_below(fig)
    if log:
        ticks = charts.log_ticks(np.array([low, top]))
        axis = dict(type="log", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks], range=np.log10([low, top]))
    else:
        axis = dict(range=[low, top])
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def residuals(df: pd.DataFrame, y: str, *, title: str, y_title: str) -> go.Figure:
    """Prediction error against flow rate."""
    df = df[np.isfinite(df[y])]
    fig = go.Figure()
    _points(fig, df, "Q_lpm", y)
    fig.add_hline(y=0, line=dict(color=charts.ink(), width=1.5, dash="dot"))
    charts.layout(fig, title, "Flow rate (L/min)", y_title, 460)
    charts.legend_below(fig)
    return fig


def pareto(cloud: pd.DataFrame, front: pd.DataFrame, marks: dict[str, tuple[float, float]],
           target: float | None) -> go.Figure:
    """Energy against removal: all designs, the best front, and named designs."""
    fig, ink = go.Figure(), charts.ink()
    fig.add_scatter(x=cloud["energy_Wh_m3"], y=cloud["removal_pct"], mode="markers", name="Other designs",
                    marker=dict(size=4, color=charts.with_alpha(ink, 0.15)), hoverinfo="skip")
    fig.add_scatter(x=front["energy_Wh_m3"], y=front["removal_pct"], mode="lines", showlegend=False,
                    line=dict(color=charts.with_alpha(ink, 0.5), width=1.5), hoverinfo="skip")
    for i, (key, medium) in enumerate(load_library().items()):
        part = front[front["media"] == key]
        if part.empty:
            continue
        fig.add_scatter(
            x=part["energy_Wh_m3"], y=part["removal_pct"], mode="markers", name=f"Front: {medium.name}",
            marker=dict(size=8, symbol=_SYMBOLS[i], color=charts.palette()[i]),
            customdata=part[["d_p_mm", "L_cm", "Q_lpm", "dP_kPa"]],
            hovertemplate="%{y:.1f}% at %{x:.3g} Wh/m³<br>%{customdata[0]:.3g} mm, %{customdata[1]:.3g} cm, "
                          "%{customdata[2]:.3g} L/min, %{customdata[3]:.3g} kPa<extra>" + medium.name + "</extra>")
    for (name, (x, y)), symbol in zip(marks.items(), ("circle", "star")):
        fig.add_scatter(x=[x], y=[y], mode="markers+text", name=name, text=[f"<b>{name}</b>"], textposition="bottom right",
                        textfont=dict(color=ink),
                        showlegend=False,
                        marker=dict(size=18 if symbol == "star" else 13, symbol=symbol, color=ink,
                                    line=dict(width=2, color=charts.surface())),
                        hovertemplate="%{y:.1f}% at %{x:.3g} Wh/m³<extra>" + name + "</extra>")
    if target is not None:
        fig.add_hline(y=target, line=dict(color=ink, width=1.5, dash="dot"), annotation_text="Removal target",
                      annotation_position="top left")
    charts.layout(fig, "Energy vs. estimated removal (log energy scale)", "Energy (Wh/m³)", "Estimated removal (%)", 520)
    charts.legend_below(fig)
    ticks = charts.log_ticks(np.append(cloud["energy_Wh_m3"], [x for x, _ in marks.values()]))
    fig.update_xaxes(type="log", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks])
    return fig


def overlay(curve: pd.DataFrame, points: pd.DataFrame, curve_y: str, point_y: str, *,
            title: str, y_title: str) -> go.Figure:
    """Measured points on top of the predicted curve for one bed."""
    points = points[np.isfinite(points[point_y])]
    fig = charts.lines(curve, "flow", {curve_y: "Predicted"}, title=title, x_title="Flow rate (L/min)",
                       y_title=y_title)
    fig.update_traces(showlegend=True)
    fig.add_scatter(x=points["Q_lpm"], y=points[point_y], mode="markers", name="Measured", text=points["run_id"],
                    marker=dict(size=9, color=charts.palette()[1], line=dict(width=1, color=charts.surface())),
                    hovertemplate="%{text}: %{y:.4g}<extra></extra>")
    fig.update_layout(hovermode="closest")
    return fig
