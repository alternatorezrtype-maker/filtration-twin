"""Parametric sweeps: vary one or two inputs, hold the rest at the sidebar values."""

import streamlit as st

from core.checks import InputError
from core.simulation import OUTPUTS, VARIABLES
from ui import charts
from ui.common import cached_grid, cached_sweep, equations
from ui.sidebar import media_title, sidebar

st.set_page_config(page_title="Parametric Sweeps", layout="wide")
design = sidebar()
inputs, result = design.inputs, design.result

st.title("Parametric Sweeps")
st.caption(f"{media_title(design)}. Everything you do not sweep stays at its sidebar value.")


def current(field: str) -> float:
    """Current value in display units."""
    return getattr(inputs, field) * VARIABLES[field].to_display


def range_inputs(field: str, container, prefix: str) -> tuple[float, float]:
    """Minimum and maximum boxes with sensible defaults for this design."""
    v, now = VARIABLES[field], current(field)
    if field == "temperature_c":
        low, high = v.low, v.high
    elif field == "porosity":
        low, high = 0.30, 0.60
    else:
        low, high = max(v.low, now * 0.3), min(v.high, now * 3.0)
    a, b = container.columns(2)
    key = f"{prefix}_{field}"
    low = a.number_input(f"Minimum {v.unit}".strip(), v.low, v.high, float(f"{low:.3g}"), key=f"{key}_lo", format="%.3f")
    high = b.number_input(f"Maximum {v.unit}".strip(), v.low, v.high, float(f"{high:.3g}"), key=f"{key}_hi", format="%.3f")
    return low, high


one, two = st.tabs(["One variable", "Two variables (map)"])

with one:
    pick, limits = st.columns(2)
    field = pick.selectbox("Variable to sweep", list(VARIABLES), format_func=lambda k: VARIABLES[k].label)
    low, high = range_inputs(field, limits, "one")
    variable = VARIABLES[field]
    try:
        df = cached_sweep(inputs, field, low, high)
    except InputError as exc:
        st.error(str(exc))
    else:
        now = current(field)
        df = df.assign(power_mw=df["power_shaft_w"] * 1000)
        values = {
            "dp_bed_kpa": result.hydraulics.dp_bed / 1000,
            "power_mw": result.hydraulics.power_shaft * 1000,
            "removal_pct": 100 * result.filtration.removal,
        }
        titles = {"dp_bed_kpa": "Pressure drop (kPa)", "power_mw": "Pump input power (mW)",
                  "removal_pct": "Estimated removal (%)"}
        for column, (output, title) in zip(st.columns(3), titles.items()):
            with column:
                charts.show(charts.lines(
                    df, field, {output: title}, title=title.split(" (")[0], x_title=variable.title, y_title=title,
                    point=(now, values[output]) if low <= now <= high else None,
                ), f"sweep_{field}_{output}")
        charts.table(df.drop(columns="power_mw").rename(columns=OUTPUTS | {field: variable.title}), f"sweep_{field}")

with two:
    c1, c2, c3 = st.columns(3)
    fields = list(VARIABLES)
    x_field = c1.selectbox("Horizontal axis", fields, 0, format_func=lambda k: VARIABLES[k].label)
    y_field = c2.selectbox("Vertical axis", fields, 1, format_func=lambda k: VARIABLES[k].label)
    map_outputs = ["dp_bed_kpa", "removal_pct", "power_shaft_w"]
    output = c3.selectbox("Colour shows", map_outputs, format_func=OUTPUTS.get)
    x_low, x_high = range_inputs(x_field, c1, "mapx")
    y_low, y_high = range_inputs(y_field, c2, "mapy")
    try:
        grid = cached_grid(inputs, x_field, x_low, x_high, y_field, y_low, y_high, output)
    except InputError as exc:
        st.error(str(exc))
    else:
        x_now, y_now = current(x_field), current(y_field)
        inside = x_low <= x_now <= x_high and y_low <= y_now <= y_high
        vx, vy = VARIABLES[x_field], VARIABLES[y_field]
        log_color = output != "removal_pct"
        charts.show(charts.heatmap(
            grid, title=OUTPUTS[output] + (", logarithmic colour scale" if log_color else ""),
            x_title=vx.title, y_title=vy.title, z_title=OUTPUTS[output], log_color=log_color,
            point=(x_now, y_now) if inside else None,
        ), f"map_{x_field}_{y_field}_{output}")
        long = grid.rename_axis(index=vy.title, columns=vx.title).stack().rename(OUTPUTS[output]).reset_index()
        charts.table(long, f"map_{x_field}_{y_field}_{output}")

equations()
