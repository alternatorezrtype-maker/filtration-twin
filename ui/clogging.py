"""Optional clogging section of the Simulator page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core import clogging
from core.checks import InputError
from ui import charts
from ui.sidebar import Design


@st.cache_data(show_spinner="Simulating the run…", max_entries=30)
def _simulate(inputs, mgl_per_ntu, hours, capacity, deposit_density):
    return clogging.simulate(inputs, mgl_per_ntu, hours, capacity, deposit_density)


def _when(hours: float | None, run: float) -> str:
    if hours == 0:
        return "already at the start"
    return f"after {hours:.3g} h" if hours is not None else f"not within {run:g} h"


def section(design: Design) -> None:
    """Head loss and effluent over a filter run."""
    st.subheader("Clogging over time")
    if not st.toggle("Include clogging", key="clog_on",
                     help="Links the removal model to pressure drop. Everything above assumes a clean bed."):
        st.caption("Off: all results above are for a clean bed.")
        return
    st.warning("This is a rough, uncalibrated model. The deposit capacity and density below are assumptions; "
               "fit them to a long run on your own rig.")
    c = st.columns(5)
    hours = c[0].number_input("Run time (h)", 0.1, 1000.0, 24.0, 1.0)
    capacity = c[1].number_input("Deposit capacity σᵤ (kg/m³)", 0.1, 100.0, 5.0, 0.5,
                                 help="Dry solids one cubic metre of bed can hold before it stops capturing.")
    density = c[2].number_input("Deposit density (kg/m³)", 5.0, 1500.0, 50.0, 5.0,
                                help="Dry solids per volume of wet deposit. Loose flocs are light; packed clay is denser.")
    dp_limit = c[3].number_input("Stop at pressure drop (kPa)", 0.01, 1000.0, 5.0, 0.5)
    ntu_limit = c[4].number_input("Stop at effluent (NTU)", 0.01, 1000.0, 10.0, 0.5)
    try:
        result = _simulate(design.inputs, design.mgl_per_ntu, hours, capacity, density)
    except InputError as exc:
        st.error(str(exc))
        return

    dp_time = clogging.time_to_reach(result.hours, result.dp_kpa, dp_limit)
    ntu_time = clogging.time_to_reach(result.hours, result.effluent_ntu, ntu_limit)
    c = st.columns(3)
    c[0].metric("Pressure drop", f"{result.dp_kpa[0]:.3g} → {result.dp_kpa[-1]:.3g} kPa")
    c[0].caption(f"Reaches {dp_limit:g} kPa: {_when(dp_time, hours)}")
    c[1].metric("Effluent", f"{result.effluent_ntu[0]:.3g} → {result.effluent_ntu[-1]:.3g} NTU")
    c[1].caption(f"Reaches {ntu_limit:g} NTU: {_when(ntu_time, hours)}")
    times = [t for t in (dp_time, ntu_time) if t is not None]
    c[2].metric("First limit reached", _when(min(times), hours).capitalize() if times else f"After more than {hours:g} h")

    series = pd.DataFrame({"hours": result.hours, "dp": result.dp_kpa, "ntu": result.effluent_ntu})
    profile = pd.DataFrame({"depth": result.depth_cm, "deposit": result.deposit, "porosity": result.porosity})
    left, middle, right = st.columns(3)
    with left:
        charts.show(charts.lines(series, "hours", {"dp": "Pressure drop"}, title="Pressure drop over time",
                                 x_title="Time (h)", y_title="Pressure drop (kPa)"), "clog_dp")
    with middle:
        charts.show(charts.lines(series, "hours", {"ntu": "Effluent"}, title="Effluent over time",
                                 x_title="Time (h)", y_title="Effluent (NTU)"), "clog_ntu")
    with right:
        charts.show(charts.lines(profile, "depth", {"deposit": "Deposit"}, title="Deposit in the bed at the end",
                                 x_title="Depth from inlet (cm)", y_title="Deposit (kg/m³)"), "clog_deposit")
    charts.table(series.rename(columns={"hours": "Time (h)", "dp": "Pressure drop (kPa)", "ntu": "Effluent (NTU)"}),
                 "clogging_run", label="Clogging data")
