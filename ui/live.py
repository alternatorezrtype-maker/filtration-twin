"""Live sensor panel for the validation page."""

from __future__ import annotations

import random
import time

import numpy as np
import pandas as pd
import streamlit as st

from core import units
from core.serial_reader import DemoDevice, LiveReader, SensorError, average, list_ports, open_port
from core.simulation import VARIABLES, SimulationInputs, run
from ui import charts, lab
from ui.common import cached_sweep
from ui.sidebar import Design
from ui.store import is_local

DEMO_PORT = "Demo device (made-up readings)"


def _demo_line(inputs: SimulationInputs):
    """Line generator: the current design plus 12 % and sensor noise."""
    result = run(inputs)
    flow, dp = units.m3s_to_lpm(inputs.flow), 1.12 * units.pa_to_kpa(result.hydraulics.dp_bed)
    out = float(result.filtration.effluent_ntu)

    def line() -> str:
        q = flow * random.gauss(1, 0.01)
        return (f"{q:.4f},{dp * q / flow * random.gauss(1, 0.015):.4f},"
                f"{inputs.influent_ntu * random.gauss(1, 0.02):.2f},{out * random.gauss(1, 0.03):.2f}")

    return line


def _disconnect() -> None:
    reader = st.session_state.pop("live_reader", None)
    if reader is not None:
        reader.stop()


def _add_average(values: dict, demo: bool, design: Design) -> None:
    """Append the averaged reading to the lab table."""
    s, i = st.session_state, design.inputs
    row = {
        "run_id": f"{'DEMO-' if demo else ''}LIVE-{time.strftime('%H%M%S')}", "media": design.media.key,
        "Q_lpm": values["flow_lpm"], "dP_measured_kPa": values["dp_kpa"],
        "NTU_in": values["ntu_in"], "NTU_out": values["ntu_out"], "T_C": i.temperature_c,
        "d_p_mm": units.m_to_mm(i.particle_diameter), "L_cm": units.m_to_cm(i.bed_height),
        "D_cm": units.m_to_cm(i.column_diameter), "porosity": i.porosity, "sphericity": i.sphericity,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    row = {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
    # Real readings start a new table rather than being mixed with the demo data.
    old = lab.blank_table(0) if s.get("lab_source") == lab.DEMO and not demo else lab.for_editor(s["lab_current"])
    old = old[old[["Q_lpm", "dP_measured_kPa"]].notna().any(axis=1)]
    new = lab.for_editor(pd.DataFrame([row]))
    lab.set_table(pd.concat([old, new], ignore_index=True) if len(old) else new, lab.DEMO if demo else lab.MINE)


@st.fragment(run_every=1.0)
def _monitor(design: Design) -> None:
    """Readings over the predicted curve; redraws every second."""
    s = st.session_state
    reader: LiveReader | None = s.get("live_reader")
    if reader is None:
        return
    demo = s.get("live_demo", False)
    readings = reader.readings()
    if reader.error:
        st.error(reader.error)
    elif demo:
        st.warning("These readings are made up, to show how the live view works.")
    if not readings:
        st.info("Connected. Waiting for the first reading…" if not reader.ignored else
                f"The device is sending data, but none of its {reader.ignored} lines match the expected format.")
        return

    latest, mean = readings[-1], average(readings)
    cols = st.columns(4)
    cols[0].metric("Flow", f"{latest.flow_lpm:.3g} L/min")
    cols[1].metric("Pressure drop", f"{latest.dp_kpa:.3g} kPa")
    cols[2].metric("Inlet turbidity", "–" if np.isnan(latest.ntu_in) else f"{latest.ntu_in:.3g} NTU")
    cols[3].metric("Outlet turbidity", "–" if np.isnan(latest.ntu_out) else f"{latest.ntu_out:.3g} NTU")

    v = VARIABLES["flow"]
    design_flow = units.m3s_to_lpm(design.inputs.flow)
    recent = pd.DataFrame([vars(r) for r in readings[-60:]])
    top = min(v.high, max(design_flow, recent["flow_lpm"].max()) * 1.5)
    curve = cached_sweep(design.inputs, "flow", v.low, float(f"{max(top, 2 * v.low):.2g}"))
    points = recent.rename(columns={"flow_lpm": "Q_lpm", "dp_kpa": "dp"}).assign(run_id="Live")
    charts.show(lab.overlay(curve, points, "dp_bed_kpa", "dp", title="Live readings on the predicted curve",
                            y_title="Pressure drop (kPa)"), "live_dp")
    st.caption("The last 60 readings, including any fittings loss. The curve uses the sidebar settings.")
    if mean is None:
        st.caption("Collecting readings to average…")
        return
    st.markdown(f"Average of the last 10: **{mean['flow_lpm']:.3g} L/min, {mean['dp_kpa']:.3g} kPa** "
                f"(scatter {mean['flow_lpm_scatter_pct']:.1f}% and {mean['dp_kpa_scatter_pct']:.1f}%)")
    if st.button("Add this average to the table", key="live_add",
                 help="Wait until the scatter is small and steady. Bed properties come from the sidebar."):
        _add_average(mean, demo, design)
        st.rerun()


def panel(design: Design) -> None:
    """Toggle, connection controls and monitor."""
    s = st.session_state
    if not st.toggle("Live sensor readings", key="live_on"):
        _disconnect()
        return
    with st.container(border=True):
        reader = s.get("live_reader")
        if reader is not None and not reader.running and reader.error:
            st.error(reader.error)
            _disconnect()
            reader = None
        if reader is None:
            local = is_local()
            ports = list_ports() if local else []
            c1, c2 = st.columns(2)
            port = c1.selectbox("Device", [*ports, DEMO_PORT])
            baud = c2.selectbox("Speed (baud)", [9600, 19200, 38400, 57600, 115200], disabled=port == DEMO_PORT)
            if not local:
                st.info("Online, the app cannot reach a device plugged into your computer. Run it on your own computer for "
                        "live readings, or try the demo device here.")
            elif not ports:
                st.caption("No serial device was found. Plug in the Arduino and reload the page, or try the demo device.")
            st.caption("Expected line format: `Q_lpm,dP_kPa,NTU_in,NTU_out`, for example `0.203,1.18,19.8,8.4`. "
                       "Turbidity is optional.")
            if st.button("Connect", type="primary"):
                try:
                    device = DemoDevice(_demo_line(design.inputs)) if port == DEMO_PORT else open_port(port, baud)
                except SensorError as exc:
                    st.error(str(exc))
                else:
                    s["live_reader"], s["live_demo"] = LiveReader(device), port == DEMO_PORT
                    st.rerun()
        else:
            st.button("Disconnect", on_click=_disconnect)
            _monitor(design)
