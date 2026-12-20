"""Rig build guide: layout, parts, calibration checklist and test procedure."""

from dataclasses import replace
from math import pi

import pandas as pd
import streamlit as st

from core import units
from core.checks import InputError
from core.planner import recommended_sensor_kpa
from core.simulation import run
from ui import charts
from ui.common import equations
from ui.sidebar import sidebar

st.set_page_config(page_title="Rig Build Guide", layout="wide")
design = sidebar()
inputs = design.inputs

st.title("Rig Build Guide")
st.error("**Water and electricity:** use a 12 V supply with its mains adapter well away from and above the rig, plugged into "
         "a residual-current (GFCI/RCD) protected socket. Give every cable a drip loop, keep electronics in a closed box, "
         "fuse the pump supply, and switch off before touching wiring or opening the column.")

st.subheader("Layout")
ink = charts.ink()
st.graphviz_chart(f"""
digraph {{
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.35;
  node [shape=box style="rounded,filled" fillcolor="{charts.palette()[0]}22" color="{ink}" fontcolor="{ink}" fontname="Arial" fontsize=12];
  edge [color="{ink}" fontcolor="{ink}" fontname="Arial" fontsize=11];
  tank [label="Reservoir\\n(stirred)"]; pump [label="Pump"]; valve [label="Needle\\nvalve"]; meter [label="Flow\\nmeter"];
  column [label="Packed column\\n(flow downwards)"]; out [label="Effluent\\ntank"];
  dp [label="Differential\\npressure sensor"]; tin [label="Inlet turbidity\\nsample"]; tout [label="Outlet turbidity\\nsample"];
  tank -> pump -> valve -> meter -> column -> out;
  meter -> tin [style=dashed dir=none]; column -> dp [style=dashed dir=none label="taps above and\\nbelow the bed"]; out -> tout [style=dashed dir=none];
}}
""", width="stretch")

st.subheader("Sizing for the current design")
st.markdown("Based on the sidebar settings. Set the highest flow rate you plan to test.")
top = st.number_input("Highest flow rate (L/min)", 0.01, 20.0,
                      min(20.0, max(0.01, round(units.m3s_to_lpm(inputs.flow) * 3, 3))), 0.1, format="%.3f")
try:
    high = run(replace(inputs, flow=units.lpm_to_m3s(top), porosity=max(0.2, inputs.porosity - 0.04))).hydraulics
except InputError as exc:
    st.error(str(exc))
else:
    reading = units.pa_to_kpa(high.dp_system)
    sensor = recommended_sensor_kpa(reading)
    c1, c2, c3 = st.columns(3)
    c1.metric("Highest expected ΔP", f"{reading:.3g} kPa")
    c1.caption("Assumes the bed packs 0.04 tighter than planned.")
    c2.metric("Sensor range to buy", f"0–{sensor:g} kPa" if sensor else "Above 700 kPa")
    c2.caption("Leaves 30% headroom.")
    c3.metric("Smallest column diameter", f"{units.m_to_cm(10 * inputs.particle_diameter):.2g} cm")
    c3.caption(f"Ten grain diameters. Yours is {units.m_to_cm(inputs.column_diameter):g} cm.")
    if reading < 2:
        st.info("This is a very small pressure difference. A water manometer is a cheap and accurate check here: "
                f"{reading:.2g} kPa is about {high.dp_system / (998 * units.G) * 1000:.0f} mm of water.")

st.subheader("Suggested parts")
st.table(pd.DataFrame([
    ("Clear acrylic tube", "Inner diameter at least 10 times the largest grain; length = bed height plus 15–20 cm"),
    ("Pump", "12 V DC diaphragm pump with speed control; add a small air chamber to smooth the pulses"),
    ("Needle valve", "Fine flow control, after the pump"),
    ("Flow meter", "Rotameter or hall-effect sensor. Check that its range covers your lowest flow"),
    ("Differential pressure sensor", "Wet-wet type, range as sized above, with a bleed valve on each line"),
    ("Support mesh and distributor", "Mesh finer than half the smallest grain; a perforated plate or glass beads spread the inflow"),
    ("Turbidity", "Bench turbidimeter (preferred) or a calibrated sensor"),
    ("Thermometer", "0.5 °C resolution or better"),
    ("Logger (optional)", "Arduino or similar, for live readings on the Data Import & Validation page"),
], columns=["Part", "What to look for"]).set_index("Part"))

st.subheader("Measure the bed porosity")
st.markdown("Use either method on the packed bed. Porosity matters more than any other input.")
area_cm2 = pi * units.m_to_cm(inputs.column_diameter) ** 2 / 4
volume_ml = area_cm2 * units.m_to_cm(inputs.bed_height)
st.caption(f"The current bed occupies {volume_ml:.0f} mL in total.")


def show_porosity(value: float) -> None:
    """Porosity result with a plausibility check."""
    if not 0 < value < 1:
        st.error("This gives an impossible porosity. Check the numbers and the bed size in the sidebar.")
    elif not 0.3 <= value <= 0.6:
        st.warning(f"Porosity = {value:.3f}. This is unusual for a packed bed, so repeat the measurement.")
    else:
        st.success(f"Porosity = {value:.3f}")


left, right = st.columns(2)
with left:
    water = st.number_input("Water needed to fill the bed's gaps (mL)", 0.0, 1e6, 0.0, 1.0)
    st.latex(r"\varepsilon = V_{water}/V_{bed}")
    if water > 0:
        show_porosity(water / volume_ml)
with right:
    mass = st.number_input("Dry mass of media in the bed (g)", 0.0, 1e7, 0.0, 1.0)
    density = st.number_input("Solid density of the media (kg/m³)", 500.0, 8000.0, float(design.media.density_kg_m3), 10.0,
                              key=f"solid_density_{design.media.key}")
    st.latex(r"\varepsilon = 1 - m/(\rho_s V_{bed})")
    if mass > 0:
        show_porosity(1 - mass / (density / 1000 * volume_ml))
    if design.media.key == "activated_carbon":
        st.caption("Dry mass does not suit activated carbon, because its pores fill with water. Use the water method.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Calibration checklist")
    st.markdown("""
- **Flow:** time how long a measured volume takes to collect, at three or more flow rates.
- **Pressure zero:** stop the flow, fill both sensor lines with water, bleed the air, then zero.
- **Pressure span:** compare with a water column; 10.2 cm of water is 1 kPa.
- **Turbidity:** use fresh standards that cover your range, and clean cuvettes.
- **Solids factor:** weigh filtered solids at a few turbidities to get mg/L per NTU.
- **Leaks:** hold the rig at its highest pressure for ten minutes.
""")
with right:
    st.subheader("Test procedure")
    st.markdown("""
1. Run the **empty column** at every planned flow rate and record ΔP.
2. Wash the media. Pack it under water in thin layers, tapping gently.
3. Measure bed height and porosity.
4. **Backwash or flush** until the outlet is clear, then let the bed settle.
5. With **clean water**, step the flow up, then back down. Wait for a steady reading each time.
6. Compare the up and down readings. A gap points to trapped air or a shifting bed.
7. Switch to turbid water and wait at least three bed volumes before sampling inlet and outlet.
8. Record temperature with every run.
9. Flush and **repeat three times**, repacking at least once.
""")

equations()
