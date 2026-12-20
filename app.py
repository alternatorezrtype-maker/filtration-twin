"""Home page. Start the app with ``streamlit run app.py``."""

import streamlit as st

from core import units
from ui.common import equations, format_power, format_pressure
from ui.sidebar import media_title, sidebar

st.set_page_config(page_title="Packed-Bed Filtration Twin", layout="wide")
design = sidebar()
h, f = design.result.hydraulics, design.result.filtration

st.title("Packed-Bed Filtration Digital Twin")
st.markdown(
    "Predict how a small packed-bed water filter will behave before you run it in the lab. "
    "Set the material, column and flow in the sidebar; the settings carry across all pages."
)

st.subheader("Current design")
st.markdown(
    f"{media_title(design)}, {units.m_to_mm(design.inputs.particle_diameter):g} mm grains, "
    f"{units.m_to_cm(design.inputs.bed_height):g} cm deep in a "
    f"{units.m_to_cm(design.inputs.column_diameter):g} cm column, "
    f"at {units.m3s_to_lpm(design.inputs.flow):.3g} L/min."
)
c1, c2, c3 = st.columns(3)
c1.metric("Pressure drop", format_pressure(h.dp_bed))
c2.metric("Pump input power", format_power(h.power_shaft))
c3.metric("Estimated removal", f"{100 * f.removal:.1f}%")
if design.removal_calibrated:
    st.caption(f"Removal uses the calibrated profile '{design.profile.name}' ({design.profile.source}).")
else:
    st.caption("Removal is an estimate until it is calibrated with your own turbidity measurements.")

st.subheader("Pages")
st.page_link("pages/1_Simulator.py", label="**Simulator:** all outputs, five charts and an uncertainty analysis")
st.page_link("pages/2_Parametric_Sweeps.py", label="**Parametric Sweeps:** vary one or two inputs and see the trend")
st.page_link("pages/3_Media_Comparison.py", label="**Media Comparison:** all five materials under the same conditions")
st.page_link("pages/4_Experiment_Planner.py", label="**Experiment Planner:** build a test matrix and check it against your pump and sensor")
st.page_link("pages/5_Data_Import_Validation.py", label="**Data Import & Validation:** compare lab readings with the predictions")
st.page_link("pages/6_Model_Calibration.py", label="**Model Calibration:** fit the models to your rig and save a profile")
st.page_link("pages/7_Optimization.py", label="**Optimization:** find the best design within your limits")
st.page_link("pages/8_Rig_Build_Guide.py", label="**Rig Build Guide:** parts, sensor sizing, calibration and test procedure")

equations()
