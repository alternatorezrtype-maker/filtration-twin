"""Experiment planner: a test matrix with predictions and rig-limit checks."""

import streamlit as st

from core import planner, units
from core.checks import InputError
from core.media import load_library
from ui import charts
from ui.common import equations
from ui.sidebar import sidebar

st.set_page_config(page_title="Experiment Planner", layout="wide")
design = sidebar()
inputs = design.inputs
library = load_library()

st.title("Experiment Planner")
st.markdown("Choose the levels to test. The plan downloads as a CSV with blank columns for your readings; "
            "fill it in and upload it on the Data Import & Validation page.")

left, right = st.columns(2)
with left:
    st.subheader("What to test")
    media = st.multiselect("Materials", list(library), [design.media.key], format_func=lambda k: library[k].name)
    flows_text = st.text_input("Flow rates (L/min)", "0.1, 0.2, 0.3, 0.45, 0.6")
    heights_text = st.text_input("Bed heights (cm)", f"{units.m_to_cm(inputs.bed_height):g}")
    own_sizes = st.toggle("Use each material's default grain size", True)
    sizes_text = st.text_input("Grain sizes (mm)", f"{units.m_to_mm(inputs.particle_diameter):g}", disabled=own_sizes)
    replicates = st.number_input("Repeats", 1, 10, 3, help="Three is a good minimum for seeing the scatter.")
    up_and_down = st.toggle("Step the flow up, then back down", True,
                            help="Different readings on the way down reveal trapped air, bed settling or clogging.")
with right:
    st.subheader("What the rig can handle")
    limits = planner.RigLimits(
        pump_flow_lpm=st.number_input("Pump maximum flow (L/min)", 0.01, 100.0, 3.0, 0.5),
        pump_pressure_kpa=st.number_input("Pump maximum pressure (kPa)", 0.1, 2000.0, 100.0, 10.0),
        sensor_min_kpa=st.number_input("Smallest pressure drop the sensor resolves well (kPa)", 0.0, 100.0, 0.05, 0.01,
                                       format="%.3f", help="About ten times the sensor's error is a sensible choice."),
        sensor_max_kpa=st.number_input("Sensor maximum (kPa)", 0.1, 2000.0, 10.0, 1.0),
    )
    st.caption("The fittings loss from the sidebar is included when checking the pump and the sensor maximum.")

try:
    plan = planner.test_matrix(
        inputs, design.media.key, media,
        None if own_sizes else planner.parse_levels(sizes_text, "Grain sizes"),
        planner.parse_levels(heights_text, "Bed heights"), planner.parse_levels(flows_text, "Flow rates"),
        int(replicates), limits, up_and_down,
    )
except InputError as exc:
    st.error(str(exc))
    st.stop()

st.subheader("Test plan")
flagged = plan[plan["check"] != "OK"]
cols = st.columns(3)
cols[0].metric("Runs", len(plan))
cols[1].metric("Runs with a warning", len(flagged))
highest = plan["predicted_dP_kPa"].max()
if highest == highest:  # not NaN
    total = float(highest) + units.pa_to_kpa(inputs.extra_loss)
    size = planner.recommended_sensor_kpa(total)
    cols[2].metric("Suggested sensor range", f"0–{size:g} kPa" if size else "Above 700 kPa")
    cols[2].caption(f"Highest expected reading: {total:.3g} kPa")
if len(flagged):
    st.warning(f"{len(flagged)} of {len(plan)} runs are outside what the rig handles well. See the last column.")

st.dataframe(plan.dropna(axis=1, how="all"), hide_index=True, width="stretch")
st.download_button("Download test plan (CSV)", plan.to_csv(index=False).encode("utf-8-sig"),
                   file_name="test_plan.csv", mime="text/csv", type="primary")
st.markdown("**Columns to fill in during the test:** `dP_measured_kPa`, `NTU_in`, `NTU_out`, `T_C` and `timestamp`. "
            "Fill `dP_baseline_kPa` from the empty-column run at the same flow. Replace `porosity` with your measured value.")

unique = plan.drop_duplicates(["media", "d_p_mm", "L_cm", "Q_lpm"]).dropna(subset=["predicted_dP_kPa"])
beds = unique.groupby(["media", "d_p_mm", "L_cm"], sort=False).ngroups
if 1 <= beds <= 6 and unique["Q_lpm"].nunique() > 1:
    wide = unique.assign(bed=[f"{library[m].name} {d:g} mm, {h:g} cm"
                              for m, d, h in zip(unique["media"], unique["d_p_mm"], unique["L_cm"])])
    wide = wide.pivot(index="Q_lpm", columns="bed", values="predicted_dP_kPa").reset_index()
    names = {c: c for c in wide.columns if c != "Q_lpm"}
    charts.show(charts.lines(wide, "Q_lpm", names, title="Expected pressure drop (log scale)",
                             x_title="Flow rate (L/min)", y_title="Pressure drop (kPa)", log_y=True), "plan_dp")

equations()
