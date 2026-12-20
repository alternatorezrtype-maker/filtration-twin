"""Find the best design within limits, and show the energy/removal trade-off."""

import pandas as pd
import streamlit as st

from core import optimization, simulation, units
from core.checks import InputError
from core.media import load_library, standard_media
from core.optimization import MAX_REMOVAL, OBJECTIVES, Goal, SearchSpace
from ui import charts, lab
from ui.common import equations, format_power, format_pressure
from ui.sidebar import media_title, sidebar

st.set_page_config(page_title="Optimization", layout="wide")
design = sidebar()
inputs = design.inputs
library = load_library()
s = st.session_state


@st.cache_data(show_spinner="Searching for the best design…", max_entries=50)
def search(base, base_media, media, goal, space):
    """Cached :func:`core.optimization.optimize`."""
    return optimization.optimize(base, base_media, media, goal, space)


@st.cache_data(show_spinner="Mapping the trade-off…", max_entries=50)
def trade_off(base, base_media, media, goal, space):
    """Cached :func:`core.optimization.pareto`."""
    return optimization.pareto(base, base_media, media, goal, space)


st.title("Optimization")
st.markdown("Set your targets and the range you can build. The app searches for the best design.")
if design.profile:
    st.success(f"Using the calibrated rig profile '{design.profile.name}' ({design.profile.source}).")
else:
    st.info("Using uncalibrated constants. Choose a rig profile in the sidebar to optimize for your own rig.")

left, middle, right = st.columns(3, gap="large")
with left:
    st.subheader("Targets")
    objective = st.selectbox("Goal", list(OBJECTIVES), format_func=OBJECTIVES.get)
    min_removal = st.number_input("Minimum removal (%)", 0.0, 99.99, 0.0 if objective == MAX_REMOVAL else 80.0, 1.0,
                                  key=f"opt_removal_{objective == MAX_REMOVAL}",
                                  help="The search stops right at this value, so add a margin for safety.")
    max_dp = st.number_input("Maximum pressure drop across the bed (kPa)", 0.001, 2000.0, 5.0, 0.5)
with middle:
    st.subheader("Operation")
    flow_now = units.m3s_to_lpm(inputs.flow)
    flow_low = st.number_input("Target flow rate (L/min)", 0.005, 20.0, float(f"{flow_now:.4g}"), 0.05, format="%.3f",
                               key=f"opt_flow_{flow_now:.4g}")
    vary_flow = st.toggle("Allow a higher flow rate")
    flow_high = st.number_input("Highest flow rate (L/min)", flow_low, 20.0, min(20.0, flow_low * 3), 0.1,
                                format="%.3f") if vary_flow else flow_low
    if vary_flow:
        st.caption("The target is then the minimum. Faster flow costs energy and removal in these models, so the "
                   "search normally picks the minimum.")
with right:
    st.subheader("What can change")
    default = [m.key for m in standard_media()]
    if design.media.key not in default:
        default.append(design.media.key)
    media = st.multiselect("Materials", list(library), default, format_func=lambda k: library[k].name,
                           key=f"opt_media_{len(default)}")
    vary_height = st.toggle("Bed height", True)
    if vary_height:
        a, b = st.columns(2)
        heights = (a.number_input("Lowest (cm)", 1.0, 300.0, 10.0, 5.0), b.number_input("Highest (cm)", 1.0, 300.0, 60.0, 5.0))
    else:
        heights = (units.m_to_cm(inputs.bed_height),) * 2
    size_mode = st.selectbox("Grain size", ["Each material's typical range", "My own range", "Keep the sidebar value"])
    if size_mode == "My own range":
        a, b = st.columns(2)
        sizes = (units.mm_to_m(a.number_input("Smallest (mm)", 0.05, 20.0, 0.4, 0.1)),
                 units.mm_to_m(b.number_input("Largest (mm)", 0.05, 20.0, 2.0, 0.1)))
    else:
        sizes = (inputs.particle_diameter,) * 2 if size_mode == "Keep the sidebar value" else None
st.caption("The column must stay at least 10 grains wide, so large grains are left out of narrow columns. "
           "The sidebar material keeps its edited porosity and shape; the others use library values.")

goal = Goal(objective, min_removal or None, max_dp)
space = SearchSpace((units.cm_to_m(heights[0]), units.cm_to_m(heights[1])),
                    (units.lpm_to_m3s(flow_low), units.lpm_to_m3s(flow_high)), sizes)
try:
    outcome = search(inputs, design.media.key, media, goal, space)
    table = trade_off(inputs, design.media.key, media, goal, space)
except InputError as exc:
    st.error(str(exc))
    equations()
    st.stop()


def apply_best() -> None:
    """Copy the best design to the sidebar."""
    best = outcome.best
    s["media"] = best.media
    s["d_p_mm"] = units.m_to_mm(best.inputs.particle_diameter)
    s["porosity"], s["sphericity"] = best.inputs.porosity, best.inputs.sphericity
    s["media_factor"] = best.inputs.contact_media_factor
    if best.media != design.media.key:
        s["solid_density"] = library[best.media].density_kg_m3
    s["height_cm"] = units.m_to_cm(best.inputs.bed_height)
    s["flow_unit"], s["flow_lpm"] = "L/min", units.m3s_to_lpm(best.inputs.flow)


st.subheader("Best design")
best = outcome.best
if best is None:
    st.error("No design meets these targets. What limits each material:\n"
             + "\n".join(f"- **{library[k].name}:** {why}" for k, why in outcome.failures.items())
             + "\n\nTry a lower removal target, a higher pressure limit, a deeper bed or a lower flow rate.")
else:
    h, f = best.result.hydraulics, best.result.filtration
    c = st.columns([2, 1, 1, 1])
    c[0].metric("Material", library[best.media].name)
    c[1].metric("Grain size", f"{units.m_to_mm(best.inputs.particle_diameter):.3g} mm")
    c[2].metric("Bed height", f"{units.m_to_cm(best.inputs.bed_height):.3g} cm")
    c[3].metric("Flow rate", f"{units.m3s_to_lpm(best.inputs.flow):.3g} L/min")
    now_h, now_f = design.result.hydraulics, design.result.filtration
    st.dataframe(pd.DataFrame({
        "Result": ["Estimated removal", "Pressure drop", "Pump input power", "Energy per m³"],
        "Best design": [f"{100 * f.removal:.1f}%", format_pressure(h.dp_bed), format_power(h.power_shaft),
                        f"{1000 * h.specific_energy_kwh_m3:.3g} Wh/m³"],
        f"Sidebar design ({media_title(design)})": [
            f"{100 * now_f.removal:.1f}%", format_pressure(now_h.dp_bed), format_power(now_h.power_shaft),
            f"{1000 * now_h.specific_energy_kwh_m3:.3g} Wh/m³"],
    }), hide_index=True, width="stretch")
    if best.at_bounds:
        st.info(f"The best design uses the {' and the '.join(best.at_bounds)} you allowed. "
                "A wider range might give a better result.")
    for note in simulation.warnings(best.inputs, best.result):
        st.warning(note)
    if design.upflow:
        density = design.solid_density if best.media == design.media.key else library[best.media].density_kg_m3
        if note := simulation.upflow_warning(best.inputs, density):
            st.warning(note)
    if design.profile is None or best.media not in design.profile.filtration_media:
        st.caption("Removal for this material is uncalibrated. Test the design on the rig before relying on it.")
    st.button("Use this design in the sidebar", type="primary", on_click=apply_best)

    st.markdown("**Best design for each material**")
    per_media = pd.DataFrame([{
        "Material": library[c.media].name,
        "Grain size (mm)": units.m_to_mm(c.inputs.particle_diameter),
        "Bed height (cm)": units.m_to_cm(c.inputs.bed_height),
        "Flow rate (L/min)": units.m3s_to_lpm(c.inputs.flow),
        "Estimated removal (%)": 100 * c.result.filtration.removal,
        "Pressure drop (kPa)": units.pa_to_kpa(c.result.hydraulics.dp_bed),
        "Pump input power (mW)": 1000 * c.result.hydraulics.power_shaft,
        "Energy (Wh/m³)": 1000 * c.result.hydraulics.specific_energy_kwh_m3,
    } for c in outcome.candidates])
    st.dataframe(per_media, hide_index=True, width="stretch", column_config={
        k: st.column_config.NumberColumn(format="%.3g") for k in per_media.select_dtypes("number")})
    st.download_button("Download CSV", per_media.to_csv(index=False).encode("utf-8-sig"),
                       file_name="best_designs.csv", mime="text/csv")
    for key, why in outcome.failures.items():
        st.caption(f"{library[key].name} has no suitable design: {why}")

st.subheader("Trade-off between energy and removal")
if table.empty:
    st.info("No design in this range stays within the pressure limit.")
else:
    st.markdown("Each design on the front is the cheapest way to reach its removal. Every other design in the range "
                "uses more energy or removes less.")
    front = table[table["front"]]
    cloud = table.sample(min(len(table), 1500), random_state=0)
    marks = {"Sidebar design": (1000 * design.result.hydraulics.specific_energy_kwh_m3,
                                100 * design.result.filtration.removal)}
    if best is not None:
        marks["Best design"] = (1000 * best.result.hydraulics.specific_energy_kwh_m3, 100 * best.result.filtration.removal)
    charts.show(lab.pareto(cloud, front, marks, min_removal or None), "pareto")
    st.caption("Grid of designs within the pressure limit. The removal target is drawn as a line, not applied.")
    charts.table(front.drop(columns="front").replace({"media": {k: m.name for k, m in library.items()}}),
                 "pareto_front", label="Designs on the front")

equations()
