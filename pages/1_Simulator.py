"""Simulator: all outputs for one design, five charts and uncertainty."""

import pandas as pd
import streamlit as st

from core import simulation, units
from core.hydraulics import flow_regime
from core.simulation import OUTPUTS, VARIABLES
from core.uncertainty import FIELDS
from ui import charts, clogging
from ui.common import cached_monte_carlo, cached_sweep, equations, format_power, format_pressure
from ui.sidebar import media_title, sidebar

st.set_page_config(page_title="Simulator", layout="wide")
design = sidebar()
inputs, result = design.inputs, design.result
h, f = result.hydraulics, result.filtration

st.title("Simulator")
st.caption(f"{media_title(design)} · water at {inputs.temperature_c:g} °C: "
           f"ρ = {result.density:.1f} kg/m³, μ = {result.viscosity * 1000:.3f} mPa·s")

# ---- Five headline outputs -------------------------------------------------
cols = st.columns(5)
cols[0].metric("Superficial velocity", f"{h.superficial_velocity * 1000:.3g} mm/s")
cols[0].caption(f"{units.ms_to_mh(h.superficial_velocity):.3g} m/h")
cols[1].metric("Reynolds number Re_p", f"{h.reynolds_particle:.3g}")
cols[1].caption(flow_regime(h.reynolds_modified))
cols[2].metric("Pressure drop", format_pressure(h.dp_bed))
cols[2].caption(f"{units.pa_to_kpa(h.gradient):.3g} kPa per metre")
cols[3].metric("Pump input power", format_power(h.power_shaft))
cols[3].caption(f"{h.specific_energy_kwh_m3:.3g} kWh/m³")
cols[4].metric("Estimated removal", f"{100 * f.removal:.1f}%")
cols[4].caption(f"{inputs.influent_ntu:g} → {f.effluent_ntu:.3g} NTU")

for note in simulation.warnings(inputs, result):
    st.warning(note)
if design.upflow and (note := simulation.upflow_warning(inputs, design.solid_density)):
    st.warning(note)
if design.removal_calibrated:
    st.success(f"Removal uses α or k fitted to turbidity data: profile '{design.profile.name}' ({design.profile.source}).")
else:
    st.info(
        "Removal is an uncalibrated estimate from a separate model. The Ergun equation predicts pressure drop only. "
        "Use your own inlet and outlet turbidity readings before relying on the removal figure."
    )
if design.media.key == "activated_carbon":
    st.info("Activated carbon also adsorbs dissolved compounds. These models cover suspended particles only.")

details = [
    ("Superficial velocity", h.superficial_velocity, "m/s"),
    ("Interstitial velocity", h.interstitial_velocity, "m/s"),
    ("Particle Reynolds number Re_p (uses Φ·d_p)", h.reynolds_particle, "–"),
    ("Reynolds number on d_p alone", h.reynolds_nominal, "–"),
    ("Modified Reynolds number Re_mod", h.reynolds_modified, "–"),
    ("Pressure drop, viscous part", h.dp_viscous, "Pa"),
    ("Pressure drop, inertial part", h.dp_inertial, "Pa"),
    ("Pressure drop, bed", h.dp_bed, "Pa"),
    ("Pressure drop, bed", units.pa_to_kpa(h.dp_bed), "kPa"),
    ("Pressure drop, bed", units.pa_to_bar(h.dp_bed), "bar"),
    ("Pressure drop, bed", h.head_bed, "m of water"),
    ("Pressure drop, bed plus fittings", h.dp_system, "Pa"),
    ("Hydraulic power", h.power_hydraulic, "W"),
    ("Pump input power", h.power_shaft, "W"),
    ("Specific energy", h.specific_energy_kwh_m3, "kWh/m³"),
    ("Column-to-grain diameter ratio", h.wall_ratio, "–"),
    ("Empty-bed contact time", f.contact_time / 60.0, "min"),
    ("Estimated removal", 100 * f.removal, "%"),
    ("Log removal value", f.log_removal, "–"),
    ("Effluent turbidity", f.effluent_ntu, "NTU"),
    ("Effluent solids", units.ntu_to_mgl(f.effluent_ntu, design.mgl_per_ntu), "mg/L"),
]
if design.upflow:
    details.append(("Velocity that starts to lift the bed",
                    simulation.fluidization_velocity(inputs, design.solid_density), "m/s"))
if f.collector is not None:
    details += [
        ("Contact efficiency η₀, total", float(f.collector.total), "–"),
        ("Contact efficiency, diffusion", f.collector.diffusion, "–"),
        ("Contact efficiency, interception", f.collector.interception, "–"),
        ("Contact efficiency, settling", f.collector.gravity, "–"),
    ]
charts.table(
    pd.DataFrame([(n, f"{v:.4g}", u) for n, v, u in details], columns=["Quantity", "Value", "Unit"]),
    "simulator_results", label="All results and unit conversions",
)


# ---- Five charts -----------------------------------------------------------
def window(field: str, low_factor: float, high_factor: float) -> tuple[float, float, float]:
    """Current value in display units, with a sweep range around it."""
    v = VARIABLES[field]
    now = getattr(inputs, field) * v.to_display
    return now, max(v.low, now * low_factor), min(v.high, now * high_factor)


st.subheader("Trends around the current design")
st.caption("The dot marks the current design. Use the camera button on a chart to save it as a PNG.")

q, q_low, q_high = window("flow", 0.05, 3.0)
flow_df = cached_sweep(inputs, "flow", q_low, q_high)
d, d_low, d_high = window("particle_diameter", 0.4, 3.0)
d_high = min(d_high, units.m_to_mm(inputs.column_diameter) * 0.5)
d_low = max(d_low, units.m_to_mm(inputs.suspended_diameter) * 1.01)
height, l_low, l_high = window("bed_height", 0.1, 2.0)

dp_kpa = units.pa_to_kpa(h.dp_bed)
DP_SERIES = {"dp_bed_kpa": "Total", "dp_viscous_kpa": "Viscous", "dp_inertial_kpa": "Inertial"}

left, right = st.columns(2)
with left:
    charts.show(charts.lines(
        flow_df, "flow", DP_SERIES, title="Pressure drop vs. flow rate",
        x_title="Flow rate (L/min)", y_title="Pressure drop (kPa)", point=(q, dp_kpa)), "dp_vs_flow")
with right:
    if d_low < d_high:
        d_df = cached_sweep(inputs, "particle_diameter", d_low, d_high)
        charts.show(charts.lines(
            d_df, "particle_diameter", {"dp_bed_kpa": "Total"},
            title="Pressure drop vs. particle diameter (log scale)",
            x_title="Particle diameter (mm)", y_title="Pressure drop (kPa)",
            point=(d, dp_kpa) if d <= d_high else None, log_y=True), "dp_vs_diameter")
    else:
        st.info("The grains are too large for this column to plot a diameter trend.")

left, right = st.columns(2)
with left:
    l_df = cached_sweep(inputs, "bed_height", l_low, l_high)
    charts.show(charts.lines(
        l_df, "bed_height", {"dp_bed_kpa": "Total"}, title="Pressure drop vs. bed height",
        x_title="Bed height (cm)", y_title="Pressure drop (kPa)", point=(height, dp_kpa)), "dp_vs_height")
with right:
    charts.show(charts.lines(
        flow_df, "flow", {"reynolds_particle": "Re_p", "reynolds_modified": "Re_mod"},
        title="Reynolds number vs. flow rate", x_title="Flow rate (L/min)", y_title="Reynolds number",
        point=(q, h.reynolds_particle)), "reynolds_vs_flow")

left, right = st.columns(2)
with left:
    power_df = flow_df.assign(power_mw=flow_df["power_shaft_w"] * 1000)
    charts.show(charts.lines(
        power_df, "flow", {"power_mw": "Pump input power"}, title="Pump input power vs. flow rate",
        x_title="Flow rate (L/min)", y_title="Pump input power (mW)",
        point=(q, h.power_shaft * 1000)), "power_vs_flow")
with right:
    charts.show(charts.lines(
        flow_df, "flow", {"removal_pct": "Removal"}, title="Estimated removal vs. flow rate",
        x_title="Flow rate (L/min)", y_title="Estimated removal (%)",
        point=(q, 100 * f.removal)), "removal_vs_flow")
charts.table(flow_df.rename(columns=OUTPUTS | {"flow": "Flow rate (L/min)"}), "flow_sweep",
             label="Flow-rate data")

# ---- Monte Carlo -----------------------------------------------------------
st.subheader("Uncertainty")
st.markdown("How far the prediction could be off if your measured inputs are slightly wrong. "
            "Tolerances are read as 95% limits.")
cols = st.columns(5)
TOLERANCE_DEFAULTS = {"porosity": 5.0, "particle_diameter": 5.0, "sphericity": 5.0, "flow": 3.0}
tolerances = {
    field: cols[i].number_input(f"{label} (± %)", 0.0, 50.0, TOLERANCE_DEFAULTS[field], 1.0, key=f"tol_{field}") / 100
    for i, (field, label) in enumerate(FIELDS.items())
}
samples = cols[4].selectbox("Samples", [1000, 5000, 20000])
mc = cached_monte_carlo(inputs, tolerances, samples)

left, right = st.columns(2)
for column, band, data, widths, name, unit, key in (
    (left, mc.dp, mc.dp_samples, mc.dp_width_by_input, "Pressure drop", "kPa", "dp"),
    (right, mc.removal, mc.removal_samples, mc.removal_width_by_input, "Estimated removal", "%", "removal"),
):
    with column:
        st.markdown(f"**{name}:** {band.low:.3g} to {band.high:.3g}{unit if unit == "%" else " " + unit} (95% range)")
        charts.show(charts.histogram(data, band.low, band.high, band.nominal,
                                     title=f"{name}: simulated spread", x_title=f"{name} ({unit})"), f"mc_{key}")
        ranked = sorted(widths, key=widths.get, reverse=True)
        charts.show(charts.bars([FIELDS[k] for k in ranked], [widths[k] for k in ranked],
                                title="Spread caused by each input alone",
                                x_title=f"Width of 95% range ({unit})", value_format=".2g"), f"mc_{key}_inputs")
st.caption("Porosity usually dominates pressure drop because of the ε³ term in the Ergun equation. "
           "The removal range leaves out uncertainty in the removal model itself, which is larger until it is calibrated.")
charts.table(pd.DataFrame({"Pressure drop (kPa)": mc.dp_samples, "Estimated removal (%)": mc.removal_samples}),
             "monte_carlo_samples", label="Monte Carlo samples")

clogging.section(design)

equations()
