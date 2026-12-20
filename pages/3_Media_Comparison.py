"""Compare the five library materials under the same column and water conditions."""

from dataclasses import replace

import pandas as pd
import streamlit as st

from core import units
from core.checks import InputError
from core.hydraulics import flow_regime
from core.media import standard_media
from core.simulation import VARIABLES, run
from ui import charts
from ui.common import cached_sweep, equations
from ui.sidebar import sidebar

st.set_page_config(page_title="Media Comparison", layout="wide")
design = sidebar()
inputs = design.inputs

st.title("Media Comparison")
st.markdown(
    f"All five materials at {units.m3s_to_lpm(inputs.flow):.3g} L/min and {inputs.temperature_c:g} °C in the same "
    f"{units.m_to_cm(inputs.column_diameter):g} cm column, {units.m_to_cm(inputs.bed_height):g} cm deep. "
    "Each uses its library porosity and sphericity."
)
same_size = st.toggle(
    f"Use the sidebar grain size ({units.m_to_mm(inputs.particle_diameter):g} mm) for every material",
    help="Off: each material uses its own typical grain size. On: only shape and porosity differ.",
)

flow = VARIABLES["flow"]
now = units.m3s_to_lpm(inputs.flow)
low, high = max(flow.low, now * 0.1), min(flow.high, now * 3.0)
rows, dp_curves, removal_curves, names, colors = [], {}, {}, {}, []
for medium, color in zip(standard_media(), charts.palette()):  # colour stays with the material
    case = replace(
        inputs,
        particle_diameter=inputs.particle_diameter if same_size else units.mm_to_m(medium.diameter_mm),
        sphericity=medium.sphericity,
        porosity=medium.porosity,
        contact_media_factor=medium.contact_factor,
    )
    try:
        result = run(case)
        curve = cached_sweep(case, "flow", low, high)
    except InputError as exc:
        st.warning(f"{medium.name} is left out. {exc}")
        continue
    h, f = result.hydraulics, result.filtration
    names[medium.key] = medium.name
    colors.append(color)
    dp_curves[medium.key] = curve["dp_bed_kpa"]
    removal_curves[medium.key] = curve["removal_pct"]
    axis = curve["flow"]
    rows.append({
        "Material": medium.name,
        "Grain size (mm)": units.m_to_mm(case.particle_diameter),
        "Porosity": medium.porosity,
        "Sphericity": medium.sphericity,
        "Solid density (kg/m³)": medium.density_kg_m3,
        "Pressure drop (kPa)": units.pa_to_kpa(h.dp_bed),
        "Pump input power (mW)": h.power_shaft * 1000,
        "Re_mod": h.reynolds_modified,
        "Regime": flow_regime(h.reynolds_modified),
        "Estimated removal (%)": 100 * f.removal,
        "Effluent (NTU)": f.effluent_ntu,
        "Column/grain ratio": h.wall_ratio,
        "Typical grain sizes (mm)": f"{medium.diameter_range_mm[0]:g}–{medium.diameter_range_mm[1]:g}",
        "Values from": "Literature" if medium.basis == "literature" else "Assumption",
        "Notes": medium.notes,
    })

if not rows:
    st.error("None of the materials can be simulated with these settings.")
    st.stop()

table = pd.DataFrame(rows)
numbers = {c: st.column_config.NumberColumn(format="%.3g") for c in table.select_dtypes("number")}
numbers["Solid density (kg/m³)"] = st.column_config.NumberColumn(format="%d")
st.dataframe(table, hide_index=True, width="stretch", column_config=numbers)
st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8-sig"),
                   file_name="media_comparison.csv", mime="text/csv")

left, right = st.columns(2)
with left:
    charts.show(charts.bars(table["Material"].tolist(), table["Pressure drop (kPa)"].tolist(),
                            title="Pressure drop now", x_title="Pressure drop (kPa)"), "media_dp_now")
with right:
    charts.show(charts.bars(table["Material"].tolist(), table["Estimated removal (%)"].tolist(),
                            title="Estimated removal now", x_title="Estimated removal (%)"), "media_removal_now")

left, right = st.columns(2)
dp_df = pd.DataFrame({"flow": axis, **dp_curves})
removal_df = pd.DataFrame({"flow": axis, **removal_curves})
with left:
    charts.show(charts.lines(dp_df, "flow", names, colors=colors,
                             title="Pressure drop vs. flow rate (log scale)", x_title=flow.title,
                             y_title="Pressure drop (kPa)", log_y=True, height=440), "media_dp_vs_flow")
    charts.table(dp_df.rename(columns=names | {"flow": flow.title}), "media_dp_vs_flow")
with right:
    charts.show(charts.lines(removal_df, "flow", names, colors=colors,
                             title="Estimated removal vs. flow rate", x_title=flow.title,
                             y_title="Estimated removal (%)", height=440), "media_removal_vs_flow")
    charts.table(removal_df.rename(columns=names | {"flow": flow.title}), "media_removal_vs_flow")

st.info(
    "The colloid filtration models use the same attachment efficiency α for every material, so differences in "
    "removal come only from grain size and porosity. Surface chemistry, and adsorption on activated carbon, are not included."
)
equations()
