"""Lab data entry and comparison with the predictions."""

import pandas as pd
import streamlit as st

from core import lab_data
from core.checks import InputError
from core.media import load_library
from core.sample_data import SAMPLE_PATH
from core.simulation import VARIABLES
from core.validation import compare, metrics
from ui import charts, lab, live
from ui.common import cached_sweep, equations
from ui.sidebar import sidebar

st.set_page_config(page_title="Data Import & Validation", layout="wide")
design = sidebar()
s = st.session_state
lab.ensure_table()

st.title("Data Import & Validation")
st.markdown("Enter or upload your rig readings to see how close the predictions are.")


# ---- Getting data in --------------------------------------------------------
def load_upload() -> None:
    """Read a newly uploaded file into the shared table."""
    s["lab_error"] = None
    upload = s.get("lab_upload")
    if upload is None:
        return
    try:
        lab.set_table(lab.for_editor(lab_data.read_csv(upload.getvalue())), lab.MINE)
    except InputError as exc:
        s["lab_error"] = str(exc)


def load_demo() -> None:
    s["lab_error"] = None
    lab.set_table(pd.read_csv(SAMPLE_PATH), lab.DEMO)


def load_blank() -> None:
    s["lab_error"] = None
    lab.set_table(lab.blank_table(), lab.MINE)


st.file_uploader("Upload readings (CSV)", type="csv", key="lab_upload", on_change=load_upload)
if s.get("lab_error"):
    st.error(f"{s['lab_error']} The previous data is still loaded.")
c1, c2, c3 = st.columns(3)
c1.button("Start a blank table", on_click=load_blank, width="stretch")
c2.button("Load the demo data", on_click=load_demo, width="stretch")
c3.download_button("Download a blank template", lab.blank_table(0).to_csv(index=False).encode("utf-8-sig"),
                   file_name="lab_template.csv", mime="text/csv", width="stretch")
with st.expander("What each column means"):
    st.dataframe(pd.DataFrame(lab_data.SCHEMA.items(), columns=["Column", "Meaning"]), hide_index=True, width="stretch")
    st.markdown("Blank bed properties are filled from the sidebar for the material selected there, and from the "
                "material library for the others.")
lab.demo_banner()
live.panel(design)

editor_key = f"lab_editor_{s['lab_version']}"
if editor_key not in s:  # first draw, or back from another page
    s["lab_table"] = lab.for_editor(s["lab_current"])
number = st.column_config.NumberColumn
s["lab_current"] = st.data_editor(
    s["lab_table"], key=editor_key, num_rows="dynamic", width="stretch", hide_index=True, height=320,
    column_config={
        "run_id": "Run",
        "media": st.column_config.SelectboxColumn("Material", options=list(load_library())),
        "Q_lpm": number("Flow rate (L/min)", format="%.3g"),
        "dP_measured_kPa": number("Measured ΔP (kPa)", format="%.4g"),
        "dP_baseline_kPa": number("Empty-column ΔP (kPa)", format="%.4g"),
        "NTU_in": number("Inlet turbidity (NTU)", format="%.3g"),
        "NTU_out": number("Outlet turbidity (NTU)", format="%.3g"),
        "T_C": number("Temperature (°C)", format="%.1f"), "d_p_mm": number("Grain size (mm)", format="%.3g"),
        "L_cm": number("Bed height (cm)", format="%.3g"), "D_cm": number("Column diameter (cm)", format="%.3g"),
        "porosity": number("Porosity", format="%.3f"), "sphericity": number("Sphericity", format="%.2f"),
        "replicate": "Repeat", "timestamp": "Time",
    },
)

with st.expander("Empty-column (fittings) correction"):
    st.markdown("Run the rig with no media at a few flow rates and enter the readings here. A smooth curve through "
                "them is subtracted from every run that has no empty-column value of its own.")
    start = pd.DataFrame({"Q_lpm": pd.Series([None] * 4, dtype=float), "dP_kPa": pd.Series([None] * 4, dtype=float)})
    s.setdefault("baseline_table", start)
    if "baseline_editor" not in s:
        s["baseline_table"] = s.get("baseline_current", s["baseline_table"])
    s["baseline_current"] = st.data_editor(
        s["baseline_table"], key="baseline_editor", num_rows="dynamic", hide_index=True,
        column_config={"Q_lpm": number("Flow rate (L/min)"), "dP_kPa": number("Empty-column ΔP (kPa)")})
    filled = s["baseline_current"].dropna()
    s["lab_baseline"] = None
    if len(filled):
        try:
            s["lab_baseline"] = lab_data.fit_baseline(filled["Q_lpm"], filled["dP_kPa"])
            c1_fit, c2_fit = s["lab_baseline"]
            st.caption(f"Correction in use: ΔP = {c1_fit:.3g}·Q + {c2_fit:.3g}·Q² (kPa, with Q in L/min)")
        except InputError as exc:
            st.warning(str(exc))

# ---- Comparison -------------------------------------------------------------
data = lab.checked(design)
if data is not None:
    try:
        df = compare(data.rows, design.inputs)
    except InputError as exc:
        st.error(str(exc))
        st.stop()
    dp = metrics(df["dP_bed_kPa"], df["dP_predicted_kPa"])
    removal = metrics(df["removal_pct"], df["removal_predicted_pct"])

    st.subheader("How close are the predictions?")
    cols = st.columns(4)
    cols[0].metric("ΔP mean absolute error", "–" if dp.mae is None else f"{dp.mae:.3g} kPa")
    cols[1].metric("ΔP mean % error (MAPE)", "–" if dp.mape is None else f"{dp.mape:.1f}%")
    cols[2].metric("ΔP R²", "–" if dp.r2 is None else f"{dp.r2:.3f}")
    cols[3].metric("Removal mean error", "–" if removal.mae is None else f"{removal.mae:.1f} points")
    if dp.count and dp.r2 is None:
        st.caption("R² needs at least two runs with different pressure drops.")
    left, right = st.columns(2)
    left.markdown("**Pressure drop**")
    left.dataframe(lab.metric_table({"Value": dp}, "kPa"), hide_index=True, width="stretch")
    right.markdown("**Removal**")
    right.dataframe(lab.metric_table({"Value": removal}, "points"), hide_index=True, width="stretch")
    st.caption("Bias is predicted minus measured: negative means the model predicts too little. "
               "Percentage errors look large when removal itself is small.")

    st.subheader("Predicted and measured against flow rate")
    beds = df.groupby(["media", "d_p_mm", "L_cm", "D_cm", "porosity", "sphericity"], sort=False)
    groups = {lab_data.bed_label(part.iloc[0]): part for _, part in beds}
    chosen = st.selectbox("Packed bed", list(groups))
    part = groups[chosen]
    v = VARIABLES["flow"]
    low, high = max(v.low, part["Q_lpm"].min() * 0.5), min(v.high, part["Q_lpm"].max() * 1.1)
    if low < high:
        typical = part.iloc[:1].assign(T_C=part["T_C"].mean())
        scalars = {k: float(x[0]) for k, x in vars(lab_data.batch_inputs(typical, design.inputs)).items()
                   if hasattr(x, "shape") and x.shape == (1,)}
        curve = cached_sweep(type(design.inputs)(**(vars(design.inputs) | scalars)), "flow", low, high)
        left, right = st.columns(2)
        with left:
            charts.show(lab.overlay(curve, part, "dp_bed_kpa", "dP_bed_kPa", title="Pressure drop across the bed",
                                    y_title="Pressure drop (kPa)"), "overlay_dp")
        with right:
            if part["removal_pct"].notna().any():
                charts.show(lab.overlay(curve, part, "removal_pct", "removal_pct", title="Removal",
                                        y_title="Removal (%)"), "overlay_removal")
            else:
                st.info("No turbidity readings for this bed.")
        st.caption("Measured pressure drop has the empty-column reading subtracted. The curve uses the average temperature.")

    st.subheader("All runs")
    left, right = st.columns(2)
    if dp.count:
        with left:
            charts.show(lab.parity(df, "dP_bed_kPa", "dP_predicted_kPa", title="Pressure drop: predicted vs. measured",
                                   unit="kPa", log=True), "parity_dp")
        with right:
            charts.show(lab.residuals(df, "dP_error_pct", title="Pressure drop error vs. flow rate",
                                      y_title="Predicted − measured (%)"), "residual_dp")
    left, right = st.columns(2)
    if removal.count:
        with left:
            charts.show(lab.parity(df, "removal_pct", "removal_predicted_pct", title="Removal: predicted vs. measured",
                                   unit="%", log=False), "parity_removal")
        with right:
            charts.show(lab.residuals(df, "removal_error_points", title="Removal error vs. flow rate",
                                      y_title="Predicted − measured (points)"), "residual_removal")

    export = df.drop(columns=["contact_factor", "log_ratio"]).rename(columns={
        "dP_bed_kPa": "dP_net_kPa", "removal_pct": "removal_measured_pct"})
    st.dataframe(export, hide_index=True, width="stretch")
    st.download_button("Download validation table (CSV)", export.to_csv(index=False).encode("utf-8-sig"),
                       file_name="validation_results.csv", mime="text/csv", type="primary")

equations()
