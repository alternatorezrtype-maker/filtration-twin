"""Fit the models to lab data and save the result as a rig profile."""

from dataclasses import replace

import pandas as pd
import streamlit as st

from core import calibration, profiles
from core.checks import InputError
from core.filtration import MODEL_NAMES
from core.media import load_library
from core.validation import compare
from ui import charts, lab
from ui.common import equations
from ui.sidebar import apply_profile, sidebar
from ui.store import is_local, load_profiles
from ui.store import save_profile as store_profile

st.set_page_config(page_title="Model Calibration", layout="wide")
design = sidebar()
settings = design.inputs
library = load_library()

st.title("Model Calibration")
st.markdown("Adjust the models to match your rig. Pressure drop and removal are fitted separately, each to its own readings. "
            "Data comes from the Data Import & Validation page.")
lab.demo_banner()
data = lab.checked(design)
if data is None:
    equations()
    st.stop()


def show_fit(fit: calibration.Fit, unit: str) -> None:
    """Fitted values, warnings and before/after errors."""
    st.dataframe(pd.DataFrame([{
        "Constant": p.label, "Before": f"{p.before:.4g}", "Fitted": f"{p.value:.4g}",
        "95% interval": f"{p.low:.4g} to {p.high:.4g}",
    } for p in fit.parameters]), hide_index=True, width="stretch")
    for message in fit.warnings:
        st.warning(message)
    st.dataframe(lab.metric_table({"Before": fit.before, "After": fit.after}, unit), hide_index=True, width="stretch")


def choose_media(column: str, key: str) -> list[str]:
    """Materials that have readings in the given column."""
    available = [m for m in library if ((data.rows["media"] == m) & data.rows[column].notna()).any()]
    return st.multiselect("Materials to fit", available, available, key=f"{key}_{'_'.join(available)}",
                          format_func=lambda k: library[k].name)


left, right = st.columns(2, gap="large")
hydraulic, removal = None, None
with left:
    st.subheader("Pressure drop")
    hydraulic_media = choose_media("dP_bed_kPa", "hm")
    mode = st.selectbox("What to fit", list(calibration.HYDRAULIC_FITS), format_func=calibration.HYDRAULIC_FITS.get,
                        help="Porosity cannot be fitted together with A and B, because both change the curve in the same way.")
    relative = st.radio("Give equal weight to", ["Percentage errors", "Errors in kPa"], horizontal=True,
                        help="Percentage errors let small pressure drops count as much as large ones.") == "Percentage errors"
    hydraulic_rows = data.rows[data.rows["media"].isin(hydraulic_media)]
    try:
        hydraulic = calibration.fit_hydraulics(hydraulic_rows, settings, mode, relative)
        show_fit(hydraulic, "kPa")
    except InputError as exc:
        st.info(str(exc))
with right:
    st.subheader("Particle removal")
    removal_media = choose_media("log_ratio", "fm")
    st.markdown(f"Model: **{MODEL_NAMES[settings.filtration_model]}** (change it in the sidebar)")
    st.caption("If materials differ in how well particles stick, fit and save one profile per material.")
    removal_rows = data.rows[data.rows["media"].isin(removal_media)]
    try:
        removal = calibration.fit_filtration(removal_rows, settings)
        show_fit(removal, "points")
    except InputError as exc:
        st.info(str(exc))
st.caption("“Before” uses the current sidebar settings. “After” is measured on the same runs used for the fit, "
           "so repeat a few runs later to check it on new data.")

if hydraulic or removal:
    st.subheader("After calibration")
    left, right = st.columns(2)
    if hydraulic:
        with left:
            charts.show(lab.parity(compare(hydraulic_rows, hydraulic.settings), "dP_bed_kPa", "dP_predicted_kPa",
                                   title="Pressure drop: predicted vs. measured", unit="kPa", log=True), "fit_parity_dp")
    if removal and removal.after.count:
        with right:
            charts.show(lab.parity(compare(removal_rows, removal.settings), "removal_pct", "removal_predicted_pct",
                                   title="Removal: predicted vs. measured", unit="%", log=False), "fit_parity_removal")

# ---- Saving -----------------------------------------------------------------
st.subheader("Save as a rig profile")
st.markdown("A profile stores the fitted constants. Once saved, it is selected in the sidebar and used on every page.")
s = st.session_state
if not is_local():
    st.info("You are using the app online. Your data and profiles are visible only to you and disappear when you close or "
            "reload this tab. Download the profile as JSON to keep it, and add it again next time.")


def build() -> profiles.RigProfile:
    """Profile from the fits shown above."""
    parts = {"intervals": {}}
    if hydraulic and use_hydraulic:
        parts |= {"hydraulics": profiles.pick(hydraulic.settings, profiles.HYDRAULIC_FIELDS),
                  "hydraulics_media": hydraulic_media, "hydraulics_runs": hydraulic.count}
        parts["intervals"] |= {p.label: [p.value, p.low, p.high] for p in hydraulic.parameters}
    if removal and use_removal:
        parts |= {"filtration": profiles.pick(replace(removal.settings), profiles.FILTRATION_FIELDS),
                  "filtration_media": removal_media, "filtration_runs": removal.count}
        parts["intervals"] |= {p.label: [p.value, p.low, p.high] for p in removal.parameters}
    return profiles.create(name, s["lab_source"], **parts)


def save_profile() -> None:
    """Save, select and report."""
    try:
        profile = build()
        store_profile(profile)
        apply_profile(profile)
        s["profile_message"] = ("success", f"Saved '{profile.name}'. It is now selected in the sidebar.")
    except (InputError, OSError) as exc:
        s["profile_message"] = ("error", f"The profile was not saved. {exc}")


def import_profile() -> None:
    """Add a profile from an uploaded JSON file."""
    upload = s.get("profile_upload")
    if upload is None:
        return
    try:
        profile = profiles.from_json(upload.getvalue())
        store_profile(profile)
        s["profile_message"] = ("success", f"Added '{profile.name}'. Choose it in the sidebar to use it.")
    except (InputError, OSError, UnicodeDecodeError) as exc:
        s["profile_message"] = ("error", str(exc))


left, right = st.columns(2, gap="large")
with left:
    name = st.text_input("Profile name", "My rig", max_chars=60)
    use_hydraulic = st.checkbox("Include the pressure-drop fit", hydraulic is not None, disabled=hydraulic is None)
    use_removal = st.checkbox("Include the removal fit", removal is not None, disabled=removal is None)
    if name.strip() in load_profiles():
        st.caption("A profile with this name exists and will be replaced.")
    ready = bool((hydraulic and use_hydraulic) or (removal and use_removal))
    st.button("Save profile", type="primary", on_click=save_profile, disabled=not ready)
    if ready and name.strip():
        st.download_button("Download as JSON", profiles.to_json(build()), file_name="rig_profile.json",
                           mime="application/json")
with right:
    st.file_uploader("Add a profile from a JSON file", type="json", key="profile_upload", on_change=import_profile)
if message := s.pop("profile_message", None):
    getattr(st, message[0])(message[1])

equations()
