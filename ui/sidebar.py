"""Sidebar inputs shared by every page.

Values are mirrored in ``st.session_state["_saved"]`` because Streamlit drops
widget state when the user moves to another page.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose

import streamlit as st

from core import filtration, hydraulics, profiles, units
from core.checks import InputError
from core.media import CUSTOM_KEY, Media, load_library
from core.simulation import SimulationInputs, SimulationResult, run
from ui.store import load_profiles

NO_PROFILE = "None (textbook values)"

DEFAULTS = {
    "profile": NO_PROFILE,
    "media": "silica_sand",
    "d_p_mm": 0.7,
    "porosity": 0.42,
    "sphericity": 0.80,
    "height_cm": 30.0,
    "column_cm": 5.0,
    "flow_unit": "L/min",
    "flow_lpm": 0.2,
    "flow_mlpm": 200.0,
    "temperature": 20.0,
    "pump_pct": 50,
    "fittings_kpa": 0.0,
    "wall": False,
    "ergun_a": hydraulics.ERGUN_A,
    "ergun_b": hydraulics.ERGUN_B,
    "porosity_factor": 1.0,
    "upflow": False,
    "solid_density": 2650.0,
    "ntu_in": 20.0,
    "mgl_per_ntu": 1.5,
    "d_s_um": 5.0,
    "rho_s": 2650.0,
    "model": filtration.TUFENKJI_ELIMELECH,
    "alpha": 0.30,
    "hamaker": 1.0,
    "k_per_min": 0.30,
    "media_factor": 1.0,
    "size_exponent": 1.0,
}


@dataclass(frozen=True)
class Design:
    """The current sidebar settings and their results."""

    media: Media
    inputs: SimulationInputs
    result: SimulationResult
    mgl_per_ntu: float
    profile: profiles.RigProfile | None = None  # only if still unchanged
    upflow: bool = False
    solid_density: float = 2650.0  # kg/m³, of the media

    @property
    def removal_calibrated(self) -> bool:
        """Whether removal uses constants fitted to this material."""
        return self.profile is not None and self.media.key in self.profile.filtration_media


def _apply_media_defaults() -> None:
    medium = load_library()[st.session_state["media"]]
    st.session_state["d_p_mm"] = medium.diameter_mm
    st.session_state["porosity"] = medium.porosity
    st.session_state["sphericity"] = medium.sphericity
    st.session_state["media_factor"] = medium.contact_factor
    st.session_state["solid_density"] = float(medium.density_kg_m3)


# Profile field -> (sidebar key, multiplier from SI to the sidebar unit)
_PROFILE_KEYS = {
    "ergun_a": ("ergun_a", 1.0), "ergun_b": ("ergun_b", 1.0),
    "hydraulic_porosity_factor": ("porosity_factor", 1.0), "wall_correction": ("wall", None),
    "filtration_model": ("model", None), "attachment": ("alpha", 1.0),
    "contact_rate": ("k_per_min", 60.0), "contact_size_exponent": ("size_exponent", 1.0),
    "suspended_diameter": ("d_s_um", 1e6), "suspended_density": ("rho_s", 1.0), "hamaker": ("hamaker", 1e20),
}


def _profile_values(profile: profiles.RigProfile) -> dict:
    """Sidebar values stored in a profile."""
    values = {}
    for field, value in (profile.hydraulics | profile.filtration).items():
        key, factor = _PROFILE_KEYS[field]
        values[key] = value if factor is None else float(value) * factor
    return values


def apply_profile(profile: profiles.RigProfile | None) -> None:
    """Put a profile into the sidebar. Call only from a widget callback."""
    s = st.session_state
    for key, _ in _PROFILE_KEYS.values():
        s[key] = DEFAULTS[key]
    if profile is not None:
        for key, value in _profile_values(profile).items():
            s[key] = value
        s["profile"] = profile.name
    s["_saved"].update({key: s[key] for key, _ in _PROFILE_KEYS.values()} | {"profile": s["profile"]})


def _profile_chosen() -> None:
    apply_profile(load_profiles().get(st.session_state["profile"]))


def _draw_profile(side) -> profiles.RigProfile | None:
    """Profile selector. Returns the profile if its values are still in use."""
    s, available = st.session_state, load_profiles()
    if s["profile"] not in available:
        s["profile"] = NO_PROFILE
    side.subheader("Rig profile")
    side.selectbox("Calibrated constants", [NO_PROFILE, *available], key="profile", on_change=_profile_chosen,
                   help="Save profiles on the Model Calibration page.")
    profile = available.get(s["profile"])
    if profile is None:
        return None
    for key, value in _profile_values(profile).items():
        same = isclose(s[key], value, rel_tol=1e-6) if isinstance(value, float) else s[key] == value
        if not same:
            side.warning("You changed some values after loading this profile, so its calibration no longer applies.")
            return None
    side.caption(f"Fitted to {profile.hydraulics_runs} pressure and {profile.filtration_runs} turbidity runs. "
                 f"Source: {profile.source}.")
    fitted = set(profile.hydraulics_media) | set(profile.filtration_media)
    if s["media"] not in fitted:
        side.warning("This profile was not fitted to the current material.")
    return profile


def _convert_flow() -> None:
    """Keep the physical flow rate when the unit changes."""
    s = st.session_state
    if s["flow_unit"] == "L/min":
        s["flow_lpm"] = min(max(s["_saved"]["flow_mlpm"] / 1000.0, 0.005), 20.0)
    else:
        s["flow_mlpm"] = s["_saved"]["flow_lpm"] * 1000.0


def _restore() -> None:
    saved = st.session_state.setdefault("_saved", dict(DEFAULTS))
    for key in DEFAULTS:
        st.session_state[key] = st.session_state.get(key, saved.get(key, DEFAULTS[key]))


def sidebar() -> Design:
    """Draw the sidebar, run both models and return the current design.

    Stops the page with a friendly message if the inputs are not valid.
    """
    _restore()
    s = st.session_state
    library = load_library()
    side = st.sidebar

    profile = _draw_profile(side)
    side.subheader("Packing material")
    side.selectbox(
        "Material", list(library), key="media", format_func=lambda k: library[k].name,
        on_change=_apply_media_defaults,
    )
    medium = library[s["media"]]
    side.button("Reset to material defaults", on_click=_apply_media_defaults, width="stretch")
    side.number_input(
        "Particle diameter d_p (mm)", 0.05, 20.0, step=0.05, format="%.2f", key="d_p_mm",
        help=f"Typical range for this material: {medium.diameter_range_mm[0]:g}–{medium.diameter_range_mm[1]:g} mm.",
    )
    side.slider(
        "Bed porosity ε", 0.20, 0.80, step=0.005, format="%.3f", key="porosity",
        help=f"Typical: {medium.porosity_dense:g} (dense) to {medium.porosity_loose:g} (loose). "
             "Measure it by water displacement; pressure drop is very sensitive to it.",
    )
    side.slider(
        "Particle sphericity Φ", 0.30, 1.00, step=0.01, key="sphericity",
        help="1 is a perfect sphere. It affects the Ergun equation, not the removal models.",
    )
    with side.expander("Notes on this material"):
        st.markdown(medium.notes)
        st.markdown(f"Solid density: {medium.density_kg_m3:g} kg/m³")
        label = "Source" if medium.basis == "literature" else "Assumption"
        st.caption(f"{label}: {medium.source}")

    side.subheader("Column and operation")
    side.number_input("Column inner diameter D (cm)", 1.0, 50.0, step=0.5, key="column_cm")
    side.number_input("Bed height L (cm)", 1.0, 300.0, step=5.0, key="height_cm")
    side.radio("Flow unit", ["L/min", "mL/min"], key="flow_unit", horizontal=True, on_change=_convert_flow)
    if s["flow_unit"] == "L/min":
        side.number_input("Water flow rate Q (L/min)", 0.005, 20.0, step=0.05, format="%.3f", key="flow_lpm")
        flow = units.lpm_to_m3s(s["flow_lpm"])
    else:
        side.number_input("Water flow rate Q (mL/min)", 5.0, 20_000.0, step=10.0, format="%.0f", key="flow_mlpm")
        flow = units.mlpm_to_m3s(s["flow_mlpm"])
    side.slider("Water temperature T (°C)", 5.0, 60.0, step=0.5, key="temperature")
    side.slider("Pump efficiency (%)", 5, 90, key="pump_pct",
                help="Small DC pumps are often well below 50%.")

    with side.expander("Hydraulic options"):
        st.number_input("Fittings and tubing loss (kPa)", 0.0, 500.0, step=0.5, key="fittings_kpa",
                        help="Added to pump power only. It is not part of the bed pressure drop.")
        st.toggle("Wall correction (Mehta–Hawley)", key="wall")
        st.toggle("Water flows upwards", key="upflow", help="Adds a check that the flow does not lift the bed.")
        if s["upflow"]:
            st.number_input("Solid density of the media (kg/m³)", 900.0, 8000.0, step=50.0, key="solid_density")
        st.number_input("Ergun constant A", 1.0, 1000.0, step=5.0, key="ergun_a")
        st.number_input("Ergun constant B", 0.0, 20.0, step=0.05, key="ergun_b")
        st.number_input("Effective porosity factor", 0.7, 1.3, step=0.01, format="%.3f", key="porosity_factor",
                        help="Multiplies ε in the pressure-drop model only. 1 means no adjustment.")

    side.subheader("Influent and filtration")
    side.number_input("Influent turbidity (NTU)", 0.0, 2000.0, step=5.0, key="ntu_in")
    side.selectbox("Removal model", list(filtration.MODEL_NAMES), key="model",
                   format_func=filtration.MODEL_NAMES.get)
    if s["model"] == filtration.CONTACT_TIME:
        side.number_input("Rate constant k (1/min)", 0.001, 50.0, step=0.05, format="%.3f", key="k_per_min",
                          help="Uncalibrated assumption. Fit it to your turbidity data.")
        side.number_input("Media factor", 0.01, 10.0, step=0.1, key="media_factor",
                          help="Relative capture ability of the material (silica sand = 1). Assumption.")
        side.number_input("Grain-size exponent n", 0.0, 3.0, step=0.1, key="size_exponent")
    else:
        side.number_input("Attachment efficiency α", 0.001, 1.0, step=0.01, format="%.3f", key="alpha",
                    help="Share of collisions that stick. This is the main value to calibrate with lab data.")
        with side.expander("Suspended particles"):
            st.number_input("Particle size d_s (µm)", 0.01, 100.0, step=1.0, key="d_s_um")
            st.number_input("Particle density (kg/m³)", 800.0, 8000.0, step=50.0, key="rho_s",
                            help="Clay and silt are about 2650; flocs are much lighter.")
            if s["model"] == filtration.TUFENKJI_ELIMELECH:
                st.number_input("Hamaker constant (10⁻²⁰ J)", 0.01, 50.0, step=0.1, key="hamaker",
                                help="Assumption. It has little effect on the result.")
    side.number_input("Solids per turbidity unit (mg/L per NTU)", 0.1, 10.0, step=0.1, key="mgl_per_ntu",
                      help="Rig-specific. Often 1–2; measure it for your own suspension.")

    s["_saved"] = {key: s.get(key, s["_saved"].get(key, DEFAULTS[key])) for key in DEFAULTS}

    inputs = SimulationInputs(
        particle_diameter=units.mm_to_m(s["d_p_mm"]),
        sphericity=s["sphericity"],
        porosity=s["porosity"],
        bed_height=units.cm_to_m(s["height_cm"]),
        column_diameter=units.cm_to_m(s["column_cm"]),
        flow=flow,
        temperature_c=s["temperature"],
        pump_efficiency=s["pump_pct"] / 100.0,
        extra_loss=units.kpa_to_pa(s["fittings_kpa"]),
        ergun_a=s["ergun_a"],
        ergun_b=s["ergun_b"],
        wall_correction=s["wall"],
        hydraulic_porosity_factor=s["porosity_factor"],
        influent_ntu=s["ntu_in"],
        suspended_diameter=units.um_to_m(s["d_s_um"]),
        suspended_density=s["rho_s"],
        filtration_model=s["model"],
        attachment=s["alpha"],
        hamaker=s["hamaker"] * 1e-20,
        contact_rate=s["k_per_min"] / 60.0,
        contact_media_factor=s["media_factor"],
        contact_size_exponent=s["size_exponent"],
    )
    try:
        result = run(inputs)
    except InputError as exc:
        st.error(f"These settings cannot be simulated. {exc}")
        st.stop()
    return Design(medium, inputs, result, s["mgl_per_ntu"], profile, s["upflow"], s["solid_density"])


def media_title(design: Design) -> str:
    """Name of the current material, marked when it is user-defined."""
    return "Custom material" if design.media.key == CUSTOM_KEY else design.media.name
