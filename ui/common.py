"""Formatting helpers, cached model calls and the equations panel."""

from __future__ import annotations

import streamlit as st

from core import simulation, uncertainty, units


def format_power(watts: float) -> str:
    """Power with a readable SI prefix."""
    if watts >= 1:
        return f"{watts:.3g} W"
    if watts >= 1e-3:
        return f"{watts * 1e3:.3g} mW"
    return f"{watts * 1e6:.3g} µW"


def format_pressure(pascal: float) -> str:
    """Pressure in kPa, or Pa when small."""
    return f"{units.pa_to_kpa(pascal):.4g} kPa" if pascal >= 100 else f"{pascal:.3g} Pa"


@st.cache_data(show_spinner=False, max_entries=200)
def cached_sweep(inputs, field, low, high, points=121):
    """Cached :func:`core.simulation.sweep`."""
    return simulation.sweep(inputs, field, low, high, points)


@st.cache_data(show_spinner=False, max_entries=50)
def cached_grid(inputs, x_field, x_low, x_high, y_field, y_low, y_high, output):
    """Cached :func:`core.simulation.grid`."""
    return simulation.grid(inputs, x_field, x_low, x_high, y_field, y_low, y_high, output)


@st.cache_data(show_spinner="Running Monte Carlo…", max_entries=50)
def cached_monte_carlo(inputs, tolerances, samples):
    """Cached :func:`core.uncertainty.monte_carlo`."""
    return uncertainty.monte_carlo(inputs, tolerances, samples)


def equations() -> None:
    """The 'Assumptions & Equations' panel shown on every page."""
    with st.expander("Assumptions & Equations"):
        st.markdown("**Velocity and Reynolds numbers**")
        st.latex(r"v_s=\frac{Q}{\pi D^2/4},\quad v_i=\frac{v_s}{\varepsilon},\quad "
                 r"Re_p=\frac{\rho v_s \Phi d_p}{\mu},\quad Re_{mod}=\frac{Re_p}{1-\varepsilon}")
        st.markdown("Regime uses Re_mod: below 10 laminar, 10 to 1000 transitional, above 1000 turbulent.")
        st.markdown("**Pressure drop: Ergun (1952)**")
        st.latex(r"\frac{\Delta P}{L}=A\,\frac{(1-\varepsilon)^2}{\varepsilon^3}\frac{\mu v_s}{(\Phi d_p)^2}"
                 r"+B\,\frac{1-\varepsilon}{\varepsilon^3}\frac{\rho v_s^2}{\Phi d_p}")
        st.markdown("Optional wall correction (Mehta & Hawley 1969): the viscous term is multiplied by M² and the inertial term by M.")
        st.latex(r"M=1+\frac{4\,\Phi d_p}{6D(1-\varepsilon)}")
        st.markdown("**Pump power**")
        st.latex(r"P_{hyd}=Q\,(\Delta P_{bed}+\Delta P_{fittings}),\quad P_{pump}=P_{hyd}/\eta_{pump}")
        st.markdown(
            "**Particle removal** is a separate model. Ergun predicts pressure drop only; capture depends on "
            "diffusion, interception, settling and attachment."
        )
        st.latex(r"\frac{C}{C_0}=\exp\!\left[-\frac{3}{2}(1-\varepsilon)\,\alpha\,\eta_0\,\frac{L}{d_p}\right]")
        st.markdown("Tufenkji & Elimelech (2004) contact efficiency:")
        st.latex(r"\eta_0=2.4A_s^{1/3}N_R^{-0.081}N_{Pe}^{-0.715}N_{vdW}^{0.052}"
                 r"+0.55A_sN_R^{1.675}N_A^{0.125}+0.22N_R^{-0.24}N_G^{1.11}N_{vdW}^{0.053}")
        st.markdown("Yao et al. (1971) contact efficiency:")
        st.latex(r"\eta_0=0.9\left(\frac{k_BT}{\mu d_s d_p v_s}\right)^{2/3}"
                 r"+\frac{3}{2}\left(\frac{d_s}{d_p}\right)^2+\frac{(\rho_s-\rho)g d_s^2}{18\mu v_s}")
        st.markdown("Contact-time model (empirical; k, the media factor f and n are uncalibrated assumptions):")
        st.latex(r"\frac{C}{C_0}=\exp\!\left[-k\,f\left(\frac{0.7\,\mathrm{mm}}{d_p}\right)^{n}\frac{L}{v_s}\right]")
        st.markdown("**Clogging (optional):** Iwasaki (1937) depth filtration, with the clean-bed λ₀ taken from the removal "
                    "model. The deposit σ reduces the porosity used in Ergun, layer by layer.")
        st.latex(r"\frac{\partial C}{\partial z}=-\lambda C,\quad \frac{\partial\sigma}{\partial t}="
                 r"-v_s\frac{\partial C}{\partial z},\quad \lambda=\lambda_0\left(1-\frac{\sigma}{\sigma_u}\right),\quad "
                 r"\varepsilon=\varepsilon_0-\frac{\sigma}{\rho_{deposit}}")
        st.markdown("**Upward flow:** the bed lifts when the Ergun pressure gradient equals its weight in water.")
        st.latex(r"\left.\frac{\Delta P}{L}\right|_{v_{mf}}=(1-\varepsilon)(\rho_{solid}-\rho)g")
        st.markdown(
            "**Calibration:** A and B (or an effective porosity) are fitted to net pressure drop by least squares. "
            "α or k is fitted separately to ln(inlet/outlet turbidity). Intervals are 95% limits from the fit's linearised covariance."
        )
        st.markdown(
            "**Assumptions:** clean bed (unless clogging is switched on), uniform packing, steady downflow, pure-water properties, "
            "one suspended-particle size, no straining or adsorption, and turbidity proportional to solids."
        )
        st.caption(
            "Ergun (1952) Chem. Eng. Prog. 48, 89–94 · Mehta & Hawley (1969) Ind. Eng. Chem. Process Des. Dev. 8, 280–282 · "
            "Yao, Habibian & O'Melia (1971) Environ. Sci. Technol. 5, 1105–1112 · "
            "Tufenkji & Elimelech (2004) Environ. Sci. Technol. 38, 529–536 · "
            "Iwasaki (1937) J. AWWA 29, 1591–1602 · Kell (1975) J. Chem. Eng. Data 20, 97–105"
        )
