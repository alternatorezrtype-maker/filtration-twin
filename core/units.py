"""Unit conversions. Models work in SI only; convert at the edges.

Every function accepts scalars or NumPy arrays.
"""

from __future__ import annotations

from core import checks

G = 9.81
"""Gravitational acceleration [m/s²]."""


def lpm_to_m3s(q_lpm):
    """Flow rate: L/min -> m³/s."""
    return q_lpm / 60_000.0


def m3s_to_lpm(q_m3s):
    """Flow rate: m³/s -> L/min."""
    return q_m3s * 60_000.0


def mlpm_to_m3s(q_mlpm):
    """Flow rate: mL/min -> m³/s."""
    return q_mlpm / 60_000_000.0


def m3s_to_mlpm(q_m3s):
    """Flow rate: m³/s -> mL/min."""
    return q_m3s * 60_000_000.0


def mm_to_m(x):
    """Length: mm -> m."""
    return x / 1000.0


def m_to_mm(x):
    """Length: m -> mm."""
    return x * 1000.0


def cm_to_m(x):
    """Length: cm -> m."""
    return x / 100.0


def m_to_cm(x):
    """Length: m -> cm."""
    return x * 100.0


def um_to_m(x):
    """Length: µm -> m."""
    return x / 1_000_000.0


def pa_to_kpa(p):
    """Pressure: Pa -> kPa."""
    return p / 1000.0


def kpa_to_pa(p):
    """Pressure: kPa -> Pa."""
    return p * 1000.0


def pa_to_bar(p):
    """Pressure: Pa -> bar."""
    return p / 100_000.0


def pa_to_m_water(p, density):
    """Pressure [Pa] -> head [m of water] at the given density [kg/m³]."""
    checks.positive("Water density", density)
    return p / (density * G)


def ms_to_mh(v):
    """Velocity: m/s -> m/h (the usual unit for filtration rate)."""
    return v * 3600.0


def joule_per_m3_to_kwh_per_m3(e):
    """Specific energy: J/m³ (equal to Pa) -> kWh/m³."""
    return e / 3_600_000.0


def ntu_to_mgl(ntu, mgl_per_ntu):
    """Turbidity [NTU] -> suspended solids [mg/L], using a rig-specific factor."""
    checks.positive("NTU to mg/L factor", mgl_per_ntu)
    return ntu * mgl_per_ntu


def mgl_to_ntu(mgl, mgl_per_ntu):
    """Suspended solids [mg/L] -> turbidity [NTU], using a rig-specific factor."""
    checks.positive("NTU to mg/L factor", mgl_per_ntu)
    return mgl / mgl_per_ntu
