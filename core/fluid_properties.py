"""Properties of pure liquid water at atmospheric pressure, 5 to 60 °C."""

from __future__ import annotations

import numpy as np

from core import checks

T_MIN_C = 5.0
T_MAX_C = 60.0


def _check_temperature(temperature_c) -> None:
    checks.in_range("Water temperature", temperature_c, T_MIN_C, T_MAX_C, "°C")


def water_density(temperature_c):
    """Density of water [kg/m³] from temperature [°C].

    Kell (1975), J. Chem. Eng. Data 20(1), 97-105.
    """
    _check_temperature(temperature_c)
    t = np.asarray(temperature_c, dtype=float)
    numerator = (
        999.83952
        + 16.945176 * t
        - 7.9870401e-3 * t**2
        - 46.170461e-6 * t**3
        + 105.56302e-9 * t**4
        - 280.54253e-12 * t**5
    )
    return (numerator / (1.0 + 16.879850e-3 * t))[()]


def water_viscosity(temperature_c):
    """Dynamic viscosity of water [Pa·s] from temperature [°C].

    Vogel-type equation: mu = 2.414e-5 * 10^(247.8 / (T_K - 140)).
    Within about 1.2 % of tabulated values from 5 to 60 °C.
    """
    _check_temperature(temperature_c)
    t_k = np.asarray(temperature_c, dtype=float) + 273.15
    return (2.414e-5 * 10.0 ** (247.8 / (t_k - 140.0)))[()]
