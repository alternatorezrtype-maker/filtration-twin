"""Input validation shared by every model.

All checks accept scalars or NumPy arrays and raise :class:`InputError` with a
message that can be shown to the user as it is.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


class InputError(ValueError):
    """An input is missing, non-finite or physically impossible."""


def _finite(name: str, value: ArrayLike) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be a number.") from exc
    if not np.all(np.isfinite(arr)):
        raise InputError(f"{name} must be a finite number.")
    return arr


def positive(name: str, value: ArrayLike) -> None:
    """Require value > 0."""
    if np.any(_finite(name, value) <= 0):
        raise InputError(f"{name} must be greater than zero.")


def non_negative(name: str, value: ArrayLike) -> None:
    """Require value >= 0."""
    if np.any(_finite(name, value) < 0):
        raise InputError(f"{name} cannot be negative.")


def fraction(name: str, value: ArrayLike, *, allow_one: bool = False) -> None:
    """Require 0 < value < 1, or 0 < value <= 1 when ``allow_one`` is set."""
    arr = _finite(name, value)
    too_high = arr > 1 if allow_one else arr >= 1
    if np.any(arr <= 0) or np.any(too_high):
        upper = "up to and including 1" if allow_one else "below 1"
        raise InputError(f"{name} must be above 0 and {upper}.")


def in_range(name: str, value: ArrayLike, low: float, high: float, unit: str = "") -> None:
    """Require low <= value <= high."""
    arr = _finite(name, value)
    if np.any(arr < low) or np.any(arr > high):
        raise InputError(f"{name} must be between {low:g} and {high:g} {unit}".rstrip() + ".")
