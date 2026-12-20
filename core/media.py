"""Packing media library, loaded from ``data/media_library.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from core import checks

LIBRARY_PATH = Path(__file__).resolve().parent.parent / "data" / "media_library.yaml"
CUSTOM_KEY = "custom"


@dataclass(frozen=True)
class Media:
    """One packing medium. Diameters are in mm, density in kg/m³."""

    key: str
    name: str
    diameter_mm: float
    diameter_range_mm: tuple[float, float]
    sphericity: float
    sphericity_range: tuple[float, float]
    porosity: float
    porosity_dense: float
    porosity_loose: float
    density_kg_m3: float
    contact_factor: float
    basis: str
    source: str
    notes: str

    def __post_init__(self) -> None:
        checks.positive(f"{self.name}: particle diameter", self.diameter_mm)
        checks.fraction(f"{self.name}: sphericity", self.sphericity, allow_one=True)
        checks.fraction(f"{self.name}: porosity", self.porosity)
        checks.positive(f"{self.name}: density", self.density_kg_m3)
        checks.positive(f"{self.name}: contact factor", self.contact_factor)
        if self.basis not in {"literature", "assumption"}:
            raise checks.InputError(f"{self.name}: basis must be 'literature' or 'assumption'.")


@lru_cache(maxsize=None)
def load_library(path: Path = LIBRARY_PATH) -> dict[str, Media]:
    """Return all media, keyed by identifier, in file order."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    library = {}
    for key, entry in raw.items():
        entry = dict(entry)
        for field in ("diameter_range_mm", "sphericity_range"):
            entry[field] = tuple(entry[field])
        library[key] = Media(key=key, **entry)
    return library


def standard_media() -> list[Media]:
    """The five library media, without the custom entry."""
    return [m for m in load_library().values() if m.key != CUSTOM_KEY]
