"""Rig profiles: calibrated constants saved as JSON."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path

from core.checks import InputError
from core.simulation import SimulationInputs, run

PROFILE_DIR = Path(__file__).resolve().parent.parent / "profiles"

# The fitted α or k only holds for the particle settings it was fitted with, so
# those settings are stored with it.
HYDRAULIC_FIELDS = ("ergun_a", "ergun_b", "hydraulic_porosity_factor", "wall_correction")
FILTRATION_FIELDS = ("filtration_model", "attachment", "contact_rate", "contact_size_exponent",
                     "suspended_diameter", "suspended_density", "hamaker")


@dataclass(frozen=True)
class RigProfile:
    """Calibrated settings in SI units. Either part may be missing (empty)."""

    name: str
    created: str
    source: str
    hydraulics: dict = field(default_factory=dict)
    filtration: dict = field(default_factory=dict)
    hydraulics_media: list[str] = field(default_factory=list)
    filtration_media: list[str] = field(default_factory=list)
    hydraulics_runs: int = 0
    filtration_runs: int = 0
    intervals: dict = field(default_factory=dict)  # label -> [value, low, high]

    def apply(self, inputs: SimulationInputs) -> SimulationInputs:
        """Return ``inputs`` with the calibrated settings put in."""
        return replace(inputs, **self.hydraulics, **self.filtration)


def create(name: str, source: str, **parts) -> RigProfile:
    """Make a profile stamped with the current time."""
    if not name.strip():
        raise InputError("Give the profile a name.")
    if not parts.get("hydraulics") and not parts.get("filtration"):
        raise InputError("There is nothing calibrated to save yet.")
    return RigProfile(name.strip(), datetime.now().isoformat(timespec="minutes"), source, **parts)


def pick(settings: SimulationInputs, names: tuple[str, ...]) -> dict:
    """The named settings as a dictionary."""
    return {n: getattr(settings, n) for n in names}


def _path(name: str, folder: Path) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not slug:
        raise InputError("The profile name needs at least one letter or number.")
    return folder / f"rig_{slug[:60]}.json"


def to_json(profile: RigProfile) -> str:
    """Serialise a profile."""
    return json.dumps(asdict(profile), indent=2, ensure_ascii=False)


def from_json(text: str | bytes) -> RigProfile:
    """Read and check a profile."""
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            raise ValueError
        known = {f.name for f in fields(RigProfile)}
        profile = RigProfile(**{k: v for k, v in data.items() if k in known})
        if not set(profile.hydraulics) <= set(HYDRAULIC_FIELDS) or not set(profile.filtration) <= set(FILTRATION_FIELDS):
            raise ValueError
        run(profile.apply(SimulationInputs()))
    except (ValueError, TypeError, AttributeError) as exc:
        detail = f" {exc}" if isinstance(exc, InputError) else ""
        raise InputError(f"This is not a valid rig profile.{detail}") from exc
    return profile


def save(profile: RigProfile, folder: Path | None = None) -> Path:
    """Write a profile, replacing one with the same name."""
    path = _path(profile.name, folder or PROFILE_DIR)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(profile), encoding="utf-8")
    return path


def load_all(folder: Path | None = None) -> dict[str, RigProfile]:
    """All readable profiles, by name. Damaged files are skipped."""
    found = {}
    for path in sorted((folder or PROFILE_DIR).glob("rig_*.json")):
        try:
            profile = from_json(path.read_text(encoding="utf-8"))
        except (InputError, OSError, UnicodeDecodeError):
            continue
        found[profile.name] = profile
    return found
