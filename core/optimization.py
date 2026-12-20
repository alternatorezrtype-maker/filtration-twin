"""Design optimization: constrained single-objective search and Pareto front.

Materials are discrete, so each is searched separately and the best is kept.
For one material a grid scan finds good starting points and
``scipy.optimize.minimize`` (SLSQP) refines them. The grid makes the search
global in practice; the refinement lands exactly on the limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core import checks, units
from core.checks import InputError
from core.media import load_library
from core.simulation import SimulationInputs, SimulationResult, for_media, run

MIN_POWER = "power"
MIN_ENERGY = "energy"
MAX_REMOVAL = "removal"
OBJECTIVES = {
    MIN_POWER: "Lowest pump power",
    MIN_ENERGY: "Lowest energy per m³ of water",
    MAX_REMOVAL: "Highest removal",
}

_TOLERANCE = 1e-6
_GRID_POINTS = {0: 1, 1: 401, 2: 81, 3: 31}
_LABELS = {"bed_height": "bed height", "particle_diameter": "grain size", "flow": "flow rate"}


@dataclass(frozen=True)
class Goal:
    """What to optimize and the limits to respect (None = no limit)."""

    objective: str
    min_removal_pct: float | None = None
    max_dp_kpa: float | None = None  # across the bed
    min_wall_ratio: float = 10.0  # column diameter / grain diameter


@dataclass(frozen=True)
class SearchSpace:
    """Bounds (low, high) in SI units; equal values hold a variable fixed.

    ``particle_diameter`` of None uses each material's typical range.
    """

    bed_height: tuple[float, float]
    flow: tuple[float, float]
    particle_diameter: tuple[float, float] | None = None


@dataclass(frozen=True)
class Candidate:
    """Best design found for one material."""

    media: str
    inputs: SimulationInputs
    result: SimulationResult
    score: float  # lower is better
    at_bounds: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Outcome:
    """Best design overall (None if no material works), and per material."""

    best: Candidate | None
    candidates: list[Candidate]
    failures: dict[str, str]  # material key -> explanation


def _check(goal: Goal, space: SearchSpace, media: list[str]) -> None:
    if not media:
        raise InputError("Choose at least one material.")
    if goal.objective not in OBJECTIVES:
        raise InputError("Unknown objective.")
    if goal.min_removal_pct is not None:
        checks.in_range("Minimum removal", goal.min_removal_pct, 0.0, 99.9999, "%")
    if goal.max_dp_kpa is not None:
        checks.positive("Maximum pressure drop", goal.max_dp_kpa)
    if goal.objective != MAX_REMOVAL and not goal.min_removal_pct:
        raise InputError("Set a minimum removal above 0%. Otherwise the cheapest filter is no filter at all.")
    for name in ("bed_height", "flow", "particle_diameter"):
        bounds = getattr(space, name)
        if bounds is not None:
            checks.positive(_LABELS[name].capitalize(), bounds)
            if bounds[0] > bounds[1]:
                raise InputError(f"{_LABELS[name].capitalize()}: the minimum is above the maximum.")


def _bounds(case: SimulationInputs, key: str, goal: Goal, space: SearchSpace) -> dict[str, tuple[float, float]]:
    """Search bounds for one material, cut back to what the models and column allow."""
    low, high = space.particle_diameter or tuple(
        units.mm_to_m(d) for d in load_library()[key].diameter_range_mm)
    largest = case.column_diameter / max(goal.min_wall_ratio, 1.001)
    smallest = case.suspended_diameter * 1.01
    if low > largest * (1 + 1e-12):
        raise InputError(f"even the smallest grains ({units.m_to_mm(low):g} mm) are too large for this column.")
    if high < smallest:
        raise InputError("the grains are no larger than the suspended particles.")
    return {"bed_height": space.bed_height,
            "particle_diameter": (max(low, smallest), min(high, largest)),
            "flow": space.flow}


class _Problem:
    """One material's search, in log-scaled variables from 0 to 1."""

    def __init__(self, case: SimulationInputs, goal: Goal, bounds: dict[str, tuple[float, float]]):
        self.case, self.goal, self.bounds = case, goal, bounds
        self.free = [n for n, (lo, hi) in bounds.items() if hi > lo * (1 + 1e-9)]

    def inputs(self, x: np.ndarray) -> SimulationInputs:
        """Model inputs; the last axis of ``x`` runs over the free variables."""
        values = {n: lo for n, (lo, _) in self.bounds.items()}
        for i, name in enumerate(self.free):
            lo, hi = self.bounds[name]
            values[name] = lo * (hi / lo) ** x[..., i]
        return replace(self.case, **values)

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Objective (log scale, minimized) and constraint margins (>= 0 is feasible)."""
        result = run(self.inputs(x))
        shape = x.shape[:-1]
        log_removal = np.broadcast_to(result.filtration.log_removal, shape)
        objective = {
            MIN_POWER: lambda: np.log(result.hydraulics.power_shaft),
            MIN_ENERGY: lambda: np.log(result.hydraulics.specific_energy_kwh_m3),
            MAX_REMOVAL: lambda: -np.log(log_removal),
        }[self.goal.objective]()
        margins = []
        if self.goal.min_removal_pct:
            target = -np.log10(1.0 - self.goal.min_removal_pct / 100.0)
            margins.append(np.log(log_removal / target))
        if self.goal.max_dp_kpa is not None:
            margins.append(np.log(units.kpa_to_pa(self.goal.max_dp_kpa) / result.hydraulics.dp_bed))
        margins = [np.broadcast_to(m, shape) for m in margins] or [np.zeros(shape)]
        return np.broadcast_to(objective, shape), np.stack(margins, axis=-1)

    def grid(self) -> np.ndarray:
        """Regular grid of starting points."""
        n = len(self.free)
        if n == 0:
            return np.zeros((1, 0))
        axes = np.meshgrid(*[np.linspace(0, 1, _GRID_POINTS[n])] * n, indexing="ij")
        return np.stack([a.ravel() for a in axes], axis=-1)

    def solve(self) -> np.ndarray | None:
        """Best feasible point, or None."""
        x = self.grid()
        score, margins = self.evaluate(x)
        worst = margins.min(axis=-1)
        box = [(0.0, 1.0)] * len(self.free)
        feasible = worst >= -_TOLERANCE
        if not feasible.any():
            if not self.free:
                return None
            # The feasible region may fall between grid points: reduce the violation.
            for start in x[np.argsort(-worst)[:3]]:
                fix = minimize(lambda p: float(np.sum(np.minimum(self.evaluate(p)[1] - 1e-5, 0.0) ** 2)),
                               start, method="L-BFGS-B", bounds=box)
                if self.evaluate(fix.x)[1].min() >= -_TOLERANCE:
                    starts, best = [fix.x], fix.x
                    break
            else:
                return None
        else:
            order = np.flatnonzero(feasible)[np.argsort(score[feasible])]
            starts, best = x[order[:3]], x[order[0]]
        if not self.free:
            return best
        best_score = float(self.evaluate(best)[0])
        for start in starts:
            trial = minimize(lambda p: float(self.evaluate(p)[0]), start, method="SLSQP", bounds=box,
                             constraints={"type": "ineq", "fun": lambda p: self.evaluate(p)[1]},
                             options={"maxiter": 200, "ftol": 1e-12})
            point = np.clip(trial.x, 0.0, 1.0)
            if not np.all(np.isfinite(point)):
                continue
            value, margin = self.evaluate(point)
            if margin.min() >= -_TOLERANCE and float(value) < best_score:
                best, best_score = point, float(value)
        return best

    def why_not(self) -> str:
        """Explain an infeasible search in terms of what could be reached."""
        result = run(self.inputs(self.grid()))
        shape = self.grid().shape[:-1]
        removal = np.broadcast_to(100 * result.filtration.removal, shape)
        dp = np.broadcast_to(units.pa_to_kpa(result.hydraulics.dp_bed), shape)
        parts, goal = [], self.goal
        within = dp <= goal.max_dp_kpa if goal.max_dp_kpa is not None else np.ones(shape, bool)
        if not within.any():
            return f"the lowest possible pressure drop is {dp.min():.3g} kPa, above the limit."
        if goal.min_removal_pct:
            parts.append(f"removal reaches at most {removal[within].max():.1f}%"
                         + (" within the pressure limit" if goal.max_dp_kpa is not None else ""))
            enough = removal >= goal.min_removal_pct
            if goal.max_dp_kpa is not None and enough.any():
                parts.append(f"meeting the removal target takes about {dp[enough].min():.3g} kPa")
        return "; ".join(parts) + "."


def optimize(base: SimulationInputs, base_media: str, media: list[str], goal: Goal, space: SearchSpace) -> Outcome:
    """Find the best design over the chosen materials.

    The material selected in the app keeps its edited porosity and sphericity;
    the others use library values.
    """
    _check(goal, space, media)
    candidates, failures = [], {}
    for key in media:
        case = for_media(base, base_media, key)
        try:
            problem = _Problem(case, goal, _bounds(case, key, goal, space))
            point = problem.solve()
            if point is None:
                failures[key] = problem.why_not()
                continue
            chosen = problem.inputs(point)
            chosen = replace(chosen, **{n: float(getattr(chosen, n)) for n in _LABELS})
            at = []
            for i, name in enumerate(problem.free):
                if point[i] < 1e-3:
                    at.append(f"smallest {_LABELS[name]}")
                elif point[i] > 1 - 1e-3:
                    at.append(f"largest {_LABELS[name]}")
            candidates.append(Candidate(key, chosen, run(chosen), float(problem.evaluate(point)[0]), at))
        except InputError as exc:
            failures[key] = str(exc)
    candidates.sort(key=lambda c: c.score)
    return Outcome(candidates[0] if candidates else None, candidates, failures)


def pareto(base: SimulationInputs, base_media: str, media: list[str], goal: Goal, space: SearchSpace,
           points: int = 40) -> pd.DataFrame:
    """Energy and removal over a design grid.

    Respects the pressure limit and wall ratio, not the removal target. The
    ``front`` column marks designs that no other design beats on both measures.
    Columns use display units; energy is in Wh/m³.
    """
    _check(replace(goal, objective=MAX_REMOVAL), space, media)
    frames = []
    for key in media:
        case = for_media(base, base_media, key)
        try:
            bounds = _bounds(case, key, goal, space)
        except InputError:
            continue
        axes = [np.geomspace(lo, hi, (points if name != "flow" else 8)) if hi > lo * (1 + 1e-9) else np.array([lo])
                for name, (lo, hi) in bounds.items()]
        height, diameter, flow = (a.ravel() for a in np.meshgrid(*axes, indexing="ij"))
        result = run(replace(case, bed_height=height, particle_diameter=diameter, flow=flow))
        frames.append(pd.DataFrame({
            "media": key, "d_p_mm": units.m_to_mm(diameter), "L_cm": units.m_to_cm(height),
            "Q_lpm": units.m3s_to_lpm(flow), "dP_kPa": units.pa_to_kpa(result.hydraulics.dp_bed),
            "power_mW": 1000 * result.hydraulics.power_shaft,
            "energy_Wh_m3": 1000 * result.hydraulics.specific_energy_kwh_m3,
            "removal_pct": 100 * result.filtration.removal,
        }))
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames, ignore_index=True)
    if goal.max_dp_kpa is not None:
        table = table[table["dP_kPa"] <= goal.max_dp_kpa]
    table = table.sort_values(["energy_Wh_m3", "removal_pct"], ascending=[True, False], ignore_index=True)
    best_so_far = table["removal_pct"].cummax().shift(fill_value=-1.0)
    return table.assign(front=table["removal_pct"] > best_so_far)
