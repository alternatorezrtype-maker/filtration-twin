"""Tests for optimization, clogging, upflow and live readings."""

import time
from dataclasses import replace

import numpy as np
import pytest

from core import clogging, filtration, hydraulics, optimization, simulation
from core.checks import InputError
from core.optimization import MAX_REMOVAL, MIN_ENERGY, MIN_POWER, Goal, SearchSpace
from core.serial_reader import DemoDevice, LiveReader, SensorError, average, open_port, parse_line
from core.simulation import SimulationInputs, run

BASE = SimulationInputs()
MEDIA = ["silica_sand", "gravel", "activated_carbon", "ceramic_beads", "glass_beads"]
SPACE = SearchSpace((0.05, 1.0), (BASE.flow, BASE.flow))


def optimize(goal, space=SPACE, media=MEDIA, base=BASE):
    return optimization.optimize(base, "silica_sand", media, goal, space)


# ---------------------------------------------------------- optimization
@pytest.mark.parametrize("model", list(filtration.MODEL_NAMES))
@pytest.mark.parametrize("objective", [MIN_POWER, MIN_ENERGY, MAX_REMOVAL])
def test_matches_brute_force(objective, model):
    """No point of a much finer independent grid may beat the optimizer."""
    base = replace(BASE, filtration_model=model)
    best = optimize(Goal(objective, 70.0, 4.0), media=["silica_sand"], base=base).best
    length, size = np.meshgrid(np.linspace(0.05, 1.0, 500), np.linspace(0.4e-3, 1.2e-3, 500))
    grid = run(replace(base, bed_height=length, particle_diameter=size))
    ok = (grid.filtration.removal >= 0.70) & (grid.hydraulics.dp_bed <= 4000)
    score = {MIN_POWER: grid.hydraulics.power_shaft, MIN_ENERGY: grid.hydraulics.specific_energy_kwh_m3,
             MAX_REMOVAL: -grid.filtration.log_removal}[objective]
    found = {MIN_POWER: best.result.hydraulics.power_shaft, MIN_ENERGY: best.result.hydraulics.specific_energy_kwh_m3,
             MAX_REMOVAL: -best.result.filtration.log_removal}[objective]
    brute = score[ok].min()
    assert found <= brute + 1e-5 * abs(brute)
    assert found == pytest.approx(brute, rel=0.02)
    assert best.result.filtration.removal >= 0.70 - 1e-5
    assert best.result.hydraulics.dp_bed <= 4000 * (1 + 1e-5)


def test_best_material_is_chosen_and_failures_are_explained():
    outcome = optimize(Goal(MIN_POWER, 80.0, 5.0))
    powers = [c.result.hydraulics.power_shaft for c in outcome.candidates]
    assert powers == sorted(powers) and outcome.best is outcome.candidates[0]
    assert "at most" in outcome.failures["gravel"]


def test_impossible_targets_give_no_design():
    outcome = optimize(Goal(MIN_POWER, 99.9, 0.1))
    assert outcome.best is None and set(outcome.failures) == set(MEDIA)


def test_narrow_feasible_region_between_grid_points_is_found():
    one = optimize(Goal(MAX_REMOVAL, None, 2.0), media=["silica_sand"]).best
    limit = 100 * one.result.filtration.removal
    again = optimize(Goal(MIN_POWER, limit - 1e-3, 2.0), media=["silica_sand"])
    assert again.best is not None


def test_fixed_design_and_flow_range():
    fixed = SearchSpace((0.3, 0.3), (BASE.flow, BASE.flow), (0.7e-3, 0.7e-3))
    best = optimize(Goal(MIN_POWER, 50.0, 5.0), fixed, ["silica_sand"]).best
    assert best.result.hydraulics.dp_bed == pytest.approx(run(BASE).hydraulics.dp_bed)
    ranged = replace(SPACE, flow=(BASE.flow, 5 * BASE.flow))
    best = optimize(Goal(MIN_POWER, 80.0, 5.0), ranged).best
    assert best.inputs.flow >= BASE.flow * (1 - 1e-9)


def test_wall_ratio_is_respected():
    narrow = replace(BASE, column_diameter=0.01)
    outcome = optimize(Goal(MAX_REMOVAL, None, 100.0), base=narrow)
    assert "too large" in outcome.failures["gravel"]
    assert all(c.result.hydraulics.wall_ratio >= 10 - 1e-6 for c in outcome.candidates)


@pytest.mark.parametrize("goal, space, media", [
    (Goal(MIN_POWER, None, 5.0), SPACE, MEDIA),
    (Goal(MIN_POWER, 80.0, 5.0), SearchSpace((1.0, 0.1), (1e-6, 1e-6)), MEDIA),
    (Goal(MIN_POWER, 80.0, 5.0), SPACE, []),
    (Goal(MIN_POWER, 80.0, -1.0), SPACE, MEDIA),
])
def test_bad_goals_are_rejected(goal, space, media):
    with pytest.raises(InputError):
        optimize(goal, space, media)


def test_pareto_front_is_not_dominated():
    table = optimization.pareto(BASE, "silica_sand", MEDIA, Goal(MIN_POWER, 80.0, 5.0), SPACE, points=20)
    front = table[table["front"]]
    assert len(front) > 5 and (table["dP_kPa"] <= 5.0).all()
    for _, p in front.iterrows():
        better = (table["energy_Wh_m3"] <= p["energy_Wh_m3"]) & (table["removal_pct"] > p["removal_pct"])
        assert not better.any()
    best = optimize(Goal(MIN_ENERGY, 80.0, 5.0)).best
    cheapest = front[front["removal_pct"] >= 80]["energy_Wh_m3"].min()
    assert 1000 * best.result.hydraulics.specific_energy_kwh_m3 <= cheapest * (1 + 1e-6)


# -------------------------------------------------------------- clogging
def test_clogging_starts_clean_and_conserves_mass():
    r = clogging.simulate(BASE, 1.5, 24.0)
    clean = run(BASE)
    assert r.dp_kpa[0] == pytest.approx(clean.hydraulics.dp_bed / 1000)
    assert r.effluent_ntu[0] == pytest.approx(clean.filtration.effluent_ntu)
    assert r.mass_out + r.mass_held == pytest.approx(r.mass_in, rel=1e-9)
    assert np.all(np.diff(r.dp_kpa) > 0)
    assert np.all(np.diff(r.deposit) <= 0)  # most deposit at the inlet
    assert np.all(r.deposit <= 5.0)


def test_clogging_does_not_depend_on_step_size():
    coarse, fine = clogging.simulate(BASE, 1.5, 24.0), clogging.simulate(BASE, 1.5, 24.0, steps=4000)
    assert coarse.dp_kpa[-1] == pytest.approx(fine.dp_kpa[-1], rel=2e-3)
    assert coarse.effluent_ntu[-1] == pytest.approx(fine.effluent_ntu[-1], rel=2e-3)


def test_clogging_matches_exact_solution():
    """For lambda = lambda0(1 - s/su) the Bohart-Adams solution is exact."""
    r = clogging.simulate(BASE, 1.5, 24.0, steps=4000)
    clean = run(BASE)
    c0 = 0.030
    v = clean.hydraulics.superficial_velocity
    total = clean.filtration.log_removal * np.log(10)
    k = total / BASE.bed_height * v * c0 * 24 * 3600 / 5.0
    exact = 20.0 * np.exp(k) / (np.exp(k) + np.exp(total) - 1)
    assert r.effluent_ntu[-1] == pytest.approx(exact, rel=5e-3)


def test_clogging_rejects_impossible_settings():
    with pytest.raises(InputError):
        clogging.simulate(BASE, 1.5, 24.0, capacity=20.0, deposit_density=50.0)
    with pytest.raises(InputError):
        clogging.simulate(BASE, 1.5, 0.0)


def test_clean_water_never_clogs():
    r = clogging.simulate(replace(BASE, influent_ntu=0.0), 1.5, 24.0)
    assert r.dp_kpa[-1] == pytest.approx(r.dp_kpa[0])


def test_time_to_reach():
    t, y = np.array([0.0, 1.0, 2.0]), np.array([0.0, 10.0, 30.0])
    assert clogging.time_to_reach(t, y, 20.0) == pytest.approx(1.5)
    assert clogging.time_to_reach(t, y, 99.0) is None
    assert clogging.time_to_reach(t, y, -1.0) == 0.0


# ---------------------------------------------------------------- upflow
def test_fluidization_velocity_balances_weight():
    v = simulation.fluidization_velocity(BASE, 2650.0)
    result = run(BASE)
    drag = sum(hydraulics.ergun_pressure_drop(v, 1.0, 0.7e-3, 0.8, 0.42, result.density, result.viscosity))
    assert drag == pytest.approx(0.58 * (2650 - result.density) * 9.81)


def test_upflow_warning_levels():
    assert simulation.upflow_warning(BASE, 2650.0) is None
    assert "close" in simulation.upflow_warning(replace(BASE, flow=2.2 * BASE.flow), 2650.0)
    assert "will fluidize" in simulation.upflow_warning(replace(BASE, flow=4 * BASE.flow), 2650.0)
    assert "will fluidize" in simulation.upflow_warning(BASE, 950.0)  # floating media


# ----------------------------------------------------------- live readings
def test_line_protocol():
    r = parse_line("0.203, 1.18,19.8,8.4\r\n", 3.0)
    assert (r.flow_lpm, r.dp_kpa, r.ntu_in, r.ntu_out, r.seconds) == (0.203, 1.18, 19.8, 8.4, 3.0)
    assert np.isnan(parse_line("0.2,1.1").ntu_in)
    assert np.isnan(parse_line("0.2,1.1,,5").ntu_in) and parse_line("0.2,1.1,,5").ntu_out == 5
    for bad in ("", "# note", "Q_lpm,dP_kPa", "0.2", "1,2,3,4,5", "nan,1", "-1,2", "0.2,1.1,x"):
        assert parse_line(bad) is None


def _wait(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_reader_collects_averages_and_stops():
    lines = iter(["junk"] + ["0.2,1.0,20,8"] * 100_000)
    reader = LiveReader(DemoDevice(lambda: next(lines), interval=0.001))
    assert _wait(lambda: len(reader.readings()) >= 10)
    assert reader.ignored == 1
    mean = average(reader.readings())
    assert mean["flow_lpm"] == pytest.approx(0.2) and mean["dp_kpa_scatter_pct"] == pytest.approx(0)
    reader.stop()
    assert not reader.running and reader.error is None


def test_unplugged_device_is_reported():
    class Broken:
        closed = False

        def readline(self):
            raise OSError("device removed")

        def close(self):
            self.closed = True

    device = Broken()
    reader = LiveReader(device)
    assert _wait(lambda: not reader.running)
    assert "lost" in reader.error and device.closed


def test_idle_reader_releases_the_port():
    reader = LiveReader(DemoDevice(lambda: "1,1", interval=0.01), idle_limit=0.05)
    assert _wait(lambda: not reader.running)
    assert "closed" in reader.error


def test_missing_port_gives_a_clear_message():
    with pytest.raises(SensorError, match="Could not open"):
        open_port("COM_DOES_NOT_EXIST", 9600)


def test_average_needs_enough_readings():
    assert average([parse_line("1,1")] * 3) is None
