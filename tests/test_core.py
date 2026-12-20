"""Tests for the physics layer."""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core import filtration, fluid_properties, hydraulics, media, simulation, uncertainty, units
from core.checks import InputError
from core.simulation import SimulationInputs, run

CORE = Path(__file__).resolve().parent.parent / "core"
BASE = SimulationInputs()
MODELS = list(filtration.MODEL_NAMES)


# ---------------------------------------------------------------- units
def test_unit_conversions():
    assert units.lpm_to_m3s(60.0) == pytest.approx(1e-3)
    assert units.m3s_to_lpm(units.lpm_to_m3s(0.37)) == pytest.approx(0.37)
    assert units.mlpm_to_m3s(1000.0) == pytest.approx(units.lpm_to_m3s(1.0))
    assert units.m3s_to_mlpm(units.mlpm_to_m3s(42.0)) == pytest.approx(42.0)
    assert units.mm_to_m(1.5) == pytest.approx(1.5e-3)
    assert units.cm_to_m(30.0) == pytest.approx(0.30)
    assert units.um_to_m(5.0) == pytest.approx(5e-6)
    assert units.kpa_to_pa(units.pa_to_kpa(321.0)) == pytest.approx(321.0)
    assert units.pa_to_bar(1e5) == pytest.approx(1.0)
    assert units.pa_to_m_water(9810.0, 1000.0) == pytest.approx(1.0)
    assert units.ms_to_mh(1e-3) == pytest.approx(3.6)
    assert units.joule_per_m3_to_kwh_per_m3(3.6e6) == pytest.approx(1.0)
    assert units.mgl_to_ntu(units.ntu_to_mgl(10.0, 1.5), 1.5) == pytest.approx(10.0)


# ------------------------------------------------------ water properties
@pytest.mark.parametrize(
    "t, density, viscosity",
    [(5, 999.97, 1.518e-3), (10, 999.70, 1.306e-3), (20, 998.21, 1.002e-3),
     (30, 995.65, 0.7975e-3), (60, 983.20, 0.466e-3)],
)
def test_water_matches_tables(t, density, viscosity):
    assert fluid_properties.water_density(t) == pytest.approx(density, rel=1e-4)
    assert fluid_properties.water_viscosity(t) == pytest.approx(viscosity, rel=0.015)


@pytest.mark.parametrize("t", [-5, 4.9, 60.1, float("nan"), float("inf")])
def test_water_rejects_bad_temperature(t):
    with pytest.raises(InputError):
        fluid_properties.water_density(t)
    with pytest.raises(InputError):
        fluid_properties.water_viscosity(t)


# ---------------------------------------------------------------- media
def test_media_library_is_complete_and_consistent():
    library = media.load_library()
    assert {"silica_sand", "gravel", "activated_carbon", "ceramic_beads", "glass_beads", "custom"} == set(library)
    assert len(media.standard_media()) == 5
    for m in library.values():
        assert m.diameter_range_mm[0] <= m.diameter_mm <= m.diameter_range_mm[1]
        assert m.sphericity_range[0] <= m.sphericity <= m.sphericity_range[1]
        assert m.porosity_dense <= m.porosity <= m.porosity_loose


# ----------------------------------------------------------- hydraulics
def test_ergun_hand_calculation():
    # v=0.01, L=1, d=1 mm, phi=1, eps=0.4, rho=1000, mu=1e-3
    # viscous  = 150 * 0.36/0.064 * 1e-3*0.01/1e-6  = 8437.5 Pa
    # inertial = 1.75 * 0.6/0.064 * 1000*1e-4/1e-3  = 1640.625 Pa
    viscous, inertial = hydraulics.ergun_pressure_drop(0.01, 1.0, 1e-3, 1.0, 0.4, 1000.0, 1e-3)
    assert viscous == pytest.approx(8437.5)
    assert inertial == pytest.approx(1640.625)


def _total(velocity):
    return sum(hydraulics.ergun_pressure_drop(velocity, 0.3, 1e-3, 0.8, 0.4, 1000.0, 1e-3))


def test_ergun_limits():
    assert _total(2e-7) / _total(1e-7) == pytest.approx(2.0, rel=1e-3)
    assert _total(200.0) / _total(100.0) == pytest.approx(4.0, rel=1e-3)


def test_default_case_matches_independent_arithmetic():
    result = run(BASE)
    h = result.hydraulics
    v = (0.2 / 60000) / (np.pi * 0.05**2 / 4)
    assert h.superficial_velocity == pytest.approx(v)
    assert h.interstitial_velocity == pytest.approx(v / 0.42)
    d = 0.8 * 0.7e-3
    assert h.reynolds_particle == pytest.approx(result.density * v * d / result.viscosity)
    assert h.reynolds_modified == pytest.approx(h.reynolds_particle / 0.58)
    assert h.dp_bed == pytest.approx(1100, rel=0.10)
    assert h.power_hydraulic == pytest.approx(BASE.flow * h.dp_bed)
    assert h.power_shaft == pytest.approx(h.power_hydraulic / 0.5)
    # Specific energy is shaft power divided by flow.
    assert h.specific_energy_kwh_m3 == pytest.approx(h.power_shaft / BASE.flow / 3.6e6)


def test_flow_regime_thresholds():
    assert hydraulics.flow_regime(9.9) == hydraulics.REGIME_LAMINAR
    assert hydraulics.flow_regime(10) == hydraulics.REGIME_TRANSITIONAL
    assert hydraulics.flow_regime(1000) == hydraulics.REGIME_TRANSITIONAL
    assert hydraulics.flow_regime(1001) == hydraulics.REGIME_TURBULENT


def test_pressure_drop_trends():
    dp = lambda **kw: run(replace(BASE, **kw)).hydraulics.dp_bed  # noqa: E731
    assert np.all(np.diff(dp(particle_diameter=np.linspace(3e-4, 3e-3, 30))) < 0)
    assert np.all(np.diff(dp(porosity=np.linspace(0.3, 0.6, 30))) < 0)
    assert np.all(np.diff(dp(flow=BASE.flow * np.linspace(0.1, 10, 30))) > 0)
    assert dp(bed_height=0.6) == pytest.approx(2 * dp())
    assert dp(temperature_c=40.0) < dp(temperature_c=10.0)


def test_wall_correction_raises_drop_and_fades_in_wide_columns():
    h = run(BASE).hydraulics
    corrected = run(replace(BASE, wall_correction=True)).hydraulics
    assert corrected.dp_bed > h.dp_bed
    assert hydraulics.wall_factor(1e-3, 100.0, 0.4) == pytest.approx(1.0, abs=1e-4)


def test_fittings_loss_affects_power_not_bed():
    base, extra = run(BASE).hydraulics, run(replace(BASE, extra_loss=5000.0)).hydraulics
    assert extra.dp_bed == base.dp_bed
    assert extra.dp_system == pytest.approx(base.dp_bed + 5000.0)
    assert extra.power_shaft > base.power_shaft


# ----------------------------------------------------------- filtration
def test_cft_hand_calculation():
    # 1.5 * 0.6 * 0.5 * 0.01 * 0.2 / 1e-3 = 0.9
    assert filtration.cft_exponent(0.01, 0.5, 0.4, 0.2, 1e-3) == pytest.approx(0.9)


def test_happel_parameter():
    # gamma³ = 0.6 -> about 37.9, evaluated by hand from the definition.
    assert filtration.happel_parameter(0.40) == pytest.approx(37.9, rel=0.01)


def test_contact_time_hand_calculation():
    # 0.005/s * 1 * (0.7/1.4)^1 * 200 s = 0.5
    assert filtration.contact_time_exponent(200.0, 0.005, 1.0, 1.4e-3, 1.0) == pytest.approx(0.5)


@pytest.mark.parametrize("model", MODELS)
def test_removal_trends_and_consistency(model):
    base = replace(BASE, filtration_model=model)
    removal = lambda **kw: run(replace(base, **kw)).filtration.removal  # noqa: E731
    assert np.all(np.diff(removal(bed_height=np.linspace(0.05, 1.0, 30))) > 0)
    assert np.all(np.diff(removal(particle_diameter=np.linspace(3e-4, 5e-3, 30))) < 0)
    f = run(base).filtration
    assert 0 < f.removal < 1
    assert f.removal + f.penetration == pytest.approx(1.0)
    assert 10 ** -f.log_removal == pytest.approx(f.penetration)
    assert f.effluent_ntu == pytest.approx(base.influent_ntu * f.penetration)


def test_default_removal_is_near_sixty_percent():
    assert run(BASE).filtration.removal == pytest.approx(0.60, abs=0.08)


def test_collection_minimum_near_one_micron():
    sizes = np.geomspace(0.05e-6, 10e-6, 200)
    eta = run(replace(BASE, suspended_diameter=sizes)).filtration.collector.total
    assert 0.3e-6 < sizes[np.argmin(eta)] < 3e-6


def test_light_particles_have_no_settling():
    f = run(replace(BASE, suspended_density=900.0)).filtration
    assert f.collector.gravity == 0 and np.isfinite(f.removal)


# --------------------------------------------------------- independence
def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module or ""} | {f"{node.module}.{a.name}" for a in node.names}
    return names


def test_models_do_not_import_each_other():
    assert "core.filtration" not in _imports(CORE / "hydraulics.py")
    assert "core.hydraulics" not in _imports(CORE / "filtration.py")


def test_core_never_imports_streamlit():
    for path in CORE.glob("*.py"):
        assert not any(n.split(".")[0] == "streamlit" for n in _imports(path)), path.name


def test_models_do_not_influence_each_other():
    base = run(BASE)
    hydraulic_only = run(replace(BASE, sphericity=0.6, ergun_a=200.0, wall_correction=True, extra_loss=1e4))
    assert hydraulic_only.filtration == base.filtration
    removal_only = run(replace(BASE, attachment=0.9, suspended_diameter=1e-6))
    assert removal_only.hydraulics == base.hydraulics


# ----------------------------------------------------- input validation
@pytest.mark.parametrize(
    "bad",
    [dict(porosity=0.0), dict(porosity=1.0), dict(sphericity=1.2), dict(flow=0.0), dict(flow=-1.0),
     dict(bed_height=0.0), dict(column_diameter=0.0), dict(particle_diameter=0.0),
     dict(particle_diameter=0.06), dict(pump_efficiency=0.0), dict(temperature_c=80.0),
     dict(attachment=0.0), dict(attachment=1.5), dict(flow=float("nan")), dict(influent_ntu=-1.0),
     dict(suspended_diameter=1e-3), dict(filtration_model="nope")],
)
def test_bad_inputs_raise_clear_errors(bad):
    with pytest.raises(InputError) as err:
        run(replace(BASE, **bad))
    assert len(str(err.value)) > 10


# --------------------------------------------------------------- sweeps
@pytest.mark.parametrize("field", list(simulation.VARIABLES))
def test_full_range_sweeps_are_finite(field):
    v = simulation.VARIABLES[field]
    low = max(v.low, 1.0)  if field == "column_diameter" else v.low
    df = simulation.sweep(BASE, field, low, v.high)
    assert np.isfinite(df.to_numpy()).all()


def test_sweep_agrees_with_single_run():
    df = simulation.sweep(BASE, "flow", 0.1, 0.3, points=3)
    expected = run(BASE).hydraulics.dp_bed / 1000
    assert df["flow"][1] == pytest.approx(0.2)
    assert df["dp_bed_kpa"][1] == pytest.approx(expected)


def test_grid_orientation():
    table = simulation.grid(BASE, "flow", 0.1, 0.5, "bed_height", 10, 50, "dp_bed_kpa", points=5)
    assert table.shape == (5, 5)
    expected = run(replace(BASE, flow=0.5 / 60000, bed_height=0.10)).hydraulics.dp_bed / 1000
    assert table.iloc[0, -1] == pytest.approx(expected)


def test_sweep_rejects_bad_ranges():
    with pytest.raises(InputError):
        simulation.sweep(BASE, "flow", 0.5, 0.1)
    with pytest.raises(InputError):
        simulation.sweep(BASE, "temperature_c", 0, 90)
    with pytest.raises(InputError):
        simulation.grid(BASE, "flow", 0.1, 0.5, "flow", 0.1, 0.5, "dp_bed_kpa")


def test_wall_warning():
    inputs = replace(BASE, particle_diameter=6e-3)
    assert any("Wall effect" in w for w in simulation.warnings(inputs, run(inputs)))


# ---------------------------------------------------------- uncertainty
EQUAL = {field: 0.05 for field in uncertainty.FIELDS}


def test_monte_carlo_is_reproducible_and_brackets_nominal():
    a = uncertainty.monte_carlo(BASE, EQUAL)
    b = uncertainty.monte_carlo(BASE, EQUAL)
    assert np.array_equal(a.dp_samples, b.dp_samples)
    assert a.dp_samples.size == 1000
    assert a.dp.low < a.dp.nominal < a.dp.high
    assert a.removal.low < a.removal.nominal < a.removal.high


def test_porosity_dominates_pressure_drop():
    widths = uncertainty.monte_carlo(BASE, EQUAL).dp_width_by_input
    assert max(widths, key=widths.get) == "porosity"


def test_sphericity_does_not_affect_removal():
    result = uncertainty.monte_carlo(BASE, EQUAL)
    assert result.removal_width_by_input["sphericity"] == pytest.approx(0.0, abs=1e-9)


def test_zero_tolerance_gives_zero_width():
    result = uncertainty.monte_carlo(BASE, {})
    assert result.dp.high == pytest.approx(result.dp.low)


def test_monte_carlo_stays_physical_at_limits():
    inputs = replace(BASE, sphericity=1.0, porosity=0.75)
    result = uncertainty.monte_carlo(inputs, {f: 0.5 for f in uncertainty.FIELDS})
    assert np.isfinite(result.dp_samples).all() and np.isfinite(result.removal_samples).all()
