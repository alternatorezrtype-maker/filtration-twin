"""Tests for lab data, metrics, calibration, profiles and planning."""

import io
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from core import calibration, filtration, lab_data, planner, profiles, sample_data
from core.checks import InputError
from core.simulation import SimulationInputs, run
from core.validation import compare, metrics

BASE = SimulationInputs()


def prepare(raw, **kw):
    return lab_data.prepare(pd.DataFrame(raw), BASE, "silica_sand", **kw)


# ----------------------------------------------------------- reading CSVs
@pytest.mark.parametrize("header", [
    "Q_lpm,dP_measured_kPa,NTU_in,NTU_out",
    "Flow Rate (L/min),Measured ΔP (kPa),Inlet Turbidity (NTU),Outlet Turbidity (NTU)",
])
def test_both_header_styles(header):
    raw = lab_data.read_csv(f"{header}\n0.2,1.1,20,8\n".encode("utf-8-sig"))
    row = prepare(raw).rows.iloc[0]
    assert (row["Q_lpm"], row["dP_measured_kPa"]) == (0.2, 1.1)
    assert row["removal_pct"] == pytest.approx(60.0)


def test_units_in_headers_are_converted():
    row = prepare({"Q_mlpm": [200], "dP_measured_Pa": [1100], "D_mm": [50]}).rows.iloc[0]
    assert row["Q_lpm"] == pytest.approx(0.2)
    assert row["dP_measured_kPa"] == pytest.approx(1.1)
    assert row["D_cm"] == pytest.approx(5.0)


def test_semicolon_csv_with_decimal_commas():
    raw = lab_data.read_csv("Q_lpm;dP_measured_kPa\n0,2;1,1\n".encode())
    assert prepare(raw).rows["dP_measured_kPa"][0] == pytest.approx(1.1)


@pytest.mark.parametrize("raw, words", [
    ({"Q_lpm": [1]}, "Missing required column"),
    ({"Q": [1], "dP_measured_kPa": [1]}, "no unit"),
    ({"Q_lpm": [1], "Q_mlpm": [1], "dP_measured_kPa": [1]}, "Two columns"),
])
def test_bad_columns_are_explained(raw, words):
    with pytest.raises(InputError, match=words):
        prepare(raw)


@pytest.mark.parametrize("content", [b"", b"   \n"])
def test_empty_file(content):
    with pytest.raises(InputError):
        lab_data.read_csv(content)


def test_bad_rows_are_listed_and_good_rows_kept():
    data = prepare({"Q_lpm": ["0.2", "abc", "-1", None, "0.3"], "dP_measured_kPa": [1.1, 1, 1, 1, 1.7],
                    "media": ["silica_sand", "", "", "", "unobtainium"]})
    assert len(data.rows) == 1 and len(data.problems) == 4
    assert "Row 2" in data.problems[0] and "not a number" in data.problems[0]


def test_blank_properties_come_from_sidebar_or_library():
    base = replace(BASE, porosity=0.45)
    data = lab_data.prepare(pd.DataFrame({"Q_lpm": [0.2, 0.2], "dP_measured_kPa": [1, 1],
                                          "media": ["Silica sand", "glass_beads"]}), base, "silica_sand")
    assert list(data.rows["porosity"]) == [0.45, 0.38]


def test_turbidity_guardrails():
    removal = lab_data.removal_from_turbidity([20, 0, 10, 20], [5, 1, 12, 20])
    assert removal[0] == pytest.approx(75) and removal[3] == 0
    assert np.isnan(removal[1]) and np.isnan(removal[2])


def test_baseline_is_subtracted_and_column_wins():
    c = lab_data.fit_baseline([1, 2, 3], [0.15, 0.4, 0.75])  # 0.1 Q + 0.05 Q²
    assert c == pytest.approx((0.1, 0.05))
    data = prepare({"Q_lpm": [1, 1], "dP_measured_kPa": [6, 6], "dP_baseline_kPa": [None, 1]}, baseline=c)
    assert list(data.rows["dP_bed_kPa"]) == pytest.approx([5.85, 5.0])


def test_reading_below_baseline_is_not_used():
    data = prepare({"Q_lpm": [1.0], "dP_measured_kPa": [0.1], "dP_baseline_kPa": [0.2]})
    assert np.isnan(data.rows["dP_bed_kPa"][0]) and data.notes


# --------------------------------------------------------------- metrics
def test_metrics_by_hand():
    m = metrics([1, 2, 4], [1.1, 1.8, 4.4])
    assert m.mae == pytest.approx(0.7 / 3)
    assert m.bias == pytest.approx(0.3 / 3)
    assert m.rmse == pytest.approx(np.sqrt(0.21 / 3))
    assert m.mape == pytest.approx(10.0)
    assert m.r2 == pytest.approx(1 - 0.21 / (14 / 3))


def test_metrics_edge_cases():
    assert metrics([], []).count == 0 and metrics([], []).mae is None
    assert metrics([2], [3]).r2 is None and metrics([2], [3]).mae == 1
    assert metrics([2, 2, 2], [1, 2, 3]).r2 is None
    assert metrics([0, 0], [1, 1]).mape is None
    assert metrics([1, np.nan], [1, 5]).count == 1


# ----------------------------------------------------------- calibration
def test_recovers_truth_from_clean_data():
    rows = prepare(sample_data.generate(dp_noise=0, sensor_noise_kpa=0, ntu_noise=0)).rows
    fit = calibration.fit_hydraulics(rows, BASE)
    assert fit.settings.ergun_a == pytest.approx(sample_data.TRUE_A, rel=2e-3)
    assert fit.settings.ergun_b == pytest.approx(sample_data.TRUE_B, rel=5e-3)
    assert calibration.fit_filtration(rows, BASE).settings.attachment == pytest.approx(sample_data.TRUE_ALPHA, rel=3e-3)


@pytest.mark.parametrize("seed", range(6))
def test_recovers_truth_from_noisy_data(seed):
    rows = prepare(sample_data.generate(seed=seed)).rows
    hydraulic, removal = calibration.fit_hydraulics(rows, BASE), calibration.fit_filtration(rows, BASE)
    assert hydraulic.settings.ergun_a == pytest.approx(sample_data.TRUE_A, rel=0.05)
    assert hydraulic.settings.ergun_b == pytest.approx(sample_data.TRUE_B, rel=0.12)
    assert removal.settings.attachment == pytest.approx(sample_data.TRUE_ALPHA, rel=0.05)
    assert hydraulic.after.rmse < hydraulic.before.rmse and removal.after.rmse < removal.before.rmse


def test_intervals_have_about_the_stated_coverage():
    hits = 0
    for seed in range(60):
        rows = prepare(sample_data.generate(seed=100 + seed)).rows
        p = calibration.fit_filtration(rows, BASE).parameters[0]
        hits += p.low <= sample_data.TRUE_ALPHA <= p.high
    assert hits >= 48


def test_contact_time_rate_is_recovered():
    truth = replace(BASE, filtration_model=filtration.CONTACT_TIME, contact_rate=0.5 / 60)
    flows = np.array([0.1, 0.2, 0.3, 0.5])
    out = run(replace(truth, flow=flows / 60000)).filtration.effluent_ntu
    rows = prepare({"Q_lpm": flows, "dP_measured_kPa": 1.0, "NTU_in": 20.0, "NTU_out": out}).rows
    fit = calibration.fit_filtration(rows, replace(truth, contact_rate=0.3 / 60))
    assert fit.parameters[0].value == pytest.approx(0.5, rel=1e-4)


def test_effective_porosity_is_recovered_and_never_touches_removal():
    truth = replace(BASE, hydraulic_porosity_factor=0.95)
    flows = np.array([0.1, 0.2, 0.3, 0.5])
    dp = run(replace(truth, flow=flows / 60000)).hydraulics.dp_bed / 1000
    rows = prepare({"Q_lpm": flows, "dP_measured_kPa": dp}).rows
    fit = calibration.fit_hydraulics(rows, BASE, calibration.POROSITY)
    assert fit.settings.hydraulic_porosity_factor == pytest.approx(0.95, rel=1e-4)
    assert run(fit.settings).filtration == run(BASE).filtration


def test_laminar_only_data_warns_about_b():
    rows = prepare(sample_data.generate()).rows
    fit = calibration.fit_hydraulics(rows[rows["media"] == "silica_sand"], BASE)
    assert any("Ergun B" in w for w in fit.warnings)


def test_too_little_data_is_explained():
    rows = prepare({"Q_lpm": [0.2, 0.3], "dP_measured_kPa": [1.1, 1.7]}).rows
    with pytest.raises(InputError, match="at least"):
        calibration.fit_hydraulics(rows, BASE)
    with pytest.raises(InputError, match="at least"):
        calibration.fit_filtration(rows, BASE)


def test_shipped_sample_matches_generator():
    shipped = pd.read_csv(sample_data.SAMPLE_PATH)
    pd.testing.assert_frame_equal(shipped, pd.read_csv(io.StringIO(sample_data.generate().to_csv(index=False))))
    assert not prepare(shipped).problems


# -------------------------------------------------------------- profiles
def _profile(name="Rig ../../A"):
    settings = replace(BASE, ergun_a=175.0, attachment=0.22)
    return profiles.create(name, "test", hydraulics=profiles.pick(settings, profiles.HYDRAULIC_FIELDS),
                           filtration=profiles.pick(settings, profiles.FILTRATION_FIELDS))


def test_profile_round_trip_stays_in_folder(tmp_path):
    path = profiles.save(_profile(), tmp_path)
    assert path.parent == tmp_path
    loaded = profiles.load_all(tmp_path)["Rig ../../A"]
    assert loaded == _profile() or loaded.hydraulics == _profile().hydraulics
    assert loaded.apply(BASE).ergun_a == 175.0


@pytest.mark.parametrize("text", [
    "", "[]", "{}", '{"name": "x"}', '{"name":"x","created":"","source":"","hydraulics":{"flow":1}}',
    '{"name":"x","created":"","source":"","hydraulics":{"ergun_a":-5}}',
    '{"name":"x","created":"","source":"","hydraulics":{"ergun_a":NaN}}',
    '{"name":"x","created":"","source":"","filtration":{"attachment":"big"}}',
])
def test_bad_profiles_are_rejected(text):
    with pytest.raises(InputError):
        profiles.from_json(text)


def test_empty_profile_cannot_be_made():
    with pytest.raises(InputError):
        profiles.create("x", "test")


# --------------------------------------------------------------- planner
LIMITS = planner.RigLimits(1.0, 100.0, 0.05, 10.0)


def plan(**kw):
    args = dict(media=["silica_sand", "gravel"], diameters_mm=None, heights_cm=[30.0],
                flows_lpm=[0.2, 0.5, 2.0], replicates=2, limits=LIMITS) | kw
    return planner.test_matrix(BASE, "silica_sand", **args)


def test_plan_size_and_flags():
    df = plan()
    assert len(df) == 2 * 5 * 2  # up 3, down 2
    assert df.loc[df["Q_lpm"] == 2.0, "check"].str.contains("pump maximum").all()
    sand = df[(df["media"] == "silica_sand") & (df["Q_lpm"] == 0.2)].iloc[0]
    assert sand["check"] == "OK"
    assert sand["predicted_dP_kPa"] == pytest.approx(run(BASE).hydraulics.dp_bed / 1000, abs=1e-3)


def test_filled_plan_imports_again():
    df = plan()
    raw = lab_data.read_csv(df.to_csv(index=False).encode())
    untouched = lab_data.prepare(raw, BASE, "silica_sand")
    assert untouched.rows.empty and not untouched.problems
    raw["dP_measured_kPa"] = raw["predicted_dP_kPa"]
    data = lab_data.prepare(raw, BASE, "silica_sand")
    assert len(data.rows) == len(df) and not data.problems
    assert metrics(*compare(data.rows, BASE)[["dP_bed_kPa", "dP_predicted_kPa"]].to_numpy().T).mape < 0.1


def test_plan_limits_and_text():
    with pytest.raises(InputError, match="limit"):
        plan(replicates=200)
    with pytest.raises(InputError):
        planner.parse_levels("0.2, x", "Flow")
    with pytest.raises(InputError):
        planner.parse_levels("0, 1", "Flow")
    assert planner.parse_levels("0.4; 0.2,0.2", "Flow") == [0.2, 0.4]
    assert planner.recommended_sensor_kpa(1.0) == 2
    assert planner.recommended_sensor_kpa(1e4) is None
