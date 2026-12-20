"""Every page must load and react to inputs without raising."""

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["app.py"] + [f"pages/{p.name}" for p in sorted((ROOT / "pages").glob("*.py"))]


@pytest.fixture(autouse=True)
def private_profiles(tmp_path, monkeypatch):
    """Keep tests away from the user's saved profiles."""
    monkeypatch.setattr("core.profiles.PROFILE_DIR", tmp_path)
    monkeypatch.setattr("ui.store.is_local", lambda: True)


def load(page: str, **state) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    if page != "app.py":
        at.switch_page(page).run()
    assert not at.exception, at.exception
    return at


EXTREMES = {
    "defaults": {},
    "gravel in a narrow column": dict(media="gravel", d_p_mm=20.0, column_cm=2.5),
    "grains wider than column": dict(d_p_mm=20.0, column_cm=1.0),
    "tiny grains": dict(d_p_mm=0.05, d_s_um=40.0),
    "limits low": dict(flow_lpm=0.005, height_cm=1.0, temperature=5.0, porosity=0.2, ntu_in=0.0),
    "limits high": dict(flow_lpm=20.0, height_cm=300.0, temperature=60.0, porosity=0.8, column_cm=1.0),
    "contact time": dict(model="contact_time"),
    "yao": dict(model="yao"),
    "clogging and upflow": dict(clog_on=True, upflow=True, flow_lpm=1.0),
    "live panel": dict(live_on=True),
}


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("state", EXTREMES.values(), ids=EXTREMES)
def test_page_loads(page, state):
    load(page, **state)


def test_impossible_geometry_shows_message():
    at = load("pages/1_Simulator.py", d_p_mm=20.0, column_cm=1.0)
    assert "smaller than the column" in at.error[0].value


def test_material_change_and_reset():
    at = load("app.py")
    at.sidebar.selectbox(key="media").select("gravel").run()
    assert at.number_input(key="d_p_mm").value == 3.0
    at.number_input(key="d_p_mm").set_value(5.0).run()
    at.sidebar.button[0].click().run()
    assert at.number_input(key="d_p_mm").value == 3.0


def test_flow_unit_change_keeps_flow():
    at = load("app.py")
    at.number_input(key="flow_lpm").set_value(0.35).run()
    before = at.metric[0].value
    at.sidebar.radio(key="flow_unit").set_value("mL/min").run()
    assert at.number_input(key="flow_mlpm").value == pytest.approx(350)
    assert at.metric[0].value == before


def test_settings_survive_page_change():
    at = load("app.py")
    at.number_input(key="height_cm").set_value(45.0).run()
    at.switch_page("pages/1_Simulator.py").run()
    assert at.number_input(key="height_cm").value == 45.0


def test_calibrate_save_and_use_profile():
    at = load("pages/6_Model_Calibration.py")
    next(b for b in at.button if b.label == "Save profile").click().run()
    assert not at.exception
    assert at.sidebar.selectbox(key="profile").value == "My rig"
    assert at.number_input(key="ergun_a").value == pytest.approx(175, rel=0.05)
    assert at.number_input(key="alpha").value == pytest.approx(0.22, rel=0.05)
    at.switch_page("app.py").run()
    assert at.number_input(key="ergun_a").value == pytest.approx(175, rel=0.05)
    assert any("calibrated profile 'My rig'" in c.value for c in at.caption)
    at.number_input(key="ergun_a").set_value(150.0).run()
    assert any("no longer applies" in w.value for w in at.sidebar.warning)
    at.sidebar.selectbox(key="profile").select_index(0).run()
    assert at.number_input(key="alpha").value == pytest.approx(0.30)


def test_blank_table_is_friendly():
    at = load("pages/5_Data_Import_Validation.py")
    next(b for b in at.button if b.label == "Start a blank table").click().run()
    assert not at.exception
    assert any("no usable measurements" in i.value for i in at.info)
    at.switch_page("pages/6_Model_Calibration.py").run()
    assert not at.exception


def test_optimized_design_moves_to_sidebar():
    at = load("pages/7_Optimization.py")
    next(b for b in at.button if b.label == "Use this design in the sidebar").click().run()
    assert not at.exception
    assert at.sidebar.selectbox(key="media").value != "silica_sand"
    assert at.number_input(key="height_cm").value == pytest.approx(60.0)


def test_impossible_target_is_explained():
    at = load("pages/7_Optimization.py")
    next(n for n in at.number_input if n.label.startswith("Maximum pressure")).set_value(0.01).run()
    assert not at.exception
    assert "No design meets these targets" in at.error[0].value


def test_live_demo_readings_reach_the_table():
    at = load("pages/5_Data_Import_Validation.py", live_on=True)
    next(s for s in at.selectbox if s.label == "Device").select("Demo device (made-up readings)").run()
    next(b for b in at.button if b.label == "Connect").click().run()
    reader = at.session_state["live_reader"]
    end = time.monotonic() + 20
    while len(reader.readings()) < 10 and time.monotonic() < end:
        time.sleep(0.2)
    at.run()
    before = len(at.session_state["lab_current"])
    at.button(key="live_add").click().run()
    assert not at.exception
    table = at.session_state["lab_current"]
    assert len(table) == before + 1 and table["run_id"].iloc[-1].startswith("DEMO-LIVE")
    at.toggle(key="live_on").set_value(False).run()
    assert not at.exception and not reader.running


def test_online_profiles_are_private_and_never_written(tmp_path, monkeypatch):
    monkeypatch.setattr("ui.store.is_local", lambda: False)
    at = load("pages/6_Model_Calibration.py")
    next(b for b in at.button if b.label == "Save profile").click().run()
    assert not at.exception
    assert at.sidebar.selectbox(key="profile").value == "My rig"
    assert list(tmp_path.iterdir()) == []
    other_visitor = load("app.py")
    assert "My rig" not in other_visitor.sidebar.selectbox(key="profile").options


@pytest.mark.parametrize("url, local", [
    ("http://localhost:8501/", True), ("http://127.0.0.1:8501/Simulator", True), ("http://[::1]:8501/", True),
    ("https://my-app.streamlit.app/", False), ("http://192.168.1.5:8501/", False),
    ("http://localhost.example.com/", False), ("", False), (None, False),
])
def test_local_detection(url, local):
    import importlib
    from types import SimpleNamespace
    from unittest.mock import patch

    import ui.store
    store = importlib.util.module_from_spec(ui.store.__spec__)
    ui.store.__spec__.loader.exec_module(store)
    with patch.object(store, "st", SimpleNamespace(context=SimpleNamespace(url=url))):
        assert store.is_local() is local


def test_calibration_opened_first_warns_about_demo_data():
    at = load("pages/6_Model_Calibration.py")
    assert any("synthetic demo data" in w.value for w in at.warning)
