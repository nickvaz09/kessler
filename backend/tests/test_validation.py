"""The accuracy reports the Watch page shows, and the scripts' own helpers."""
import json
import random
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import config
from backend.app.api import validation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "validation"))


def test_every_report_is_served(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    from backend.app.main import app
    with TestClient(app) as client:
        body = client.get("/validation").json()
    assert set(body["reports"]) == set(validation.NAMES)
    logs = body["reports"]["si_logs"]
    assert logs["audit"]["wrong"] == sum(logs["audit"]["causes"].values())
    planted = logs["planted_errors"]
    assert planted["planted"] == planted["caught"] + planted["marked"] + planted["missed"]
    for part in ("planted", "caught", "marked", "missed"):
        assert planted[part] == sum(k[part] for k in planted["by_kind"].values())
    found = body["reports"]["official_warnings"]
    assert found["warnings"] == found["compared"] + found["no_fresh_orbit_data"]
    assert 0 < found["no_working_satellite"] <= found["warnings"]
    visits = body["reports"]["approaches"]["station_visits"]
    assert visits["ships"] == len(visits["visits"]) >= visits["seen_before_arrival"]


def test_a_missing_or_broken_report_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VALIDATION_DIR", tmp_path)
    (tmp_path / "steering.json").write_text('{"measured_at": "2026-12-17T21:13:01Z"}')
    (tmp_path / "si_logs.json").write_text("{not json")
    (tmp_path / "approaches.json").write_text("[1]")
    assert validation.reports() == {"steering": {"measured_at": "2026-12-17T21:13:01Z"}}


def test_the_reports_hold_totals_only():
    """Official warnings may not be republished: no event, object or time of one."""
    report = json.loads((config.VALIDATION_DIR / "official_warnings.json").read_text())
    assert not any(isinstance(v, list) for v in report.values())


@pytest.mark.parametrize("kind, old, new, material", [
    ("miss", "139 m", "138 m", False),
    ("miss", "139 m", "239 m", True),
    ("tca", "11:33 UTC", "11:34 UTC", False),
    ("tca", "11:33 UTC", "12:33 UTC", True),
    ("pc", "3.66e-4", "3.65e-4", False),
    ("pc", "3.66e-4", "3.66e-5", True),
    ("total", "19", "20", True),
])
def test_a_planted_error_has_to_mislead(kind, old, new, material):
    import si_logs
    assert si_logs.is_material(kind, old, new) is material


def test_a_changed_digit_is_always_a_change():
    import si_logs
    rng = random.Random(1)
    for text in ("139 m", "#5418", "two", "3.66e-4"):
        assert si_logs.change_digit(text, rng) not in (None, text)


def test_socrates_pairs_it_must_have_screened():
    import socrates
    assert socrates.surely_screened("NINGXIA-1 5 [+]", "FENGYUN 1C DEB [-]")
    assert socrates.surely_screened("COSMOS 546 [?]", "FLOCK 4G-5 [P]")
    assert not socrates.surely_screened("STARLINK-35242 [+]", "STARLINK-37550 [+]")
    assert not socrates.surely_screened("SL-8 R/B [-]", "COSMOS 970 DEB [-]")


def test_socrates_list_gives_each_orbit_its_epoch(tmp_path):
    import socrates
    path = tmp_path / "list.csv"
    path.write_text(
        "NORAD_CAT_ID_1,OBJECT_NAME_1,DSE_1,NORAD_CAT_ID_2,OBJECT_NAME_2,DSE_2,TCA,"
        "TCA_RANGE,TCA_RELATIVE_SPEED,MAX_PROB,DILUTION\n"
        "44783,NINGXIA-1 5 [+],1.500,31294,FENGYUN 1C DEB [-],2.000,"
        "2026-12-18 04:46:18.456,0.006,11.510,6.856E-02,0.002\n")
    (row,) = socrates.read_list(str(path))
    assert row["pair"] == (44783, 31294) and row["km"] == 0.006 and row["ms"] == 11510.0
    assert row["tca"].isoformat() == "2026-12-18T04:46:18.456000+00:00"
    assert round(row["tca"].timestamp() - row["epochs"][0]) == 129600
    assert round(row["tca"].timestamp() - row["epochs"][1]) == 172800
