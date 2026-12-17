"""Approach watch: the rule on two archived real cases, its edge cases on
synthetic orbits, and the stored alerts. No network."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from backend.app import db
from backend.app.ingestion.celestrak import tle_epoch
from backend.app.models import anomaly, approach
from backend.app.scenarios import approaches
from backend.tests.test_ingestion import make_tle

ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"
NOW = datetime.now(timezone.utc).replace(microsecond=0)


def _iso(t):
    return t.strftime(ISO_FMT)


# --- the two archived cases ------------------------------------------------------

def test_cosmos_2612_case_warns_in_may_and_again_before_the_closest_pass():
    case = approaches.replay_case("cosmos-2612")
    got = [(a["kind"], a["mover"]["name"], a["target"]["name"], a["known_at"])
           for a in case["alerts"]]
    assert got == [
        ("plane", "COSMOS 2610", "ICEYE-X36", "2026-05-15T19:56:18Z"),
        ("plane", "COSMOS 2612", "ICEYE-X36", "2026-05-16T19:56:29Z"),
        ("alongside", "COSMOS 2612", "ICEYE-X36", "2026-10-13T03:55:05Z"),
    ]
    # the closest pass was early on October 18, under a kilometer
    assert case["closest"]["at"].startswith("2026-10-18")
    assert case["closest"]["km"] < 1.0
    assert 4 < case["lead"]["alongside_days"] < 6
    assert case["lead"]["first_days"] > 150


def test_case_endpoint_serves_the_replay(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app import config
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "cases.db")
    from backend.app.main import app
    with TestClient(app) as client:
        body = client.get("/approaches/cases/cosmos-2612").json()
    assert [a["kind"] for a in body["alerts"]] == ["plane", "plane", "alongside"]
    assert body["rule"]["height_km"] == config.APPROACH_HEIGHT_KM
    assert len(body["distance"]) > 200 and len(body["close_up"]) > 150
    assert all(lo <= hi for _, lo, hi in body["distance"] + body["close_up"])


def test_distance_in_equal_steps_keeps_the_nearest_moment():
    points = [["2026-10-01T00:00:00Z", 9.0], ["2026-10-01T01:00:00Z", 4.0],
              ["2026-10-01T05:00:00Z", 7.0], ["2026-10-03T00:00:00Z", 2.0]]
    assert approach.in_bins(points, 6.0) == [
        ["2026-10-01T01:00:00Z", 4.0, 9.0], ["2026-10-03T00:00:00Z", 2.0, 2.0]]


def test_victus_haze_case_is_found_from_orbit_data_alone():
    case = approaches.replay_case("victus-haze")
    first = case["alerts"][0]
    assert (first["kind"], first["mover"]["name"]) == ("alongside", "VICTUS HAZE PUMA")
    assert first["known_at"] == "2026-06-24T02:28:56Z"
    assert 10 < case["closest"]["km"] < 12


def test_case_alerts_use_only_data_published_by_then():
    """Cutting a case off at the moment of an alert must not change the alert."""
    sets = approaches.load_elsets("cosmos-2612")
    cut = "2026-10-13T03:55:05Z"
    rows = sorted(({"satellite_id": n, "ingested_at": r["published"], **r}
                   for n, recs in sets.items() for r in recs if r["published"] <= cut),
                  key=lambda r: (r["ingested_at"], r["satellite_id"], r["t"]))
    case = approaches.CASES["cosmos-2612"]
    names = {n: approaches._sat(case, n) for n in sets}
    found = [(at, a["kind"]) for at, _, (hits,) in approach.replay_rows(rows, names)
             for a in hits]
    assert found[-1] == (cut, "alongside")


# --- geometry ----------------------------------------------------------------------

def _row(inc=97.8, raan=100.0, u=10.0, mm=15.0, t=NOW):
    l1, l2 = make_tle(90001, inc, raan, 0.0005, 0.0, u, mm, t)
    return np.array(approach.elements(l1, l2, t.timestamp()))


def test_geometry_handles_the_0_360_wrap():
    a, b = _row(raan=359.99), _row(raan=0.01)
    plane, height, along = approach.geometry(a, np.array([b]))[0]
    assert plane < 0.05 and abs(height) < 0.001
    assert abs(along) < 10.0            # not halfway around the Earth


def test_geometry_sign_is_positive_when_the_other_is_ahead():
    along = approach.geometry(_row(u=10.0), np.array([_row(u=11.0)]))[0][2]
    assert 110 < along < 130            # one degree of a 6,900 km orbit


def test_advance_matches_sgp4_over_a_day():
    """The quick J2 model stays within a few kilometers of SGP4 for a day."""
    l1, l2 = make_tle(90001, 97.8, 100.0, 0.0005, 0.0, 10.0, 15.2, NOW)
    m1, m2 = make_tle(90002, 97.8, 100.0, 0.0005, 0.0, 12.0, 15.2, NOW)
    a, b = (np.array(approach.elements(x, y, NOW.timestamp()))
            for x, y in ((l1, l2), (m1, m2)))
    later = NOW + timedelta(days=1)
    g = approach.geometry(approach.advance(a, later.timestamp())[0],
                          approach.advance(b, later.timestamp()))[0]
    d = approach.range_km({"line1": l1, "line2": l2}, {"line1": m1, "line2": m2},
                          [later])[0]
    assert abs(abs(g[2]) - d) < 5.0


# --- the rule on synthetic burns ------------------------------------------------------

def _info(*names, launches=None):
    return [{"id": i, "norad_id": 90000 + i, "name": n,
             "intl_designator": (launches or {}).get(n)} for i, n in enumerate(names)]


def _judge(before, after, target, mover_name="ALPHA 1", target_name="BRAVO 1", **kw):
    info = _info(mover_name, target_name, **kw)
    return approach.check_burn(before, after, 0, info, np.array([after, target]), info[0])


def test_moving_in_next_to_another_satellite_alerts():
    t1 = NOW + timedelta(hours=6)
    target = _row(t=t1, u=10.0)
    hits = _judge(_row(mm=15.1), _row(t=t1, u=9.0), target)
    assert [h["kind"] for h in hits] == ["alongside"]
    assert hits[0]["target"]["name"] == "BRAVO 1"
    assert hits[0]["after"]["plane_deg"] < 0.01
    assert not hits[0]["expected"]


def test_turning_into_another_satellites_plane_alerts_early():
    """Same plane and height, half an orbit away: the 'plane' alert."""
    t1 = NOW + timedelta(hours=6)
    hits = _judge(_row(inc=97.0), _row(t=t1, u=190.0), _row(t=t1, u=10.0))
    assert [h["kind"] for h in hits] == ["plane"]
    assert hits[0]["dv_ms"] > 50        # turning a plane is expensive


def test_already_alongside_does_not_alert():
    """A small burn by a satellite that was already there is not an arrival."""
    t1 = NOW + timedelta(hours=6)
    before = approach.advance(_row(t=t1, u=9.0), NOW.timestamp())[0]
    assert _judge(before, _row(t=t1, u=9.0), _row(t=t1, u=10.0)) == []


def test_same_series_and_same_launch_are_left_out():
    t1 = NOW + timedelta(hours=6)
    args = (_row(mm=15.1), _row(t=t1, u=9.0), _row(t=t1, u=10.0))
    assert _judge(*args, mover_name="FLOCK 4G 1", target_name="FLOCK 4G 7") == []
    assert _judge(*args, launches={"ALPHA 1": "2026-010A", "BRAVO 1": "2026-010C"}) == []
    assert _judge(*args, launches={"ALPHA 1": "2026-010A", "BRAVO 1": "2025-010C"})


def test_wide_data_gaps_and_high_orbits_are_left_out():
    t1 = NOW + timedelta(days=4)
    assert _judge(_row(mm=15.1), _row(t=t1, u=9.0), _row(t=t1, u=10.0)) == []
    t1 = NOW + timedelta(hours=6)
    high = {"mm": 1.0027, "inc": 0.1}
    assert _judge(_row(mm=1.05, inc=0.1), _row(t=t1, u=9.0, **high),
                  _row(t=t1, u=10.0, **high)) == []


def test_ship_reaching_a_station_is_expected_and_reported_once():
    t1 = NOW + timedelta(hours=6)
    station = _row(inc=51.6, t=t1, u=10.0)
    info = [{"id": 0, "norad_id": 90000, "name": "DRAGON CRS-35", "intl_designator": None},
            {"id": 1, "norad_id": 36086, "name": "POISK", "intl_designator": None},
            {"id": 2, "norad_id": 25544, "name": "ISS (ZARYA)", "intl_designator": None}]
    after = _row(inc=51.6, t=t1, u=10.0)
    hits = approach.check_burn(_row(inc=51.6, mm=15.6), after, 0, info,
                               np.array([after, station, station]), info[0])
    assert [(h["target"]["name"], h["expected"]) for h in hits] == [("ISS (ZARYA)", True)]


@pytest.mark.parametrize("name, expected", [
    ("COSMOS 2612", "COSMOS"), ("FLOCK 4G 7", "FLOCK"), ("ICEYE-X36", "ICEYE-X"),
    ("ISS (ZARYA)", "ISS"), ("VICTUS HAZE PUMA", "VICTUS HAZE PUMA"), ("", "")])
def test_series(name, expected):
    assert approach.series(name) == expected


# --- stored alerts -----------------------------------------------------------------------

@pytest.fixture()
def conn(tmp_path):
    c = db.get_conn(tmp_path / "approach.db")
    db.init_db(c)
    yield c
    c.close()


def _seed(conn, norad, name, tles, intl=None):
    sid = conn.execute(
        "INSERT INTO satellites (norad_id, name, object_type, intl_designator, last_updated)"
        " VALUES (?, ?, 'PAYLOAD', ?, ?)", (norad, name, intl, _iso(NOW))).lastrowid
    for l1, l2 in tles:
        conn.execute(
            "INSERT INTO tle_history (satellite_id, epoch, line1, line2, ingested_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (sid, _iso(tle_epoch(l1)), l1, l2, _iso(tle_epoch(l1) + timedelta(hours=3))))
    conn.commit()
    return sid


def _arrival(conn, mover="ALPHA 1", target="BRAVO 1"):
    """`mover` drops to `target`'s height, a few hundred km behind it."""
    t0, t1 = NOW - timedelta(hours=14), NOW - timedelta(hours=6)
    a = _seed(conn, 90001, mover,
              [make_tle(90001, 97.8, 100.0, 0.0005, 0.0, 40.0, 15.1, t0),
               make_tle(90001, 97.8, 100.0, 0.0005, 0.0, 8.0, 15.0, t1)])
    b = _seed(conn, 90002, target,
              [make_tle(90002, 97.8, 100.0, 0.0005, 0.0, 10.0, 15.0, t1)])
    return a, b


def test_update_records_follows_and_does_not_repeat(conn):
    a, b = _arrival(conn)
    out = approach.update(conn, NOW)
    assert out["approaches_new"] == 1 and out["approaches_open"] == 1
    row = conn.execute("SELECT * FROM approaches").fetchone()
    assert (row["mover_id"], row["target_id"], row["kind"]) == (a, b, "alongside")
    assert row["origin"] == "live" and row["status"] == "active"
    latest = json.loads(row["latest_json"])
    assert 100 < latest["range_km"] < 400
    assert row["closest_km"] <= latest["range_km"] + 1
    assert approach.update(conn, NOW)["approaches_new"] == 0
    assert conn.execute("SELECT COUNT(*) FROM approaches").fetchone()[0] == 1


def test_leaving_closes_the_approach(conn):
    a, _ = _arrival(conn)
    approach.update(conn, NOW)
    l1, l2 = make_tle(90001, 97.8, 100.0, 0.0005, 0.0, 8.0, 15.2, NOW - timedelta(hours=1))
    conn.execute("INSERT INTO tle_history (satellite_id, epoch, line1, line2, ingested_at)"
                 " VALUES (?, ?, ?, ?, ?)", (a, _iso(tle_epoch(l1)), l1, l2, _iso(NOW)))
    assert approach.track(conn, NOW) == 0
    assert conn.execute("SELECT status FROM approaches").fetchone()[0] == "ended"


def test_a_pair_the_catalog_renames_as_one_series_is_closed(conn):
    a, b = _arrival(conn, mover="OBJECT A", target="OBJECT B")
    assert approach.update(conn, NOW)["approaches_new"] == 1
    conn.execute("UPDATE satellites SET name = 'PELICAN 11' WHERE id = ?", (a,))
    conn.execute("UPDATE satellites SET name = 'PELICAN 12' WHERE id = ?", (b,))
    assert approach.track(conn, NOW) == 0


def test_an_approach_ends_when_a_satellite_comes_down(conn):
    a, _ = _arrival(conn)
    approach.update(conn, NOW)
    conn.execute("UPDATE satellites SET ops_status = 'D' WHERE id = ?", (a,))
    assert approach.track(conn, NOW) == 0


def test_going_quiet_keeps_the_last_picture_for_a_month(conn):
    _arrival(conn)
    approach.update(conn, NOW)
    before = conn.execute("SELECT latest_json FROM approaches").fetchone()[0]
    assert approach.track(conn, NOW + timedelta(days=10)) == 1
    row = conn.execute("SELECT status, latest_json FROM approaches").fetchone()
    assert (row["status"], row["latest_json"]) == ("active", before)
    assert approach.track(conn, NOW + timedelta(days=40)) == 0


def test_moving_alongside_supersedes_the_plane_alert(conn):
    a, b = _arrival(conn)
    plane = {"kind": "plane", "mover": {"id": a}, "target": {"id": b},
             "maneuver_at": _iso(NOW - timedelta(days=9)), "delta_sma_km": 0.0,
             "delta_inc_deg": 0.6, "dv_ms": 79.0, "expected": False,
             "before": {}, "after": {}}
    assert approach.record(conn, [plane], _iso(NOW)) == 1
    assert approach.record(conn, [plane], _iso(NOW)) == 0
    approach.update(conn, NOW)
    got = {r["kind"]: r["status"] for r in conn.execute("SELECT kind, status FROM approaches")}
    assert got == {"plane": "ended", "alongside": "active"}


def test_replay_uses_only_what_was_downloaded(conn):
    _arrival(conn)
    start, end = _iso(NOW - timedelta(days=2)), _iso(NOW)
    runs = list(approach.replay(conn, start, end))
    assert sum(len(alerts) for _, _, (alerts,) in runs) == 1
    early = _iso(NOW - timedelta(hours=5))      # the burn was downloaded at -3 h
    assert sum(len(x) for _, _, (x,) in approach.replay(conn, start, early)) == 0


def test_neighbors_lists_who_shares_the_orbit(conn):
    _arrival(conn)
    near = approach.neighbors(conn, 90002, NOW)
    assert [n["name"] for n in near] == ["ALPHA 1"]
    assert approach.neighbors(conn, 12345, NOW) == []


# --- who steers ------------------------------------------------------------------------------

def test_steering_needs_two_height_changes(conn):
    def history(norad, heights):
        return [make_tle(norad, 97.8, 100.0, 0.0005, 0.0, 10.0, mm,
                         NOW - timedelta(days=10 - i)) for i, mm in enumerate(heights)]
    twice = _seed(conn, 90011, "STEERS", history(90011, (15.0, 15.01, 15.01, 15.0)))
    once = _seed(conn, 90012, "ONE JUMP", history(90012, (15.0, 15.01, 15.01, 15.01)))
    never = _seed(conn, 90013, "COASTS", history(90013, (15.0, 15.0, 15.0, 15.0)))
    anomaly.record_maneuvers(conn, now=NOW)
    assert set(anomaly.steering(conn, now=NOW)) == {twice}
    assert anomaly.steering(conn, [once, never], now=NOW) == {}
    assert anomaly.record_maneuvers(conn, now=NOW) == 0     # nothing twice
    # seen once, it counts for good: a gap in the data isn't a loss of thrusters
    later = NOW + timedelta(days=90)
    assert set(anomaly.steering(conn, now=later)) == {twice}


def test_a_change_across_a_long_gap_is_not_an_orbit_change(conn):
    # weeks without downloads: the orbit differs, but nobody can say when it moved
    sid = _seed(conn, 90015, "BACK AFTER A PAUSE", [
        make_tle(90015, 97.8, 100.0, 0.0005, 0.0, 10.0, mm, NOW - timedelta(days=d))
        for d, mm in ((56, 15.0), (2, 15.01), (1, 15.02))])
    assert anomaly.record_maneuvers(conn, now=NOW) == 1
    kinds = [r["kind"] for r in conn.execute(
        "SELECT kind FROM maneuvers WHERE satellite_id = ? ORDER BY to_epoch", (sid,))]
    assert kinds == ["sma_drop_gap", "sma_drop"]      # the first is kept apart
    assert anomaly.steering(conn, now=NOW) == {}      # and is no sign of steering
    assert approach.judged(conn, _iso(NOW - timedelta(days=7))) == (1, 1)
    assert [m["kind"] for m in anomaly.find_maneuvers(conn, "")] == ["sma_drop"]


def test_a_pause_of_under_three_days_still_logs_the_change(conn):
    quiet = _seed(conn, 90016, "QUIET", [
        make_tle(90016, 97.8, 100.0, 0.0005, 0.0, 10.0, 15.0, NOW - timedelta(days=9)),
        make_tle(90016, 97.8, 100.0, 0.0005, 0.0, 10.0, 15.0, NOW - timedelta(days=8))])
    anomaly.record_maneuvers(conn, now=NOW - timedelta(days=7))
    conn.execute("INSERT INTO maneuvers (satellite_id, from_epoch, to_epoch, kind,"
                 " delta_sma_km, delta_inc_deg, found_at) VALUES (?, 'a', 'b', 'x', 0, 0, 'c')",
                 (quiet,))                # the log is no longer empty
    sid = _seed(conn, 90017, "MOVED IN THE PAUSE", [
        make_tle(90017, 97.8, 100.0, 0.0005, 0.0, 10.0, mm, NOW - timedelta(hours=h))
        for h, mm in ((75, 15.0), (5, 15.01))])
    assert anomaly.record_maneuvers(conn, now=NOW) == 1
    assert conn.execute("SELECT COUNT(*) FROM maneuvers WHERE satellite_id = ?",
                        (sid,)).fetchone()[0] == 1


def test_judged_counts_what_the_rule_looks_at(conn):
    week = _iso(NOW - timedelta(days=7))
    assert approach.judged(conn, week) == (0, 0)
    def moves(norad, name, mm, tilt=97.8):
        return _seed(conn, norad, name, [
            make_tle(norad, 97.8, 100.0, 0.0005, 0.0, 10.0, mm, NOW - timedelta(hours=30)),
            make_tle(norad, tilt, 100.0, 0.0005, 0.0, 10.0, mm + 0.01,
                     NOW - timedelta(hours=6))])
    moves(90021, "LOW ONE", 15.0, tilt=97.9)      # height and tilt: still one change
    moves(90022, "HIGH ONE", 2.0)                 # far above low orbit
    junk = moves(90023, "OLD STAGE", 15.0)
    conn.execute("UPDATE satellites SET object_type = 'ROCKET BODY' WHERE id = ?", (junk,))
    anomaly.record_maneuvers(conn, now=NOW)
    assert conn.execute("SELECT COUNT(*) FROM maneuvers").fetchone()[0] == 4
    assert approach.judged(conn, week) == (1, 1)


def test_two_changes_far_apart_are_not_steering(conn):
    sid = _seed(conn, 90014, "RARELY MOVES", [
        make_tle(90014, 97.8, 100.0, 0.0005, 0.0, 10.0, mm, NOW - timedelta(days=d))
        for d, mm in ((60, 15.0), (59, 15.01), (3, 15.01), (2, 15.0))])
    anomaly.record_maneuvers(conn, now=NOW)     # the first call reads all history
    assert conn.execute("SELECT COUNT(*) FROM maneuvers WHERE satellite_id = ?",
                        (sid,)).fetchone()[0] == 2
    assert anomaly.steering(conn, now=NOW) == {}
