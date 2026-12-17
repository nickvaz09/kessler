"""What Kessler screens and how it asks for data: the satellite catalog, the
watch list, grouped screening, and CelesTrak manners. No network."""
import json
import random
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from backend.app import config, db
from backend.app.ingestion import celestrak, pipeline, satcat, screening
from backend.tests.test_ingestion import make_tle

ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"
NOW = datetime.now(timezone.utc).replace(microsecond=0)

SATCAT = """OBJECT_NAME,OBJECT_ID,NORAD_CAT_ID,OBJECT_TYPE,OPS_STATUS_CODE,OWNER,LAUNCH_DATE
ALPHA 1,2024-001A,90001,PAY,+,US,2024-01-02
BRAVO 1,2020-001A,90002,PAY,-,US,2020-01-02
CHARLIE 1,2021-001A,90003,PAY,,CIS,2021-01-02
STARLINK-1,2021-002A,90004,PAY,+,US,2021-01-02
HIGH 1,2021-003A,90005,PAY,+,US,2021-01-02
not,a,number,row,,,
"""


@pytest.fixture()
def conn(tmp_path, monkeypatch):
    for var in ("SPACETRACK_IDENTITY", "SPACETRACK_PASSWORD", "KESSLER_FULL_CATALOG"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(config, "SCREENING_WORKERS", 1)
    c = db.get_conn(tmp_path / "w.db")
    db.init_db(c)
    yield c
    c.close()


def _seed(conn, norad, name, mm=15.0, ecc=0.0005, inc=97.8, raan=100.0, ma=10.0,
          epoch=NOW):
    sid = conn.execute(
        "INSERT INTO satellites (norad_id, name, object_type, last_updated)"
        " VALUES (?, ?, 'PAYLOAD', ?)", (norad, name, NOW.strftime(ISO_FMT))).lastrowid
    l1, l2 = make_tle(norad, inc, raan, ecc, 0.0, ma, mm, epoch)
    conn.execute(
        "INSERT INTO tle_history (satellite_id, epoch, line1, line2, ingested_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (sid, epoch.strftime(ISO_FMT), l1, l2, NOW.strftime(ISO_FMT)))
    conn.commit()
    return sid


# --- satellite catalog --------------------------------------------------------------

def test_parse_and_store_status_and_owner(conn):
    _seed(conn, 90001, "ALPHA 1")
    _seed(conn, 90003, "CHARLIE 1")
    rows = satcat.parse(SATCAT)
    assert len(rows) == 5
    assert satcat.store(conn, rows) == 2        # only satellites Kessler tracks
    got = {r["norad_id"]: (r["ops_status"], r["owner"], r["launch_date"])
           for r in conn.execute("SELECT * FROM satellites")}
    assert got == {90001: ("+", "US", "2024-01-02"), 90003: (None, "CIS", "2021-01-02")}


@pytest.mark.parametrize("code, working", [
    ("+", True), ("P", True), ("X", True), ("-", False), ("D", False),
    ("?", None), (None, None), ("", None)])
def test_is_working(code, working):
    assert satcat.is_working(code) is working


def test_watchlist_keeps_working_us_satellites_in_low_orbit(conn):
    for norad, name, mm in ((90001, "ALPHA 1", 15.0), (90002, "BRAVO 1", 15.0),
                            (90003, "CHARLIE 1", 15.0), (90004, "STARLINK-1", 15.0),
                            (90005, "HIGH 1", 2.0)):
        _seed(conn, norad, name, mm=mm)
    satcat.store(conn, satcat.parse(SATCAT))
    assert satcat.watchlist(conn) == {90001}


def test_refresh_asks_once_a_day_and_backs_off_on_failure(conn, monkeypatch):
    _seed(conn, 90001, "ALPHA 1")
    calls = []

    def download(client=None):
        calls.append(1)
        return satcat.parse(SATCAT)
    monkeypatch.setattr(satcat, "download", download)
    assert satcat.refresh(conn) == 1
    assert satcat.refresh(conn) == 0 and len(calls) == 1

    def down(client=None):
        raise httpx.ConnectTimeout("no answer")
    monkeypatch.setattr(satcat, "download", down)
    db.set_meta(conn, satcat.META_UPDATED, "2020-01-01T00:00:00Z")
    assert satcat.refresh(conn) == 0
    assert celestrak.waiting(conn)


# --- CelesTrak manners -----------------------------------------------------------------

def _rec(norad):
    l1, l2 = make_tle(norad, 97.8, 100.0, 0.0005, 0.0, 10.0, 15.0, NOW)
    return {"norad_id": norad, "name": f"SAT {norad}", "object_type": "PAYLOAD",
            "intl_designator": None, "epoch": NOW.strftime(ISO_FMT),
            "line1": l1, "line2": l2}


def test_full_catalog_mode_asks_only_for_the_member_lists(conn, monkeypatch):
    asked = []
    monkeypatch.setattr(celestrak, "fetch_group",
                        lambda g, client=None: asked.append(g) or [_rec(90001)])
    celestrak.fetch_groups(conn, full_catalog=True)
    assert asked == config.PRIMARY_GROUPS
    celestrak.fetch_groups(conn, full_catalog=True)     # lists are fresh
    assert asked == config.PRIMARY_GROUPS
    assert celestrak.primaries(conn) == {90001}


def test_connection_failure_ends_the_calls_and_waits(conn, monkeypatch):
    asked = []

    def down(group, client=None):
        asked.append(group)
        raise httpx.ConnectTimeout("no answer")
    monkeypatch.setattr(celestrak, "fetch_group", down)
    got, failed = celestrak.fetch_groups(conn, full_catalog=True)
    assert got == {} and failed == config.PRIMARY_GROUPS
    assert len(asked) == 1                      # one failure is enough
    celestrak.fetch_groups(conn, full_catalog=True)
    assert len(asked) == 1                      # and the next cycle holds off


def test_refused_group_is_left_alone_but_others_continue(conn, monkeypatch):
    asked = []

    def fetch(group, client=None):
        asked.append(group)
        if group == "active":
            raise httpx.HTTPStatusError("403", request=httpx.Request("GET", "http://x"),
                                        response=httpx.Response(403))
        return [_rec(90001)]
    monkeypatch.setattr(celestrak, "fetch_group", fetch)
    _, failed = celestrak.fetch_groups(conn, full_catalog=False)
    assert failed == ["active"] and asked == config.CATALOG_GROUPS
    monkeypatch.setattr(config, "CELESTRAK_UPDATE_H", 0.0)
    asked.clear()
    celestrak.fetch_groups(conn, full_catalog=False)
    assert "active" not in asked


def test_outage_keeps_screening_the_last_known_list(conn, monkeypatch):
    """CelesTrak down used to mean: nothing screened, refresh reported fine."""
    _seed(conn, 90001, "STATION", ma=10.0)
    _seed(conn, 90002, "CROSSER", inc=40.0, ma=10.0)
    db.set_meta(conn, "celestrak_group:stations",
                json.dumps({"at": "2026-01-01T00:00:00Z", "norads": [90001]}))

    def down(group, client=None):
        raise httpx.ConnectTimeout("no answer")
    monkeypatch.setattr(celestrak, "fetch_group", down)
    monkeypatch.setattr(config, "full_catalog_enabled", lambda: True)
    stats = pipeline.refresh(conn)
    assert stats["screened"] == 1 and "error" not in stats


def test_screening_nothing_is_an_error_not_an_all_clear(conn, monkeypatch):
    monkeypatch.setattr(celestrak, "fetch_group", lambda g, client=None: [])
    stats = pipeline.refresh(conn)
    assert stats["screened"] == 0 and "nothing was screened" in stats["error"]
    saved = conn.execute("SELECT stats_json FROM refresh_runs").fetchone()[0]
    assert "nothing was screened" in json.loads(saved)["error"]


# --- grouped screening ---------------------------------------------------------------------

def _crowd(n=220, seed=3):
    """A crowded shell from 450 to 800 km, some orbits elongated."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        norad = 91000 + i
        l1, l2 = make_tle(norad, rng.choice((53.0, 74.0, 97.5)), rng.uniform(0, 360),
                          rng.choice((0.0005, 0.002, 0.02)), rng.uniform(0, 360),
                          rng.uniform(0, 360), rng.uniform(14.3, 15.3), NOW)
        out.append({"norad_id": norad, "line1": l1, "line2": l2})
    return out


def _key(events):
    return {(e.primary_norad, e.secondary_norad,
             round(e.miss_distance_m, 6), e.tca) for e in events}


def test_groups_find_the_same_events_as_one_pass(monkeypatch):
    monkeypatch.setattr(screening, "GROUP_MAX", 7)      # many small groups
    cat = _crowd()
    mine = {r["norad_id"] for r in cat[::3]}
    kw = dict(start=NOW, window_hours=6)
    one = screening.screen(None, mine, threshold_km=60.0, catalog=cat, **kw)
    many, screened = screening.screen_all(cat, [(mine, 60.0)], workers=1, **kw)
    assert len(one) > 20 and screened == len(mine)
    assert _key(one) == _key(many)


def test_worker_processes_find_the_same_events():
    cat = _crowd(120, seed=5)
    mine = {r["norad_id"] for r in cat[:40]}
    kw = dict(start=NOW, window_hours=3)
    a, _ = screening.screen_all(cat, [(mine, 80.0)], workers=1, **kw)
    b, _ = screening.screen_all(cat, [(mine, 80.0)], workers=2, **kw)
    assert a and _key(a) == _key(b)


def test_a_pair_across_tiers_is_reported_once_at_the_wider_distance():
    cat = _crowd(150, seed=11)
    first = {r["norad_id"] for r in cat[:50]}
    second = {r["norad_id"] for r in cat[50:100]}
    kw = dict(start=NOW, window_hours=6, workers=1)
    both, screened = screening.screen_all(cat, [(first, 60.0), (second, 20.0)], **kw)
    assert screened == 100
    pairs = [frozenset((e.primary_norad, e.secondary_norad)) for e in both]
    assert len(pairs) == len(set(pairs))
    alone, _ = screening.screen_all(cat, [(first, 60.0)], **kw)
    assert _key(alone) <= _key(both)
    rest = [e for e in both if not ({e.primary_norad, e.secondary_norad} & first)]
    assert all(e.miss_distance_m < 20000.0 for e in rest)


def test_old_orbit_data_is_not_screened(conn):
    _seed(conn, 90001, "FRESH")
    _seed(conn, 90002, "LOST", epoch=NOW - timedelta(days=40))
    assert [r["norad_id"] for r in screening.load_catalog(conn)] == [90001]
