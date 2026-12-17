"""The shared copy of the active events: read once per state of the data, never
stale after a refresh, and safe for every caller to add to."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from backend.app import config, db
from backend.app.api import conjunctions as api


def iso(hours: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def add_event(conn, cid: int, hours: float, pc: float = 2e-4):
    conn.execute("INSERT INTO conjunctions (id, primary_object_id, secondary_object_id,"
                 " time_of_closest_approach, first_seen_at, status)"
                 " VALUES (?, 1, 2, ?, ?, 'active')", (cid, iso(hours), iso(-1)))
    conn.execute("INSERT INTO cdm_messages (conjunction_id, message_time, miss_distance_m,"
                 " relative_velocity_ms, probability_of_collision, source)"
                 " VALUES (?, ?, 300.0, 12000.0, ?, 'screening')", (cid, iso(-1), pc))
    conn.commit()


@pytest.fixture()
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "active.db")
    monkeypatch.setattr(config, "ACTIVE_CACHE_S", 300.0)
    api._active.update(key=None, items=[])
    api._storm.update(key=None, layer={})
    c = db.get_conn()
    db.init_db(c)
    c.executemany("INSERT INTO satellites (id, norad_id, name, object_type, last_updated)"
                  " VALUES (?, ?, ?, 'PAYLOAD', ?)",
                  [(1, 101, "ONE", iso(0)), (2, 102, "TWO", iso(0))])
    for cid, hours in ((1, 1.0), (2, 5.0), (3, 30.0)):
        add_event(c, cid, hours)
    yield c
    c.close()


@pytest.fixture()
def reads(monkeypatch):
    """How often the events were really read."""
    count = []
    real = api.query_summaries
    monkeypatch.setattr(api, "query_summaries",
                        lambda *a, **k: count.append(1) or real(*a, **k))
    return count


def test_events_are_read_once_until_the_data_changes(conn, reads):
    for _ in range(3):
        assert [i["id"] for i in api.active_summaries(conn)] == [1, 2, 3]
    assert len(reads) == 1
    add_event(conn, 4, 8.0)
    assert [i["id"] for i in api.active_summaries(conn)] == [1, 2, 3, 4]
    assert len(reads) == 2


def test_a_finished_refresh_is_a_new_state(conn, reads):
    conn.execute("INSERT INTO refresh_runs (id, started_at) VALUES (9, ?)", (iso(0),))
    api.active_summaries(conn)
    conn.execute("UPDATE satellites SET ops_status = '+' WHERE id = 1")
    conn.execute("UPDATE refresh_runs SET finished_at = ? WHERE id = 9", (iso(0),))
    assert {i["who"] for i in api.active_summaries(conn)} == {"operator"}
    assert len(reads) == 2


def test_a_passed_event_drops_out_without_a_new_read(conn, reads):
    api.active_summaries(conn)
    assert [i["id"] for i in api.active_summaries(conn, now=iso(2))] == [2, 3]
    assert len(reads) == 1


def test_callers_cannot_change_the_shared_copy(conn):
    api.active_summaries(conn)[0]["pc_trend"] = [1.0]
    assert "pc_trend" not in api.active_summaries(conn)[0]


def test_an_old_copy_is_read_again(conn, reads, monkeypatch):
    api.active_summaries(conn)
    monkeypatch.setattr(config, "ACTIVE_CACHE_S", 0.0001)
    api._active["at"] -= 1
    api.active_summaries(conn)
    assert len(reads) == 2


def test_the_storm_layer_is_worked_out_once_per_event(conn, monkeypatch):
    worked = []

    def layer(_, items, ctx=None):
        for i in items:
            worked.append(i["id"])
            if i["id"] != 3:                    # no usable orbit: no layer
                i["space_weather"] = {"widened": True, "flag": None}
    monkeypatch.setattr(api, "attach_space_weather", layer)
    noaa = SimpleNamespace(updated="2026-10-24T15:00:00+00:00")
    items = api.active_storm_items(conn, noaa)
    assert [bool(i.get("space_weather")) for i in items] == [True, True, False]
    # an event that passed changes nothing for the others
    assert len(api.active_storm_items(conn, noaa, api.active_summaries(conn, now=iso(2)))) == 2
    assert worked == [1, 2, 3]
    noaa.updated = "2026-10-24T15:05:00+00:00"
    api.active_storm_items(conn, noaa)
    assert worked == [1, 2, 3] * 2
