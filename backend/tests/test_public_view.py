"""The public view (KESSLER_PUBLIC_VIEW): events that come from official warnings
count in every total and are shown nowhere, because Space-Track's conjunction
messages may not be passed on. Off, nothing changes."""
import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend.app import config, db
from backend.app.api import conjunctions as api
from backend.app.api import watchlog as watchlog_api
from backend.app.assistant import tools as tools_mod

OWN, OFFICIAL_DEAD, OFFICIAL_WORKING = 1, 2, 3


def iso(hours: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def add_event(conn, cid, primary, secondary, source, hours=5.0, pc=1e-2):
    conn.execute("INSERT INTO conjunctions (id, primary_object_id, secondary_object_id,"
                 " time_of_closest_approach, first_seen_at, status)"
                 " VALUES (?, ?, ?, ?, ?, 'active')", (cid, primary, secondary, iso(hours), iso(-0.5)))
    conn.execute("INSERT INTO cdm_messages (conjunction_id, message_time, miss_distance_m,"
                 " relative_velocity_ms, probability_of_collision, source)"
                 " VALUES (?, ?, 120.0, 12000.0, ?, ?)", (cid, iso(-0.5), pc, source))


def add_log(conn, lid, text, claims, spoken="Shift handover."):
    check = None if claims is None else {
        "checked": len(claims), "ok": len(claims), "wrong": 0, "unchecked": 0,
        "claims": claims, "spoken_claims": [], "rounds": 1, "corrected": []}
    conn.execute("INSERT INTO watchlog (id, created_at, model, summary_md, spoken, meta_json)"
                 " VALUES (?, ?, 'test-model', ?, ?, ?)",
                 (lid, iso(-lid), text, spoken, json.dumps({"check": check})))


def event_claim(cid, hashed=True):
    text = f"#{cid}" if hashed else str(cid)
    return {"kind": "event", "text": text, "fact": "ONE / TWO", "ok": True, "start": 0, "end": len(text)}


@pytest.fixture()
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "public.db")
    monkeypatch.delenv("KESSLER_PUBLIC_VIEW", raising=False)
    api._active.update(key=None, items=[])
    api._storm.update(key=None, layer={})
    c = db.get_conn()
    db.init_db(c)
    c.executemany(
        "INSERT INTO satellites (id, norad_id, name, object_type, ops_status, last_updated)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        [(1, 101, "WORKER", "PAYLOAD", "+", iso(0)),
         (2, 102, "FRAGMENT A", "DEBRIS", None, iso(0)),
         (3, 103, "FRAGMENT B", "DEBRIS", None, iso(0))])
    # two finished refreshes, with all three events first seen between them
    c.execute("INSERT INTO refresh_runs (id, started_at, finished_at) VALUES (1, ?, ?)", (iso(-2), iso(-1)))
    c.execute("INSERT INTO refresh_runs (id, started_at, finished_at) VALUES (2, ?, ?)", (iso(-0.2), iso(-0.1)))
    add_event(c, OWN, 1, 2, "screening")
    add_event(c, OFFICIAL_DEAD, 2, 3, "spacetrack")
    add_event(c, OFFICIAL_WORKING, 1, 3, "spacetrack")
    c.commit()
    yield c
    c.close()


@pytest.fixture()
def client(conn):
    from backend.app.main import app
    return TestClient(app)


@pytest.fixture()
def public(monkeypatch):
    monkeypatch.setenv("KESSLER_PUBLIC_VIEW", "1")


def ids(items):
    return sorted(i["id"] for i in items)


# --- off: everything is shown, and each event says where it came from ------------

def test_off_by_default_every_event_is_listed(conn, client):
    assert not config.public_view()
    items = api.active_summaries(conn)
    assert ids(items) == [OWN, OFFICIAL_DEAD, OFFICIAL_WORKING]
    assert {i["id"]: i["official"] for i in items} == {OWN: False, OFFICIAL_DEAD: True, OFFICIAL_WORKING: True}
    body = client.get("/conjunctions").json()
    assert body["count"] == 3 and "withheld" not in body
    assert client.get(f"/conjunctions/{OFFICIAL_DEAD}").status_code == 200
    st = client.get("/status").json()
    assert st["public_view"] is False and st["official_events"] == 2


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_the_switch_reads_the_usual_words(monkeypatch, value):
    monkeypatch.setenv("KESSLER_PUBLIC_VIEW", value)
    assert config.public_view()


@pytest.mark.parametrize("value", ["", "0", "false", "off", "no"])
def test_the_switch_is_off_for_anything_else(monkeypatch, value):
    monkeypatch.setenv("KESSLER_PUBLIC_VIEW", value)
    assert not config.public_view()


# --- on: counted, never listed -------------------------------------------------------

def test_readers_leave_official_events_out_unless_asked_for_everything(conn, public):
    assert ids(api.active_summaries(conn)) == [OWN]
    assert ids(api.query_summaries(conn)) == [OWN]
    assert ids(api.active_summaries(conn, everything=True)) == [OWN, OFFICIAL_DEAD, OFFICIAL_WORKING]
    assert ids(api.query_summaries(conn, everything=True)) == [OWN, OFFICIAL_DEAD, OFFICIAL_WORKING]
    assert api.query_summaries(conn, "c.id = ?", (OFFICIAL_DEAD,)) == []


def test_the_shared_copy_serves_both_views(conn, monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_CACHE_S", 300.0)
    assert ids(api.active_summaries(conn)) == [OWN, OFFICIAL_DEAD, OFFICIAL_WORKING]
    monkeypatch.setenv("KESSLER_PUBLIC_VIEW", "1")        # same copy, cut on the way out
    assert ids(api.active_summaries(conn)) == [OWN]
    assert ids(api.active_summaries(conn, everything=True)) == [OWN, OFFICIAL_DEAD, OFFICIAL_WORKING]


def test_totals_stay_the_same_in_both_views(conn, client, monkeypatch):
    private = client.get("/status").json()
    monkeypatch.setenv("KESSLER_PUBLIC_VIEW", "1")
    st = client.get("/status").json()
    for key in ("active_conjunctions", "critical_count", "critical_actionable", "critical_nobody",
                "elevated_count", "official_events"):
        assert st[key] == private[key], key
    assert st["critical_count"] == 3 and st["critical_nobody"] == 1 and st["official_events"] == 2
    assert st["public_view"] is True


def test_the_list_counts_what_it_leaves_out(conn, client, public):
    body = client.get("/conjunctions").json()
    assert ids(body["items"]) == [OWN] and body["count"] == 1 and body["withheld"] == 2
    nobody = client.get("/conjunctions?risk=critical&who=nobody").json()
    assert nobody["items"] == [] and nobody["count"] == 0 and nobody["withheld"] == 1
    someone = client.get("/conjunctions?risk=critical&who=someone").json()
    assert ids(someone["items"]) == [OWN] and someone["withheld"] == 1
    assert client.get("/conjunctions?status=all").json()["withheld"] == 2


@pytest.mark.parametrize("method,path", [
    ("get", "/conjunctions/{id}"),
    ("get", "/conjunctions/{id}/ephemeris"),
    ("post", "/conjunctions/{id}/maneuver"),
    ("post", "/conjunctions/{id}/avoidance-plan"),
    ("get", "/risk/{id}"),
    ("get", "/risk/{id}/explain"),
    ("get", "/risk/{id}/escalation"),
])
def test_an_official_event_cannot_be_opened_by_its_id(conn, client, public, method, path):
    body = {"dv_along_ms": 0.1, "burn_iso": iso(1)} if path.endswith("maneuver") else None
    for cid in (OFFICIAL_DEAD, OFFICIAL_WORKING):
        res = getattr(client, method)(path.format(id=cid), **({"json": body} if body else {}))
        assert res.status_code == 404, (path, res.text)
        assert "official warning" in res.json()["detail"]
        for leak in ("120", "FRAGMENT", "WORKER"):
            assert leak not in res.text


def test_an_own_event_still_opens(conn, client, public):
    res = client.get(f"/conjunctions/{OWN}")
    assert res.status_code == 200 and res.json()["official"] is False
    assert client.get(f"/risk/{OWN}").status_code == 200


def test_an_object_page_lists_only_its_own_events(conn, client, public):
    worker = client.get("/objects/101").json()
    assert ids(worker["conjunctions"]) == [OWN]
    fragment = client.get("/objects/103").json()
    assert fragment["conjunctions"] == []


def test_changes_count_official_events_and_list_none(conn, client, monkeypatch):
    private = client.get("/changes").json()
    assert private["counts"]["new"] == 3 and ids(private["new_conjunctions"]) == [OWN, OFFICIAL_DEAD, OFFICIAL_WORKING]
    monkeypatch.setenv("KESSLER_PUBLIC_VIEW", "1")
    body = client.get("/changes").json()
    assert body["counts"] == private["counts"] and body["detail"] == private["detail"]
    assert ids(body["new_conjunctions"]) == [OWN]


def test_level_changes_and_resolved_lists_leave_them_out(conn, client, monkeypatch):
    # seen before the first refresh, nominal then, critical now; and one that has passed
    for cid, source in ((11, "screening"), (12, "spacetrack")):
        conn.execute("INSERT INTO conjunctions (id, primary_object_id, secondary_object_id,"
                     " time_of_closest_approach, first_seen_at, status) VALUES (?, 2, 3, ?, ?, 'active')",
                     (cid, iso(4 + cid), iso(-3)))
        for hours, pc in ((-3, 1e-9), (-0.5, 1e-2)):
            conn.execute("INSERT INTO cdm_messages (conjunction_id, message_time, miss_distance_m,"
                         " relative_velocity_ms, probability_of_collision, source)"
                         " VALUES (?, ?, 90.0, 9000.0, ?, ?)", (cid, iso(hours), pc, source))
    for cid, source in ((21, "screening"), (22, "spacetrack")):
        conn.execute("INSERT INTO conjunctions (id, primary_object_id, secondary_object_id,"
                     " time_of_closest_approach, first_seen_at, status) VALUES (?, 2, 3, ?, ?, 'active')",
                     (cid, iso(-0.5 - cid / 1000), iso(-3)))
        conn.execute("INSERT INTO cdm_messages (conjunction_id, message_time, miss_distance_m,"
                     " relative_velocity_ms, probability_of_collision, source)"
                     " VALUES (?, ?, 90.0, 9000.0, 1e-2, ?)", (cid, iso(-3), source))
    conn.commit()
    private = client.get("/changes").json()
    assert sorted(ch["conjunction_id"] for ch in private["level_changes"]) == [11, 12]
    assert sorted(r["conjunction_id"] for r in private["resolved"]) == [21, 22]
    monkeypatch.setenv("KESSLER_PUBLIC_VIEW", "1")
    body = client.get("/changes").json()
    assert [ch["conjunction_id"] for ch in body["level_changes"]] == [11]
    assert [r["conjunction_id"] for r in body["resolved"]] == [21]
    assert body["counts"] == private["counts"]


def test_narration_asks_before_it_reads_its_cache(conn, client, public):
    from backend.app.api import assistant as assistant_api
    kept = {"beats": [{"t_rel_s": 0.0, "text": "FRAGMENT A passes FRAGMENT B at 120 m."}], "model": "m"}
    assistant_api._narrate_cache[OFFICIAL_DEAD] = (float("inf"), kept)
    try:
        res = client.post("/assistant/narrate", json={"conjunction_id": OFFICIAL_DEAD})
        assert res.status_code == 404 and "FRAGMENT" not in res.text
    finally:
        assistant_api._narrate_cache.clear()


def test_a_report_cannot_be_written_about_an_official_event(conn, public, tmp_path, monkeypatch):
    from backend.app.assistant import report
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="not found"):
        report.create_report(conn, "Report", {"type": "conjunction", "id": OFFICIAL_DEAD}, [])
    assert not (tmp_path / "reports").exists() or not list((tmp_path / "reports").iterdir())


# --- the SI's tools ----------------------------------------------------------------------

def test_the_list_tool_says_how_many_it_withholds(conn, public):
    rt = tools_mod.ToolRuntime(conn)
    out = tools_mod._tool_list_conjunctions(rt, {"risk": "critical"})
    assert ids(out["items"]) == [OWN] and out["count"] == 1 and out["withheld"] == 2
    assert "official warnings" in out["note"]
    nobody = tools_mod._tool_list_conjunctions(rt, {"risk": "critical", "who": "nobody"})
    assert nobody["items"] == [] and nobody["withheld"] == 1


def test_the_list_tool_has_no_note_when_nothing_is_withheld(conn):
    out = tools_mod._tool_list_conjunctions(tools_mod.ToolRuntime(conn), {"risk": "critical"})
    assert out["count"] == 3 and "withheld" not in out and "note" not in out


@pytest.mark.parametrize("tool,args", [
    ("_tool_get_conjunction", {"id": OFFICIAL_DEAD}),
    ("_tool_get_risk", {"conjunction_id": OFFICIAL_DEAD}),
    ("_tool_explain_risk", {"conjunction_id": OFFICIAL_DEAD}),
    ("_tool_simulate_maneuver", {"conjunction_id": OFFICIAL_DEAD, "dv_along_ms": 0.1}),
    ("_tool_plan_avoidance", {"conjunction_id": OFFICIAL_DEAD}),
    ("_tool_show_encounter", {"conjunction_id": OFFICIAL_DEAD}),
    ("_tool_open_simulator", {"conjunction_id": OFFICIAL_DEAD}),
])
def test_no_tool_opens_an_official_event(conn, public, tool, args):
    rt = tools_mod.ToolRuntime(conn)
    with pytest.raises(tools_mod.ToolError, match="official warning"):
        getattr(tools_mod, tool)(rt, args)
    assert rt.actions == []


def test_the_status_tool_keeps_the_totals(conn, public):
    st = tools_mod._tool_get_status(tools_mod.ToolRuntime(conn), {})
    assert st["critical_count"] == 3 and st["critical_nobody"] == 1 and st["official_events"] == 2


def test_every_tool_that_takes_an_event_id_is_guarded():
    """A new tool with a conjunction id must ask require_shown before it reads."""
    import inspect
    source = inspect.getsource(tools_mod)
    asks = source.count('cid = _require_int(args, "conjunction_id")')
    guarded = source.count('cid = _require_int(args, "conjunction_id")\n    _require_shown(rt, cid)')
    assert asks == guarded and asks >= 7


# --- the logs ----------------------------------------------------------------------------

def test_a_log_that_names_an_official_event_loses_its_words(conn, client, public):
    add_log(conn, 1, f"- #{OFFICIAL_DEAD} FRAGMENT A / FRAGMENT B: 120 m.", [event_claim(OFFICIAL_DEAD)],
            spoken="Fragment A passes fragment B at 120 meters.")
    add_log(conn, 2, f"- #{OWN} WORKER / FRAGMENT A: 120 m.", [event_claim(OWN)])
    conn.commit()
    entries = {e["id"]: e for e in client.get("/watchlog").json()["entries"]}
    held = entries[1]
    assert held["withheld"] is True and held["summary_md"] == "" and held["spoken"] == ""
    assert held["check"]["checked"] == 1 and held["check"]["ok"] == 1
    assert held["check"]["claims"] == [] and held["check"]["spoken_claims"] == []
    assert "FRAGMENT" not in json.dumps(held)
    shown = entries[2]
    assert "withheld" not in shown and shown["summary_md"].startswith(f"- #{OWN}")
    assert shown["check"]["claims"]


def test_old_logs_wrote_event_ids_without_the_hash(conn, client, public):
    add_log(conn, 1, f"- **{OFFICIAL_DEAD}** FRAGMENT A vs FRAGMENT B", [event_claim(OFFICIAL_DEAD, hashed=False)])
    conn.commit()
    assert client.get("/watchlog").json()["entries"][0]["withheld"] is True


def test_an_id_in_a_checked_fact_counts_too(conn, client, public):
    claim = {"kind": "status", "text": "nobody can act", "ok": True, "start": 0, "end": 14,
             "fact": f"#{OFFICIAL_DEAD} does not involve a working satellite"}
    add_log(conn, 1, "- nobody can act on the worst one.", [claim])
    conn.commit()
    assert client.get("/watchlog").json()["entries"][0]["withheld"] is True


def test_a_log_nobody_checked_cannot_be_cleared(conn, client, public):
    add_log(conn, 1, "- Something happened.", None)
    conn.commit()
    entry = client.get("/watchlog").json()["entries"][0]
    assert entry["withheld"] is True and entry["summary_md"] == "" and entry["check"] is None


def test_logs_are_whole_when_the_view_is_off(conn, client):
    add_log(conn, 1, f"- #{OFFICIAL_DEAD} FRAGMENT A / FRAGMENT B: 120 m.", [event_claim(OFFICIAL_DEAD)])
    conn.commit()
    entry = client.get("/watchlog").json()["entries"][0]
    assert "withheld" not in entry and "FRAGMENT" in entry["summary_md"] and entry["check"]["claims"]


def test_the_helper_reads_only_event_references(conn):
    official = api.official_ids(conn)
    assert official == {OFFICIAL_DEAD, OFFICIAL_WORKING}
    plain = {"summary_md": "33,832 objects, 2 alerts, 3 of 8,729.", "spoken": "",
             "check": {"claims": [{"kind": "total", "text": "2", "fact": "2 open approach alerts"}]}}
    assert not watchlog_api._quotes_official(plain, official)
    named = dict(plain, summary_md=f"Top: #{OFFICIAL_WORKING}.")
    assert watchlog_api._quotes_official(named, official)
