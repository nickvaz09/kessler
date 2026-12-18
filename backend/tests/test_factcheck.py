"""The fact-checker for SI watch logs: a correct log passes, every kind of wrong
statement is caught, ordinary phrasing isn't, and the watch pass makes the model
fix what it got wrong. Hermetic: temp DB, fake Claude client."""
import json
import types
from datetime import datetime, timedelta, timezone

import pytest

from backend.app import config, db
from backend.app.assistant import factcheck, service

ISO = "%Y-%m-%dT%H:%M:%SZ"
NOW = datetime(2026, 10, 24, 15, 0, 0, tzinfo=timezone.utc)
WEATHER = {"kp": 2.0, "kp_forecast_max": 3.33}


def iso(hours: float, base: datetime = NOW) -> str:
    return (base + timedelta(hours=hours)).strftime(ISO)


def orbit_change(conn, satellite_id, start, end, km, found):
    """One stored orbit change, with the element set it was read from."""
    conn.execute("INSERT INTO maneuvers (satellite_id, from_epoch, to_epoch, kind,"
                 " delta_sma_km, delta_inc_deg, found_at) VALUES"
                 " (?, ?, ?, 'sma_raise', ?, 0.001, ?)", (satellite_id, start, end, km, found))
    line2 = f"2 {90000 + satellite_id:05d}  97.8000 100.0000 0005000   0.0000  10.0000 15.00000000    09"
    conn.execute("INSERT INTO tle_history (satellite_id, epoch, line1, line2, ingested_at)"
                 " VALUES (?, ?, '1', ?, ?)", (satellite_id, end, line2, found))


def seed(conn, now: datetime = NOW):
    """Two refreshes an hour apart; four events, one approach, two orbit changes."""
    def t(hours):
        return iso(hours, now)

    conn.executemany(
        "INSERT INTO satellites (id, norad_id, name, object_type, last_updated,"
        " ops_status, owner, steers_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(1, 9001, "COSMOS 970 DEB", "DEBRIS", t(0), None, "CIS", None),
         (2, 9002, "CZ-4C R/B", "ROCKET BODY", t(0), None, "PRC", None),
         (3, 9003, "ORBCOMM FM 3", "PAYLOAD", t(0), "-", "US", None),
         (4, 9004, "FENGYUN 1C DEB", "DEBRIS", t(0), None, "PRC", None),
         (5, 9005, "SENTINEL-6A", "PAYLOAD", t(0), "+", "ESA", t(-30)),
         (6, 9006, "QIANFAN-205", "PAYLOAD", t(0), "+", "PRC", None),
         (7, 9007, "ICEYE-X36", "PAYLOAD", t(0), "+", "US", None),
         (8, 9008, "COSMOS 2612", "PAYLOAD", t(0), "+", "CIS", t(-20)),
         (9, 9009, "STARLINK-31069", "PAYLOAD", t(0), "+", "US", t(-9))])
    events = [  # id, objects, tca, first seen, miss, speed, pc an hour ago, pc
        (5417, 1, 2, 12.05, -30, 51.2, 9816.0, 7.2e-4, 2.9e-3),
        (5418, 3, 4, 20.55, -30, 139.4, 13358.0, 4.8e-5, 4.8e-4),
        (5419, 5, 1, 30.00, -0.5, 412.0, 14210.0, None, 1.3e-4),
        (5420, 9, 4, 40.00, -30, 900.0, 11000.0, 2.4e-6, 9.6e-6)]
    for eid, a, b, tca, seen, miss, speed, pc_before, pc_now in events:
        conn.execute("INSERT INTO conjunctions (id, primary_object_id,"
                     " secondary_object_id, time_of_closest_approach, first_seen_at,"
                     " status) VALUES (?, ?, ?, ?, ?, 'active')", (eid, a, b, t(tca), t(seen)))
        for at, scale, pc in ((-1.5, 2.0, pc_before), (-0.5, 1.0, pc_now)):
            if at < seen:
                continue
            conn.execute("INSERT INTO cdm_messages (conjunction_id, message_time,"
                         " miss_distance_m, relative_velocity_ms,"
                         " probability_of_collision, source)"
                         " VALUES (?, ?, ?, ?, ?, 'screening')",
                         (eid, t(at), miss * scale, speed, pc))
            conn.execute("INSERT INTO risk_predictions (conjunction_id,"
                         " predicted_final_risk, prediction_time, model_version)"
                         " VALUES (?, ?, ?, 'vigil-0.4')", (eid, pc, t(at)))
    conn.executemany("INSERT INTO refresh_runs (id, started_at, finished_at, stats_json)"
                     " VALUES (?, ?, ?, '{}')",
                     [(618, t(-1.6), t(-1.4)), (619, t(-0.6), t(-0.4))])
    orbit_change(conn, 6, t(-12), t(-5), 15.24, t(0))
    conn.execute(
        "INSERT INTO approaches (id, mover_id, target_id, kind, maneuver_at, detected_at,"
        " delta_sma_km, delta_inc_deg, dv_ms, before_json, after_json, latest_json,"
        " closest_km, closest_at) VALUES (7, 8, 7, 'alongside', ?, ?, -47.8, -0.05, 27.1,"
        " ?, ?, ?, 4.6, ?)",
        (t(-20), t(-18), json.dumps({"plane_deg": 0.07, "height_km": 47.6, "along_km": 6221}),
         json.dumps({"plane_deg": 0.05, "height_km": 0.21, "along_km": 485}),
         json.dumps({"plane_deg": 0.05, "height_km": 0.3, "along_km": 92, "range_km": 92.4}),
         t(-3)))
    conn.commit()


@pytest.fixture()
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "facts.db")
    c = db.get_conn()
    db.init_db(c)
    seed(c)
    yield c
    c.close()


LOG = """\
**CHANGE OF WATCH: run 619, model vigil-0.4**
- Approach A7: COSMOS 2612 moved in beside ICEYE-X36 on 10-23 19:00Z, now 92 km apart, planes 0.05° apart.
- 33,832 tracked objects. 4 active: **3 critical**, 1 elevated.
- **Someone can act:**
  - #5419 SENTINEL-6A / COSMOS 970 DEB: 412 m, 14,210 m/s, Pc 1.3e-4, TCA 10-25 21:00Z, 1 CDM. SENTINEL-6A can steer.
- **Nobody can act:**
  - #5417 COSMOS 970 DEB / CZ-4C R/B: 51 m, Pc 2.9e-3, TCA 10-25 03:03Z. Highest Pc.
  - #5418 ORBCOMM FM 3 / FENGYUN 1C DEB: 139 m, down from 279 m, Pc 4.8e-4, TCA 10-25 11:33Z. Dead satellite.
- Since run 618: 1 new critical, 1 level change, 0 resolved. #5420 STARLINK-31069 / FENGYUN 1C DEB stays elevated.
- Orbit changes: QIANFAN-205 raised 15.2 km.
- Space weather quiet, Kp 2.0, forecast max 3.33."""
SPOKEN = ("Change of watch. Three critical and one elevated. Sentinel 6A passes debris at 412 "
          "meters, at 21:00 UTC tomorrow. Cosmos 2612 is 92 kilometers from ICEYE-X36.")


def facts(c):
    return factcheck.Facts(c, iso(-0.3), iso(0), WEATHER, tracked=33832)


def test_a_correct_log_passes(conn):
    result = factcheck.check(facts(conn), LOG, SPOKEN)
    assert factcheck.problems(result) == []
    assert result["checked"] >= 45 and result["unchecked"] == 0
    for c in result["claims"]:                 # every claim points at its own words
        assert LOG[c["start"]:c["end"]].strip() == c["text"].strip()
    kinds = {c["kind"] for c in result["claims"]}
    assert kinds >= {"event", "name", "miss", "speed", "pc", "tca", "cdms", "total",
                     "status", "orbit", "approach", "weather", "run", "level"}


PLAIN = """\
- **Approach A7:** COSMOS 2612 (Russia) is still in the same orbit as ICEYE-X36 (US), 92.4 km away. It got there on 23 Oct 19:00 UTC. This is not a collision warning.
- **1 critical event someone can act on:**
  - #5419 SENTINEL-6A / COSMOS 970 DEB: 412 m apart on 25 Oct 21:00 UTC, collision chance 1 in 7,700. SENTINEL-6A's operator can act; it has been seen steering.
- **2 critical events nobody can act on.** The closest is #5417 COSMOS 970 DEB / CZ-4C R/B: 51 m apart on 25 Oct 03:03 UTC, collision chance 1 in 340.
- **Since run 618:** 1 new event, 1 new critical, 1 level change, 0 resolved.
- **Orbit changes in 48 h:** 1 orbit change on 1 satellite, seen in public orbits, not confirmed maneuvers. QIANFAN-205 was raised 15.2 km.
- Risk levels come from vigil-0.4."""


def test_a_correct_log_in_plain_words_passes(conn):
    result = factcheck.check(facts(conn), PLAIN, SPOKEN)
    assert factcheck.problems(result) == []
    assert result["checked"] >= 35 and result["unchecked"] == 0


@pytest.mark.parametrize("right, wrong, kind", [
    ("412 m apart", "142 m apart", "miss"),
    ("chance 1 in 7,700", "chance 1 in 770", "pc"),
    ("chance 1 in 7,700", "chance 1 in 10,000", "pc"),
    ("chance 1 in 340", "chance 1 in 3,400", "pc"),
    ("25 Oct 21:00 UTC", "26 Oct 21:00 UTC", "tca"),
    ("25 Oct 03:03 UTC", "25 Oct 03:33 UTC", "tca"),
    ("23 Oct 19:00 UTC", "22 Oct 19:00 UTC", "approach"),
    ("92.4 km away", "29.4 km away", "approach"),
    ("(Russia)", "(China)", "status"),
    ("SENTINEL-6A's operator can act", "COSMOS 970 DEB's operator can act", "status"),
    ("SENTINEL-6A's operator can act; it", "COSMOS 970 DEB is debris; it", "status"),
    ("**1 critical event someone", "**3 critical events someone", "total"),
    ("**2 critical events nobody", "**12 critical events nobody", "total"),
    ("raised 15.2 km", "lowered 15.2 km", "orbit"),
    ("/ CZ-4C R/B: 51 m", "/ FENGYUN 1C DEB: 51 m", "name"),
])
def test_wrong_statements_in_plain_words_are_caught(conn, right, wrong, kind):
    assert PLAIN.count(right) == 1
    result = factcheck.check(facts(conn), PLAIN.replace(right, wrong), SPOKEN)
    bad = [c for c in result["claims"] if not c["ok"]]
    assert {c["kind"] for c in bad} == {kind}, bad


# the public view lists no official warning, so this count stands without a list
COUNT_ONLY = PLAIN.replace(
    " The closest is #5417 COSMOS 970 DEB / CZ-4C R/B: 51 m apart on 25 Oct 03:03 UTC,"
    " collision chance 1 in 340.",
    " They come from official warnings that this view may not show.")


def test_a_count_without_a_list_is_not_about_the_list_above_it(conn):
    """"2 critical events nobody can act on." right under the events someone can
    act on: the number is checked as a total, and the words are not read as a
    remark about the other heading's events."""
    assert COUNT_ONLY != PLAIN and "#5417" not in COUNT_ONLY
    result = factcheck.check(facts(conn), COUNT_ONLY, SPOKEN)
    assert factcheck.problems(result) == []
    assert any(c["kind"] == "total" and c["text"] == "2" and c["fact"].endswith("nobody can act on")
               for c in result["claims"])
    wrong = factcheck.check(
        facts(conn), COUNT_ONLY.replace("**2 critical events nobody", "**12 critical events nobody"), SPOKEN)
    assert [c["kind"] for c in wrong["claims"] if not c["ok"]] == ["total"]


def test_a_remark_under_a_list_is_still_about_that_list(conn):
    log = PLAIN.replace(" SENTINEL-6A's operator can act; it has been seen steering.",
                        "\n  Nobody can act on this one.")
    assert log != PLAIN
    bad = [c for c in factcheck.check(facts(conn), log, SPOKEN)["claims"] if not c["ok"]]
    assert [(c["kind"], c["text"]) for c in bad] == [("status", "Nobody can act")], bad
    assert "#5419" in bad[0]["fact"]


def test_facts_are_shown_in_plain_words(conn):
    claims = factcheck.check(facts(conn), PLAIN, SPOKEN)["claims"]
    shown = {c["text"]: c["fact"] for c in claims}
    assert shown["1 in 7,700"] == "collision chance 1 in 7,700 (1.3e-04)"
    assert shown["25 Oct 21:00 UTC"] == "closest approach 25 Oct 21:00 UTC"
    assert shown["23 Oct 19:00 UTC"] == "orbit change 23 Oct 19:00 UTC"


def test_round_odds_allow_two_figures_unless_it_says_about():
    """1 in 1,000 is right for 1 in 1,040 but not for 1 in 1,400."""
    def right(text, n):
        ((_, _, value, tol),) = factcheck._probabilities(text)
        return abs(value - 1 / n) <= tol
    assert right("a chance of 1 in 1,000", 1040)
    assert not right("a chance of 1 in 1,000", 1400)
    assert right("a chance of about 1 in 1,000", 1400)
    assert right("1 in 20 thousand", 19800) and not right("1 in 20 thousand", 24000)


@pytest.mark.parametrize("right, wrong, kind", [
    ("#5417 COSMOS", "#5499 COSMOS", "event"),
    ("#5417 COSMOS", "#05499 COSMOS", "event"),
    ("CZ-4C R/B: 51 m", "CZ-4C R/B: 15 m", "miss"),
    ("down from 279 m", "down from 297 m", "miss"),
    ("14,210 m/s", "12,410 m/s", "speed"),
    ("Pc 2.9e-3", "Pc 2.9e-4", "pc"),
    ("TCA 10-25 03:03Z", "TCA 10-26 03:03Z", "tca"),
    ("TCA 10-25 11:33Z", "TCA 11-25 11:33Z", "tca"),
    ("1 CDM.", "6 CDMs.", "cdms"),
    ("stays elevated", "is critical", "level"),
    ("Dead satellite", "Active payload", "status"),
    ("SENTINEL-6A can steer", "Nobody can steer", "status"),
    ("**Someone can act:**", "**Nobody can act, for now:**", "status"),
    ("**Nobody can act:**", "**Someone can act, perhaps:**", "status"),
    ("1 level change,", "14 level changes,", "total"),
    ("**3 critical**", "**5 critical**", "total"),
    ("4 active:", "40 active:", "total"),
    ("33,832 tracked", "38,332 tracked", "total"),
    ("model vigil-0.4**\n", "model vigil-0.4, ingest 2026-10-24 09:15Z**\n", "run"),
    ("1 new critical", "60 new critical", "total"),
    ("0 resolved", "12 resolved", "total"),
    ("run 619", "run 616", "run"),
    ("raised 15.2 km", "raised 51.2 km", "orbit"),
    ("now 92 km apart", "now 9 km apart", "approach"),
    ("on 10-23 19:00Z", "on 10-22 19:00Z", "approach"),
    ("planes 0.05° apart", "planes 0.50° apart", "approach"),
    ("Approach A7", "Approach A8", "approach"),
    ("Kp 2.0,", "Kp 7.0,", "weather"),
])
def test_each_kind_of_wrong_statement_is_caught(conn, right, wrong, kind):
    assert LOG.count(right) == 1
    result = factcheck.check(facts(conn), LOG.replace(right, wrong), SPOKEN)
    bad = [c for c in result["claims"] if not c["ok"]]
    assert bad and {c["kind"] for c in bad} == {kind}, bad


@pytest.mark.parametrize("right, wrong, kind", [
    # one right name does not vouch for the one beside it
    ("COSMOS 970 DEB / CZ-4C R/B: 51", "COSMOS 970 DEB / SL-8 R/B: 51", "name"),
    ("ORBCOMM FM 3 / FENGYUN 1C DEB: 139", "ORBCOMM FM 3 / COSMOS 2251 DEB: 139", "name"),
    ("#5417 COSMOS 970 DEB / CZ-4C R/B", "#5417 COSMOS 1066 DEB / CZ-4C R/B", "name"),
    ("- Since run 618", "- Since run 619", "run"),
    ("raised 15.2 km", "dropped 15.2 km", "orbit"),
    ("TCA 10-25 03:03Z", "TCA 10-25 24:75Z", "tca"),
    ("10-23 19:00Z", "2025-10-23 19:00Z", "approach"),
])
def test_mix_ups_are_caught(conn, right, wrong, kind):
    assert LOG.count(right) == 1
    result = factcheck.check(facts(conn), LOG.replace(right, wrong), SPOKEN)
    assert kind in {c["kind"] for c in result["claims"] if not c["ok"]}


@pytest.mark.parametrize("right, wrong, kind", [
    # each is true of some event in the log, but not of this one
    ("at 412 meters", "at 139 meters", "miss"),
    ("at 21:00 UTC", "at 11:33 UTC", "tca"),
    ("Sentinel 6A passes debris", "Orbcomm FM 3 passes debris", "miss"),
    ("Sentinel 6A passes debris", "Sentinel 6A passes Fengyun debris", "name"),
])
def test_a_spoken_sentence_must_fit_one_event(conn, right, wrong, kind):
    assert factcheck.check(facts(conn), LOG, SPOKEN)["wrong"] == 0
    assert SPOKEN.count(right) == 1
    result = factcheck.check(facts(conn), LOG, SPOKEN.replace(right, wrong))
    assert kind in {c["kind"] for c in result["spoken_claims"] if not c["ok"]}


def test_time_and_distance_without_names_must_fit_one_event(conn):
    good = "Two objects pass 139 meters apart at 11:33 UTC."
    bad = "Two objects pass 51 meters apart at 11:33 UTC."
    assert [c.ok for c in factcheck.check_spoken(facts(conn), good, LOG)] == [True, True]
    wrong = [c for c in factcheck.check_spoken(facts(conn), bad, LOG) if not c.ok]
    assert [c.text for c in wrong] == ["51 meters"] and "#5418" in wrong[0].fact


def test_short_names_and_lists_are_not_called_wrong(conn):
    for text in ("- #5418 ORBCOMM FM 3 / FY-1C DEB: 139 m",
                 "- #5418 ORBCOMM FM 3 / FENGYUN debris: 139 m",
                 "- ORBCOMM FM 3 / FY 1C DEB (#5418): 139 m"):
        assert [c for c in factcheck.check_summary(facts(conn), text) if not c.ok] == []
    spoken = "Watch Cosmos 970 and Orbcomm FM 3. Possible maneuvers include Qianfan 205."
    assert [c for c in factcheck.check_spoken(facts(conn), spoken, LOG) if not c.ok] == []


@pytest.mark.parametrize("line, right", [
    ("Approach A7: COSMOS 2612 (Russia, operational) next to ICEYE-X36 (US, operational).", True),
    ("Approach A7: the Russian COSMOS 2612 is 92 km from ICEYE-X36.", True),
    ("Approach A7: COSMOS 2612 has been seen steering.", True),
    ("Approach A7: COSMOS 2612 (China, operational) next to ICEYE-X36.", False),
    ("Approach A7: the Chinese COSMOS 2612 is 92 km from ICEYE-X36.", False),
    ("Approach A7: COSMOS 2612 next to ICEYE-X36 (US, dead).", False),
    ("Approach A7: COSMOS 2612 next to QIANFAN-205.", False),
    ("Approach A7: ICEYE-X36 has been seen steering.", False),
])
def test_who_is_who_in_an_approach(conn, line, right):
    claims = factcheck.check_summary(facts(conn), "- " + line)
    assert all(c.ok for c in claims) is right and len(claims) >= 2


def test_a_sentence_that_opens_with_its_satellite_is_about_the_event(conn):
    text = "- #5419 SENTINEL-6A / COSMOS 970 DEB: 412 m. SENTINEL-6A has been seen steering."
    claims = factcheck.check_summary(facts(conn), text)
    assert ("seen steering", True) in [(c.text, c.ok) for c in claims]
    claims = factcheck.check_summary(facts(conn), text.replace(
        "SENTINEL-6A has been seen steering", "SENTINEL-6A is dead"))
    assert ("dead", False) in [(c.text, c.ok) for c in claims]


def test_a_range_of_times_is_checked_or_marked(conn):
    text = "- The rest have TCAs from 10-25 03:03Z to 10-25 21:00Z."
    claims = factcheck.check_summary(facts(conn), text)
    assert [(c.text, c.ok) for c in claims] == [("10-25 03:03Z", True), ("10-25 21:00Z", True)]
    result = factcheck.check(facts(conn), text.replace("21:00", "22:00"), "")
    assert [text.replace("21:00", "22:00")[a:b] for a, b in result["loose"]] == ["10-25 22:00Z"]


def test_a_maneuver_needs_a_recorded_orbit_change(conn):
    text = "- Possible maneuvers, not confirmed: QIANFAN-205 and STARLINK-31069."
    wrong = [c for c in factcheck.check_summary(facts(conn), text) if not c.ok]
    assert [c.text for c in wrong] == ["STARLINK-31069"]


def test_an_open_event_is_not_resolved(conn):
    wrong = [c for c in factcheck.check_summary(
        facts(conn), "- Two critical events resolved: #5417 and #5418.") if not c.ok]
    assert {c.text for c in wrong if c.kind == "event"} == {"#5417", "#5418"}


def test_wrong_names_are_caught(conn):
    text = "- #5417 IRIDIUM 33 DEB / SL-16 R/B: 51 m, Pc 2.9e-3"
    [bad] = [c for c in factcheck.check_summary(facts(conn), text) if not c.ok]
    assert bad.kind == "name" and bad.fact == "COSMOS 970 DEB / CZ-4C R/B"


@pytest.mark.parametrize("text", [
    "#5418 ORBCOMM FM 3 / FENGYUN 1C DEB passes under 200 m before 12:00Z.",
    "#5417 COSMOS 970 DEB / CZ-4C R/B: 51 m. Many other pairs sit near 900 m.",
    "#5417 COSMOS 970 DEB / CZ-4C R/B: 51 m. Two elevated events resolved.",
    "**COSMOS 970 DEB / CZ-4C R/B** (5417): 51 m, 9.8 km/s, TCA 10-25 03:03Z.",
    "#5417 COSMOS 970 DEB and #5418 ORBCOMM FM 3: TCAs 03:03Z and 11:33Z.",
    "#5418 ORBCOMM FM 3: 139.4 m, Pc 4.80e-4, just under the critical average.",
    "**Someone can act:**\n- #5419 SENTINEL-6A / COSMOS 970 DEB: 412 m\n"
    "**Nobody can act:** 2 events. Top one is #5417 COSMOS 970 DEB / CZ-4C R/B: 51 m",
    "OBJECT AV (9055) has 3 new elevated events against Starlink.",
    "TISAT 1, OBJECT AD and POLYITAN 1 repeat. STARLINK 31069 moved up to critical.",
    "QIANFAN-201/205/207 raised 15 to 19 km, now at 7,400 km.",
    "QIANFAN-205 raised about 15 km; MMS 1 dropped 47 km.",
])
def test_ordinary_phrasing_is_not_called_wrong(conn, text):
    assert [c for c in factcheck.check_summary(facts(conn), text) if not c.ok] == []


@pytest.mark.parametrize("text, wrong", [
    ("Operator can act (1 events): SENTINEL-6A.", []),
    ("Operator can act (4 events): SENTINEL-6A.", ["4"]),
    ("1 critical event has a working satellite whose operator can act.", []),
    ("2 critical events involve only dead objects or debris.", []),
    ("5 critical events involve only dead objects or debris.", ["5"]),
    ("Critical with debris and dead satellites only: 2 events.", []),
    ("1 critical event has a satellite that can steer.", []),
    ("3 orbit changes on 1 satellites in 48 h.", ["3"]),
    ("1 new events, 1 of them critical and 0 elevated.", []),
    ("1 new events, 7 of them critical and 9 elevated.", ["7", "9"]),
    ("All 1 changes were upgrades.", []),
    ("Run 618 -> 619, finished 14:36Z.", []),
    ("Run 617 -> 619, finished 11:36Z.", ["Run 617 -> 619", "11:36Z"]),
    ("ORBCOMM 3 and QIANFAN-205 look routine.", []),
])
def test_counts_in_other_words(conn, text, wrong):
    result = factcheck.check(facts(conn), text, "")
    assert [c["text"] for c in result["claims"] if not c["ok"]] == wrong


def test_orbit_change_of_a_satellite_with_a_long_number(conn):
    orbit_change(conn, 9, iso(-9), iso(-6), 16.807, iso(0))
    for km, ok in (("16.807", True), ("18.607", False)):
        [c] = [c for c in factcheck.check_summary(
            facts(conn), f"Largest: STARLINK-31069 raised its orbit by {km} km.")
            if c.kind == "orbit"]
        assert c.ok is ok


def test_a_difference_across_a_data_gap_can_be_looked_up_but_is_not_counted(conn):
    before = facts(conn).orbit_totals()
    conn.execute("INSERT INTO maneuvers (satellite_id, from_epoch, to_epoch, kind,"
                 " delta_sma_km, delta_inc_deg, found_at) VALUES"
                 " (9, ?, ?, 'sma_raise_gap', 66.0, 0.0, ?)", (iso(-150), iso(-6), iso(0)))
    [c] = [c for c in factcheck.check_summary(
        facts(conn), "An older log said STARLINK-31069 raised its orbit by 66 km.")
        if c.kind == "orbit"]
    assert c.ok
    assert facts(conn).orbit_totals() == before


def test_a_number_no_check_covers_is_marked(conn):
    text = "- 72 h window. Drag is up 40% and 17 fragments look odd. COSMOS 2612 is quiet."
    result = factcheck.check(facts(conn), text, "")
    assert [text[a:b] for a, b in result["loose"]] == ["40%", "17"]
    assert result["unchecked"] == 2 and result["wrong"] == 0


@pytest.mark.parametrize("words, value", [
    ("thirty-four", 34), ("one thousand three hundred ninety", 1390),
    ("seven ninety-two", 792), ("eleven seventy-one", 1171),
    ("eighteen thousand, eight hundred and twelve", 18812), ("sixty", 60),
])
def test_number_words(words, value):
    assert factcheck._words_to_int(words) == value


def test_spoken_numbers_and_round_figures(conn):
    f = facts(conn)
    f._totals = {**f.totals(), "critical": (34, 34), "active": (18812, 18812)}

    def wrong(text):
        return [c.text for c in factcheck.check_spoken(f, text, LOG) if not c.ok]

    assert wrong("Thirty-four critical, eighteen thousand eight hundred active.") == []
    assert wrong("Forty-three critical, eighteen thousand active.") == ["Forty-three"]
    assert wrong("Probability 2.9 in a thousand, at 51 meters.") == []
    assert wrong("Probability 9.2 in a thousand, at 15 meters.") == ["9.2 in a thousand", "15 meters"]
    assert wrong("ORBCOMM FM 3, an active payload, passes at 139 meters.") == ["active payload"]


# --- the watch pass corrects itself -----------------------------------------------

class FakeClient:
    """Answers with each scripted text in turn and records every request."""

    def __init__(self, *texts):
        self.texts, self.calls = list(texts), []
        self.messages = self

    def create(self, **request):
        self.calls.append(request)
        block = types.SimpleNamespace(type="text", text=self.texts.pop(0))
        return types.SimpleNamespace(content=[block], stop_reason="end_turn")


def entry(summary: str, spoken: str = "Three critical events.") -> str:
    return json.dumps({"summary_md": summary, "spoken": spoken})


@pytest.fixture()
def live(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "live.db")
    c = db.get_conn()
    db.init_db(c)
    seed(c, datetime.now(timezone.utc).replace(microsecond=0))
    yield c
    c.close()


def saved_check(c) -> dict:
    row = c.execute("SELECT meta_json FROM watchlog ORDER BY id DESC LIMIT 1").fetchone()
    return json.loads(row["meta_json"])["check"]


def test_wrong_statements_go_back_to_the_model(live):
    client = FakeClient(
        entry("- 3 critical.\n- #5418 ORBCOMM FM 3 / FENGYUN 1C DEB: 193 m. Active payload."),
        entry("- 3 critical.\n- #5418 ORBCOMM FM 3 / FENGYUN 1C DEB: 139 m. Dead satellite."))
    out = service.watch_pass(live, client=client)
    assert "139 m" in out["summary_md"]
    asked = client.calls[1]["messages"][-1]["content"]
    assert '"193 m" is wrong' in asked and "miss distance 139 m" in asked
    assert "ORBCOMM FM 3: not operational" in asked
    check = saved_check(live)
    assert check["wrong"] == 0 and check["rounds"] == 1
    assert [c["text"] for c in check["corrected"]] == ["193 m", "Active payload"]


def test_counts_spelled_out_in_the_spoken_text(conn):
    def spoken(text):
        out = factcheck.check(facts(conn), LOG, text)
        return [(c["text"], c["ok"]) for c in out["spoken_claims"]], len(out["spoken_loose"])
    assert spoken("One approach alert is open. Two critical events involve only debris.") == (
        [("One", True), ("Two", True)], 0)
    assert spoken("Two approach alerts are open.") == ([("Two", False)], 0)
    assert spoken("One critical event has someone who can act, over the next seventy-two hours.")[1] == 0
    assert spoken("Four critical events have someone who can act.") == ([("Four", False)], 0)
    assert spoken("Drag is up, so expect nine late passes.") == ([], 1)      # marked, not checked


def test_numbers_it_cannot_look_up_go_back_once(live):
    odd = entry("- 3 critical. Drag is up 40% today.")
    client = FakeClient(odd, entry("- 3 critical. Drag is up today."))
    out = service.watch_pass(live, client=client)
    asked = client.calls[1]["messages"][-1]["content"]
    assert 'could not look up' in asked and '"40%" in "3 critical. Drag is up 40% today."' in asked
    assert "40%" not in out["summary_md"] and saved_check(live)["unchecked"] == 0
    client = FakeClient(odd, odd)                       # a second time, it is marked instead
    service.watch_pass(live, client=client)
    assert len(client.calls) == 2
    assert saved_check(live)["unchecked"] == 1 and saved_check(live)["wrong"] == 0


def test_what_stays_wrong_is_marked(live):
    bad = entry("- #5417 COSMOS 970 DEB / CZ-4C R/B: 15 m.")
    client = FakeClient(bad, bad, bad)
    assert service.watch_pass(live, client=client) is not None
    assert len(client.calls) == 1 + service.FACTCHECK_ROUNDS
    check = saved_check(live)
    assert check["wrong"] == 1 and check["corrected"] == []


def test_a_bad_correction_keeps_the_marked_entry(live):
    client = FakeClient(entry("- #5417 COSMOS 970 DEB / CZ-4C R/B: 15 m."), "not json")
    out = service.watch_pass(live, client=client)
    assert "15 m" in out["summary_md"] and saved_check(live)["wrong"] == 1


def test_a_broken_checker_never_loses_the_log(live, monkeypatch, capsys):
    monkeypatch.setattr(factcheck, "check", lambda *a: 1 / 0)
    out = service.watch_pass(live, client=FakeClient(entry("- All quiet.")))
    assert out["summary_md"] == "- All quiet." and saved_check(live) is None
    assert "fact-check failed" in capsys.readouterr().err
