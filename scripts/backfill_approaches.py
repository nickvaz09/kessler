"""Fill the approach watch from orbit data Kessler already has.

Runs the alert rule (backend/app/models/approach.py) over the stored history,
download by download, using only what was known at each moment. The alerts it
would have raised are stored with origin 'replay', so the pages can tell them
from alerts raised live. The log of orbit changes is built again from the
history, and the pairs still together are brought up to date. Safe to run twice.

    .venv/bin/python scripts/backfill_approaches.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app import config, db  # noqa: E402
from backend.app.models import anomaly, approach  # noqa: E402
from backend.app.scenarios import approaches as cases  # noqa: E402


def fill_gaps(conn, since: str) -> int:
    """For pairs with an alert and an archived case, add the element sets from
    days when Kessler wasn't downloading. Returns how many were new."""
    new = 0
    for slug, case in cases.CASES.items():
        ids = {r["norad_id"]: r["id"] for r in conn.execute(
            "SELECT norad_id, id FROM satellites WHERE norad_id IN (?, ?)",
            (case["mover"], case["target"]))}
        pair = (ids.get(case["mover"]), ids.get(case["target"]))
        if None in pair or conn.execute(
                "SELECT 1 FROM approaches WHERE mover_id = ? AND target_id = ?",
                pair).fetchone() is None:
            continue
        for norad, sets in cases.load_elsets(slug).items():
            for r in sets:
                if norad in ids and r["epoch"] >= since:
                    new += conn.execute(
                        "INSERT OR IGNORE INTO tle_history"
                        " (satellite_id, epoch, line1, line2, ingested_at)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (ids[norad], r["epoch"], r["line1"], r["line2"],
                         r["published"])).rowcount
    conn.commit()
    return new


def main() -> None:
    t0 = time.time()
    conn = db.get_conn()
    db.init_db(conn)
    print(f"database: {config.DB_PATH}")
    first, last = conn.execute(
        "SELECT MIN(ingested_at), MAX(ingested_at) FROM tle_history").fetchone()
    burns = stored = 0
    for at, judged, (found,) in approach.replay(conn, first, last):
        burns += judged
        stored += approach.record(conn, found, at, origin="replay")
    print(f"replayed {first} to {last}: {burns:,} orbit changes, {stored} new alerts")
    print(f"archived orbit data for days without downloads: {fill_gaps(conn, first):,} sets")
    conn.execute("DELETE FROM maneuvers")    # an empty log is filled from all history
    print(f"orbit changes logged: {anomaly.record_maneuvers(conn):,}")
    wide = conn.execute("SELECT COUNT(*) FROM maneuvers WHERE kind LIKE ?",
                        ("%" + anomaly.UNDATED,)).fetchone()[0]
    print(f"differences across gaps of more than {anomaly.MAX_PAIR_DAYS:g} days,"
          f" kept apart: {wide:,}")
    print(f"satellites seen to steer: {anomaly.update_steering(conn):,}")
    print(f"still together now: {approach.track(conn)}")
    for a in conn.execute(
            "SELECT a.kind, a.status, a.expected, a.maneuver_at, a.detected_at,"
            " a.closest_km, a.closest_at, m.name AS mover, t.name AS target"
            " FROM approaches a JOIN satellites m ON m.id = a.mover_id"
            " JOIN satellites t ON t.id = a.target_id ORDER BY a.maneuver_at"):
        print("  ", dict(a))
    conn.close()
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
