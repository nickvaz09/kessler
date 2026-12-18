"""Does Kessler's own screening find the collision warnings the U.S. military gives out?

For every public Space-Track conjunction message Kessler has stored, the pair is
propagated with SGP4 from element sets measured before the warning's last update,
the way the screening does it. The encounter counts as found when the two come
within the screening distance around the official time.

Pairs without element sets from the five days before are left out and counted.

It also counts the warnings in which neither object is a working satellite, by
the app's own rule for who can act: those are the ones nobody can do anything about.

    .venv/bin/python scripts/validation/official_warnings.py
"""
from datetime import datetime

import numpy as np
from common import read_only, save, share
from sgp4.api import Satrec, jday

from backend.app import config
from backend.app.api import conjunctions

OFFICIAL = ("EXISTS (SELECT 1 FROM cdm_messages x WHERE x.conjunction_id = c.id"
            " AND x.source = 'spacetrack')")

MAX_AGE_DAYS = 5.0
SEARCH_S = 600.0                # look this long before and after the official time


def _t(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def _elements(conn, satellite_id: int, before: str):
    return conn.execute(
        "SELECT epoch, line1, line2 FROM tle_history WHERE satellite_id = ? AND epoch <= ?"
        " ORDER BY epoch DESC LIMIT 1", (satellite_id, before)).fetchone()


def closest(a, b, around: datetime) -> tuple[float, float] | None:
    """(distance km, seconds from `around`) of the pair's nearest point."""
    off = np.arange(-SEARCH_S, SEARCH_S + 0.5, 0.5)
    jd, fr = jday(*around.timetuple()[:6])
    when = fr + off / 86400.0
    state = []
    for row in (a, b):
        err, r, v = Satrec.twoline2rv(row["line1"], row["line2"]).sgp4_array(
            np.full_like(when, jd), when)
        if err.any():
            return None
        state.append((r, v))
    gap, speed = state[0][0] - state[1][0], state[0][1] - state[1][1]
    k = int(np.argmin(np.linalg.norm(gap, axis=1)))
    tau = -float(gap[k] @ speed[k]) / float(speed[k] @ speed[k])
    return float(np.linalg.norm(gap[k] + speed[k] * tau)), float(off[k] + tau)


def main() -> None:
    conn = read_only()
    events = conn.execute(
        "SELECT c.id, c.primary_object_id AS a, c.secondary_object_id AS b,"
        "       c.time_of_closest_approach AS tca, m.message_time AS at, m.miss_distance_m AS miss"
        "  FROM conjunctions c JOIN cdm_messages m ON m.id ="
        "       (SELECT x.id FROM cdm_messages x WHERE x.conjunction_id = c.id"
        "         AND x.source = 'spacetrack' ORDER BY x.message_time DESC, x.id DESC LIMIT 1)"
    ).fetchall()
    rows, skipped = [], 0
    for e in events:
        tca = _t(e["tca"])
        a, b = (_elements(conn, e[k], e["at"]) for k in ("a", "b"))
        if not a or not b or max((tca - _t(x["epoch"])).total_seconds()
                                 for x in (a, b)) > MAX_AGE_DAYS * 86400:
            skipped += 1
            continue
        near = closest(a, b, tca)
        if near is None:
            skipped += 1
            continue
        rows.append((near[0], abs(near[1]), abs(near[0] - e["miss"] / 1000.0),
                     (tca - _t(e["at"])).total_seconds() / 3600.0))
    r = np.array(rows)
    found = r[:, 0] < config.SCREENING_THRESHOLD_KM
    nobody = sum(item["who"] == "nobody"
                 for item in conjunctions.query_summaries(conn, OFFICIAL))
    save("official_warnings", {
        "warnings": len(events), "compared": len(r), "no_fresh_orbit_data": skipped,
        "no_working_satellite": nobody,
        "no_working_satellite_percent": share(nobody, len(events)),
        "within_km": config.SCREENING_THRESHOLD_KM,
        "found": int(found.sum()), "found_percent": share(int(found.sum()), len(r)),
        "time_error_s": {"median": round(float(np.median(r[found, 1])), 2),
                         "p90": round(float(np.percentile(r[found, 1], 90)), 2)},
        "miss_error_m": {"median": round(1000 * float(np.median(r[:, 2]))),
                         "p90": round(1000 * float(np.percentile(r[:, 2], 90)))},
        "hours_of_warning_left_median": round(float(np.median(r[:, 3])), 1),
        "found_percent_by_km": {str(g): share(int((r[:, 0] < g).sum()), len(r))
                                for g in (5, 10, 15, 25, 50)},
    })


if __name__ == "__main__":
    main()
