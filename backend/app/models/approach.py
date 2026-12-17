"""Approach watch: which satellite just moved in next to another operator's?

Close-approach screening finds objects that cross paths at kilometers per
second. It is blind to the opposite case: a satellite that matches another
one's orbit and stays near it, to inspect it, shadow it or threaten it. The
two barely move relative to each other, so there is no fast encounter to find.

To settle in next to a target, a satellite has to match three things with its
engine, and public orbit data shows all three:

    1. the plane      the angle between the two orbits
    2. the height     the difference between their mean heights
    3. the position   the distance between them along the orbit

The rule
--------
When a satellite changes its orbit (models/anomaly.py), compare its new orbit
with every other payload in the catalog at that moment:

    'plane'       the burn turned its orbit into another satellite's plane,
                  at the same height. Turning a plane is the expensive step,
                  so this comes first, sometimes months ahead.
    'alongside'   plane, height and position all match now.

Either one counts only if it did not hold just before the burn. So an alert
means "this burn put it there", not "these two have always flown together".

Left out: satellites of the same series or launch as the mover (constellations
and formations fly together on purpose), and everything above low orbit
(geostationary satellites share a height and plane by design). Crew and cargo
ships at a space station are kept but marked `expected`.

Limits
------
Public element sets are good to about a kilometer and arrive a few times a day.
The rule says where a satellite went, never why. An approach made of many burns
too small to flag (under 0.5 km of height), or one that starts while data is
missing for more than three days, would be missed.

replay() runs the same rule over stored history, using only what Kessler had
downloaded at each moment; scripts/validation/approaches.py uses it to measure
how often the rule fires.
"""
import json
import math
import re
from datetime import datetime, timedelta, timezone

import numpy as np

from backend.app import config
from backend.app.models import anomaly

MU_KM3_S2 = 398600.4418
RE_KM = 6378.137
J2 = 1.08262668e-3
DAY_S = 86400.0
ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"

MAX_ELEMENT_AGE_DAYS = 5.0     # older element sets can't place a satellite
MAX_BURN_GAP_DAYS = anomaly.MAX_PAIR_DAYS   # a wider gap isn't one burn
LOST_AFTER_DAYS = 30.0         # no orbit data for this long ends an open alert
LOW_ORBIT_A_KM = RE_KM + 2000.0
# turns a day at that height: fewer means a higher orbit
LOW_ORBIT_MIN_REV_DAY = DAY_S / (2.0 * math.pi) * math.sqrt(
    MU_KM3_S2 / LOW_ORBIT_A_KM ** 3)
LOOKAHEAD_H = 72.0             # closest pass ahead, for the live picture

# columns of the element arrays below
A, INC, RAAN, ECC, U, MM, T = range(7)

_STATION_RE = re.compile(
    r"^(ISS|POISK|NAUKA|ZVEZDA|PROGRESS|SOYUZ|DRAGON|CREW DRAGON|CYGNUS|HTV|"
    r"STARLINER|CSS|TIANHE|WENTIAN|MENGTIAN|TIANZHOU|SHENZHOU|SZ-)")


# --- geometry ---------------------------------------------------------------------

def elements(line1: str, line2: str, epoch_s: float) -> tuple:
    """(height axis a [km], inclination, node, eccentricity, position along the
    orbit u = argp + mean anomaly [deg], revs/day, epoch [s]) from one TLE."""
    mm = float(line2[52:63])
    if mm <= 0.0:
        raise ValueError("non-positive mean motion")
    n = mm * 2.0 * math.pi / DAY_S
    return ((MU_KM3_S2 / (n * n)) ** (1.0 / 3.0), float(line2[8:16]),
            float(line2[17:25]), float("0." + line2[26:33].strip()),
            (float(line2[34:42]) + float(line2[43:51])) % 360.0, mm, epoch_s)


def advance(el: np.ndarray, t: float) -> np.ndarray:
    """Move element rows to time t [s]: the Earth's bulge turns the plane and
    the satellite moves along its orbit, both at a steady rate."""
    el = np.atleast_2d(np.asarray(el, dtype=float)).copy()
    inc = np.radians(el[:, INC])
    n = el[:, MM] * 2.0 * math.pi / DAY_S
    p = el[:, A] * (1.0 - el[:, ECC] ** 2)
    k = 1.5 * J2 * (RE_KM / p) ** 2 * n
    dt = t - el[:, T]
    el[:, RAAN] = (el[:, RAAN] + np.degrees(-k * np.cos(inc)) * dt) % 360.0
    el[:, U] = (el[:, U] + np.degrees(n + k * (2.0 - 2.5 * np.sin(inc) ** 2)) * dt) % 360.0
    el[:, T] = t
    return el


def geometry(mover: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Rows (plane angle [deg], height difference [km], distance along the orbit
    [km]) of `others` relative to one mover, all at the same time. A positive
    distance means the other satellite is ahead."""
    m = np.asarray(mover, dtype=float).reshape(-1)
    i1, i2 = math.radians(m[INC]), np.radians(others[:, INC])
    d_node = np.radians(others[:, RAAN] - m[RAAN])
    cosw = (math.cos(i1) * np.cos(i2)
            + math.sin(i1) * np.sin(i2) * np.cos(d_node))
    plane = np.degrees(np.arccos(np.clip(cosw, -1.0, 1.0)))
    d_node_wrapped = (np.degrees(d_node) + 180.0) % 360.0 - 180.0
    du = (others[:, U] - m[U] + d_node_wrapped * math.cos(i1) + 180.0) % 360.0 - 180.0
    return np.column_stack([plane, others[:, A] - m[A], np.radians(du) * m[A]])


def alongside(g: np.ndarray, plane=None, height=None, along=None) -> np.ndarray:
    """Which rows meet all three limits (config.APPROACH_* by default)."""
    plane = config.APPROACH_PLANE_DEG if plane is None else plane
    height = config.APPROACH_HEIGHT_KM if height is None else height
    along = config.APPROACH_ALONG_KM if along is None else along
    with np.errstate(invalid="ignore"):
        return ((g[:, 0] < plane) & (np.abs(g[:, 1]) < height)
                & (np.abs(g[:, 2]) < along))


def same_orbit(g: np.ndarray) -> np.ndarray:
    """Which rows share the mover's plane and height, wherever they are along it."""
    with np.errstate(invalid="ignore"):
        return ((g[:, 0] < config.APPROACH_PLANE_DEG)
                & (np.abs(g[:, 1]) < config.APPROACH_TURN_HEIGHT_KM))


def burn_dv_ms(before: np.ndarray, after: np.ndarray) -> float:
    """Least speed change [m/s] that explains the two element sets: the height
    part and the tilt part, as one burn. A floor, not a reconstruction."""
    v = math.sqrt(MU_KM3_S2 / after[A]) * 1000.0
    dv_height = v * abs(after[A] - before[A]) / (2.0 * after[A])
    dv_tilt = 2.0 * v * math.sin(math.radians(abs(after[INC] - before[INC])) / 2.0)
    return math.hypot(dv_height, dv_tilt)


def _geo(row) -> dict:
    return {"plane_deg": round(float(row[0]), 4), "height_km": round(float(row[1]), 3),
            "along_km": round(float(row[2]), 1)}


# --- who belongs together -----------------------------------------------------------

def series(name: str) -> str:
    """'COSMOS 2612' -> 'COSMOS': the name without its number."""
    return re.sub(r"[\s\-_]*[0-9(].*$", "", name or "").strip().upper()


def is_station_traffic(name: str) -> bool:
    return bool(_STATION_RE.match((name or "").upper()))


def flies_together(a: dict, b: dict) -> bool:
    """Same series or same launch: near each other on purpose."""
    if series(a["name"]) and series(a["name"]) == series(b["name"]):
        return True
    la, lb = (a.get("intl_designator") or "")[:8], (b.get("intl_designator") or "")[:8]
    return bool(la) and la == lb


# --- the catalog at one moment --------------------------------------------------------

_PAYLOADS_SQL = """
SELECT s.id AS id, s.norad_id AS norad_id, s.name AS name,
       s.intl_designator AS intl_designator, t.epoch AS epoch,
       t.line1 AS line1, t.line2 AS line2
  FROM satellites s
  JOIN tle_history t ON t.id = (
       SELECT t2.id FROM tle_history t2
        WHERE t2.satellite_id = s.id {known}
        ORDER BY t2.epoch DESC, t2.id DESC LIMIT 1)
 WHERE s.object_type = 'PAYLOAD'
"""


def _epoch_s(iso: str) -> float:
    return anomaly._parse_iso_utc(iso).timestamp()


def payloads(conn, known_by: str | None = None) -> tuple[list[dict], np.ndarray]:
    """Every payload's newest element set (as of `known_by`, for replays)."""
    sql = _PAYLOADS_SQL.format(known="AND t2.ingested_at <= ?" if known_by else "")
    info, rows = [], []
    for r in conn.execute(sql, (known_by,) if known_by else ()):
        try:
            rows.append(elements(r["line1"], r["line2"], _epoch_s(r["epoch"])))
        except (ValueError, IndexError):
            continue
        info.append({"id": r["id"], "norad_id": r["norad_id"], "name": r["name"],
                     "intl_designator": r["intl_designator"]})
    return info, np.array(rows, dtype=float).reshape(-1, 7)


def _element_row(conn, satellite_id: int, epoch: str) -> np.ndarray | None:
    r = conn.execute(
        "SELECT epoch, line1, line2 FROM tle_history"
        " WHERE satellite_id = ? AND epoch = ?", (satellite_id, epoch)).fetchone()
    if r is None:
        return None
    return np.array(elements(r["line1"], r["line2"], _epoch_s(r["epoch"])))


# --- the rule ------------------------------------------------------------------------

def check_burn(before: np.ndarray, after: np.ndarray, mover_index: int | None,
               info: list[dict], catalog: np.ndarray, mover: dict,
               limits: tuple = (None, None, None)) -> list[dict]:
    """Satellites this one burn brought the mover to.

    before / after: the mover's element rows on either side of the burn.
    catalog: every payload's newest elements. All compared at `after`'s time."""
    t = after[T]
    if after[A] > LOW_ORBIT_A_KM or t - before[T] > MAX_BURN_GAP_DAYS * DAY_S:
        return []
    usable = np.abs(t - catalog[:, T]) <= MAX_ELEMENT_AGE_DAYS * DAY_S
    if mover_index is not None:
        usable[mover_index] = False
    others = advance(catalog, t)
    now = geometry(after, others)
    was = geometry(advance(before, t)[0], others)
    beside = usable & alongside(now, *limits) & ~alongside(was, *limits)
    plane = (usable & same_orbit(now) & ~same_orbit(was) & ~alongside(now, *limits)
             & (was[:, 0] - now[:, 0] >= config.APPROACH_TURN_DEG))
    out = []
    for k in np.nonzero(beside | plane)[0]:
        target = info[k]
        if flies_together(mover, target):
            continue
        out.append({
            "kind": "alongside" if beside[k] else "plane",
            "mover": mover, "target": target,
            "before": _geo(was[k]), "after": _geo(now[k]),
            "dv_ms": round(burn_dv_ms(before, after), 1),
            "expected": is_station_traffic(mover["name"])
            and is_station_traffic(target["name"]),
        })
    # a ship reaching a station matches every module and parked ship there:
    # keep the station's first module
    at_station = [x for x in out if x["expected"]]
    if len(at_station) > 1:
        first = min(at_station, key=lambda x: x["target"]["norad_id"])
        out = [x for x in out if not x["expected"]] + [first]
    return out


def find(conn, since: str, known_by: str | None = None, maneuvers=None,
         catalog=None, limits: tuple = (None, None, None)) -> list[dict]:
    """Alerts for every orbit change whose new element set is newer than
    `since` (ISO). known_by limits the data to what had been downloaded then."""
    if maneuvers is None:
        lookback = (anomaly._parse_iso_utc(since)
                    - timedelta(days=3)).strftime(ISO_FMT)
        maneuvers = [m for m in anomaly.find_maneuvers(conn, lookback, known_by)
                     if m["to_epoch"] >= since]
    if not maneuvers:
        return []
    info, cat = catalog if catalog is not None else payloads(conn, known_by)
    index = {p["id"]: k for k, p in enumerate(info)}
    alerts, seen = [], set()
    for m in sorted(maneuvers, key=lambda m: m["to_epoch"]):
        sid = m["satellite_id"]
        if (sid, m["to_epoch"]) in seen or sid not in index:
            continue  # one burn can trip both the height and the tilt rule
        seen.add((sid, m["to_epoch"]))
        before = _element_row(conn, sid, m["from_epoch"])
        after = _element_row(conn, sid, m["to_epoch"])
        if before is None or after is None:
            continue
        for hit in check_burn(before, after, index[sid], info, cat,
                              info[index[sid]], limits):
            alerts.append({**hit, "maneuver_at": m["to_epoch"],
                           "delta_sma_km": m["delta_sma_km"],
                           "delta_inc_deg": m["delta_inc_deg"]})
    return alerts


def judged(conn, since: str) -> tuple[int, int]:
    """(orbit changes, satellites) the rule has looked at since `since` (ISO):
    changes by payloads in low orbit, one for each satellite and element set."""
    low = set()
    for r in conn.execute(
            "SELECT DISTINCT m.satellite_id AS sid, m.to_epoch AS at, t.line2 AS line2"
            "  FROM maneuvers m"
            "  JOIN satellites s ON s.id = m.satellite_id"
            "  JOIN tle_history t ON t.satellite_id = m.satellite_id"
            "                    AND t.epoch = m.to_epoch"
            " WHERE m.to_epoch >= ? AND s.object_type = 'PAYLOAD'"
            "   AND m.kind IN ('sma_raise', 'sma_drop', 'inclination')", (since,)):
        try:
            if float(r["line2"][52:63]) >= LOW_ORBIT_MIN_REV_DAY:
                low.add((r["sid"], r["at"]))
        except (ValueError, IndexError):
            continue
    return len(low), len({sid for sid, _ in low})


# --- live picture of one pair -----------------------------------------------------------

def _latest(conn, satellite_id: int, known_by: str | None = None):
    sql = ("SELECT epoch, line1, line2 FROM tle_history WHERE satellite_id = ?"
           + (" AND ingested_at <= ?" if known_by else "")
           + " ORDER BY epoch DESC, id DESC LIMIT 1")
    return conn.execute(
        sql, (satellite_id, known_by) if known_by else (satellite_id,)).fetchone()


def range_km(tle_a, tle_b, times: list[datetime]) -> np.ndarray:
    """SGP4 distance between two satellites at each time (nan on failure)."""
    from backend.app.ingestion import propagate
    jd, fr = propagate.jday_arrays(times)
    sats = [propagate.satrec_from_tle(t["line1"], t["line2"]) for t in (tle_a, tle_b)]
    (ea, ra, _), (eb, rb, _) = (s.sgp4_array(jd, fr) for s in sats)
    d = np.linalg.norm(ra - rb, axis=1)
    d[(ea != 0) | (eb != 0)] = np.nan
    return d


def picture(conn, mover_id: int, target_id: int, now: datetime | None = None) -> dict | None:
    """Where the pair stands now: the three matches, the straight-line distance,
    how fast it is changing, and the closest pass in the next 72 hours."""
    now = (now or datetime.now(timezone.utc)).replace(microsecond=0)
    ta, tb = _latest(conn, mover_id), _latest(conn, target_id)
    if ta is None or tb is None:
        return None
    try:
        ea = np.array(elements(ta["line1"], ta["line2"], _epoch_s(ta["epoch"])))
        eb = np.array(elements(tb["line1"], tb["line2"], _epoch_s(tb["epoch"])))
    except (ValueError, IndexError):
        return None
    t = now.timestamp()
    g_now = geometry(advance(ea, t)[0], advance(eb, t))[0]
    g_next = geometry(advance(ea, t + DAY_S)[0], advance(eb, t + DAY_S))[0]
    steps = [now + timedelta(minutes=2 * i) for i in range(int(LOOKAHEAD_H * 30) + 1)]
    try:
        d = range_km(ta, tb, steps)
    except Exception:
        d = np.array([np.nan])
    ok = np.isfinite(d)
    out = {**_geo(g_now), "at": now.strftime(ISO_FMT),
           "drift_km_day": round(float(abs(g_next[2]) - abs(g_now[2])), 1),
           "range_km": round(float(d[0]), 1) if ok[0] else None,
           "next72_min_km": None, "next72_min_at": None,
           "data_age_h": round((t - min(ea[T], eb[T])) / 3600.0, 1)}
    if ok.any():
        k = int(np.nanargmin(d))
        out["next72_min_km"] = round(float(d[k]), 1)
        out["next72_min_at"] = steps[k].strftime(ISO_FMT)
    return out


def _has_left(kind: str, g: dict) -> bool:
    return (g["plane_deg"] > config.APPROACH_END_PLANE_DEG
            or abs(g["height_km"]) > config.APPROACH_END_HEIGHT_KM
            or (kind == "alongside"
                and abs(g["along_km"]) > config.APPROACH_END_ALONG_KM))


# --- stored alerts ---------------------------------------------------------------------

def record(conn, alerts: list[dict], detected_at: str, origin: str = "live") -> int:
    """Store alerts; returns how many were new. A pair that is already alongside
    keeps its first alert, and moving alongside closes the pair's plane alert."""
    new = 0
    for a in alerts:
        mover, target, kind = a["mover"]["id"], a["target"]["id"], a["kind"]
        open_kinds = {r[0] for r in conn.execute(
            "SELECT kind FROM approaches WHERE mover_id = ? AND target_id = ?"
            " AND status = 'active'", (mover, target)).fetchall()}
        if "alongside" in open_kinds or kind in open_kinds:
            continue
        cur = conn.execute(
            "INSERT OR IGNORE INTO approaches (mover_id, target_id, kind, maneuver_at,"
            " detected_at, origin, expected, delta_sma_km, delta_inc_deg, dv_ms,"
            " before_json, after_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (mover, target, kind, a["maneuver_at"], detected_at, origin,
             1 if a["expected"] else 0, a["delta_sma_km"], a["delta_inc_deg"],
             a["dv_ms"], json.dumps(a["before"]), json.dumps(a["after"])))
        if cur.rowcount <= 0:
            continue
        new += 1
        if kind == "alongside":
            conn.execute(
                "UPDATE approaches SET status = 'ended' WHERE mover_id = ?"
                " AND target_id = ? AND kind = 'plane' AND status = 'active'",
                (mover, target))
    conn.commit()
    return new


_OPEN_SQL = """
SELECT a.id AS id, a.mover_id AS mover_id, a.target_id AS target_id,
       a.kind AS kind, a.maneuver_at AS maneuver_at, a.closest_km AS closest_km,
       a.closest_at AS closest_at, a.last_checked_at AS last_checked_at,
       a.latest_json AS latest_json,
       m.name AS mover_name, m.intl_designator AS mover_intl, m.ops_status AS mover_ops,
       t.name AS target_name, t.intl_designator AS target_intl, t.ops_status AS target_ops
  FROM approaches a
  JOIN satellites m ON m.id = a.mover_id
  JOIN satellites t ON t.id = a.target_id
 WHERE a.status = 'active'
"""


def track(conn, now: datetime | None = None) -> int:
    """Refresh every open approach and close the ones that are over: the pair
    drifted apart, one of them came down, or the catalog named both as one
    series. A satellite without new orbit data keeps its last known picture for
    LOST_AFTER_DAYS: going quiet is not the same as leaving. Returns how many
    are still open."""
    now = (now or datetime.now(timezone.utc)).replace(microsecond=0)
    still_open = 0
    for r in conn.execute(_OPEN_SQL).fetchall():
        down = "D" in (r["mover_ops"], r["target_ops"])
        if down or flies_together(
                {"name": r["mover_name"], "intl_designator": r["mover_intl"]},
                {"name": r["target_name"], "intl_designator": r["target_intl"]}):
            conn.execute("UPDATE approaches SET status = 'ended' WHERE id = ?", (r["id"],))
            continue
        g = picture(conn, r["mover_id"], r["target_id"], now)
        if g is None:
            still_open += 1
            continue
        if g["data_age_h"] > MAX_ELEMENT_AGE_DAYS * 24.0 and r["latest_json"]:
            lost = g["data_age_h"] > LOST_AFTER_DAYS * 24.0
            still_open += not lost
            conn.execute("UPDATE approaches SET status = ? WHERE id = ?",
                         ("ended" if lost else "active", r["id"]))
            continue
        status = "ended" if _has_left(r["kind"], g) else "active"
        still_open += status == "active"
        km, at = r["closest_km"], r["closest_at"]
        # only the stretch not measured yet, with two days of overlap because
        # newer element sets also improve the recent past
        start = anomaly._parse_iso_utc(r["maneuver_at"])
        if km is not None and r["last_checked_at"]:
            start = max(start, anomaly._parse_iso_utc(r["last_checked_at"])
                        - timedelta(days=2))
        best = closest_between(conn, r["mover_id"], r["target_id"], start, now)
        if best is not None and (km is None or best[0] < km):
            km, at = best
        conn.execute(
            "UPDATE approaches SET latest_json = ?, last_checked_at = ?, status = ?,"
            " closest_km = ?, closest_at = ? WHERE id = ?",
            (json.dumps(g), g["at"], status, km, at, r["id"]))
    conn.commit()
    return still_open


def update(conn, now: datetime | None = None) -> dict:
    """One refresh's work: log orbit changes, raise new alerts, follow old ones."""
    now = (now or datetime.now(timezone.utc)).replace(microsecond=0)
    recorded = anomaly.record_maneuvers(conn, now=now)
    anomaly.update_steering(conn, now=now)
    since = (now - timedelta(hours=72)).strftime(ISO_FMT)
    new = record(conn, find(conn, since), now.strftime(ISO_FMT))
    return {"maneuvers_new": recorded, "approaches_new": new,
            "approaches_open": track(conn, now)}


# --- history ------------------------------------------------------------------------------

def _window_tles(conn, satellite_id: int, start: datetime, end: datetime) -> list[dict]:
    pad = timedelta(days=MAX_ELEMENT_AGE_DAYS)
    rows = conn.execute(
        "SELECT epoch, line1, line2 FROM tle_history WHERE satellite_id = ?"
        " AND epoch >= ? AND epoch <= ? ORDER BY epoch",
        (satellite_id, (start - pad).strftime(ISO_FMT),
         (end + pad).strftime(ISO_FMT))).fetchall()
    return [{"epoch": r["epoch"], "line1": r["line1"], "line2": r["line2"],
             "t": _epoch_s(r["epoch"])} for r in rows]


def distance_history(tles_a: list[dict], tles_b: list[dict], start: datetime,
                     end: datetime, step_min: float = 30.0) -> list[list]:
    """[[iso time, km], ...]: the pair's distance over time, each satellite
    placed with whichever of its element sets is nearest in time. Gaps longer
    than MAX_ELEMENT_AGE_DAYS stay empty instead of being guessed."""
    if not tles_a or not tles_b:
        return []
    from backend.app.ingestion import propagate
    n = int((end - start) / timedelta(minutes=step_min)) + 1
    times = [start + timedelta(minutes=step_min * i) for i in range(n)]
    ts = np.array([t.timestamp() for t in times])
    jd, fr = propagate.jday_arrays(times)

    def positions(tles):
        ep = np.array([r["t"] for r in tles])
        j = np.clip(np.searchsorted(ep, ts), 1, max(len(ep) - 1, 1))
        if len(ep) == 1:
            near = np.zeros(len(ts), dtype=int)
        else:
            near = np.where(ts - ep[j - 1] <= ep[j] - ts, j - 1, j)
        r = np.full((len(ts), 3), np.nan)
        for k in np.unique(near):
            m = (near == k) & (np.abs(ts - ep[k]) <= MAX_ELEMENT_AGE_DAYS * DAY_S)
            if not m.any():
                continue
            sat = propagate.satrec_from_tle(tles[k]["line1"], tles[k]["line2"])
            e, pos, _ = sat.sgp4_array(jd[m], fr[m])
            pos[e != 0] = np.nan
            r[m] = pos
        return r

    d = np.linalg.norm(positions(tles_a) - positions(tles_b), axis=1)
    return [[t.strftime(ISO_FMT), round(float(x), 2)]
            for t, x in zip(times, d) if np.isfinite(x)]


def in_bins(points: list[list], hours: float) -> list[list]:
    """[[iso, nearest km, farthest km], ...]: a distance history in equal steps,
    each stamped with its nearest moment. Steps without data are left out."""
    bins: dict[int, list] = {}
    for at, km in points:
        k = int(_epoch_s(at) // (hours * 3600.0))
        b = bins.setdefault(k, [at, km, km])
        if km < b[1]:
            b[0], b[1] = at, km
        b[2] = max(b[2], km)
    return [[at, round(lo, 2), round(hi, 2)] for at, lo, hi in bins.values()]


def closest_between(conn, mover_id: int, target_id: int, start: datetime,
                    end: datetime) -> tuple[float, str] | None:
    """(km, iso time) of the pair's closest pass in a stretch of stored history.
    None without data."""
    hist = distance_history(_window_tles(conn, mover_id, start, end),
                            _window_tles(conn, target_id, start, end),
                            start, end, step_min=5.0)
    if not hist:
        return None
    at, km = min(hist, key=lambda p: p[1])
    return km, at


# --- replay -----------------------------------------------------------------------------------

def replay_rows(rows, names: dict[int, dict], start: str = "",
                limits=((None, None, None),)):
    """Run the rule over element sets in the order they became known.

    rows: (satellite_id, epoch, line1, line2, ingested_at), sorted by ingested_at.
    names: satellite_id -> {id, norad_id, name, intl_designator}.
    Every burn is judged against the catalog as it stood at that download.
    Yields (download time, burns judged, [alerts for each entry of `limits`])."""
    info: list[dict] = []
    index: dict[int, int] = {}
    cat = np.zeros((0, 7))
    newest: dict[int, tuple] = {}       # satellite id -> its newest set so far

    def flush(at, updates, burns):
        nonlocal cat
        fresh = [(sid, el) for sid, el in updates.items() if sid not in index]
        for sid, _ in fresh:
            index[sid] = len(info)
            info.append(names[sid])
        if fresh:
            cat = np.vstack([cat, np.array([el for _, el in fresh], dtype=float)])
        for sid, el in updates.items():
            cat[index[sid]] = el
        results = [[] for _ in limits]
        for sid, before, after, item in burns:
            for n, lim in enumerate(limits):
                for hit in check_burn(before, after, index[sid], info, cat,
                                      info[index[sid]], lim):
                    results[n].append({**hit, "maneuver_at": item["to_epoch"],
                                       "delta_sma_km": item["delta_sma_km"],
                                       "delta_inc_deg": item["delta_inc_deg"]})
        return at, len(burns), results

    at, updates, burns = None, {}, []
    for r in rows:
        sid = r["satellite_id"]
        if sid not in names:
            continue
        if r["ingested_at"] != at:
            if at is not None and (updates or burns):
                out = flush(at, updates, burns)
                if at >= start:
                    yield out
            at, updates, burns = r["ingested_at"], {}, []
        try:
            a_km, inc, mm, ndot = anomaly.tle_mean_elements(r["line1"], r["line2"])
            t = _epoch_s(r["epoch"])
            el = np.array(elements(r["line1"], r["line2"], t))
        except (ValueError, IndexError):
            continue
        prev = newest.get(sid)
        if prev is not None and t <= prev[1]:
            continue                    # an older set that arrived late
        cur = (sid, t, a_km, inc, mm, ndot, r["epoch"], el)
        if (prev is not None and at >= start and el[A] <= LOW_ORBIT_A_KM
                and t - prev[1] <= MAX_BURN_GAP_DAYS * DAY_S):
            row = {"satellite_id": sid, "norad_id": names[sid]["norad_id"],
                   "name": names[sid]["name"]}
            items = anomaly._pair_items(row, prev[:7], cur[:7], (t - prev[1]) / DAY_S)
            if items:
                burns.append((sid, prev[7], el, items[0]))
        newest[sid] = cur
        updates[sid] = el
    if at is not None and (updates or burns) and at >= start:
        yield flush(at, updates, burns)


def replay(conn, start: str, end: str, limits=((None, None, None),)):
    """replay_rows() over this database's stored history."""
    warm = (anomaly._parse_iso_utc(start)
            - timedelta(days=MAX_ELEMENT_AGE_DAYS)).strftime(ISO_FMT)
    names = {r["id"]: {k: r[k] for k in ("id", "norad_id", "name", "intl_designator")}
             for r in conn.execute(
                 "SELECT id, norad_id, name, intl_designator FROM satellites"
                 " WHERE object_type = 'PAYLOAD'").fetchall()}
    rows = conn.execute(
        "SELECT satellite_id, epoch, line1, line2, ingested_at FROM tle_history"
        " WHERE ingested_at >= ? AND ingested_at <= ?"
        " ORDER BY ingested_at, satellite_id, epoch", (warm, end))
    yield from replay_rows(rows, names, start, limits)


# --- who is near one satellite --------------------------------------------------------------

def neighbors(conn, norad_id: int, now: datetime | None = None, limit: int = 12) -> list[dict]:
    """Payloads in almost the same orbit as one satellite, nearest first. Wider
    than the alert limits: this answers "who is around me?"."""
    now = now or datetime.now(timezone.utc)
    info, cat = payloads(conn)
    k = next((i for i, p in enumerate(info) if p["norad_id"] == norad_id), None)
    if k is None:
        return []
    t = now.timestamp()
    fresh = np.abs(t - cat[:, T]) <= MAX_ELEMENT_AGE_DAYS * DAY_S
    el = advance(cat, t)
    g = geometry(el[k], el)
    near = alongside(g, 2.0, 10.0, 3000.0) & fresh
    near[k] = False
    order = sorted(np.nonzero(near)[0], key=lambda i: abs(g[i, 2]))
    return [{**info[i], **_geo(g[i]), "together": flies_together(info[k], info[i])}
            for i in order[:limit]]
