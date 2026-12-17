"""TLE element-delta anomaly scan - maneuver-candidate detection.

For every satellite with two or more TLEs inside the scan window, successive
TLE pairs are differenced on two mean elements that maneuvers move and that
TLEs measure well:

- semi-major axis, derived from the line-2 mean motion via
  a = (mu / n^2)^(1/3) with mu = 398600.4418 km^3/s^2. TLE mean motion is a
  Kozai mean element, so the absolute SMA is offset from the osculating value
  by a few km - but the offset is common to both TLEs of a pair, so the
  DIFFERENCE is a clean signal;
- inclination, read directly from line 2 (degrees).

Drag-consistency heuristic (documented per contract)
----------------------------------------------------
Atmospheric drag lowers the SMA continuously, so an SMA drop is only
anomalous when it exceeds what the TLE's own drag term already explains.
Line 1 cols 34-43 carry n-dot/2 [rev/day^2]; with a proportional to n^(-2/3),
da/dn = -(2/3) a/n, so the drag-expected SMA change across a pair's interval
is

    expected_dsma_km = -(2/3) * (a1 / n1) * ndot1 * dt_days

with a1 [km] and n1 [rev/day] from the EARLIER TLE of the pair (the drag
state in effect across the interval) and ndot1 = 2 * (line-1 field). This is
the same n-dot -> dSMA/day conversion the re-entry watch uses for its decay
rate.

Flag rules
----------
- sma_raise:   dSMA >= +0.5 km. Drag cannot raise an orbit, so any raise at
               or above threshold is a maneuver signature regardless of n-dot.
- sma_drop:    dSMA <= -0.5 km and dSMA < 2 x expected_dsma_km - only drops
               beyond TWICE the drag-explained amount are flagged; anything
               within 2x drag is ordinary decay (plus TLE fit noise).
- inclination: |dinc| >= 0.01 deg. Drag leaves inclination essentially
               untouched; plane changes are expensive and deliberate. A pair
               that trips both an SMA rule and the inclination rule yields
               two items (one per kind).

Long gaps
---------
A pair more than MAX_PAIR_DAYS apart is not an orbit change. Over a longer gap
drag, the Moon and the Sun move an orbit by more than these thresholds, so one
burn can't be told from slow drift, and the change can't be given a date.
The stored log keeps such a difference apart (its kind ends in "_gap"), only
so that a statement in an old watch log can still be looked up. Nothing counts
it: not the scan, not the steering rule, not the approach watch.

Results are sorted by |delta| descending (km for the SMA kinds, degrees for
the inclination kind - the contract's single ordering) and capped at 50.
Element extraction is direct fixed-column TLE parsing (no SGP4 needed);
malformed rows are skipped, never fatal.
"""
import math
from datetime import datetime, timedelta, timezone

MU_KM3_S2 = 398600.4418        # matches propagate.py / maneuver.py

SMA_DELTA_KM = 0.5             # |dSMA| flag threshold [km]
INC_DELTA_DEG = 0.01           # |dinc| flag threshold [deg]
DRAG_TOLERANCE_FACTOR = 2.0    # drops within this multiple of drag pass
MAX_PAIR_DAYS = 3.0            # a wider gap can't tell one burn from slow drift
DATED_KINDS = ("sma_raise", "sma_drop", "inclination")
UNDATED = "_gap"               # ends the kind of a difference across a wider gap
MAX_RESULTS = 50               # contract cap

ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"

_TLES_IN_WINDOW_SQL = """
SELECT s.norad_id   AS norad_id,
       s.name       AS name,
       t.satellite_id AS satellite_id,
       t.epoch      AS epoch,
       t.line1      AS line1,
       t.line2      AS line2
  FROM tle_history t
  JOIN satellites s ON s.id = t.satellite_id
 WHERE t.epoch >= ?
 ORDER BY t.satellite_id ASC, t.epoch ASC, t.id ASC
"""


def _parse_iso_utc(s: str) -> datetime:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def tle_mean_elements(line1: str, line2: str) -> tuple[float, float, float, float]:
    """(a_km, inc_deg, mm_rev_day, ndot_rev_day2) from fixed TLE columns.

    a from the Kozai mean motion via a = (mu/n^2)^(1/3); ndot is the full
    first derivative of mean motion (2x the line-1 n-dot/2 field), rev/day^2.
    Raises ValueError on malformed lines or a non-positive mean motion.
    """
    mm = float(line2[52:63])                     # rev/day
    if mm <= 0.0:
        raise ValueError(f"non-positive mean motion ({mm})")
    inc = float(line2[8:16])                     # deg
    ndot = 2.0 * float(line1[33:43])             # field stores n-dot/2
    n_rad_s = mm * 2.0 * math.pi / 86400.0
    a_km = (MU_KM3_S2 / (n_rad_s * n_rad_s)) ** (1.0 / 3.0)
    return a_km, inc, mm, ndot


def _sort_magnitude(item: dict) -> float:
    """|delta| for the contract's ordering: km for SMA kinds, deg for inc."""
    if item["kind"] == "inclination":
        return abs(item["delta_inc_deg"])
    return abs(item["delta_sma_km"])


def find_maneuvers(conn, cutoff: str, known_by: str | None = None,
                   undated: bool = False) -> list[dict]:
    """Every maneuver signature between successive element sets newer than
    `cutoff` (ISO epoch) and at most MAX_PAIR_DAYS apart, unsorted and uncapped.

    known_by: use only element sets Kessler had already downloaded at that
    time (ingested_at), so a replay of the past can't see the future.
    undated: also return the differences across wider gaps, their kind ending
    in UNDATED."""
    sql, params = _TLES_IN_WINDOW_SQL, [cutoff]
    if known_by is not None:
        sql = sql.replace("WHERE t.epoch >= ?",
                          "WHERE t.epoch >= ? AND t.ingested_at <= ?")
        params.append(known_by)
    items: list[dict] = []
    prev = None  # (satellite_id, epoch_dt, a_km, inc_deg, mm, ndot, epoch_iso)

    for row in conn.execute(sql, params):
        try:
            a_km, inc_deg, mm, ndot = tle_mean_elements(
                row["line1"], row["line2"])
            epoch_dt = _parse_iso_utc(row["epoch"])
        except (ValueError, IndexError):
            continue  # malformed TLE/epoch: skip the row, never fatal
        cur = (row["satellite_id"], epoch_dt, a_km, inc_deg, mm, ndot,
               row["epoch"])
        if prev is not None and prev[0] == cur[0]:
            dt_days = (epoch_dt - prev[1]).total_seconds() / 86400.0
            if 0.0 < dt_days <= MAX_PAIR_DAYS:
                items.extend(_pair_items(row, prev, cur, dt_days))
            elif undated and dt_days > MAX_PAIR_DAYS:
                items.extend({**it, "kind": it["kind"] + UNDATED}
                             for it in _pair_items(row, prev, cur, dt_days))
        prev = cur
    return items


def scan(conn, since_hours: float = 48) -> dict:
    """Maneuver signatures in successive TLE pairs of the last `since_hours`
    (bounds are clamped by the API layer, not here): the MAX_RESULTS largest,
    with `total` and `satellites` counting all of them. See the module
    docstring for the heuristic."""
    cutoff = (datetime.now(timezone.utc)
              - timedelta(hours=float(since_hours))).strftime(ISO_FMT)
    found = find_maneuvers(conn, cutoff)
    found.sort(key=_sort_magnitude, reverse=True)
    return {
        "total": len(found),
        "satellites": len({it["satellite_id"] for it in found}),
        "items": [{k: v for k, v in it.items() if k != "satellite_id"}
                  for it in found[:MAX_RESULTS]],
    }


def scan_tle_deltas(conn, since_hours: float = 48) -> list[dict]:
    """Just the items of scan()."""
    return scan(conn, since_hours)["items"]


# --- who steers -----------------------------------------------------------------
# A satellite "steers" when it changed its own height at least twice within
# 30 days by more than drag explains. Once seen, it counts for good (a gap in
# the data isn't a loss of thrusters); the catalog says when it stops working.
# Tilt changes don't count (they are the noisy ones), and neither do orbits
# where dead objects trip the rule too: below 350 km, where drag takes over,
# and elongated or high orbits, where the Moon and Sun pull.
# scripts/validation/steering.py measures the rule on dead objects, which
# can't steer.

STEER_WINDOW_DAYS = 30
STEER_MIN_CHANGES = 2          # one flag can be a bad element set; two rarely are
STEER_MIN_PERIGEE_KM = 350.0
STEER_MAX_HEIGHT_KM = 2000.0
STEER_MAX_ECC = 0.02
RE_KM = 6378.137


def steering_applies(line1: str, line2: str) -> bool:
    """Is this an orbit where the steering rule can be trusted?"""
    try:
        a_km = tle_mean_elements(line1, line2)[0]
        ecc = float("0." + line2[26:33].strip())
    except (ValueError, IndexError):
        return False
    return (ecc < STEER_MAX_ECC and a_km - RE_KM < STEER_MAX_HEIGHT_KM
            and a_km * (1.0 - ecc) - RE_KM > STEER_MIN_PERIGEE_KM)


def record_maneuvers(conn, since_hours: float = 72, now: datetime | None = None) -> int:
    """Store the maneuver signatures whose newer element set is from the last
    `since_hours`; returns how many orbit changes were new. The first call on
    a database goes through all its history, and keeps the differences across
    wider gaps too (see the module docstring)."""
    now = now or datetime.now(timezone.utc)
    since = (now - timedelta(hours=float(since_hours))).strftime(ISO_FMT)
    cutoff = (now - timedelta(hours=float(since_hours), days=MAX_PAIR_DAYS)
              ).strftime(ISO_FMT)    # the older set of a pair can be this old
    history = conn.execute("SELECT 1 FROM maneuvers LIMIT 1").fetchone() is None
    if history:
        since = cutoff = ""
    found_at = now.strftime(ISO_FMT)
    new = 0
    for it in find_maneuvers(conn, cutoff, undated=history):
        if it["to_epoch"] < since:
            continue
        cur = conn.execute(
            "INSERT OR IGNORE INTO maneuvers (satellite_id, from_epoch, to_epoch,"
            " kind, delta_sma_km, delta_inc_deg, found_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (it["satellite_id"], it["from_epoch"], it["to_epoch"], it["kind"],
             it["delta_sma_km"], it["delta_inc_deg"], found_at))
        new += 1 if cur.rowcount > 0 and it["kind"] in DATED_KINDS else 0
    conn.commit()
    return new


def steering(conn, satellite_ids=None, now: datetime | None = None) -> dict[int, str]:
    """satellite_id -> epoch of its latest height change, for satellites seen to
    steer (see the rule above) at any time in the stored history up to `now`."""
    until = (now or datetime.now(timezone.utc)).strftime(ISO_FMT)
    wanted = None if satellite_ids is None else set(satellite_ids)
    window = timedelta(days=STEER_WINDOW_DAYS)
    hits: dict[int, str] = {}
    sid, recent = None, []              # this satellite's changes inside the window
    for r in conn.execute(
            "SELECT DISTINCT satellite_id, to_epoch FROM maneuvers"
            " WHERE to_epoch <= ? AND kind IN ('sma_raise', 'sma_drop')"
            " ORDER BY satellite_id, to_epoch", (until,)):
        if r["satellite_id"] != sid:
            sid, recent = r["satellite_id"], []
        if wanted is not None and sid not in wanted:
            continue
        at = _parse_iso_utc(r["to_epoch"])
        recent = [t for t in recent if at - t <= window] + [at]
        if len(recent) >= STEER_MIN_CHANGES or sid in hits:
            hits[sid] = r["to_epoch"]
    out = {}
    for sid, last in hits.items():
        tle = conn.execute(
            "SELECT line1, line2 FROM tle_history WHERE satellite_id = ?"
            " ORDER BY epoch DESC, id DESC LIMIT 1", (sid,)).fetchone()
        if tle is not None and steering_applies(tle["line1"], tle["line2"]):
            out[sid] = last
    return out


def update_steering(conn, now: datetime | None = None) -> int:
    """Write steering() onto satellites.steers_at, so every alert can say who
    can move. Returns how many satellites steer."""
    found = steering(conn, now=now)
    conn.execute("UPDATE satellites SET steers_at = NULL WHERE steers_at IS NOT NULL")
    conn.cursor().executemany("UPDATE satellites SET steers_at = ? WHERE id = ?",
                              [(last, sid) for sid, last in found.items()])
    conn.commit()
    return len(found)


def _pair_items(row, prev, cur, dt_days: float) -> list[dict]:
    """Flagged items (0..2) for one successive TLE pair of one satellite."""
    _sid, _e1, a1, inc1, mm1, ndot1, epoch1_iso = prev
    _sid2, _e2, a2, inc2, _mm2, _ndot2, epoch2_iso = cur
    d_a = a2 - a1
    d_inc = inc2 - inc1
    # Drag-expected SMA change across the interval, from the EARLIER TLE's
    # own drag term: da/dn = -(2/3) a/n (module docstring).
    expected = -(2.0 / 3.0) * (a1 / mm1) * ndot1 * dt_days

    flagged: list[dict] = []

    def item(kind: str) -> dict:
        return {
            "satellite_id": row["satellite_id"],
            "norad_id": row["norad_id"],
            "name": row["name"],
            "kind": kind,
            "delta_sma_km": round(d_a, 3),
            "delta_inc_deg": round(d_inc, 4),
            "expected_drag_dsma_km": round(expected, 3),
            "sma_km": round(a2, 2),
            "from_epoch": epoch1_iso,
            "to_epoch": epoch2_iso,
            "dt_hours": round(dt_days * 24.0, 2),
        }

    if d_a >= SMA_DELTA_KM:
        flagged.append(item("sma_raise"))
    elif d_a <= -SMA_DELTA_KM and d_a < DRAG_TOLERANCE_FACTOR * expected:
        flagged.append(item("sma_drop"))
    if abs(d_inc) >= INC_DELTA_DEG:
        flagged.append(item("inclination"))
    return flagged
