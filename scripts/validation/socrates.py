"""Does Kessler's screening find the same close approaches as STK?

CelesTrak's SOCRATES Plus runs STK, the standard commercial tool, over the public
catalog and lists every pass under 5 km in the coming week. This takes the objects
for which Kessler has stored the very same element set, runs Kessler's screening on
them over the same week, and compares the two lists pair by pair.

The list is about 20 MB and comes out up to three times a day, so download it once:

    curl -o socrates.csv https://celestrak.org/SOCRATES/sort-minRange.csv
    .venv/bin/python scripts/validation/socrates.py socrates.csv
"""
import argparse
import csv
from bisect import bisect_left
from datetime import datetime, timedelta, timezone

import numpy as np
from common import read_only, save, share
from sgp4.api import Satrec

from backend.app import config
from backend.app.ingestion import screening

WITHIN_KM = 5.0                 # what SOCRATES lists
WEEK_H = 168.0
SAME_EPOCH_S = 60.0             # its epochs are rounded to 0.001 day (86 s)
SAME_PASS_S = 60.0              # two times this close are the same pass
WORKING = "+PBSX"               # the status letter after each name: [+], [-], ...


def read_list(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            tca = datetime.fromisoformat(r["TCA"]).replace(tzinfo=timezone.utc)
            rows.append({
                "pair": (int(r["NORAD_CAT_ID_1"]), int(r["NORAD_CAT_ID_2"])), "tca": tca,
                "epochs": tuple((tca - timedelta(days=float(r[f"DSE_{k}"]))).timestamp()
                                for k in "12"),
                "km": float(r["TCA_RANGE"]), "ms": 1000.0 * float(r["TCA_RELATIVE_SPEED"]),
                "names": (r["OBJECT_NAME_1"], r["OBJECT_NAME_2"])})
    return rows


def surely_screened(a: str, b: str) -> bool:
    """SOCRATES screens working satellites against everything, but leaves out pairs
    inside a fleet by a rule of its own. A pair with exactly one working satellite
    is one it must have looked at."""
    return (a[-2] in WORKING) != (b[-2] in WORKING)


def same_elements(conn, rows: list[dict]) -> dict[int, dict]:
    """norad id -> the stored element set the list was computed from."""
    used: dict[int, list[float]] = {}
    for r in rows:
        for norad, epoch in zip(r["pair"], r["epochs"]):
            used.setdefault(norad, []).append(epoch)
    since = datetime.fromtimestamp(min(min(v) for v in used.values()) - 3600, timezone.utc)
    stored: dict[int, list] = {}
    for t in conn.execute(
            "SELECT s.norad_id, t.epoch, t.line1, t.line2 FROM tle_history t"
            "  JOIN satellites s ON s.id = t.satellite_id WHERE t.epoch >= ?"
            " ORDER BY t.epoch", (since.strftime("%Y-%m-%dT%H:%M:%SZ"),)):
        at = datetime.fromisoformat(t["epoch"].replace("Z", "+00:00")).timestamp()
        stored.setdefault(t["norad_id"], []).append((at, t["line1"], t["line2"]))
    out = {}
    for norad, epochs in used.items():
        sets = stored.get(norad, [])
        mid = (min(epochs) + max(epochs)) / 2.0
        k = bisect_left([s[0] for s in sets], mid - SAME_EPOCH_S)
        near = [s for s in sets[k:k + 3] if abs(s[0] - mid) <= SAME_EPOCH_S]
        if len(near) == 1:
            out[norad] = {"norad_id": norad, "line1": near[0][1], "line2": near[0][2]}
    return out


def low_orbit(row: dict) -> bool:
    sat = Satrec.twoline2rv(row["line1"], row["line2"])
    return screening._apogee_km(sat) <= config.SCREENING_MAX_LEO_ALT_KM


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", help="SOCRATES Plus results (sort-minRange.csv)")
    rows = read_list(ap.parse_args().csv)
    start = min(r["tca"] for r in rows).replace(minute=0, second=0, microsecond=0)
    catalog = {n: row for n, row in same_elements(read_only(), rows).items() if low_orbit(row)}

    # SOCRATES lists every pass of a pair, Kessler the closest one of the window
    passes: dict[tuple[int, int], list[dict]] = {}
    for r in rows:
        if all(n in catalog for n in r["pair"]) and r["ms"] >= config.SCREENING_MIN_REL_VEL_MS:
            passes.setdefault(tuple(sorted(r["pair"])), []).append(r)
    events, _ = screening.screen_all(
        list(catalog.values()), [(set(catalog), WITHIN_KM)], start=start, window_hours=WEEK_H)
    mine = {tuple(sorted((e.primary_norad, e.secondary_norad))): e for e in events}

    time_off, miss_off, missing = [], [], []
    for pair, listed in passes.items():
        e = mine.get(pair)
        near = min(listed, key=lambda r: abs((r["tca"] - e.tca).total_seconds())) if e else None
        if not near or abs((near["tca"] - e.tca).total_seconds()) > SAME_PASS_S:
            missing.append((pair, min(listed, key=lambda r: r["km"])))
            continue
        time_off.append(abs((near["tca"] - e.tca).total_seconds()))
        miss_off.append(abs(1000.0 * near["km"] - e.miss_distance_m))
    names = {n: name for r in rows for n, name in zip(r["pair"], r["names"])}
    also = [pair for pair in mine if surely_screened(*(names[n] for n in pair))]
    extra = [pair for pair in also if pair not in passes]
    for pair, r in missing[:20]:
        print("not found:", pair, r["tca"], r["km"], "km", mine.get(pair))
    for pair in extra[:20]:
        print("not listed:", [names[n] for n in pair], mine[pair].tca, mine[pair].miss_distance_m)
    save("socrates", {
        "listed_passes": len(rows), "week_from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "objects_with_the_same_orbit": len(catalog), "within_km": WITHIN_KM,
        "pairs": len(passes), "found": len(time_off),
        "found_percent": share(len(time_off), len(passes)),
        "time_difference_s": {"median": round(float(np.median(time_off)), 3),
                              "p99": round(float(np.percentile(time_off, 99)), 3),
                              "max": round(max(time_off), 3)},
        "miss_difference_m": {"median": round(float(np.median(miss_off)), 1),
                              "p99": round(float(np.percentile(miss_off, 99)), 1),
                              "max": round(max(miss_off), 1)},
        "kessler_pairs_with_one_working_satellite": len(also), "not_listed": len(extra),
    })


if __name__ == "__main__":
    main()
