"""What does the approach rule do on everything that happened, not just the famous case?

1. Record. The stored orbit history is replayed download by download with the
   live rule, and again with looser limits, to show why the limits are where
   they are. Pairs are counted, not repeated alerts.

2. Station visits. Every ship that flew to a space station this year and was in
   the public data before it arrived is an approach the rule must catch, because
   we know it happened. The orbit data is in data/station_visits.json
   (Space-Track.org gp_history); --fetch downloads it again.

3. Cases. How early the rule speaks up on the two archived approaches.

    .venv/bin/python scripts/validation/approaches.py [--fetch] [--raw rows.json ...]
"""
import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
from common import read_only, save
from pathlib import Path

from backend.app import config
from backend.app.ingestion.celestrak import ISO_FMT, tle_epoch
from backend.app.models import approach
from backend.app.scenarios import approaches as cases
from backend.app.scenarios import archive

VISITS = Path(__file__).parent / "data" / "station_visits.json"
STATIONS = {25544: "ISS (ZARYA)", 48274: "CSS (TIANHE-1)"}
SHIPS = {
    67796: ("CREW DRAGON 12", 25544), 68319: ("PROGRESS MS-33", 25544),
    68689: ("CYGNUS NG-24", 25544), 68837: ("PROGRESS MS-34", 25544),
    69103: ("DRAGON CRS-34", 25544), 100057: ("SOYUZ MS-29", 25544),
    100712: ("PROGRESS MS-35", 25544), 100882: ("CREW DRAGON 13", 25544),
    101031: ("DRAGON CRS-35", 25544), 101457: ("PROGRESS MS-36", 25544),
    101527: ("CYGNUS NG-25", 25544), 69049: ("TIANZHOU-10", 48274),
    69180: ("SHENZHOU-23", 48274), 101512: ("SHENZHOU-24", 48274),
}
DAYS_KEPT = 12                  # of each ship's orbit data, from its first element set
ARRIVED_KM = 3.0
LOOSER = ((0.5, 2.0, 1000.0), (1.0, 3.0, 1500.0), (1.0, 5.0, 2000.0), (2.0, 5.0, 3000.0))


def _t(iso: str) -> datetime:
    return datetime.strptime(iso, ISO_FMT).replace(tzinfo=timezone.utc)


# --- 1: the stored history ------------------------------------------------------------

def record(conn) -> dict:
    first, last = conn.execute(
        "SELECT MIN(ingested_at), MAX(ingested_at) FROM tle_history"
        " WHERE ingested_at >= '2026-07-21'").fetchone()
    limits = ((None, None, None), *LOOSER)
    pairs = [{} for _ in limits]
    burns = downloads = 0
    for _at, judged, found in approach.replay(conn, first, last, limits):
        burns += judged
        downloads += 1
        for k, alerts in enumerate(found):
            for a in alerts:
                if k and a["kind"] != "alongside":
                    continue                # the plane rule's limits don't change
                key = (a["mover"]["norad_id"], a["target"]["norad_id"], a["kind"])
                pairs[k].setdefault(key, a)
    return {
        "from": first, "to": last, "downloads": downloads, "orbit_changes": burns,
        "alerts": [{"mover": a["mover"]["name"], "target": a["target"]["name"],
                    "kind": a["kind"], "maneuver_at": a["maneuver_at"],
                    "expected": a["expected"]} for a in pairs[0].values()],
        "looser_limits": [
            {"plane_deg": lim[0], "height_km": lim[1], "along_km": lim[2],
             "pairs": len(p), "not_station_visits": sum(not a["expected"] for a in p.values())}
            for lim, p in zip(LOOSER, pairs[1:])],
        "limits": {"plane_deg": config.APPROACH_PLANE_DEG, "height_km": config.APPROACH_HEIGHT_KM,
                   "along_km": config.APPROACH_ALONG_KM},
    }


# --- 2: known visits --------------------------------------------------------------------

def build_visits(rows: list[dict]) -> None:
    """Keep each ship's first days and its station's element sets around them."""
    by_norad = archive.parse_history_rows(rows, before=datetime(2100, 1, 1, tzinfo=timezone.utc))
    keep = defaultdict(dict)
    for ship, (_name, station) in SHIPS.items():
        sets = by_norad.get(ship, [])
        if not sets:
            continue
        lo = _t(sets[0]["epoch"])
        hi = (lo + timedelta(days=DAYS_KEPT)).strftime(ISO_FMT)
        before = (lo - timedelta(days=3)).strftime(ISO_FMT)
        for norad, since in ((ship, ""), (station, before)):
            for e in by_norad.get(norad, []):
                if since <= e["epoch"] <= hi:
                    keep[norad][e["epoch"]] = [e.get("published") or e["epoch"],
                                               e["line1"], e["line2"]]
    body = ",\n".join(f' "{n}": [\n' + ",\n".join("  " + json.dumps(sets[k]) for k in sorted(sets))
                      + "\n ]" for n, sets in sorted(keep.items()))
    VISITS.parent.mkdir(exist_ok=True)
    VISITS.write_text("{\n" + body + "\n}\n")
    print(f"{VISITS.name}: {VISITS.stat().st_size:,} bytes,",
          {n: len(v) for n, v in sorted(keep.items())})


def fetch() -> list[dict]:
    import httpx

    from backend.app.ingestion import spacetrack
    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        spacetrack.login(client)
        resp = client.get(archive.history_url(
            [*STATIONS, *SHIPS], datetime(2026, 1, 1, tzinfo=timezone.utc),
            datetime.now(timezone.utc)))
        resp.raise_for_status()
        return resp.json()


def visits() -> dict:
    """Run the live rule over the element sets in the order they were published."""
    sets = {int(n): sorted(({"published": p, "line1": a, "line2": b,
                             "epoch": tle_epoch(a).strftime(ISO_FMT), "t": tle_epoch(a).timestamp()}
                            for p, a, b in rows), key=lambda r: r["t"])
            for n, rows in json.loads(VISITS.read_text()).items()}
    names = {n: {"id": n, "norad_id": n, "name": STATIONS.get(n) or SHIPS[n][0],
                 "intl_designator": None} for n in sets}
    out = []
    for ship, (name, station) in sorted(SHIPS.items(), key=lambda kv: sets[kv[0]][0]["t"]):
        mine = sets[ship]
        rows = sorted(({"satellite_id": n, "ingested_at": r["published"], **r}
                       for n in (ship, station) for r in sets[n]),
                      key=lambda r: (r["ingested_at"], r["satellite_id"], r["t"]))
        alert = next(((at, a) for at, _, (found,) in approach.replay_rows(rows, names)
                      for a in found if a["mover"]["norad_id"] == ship), None)
        lo = datetime.fromtimestamp(mine[0]["t"], timezone.utc).replace(microsecond=0)
        hi = datetime.fromtimestamp(min(mine[-1]["t"], sets[station][-1]["t"]), timezone.utc)
        path = approach.distance_history(mine, sets[station], lo, hi, step_min=5.0)
        arrived = next((t for t, km in path if km < ARRIVED_KM), None)
        near = min(sets[station], key=lambda r: abs(r["t"] - mine[0]["t"]))
        gap = approach.geometry(
            np.array(approach.elements(mine[0]["line1"], mine[0]["line2"], mine[0]["t"])),
            approach.advance(np.array([approach.elements(near["line1"], near["line2"], near["t"])]),
                             mine[0]["t"]))
        seen = not bool(approach.alongside(gap)[0])
        out.append({"ship": name, "station": STATIONS[station], "first_data": mine[0]["epoch"],
                    "arrived": arrived, "in_public_data_before_arrival": seen,
                    "alert_known_at": alert[0] if alert else None})
    seen = [v for v in out if v["in_public_data_before_arrival"]]
    late = [(_t(v["alert_known_at"]) - _t(v["arrived"])).total_seconds() / 3600.0
            for v in seen if v["alert_known_at"] and v["arrived"]]
    return {"ships": len(out), "seen_before_arrival": len(seen),
            "caught": sum(v["alert_known_at"] is not None for v in seen),
            # a ship that docks within a day or two outruns the public data
            "hours_from_arrival_to_alert_median": round(float(np.median(late)), 1),
            "visits": out}


# --- 3: the archived cases -----------------------------------------------------------------

def archived() -> list[dict]:
    out = []
    for slug in cases.CASES:
        c = cases.replay_case(slug)
        out.append({"case": c["title"], "closest_at": c["closest"]["at"],
                    "alerts": [{"known_at": a["known_at"], "kind": a["kind"],
                                "mover": a["mover"]["name"], "target": a["target"]["name"]}
                               for a in c["alerts"]],
                    **c["lead"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch", action="store_true", help="download the station visits again")
    ap.add_argument("--raw", nargs="*", help="build them from saved gp_history JSON files")
    args = ap.parse_args()
    if args.raw:
        build_visits([r for f in args.raw for r in json.loads(Path(f).read_text())])
    elif args.fetch:
        build_visits(fetch())
    save("approaches", {"record": record(read_only()), "station_visits": visits(),
                        "cases": archived()})


if __name__ == "__main__":
    main()
