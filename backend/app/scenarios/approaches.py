"""Archived approaches: real cases, replayed by the live rule on public data.

Every case holds the element sets of a few satellites and the time Space-Track
published each one (backend/app/scenarios/approaches/<slug>.json, built by
scripts/fetch_approach_cases.py). Nothing about the outcome is stored: the
alerts, the burns and the distances are computed here by models/approach.py,
the same code that watches the live catalog. So a case shows what the rule
would have said, and when.

Orbit data: Space-Track.org, U.S. Space Command.
"""
import functools
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from backend.app.ingestion.celestrak import ISO_FMT, tle_epoch
from backend.app.models import anomaly, approach

CASE_DIR = Path(__file__).parent / "approaches"
CLOSE_UP_STEP_MIN = 10.0
BIG_BURN_KM = 1.5               # burns worth naming in a case's timeline
BIG_BURN_DEG = 0.1

CASES = {
    "cosmos-2612": {
        "title": "Cosmos 2612 and ICEYE-X36",
        "summary": "A Russian military satellite matched the orbit of a commercial"
                   " radar satellite registered in the United States, then flew"
                   " within a few kilometres of it for about two days.",
        "mover": 68762, "target": 59103,
        "satellites": {
            68762: ("COSMOS 2612", "CIS", "2026-083H"),
            59103: ("ICEYE-X36", "US", "2024-043F"),
            68754: ("COSMOS 2609", "CIS", "2026-083B"),
            68758: ("COSMOS 2610", "CIS", "2026-083F"),
            68759: ("COSMOS 2611", "CIS", "2026-083G"),
            68763: ("COSMOS 2613", "CIS", "2026-083J"),
            68764: ("COSMOS 2614", "CIS", "2026-083K"),
        },
        "close_up": ("2026-10-11", "2026-10-22"),
        "data": [
            {"norad_ids": [59103, 68762], "from": "2026-04-16", "to": "2026-12-17"},
            {"norad_ids": [68754, 68758, 68759, 68763, 68764],
             "from": "2026-04-28", "to": "2026-06-05"},
        ],
        "consent": "ICEYE had not agreed to the visit, and Russia has not explained it.",
        "reports": [
            {"at": "2026-10-18", "text": "An independent analysis of the same public"
             " data puts the closest pass at 06:33 UTC, under 0.8 km.",
             "source": "Buitrago, arXiv 2611.29531",
             "url": "https://arxiv.org/abs/2611.29531"},
            {"at": "2026-10-19", "text": "CNN: the satellite closed to less than 5 km"
             " by early October 16, according to the tracking company LeoLabs.",
             "source": "CNN",
             "url": "https://www.cnn.com/2026/10/19/science/russian-satellite-iceye-x36-approach"},
            {"at": "2026-10-19", "text": "KeepTrack rebuilt every burn from the public"
             " catalog, back to the plane changes in May.",
             "source": "KeepTrack",
             "url": "https://keeptrack.space/deep-dive/cosmos-2612-iceye-x36-rendezvous"},
        ],
    },
    "victus-haze": {
        "title": "Victus Haze: Puma and Jackal-004",
        "summary": "A U.S. Space Force exercise in which two American companies'"
                   " satellites chased each other. It was announced; Kessler's rule"
                   " finds it from the orbit data alone.",
        "mover": 69646, "target": 69012,
        "satellites": {
            69646: ("VICTUS HAZE PUMA", "US", "2026-142A"),
            69012: ("JACKAL-004", "US", "2026-100AJ"),
        },
        "close_up": ("2026-07-20", "2026-08-05"),
        "data": [{"norad_ids": [69012, 69646], "from": "2026-05-01", "to": "2026-12-17"}],
        "consent": "Both companies and the Space Force planned it together.",
        "reports": [
            {"at": "2026-07-29", "text": "Via Satellite: True Anomaly describes the"
             " pursuit flown for the Victus Haze mission.",
             "source": "Via Satellite",
             "url": "https://www.satellitetoday.com/government-military/2026/07/29/"
                    "true-anomaly-details-space-pursuit-in-victus-haze-mission/"},
            {"at": "2026-07-29", "text": "True Anomaly's account of the first"
             " completed mission.", "source": "True Anomaly",
             "url": "https://www.trueanomaly.space/newsroom/first-victus-haze-mission-complete"},
        ],
    },
}


def elsets_path(slug: str) -> Path:
    return CASE_DIR / f"{slug}.json"


def _sat(case: dict, norad: int) -> dict:
    name, owner, intl = case["satellites"][norad]
    return {"id": norad, "norad_id": norad, "name": name, "owner": owner,
            "intl_designator": intl}


def _day(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def load_elsets(slug: str) -> dict[int, list[dict]]:
    """{norad: [{published, epoch, t, line1, line2}]}, sorted by epoch."""
    out = {}
    for norad, sets in json.loads(elsets_path(slug).read_text()).items():
        recs = []
        for published, l1, l2 in sets:
            e = tle_epoch(l1)
            recs.append({"published": published, "epoch": e.strftime(ISO_FMT),
                         "t": e.timestamp(), "line1": l1, "line2": l2})
        out[int(norad)] = sorted(recs, key=lambda r: r["t"])
    return out


def alerts(slug: str) -> list[dict]:
    """The live rule, fed this case's element sets in the order they came out.
    Each alert carries `known_at`, when its orbit data was published."""
    case = CASES[slug]
    elsets = load_elsets(slug)
    rows = sorted(({"satellite_id": n, "ingested_at": r["published"], **r}
                   for n, recs in elsets.items() for r in recs),
                  key=lambda r: (r["ingested_at"], r["satellite_id"], r["t"]))
    names = {n: _sat(case, n) for n in elsets}
    out, seen = [], set()
    for known_at, _, (found,) in approach.replay_rows(rows, names):
        for a in found:
            key = (a["mover"]["norad_id"], a["target"]["norad_id"], a["kind"])
            if key not in seen:             # as record() does: first one counts
                seen.add(key)
                out.append({**a, "known_at": known_at})
    return out


def _burns(recs: list[dict]) -> list[dict]:
    """The mover's large orbit changes, runs of the same burn joined."""
    out = []
    for p, q in zip(recs, recs[1:]):
        e0 = np.array(approach.elements(p["line1"], p["line2"], p["t"]))
        e1 = np.array(approach.elements(q["line1"], q["line2"], q["t"]))
        da, di = e1[approach.A] - e0[approach.A], e1[approach.INC] - e0[approach.INC]
        if abs(da) < BIG_BURN_KM and abs(di) < BIG_BURN_DEG:
            continue
        out.append({"at": q["epoch"], "known_at": q["published"],
                    "delta_sma_km": round(float(da), 2),
                    "delta_inc_deg": round(float(di), 3),
                    "dv_ms": round(approach.burn_dv_ms(e0, e1), 1)})
    return out


def _gaps(mover: list[dict], target: list[dict]) -> list[list]:
    """[[iso, plane deg, height km, along km], ...], one per mover element set."""
    els = np.array([approach.elements(r["line1"], r["line2"], r["t"]) for r in target])
    out = []
    for r in mover:
        me = np.array(approach.elements(r["line1"], r["line2"], r["t"]))
        k = int(np.argmin(np.abs(els[:, approach.T] - r["t"])))
        if abs(els[k, approach.T] - r["t"]) > approach.MAX_ELEMENT_AGE_DAYS * approach.DAY_S:
            continue
        g = approach.geometry(me, approach.advance(els[k], r["t"]))[0]
        out.append([r["epoch"], round(float(g[0]), 4), round(float(g[1]), 2),
                    round(float(g[2]), 1)])
    return out


def _by_day(points: list[list]) -> list[list]:
    """[[day, nearest km, farthest km], ...]."""
    days: dict[str, list[float]] = {}
    for at, km in points:
        days.setdefault(at[:10], []).append(km)
    return [[d, round(min(v), 1), round(max(v), 1)] for d, v in days.items()]


@functools.lru_cache(maxsize=8)
def replay_case(slug: str) -> dict:
    """Everything the case page shows, computed from the archived orbit data."""
    case = CASES[slug]
    elsets = load_elsets(slug)
    mover, target = elsets[case["mover"]], elsets[case["target"]]
    start = datetime.fromtimestamp(max(mover[0]["t"], target[0]["t"]), timezone.utc)
    end = datetime.fromtimestamp(min(mover[-1]["t"], target[-1]["t"]), timezone.utc)
    start = start.replace(microsecond=0)
    history = approach.distance_history(mover, target, start, end, step_min=30.0)
    lo, hi = (_day(d) for d in case["close_up"])
    close_up = approach.distance_history(mover, target, lo, hi,
                                         step_min=CLOSE_UP_STEP_MIN)
    closest_at, closest_km = min(close_up, key=lambda p: p[1])
    found = alerts(slug)
    own = [a for a in found if a["mover"]["norad_id"] in (case["mover"], case["target"])]
    first = min((a["known_at"] for a in own), default=None)
    beside = min((a["known_at"] for a in own if a["kind"] == "alongside"), default=None)

    def lead_days(at):
        if at is None:
            return None
        gap = anomaly._parse_iso_utc(closest_at) - anomaly._parse_iso_utc(at)
        return round(gap / timedelta(days=1), 1)

    return {
        "slug": slug, "title": case["title"], "summary": case["summary"],
        "consent": case["consent"], "reports": case["reports"],
        "mover": _sat(case, case["mover"]), "target": _sat(case, case["target"]),
        "period": [start.strftime(ISO_FMT), end.strftime(ISO_FMT)],
        "alerts": found,
        "burns": _burns(mover),
        "gaps": _gaps(mover, target),
        "distance_by_day": _by_day(history),
        "close_up": close_up,
        "closest": {"km": round(closest_km, 2), "at": closest_at,
                    "note": "Public orbit data is good to about a kilometre, so a"
                            " distance under 1 km means \"under a kilometre\"."},
        "lead": {"first_alert_at": first, "first_days": lead_days(first),
                 "alongside_at": beside, "alongside_days": lead_days(beside)},
        "element_sets": {str(n): len(v) for n, v in elsets.items()},
        "source": "Space-Track.org gp_history (18th Space Defense Squadron)",
    }


def list_cases() -> list[dict]:
    return [{"slug": s, "title": c["title"], "summary": c["summary"]}
            for s, c in CASES.items() if elsets_path(s).exists()]
