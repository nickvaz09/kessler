#!/usr/bin/env python3
"""Build the archived approach cases (backend/app/scenarios/approaches/*.json).

Each case is the full public orbit history of a few satellites, with the time
Space-Track published every element set, so the approach rule can be replayed on
exactly what was known when. Needs a Space-Track account (SPACETRACK_IDENTITY /
SPACETRACK_PASSWORD); --raw rebuilds from gp_history rows saved earlier.

    python scripts/fetch_approach_cases.py [--only cosmos-2612] [--raw rows.json ...]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.ingestion import spacetrack  # noqa: E402
from backend.app.scenarios import approaches, archive  # noqa: E402


def rows_for(case: dict, raw: list[dict] | None) -> list[dict]:
    if raw is not None:
        return raw
    out = []
    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        spacetrack.login(client)
        for part in case["data"]:
            resp = client.get(archive.history_url(
                part["norad_ids"], _day(part["from"]), _day(part["to"])))
            resp.raise_for_status()
            out += resp.json()
    return out


def _day(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def build(case: dict, rows: list[dict]) -> dict:
    """{norad: [[published, line1, line2], ...]}, oldest first."""
    end = max(_day(p["to"]) for p in case["data"])
    by_norad = archive.parse_history_rows(rows, before=end)
    elsets = {}
    for part in case["data"]:
        lo, hi = part["from"], part["to"]
        for norad in part["norad_ids"]:
            elsets[str(norad)] = [
                [e.get("published") or e["epoch"], e["line1"], e["line2"]]
                for e in by_norad.get(norad, []) if lo <= e["epoch"][:10] <= hi]
    return elsets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="one case slug")
    ap.add_argument("--raw", nargs="*", help="saved gp_history JSON files")
    args = ap.parse_args()
    raw = None
    if args.raw:
        raw = [r for f in args.raw for r in json.loads(Path(f).read_text())]
    for slug, case in approaches.CASES.items():
        if args.only and slug != args.only:
            continue
        elsets = build(case, rows_for(case, raw))
        path = approaches.elsets_path(slug)
        # one element set per line: readable, and small in a diff
        body = ",\n".join(
            f' "{n}": [\n' + ",\n".join("  " + json.dumps(e) for e in sets) + "\n ]"
            for n, sets in elsets.items())
        path.write_text("{\n" + body + "\n}\n")
        print(slug, {n: len(v) for n, v in elsets.items()}, f"{path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
