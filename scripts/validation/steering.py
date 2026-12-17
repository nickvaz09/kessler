"""How often does Kessler think a dead object can steer?

"Can steer" comes from orbit changes the satellite made itself
(models/anomaly.steering). Debris, rocket stages and dead satellites can't
steer, so every one of them the rule picks is a mistake. Only orbits the rule
applies to are counted.

    .venv/bin/python scripts/validation/steering.py
"""
from common import read_only, save, share

from backend.app.models import anomaly

WORKING, DEAD = "+PBSX", "-"    # CelesTrak status codes; "D" has reentered


def group(row) -> str | None:
    if row["object_type"] in ("DEBRIS", "ROCKET BODY"):
        return "debris and rocket stages"
    if row["object_type"] != "PAYLOAD" or not row["ops_status"]:
        return None
    return ("working satellites" if row["ops_status"] in WORKING
            else "dead satellites" if row["ops_status"] == DEAD else None)


def main() -> None:
    conn = read_only()
    steer = anomaly.steering(conn)
    out: dict[str, dict] = {}
    for r in conn.execute(
            "SELECT s.id, s.object_type, s.ops_status, t.line1, t.line2 FROM satellites s"
            " JOIN tle_history t ON t.id = (SELECT x.id FROM tle_history x"
            "   WHERE x.satellite_id = s.id ORDER BY x.epoch DESC, x.id DESC LIMIT 1)"):
        g = group(r)
        if g is None or not anomaly.steering_applies(r["line1"], r["line2"]):
            continue
        c = out.setdefault(g, {"objects": 0, "seen_to_steer": 0})
        c["objects"] += 1
        c["seen_to_steer"] += r["id"] in steer
    for c in out.values():
        c["percent"] = share(c["seen_to_steer"], c["objects"])
    first, last = conn.execute(
        "SELECT MIN(ingested_at), MAX(ingested_at) FROM tle_history").fetchone()
    save("steering", {"from": first, "to": last, "groups": out})


if __name__ == "__main__":
    main()
