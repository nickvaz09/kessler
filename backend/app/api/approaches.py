"""Approach watch endpoints (models/approach.py).

GET /approaches               open alerts first, then recent ones, plus the rule
GET /approaches/cases         archived real cases
GET /approaches/cases/{slug}  one case, replayed by the live rule
GET /approaches/{id}          one alert: distance over time and both satellites' burns
"""
import json
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Path, Query

from backend.app import config, db
from backend.app.api import conjunctions as conjunctions_api
from backend.app.models import anomaly, approach
from backend.app.scenarios import approaches as cases

router = APIRouter()

HISTORY_POINTS = 5000           # positions behind one distance chart
BIN_HOURS = ((3, 1.5), (12, 3.0), (30, 6.0), (90, 12.0))    # (chart days, step)

_SQL = """
SELECT a.*,
       m.norad_id AS m_norad, m.name AS m_name, m.object_type AS m_type,
       m.ops_status AS m_status, m.owner AS m_owner, m.steers_at AS m_steers,
       t.norad_id AS t_norad, t.name AS t_name, t.object_type AS t_type,
       t.ops_status AS t_status, t.owner AS t_owner, t.steers_at AS t_steers
  FROM approaches a
  JOIN satellites m ON m.id = a.mover_id
  JOIN satellites t ON t.id = a.target_id
"""


def rule() -> dict:
    """The alert limits, for the pages and the assistant to quote."""
    return {
        "plane_deg": config.APPROACH_PLANE_DEG,
        "height_km": config.APPROACH_HEIGHT_KM,
        "along_km": config.APPROACH_ALONG_KM,
        "turn_deg": config.APPROACH_TURN_DEG,
        "turn_height_km": config.APPROACH_TURN_HEIGHT_KM,
    }


def _side(row, p: str) -> dict:
    return {"norad_id": row[f"{p}_norad"], "name": row[f"{p}_name"],
            "object_type": row[f"{p}_type"],
            **conjunctions_api.object_status(row[f"{p}_type"], row[f"{p}_status"],
                                             row[f"{p}_owner"], row[f"{p}_steers"])}


def _item(row) -> dict:
    mover, target = _side(row, "m"), _side(row, "t")
    return {
        "id": row["id"], "kind": row["kind"], "status": row["status"],
        "origin": row["origin"], "expected": bool(row["expected"]),
        "mover": mover, "target": target,
        "same_owner": bool(mover["owner"]) and mover["owner"] == target["owner"],
        "maneuver_at": row["maneuver_at"], "detected_at": row["detected_at"],
        "delta_sma_km": row["delta_sma_km"], "delta_inc_deg": row["delta_inc_deg"],
        "dv_ms": row["dv_ms"],
        "before": json.loads(row["before_json"]), "after": json.loads(row["after_json"]),
        "latest": json.loads(row["latest_json"]) if row["latest_json"] else None,
        "closest_km": row["closest_km"], "closest_at": row["closest_at"],
        "last_checked_at": row["last_checked_at"],
    }


def query(conn, where: str = "", params=()) -> list[dict]:
    """Approach items; open ones first, then newest."""
    return [_item(r) for r in conn.execute(
        _SQL + (f" WHERE {where}" if where else "")
        + " ORDER BY CASE WHEN a.status = 'active' THEN 0 ELSE 1 END,"
          " a.expected, a.maneuver_at DESC, a.id DESC", params)]


def open_count(conn) -> int:
    """Open alerts worth a person's attention (station visits don't count)."""
    return conn.execute("SELECT COUNT(*) FROM approaches"
                        " WHERE status = 'active' AND expected = 0").fetchone()[0]


@router.get("/approaches")
def list_approaches(limit: int = Query(50, ge=1, le=200), conn=Depends(db.get_db)):
    items = query(conn)
    since = (datetime.now(timezone.utc) - timedelta(days=7)).strftime(approach.ISO_FMT)
    burns = conn.execute(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT satellite_id) AS s FROM maneuvers"
        " WHERE to_epoch >= ?", (since,)).fetchone()
    return {
        "open": sum(1 for i in items if i["status"] == "active" and not i["expected"]),
        "count": len(items), "items": items[:limit], "rule": rule(),
        "checked_7d": {"orbit_changes": burns["n"], "satellites": burns["s"]},
        "cases": cases.list_cases(),
    }


@router.get("/approaches/cases")
def list_cases():
    return {"cases": cases.list_cases()}


@router.get("/approaches/cases/{slug}")
def get_case(slug: str):
    if slug not in cases.CASES or not cases.elsets_path(slug).exists():
        raise HTTPException(status_code=404, detail=f"No archived case '{slug}'")
    return {**cases.replay_case(slug), "rule": rule()}


@router.get("/approaches/{approach_id}")
def get_approach(approach_id: int = Path(ge=0, le=conjunctions_api.INT64_MAX),
                 conn=Depends(db.get_db)):
    found = query(conn, "a.id = ?", (approach_id,))
    if not found:
        raise HTTPException(status_code=404, detail=f"Approach {approach_id} not found")
    item = found[0]
    row = conn.execute("SELECT mover_id, target_id FROM approaches WHERE id = ?",
                       (approach_id,)).fetchone()
    now = datetime.now(timezone.utc).replace(microsecond=0)
    began = anomaly._parse_iso_utc(item["maneuver_at"])
    start = began - timedelta(days=5)
    days = (now - start) / timedelta(days=1)
    item["bin_hours"] = next((h for d, h in BIN_HOURS if days <= d), 24.0)
    item["distance"] = approach.in_bins(approach.distance_history(
        approach._window_tles(conn, row["mover_id"], start, now),
        approach._window_tles(conn, row["target_id"], start, now),
        start, now, step_min=max(10.0, days * 1440.0 / HISTORY_POINTS)), item["bin_hours"])
    item["burns"] = [
        {"satellite": who, "at": r["to_epoch"], "kind": r["kind"],
         "delta_sma_km": r["delta_sma_km"], "delta_inc_deg": r["delta_inc_deg"]}
        for who, sid in (("mover", row["mover_id"]), ("target", row["target_id"]))
        for r in conn.execute(
            "SELECT to_epoch, kind, delta_sma_km, delta_inc_deg FROM maneuvers"
            " WHERE satellite_id = ? AND to_epoch >= ? ORDER BY to_epoch",
            (sid, start.strftime(approach.ISO_FMT)))]
    item["also"] = [i for i in query(
        conn, "a.id <> ? AND a.mover_id IN (?, ?) AND a.target_id IN (?, ?)",
        (approach_id, row["mover_id"], row["target_id"],
         row["mover_id"], row["target_id"]))]
    item["rule"] = rule()
    return item
