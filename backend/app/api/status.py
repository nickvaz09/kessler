"""GET /status - headline metrics for the dashboard stat strip."""
import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from backend.app import config, db, snapshot
from backend.app.api import approaches as approaches_api
from backend.app.api import conjunctions as conjunctions_api

router = APIRouter()


STALE_AFTER_H = 6.0     # older orbit data than this and "all clear" means nothing


def _model_version(conn) -> str:
    """Version of the latest prediction; else model artifact meta; else heuristic."""
    row = conn.execute(
        "SELECT model_version FROM risk_predictions"
        " WHERE id = (SELECT MAX(id) FROM risk_predictions)").fetchone()
    if row is not None:
        return row[0]
    try:
        if config.RISK_MODEL_META_FILE.exists():
            meta = json.loads(config.RISK_MODEL_META_FILE.read_text())
            return meta.get("version", config.HEURISTIC_MODEL_VERSION)
    except Exception:
        pass
    return config.HEURISTIC_MODEL_VERSION


_tables = {"key": None, "facts": (None, False)}


def _table_facts(conn) -> tuple[str | None, bool]:
    """(time of the last download, any demo messages?). Each reads a whole
    table, so both are kept until a row is added."""
    key = (str(config.DB_PATH), *(
        conn.execute(f"SELECT MAX(id) FROM {table}").fetchone()[0]
        for table in ("tle_history", "cdm_messages")))
    if _tables["key"] != key or not config.ACTIVE_CACHE_S:
        _tables.update(key=key, facts=(
            conn.execute("SELECT MAX(ingested_at) FROM tle_history").fetchone()[0],
            bool(conn.execute("SELECT EXISTS(SELECT 1 FROM cdm_messages"
                              " WHERE source = 'demo')").fetchone()[0])))
    return _tables["facts"]


def _data_age_h(last_ingest_at: str | None) -> float | None:
    if not last_ingest_at:
        return None
    then = datetime.strptime(last_ingest_at, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc)
    return round((datetime.now(timezone.utc) - then).total_seconds() / 3600.0, 1)


def _space_weather(conn, active_items) -> dict | None:
    """app.spaceweather.summary() plus what it does to the active close
    approaches (widened / flagged counts, conjunctions_api.active_storm_items
    - cached per NOAA refresh); null when there is no live data."""
    try:
        from backend.app import spaceweather as sw
        out = sw.summary()
        ctx = sw.storm_context() if out else None
    except Exception:
        return None
    if out is None:
        return None
    if ctx is not None:
        items = conjunctions_api.active_storm_items(conn, ctx, active_items)
        layer = [i.get("space_weather") or {} for i in items]
        out["widened_conjunctions"] = sum(1 for x in layer if x.get("widened"))
        out["flagged_conjunctions"] = sum(1 for x in layer if x.get("flag"))
    return out


@router.get("/status")
def get_status(conn=Depends(db.get_db)):
    catalog_size = conn.execute("SELECT COUNT(*) FROM satellites").fetchone()[0]

    # totals count every event, the official warnings too (see the public view
    # in api/conjunctions.py: counted here, never listed anywhere)
    active_items = conjunctions_api.active_summaries(conn, everything=True)
    levels = [item["risk_level"] for item in active_items]
    critical_who = [item["who"] for item in active_items
                    if item["risk_level"] == "critical"]

    last_ingest_at, has_demo = _table_facts(conn)

    # Most recent refresh_runs row - running or finished; null before any run.
    last_run_id = conn.execute(
        "SELECT MAX(id) FROM refresh_runs").fetchone()[0]

    # surface a failed refresh so an empty board never reads as all-clear
    last_run_error = None
    if last_run_id is not None:
        row = conn.execute(
            "SELECT stats_json FROM refresh_runs WHERE id = ?",
            (last_run_id,)).fetchone()
        try:
            stats = json.loads(row[0]) if row and row[0] else {}
            last_run_error = stats.get("error") if isinstance(stats, dict) else None
        except (TypeError, ValueError):
            pass

    return {
        "catalog_size": catalog_size,
        "active_conjunctions": len(active_items),
        "elevated_count": levels.count("elevated"),
        "critical_count": levels.count("critical"),
        # the critical ones split by whether anyone can do something about them
        "critical_actionable": sum(1 for w in critical_who if w != "nobody"),
        "critical_steerable": critical_who.count("steer"),
        "critical_nobody": critical_who.count("nobody"),
        # how many of the active events come from official warnings, and
        # whether this server lists them (false) or only counts them (true)
        "official_events": sum(1 for item in active_items if item["official"]),
        "public_view": config.public_view(),
        "approaches_open": approaches_api.open_count(conn),
        "satellites_screened": int(db.get_meta(conn, "screened_satellites") or 0) or None,
        "last_ingest_at": last_ingest_at,
        "data_age_h": _data_age_h(last_ingest_at),
        "stale": (_data_age_h(last_ingest_at) or 0.0) > STALE_AFTER_H
        or last_ingest_at is None,
        "model_version": _model_version(conn),
        "window_hours": config.SCREENING_WINDOW_HOURS,
        "has_demo_data": has_demo,
        "auto_refresh_interval_h": config.refresh_interval_h(),
        "last_run_id": last_run_id,
        "last_run_error": last_run_error,
        # offline-snapshot provenance (backend/app/snapshot.py); null unless
        # the data was loaded from a snapshot and no live refresh has since
        # completed. last_ingest_at above keeps the snapshot's true age.
        "snapshot": snapshot.snapshot_status(conn),
        # live space weather (app.spaceweather): storm level, flare, what it
        # does to LEO air density, and the close approaches it widens
        "space_weather": _space_weather(conn, active_items),
    }
