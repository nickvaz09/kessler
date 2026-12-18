"""Watch Mode endpoints.

GET  /watchlog      - newest-first SI change-of-watch entries, plus `total` and
                      `can_write` (false when the server has no key to write a
                      new one). `before=<id>` continues from an older entry.
POST /watchlog/run  - run one watch pass NOW (the START SHIFT demo path).
                      COSTS REAL API TOKENS; 503 with detail when no key.
"""
import json
import re
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app import config, db
from backend.app.api import assistant as assistant_api
from backend.app.api import conjunctions as conjunctions_api
from backend.app.assistant import service

router = APIRouter()

RUN_FAIL_DETAIL = (
    "Watch pass unavailable: no Anthropic API key (set ANTHROPIC_API_KEY or "
    "`ant auth login` and restart) or the Claude call failed — see server "
    "logs."
)

# run-now throttle: the SHIFT BRIEF flow only POSTs when the log is EMPTY,
# so a recent entry means this is an anonymous re-run burning real tokens.
WATCH_RUN_MIN_AGE_S = 1800


_EVENT_REF = re.compile(r"#(\d+)")
_CHECK_TOTALS = ("checked", "ok", "wrong", "unchecked", "rounds", "data_until",
                 "audited")


def _quotes_official(entry: dict, official: set[int]) -> bool:
    """Does this log name an event that came from an official warning? The
    checker's record says which events a log names. A log without that record
    can't be cleared, so it counts as one that does."""
    check = entry.get("check")
    if not isinstance(check, dict):
        return True
    ids = set()
    for claim in (check.get("claims") or []) + (check.get("spoken_claims") or []):
        text, fact = str(claim.get("text") or ""), str(claim.get("fact") or "")
        if claim.get("kind") == "event":
            ids.update(int(d) for d in re.findall(r"\d+", text.replace(",", "")))
        ids.update(int(d) for d in _EVENT_REF.findall(text + " " + fact))
    for text in (entry.get("summary_md"), entry.get("spoken")):
        ids.update(int(d) for d in _EVENT_REF.findall(str(text or "")))
    return bool(ids & official)


def _entry_out(row_or_entry, official: set[int] | None = None) -> dict:
    """Entry shape + `check` (assistant/factcheck.py: which statements were
    verified against the database; null on entries from before the checker)
    + spoken_sig so the drawer can play it via /assistant/tts (synthesis is
    restricted to server-signed text).

    In the public view (`official` is the set of events to keep out of sight)
    a log that names one of them keeps its date and the totals of its check,
    and loses its words: `withheld` is true and both texts are empty."""
    e = dict(row_or_entry)
    meta = e.pop("meta_json", None)
    try:
        e["check"] = (json.loads(meta) if meta else {}).get("check")
    except (TypeError, ValueError):
        e["check"] = None
    if official is not None and _quotes_official(e, official):
        e["withheld"] = True
        e["summary_md"] = e["spoken"] = ""
        if isinstance(e["check"], dict):
            e["check"] = {**{k: e["check"][k] for k in _CHECK_TOTALS if k in e["check"]},
                          "claims": [], "spoken_claims": [], "corrected": []}
    e["spoken_sig"] = assistant_api.tts_sign(e.get("spoken") or "")
    return e


def _official(conn) -> set[int] | None:
    """The events the public view keeps out of the logs; None when it is off."""
    return conjunctions_api.official_ids(conn) if config.public_view() else None


@router.get("/watchlog")
def get_watchlog(limit: int = Query(10), before: int | None = Query(None),
                 conn=Depends(db.get_db)):
    limit = max(1, min(50, limit))  # contract: default 10, cap 50
    rows = conn.execute(
        "SELECT id, created_at, model, summary_md, spoken, meta_json FROM watchlog"
        + (" WHERE id < ?" if before is not None else "")
        + " ORDER BY created_at DESC, id DESC LIMIT ?",
        (limit,) if before is None else (before, limit),
    ).fetchall()
    official = _official(conn)
    return {"entries": [_entry_out(row, official) for row in rows],
            "total": conn.execute("SELECT COUNT(*) FROM watchlog").fetchone()[0],
            "can_write": service.has_key()}


@router.post("/watchlog/run")
def run_watchlog(conn=Depends(db.get_db)):
    """Run one watch pass immediately and return the new entry.

    COSTS REAL API TOKENS: one Claude agentic tool loop (up to 6 rounds,
    effort 'low' unless KESSLER_SI_EFFORT overrides) per call. Dev/demo
    trigger only - scheduled entries come from the KESSLER_WATCH_MODE=1
    hook after each auto-refresh.
    """
    row = conn.execute(
        "SELECT created_at FROM watchlog ORDER BY created_at DESC, id DESC"
        " LIMIT 1").fetchone()
    if row is not None:
        try:
            age = (datetime.now(timezone.utc) - datetime.strptime(
                row["created_at"], "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=timezone.utc)).total_seconds()
        except ValueError:
            age = None
        if age is not None and age < WATCH_RUN_MIN_AGE_S:
            raise HTTPException(
                status_code=429,
                detail=f"Latest watch entry is {int(age // 60)} minutes old — "
                       "reuse it (a pass costs real model tokens).",
            )
    entry = service.watch_pass(conn)
    if entry is None:
        # watch_pass never raises - no key and API failures both surface
        # here as the keyless 503 degrade (detail rendered by the drawer).
        raise HTTPException(status_code=503, detail=RUN_FAIL_DETAIL)
    return _entry_out(entry, _official(conn))
