"""GET /validation - how accurate each part of Kessler was when it was tested.

Serves reports/validation/<name>.json, written by scripts/validation/<name>.py:

    ai_logs            audit of the AI watch logs, and planted errors
    approaches         the approach rule on all stored history, on known
                       space-station arrivals, and on the archived cases
    official_warnings  Kessler's screening next to official U.S. warnings
    socrates           Kessler's screening next to STK's, on the same orbits
    steering           dead objects mistaken for ones that can steer

Each report says when it was measured. A missing or unreadable one is left out.
"""
import json

from fastapi import APIRouter

from backend.app import config

router = APIRouter()

NAMES = ("ai_logs", "approaches", "official_warnings", "socrates", "steering")


def reports() -> dict[str, dict]:
    out = {}
    for name in NAMES:
        try:
            report = json.loads((config.VALIDATION_DIR / f"{name}.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(report, dict):
            out[name] = report
    return out


@router.get("/validation")
def get_validation():
    return {"reports": reports()}
