"""Shared by the accuracy checks in this folder.

Each script measures one part of Kessler against something independent of it and
writes the totals to reports/validation/<name>.json. The app serves those files
(GET /validation) and shows them on the Watch page. Only totals are written:
Space-Track's collision warnings may not be republished.

    .venv/bin/python scripts/validation/si_logs.py
    .venv/bin/python scripts/validation/approaches.py
    .venv/bin/python scripts/validation/official_warnings.py
    .venv/bin/python scripts/validation/socrates.py socrates.csv
    .venv/bin/python scripts/validation/steering.py

They read the database at KESSLER_DB_PATH (default data/kessler.db) without
changing it. Only `si_logs.py --store` writes, and only to the logs it audited.
"""
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app import config  # noqa: E402

OUT = ROOT / "reports" / "validation"


def read_only() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True, timeout=60)
    conn.row_factory = sqlite3.Row
    return conn


def share(n: int, of: int) -> float | None:
    """Percent, two decimals."""
    return round(100.0 * n / of, 2) if of else None


def save(name: str, result: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path = OUT / f"{name}.json"
    path.write_text(json.dumps({"measured_at": now, **result}, indent=1,
                               ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"saved {path.relative_to(ROOT)}")
