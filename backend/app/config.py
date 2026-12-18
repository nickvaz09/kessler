"""Central configuration. Paths, data sources, screening and risk parameters.

Values here are the single source of truth - modules must import from config,
never hardcode thresholds or URLs.
"""
import os
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
# KESSLER_DB_PATH points the app at another SQLite file (a copy to test on)
DB_PATH = Path(os.environ.get("KESSLER_DB_PATH") or DATA_DIR / "kessler.db")
MODEL_DIR = DATA_DIR / "models"
KELVINS_DIR = DATA_DIR / "kelvins"
FRONTEND_DIR = ROOT / "frontend"
VALIDATION_DIR = ROOT / "reports" / "validation"    # scripts/validation writes it

# --- CelesTrak ---------------------------------------------------------------
CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
# Groups ingested into the catalog. Primaries are the operator-relevant objects
# we screen conjunctions for; every catalog object is a screening secondary.
PRIMARY_GROUPS = ["stations", "cubesat"]
CATALOG_GROUPS = [
    "active",          # every operational payload (~11.5k, incl. Starlink).
                       # CelesTrak 403s this group for scripted clients as of
                       # 2026-08; fetch_catalog skips it and the Space-Track
                       # full catalog (KESSLER_FULL_CATALOG=1) covers actives.
    "stations",
    "cubesat",
    "cosmos-2251-debris",
    "iridium-33-debris",
    "fengyun-1c-debris",
    # 'last-30-days' removed 2026-08: CelesTrak dropped the group (hard 404)
]
HTTP_TIMEOUT_S = 60.0
# CelesTrak blocks addresses that keep asking for data it refuses or that
# hasn't changed, so Kessler asks rarely: a short connect timeout, one failure
# ends the cycle's CelesTrak calls, and the next try waits CELESTRAK_BACKOFF_H.
# With the Space-Track full catalog on, only the membership lists of
# PRIMARY_GROUPS are needed, once every CELESTRAK_GROUP_MAX_AGE_H.
CELESTRAK_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
CELESTRAK_BACKOFF_H = 6.0
CELESTRAK_GROUP_MAX_AGE_H = 12.0
CELESTRAK_UPDATE_H = 2.0      # without Space-Track: how often its data changes
# Space-Track allows one full-catalog download an hour per account. The time of
# the last one is kept in the database, so a second server, a script or a run of
# manual refreshes can't go over it: they screen the orbit data already stored.
SPACETRACK_CATALOG_MIN_AGE_H = 1.0

# --- Watch list --------------------------------------------------------------
# Beyond PRIMARY_GROUPS, Kessler screens every working satellite of these
# owners (SATCAT codes), except the series below: mega-constellations and
# military satellites, which have their own collision-avoidance teams.
# KESSLER_WATCHLIST=0 turns the list off (small servers).
WATCHLIST_OWNERS = () if os.environ.get("KESSLER_WATCHLIST") == "0" else ("US",)
WATCHLIST_EXCLUDE = (
    r"STARLINK", r"KUIPER", r"AMAZON", r"LEO-", r"USA ", r".*\(USA \d+\)",
    r"SDA", r"PRAETORIAN", r"HBTSS", r"OPS ",
)

# --- Conjunction screening ---------------------------------------------------
SCREENING_WINDOW_HOURS = 72        # look-ahead window from "now"
SCREENING_COARSE_STEP_S = 60.0     # coarse propagation step
SCREENING_THRESHOLD_KM = 15.0      # report close approaches under this range
# The wider watch list reports closer passes only. With the position errors
# assumed below, a pass needs to come under 0.6 km to turn critical, and public
# data a day ahead is good to about a kilometer.
WATCHLIST_THRESHOLD_KM = 2.0
# Screening splits across processes. Objects whose heights never come this
# close (on top of the reporting distance) are skipped [km].
SCREENING_WORKERS = max(1, int(os.environ.get("KESSLER_SCREEN_WORKERS")
                               or min(8, (os.cpu_count() or 2) - 1)))
SCREENING_HEIGHT_MARGIN_KM = 25.0
SCREENING_MAX_LEO_ALT_KM = 3000.0  # skip non-LEO secondaries (apogee above this)
SCREENING_MAX_TLE_AGE_DAYS = 14.0  # older orbit data can't place an object
# Pairs closing slower than this are co-moving, not conjuncting: docked station
# modules, ejecta riding the same TLE state, formation flyers. Real screening
# excludes them - a hazard needs an actual encounter velocity.
SCREENING_MIN_REL_VEL_MS = 10.0
# how long one copy of the active events may be shared between requests, as long
# as no refresh writes in between (api/conjunctions.active_summaries); 0 = never
ACTIVE_CACHE_S = float(os.environ.get("KESSLER_ACTIVE_CACHE_S") or 300)

# --- Collision probability / covariance assumptions --------------------------
# TLE-derived states carry no covariance. We assume a TLE-class positional
# uncertainty that grows with propagation age; documented in models/pc.py.
HARD_BODY_RADIUS_M = 10.0
SIGMA_BASE_M = 300.0        # 1-sigma cross-track/radial position error at epoch
SIGMA_GROWTH_M_PER_DAY = 400.0  # linear growth of 1-sigma with propagation age

# --- Approach watch ----------------------------------------------------------
# models/approach.py. A satellite is "alongside" another when all three hold:
# their orbital planes are this close, their heights are this close, and they
# are this near each other along the orbit. reports/validation/approaches.json
# shows how often the rule fires at these limits and at looser ones.
APPROACH_PLANE_DEG = 0.2
APPROACH_HEIGHT_KM = 2.0
APPROACH_ALONG_KM = 1000.0
# The earlier alert: one burn turned the plane at least this much and ended in
# another satellite's plane, at nearly its height.
APPROACH_TURN_DEG = 0.1
APPROACH_TURN_HEIGHT_KM = 5.0
# An approach stays open until the pair drifts past these (wider than the
# limits above, so one noisy element set can't close and reopen it).
APPROACH_END_PLANE_DEG = 1.0
APPROACH_END_HEIGHT_KM = 10.0
APPROACH_END_ALONG_KM = 3000.0

# --- Risk levels -------------------------------------------------------------
# Operational thresholds (NASA CARA-style): Pc >= 1e-4 is maneuver-consideration
# territory; 1e-6..1e-4 warrants monitoring.
PC_CRITICAL = 1e-4
PC_ELEVATED = 1e-6

RISK_MODEL_FILE = MODEL_DIR / "risk_model.json"
RISK_MODEL_META_FILE = MODEL_DIR / "risk_model.meta.json"
HEURISTIC_MODEL_VERSION = "heuristic-0.1"

# --- Automation switches -----------------------------------------------------
# Read from the environment AT CALL TIME (not import time) so the scheduler
# and the pipeline honor the environment of the process they actually run in - 
# tests set/unset these per case via monkeypatch.


def refresh_interval_h() -> float | None:
    """KESSLER_REFRESH_INTERVAL_H as float hours; None = auto-refresh off.

    Unset, empty, non-numeric or <= 0 all read as "off" - a malformed value
    must never crash app startup.
    """
    raw = os.environ.get("KESSLER_REFRESH_INTERVAL_H", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0.0 else None


def full_catalog_enabled() -> bool:
    """KESSLER_FULL_CATALOG truthiness ('1'/'true'/'yes'/'on', case-insens)."""
    raw = os.environ.get("KESSLER_FULL_CATALOG", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def spacetrack_cdms_enabled() -> bool:
    """KESSLER_SPACETRACK_CDMS: pull Space-Track's public CDMs when credentials
    are set (default) or skip them ('0'/'false'/'no'/'off'). A public server
    keeps the catalog, which Space-Track lets you share with a citation, but
    not the CDMs, which it doesn't."""
    raw = os.environ.get("KESSLER_SPACETRACK_CDMS", "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def public_view() -> bool:
    """KESSLER_PUBLIC_VIEW truthiness ('1'/'true'/'yes'/'on', case-insens): the
    view for a screen other people can see - a public server, a recording, a
    talk. Events that come from Space-Track's conjunction messages still count
    in every total, but they are never listed or described, because those
    messages may not be passed on. Read per call, never cached at import."""
    raw = os.environ.get("KESSLER_PUBLIC_VIEW", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def spaceweather_enabled() -> bool:
    """KESSLER_SPACEWEATHER: live NOAA space-weather fetches on (default) or
    off ('0'/'false'/'no'/'off'). Off, every space-weather surface degrades
    to "unavailable" exactly as during a NOAA outage - the test suite runs
    this way so it never touches the network."""
    raw = os.environ.get("KESSLER_SPACEWEATHER", "").strip().lower()
    return raw not in ("0", "false", "no", "off")
