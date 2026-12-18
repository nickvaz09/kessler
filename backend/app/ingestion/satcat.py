"""Who runs each satellite, and does it still work? (CelesTrak's SATCAT)

Orbit data says where an object is. It doesn't say whether anyone can steer it,
and that decides what a close approach means: two dead objects can only be
watched, a working satellite has an operator who can act. CelesTrak's satellite
catalog carries an operational status code and an owner for every object, so
Kessler stores both and every alert, filter and SI log reads them from here.

Status codes (https://celestrak.org/satcat/status.php):
    +  operational          P  partly operational     B  backup or standby
    S  spare                X  extended mission       -  not operational
    D  decayed              ?  unknown                (blank: none on record)

The file changes once a day, so it is fetched at most once every 24 hours.
"""
import csv
import io
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from backend.app import config, db
from backend.app.ingestion import celestrak
from backend.app.ingestion.celestrak import ISO_FMT

SATCAT_URL = "https://celestrak.org/pub/satcat.csv"
MAX_AGE_H = 24.0
META_UPDATED = "satcat_updated_at"

WORKING = ("+", "P", "B", "S", "X")      # someone still operates it
LABELS = {
    "+": "operational", "P": "partly operational", "B": "backup",
    "S": "spare", "X": "extended mission", "-": "not operational",
    "D": "decayed", "?": "unknown",
}

# owner codes of the register in plain names; a new code shows as it is
OWNERS = {
    "US": "United States", "CIS": "Russia", "PRC": "China", "JPN": "Japan",
    "ESA": "ESA", "ISS": "International Space Station", "UK": "United Kingdom",
    "FR": "France", "GER": "Germany", "IT": "Italy", "IND": "India",
    "CA": "Canada", "SKOR": "South Korea", "NKOR": "North Korea",
    "IRAN": "Iran", "ISRA": "Israel", "SPN": "Spain", "FIN": "Finland",
    "ARGN": "Argentina", "AUS": "Australia", "BRAZ": "Brazil", "UAE": "UAE",
    "TURK": "Turkey", "UKR": "Ukraine", "POL": "Poland", "LUXE": "Luxembourg",
    "NETH": "Netherlands", "NOR": "Norway", "SWED": "Sweden", "SING": "Singapore",
    "ROC": "Taiwan", "BEL": "Belgium", "DEN": "Denmark", "SWTZ": "Switzerland",
    "CZCH": "Czechia", "EGYP": "Egypt", "SAUD": "Saudi Arabia", "EUME": "EUMETSAT",
    "GLOB": "Globalstar", "ORB": "Orbcomm", "IRID": "Iridium", "AB": "Arabsat",
    "SES": "SES", "ITSO": "Intelsat", "EUTE": "Eutelsat", "O3B": "O3b",
    "CHBZ": "China and Brazil", "GREC": "Greece", "NZ": "New Zealand",
    "INDO": "Indonesia", "IM": "Inmarsat", "THAI": "Thailand", "POR": "Portugal",
    "MALA": "Malaysia", "RWA": "Rwanda", "PAKI": "Pakistan", "MEX": "Mexico",
    "LTU": "Lithuania", "SAFR": "South Africa", "HUN": "Hungary", "BUL": "Bulgaria",
    "CHLE": "Chile", "ALG": "Algeria", "KAZ": "Kazakhstan", "RP": "Philippines",
    "NATO": "NATO", "SEAL": "Sea Launch", "AC": "AsiaSat", "ABS": "ABS",
    "NIG": "Nigeria", "VTNM": "Vietnam", "MA": "Morocco", "BELA": "Belarus",
    "AZER": "Azerbaijan", "ASRA": "Austria", "VENZ": "Venezuela",
    "SVN": "Slovenia", "SVK": "Slovakia", "STCT": "Singapore and Taiwan",
    "RASC": "Rascom", "PERU": "Peru", "KWT": "Kuwait",
    "FGER": "France and Germany", "ECU": "Ecuador", "ANG": "Angola",
    "USBZ": "United States and Brazil", "URY": "Uruguay",
    "TMMC": "Turkmenistan and Monaco", "SLB": "Solomon Islands",
    "ROM": "Romania", "QAT": "Qatar", "NICO": "New ICO", "MNE": "Montenegro",
    "LAOS": "Laos", "JOR": "Jordan", "IRAQ": "Iraq", "HRV": "Croatia",
    "GRSA": "Greece and Saudi Arabia", "FRIT": "France and Italy",
    "ETH": "Ethiopia", "EST": "Estonia", "DJI": "Djibouti", "COL": "Colombia",
    "BWA": "Botswana", "BOL": "Bolivia", "BHR": "Bahrain", "BGD": "Bangladesh",
    "ARM": "Armenia", "BERM": "Bermuda", "BHUT": "Bhutan", "CRI": "Costa Rica",
    "GHA": "Ghana", "GUAT": "Guatemala", "IRL": "Ireland", "KEN": "Kenya",
    "LKA": "Sri Lanka", "MCO": "Monaco", "MDA": "Moldova", "MMR": "Myanmar",
    "MNG": "Mongolia", "MUS": "Mauritius", "NPL": "Nepal", "PRY": "Paraguay",
    "SDN": "Sudan", "SEN": "Senegal", "TUN": "Tunisia", "VAT": "Vatican City",
    "ZWE": "Zimbabwe",
}


def owner_name(code: str | None) -> str | None:
    """'CIS' -> 'Russia'. Unknown codes come back as they are; TBD is no owner."""
    return None if not code or code == "TBD" else OWNERS.get(code, code)


def is_working(status: str | None) -> bool | None:
    """True / False from a status code; None when there is none on record."""
    if not status or status == "?":
        return None
    return status in WORKING


def parse(text: str) -> list[dict]:
    """SATCAT CSV -> [{norad_id, ops_status, owner, launch_date}]."""
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            norad = int(row["NORAD_CAT_ID"])
        except (KeyError, TypeError, ValueError):
            continue
        out.append({
            "norad_id": norad,
            "ops_status": (row.get("OPS_STATUS_CODE") or "").strip() or None,
            "owner": (row.get("OWNER") or "").strip() or None,
            "launch_date": (row.get("LAUNCH_DATE") or "").strip() or None,
        })
    return out


def store(conn, rows: list[dict], when: str | None = None) -> int:
    """Write status, owner and launch date onto the satellites Kessler tracks."""
    known = {r[0] for r in conn.execute("SELECT norad_id FROM satellites").fetchall()}
    rows = [r for r in rows if r["norad_id"] in known]
    conn.cursor().executemany(
        "UPDATE satellites SET ops_status = ?, owner = ?, launch_date = ?"
        " WHERE norad_id = ?",
        [(r["ops_status"], r["owner"], r["launch_date"], r["norad_id"]) for r in rows])
    db.set_meta(conn, META_UPDATED,
                when or datetime.now(timezone.utc).strftime(ISO_FMT))
    conn.commit()
    return len(rows)


def load_file(conn, path) -> int:
    """Store a SATCAT file already on disk (offline setup)."""
    p = Path(path)
    when = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime(ISO_FMT)
    return store(conn, parse(p.read_text()), when)


def _age_h(conn) -> float | None:
    raw = db.get_meta(conn, META_UPDATED)
    if not raw:
        return None
    then = datetime.strptime(raw, ISO_FMT).replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - then) / timedelta(hours=1)


def download(client: httpx.Client | None = None) -> list[dict]:
    if client is None:
        with httpx.Client(timeout=config.CELESTRAK_TIMEOUT, follow_redirects=True) as c:
            resp = c.get(SATCAT_URL)
    else:
        resp = client.get(SATCAT_URL)
    resp.raise_for_status()
    return parse(resp.text)


def refresh(conn, client: httpx.Client | None = None) -> int:
    """Fetch and store the SATCAT when the stored copy is a day old.
    Returns satellites updated; 0 when it is fresh or CelesTrak is down."""
    age = _age_h(conn)
    if age is not None and age < MAX_AGE_H:
        return 0
    try:
        rows = download(client)
    except httpx.HTTPError as exc:
        celestrak.hold_off(conn, "*", config.CELESTRAK_BACKOFF_H)
        print(f"[satcat] not refreshed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0
    return store(conn, rows) if rows else 0


# --- the watch list ------------------------------------------------------------

def watchlist(conn) -> set[int]:
    """NORAD ids of the working satellites Kessler screens around the clock:
    every operational payload in low orbit whose owner is in
    config.WATCHLIST_OWNERS, minus the mega-constellations and military series
    in config.WATCHLIST_EXCLUDE (they have their own collision-avoidance teams)."""
    if not config.WATCHLIST_OWNERS:
        return set()
    marks = ",".join("?" * len(config.WATCHLIST_OWNERS))
    codes = ",".join("?" * len(WORKING))
    rows = conn.execute(
        "SELECT s.norad_id AS norad_id, s.name AS name, t.line2 AS line2"
        "  FROM satellites s JOIN tle_history t ON t.id = ("
        "       SELECT t2.id FROM tle_history t2 WHERE t2.satellite_id = s.id"
        "        ORDER BY t2.epoch DESC, t2.id DESC LIMIT 1)"
        f" WHERE s.owner IN ({marks}) AND s.ops_status IN ({codes})"
        "   AND s.object_type = 'PAYLOAD'",
        (*config.WATCHLIST_OWNERS, *WORKING)).fetchall()
    skip = re.compile("|".join(config.WATCHLIST_EXCLUDE)) if config.WATCHLIST_EXCLUDE else None
    return {r["norad_id"] for r in rows
            if not (skip and skip.match(r["name"])) and _low_orbit(r["line2"])}


def _low_orbit(line2: str) -> bool:
    try:
        a_km = (398600.4418 / (float(line2[52:63]) * 2.0 * math.pi / 86400.0) ** 2) ** (1 / 3)
        apogee = a_km * (1.0 + float("0." + line2[26:33].strip())) - 6378.137
    except (ValueError, ZeroDivisionError):
        return False
    return apogee <= config.SCREENING_MAX_LEO_ALT_KM


if __name__ == "__main__":
    # python -m backend.app.ingestion.satcat satcat.csv
    c = db.get_conn()
    try:
        db.init_db(c)
        n = load_file(c, sys.argv[1]) if len(sys.argv) > 1 else refresh(c)
        print(f"{n} satellites updated, {len(watchlist(c))} on the watch list")
    finally:
        c.close()
