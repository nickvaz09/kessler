"""Fact-check for SI watch logs: every figure and status word against the database.

A language model writes the log, so the log can be wrong in ways that read
perfectly well. This module is the other half of the job and contains no SI. It
finds the statements in the text with fixed patterns, looks each one up in
Kessler's own tables, and says which ones hold:

    event      "#5417" exists, and the names beside it are its two objects
    miss, speed, pc, tca, level, cdms      against that event's latest messages
    name       a numbered satellite named anywhere ("MMS 1-4") is in the catalog
    total      critical, elevated, active, tracked, new, resolved, level changes,
               orbit changes, and how many critical events someone can act on
    status     "active payload", "derelict", "nobody can act" against the
               satellite catalog and each satellite's own orbit changes
    orbit      "raised by 12 km" against the recorded orbit changes
    approach   distances and times against the approach alert
    run        refresh numbers and times, and the model version
    weather    Kp against the NOAA feed (live entries only)

service.watch_pass() sends the wrong ones back to the model with the database's
value, up to two rounds, and stores the result beside the entry. Anything still
wrong is marked as wrong on every page that shows the log.

What this can't do: judge advice, tone or emphasis, or notice what the log left
out. A number no check covers is counted and shown as unchecked, never as correct.
scripts/validation/si_logs.py measures how many planted errors it catches.
"""
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"
TCA_TOLERANCE_S = 60.0      # "14:08" may be 14:08:59 or a rounded 14:07:31
MAX_NAMED = 12              # more satellites than this match any figure: no check

NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
NOT_IN_WORD = r"(?<![\w.,-])"
_EVENT = re.compile(r"#(\d{1,9})\b|(?<![\w#.,:-])(\d{5,9})(?![\w.,:-]*\d)")
_APPROACH = re.compile(r"\b(?:approach|alert) A(\d{1,9})\b", re.I)
_SCI = re.compile(r"(?<![\w.])(\d(?:\.\d+)?)\s*(?:e|×\s*10\^?|x\s*10\^?)\s*[-−](\d{1,2})\b", re.I)
_MONTHS = {m: i + 1 for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split())}


@dataclass
class Claim:
    kind: str
    text: str                   # exactly as written
    start: int
    end: int
    ok: bool
    fact: str                   # what the database says


# --- the facts ---------------------------------------------------------------------

def _when(iso: str) -> str:
    """2026-10-25T21:00:04Z -> "25 Oct 21:00 UTC"."""
    t = _dt(iso)
    return f"{t.day} {t:%b %H:%M} UTC"


def _chance(p: float | None) -> str:
    from backend.app.api.conjunctions import odds
    return f"collision chance {odds(p)} ({p:.1e})" if p else "no collision chance on record"


def _dt(iso: str) -> datetime:
    return datetime.strptime(iso, ISO_FMT).replace(tzinfo=timezone.utc)


_LEVELS_SQL = """
SELECT c.id AS id,
       (SELECT r.predicted_final_risk FROM risk_predictions r
         WHERE r.conjunction_id = c.id AND r.prediction_time <= ?
         ORDER BY r.prediction_time DESC, r.id DESC LIMIT 1) AS predicted,
       (SELECT m.probability_of_collision FROM cdm_messages m
         WHERE m.conjunction_id = c.id AND m.message_time <= ?
         ORDER BY CASE WHEN m.source = 'spacetrack' THEN 0 ELSE 1 END,
                  m.message_time DESC, m.id DESC LIMIT 1) AS pc,
       p.object_type AS p_type, p.ops_status AS p_ops, p.steers_at AS p_steers,
       s.object_type AS s_type, s.ops_status AS s_ops, s.steers_at AS s_steers
  FROM conjunctions c
  JOIN satellites p ON p.id = c.primary_object_id
  JOIN satellites s ON s.id = c.secondary_object_id
 WHERE c.first_seen_at <= ? AND c.time_of_closest_approach >= ?
"""

_GONE_SQL = """
SELECT c.id AS id,
       (SELECT r.predicted_final_risk FROM risk_predictions r
         WHERE r.conjunction_id = c.id AND r.prediction_time <= ?
         ORDER BY r.prediction_time DESC, r.id DESC LIMIT 1) AS pc
  FROM conjunctions c
 WHERE c.first_seen_at <= ? AND c.time_of_closest_approach >= ?
   AND c.time_of_closest_approach < ?
"""

_RANK = {"nominal": 0, "elevated": 1, "critical": 2}


class Facts:
    """What the database says between `start` and `end` (ISO): the moment the
    model began reading and the moment it finished writing. A value may move in
    between, so anything that was current in that span is right.

    For checking an old log: `last_message_id` is the newest message stored by
    then (official ones carry their creation time, not ours) and `tracked` the
    catalog size at the time."""

    def __init__(self, conn, start: str, end: str, weather: dict | None = None,
                 last_message_id: int | None = None, tracked: int | None = None):
        self.conn, self.start, self.end, self.weather = conn, start, end, weather
        self.last_message_id = last_message_id or 2 ** 62
        self.tracked = tracked
        self.refreshed = (start, start)         # when the data in the log came in
        self._events: dict[int, dict | None] = {}
        self._levels: dict[str, dict] = {}
        self._totals = self._changes = self._orbit = self._approaches = None
        self._names = self._orbit_totals = self._run_times = self._messages = None
        self._critical: dict[int, datetime] | None = None
        self.moved: dict[str, set[int]] = {}    # "resolved" etc. -> event ids
        self.before: dict[int, tuple[str, str]] = {}    # levels() at the refresh before

    # events ..........................................................................
    def event(self, event_id: int) -> dict | None:
        if event_id not in self._events:
            self._events[event_id] = self._load_event(event_id)
        return self._events[event_id]

    def _load_event(self, event_id: int) -> dict | None:
        from backend.app.api import conjunctions as api
        row = self.conn.execute(
            "SELECT c.time_of_closest_approach AS tca, p.name AS p, s.name AS s,"
            " p.object_type AS p_type, p.ops_status AS p_ops, p.owner AS p_owner,"
            " p.steers_at AS p_steers, s.object_type AS s_type, s.ops_status AS s_ops,"
            " s.owner AS s_owner, s.steers_at AS s_steers"
            " FROM conjunctions c JOIN satellites p ON p.id = c.primary_object_id"
            " JOIN satellites s ON s.id = c.secondary_object_id WHERE c.id = ?",
            (event_id,)).fetchone()
        if row is None:
            return None
        msgs = [dict(r) for r in self.conn.execute(
            "SELECT message_time AS at, miss_distance_m AS miss,"
            " relative_velocity_ms AS speed, probability_of_collision AS pc, source"
            " FROM cdm_messages WHERE conjunction_id = ? AND message_time <= ?"
            " AND id <= ? ORDER BY message_time, id",
            (event_id, self.end, self.last_message_id))]
        preds = [dict(r) for r in self.conn.execute(
            "SELECT prediction_time AS at, predicted_final_risk AS pc"
            " FROM risk_predictions WHERE conjunction_id = ? AND prediction_time <= ?"
            " AND predicted_final_risk IS NOT NULL ORDER BY prediction_time, id",
            (event_id, self.end))]
        # current: the newest message of each source, at the start or at the end
        current, pcs = [], []
        for at in (self.start, self.end):
            for source in {m["source"] for m in msgs}:
                current += [m for m in msgs if m["source"] == source and m["at"] <= at][-1:]
            pcs += [p["pc"] for p in preds if p["at"] <= at][-1:]
        current = current or msgs[-1:]
        pcs += [m["pc"] for m in current if m["pc"] is not None]
        latest = pcs[0] if pcs else None
        if preds:
            latest = preds[-1]["pc"]
        elif msgs:
            official = [m for m in msgs if m["source"] == "spacetrack"]
            latest = (official or msgs)[-1]["pc"]
        every_pc = [x["pc"] for x in (*preds, *msgs) if x["pc"] is not None]
        objects = [
            {"name": row[k], "object_type": row[f"{k}_type"],
             **api.object_status(row[f"{k}_type"], row[f"{k}_ops"],
                                 row[f"{k}_owner"], row[f"{k}_steers"])}
            for k in ("p", "s")]
        return {"id": event_id, "tca": row["tca"], "objects": objects,
                "messages": msgs, "current": current, "pcs": pcs, "latest_pc": latest,
                "every_pc": every_pc, "level": api.risk_level_for(latest or 0.0),
                "levels": {api.risk_level_for(p) for p in every_pc} | {
                    api.risk_level_for(latest or 0.0)},
                "who": api.who_can_act(*objects)}

    # totals ...........................................................................
    def levels(self, at: str) -> dict[int, tuple[str, str]]:
        """event id -> (risk level, who can act) for everything active at `at`."""
        if at not in self._levels:
            from backend.app.api import conjunctions as api
            out = {}
            for r in self.conn.execute(_LEVELS_SQL, (at, at, at, at)):
                pc = r["predicted"] if r["predicted"] is not None else (r["pc"] or 0.0)
                who = api.who_can_act(
                    api.object_status(r["p_type"], r["p_ops"], None, r["p_steers"]),
                    api.object_status(r["s_type"], r["s_ops"], None, r["s_steers"]))
                out[r["id"]] = (api.risk_level_for(pc), who)
            self._levels[at] = out
        return self._levels[at]

    def totals(self) -> dict[str, tuple[int, int]]:
        """name -> (lowest, highest) value between start and end."""
        if self._totals is None:
            sides = []
            for at in (self.start, self.end):
                lv = list(self.levels(at).values())
                crit = [who for level, who in lv if level == "critical"]
                sides.append({
                    "active": len(lv), "critical": len(crit),
                    "elevated": sum(1 for level, _ in lv if level == "elevated"),
                    "nobody": crit.count("nobody"),
                    "decision": len(crit) - crit.count("nobody"),
                    "steerable": crit.count("steer")})
            n = self.tracked or self.conn.execute(
                "SELECT COUNT(*) FROM satellites").fetchone()[0]
            self._totals = {k: tuple(sorted((sides[0][k], sides[1][k]))) for k in sides[0]}
            self._totals["tracked"] = (n, n)
            n = sum(a["status"] == "active" and not a["expected"] for a in self.approaches())
            self._totals["open approaches"] = (n, n)
        return self._totals

    def critical_times(self) -> dict[int, datetime]:
        """Closest approach of every event that was critical at the end."""
        if self._critical is None:
            ids = [i for i, (level, _) in self.levels(self.end).items() if level == "critical"]
            self._critical = {i: _dt(ev["tca"]) for i in ids if (ev := self.event(i))}
        return self._critical

    def changes(self) -> dict[str, int]:
        """What moved between the last two finished refreshes (as /changes counts)."""
        if self._changes is None:
            from backend.app.api import conjunctions as api
            runs = self.conn.execute(
                "SELECT id, started_at, finished_at FROM refresh_runs WHERE finished_at <= ?"
                " ORDER BY id DESC LIMIT 2", (self.end,)).fetchall()
            self._changes = {}
            if len(runs) == 2:
                now, since = runs[0]["finished_at"], runs[1]["finished_at"]
                a, b = self.levels(since), self.levels(now)
                both = [i for i in a.keys() & b.keys() if a[i][0] != b[i][0]]
                moved = [(_RANK[a[i][0]], _RANK[b[i][0]]) for i in both]
                new = [r[0] for r in self.conn.execute(
                    "SELECT id FROM conjunctions WHERE first_seen_at > ?"
                    " AND first_seen_at <= ?", (since, now))]
                self.refreshed = (runs[0]["started_at"], now)
                last = {r["id"]: r["pc"] for r in self.conn.execute(
                    _GONE_SQL, (now, since, since, now))}
                self.before = a
                self.moved = {
                    "new": set(new), "resolved": set(last),
                    "up": {i for i, (x, y) in zip(both, moved) if y > x},
                    "down": {i for i, (x, y) in zip(both, moved) if y < x}}
                self._changes = {
                    "run": runs[0]["id"], "previous run": runs[1]["id"], "new": len(new),
                    "new critical": sum(b.get(i, ("",))[0] == "critical" for i in new),
                    "new elevated": sum(b.get(i, ("",))[0] == "elevated" for i in new),
                    "resolved": len(last),
                    "resolved critical": sum(
                        api.risk_level_for(pc or 0.0) == "critical" for pc in last.values()),
                    "level changes": len(moved),
                    "up": sum(y > x for x, y in moved), "down": sum(y < x for x, y in moved),
                    "to critical": sum(y == 2 for _, y in moved),
                    "to nominal": sum(y == 0 for _, y in moved)}
        return self._changes

    # orbit changes, approaches ..........................................................
    def orbit_changes(self) -> dict[str, dict[str, list[tuple[float, float]]]]:
        """family -> {number: [(height change km, tilt change deg)]}, last 8 days.
        'MMS 3' is family 'MMS', number '3'; a name without a number has ''.
        Differences across a gap in the data are in it too: logs written before
        the three-day rule could mention them."""
        if self._orbit is None:
            # orbit data can carry an epoch a few days ahead of its release
            since, until = ((_dt(self.end) + timedelta(days=d)).strftime(ISO_FMT)
                            for d in (-8, 6))
            self._orbit = {}
            for r in self.conn.execute(
                    "SELECT s.name AS name, m.delta_sma_km AS a, m.delta_inc_deg AS i"
                    "  FROM maneuvers m JOIN satellites s ON s.id = m.satellite_id"
                    " WHERE m.to_epoch >= ? AND m.to_epoch <= ?", (since, until)):
                for family, number in {_family(r["name"]),
                                       _family(re.sub(r"\s*\(.*?\)", "", r["name"]))}:
                    self._orbit.setdefault(family, {}).setdefault(number, []).append(
                        (r["a"], r["i"]))
        return self._orbit

    def orbit_totals(self) -> dict[str, list[tuple[int, int]]]:
        """Orbit changes and the satellites that made them, as each tool counts
        them: get_approaches over 7 days, get_anomalies over 48 hours."""
        if self._orbit_totals is None:
            from backend.app.models import anomaly, approach
            week = []
            for at in (self.start, self.end):
                since = (_dt(at) - timedelta(days=7)).strftime(ISO_FMT)
                week.append(approach.judged(self.conn, since))
            cutoff = (_dt(self.end) - timedelta(hours=48)).strftime(ISO_FMT)
            found = anomaly.find_maneuvers(self.conn, cutoff, self.end)
            sats = len({m["satellite_id"] for m in found})
            self._orbit_totals = {
                "orbit changes": [tuple(sorted((week[0][0], week[1][0]))),
                                  (len(found), len(found))],
                "orbit satellites": [tuple(sorted((week[0][1], week[1][1]))),
                                     (sats, sats)]}
        return self._orbit_totals

    def names(self) -> tuple[dict[str, set[str]], dict[str, str]]:
        """({word: numbers that follow it in some catalog name}, {catalog number:
        name}): how a written "COSMOS 767" is told from a figure."""
        if self._names is None:
            words: dict[str, set[str]] = {}
            numbers = {}
            for r in self.conn.execute("SELECT norad_id, name FROM satellites"):
                numbers[str(r["norad_id"])] = r["name"]
                for word, number in re.findall(r"([A-Z]+)[\s-]*(\d+)", r["name"].upper()):
                    words.setdefault(word, set()).add(number)
            self._names = words, numbers
        return self._names

    def run_times(self) -> tuple[str | None, list[datetime]]:
        """(risk model version, every moment "the data is from 18:59" can mean)"""
        if self._run_times is None:
            changes = self.changes()
            model = self.conn.execute(
                "SELECT model_version FROM risk_predictions WHERE prediction_time <= ?"
                " ORDER BY id DESC LIMIT 1", (self.end,)).fetchone()
            row = self.conn.execute(
                "SELECT started_at, finished_at FROM refresh_runs WHERE id = ?",
                (changes["previous run"],)).fetchone()
            ingest = self.conn.execute("SELECT MAX(ingested_at) FROM tle_history"
                                       " WHERE ingested_at <= ?", (self.end,)).fetchone()[0]
            self._run_times = (model[0] if model else None, [
                _dt(x) for x in (*self.refreshed, row["started_at"], row["finished_at"],
                                 self.start, self.end, ingest) if x])
        return self._run_times

    def new_messages(self) -> tuple[int, int]:
        """Fewest and most messages any event new in the last refresh has."""
        if self._messages is not None:
            return self._messages
        self.changes()
        runs = self.conn.execute(
            "SELECT finished_at FROM refresh_runs WHERE finished_at <= ?"
            " ORDER BY id DESC LIMIT 2", (self.end,)).fetchall()
        row = self.conn.execute(
            "SELECT MIN(n) AS lo, MAX(n) AS hi FROM (SELECT COUNT(m.id) AS n"
            " FROM conjunctions c JOIN cdm_messages m ON m.conjunction_id = c.id"
            " WHERE c.first_seen_at > ? AND c.first_seen_at <= ? AND m.message_time <= ?"
            " GROUP BY c.id) AS counts",
            (runs[-1][0], runs[0][0], self.end)).fetchone() if runs else None
        self._messages = (row["lo"] or 0, row["hi"] or 0) if row else (0, 0)
        return self._messages

    def approaches(self) -> list[dict]:
        if self._approaches is None:
            from backend.app.api import approaches as api
            self._approaches = api.query(self.conn, "a.detected_at <= ?", (self.end,))
        return self._approaches


# --- reading numbers ------------------------------------------------------------------

def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _half_unit(s: str) -> float:
    """Half of the last digit shown: 412 -> 0.5, 1.25 -> 0.005."""
    return 0.5 * 10.0 ** -(len(s.split(".")[1]) if "." in s else 0)


_ABOUT = re.compile(r"(?:\b(?:about|around|roughly|nearly|almost|some|approximately)|[~≈±])\s*$", re.I)


def _slack(text: str, at: int, value: float) -> float:
    """Extra room for a figure written as approximate: "about 350 km"."""
    return 0.03 * abs(value) if _ABOUT.search(text[max(0, at - 16):at]) else 0.0


def _hits(value: float, tol: float, candidates) -> bool:
    return any(c is not None and abs(c - value) <= tol * 1.02 for c in candidates)


_SCALE = {"hundred": 1e2, "thousand": 1e3, "million": 1e6}


def _one_in(m) -> tuple[float, float]:
    """'1 in 2,500' -> (4e-4, tolerance for how the 2,500 was rounded). "1 in
    20,000" is taken as two figures, "about 1 in 20,000" as one."""
    digits, scale = m[1].replace(",", ""), _SCALE.get((m[2] or "").lower(), 1.0)
    n = float(digits) * scale
    zeros = len(digits) - len(digits.rstrip("0")) if "." not in digits else 0
    figures = 1 if _ABOUT.search(m.string[max(0, m.start() - 16):m.start()]) else 2
    zeros = min(zeros, max(0, len(digits) - figures))
    return 1.0 / n, 0.5 * 10.0 ** zeros * scale / (n * n)


# percentages count only right after a word for probability
_PERCENT = re.compile(
    rf"\b(?:probability|Pc|chance|odds|risk)\b[^.;\n\d]{{0,24}}(?P<n>{NUM})\s*(?:percent\b|%)", re.I)
_PC_PATTERNS = (
    (_SCI, lambda m: (float(m[1]) * 10.0 ** -int(m[2]),
                      _half_unit(m[1]) * 10.0 ** -int(m[2]))),
    (re.compile(rf"\b1 in ({NUM})(?: (thousand|million))?\b", re.I), _one_in),
    (re.compile(rf"({NUM}) in (?:a|one) (thousand|million|hundred)\b", re.I),
     lambda m: (_num(m[1]) / _SCALE[m[2].lower()], _half_unit(m[1]) / _SCALE[m[2].lower()])),
    (re.compile(rf"({NUM}) in (1,000,000|100,000|10,000|1,000|100)\b"),
     lambda m: (_num(m[1]) / _num(m[2]), _half_unit(m[1]) / _num(m[2]))),
    (re.compile(rf"({NUM}) times (?:10|ten) to the (?:minus|negative) (\d+)\b", re.I),
     lambda m: (_num(m[1]) * 10.0 ** -int(m[2]), _half_unit(m[1]) * 10.0 ** -int(m[2]))),
)


def _probabilities(text: str):
    """(start, end, value, tolerance) of every probability written."""
    for pat, read in _PC_PATTERNS:
        for m in pat.finditer(text):
            if m[1] != "1" or not pat.pattern.startswith("(" + NUM):    # "1 in N" has its own rule
                yield m.start(), m.end(), *read(m)
    for m in _PERCENT.finditer(text):
        yield m.start("n"), m.end(), _num(m["n"]) / 100.0, _half_unit(m["n"]) / 100.0


_MON = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
_CLOCK = r"(\d\d):(\d\d)(?::(\d\d))?"
_TIME_PATTERNS = (
    ("md", re.compile(rf"(?:\d{{4}}-)?(?<!\d)(\d\d)-(\d\d)[T ]+{_CLOCK}(?:\s*(?:Z|UTC|Zulu))?")),
    ("Md", re.compile(rf"\b({_MON})[a-z]*\.? (\d{{1,2}})(?:st|nd|rd|th)?,?(?: at)? {_CLOCK}"
                      r"(?:\s*(?:Z|UTC|Zulu))?", re.I)),
    ("dM", re.compile(rf"\b(\d{{1,2}}) ({_MON})[a-z]*\.?,?(?: at)? {_CLOCK}"
                      r"(?:\s*(?:Z|UTC|Zulu))?", re.I)),
    ("", re.compile(rf"(?<![\d:T-]){_CLOCK}\s*(?:Z|UTC|Zulu)\b")),
)
# "before 17:00 UTC", "under 100 meters" state a limit, not a value
_LIMIT = re.compile(r"(?:\b(?:before|after|by|until|since|from|around|about|past|than|under|below"
                    r"|within|over|above|near)|[<>≤≥])\s*\**$", re.I)
_LIMIT_KM = re.compile(r"(?:\b(?:than|under|below|within|over|above|up to|at (?:least|most))"
                       r"|[<>≤≥]|\bsub-?)\s*\**$", re.I)


def _times(text: str, limits: bool = False):
    """(match, (month, day[, year]) or None, second of the day) for every time
    written; second -1 for one that can't exist, like 24:75. `limits`: also
    those that only bound something, like "before 17:00 UTC"."""
    taken: list[tuple[int, int]] = []
    for form, pat in _TIME_PATTERNS:
        for m in pat.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            if not limits and _LIMIT.search(text[max(0, m.start() - 12):m.start()]):
                continue
            h, mi, s = (int(x or 0) for x in m.groups()[-3:])
            day = None
            if form == "md":
                day = (int(m[1]), int(m[2]))
                day = day[::-1] if day[0] > 12 else day         # "17-10" can only be 17 October
                year = re.match(r"(\d{4})-", m.group(0))
                day += (int(year[1]),) if year else ()
            elif form == "Md":
                day = (_MONTHS[m[1][:3].lower()], int(m[2]))
            elif form == "dM":
                day = (_MONTHS[m[2][:3].lower()], int(m[1]))
            real = h < 24 and mi < 60 and s < 60
            yield m, day, h * 3600 + mi * 60 + s if real else -1


def _time_matches(day, sod: int, targets: list[datetime],
                  tol: float = TCA_TOLERANCE_S) -> bool:
    for x in targets if sod >= 0 else ():
        for near in (x - timedelta(seconds=tol), x, x + timedelta(seconds=tol)):
            if day is not None and day != (near.month, near.day, near.year)[:len(day)]:
                continue
            off = abs(x.hour * 3600 + x.minute * 60 + x.second - sod)
            if min(off, 86400 - off) <= tol:
                return True
    return False


# number words, for spoken text: "thirty-four critical"
_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen"
    " fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_WORDS.update({w: 10 * (i + 2) for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())})
_WORD = "|".join(sorted([*_WORDS, "hundred", "thousand"], key=len, reverse=True))
_NUMBER_WORDS = rf"(?:(?:{_WORD})(?:(?:[ -]|(?<=thousand), )(?:and )?(?:{_WORD}))*)"


def _words_to_int(s: str) -> int:
    """'thirty-four' -> 34; also the spoken short forms 'seven ninety-two' -> 792
    and 'eleven seventy-one' -> 1171."""
    total = part = 0
    last = ""
    for w in re.findall(r"[a-z]+", s.lower()):
        if w == "thousand":
            total, part = total + max(part, 1) * 1000, 0
        elif w == "hundred":
            part = max(part, 1) * 100
        elif w in _WORDS:
            n = _WORDS[w]
            joins = part % 100 == 0 or (last in _WORDS and _WORDS[last] >= 20 and n < 10)
            part = part + n if joins else part * 100 + n
        last = w
    return total + part


# --- names -----------------------------------------------------------------------------------

def _find_name(name: str, text: str) -> tuple[int, int] | None:
    """Where an object is named in the text, allowing for the catalog's brackets
    and for other spacing or dashes. The fullest spelling wins."""
    for form in (name, re.sub(r"\s*\(.*?\)", "", name)):
        parts = [re.escape(p) for p in re.findall(r"[A-Za-z0-9]+", form)]
        if parts:
            m = re.search(r"(?<![A-Za-z0-9])" + r"[^A-Za-z0-9\n]{0,3}".join(parts)
                          + r"(?![A-Za-z0-9])", text, re.I)
            if m:
                return m.start(), m.end()
    return None


def _said_name(name: str, text: str) -> tuple[int, int] | None:
    """_find_name for speech: "Cosmos 970 debris" for COSMOS 970 DEB, a bare
    "Fengyun debris" for FENGYUN 1C DEB, "C Z 6 A" spelled out for CZ-6A."""
    plain = re.sub(r"\s*(?:\(.*?\)|\bDEB|\bR/B)[\s*]*$", "", name)
    hit = _find_name(name, text) or _find_name(plain, text)
    if hit is None and re.match(r"[A-Z]{2,4}\b", plain):
        m = re.search(r"\b" + r"[ -]?".join(re.findall(r"[A-Z]|\d+", plain)) + r"\b", text)
        hit = (m.start(), m.end()) if m else None
    if hit is None:
        word = re.match(r"(?!OBJECT)[A-Z]{4,}", plain)
        m = word and re.search(rf"\b{word[0]}\b(?![\s-]?[A-Z]?\d)", text, re.I)
        hit = (m.start(), m.end()) if m else None
    return hit


_PAIR = re.compile(r"([A-Z][A-Z0-9][\w()./+ -]*?)\s*(?:/|↔|⟷|\bvs\.?|\band\b|&|–|—|×)\s*"
                   r"([A-Z][\w()./+ -]*[\w)])")


_BESIDE = r"\)?\s*\**\s*(?:/|↔|⟷|×|&|\b(?:vs|versus|and|with|x)\b\.?)\s*\**\s*"
# "THORAD AGENA D DEB", "CZ-4C R/B": starts with a capital, no sentence inside
_NAME_LIKE = r"\b[A-Z][\w()/+-]*(?: (?:[A-Z0-9(][\w()/+-]*|debris|rocket|body)){0,4}"
_NOT_A_NAME = {"DEB", "DEBRIS", "ROCKET", "BODY", "STAGE", "OBJECT", "DEAD", "PAYLOAD", "SATELLITE",
               "ACTIVE", "TBA", "TCA", "PC", "MISS", "CDM", "CDMS", "BOTH", "THE", "ITS", "AN", "UTC"}


def _could_be(written: str, name: str) -> bool:
    """Can `written` stand for the catalog name? "DMSP F13" can be DMSP 5D-2 F13
    DEB; "COSMOS 970" can't be COSMOS 1275. Plain words ("debris") always can."""
    lettered = re.match(r"OBJECT ([A-Z]{1,2})\b", written)
    if lettered:                                    # new launches: "OBJECT AC"
        return re.search(rf"\bOBJECT {lettered[1]}\b", name) is not None
    m = re.match(r"([A-Za-z]{2,})(?:[\s.-]*[A-Za-z]{0,2}(\d+))?", written)
    if not m or m[1].upper() in _NOT_A_NAME or m[1].islower():
        return True
    said, digits = m[1].upper(), re.findall(r"\d+", name)
    same_number = not m[2] or not digits or m[2] in digits
    for w in re.findall(r"[A-Z]+", name.upper()):
        if w.startswith(said) or (len(w) > 2 and said.startswith(w)):
            return same_number
        # "FY-1C" for FENGYUN 1C: the letters in order, and the same number
        if m[2] in digits and re.match(".*?".join(said), w):
            return True
    return False


def _other_name(seg: str, x: int, y: int, since: int) -> tuple[int, int] | None:
    """Where the name written beside seg[x:y] stands ("A / B"), if there is one."""
    m = re.compile(_BESIDE + rf"({_NAME_LIKE})").match(seg, y)
    if m:
        return m.start(1), m.end(1)
    m = re.search(rf"({_NAME_LIKE})" + _BESIDE + "$", seg[since:x])
    return (since + m.start(1), since + m.end(1)) if m else None


def _family(name: str) -> tuple[str, str]:
    """'QIANFAN-205' -> ('QIANFAN', '205'); 'WGS F4' -> ('WGS F', '4')."""
    name = name.strip().upper()
    m = re.fullmatch(r"(.*?[A-Z])[\s-]*(\d+)", name)
    return (m[1], m[2]) if m else (name, "")


_NUMBER_LIST = re.compile(
    r"[\s-]*((?:\d+|\d*x+)(?:\s*(?:,\s*and|,|/|and|&|-|–|to)\s*-?(?:\d+x*|\d*x+)(?![\w.]*\s*km))*)",
    re.I)


def _members(numbers: dict, written: str) -> list[str]:
    """Which of a family's numbers '1-4', '201/205/207' or '38xxx' names."""
    out: list[str] = []
    tokens = re.findall(r"\d+x*|x+|-|–|\bto\b", written, re.I)
    for k, t in enumerate(tokens):
        if t[0] in "-–t":
            lo, hi = tokens[k - 1:k] or ["x"], tokens[k + 1:k + 2] or ["x"]
            if lo[0].isdigit() and hi[0].isdigit() and 0 < int(hi[0]) - int(lo[0]) < 200:
                out += [str(n) for n in range(int(lo[0]) + 1, int(hi[0]))]
        elif "x" in t.lower():
            out += [n for n in numbers if re.fullmatch(t.lower().replace("x", r"\d"), n)]
        else:
            out.append(t)
    return [n for n in dict.fromkeys(out) if n in numbers]


# --- status words -------------------------------------------------------------------------

_SAYS = {
    "nobody": re.compile(
        r"\b(?:nobody|no one|neither|none)\b[^.;\n]{0,40}?"
        r"\b(?:act|steer|man(?:eu|oeu)ver|move|respond)\w*"
        r"|\bcan(?:not|'t) (?:steer|man(?:eu|oeu)ver|be moved)\b|\bno operator\b", re.I),
    "unseen": re.compile(
        r"\b(?:none|neither|no satellite|not|never)\b[^.;\n]{0,40}?\bseen (?:to (?:steer|man(?:eu|oeu)ver"
        r"|change (?:its|their) (?:own )?orbits?)|steering|man(?:eu|oeu)vering)\b", re.I),
    "someone": re.compile(
        r"\b(?:someone|somebody|an operator|operators?) (?:can act|acts?|can move)\b"
        r"|\boperator[- ]level\b|\bactionable\b", re.I),
    "steer": re.compile(
        r"\bcan (?:steer|man(?:eu|oeu)ver|move|dodge)\b|\bsteerable\b|\bsteers\b"
        r"|\bseen (?:steering|to steer|man(?:eu|oeu)vering)\b", re.I),
    "works": re.compile(
        r"\b(?:active|operational|working|live|functioning)\s+(?:payload|satellite|spacecraft)s?\b"
        r"|\b(?:is|still|both)\s+(?:active|operational|working)\b", re.I),
    "dead": re.compile(
        r"\b(?:dead|derelicts?|defunct|inactive|retired|non-?operational|not operational"
        r"|not working|no longer works)\b", re.I),
    "debris": re.compile(
        r"\bdebris[- ](?:on|versus|vs\.?|against)[- ]debris\b|\bboth (?:are )?debris\b", re.I),
}


def _describe(o: dict) -> str:
    if o["steers"]:
        return "working, changes its own orbit"
    if o["works"]:
        return "working, no orbit changes seen"
    if o["object_type"] in ("DEBRIS", "ROCKET BODY"):
        return o["object_type"].lower()
    return o["status"] or "no status on record"


_TRUE_OF = {
    "nobody": lambda objects: not any(o["works"] or o["steers"] for o in objects),
    "unseen": lambda objects: not any(o["steers"] for o in objects),
    "someone": lambda objects: any(o["works"] or o["steers"] for o in objects),
    "steer": lambda objects: any(o["steers"] for o in objects),
    "works": lambda objects: any(o["works"] for o in objects),
    "dead": lambda objects: any(not o["works"] for o in objects),
    "debris": lambda objects: all(o["object_type"] != "PAYLOAD" for o in objects),
}

# how a log names the country on record (satcat.OWNERS)
_COUNTRIES = {
    "United States": r"US|U\.S\.|USA|United States|American", "Russia": r"Russian?",
    "China": r"China|Chinese", "Japan": r"Japan(?:ese)?", "India": r"Indian?",
    "France": r"France|French", "Germany": r"Germany?", "Italy": r"Ital(?:y|ian)",
    "United Kingdom": r"UK|U\.K\.|United Kingdom|British", "Iran": r"Iran(?:ian)?",
    "Israel": r"Israeli?", "North Korea": r"North Korean?", "South Korea": r"South Korean?",
    "Spain": r"Spain|Spanish", "Finland": r"Finland|Finnish", "Canada": r"Canad(?:a|ian)",
    "Ukraine": r"Ukrain(?:e|ian)", "Taiwan": r"Taiwan(?:ese)?", "ESA": r"ESA|European",
}
_COUNTRY = re.compile("|".join(
    rf"(?P<c{i}>\b(?:{p})(?![\w-]))" for i, p in enumerate(_COUNTRIES.values())))


def _country_claims(seg: str, at: int, objects: list[dict]) -> list[Claim]:
    """"COSMOS 2612 (Russia, operational)", "the Russian COSMOS 2612": the owner
    and status written right beside a name, against the satellite register."""
    out = []
    for o in objects:
        where = _find_name(o["name"], seg)
        if not where:
            continue
        after = re.compile(r"\**\s*\(([^()\n]{2,60})\)").match(seg, where[1])
        before = re.search(r"[\w. ]{2,40}$", seg[:where[0]])
        spots = [(after.start(1), after.end(1))] if after else []
        if before:
            near = list(_COUNTRY.finditer(seg, before.start(), where[0]))
            if near and re.fullmatch(r"(?:'s|\s|military|radar|imaging|commercial|government|satellite)*",
                                     seg[near[-1].end():where[0]]):
                spots.append((near[-1].start(), near[-1].end()))
        for x, y in spots:
            for m in _COUNTRY.finditer(seg, x, y):
                said = list(_COUNTRIES)[int(m.lastgroup[1:])]
                out.append(Claim("status", m[0], at + m.start(), at + m.end(),
                                 o["owner_name"] == said,
                                 f"{o['name']}: registered to {o['owner_name'] or 'nobody on record'}"))
        for m in re.compile(r"\b(?:operational|active|working|(dead|inactive|derelict|defunct))\b", re.I
                            ).finditer(seg, *(spots[0] if after else (0, 0))):
            out.append(Claim("status", m[0], at + m.start(), at + m.end(),
                             not o["works"] if m[1] else bool(o["works"]),
                             f"{o['name']}: {_describe(o)}"))
    return out


def _meant(seg: str, at: int, objects: list[dict], key: str) -> list[dict]:
    """Which of the two the words at `at` are about: "X has been seen steering",
    "X's operator can act; it has been seen steering". Nothing clear: both."""
    def named(clause):
        return sorted(((f[1], o) for o in objects if (f := _find_name(o["name"], clause))),
                      key=lambda n: n[0])

    clauses = re.split(r"[.;:]\s", seg[:at])
    lead = clauses[-1]
    last = named(lead)[-1:]
    if key == "someone":
        return [o for end, o in last if re.fullmatch(r"\**['’]s?\s+", lead[end:])] or objects
    if key not in ("steer", "works", "dead"):
        return objects
    if not last and len(clauses) > 1 and re.match(r"\s*it\b", lead):
        before = named(clauses[-2])
        return [before[0][1]] if len(before) == 1 else objects
    return [o for end, o in last if len(lead) - end <= 25] or objects


def _status_claims(seg: str, at: int, objects: list[dict]) -> list[Claim]:
    out = _country_claims(seg, at, objects)
    for key in ("unseen", *(k for k in _SAYS if k != "unseen")):    # "none seen to steer" first
        for m in _SAYS[key].finditer(seg):
            if any(c.start < at + m.end() and at + m.start() < c.end for c in out):
                continue
            of = _meant(seg, m.start(), objects, key)
            out.append(Claim("status", m.group(0), at + m.start(), at + m.end(), _TRUE_OF[key](of),
                             "; ".join(f"{o['name']}: {_describe(o)}" for o in of)))
    return out


# --- one event ---------------------------------------------------------------------------------

# A later sentence still describes the event when it opens with one of these
_STILL_ABOUT_IT = re.compile(
    rf"\s*[*(]*(?:{NUM}\s*(?:m|km|meters?|metres?|m/s|km/s|CDMs?)\b|\d(?:\.\d+)?e-"
    r"|(?:TCA|Pc|Miss|Range|Speed|Relative|Closing|Risk|Level|Only|Just|One CDM|Single|Now|Was"
    r"|It|Its|This|Both|Neither|Cannot|Can(?:'t)?|Active|Working|Operational|Dead|Derelict"
    r"|Inactive|Retired|Payload|Debris|Imminent|Closest|Highest|Nearest|Soonest|Lowest|Tightest"
    r"|Low|High|Top|Next|Still|Watch|Verify|Assumed|Nobody|No one|No operator|Operator)\b)", re.I)
# ... and these words, anywhere, move on to something else
_OTHER_TOPIC = re.compile(
    r"(?:[,(:|·]|\band\b|\bplus\b)\s+\**(?:(?:and|the|all|no|another|other|plus)\s+)*"
    r"(?:\d[\d,]*|all|no)\s+(?:of\s+\w+\s+|\w+\s+)?(?:new|resolved|level|risk|de-?escalat\w*"
    r"|downgrad\w*|escalat\w*|upgrad\w*|events?|conj\w*|critical|elevated|nominal|others?"
    r"|more|active)\b"
    r"|,?\s+(?:and|plus)\s+(?:the\s+)?[A-Z][\w-]*(?:\s*/\s*|[\s-])[^.;#]{0,40}\bevents?\b", re.I)
_PAST = re.compile(r"\b(?:from|was|were|previously|formerly|earlier|prior|last|down|up|old)"
                   r"[\s:~≈*(]*$|→\s*$", re.I)
_NEXT_IS_ARROW = re.compile(r"\s*(?:m|km|m/s)?\s*(?:→|->|to\b)")


def _described_until(text: str, a: int, b: int, names: list[str]) -> int:
    """End of the sentences in text[a:b] that describe the event named at `a`:
    they open with a word about it or with one of its two satellites."""
    cut = _OTHER_TOPIC.search(text, a, b)
    b = cut.start() if cut else b
    for m in re.finditer(r"[.;]\s+", text[a:b]):
        says = text[a + m.end():b]
        opens = not re.match(r"[^.;]*\b(?:events|conj\w*|passes)\b", says) and [
            f for n in names if (f := _find_name(n, says)) and f[0] <= 4]
        if not _STILL_ABOUT_IT.match(says) and not opens:
            return a + m.start()
    return b


def _event_spans(facts: Facts, text: str) -> list[tuple[int, int, list[int]]]:
    """(start, end, event ids): from each event's id or names to where its
    description ends. A number without '#' counts when one of that event's
    objects is named right beside it. "#12 and #15: 40 m and 52 m" is one span."""
    refs, floor = [], 0
    for m in _EVENT.finditer(text):
        event_id = int(m[1] or m[2])
        ev = facts.event(event_id)
        line = text.rfind("\n", 0, m.start()) + 1
        before = text[max(line, floor, m.start() - 90):m.start()]
        after = text[m.end():m.end() + 90].split("\n")[0]
        named = [_find_name(o["name"], before) for o in ev["objects"]] if ev else []
        named = [n for n in named if n]
        # "RADCAL / FENGYUN 1C DEB (134666): 248 m" names them first
        lead = bool(named) and re.search(r"\(\**(?:event |id )?$", before)
        if not m[1] and not lead and not (ev and any(
                _find_name(o["name"], after) for o in ev["objects"])):
            continue                        # just a number
        start = m.start()
        if lead:
            beside = _other_name(before, *named[0], 0) if len(named) == 1 else None
            start += min(n[0] for n in named + [beside or named[0]]) - len(before)
        refs.append((start, m.end(), event_id))
        floor = m.end()
    out: list[tuple[int, int, list[int]]] = []
    shared: list[int] = []                  # ids waiting for the figures that follow
    for k, (a, id_end, event_id) in enumerate(refs):
        b = text.find("\n", id_end)
        b = len(text) if b < 0 else b
        follows = k + 1 < len(refs) and refs[k + 1][0] < b
        if follows:
            b = refs[k + 1][0]              # "... 2.1e-9. Critical #5418": a label for the next
            label = re.search(r"[.;|]\s+[^.;|]{0,30}$", text[id_end:b])
            b = id_end + label.start() if label else b
        ev = facts.event(event_id)
        end = _described_until(text, id_end, b, [o["name"] for o in ev["objects"]] if ev else [])
        joined = follows and re.search(r"(?:\band|,|&|/)\s*$", text[id_end:b]) and not re.search(
            rf"{NUM}\s*(?:m|km)\b|e-\d|:\d\d", text[id_end:b])
        out.append((a, end, [event_id, *shared]))
        shared = [event_id, *shared] if joined else []
    return out


def _event_claims(facts: Facts, text: str, a: int, b: int, ids: list[int]) -> list[Claim]:
    seg = text[a:b]
    head = re.search(rf"#?\b0*{ids[0]}\b", seg)
    ev = facts.event(ids[0])
    if ev is None:
        return [Claim("event", head.group(0), a + head.start(), a + head.end(), False,
                      "no such event")]
    group = [ev] + [e for e in map(facts.event, ids[1:]) if e]
    pair = " / ".join(o["name"] for o in ev["objects"])
    out = [Claim("event", head.group(0), a + head.start(), a + head.end(), True, pair)]

    def add(kind, m, ok, fact):
        out.append(Claim(kind, m.group(0).strip(), a + m.start(), a + m.end(), ok, fact))

    places = [_find_name(o["name"], seg) for o in ev["objects"]]
    found = [f for f in places if f]
    out += [Claim("name", seg[x:y], a + x, a + y, True, pair) for x, y in found]
    if len(found) == 1 and len(places) == 2:        # is the one beside it the right one?
        missing = ev["objects"][0 if places[1] else 1]["name"]
        other = _other_name(seg, *found[0], head.end() if head.end() <= found[0][0] else 0)
        names = [w.start() + other[0] for w in re.finditer(
            r"(?<![\w/(-])[A-Z][A-Za-z]+", seg[slice(*other)])
            if w[0].upper() not in _NOT_A_NAME or w[0] == "OBJECT"] if other else []
        if names and not any(_could_be(seg[k:other[1]], missing) for k in names):
            x, y = other
            out.append(Claim("name", seg[x:y], a + x, a + y, False, pair))
    if not found:
        m = _PAIR.search(re.split(r"[,:;.]", seg[head.end():], maxsplit=1)[0])
        if m:
            out.append(Claim("name", m.group(0), a + head.end() + m.start(),
                             a + head.end() + m.end(), False, pair))

    def held(x, y, value, tol, now, ever) -> bool:
        """Right now, or an earlier value in a phrase about change."""
        if _hits(value, tol, now):
            return True
        was = _PAST.search(seg[:x]) or _NEXT_IS_ARROW.match(seg, y)
        return bool(was) and _hits(value, tol, ever)

    if ev["messages"]:
        newest = ev["current"][-1]
        for key, unit, label in (
                ("miss", r"(km|meters?|metres?|m)\b(?!/)", f"miss distance {newest['miss']:,.0f} m"),
                ("speed", r"(km|m)/s\b", f"relative speed {newest['speed']:,.0f} m/s")):
            for m in re.finditer(rf"{NOT_IN_WORD}({NUM})\s*{unit}", seg):
                if _LIMIT_KM.search(seg[:m.start()]):
                    continue
                scale = 1000.0 if m[2] == "km" else 1.0
                tol = (_half_unit(m[1]) * scale + 0.5
                       + _slack(seg, m.start(), _num(m[1]) * scale))
                add(key, m, held(m.start(), m.end(), _num(m[1]) * scale, tol,
                                 [r[key] for e in group for r in e["current"]],
                                 [r[key] for e in group for r in e["messages"]]), label)
        for m in re.finditer(r"\b(\d+) (?:CDMs?|messages?)\b", seg):
            add("cdms", m, int(m[1]) in [len(e["messages"]) for e in group],
                f"{len(ev['messages'])} messages")
    for x, y, value, tol in _probabilities(seg):
        out.append(Claim("pc", seg[x:y], a + x, a + y,
                         held(x, y, value, tol, [p for e in group for p in e["pcs"]],
                              [p for e in group for p in e["every_pc"]]),
                         _chance(ev["latest_pc"])))
    for m, day, sod in _times(seg):
        add("tca", m, _time_matches(day, sod, [_dt(e["tca"]) for e in group]),
            f"closest approach {_when(ev['tca'])}")
    # "elevated" is this event's level; "elevated events" and "just under critical" are not
    words = [m for m in re.finditer(r"\b(critical|elevated|nominal)\b", seg, re.I)
             if not re.match(r"\s+(?:\w+\s+)?(?:events?|additions?|ones|threshold|cluster|pairs?|list)\b",
                             seg[m.end():], re.I)
             and not re.search(r"\b(?:under|below|near|above|the|only|top|new|next|highest|other)\s+\**$",
                               seg[:m.start()], re.I)]
    for k, m in enumerate(words):
        said = m[1].lower()
        if k < len(words) - 1 and _NEXT_IS_ARROW.match(seg, m.end()):
            was = [facts.before.get(e["id"], (None,))[0] for e in group]
            ok = said != words[k + 1][1].lower() and any(
                said in e["levels"] if w in (None, e["level"]) else said == w
                for e, w in zip(group, was))
            add("level", m, ok, f"level {was[0] or ev['level']} before the last refresh")
            continue
        past = k < len(words) - 1 or _PAST.search(seg[:m.start()])
        if past and ev["tca"] <= facts.end:         # resolved: "was critical" is its last level
            past = False
        add("level", m, any(said in (e["levels"] if past else {e["level"]})
                            for e in group), f"level {ev['level']}")
    return out + _status_claims(seg, a, [o for e in group for o in e["objects"]])


# --- totals --------------------------------------------------------------------------------------

_WHOLE = (r"(?=(?: (?:events?|conj\w*|passes))?\**\s*(?:$|[.,;:|·/()\n]|and\b|&|active\b|now\b"
          r"|right now\b|out of\b|on the board\b|are active\b))")
_TOTALS = (
    ("open approaches", r"({n})\**\s+(?:open approach(?:es)?|approach alerts?)\b"),
    ("open approaches", r"\bapproach(?:es| alerts?)?:\**\s+\**({d})\**\s+open\b"),
    ("decision", r"\b(?:operators?|someone|somebody) can act(?: on)?\b[^\w\n]{0,6}({d})\b"),
    ("decision", r"({n})(?: critical)?(?: events?| approaches)?\b[^.;:\n\d]{0,70}?"
                 r"\b(?:operators?|someone|somebody|you) (?:who )?can act\b"),
    ("nobody", r"\b(?:nobody|no one) can act(?: on)?\b[^\w\n]{0,6}({d})\b"),
    ("nobody", r"({n})(?: critical)?(?: events?| others?)?\b[^.;:\n\d]{0,30}?"
               r"\bonly (?:dead|debris|derelict)"),
    ("nobody", r"\b(?:debris|dead|derelict)\b[^.;\n\d]{0,60}?\bonly\b[^\w\n]{0,6}({d})\b"),
    ("steerable", r"({n})(?: critical)?(?: events?)?\b[^.;:\n\d]{0,60}?\bcan steer\b"),
    ("orbit changes", r"({n})\**\s+(?:possible |recorded )?(?:orbit changes?|man(?:eu|oeu)vers?"
                      r"(?: candidates?| signatures?)?)\b"),
    ("orbit satellites", r"\b(?:orbit changes?|candidates?|signatures?|man(?:eu|oeu)vers?)"
                         r" (?:on|across|by|from|for) \**({n})\s+satellites?\b"),
    ("resolved critical", r"({n})\**\s+criticals?(?: events?)?(?: have| has)?(?: been)?"
                          r" (?:resolved|cleared|closed|passed)\b"),
    ("resolved critical", r"({n})\**\s+former criticals?\b"),
    ("resolved critical", r"\bresolved:\**\s+\**({d})\**\s+criticals?\b"),
    ("level changes", r"\ball \**({n})\**(?:[ -](?:risk|level))* changes\b"),
    ("level changes", r"\b(?:level|risk)[- ]changes:\**\s+\**({d})\b"),
    ("new", r"({n})\**\s+(?:conj\w*|events?) (?:are|were) new\b"),
    ("new", r"(?:\bnew:\s+|\brun added )\**({d})\b(?!\**\s+(?:new )?(?:critical|elevated))"),
    ("new messages", r"\bnew\b[^.;\n\d]{0,40}?\b({d})[- ]CDMs?\b"),
    ("resolved", r"(?:\bresolved:\s+|\bcleared )\**({d})\b"),
    ("active", r"({n})\**\s+(?:conj\w*|events?) (?:are )?active\b"),
    ("new critical|critical", r"\bnew(?: events?| conj\w*)?\b[^.;\n\d]{0,14}?\b({n})\**\s+"
                              r"(?:of them |of which |are |were )*critical\b"
                              r"(?!(?: events?)?(?: have| has)? (?:closed|cleared|resolved|passed))"),
    ("new elevated|elevated", r"\bnew events?\b[^.;\n]{0,50}?\b({n})\**\s+"
                              r"(?:of them |of which |are |were )*elevated\b"),
    ("decision", r"({n})(?: critical(?: events?)?)?[^.;\n\d]{0,24}?\bneeds? (?:a|someone's) decision"),
    ("decision", r"needs? a decision:? \**({n})"),
    ("nobody", r"({n})(?: critical(?: events?)?)?[^.;\n\d]{0,30}?\b(?:nobody|no one)\b"),
    ("new critical", r"({n})\**\s+new\s+critical\b"),
    ("new elevated", r"({n})\**\s+new\s+elevated\b"),
    ("to critical", r"({n})\**\s+(?:new |fresh |events? )?(?:were |was )?"
                    r"(?:escalat\w+|upgrad\w+|rose|moved up)(?: up)? to critical\b"),
    ("to nominal", r"({n})\**\s+(?:events? )?(?:were |was )?(?:de-?escalat\w+|downgrad\w+"
                   r"|dropped|fell|moved down)(?: down)?(?: from elevated)? to nominal\b"),
    ("critical", rf"({{n}})\**\s+(?:are |rated |events? )?critical\b{_WHOLE}"),
    ("critical", rf"\bcritical:?\**\s+\**({{d}})\b(?!\s*(?:m|km)\b)"),
    ("elevated", rf"({{n}})\**\s+(?:are |rated |events? )?elevated\b{_WHOLE}"),
    ("elevated", rf"\belevated:?\**\s+\**({{d}})\b(?!\s*(?:m|km)\b)"),
    ("active", r"({n})\**\s+active\b(?! payload| satellite| spacecraft)"),
    ("active", r"\bactive(?: conj\w*| events?)?:?\**\s+\**({d})\b"),
    ("tracked", r"({n})\**\s+(?:tracked|catalog(?:ed|ued)?|objects?)\b"),
    ("tracked", r"\bcatalog:?\s+(?:holds\s+)?\**({d})\b"),
    ("new", r"({n})\**\s+new\b(?! critical| elevated| Starlink)"),
    ("level changes", r"({n})\**\s+(?:level|risk)[- ]changes?\b"),
    ("down|to nominal", r"({n})\**\s+(?:events? )?(?:were |was )?(?:de-?escalat\w+|downgrad\w+)(?! to\b)"),
    ("up|to critical", r"({n})\**\s+(?:events? )?(?:were |was )?(?:escalat\w+|upgrad\w+)(?! to\b)"),
    ("resolved", r"({n})\**\s+(?:events? )?(?:were |was |are |have |has )?resolved\b(?!\s+critical)"),
)
_TOTAL_NAMES = {
    "decision": "critical events someone can act on", "nobody": "critical events nobody can act on",
    "active": "active events", "tracked": "tracked objects", "critical": "critical events",
    "elevated": "elevated events", "new": "new events", "new critical": "new critical events",
    "new elevated": "new elevated events", "resolved": "resolved events",
    "down": "events that dropped a level", "up": "events that rose a level",
    "to critical": "events that rose to critical", "to nominal": "events that dropped to nominal",
    "steerable": "critical events with a satellite that steers",
    "resolved critical": "critical events that resolved",
    "new messages": "messages for a new event", "open approaches": "open approach alerts",
    "orbit satellites": "satellites that changed orbit"}
# "8 critical among displayed", "all 25 changes in the sample"
_OF_A_LIST = re.compile(r"[^.;\n\d]{0,40}?\b(?:displayed|shown|listed|sample\w*)\b", re.I)
# "170 new events (2 critical, 8 elevated)" and "since run 12: 3 critical" count a part
_PART_OF = re.compile(r"\b(?:new|since|resolved|changes?|including|incl\.?|top|led by|of which)\b"
                      r"[^.\n]*$", re.I)


# "OBJECT AV has 3 new elevated events", "moved up to elevated: 7", "the remaining 14"
_NOT_THE_TOTAL = re.compile(r"\b(?:has|have|had|with|in|on|to|from|for|remaining|another|other|just|(?<!out )of"
                            r"|between|newly-?|one of|next|only)\s*\**$", re.I)


_MOVES = ("up", "down", "to critical", "to nominal")
# "Object L and Starlink 35007 escalated": the number belongs to a name
_NAME_BEFORE = re.compile(r"\b(?!(?:New|All|Also|Another|Run|The|And|Then)\b)[A-Z][\w-]*\s+$")


def _said(value: float, lo: int, hi: int) -> bool:
    """Is a spoken count right? Round figures may be rounded: 7,447 is "seven
    thousand four hundred", 33,156 is "thirty-three thousand"."""
    unit = 1000 if value % 1000 == 0 else 100 if value % 100 == 0 else 0
    if value < 1000 or not unit:
        return lo <= value <= hi
    return lo - unit < value <= hi + unit / 2


def _total_claims(facts: Facts, text: str, spoken: bool) -> list[Claim]:
    number = rf"{NOT_IN_WORD}{NUM}" + (rf"|\b{_NUMBER_WORDS}" if spoken else "")
    out: list[Claim] = []
    known = {**{k: [v] for k, v in facts.totals().items()},
             **{k: [(v, v)] for k, v in facts.changes().items()}}
    for keys, pat in _TOTALS:
        key = keys.split("|")[0]
        for m in re.finditer(pat.replace("{n}", number).replace("{d}", NUM), text, re.I):
            a, b, raw = m.start(1), m.end(1), m[1]
            if key.startswith("orbit"):
                known.update(facts.orbit_totals())      # slow to count: only when asked
            if (key not in known and key != "new messages") or any(
                    c.start < b and a < c.end for c in out):
                continue
            if (_OF_A_LIST.match(text, b) or key in ("critical", "elevated", "active")
                    and _PART_OF.search(text[:a])):
                continue
            value = _num(raw) if raw[0].isdigit() else _words_to_int(raw)
            heading = key in ("nobody", "decision") and m.start() < a     # "with debris only: 33"
            if ((key == "tracked" and value < 1000)
                    or (not heading and _NOT_THE_TOTAL.search(text[:m.start()]))
                    or (key in _MOVES and _NAME_BEFORE.search(text[:a]))
                    or (key != "tracked" and raw.isdigit() and len(raw) > 5)
                    or (value < 2 and not raw[0].isdigit() and key != "open approaches")):
                continue
            if key == "new messages":
                known[key] = [facts.new_messages()]
            spans = [s for k in keys.split("|") for s in known.get(k, ())]
            ok = any(_said(value, *s) if spoken else s[0] <= value <= s[1] for s in spans)
            lo, hi = next((s for s in spans if s[0] <= value <= s[1]), spans[0])
            fact = f"{lo:,} {_TOTAL_NAMES.get(key, key)}" if lo == hi else (
                f"{lo:,} to {hi:,} {_TOTAL_NAMES.get(key, key)}")
            if key.startswith("orbit"):
                fact = (f"{spans[0][1]:,} {_TOTAL_NAMES.get(key, key)} in 7 days, "
                        f"{spans[1][1]:,} in 48 hours")
            out.append(Claim("total", raw, a, b, ok, fact))
    return out + _run_claims(facts, text, times=not spoken)


_RUN = re.compile(r"\brun\s*\(?\**#?(\d+)(?:\s*(?:→|->|–|to)\s*(?:run )?(\d+))?\b", re.I)
# a time that belongs to the data: "WATCH LOG: run 605, ingest 2026-10-23 19:27Z"
_SINCE = re.compile(r"\b(?:since|vs\.?|versus|than|after|from|previous|prior|last|compared (?:to|with))"
                    r"\s+(?:the )?[(*]*$", re.I)
_ABOUT_DATA = re.compile(r"\b(?:run \d+|ingest\w*|refresh\w*|finished|updated?|watch log)\b"
                         r"(?:(?!\b(?:TCA|about|near|around|forecast|Kp|weather)\b)[^.;\n]){0,32}$", re.I)
_DATE = re.compile(r"(?<![\w-])(20\d\d-\d\d-\d\d)(?!\d)")


def _run_claims(facts: Facts, text: str, times: bool) -> list[Claim]:
    """Refresh numbers, and the times and dates written beside them."""
    known, out = facts.changes(), []
    if "run" not in known:
        return out
    ids = (known["run"], known["previous run"])
    for m in _RUN.finditer(text):
        said = tuple(int(n) for n in m.groups() if n)
        ok = said == (ids[::-1] if len(said) == 2 else
                      ids[1:] if _SINCE.search(text[:m.start()]) else ids[:1])
        out.append(Claim("run", m.group(0), m.start(), m.end(), ok,
                         f"latest refresh is run {ids[0]}, before it run {ids[1]}"))
    for m in re.finditer(r"(?<![\w.,-])(\d+)\s*(?:→|->|to)\s*\**(\d+)\b", text):
        if (int(m[1]), int(m[2])) == ids[::-1] and not any(
                c.start < m.end() and m.start() < c.end for c in out):
            out.append(Claim("run", m.group(0), m.start(), m.end(), True,
                             f"latest refresh is run {ids[0]}, before it run {ids[1]}"))
    model, moments = facts.run_times()
    for m in re.finditer(r"\bvigil[- ](\d+\.\d+)\b", text, re.I) if model else ():
        out.append(Claim("run", m.group(0), m.start(), m.end(),
                         model == f"vigil-{m[1]}", f"risk model {model}"))
    if not times:                           # spoken times are checked with the events'
        return out
    fact = f"data from {facts.refreshed[0]}"
    for at, line in _lines(text):
        for m, day, sod in _times(line):
            if _ABOUT_DATA.search(line[:m.start()]) and not re.match(r"\s*[-–]\s*\d", line[m.end():]):
                tol = 600.0 if _ABOUT.search(line[:m.start()]) else TCA_TOLERANCE_S
                out.append(Claim("run", m.group(0), at + m.start(), at + m.end(),
                                 _time_matches(day, sod, moments, tol), fact))
        for m in _DATE.finditer(line):
            if _ABOUT_DATA.search(line[:m.start()]) and not any(
                    c.start < at + m.end() and at + m.start() < c.end for c in out):
                out.append(Claim("run", m[1], at + m.start(), at + m.end(),
                                 m[1] in {f"{t:%Y-%m-%d}" for t in moments}, fact))
    return out


def _weather_claims(facts: Facts, text: str) -> list[Claim]:
    w, out = facts.weather or {}, []
    for pat, key, label in (
            (r"\bKp(?: index)?(?: of| is| at|:)?\s*(\d(?:\.\d+)?)", "kp", "Kp now"),
            (r"\b(?:(?:forecast|fcst) (?:max(?:imum)?|peak)|max(?:imum)? forecast)(?: of| is|:)?(?: Kp)?"
             r"\s*(\d(?:\.\d+)?)", "kp_forecast_max", "highest Kp forecast")):
        if w.get(key) is None:
            continue
        for m in re.finditer(pat, text, re.I):
            ok = abs(float(m[1]) - float(w[key])) <= _half_unit(m[1]) + 0.01
            out.append(Claim("weather", m.group(0), m.start(), m.end(), ok,
                             f"{label} {w[key]:g}"))
    return out


# --- approaches and orbit changes -------------------------------------------------------------------

_SENTENCE = re.compile(r"[^.;!?\n]+(?:\.\d[^.;!?\n]*)*")
_RANGE = rf"(?<![\w.])[+−–-]?({NUM})(?:(?:\s+to\s+|[-–−]|\s[-–−]\s)[+−-]?({NUM}))?\s*"
_KM = re.compile(_RANGE + r"(?:km|kilomet(?:er|re)s?)\b(?!/)")
_DEG = re.compile(_RANGE + r"(?:°|deg(?:rees?)?\b)")
# a height, or what drag alone would do: not a change of orbit
_NOT_A_CHANGE = re.compile(r"\b(?:at|altitude|near|expected|perigee|apogee|drag(?: loss)?)(?: of)?"
                           r"\s*\(?[~≈]?\s*$", re.I)
_EXPECTED = re.compile(r"\s*(?:expected|from drag|of drag|drag|predicted|altitude|orbit radius)", re.I)
ORBIT_SIZE_KM = 6000.0              # "now 6,521 km" is the size of the orbit


def _in_range(m, values) -> bool:
    """Rounded or cut off after the last digit shown: 302.5 may be 302 or 303.
    "14-18 km" must hold a value, and may reach 20% past the values at each end."""
    lo, hi = sorted((_num(m[1]), _num(m[2] or m[1])))
    have = [abs(v) for v in values if v is not None]
    unit, slack = 2.0 * _half_unit(m[1]), _slack(m.string, m.start(), hi)
    if not any(lo - 0.51 * unit - slack <= v < hi + unit + slack for v in have):
        return False
    return not m[2] or (lo >= 0.8 * min(have) - unit - slack
                        and hi <= 1.2 * max(have) + unit + slack)


_IN_STEPS = re.compile(r"[^.;,\d]{0,20}\b(?:(?:over|in) (?:two|three|four|\d+|several) \w+"
                       r"|in total|combined|net|altogether)\b", re.I)
_UP = r"rais(?:e[sd]?|ing)|rose|rises?|rising|up(?! to\b)|climb\w*|increas\w*|higher"
_DOWN = r"lower\w*|drop\w*|fell|fall\w*|down|decreas\w*|decay\w*|los[st]\w*|sank|descen\w*"


def _direction(seg: str, m, before: str) -> int:
    """+1 raised, -1 lowered, 0 not said: from the sign, the word just before the
    figure, or the noun right after it ("a 16 km raise")."""
    sign = re.search(r"([+−–-])$", seg[:m.start(1)])
    if sign and not re.search(r"[\d±/]\s*[+−–-]$", seg[:m.start(1)]):
        return 1 if sign[1] == "+" else -1
    if re.search(r"[±/]\s*$", seg[:m.start(1)]):
        return 0
    after = re.match(rf"[\s\w()]{{0,24}}?\b(?:(?P<up>{_UP})|(?P<down>{_DOWN}))\b", seg[m.end():], re.I)
    said = {("up" if re.fullmatch(_UP, w, re.I) else "down")
            for w in re.findall(rf"\b(?:{_UP}|{_DOWN})\b", before, re.I)}
    if len(said) == 1:
        return 1 if said == {"up"} else -1
    if not said and after:
        return 1 if after["up"] else -1
    return 0


_NUMBERED = re.compile(r"\b([A-Z]{3,})[A-Z]*[\s-]{1,2}[A-Z]{0,2}\d+\b")


def _approach_claims(facts: Facts, at: int, line: str) -> list[Claim]:
    """Distances, angles and times in a line about one approach alert."""
    known = facts.approaches()
    ref, out = _APPROACH.search(line), []
    if ref:
        hit = next((a for a in known if a["id"] == int(ref[1])), None)
        out.append(Claim("approach", ref.group(0), at + ref.start(), at + ref.end(),
                         hit is not None,
                         f"{hit['mover']['name']} near {hit['target']['name']}" if hit
                         else "no such approach alert"))
    else:
        hit = next((a for a in known if _find_name(a["mover"]["name"], line)
                    and _find_name(a["target"]["name"], line)), None)
    if hit is None:
        return out
    pair = [hit["mover"], hit["target"]]
    both = f"approach A{hit['id']}: " + " and ".join(o["name"] for o in pair)
    places = [_find_name(o["name"], line) for o in pair]
    out += [Claim("name", line[x:y], at + x, at + y, True, both) for x, y in filter(None, places)]
    if None in places:                  # is another satellite named in its place?
        missing = [o["name"] for o, p in zip(pair, places) if p is None]
        for m in _NUMBERED.finditer(line, ref.end() if ref else 0):
            if not any(p and p[0] < m.end() and m.start() < p[1] for p in places) \
                    and m[1] in facts.names()[0] and not any(_could_be(m[0], n) for n in missing):
                out.append(Claim("name", m[0], at + m.start(), at + m.end(), False, both))
                break
    blocks = [hit["before"], hit["after"], hit["latest"] or {}]
    km = [hit["closest_km"], hit["delta_sma_km"]] + [
        b.get(k) for b in blocks
        for k in ("height_km", "along_km", "range_km", "next72_min_km", "drift_km_day")]
    deg = [hit["delta_inc_deg"]] + [b.get("plane_deg") for b in blocks]
    now = hit["latest"] or hit["after"]
    fact = (f"{abs(now.get('range_km') or now.get('along_km') or 0):,.0f} km apart, "
            f"planes {now.get('plane_deg') or 0:.2f}° apart")
    for pat, values in ((_KM, km), (_DEG, deg)):
        for m in pat.finditer(line):
            out.append(Claim("approach", m.group(0), at + m.start(), at + m.end(),
                             _in_range(m, values), fact))
    when = [_dt(x) for x in (hit["maneuver_at"], hit["detected_at"], hit["closest_at"],
                             (hit["latest"] or {}).get("next72_min_at")) if x]
    for m, day, sod in _times(line):
        out.append(Claim("approach", m.group(0), at + m.start(), at + m.end(),
                         _time_matches(day, sod, when), f"orbit change {_when(hit['maneuver_at'])}"))
    return out + _status_claims(line, at, pair)


def _named(families: dict, seg: str) -> list[tuple[int, int, list]]:
    """(start, end, [(satellite, its changes)]) for each family named in `seg`;
    "WGS F4" beats "WGS" where both could be read."""
    out: list[tuple[int, int, list]] = []
    for family, numbers in sorted(families.items(), key=lambda f: -len(f[0])):
        words = r"[^A-Za-z0-9\n]{0,3}".join(map(re.escape, re.findall(r"[A-Z0-9]+", family)))
        for m in re.finditer(rf"(?<![A-Za-z0-9]){words}(?![A-Za-z])", seg, re.I):
            listed = _NUMBER_LIST.match(seg, m.end())
            if listed and (listed[1] in numbers or not re.fullmatch(r"\d{5,}", listed[1])):
                chosen = _members(numbers, listed[1])       # else a catalog number
            else:
                chosen = list(numbers) if len(family) > 2 else []
            end = listed.end() if listed else m.end()
            if not any(a < end and m.start() < b for a, b, _ in out):
                out.append((m.start(), end,
                            [(f"{family} {n}".strip(), numbers[n]) for n in chosen]))
    return sorted(out, key=lambda x: x[0])


def _orbit_claims(facts: Facts, at: int, line: str) -> list[Claim]:
    """Height and tilt changes: each figure against the satellites named just
    before it ("MMS 1-4 raised 24-30 km, then lowered 12 km")."""
    out: list[Claim] = []
    upper = line.upper()
    present = {f: n for f, n in facts.orbit_changes().items()
               if len(f) > 1 and re.split(r"[^A-Z0-9]", f)[0] in upper}
    for part in _SENTENCE.finditer(line) if present else ():
        seg, names, group, done = part.group(0), None, [], 0
        for m, k, unit in sorted([(m, 0, "km") for m in _KM.finditer(seg)]
                                 + [(m, 1, "°") for m in _DEG.finditer(seg)],
                                 key=lambda f: f[0].start()):
            names = _named(present, seg) if names is None else names
            near_by = [g for a, b, g in names if done <= a < m.start()]
            between, done = seg[done:m.start()], m.end()
            short = re.search(r"(?:^|[\s,/])-(\d{1,5})\b", between)
            if near_by:
                group = [x for g in near_by for x in g] if all(near_by) else []
            elif short and group:           # "QIANFAN-185 +16 km, -230 +15 km"
                family = group[0][0].rsplit(" ", 1)[0]
                changes = present.get(family, {}).get(short[1])
                group = [(f"{family} {short[1]}", changes)] if changes else []
            elif re.search(r"[A-Z]{2,}[\w-]*[\s-]?[A-Z]?\d", between):
                group = []                  # a satellite with no recorded change
            if (not 0 < len(group) <= MAX_NAMED or _EXPECTED.match(seg, m.end())
                    or _NOT_A_CHANGE.search(seg[:m.start()])):
                continue
            if _IN_STEPS.match(seg, m.end()):
                continue                    # a sum of changes: left unchecked
            signed = m.start() and seg[m.start() - 1] in "+−–-" or m[0][0] in "+−–-"
            way = _direction(seg, m, between) if unit == "km" or signed else 0
            values = [x[k] for _, changes in group for x in changes
                      if x[k] is not None and x[k] * way >= 0]
            if not values:
                if way:
                    out.append(Claim(
                        "orbit", m.group(0), at + part.start() + m.start(),
                        at + part.start() + m.end(), False,
                        f"{group[0][0]} only went the other way"))
                continue
            if _num(m[1]) >= ORBIT_SIZE_KM > max(map(abs, values)):
                continue
            near = min(values, key=lambda v: abs(abs(v) - _num(m[1])))
            label = ", ".join(n for n, _ in group[:4])
            out.append(Claim("orbit", m.group(0), at + part.start() + m.start(),
                             at + part.start() + m.end(), _in_range(m, values),
                             f"nearest change recorded for {label}: {near:+.2f} {unit}"))
    return out


# --- the whole entry -------------------------------------------------------------------------------

# every number a reader would take as a fact: not the "72 h" every log repeats
_FIGURE = re.compile(rf"{_SCI.pattern}|{NOT_IN_WORD}{NUM}(?![\w]|[.:,-]\d)"
                     r"(?:\s*(?:km/s|m/s|km|m|°|%|deg|meters?|metres?|CDMs?)(?![\w/]))?", re.I)
_WINDOW = re.compile(r"(?:72|48|seventy-two|forty-eight)[- ]?h(?:ours?|rs?)?\b"
                     r"|(?:7|seven)[- ]days?\b", re.I)


def _unchecked(text: str, claims: list[Claim], spoken: bool = False) -> list[list[int]]:
    """[[start, end], ...] of the numbers no check covers; in spoken text also
    the spelled-out ones from two up."""
    times = [m for m, _, _ in _times(text, limits=True)]
    found = times + [m for m in _FIGURE.finditer(text) if not any(
        t.start() < m.end() and m.start() < t.end() for t in times)] + [
        m for m in re.finditer(rf"\b{_NUMBER_WORDS}\b", text if spoken else "", re.I)
        if _words_to_int(m[0]) > 1]
    return sorted([m.start(), m.end()] for m in found
                  if not _WINDOW.match(text, m.start())
                  and not any(c.start < m.end() and m.start() < c.end for c in claims))


_MOVED = re.compile(r"\b(?:man(?:eu|oeu)v\w+|(?:raised|lowered|dropped) (?:its|their|the) orbits?"
                    r"|orbit (?:changes?|raises?)|element (?:jumps?|changes?))\b", re.I)
_EVENT_TALK = re.compile(r"\b(?:critical|elevated|nominal|probabilit\w+|Pc|meters?|metres?|passe[sd]|pass"
                         r"|closest|against|versus|vs)\b", re.I)


def _moved_claims(facts: Facts, text: str, taken: list[Claim]) -> list[Claim]:
    """Satellites in a sentence about maneuvers must have a recorded orbit change."""
    words, _ = facts.names()
    out = []
    for s in _SENTENCE.finditer(text):
        part = s.group(0)
        if not _MOVED.search(part) or _EVENT_TALK.search(part):
            continue
        changed = [" " + " ".join(re.findall(r"[A-Z]+|\d+", f"{f} {n}")) + " "
                   for f, numbers in facts.orbit_changes().items() for n in numbers]
        for m in re.finditer(r"\b([A-Za-z]{2,}(?: [A-Z])?)[\s-]{0,2}(\d{1,5})\b(?!\s*(?:km|h|days?|deg|%|°))", part):
            if m[2] not in words.get(m[1].split()[0].upper(), ()):
                continue                    # not how a satellite is named
            said = " ".join(re.findall(r"[A-Z]+|\d+", m[0].upper()))
            if not any(f" {said} " in full for full in changed) and not any(c.start < s.start() + m.end() and s.start() + m.start() < c.end
                                     for c in taken):
                out.append(Claim("orbit", m[0], s.start() + m.start(), s.start() + m.end(), False,
                                 "no orbit change recorded for it"))
    return out


_NAMED_NUMBER = re.compile(r"\b([A-Za-z]{2,})[\s-]{1,2}(?=\d)")
_CATALOG_NUMBER = re.compile(r"(?<![\w#.,:-])(\d{3,6})(?![\w.,:-]*\d)")


def _name_claims(facts: Facts, text: str, taken: list[Claim]) -> list[Claim]:
    """Numbered satellites named outside an event: "MMS 1-4", "EXPRESS 80",
    "TBA 87245". Those in the catalog are confirmed; the rest stay unchecked."""
    words, numbers = facts.names()
    out = []
    for m in _NAMED_NUMBER.finditer(text):
        known = words.get(m[1].upper())
        listed = _NUMBER_LIST.match(text, m.end()) if known else None
        if not listed or not listed[1] or re.match(
                r"\s*(?:km|m|deg|°|%|percent|new|critical|elevated|events?)\b", text[listed.end():]):
            continue
        tokens = re.findall(r"\d+", listed[1])
        end = listed.end() + re.match(r"[A-Z]{0,2}(?![A-Za-z])", text[listed.end():] + " ").end() \
            if re.match(r"[A-Z]{0,2}(?![A-Za-z])", text[listed.end():] + " ") else listed.end()
        if tokens and all(t in known for t in tokens):
            out.append(Claim("name", text[m.start():end], m.start(), end,
                             True, "in the satellite catalog"))
    for m in _CATALOG_NUMBER.finditer(text):
        name = numbers.get(m[1])
        word = re.findall(r"[A-Za-z]{2,}", name or "")[:1]
        if word and re.search(rf"\b{word[0]}\b", text[max(0, m.start() - 40):m.start()], re.I):
            out.append(Claim("name", m[1], m.start(), m.end(), True,
                             f"catalog number of {name}"))
    return [c for c in out if not any(o.start < c.end and c.start < o.end for o in taken)]


def _lines(text: str):
    at = 0
    for line in text.split("\n"):
        yield at, line
        at += len(line) + 1


def _tidy(claims: list[Claim]) -> list[Claim]:
    """Reading order, one claim per stretch of text (the longest reading)."""
    out: list[Claim] = []
    for c in sorted(claims, key=lambda c: (c.start, c.start - c.end)):
        if not any(o.start < c.end and c.start < o.end for o in out):
            out.append(c)
    return out


def _listed_as(facts: Facts, text: str, at: int, event_id: int, claims: list[Claim]) -> list[Claim]:
    """An event listed as resolved, new or downgraded must be one of those."""
    ev, head = facts.event(event_id), claims[0]
    clause = re.split(r"[.;]\s", text[text.rfind("\n", 0, at) + 1:at])[-1]
    if ev and head.ok:
        facts.changes()
        over = re.search(r"\bresolved\b", clause) or re.match(r"\**\s+resolved\b", text[head.end:])
        wrong = None
        if over and ev["tca"] > facts.end:
            wrong = f"not resolved: closest approach {_when(ev['tca'])}"
        elif over and re.search(r"\bcritical", clause) and "critical" not in ev["levels"]:
            wrong = "resolved, but it was never critical"
        elif re.search(r"\b(?:dropped|downgraded|de-escalated)\b", clause) and not over \
                and facts.moved and event_id not in facts.moved["down"] | facts.moved["resolved"]:
            wrong = "its level did not go down in the last refresh"
        if wrong:
            head.ok, head.fact = False, wrong
    return claims


def check_summary(facts: Facts, text: str) -> list[Claim]:
    """Every checkable statement in the written log, in reading order."""
    claims: list[Claim] = []
    rest = list(text)                       # the text without its event descriptions
    by_line: dict[int, list[dict]] = {}     # line number -> the events it describes
    for a, b, ids in _event_spans(facts, text):
        claims += _listed_as(facts, text, a, ids[0], _event_claims(facts, text, a, b, ids))
        rest[a:b] = " " * (b - a)
        ev = facts.event(ids[0])
        by_line.setdefault(text.count("\n", 0, a), []).extend([ev] if ev else [])
    rest = "".join(rest)
    for at, line in _lines(rest):
        about = _approach_claims(facts, at, line)
        claims += about or _orbit_claims(facts, at, line)
    claims += _total_claims(facts, rest, spoken=False) + _weather_claims(facts, rest)
    for m in re.finditer(r"\bTCAs?\b[^.;\n]{0,20}?(?=\d)", rest):
        line_end = rest.find("\n", m.end())
        span = rest[m.end():line_end if line_end >= 0 else len(rest)]
        times = list(_times(span, limits=True))[:2]
        if len(times) < 2 or not re.fullmatch(r"\s*(?:to|and|through|until|[–-])\s*",
                                              span[times[0][0].end():times[1][0].start()]):
            continue
        critical = facts.critical_times()
        for t, day, sod in times:
            hit = next((i for i, x in critical.items() if _time_matches(day, sod, [x])), None)
            if hit is not None:             # no match proves nothing: it may be about others
                claims.append(Claim("tca", t[0], m.end() + t.start(), m.end() + t.end(), True,
                                    f"closest approach of critical event #{hit}"))
    fits = {"unseen": lambda who: who != "steer", "nobody": lambda who: who == "nobody",
            "someone": lambda who: who != "nobody"}
    # lines that count events by who can act: "36 critical events nobody can act on"
    counted = {rest.count("\n", 0, c.start) for c in claims
               if c.kind == "total" and c.fact.endswith(_WHO_COUNTS)}
    for key, fit in fits.items():
        for m in _SAYS[key].finditer(rest):
            if any(c.start < m.end() and m.start() < c.end for c in claims):
                continue
            about = _events_meant(rest, m, by_line, counted)
            if about:
                e = next((e for e in about if not fit(e["who"])), about[0])
                claims.append(Claim("status", m.group(0), m.start(), m.end(), fit(e["who"]),
                                    f"#{e['id']} " + _WHO[e["who"]]))
    claims += _moved_claims(facts, rest, claims)
    return _tidy(claims + _name_claims(facts, text, claims))


_WHO = {"steer": "involves a satellite that steers", "operator": "involves a working satellite",
        "nobody": "does not involve a working satellite"}


_WHO_COUNTS = (_TOTAL_NAMES["decision"], _TOTAL_NAMES["nobody"])


def _events_meant(text: str, m, by_line: dict[int, list[dict]],
                  counted: frozenset | set = frozenset()) -> list[dict]:
    """The critical events a remark like "nobody can act" is about: the list right
    below it when it is a heading, else the list right above it. A count with no
    list of its own ("36 critical events nobody can act on.", on a line in
    `counted`) is about neither: the number is checked as a total, and the list
    above it belongs to another heading."""
    line = text.count("\n", 0, m.start())
    if line in by_line:                     # "nobody can act on 33; the top one is #12"
        return [e for e in by_line[line] if e["level"] == "critical"]
    tail = text[m.end():].split("\n")[0]
    step = 1 if re.fullmatch(r"[^.;]{0,30}:?\**\s*|[^;]{0,60}:\**\s*", tail) \
        and line + 1 in by_line else -1
    if step < 0 and line in counted:
        return []
    k, out, rows = line + step, [], text.split("\n")
    while k in by_line and not any(_SAYS[w].search(rows[k]) for w in ("nobody", "someone")):
        out += by_line[k]
        k += step
    return [e for e in out if e["level"] == "critical"]


# "Iridium 28 debris versus a Cosmos 970 fragment": what may stand between the two
_VERSUS = re.compile(r"(?: (?:debris|DEB|fragments?|pieces?|rocket body|R/B|body|stage))?,?\s+"
                     r"(?:(?:will )?pass(?:es|ing)?|versus|vs\.?|against|meets|and|with)\s+"
                     r"(?:an? |the |another )?", re.I)
_HANDOVER = re.compile(r"\s*(?:change of watch|watch (?:handover|change|log|update|brief\w*)"
                       r"|handover|good \w+)\b|\b(?:fresh|as of|ingest\w*|refresh\w*)\b", re.I)


def _about(events: list[dict], sentence: str, names: dict) -> tuple[list[dict], list[Claim]]:
    """The events a spoken sentence is about, and whether the two objects it
    sets against each other do meet. Nothing named: every event in the log."""
    numbers = {int(n) for n in re.findall(r"(?<![\d.,])\d{4,9}(?![\d.,])", sentence)}
    told = [e for e in events if e["id"] in numbers]
    if told:
        return told, []
    where = {}                              # object name -> its place in the sentence
    for name in {o["name"] for e in events for o in e["objects"]}:
        hit = _said_name(name, sentence)
        if hit:
            where[name] = hit
    named = [e for e in events if any(o["name"] in where for o in e["objects"])]
    both = [e for e in named if all(o["name"] in where for o in e["objects"])]
    claims = []
    for (x, y) in set(where.values()):
        m = _VERSUS.match(sentence, y)
        for (x2, y2) in set(where.values()) if m else ():
            if x2 != m.end():
                continue
            pairs = [e for e in named if {where.get(o["name"]) for o in e["objects"]}
                     >= {(x, y), (x2, y2)}]
            if pairs or not re.search(r"\band\s", m[0], re.I):     # "and" may only list them
                claims.append(Claim(
                    "name", sentence[x:y2], x, y2, bool(pairs),
                    f"event #{pairs[0]['id']}" if pairs else "not the two objects of one event"))
    if not named:
        for m in re.finditer(r"\b([A-Z][A-Za-z]+)[\s-]{1,2}(\d+)(?=\b|[A-Z]\b)", sentence):
            if m[2] in names.get(m[1].upper(), ()):
                claims.append(Claim("name", m[0], m.start(), m.end(), False,
                                    "in none of the events this log describes"))
    covered = {o["name"] for e in both for o in e["objects"]}
    more = [e for e in named if e not in both
            and any(o["name"] in where and o["name"] not in covered for o in e["objects"])]
    return both + more or events, claims


def _one_event(part: str, about: list[dict]) -> tuple[int, str] | None:
    """A distance or probability that belongs to another event than the time in
    the same phrase: (where, what the event at that time has). "Two fragments
    pass 34 meters apart at 15:27 UTC" must be true of one event."""
    times = [(m, d, s) for m, d, s in _times(part) if s >= 0]
    miss = [m for m in re.finditer(rf"{NOT_IN_WORD}({NUM})\s*(?:meters?|metres?|m)\b(?!/)", part)
            if not _LIMIT_KM.search(part[:m.start()])]
    if len(times) != 1 or len(miss) != 1 or len(about) < 2:
        return None
    (m, day, sod), far = times[0], miss[0]
    between = part[min(m.end(), far.end()):max(m.start(), far.start())]
    if len(between) > 60 or re.search(r"\b(?:and|while|but|then|next|followed)\b", between):
        return None                         # may be two events in one sentence
    then = [e for e in about if _time_matches(day, sod, [_dt(e["tca"])])]
    if not then or any(_hits(_num(far[1]), _half_unit(far[1]) + 0.5,
                             [x["miss"] for x in e["messages"]]) for e in then):
        return None
    return far.start(), (f"event #{then[0]['id']} is the one at that time, with a miss of "
                         f"{then[0]['current'][-1]['miss']:,.0f} m")


def check_spoken(facts: Facts, text: str, summary: str) -> list[Claim]:
    """The spoken version may only repeat what the written log is about, and what
    one sentence says about an event must all be true of that event."""
    events = list({e["id"]: e for e in (
        facts.event(i[0]) for _, _, i in _event_spans(facts, summary)) if e}.values())
    claims = _total_claims(facts, text, spoken=True) + _weather_claims(facts, text)
    # "change of watch, 19:21 UTC": the log's own time, or its data's
    own, t, until = [], _dt(facts.refreshed[0]), _dt(facts.end)
    while t <= until:
        own.append(t)
        t += timedelta(seconds=TCA_TOLERANCE_S)
    for s in _SENTENCE.finditer(text):
        part, at = s.group(0), s.start()
        claims += _approach_claims(facts, at, part)
        if not events:
            continue
        values = _times(part) or _probabilities(part)
        stray = facts.names()[0] if any(True for _ in values) and not _MOVED.search(part) else {}
        about, pairs = _about(events, part, stray)
        claims += [Claim(c.kind, c.text, at + c.start, at + c.end, c.ok, c.fact) for c in pairs]
        label = ", ".join(f"#{e['id']}" for e in about[:4]) + (", ..." if len(about) > 4 else "")

        def held(x, y, value, tol, now, ever) -> bool:
            was = _PAST.search(part[:x]) or _NEXT_IS_ARROW.match(part, y)
            return _hits(value, tol, now) or bool(was) and _hits(value, tol, ever)

        for m in re.finditer(rf"{NOT_IN_WORD}({NUM})\s*(?:meters?|metres?|m)\b(?!/)", part):
            if not _LIMIT_KM.search(part[:m.start()]):
                claims.append(Claim(
                    "miss", m.group(0), at + m.start(), at + m.end(),
                    held(m.start(), m.end(), _num(m[1]), _half_unit(m[1]) + 0.5,
                         [x["miss"] for e in about for x in e["current"]],
                         [x["miss"] for e in about for x in e["messages"]]),
                    f"miss distance of event {label}"))
        for x, y, value, tol in _probabilities(part):
            claims.append(Claim(
                "pc", part[x:y], at + x, at + y,
                held(x, y, value, tol, [p for e in about for p in e["pcs"]],
                     [p for e in about for p in e["every_pc"]]),
                f"collision chance of event {label}"))
        when = [] if _HANDOVER.match(part) or (about is events and _HANDOVER.search(part)) else [
            _dt(e["tca"]) for e in about]
        when += own if about is events else []
        together = _one_event(part, about)
        when += [_dt(a[k]) for a in facts.approaches() if _find_name(a["mover"]["name"], part)
                 for k in ("maneuver_at", "closest_at") if a[k]]
        for m, day, sod in _times(part):
            claims.append(Claim("tca", m.group(0), at + m.start(), at + m.end(),
                                _time_matches(day, sod, when), f"closest approach of event {label}"))
        for c in claims if together else ():
            if c.start == at + together[0] and c.ok:
                c.ok, c.fact = False, together[1]
        first = next((e for e in events if any(_find_name(o["name"], part)
                                               for o in e["objects"])), None)
        if first:                           # "ORBCOMM FM 3, an active payload"
            claims += _status_claims(part, at, first["objects"])
    claims += _moved_claims(facts, text, claims)
    return _tidy(claims + _name_claims(facts, text, claims))


def check(facts: Facts, summary: str, spoken: str) -> dict:
    """The stored result: counts plus every claim, for the pages to mark up."""
    written, said = check_summary(facts, summary), check_spoken(facts, spoken, summary)
    every = written + said
    loose = _unchecked(summary, written), _unchecked(spoken, said, spoken=True)
    return {
        "checked": len(every), "ok": sum(c.ok for c in every),
        "wrong": sum(not c.ok for c in every),
        "unchecked": len(loose[0]) + len(loose[1]),
        "loose": loose[0], "spoken_loose": loose[1],
        "data_until": facts.end,
        "claims": [asdict(c) for c in written],
        "spoken_claims": [asdict(c) for c in said],
    }


def loose_numbers(result: dict, summary: str, spoken: str) -> list[str]:
    """Each number no check covered, with the words around it."""
    out = []
    for where, text, spans in (("summary_md", summary, result["loose"]),
                               ("spoken", spoken, result["spoken_loose"])):
        for a, b in spans:
            lead = text[max(0, a - 30):a].split("\n")[-1].lstrip("*- ")
            tail = text[b:b + 30].split("\n")[0]
            out.append(f'{where}: "{text[a:b]}" in "{lead}{text[a:b]}{tail}"')
    return out


def problems(result: dict) -> list[str]:
    """One plain line per wrong statement, to send back to the model."""
    return [f'{where}: "{c["text"]}" is wrong. The database says: {c["fact"]}.'
            for where, key in (("summary_md", "claims"), ("spoken", "spoken_claims"))
            for c in result[key] if not c["ok"]]
