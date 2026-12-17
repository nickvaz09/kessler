"""Fact-check for AI watch logs: every figure and status word against the database.

A language model writes the log, so the log can be wrong in ways that read
perfectly well. This module is the other half of the job and contains no AI. It
finds the statements in the text with fixed patterns, looks each one up in
Kessler's own tables, and says which ones hold:

    event      "#5417" exists, and the names beside it are its two objects
    miss, speed, pc, tca, level, cdms      against that event's latest messages
    total      critical, elevated, active, tracked, new, resolved, level changes
    status     "active payload", "derelict", "nobody can steer" against the
               satellite catalog and each satellite's own orbit changes
    orbit      "raised by 12 km" against the recorded orbit changes
    approach   distances and times against the approach alert
    weather    Kp against the NOAA feed (live entries only)

service.watch_pass() sends the wrong ones back to the model with the database's
value, up to two rounds, and stores the result beside the entry. Anything still
wrong is marked as wrong on every page that shows the log.

What this can't do: judge advice, tone or emphasis, or notice what the log left
out. Figures it doesn't recognise are counted as unchecked, not as correct.
scripts/validation/ai_logs.py measures how many planted errors it catches.
"""
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"
TCA_TOLERANCE_S = 120.0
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
                    "decision": len(crit) - crit.count("nobody")})
            n = self.tracked or self.conn.execute(
                "SELECT COUNT(*) FROM satellites").fetchone()[0]
            self._totals = {k: tuple(sorted((sides[0][k], sides[1][k]))) for k in sides[0]}
            self._totals["tracked"] = (n, n)
        return self._totals

    def changes(self) -> dict[str, int]:
        """What moved between the last two finished refreshes (as /changes counts)."""
        if self._changes is None:
            runs = self.conn.execute(
                "SELECT id, started_at, finished_at FROM refresh_runs WHERE finished_at <= ?"
                " ORDER BY id DESC LIMIT 2", (self.end,)).fetchall()
            self._changes = {}
            if len(runs) == 2:
                now, since = runs[0]["finished_at"], runs[1]["finished_at"]
                a, b = self.levels(since), self.levels(now)
                moved = [(_RANK[a[i][0]], _RANK[b[i][0]]) for i in a.keys() & b.keys()
                         if a[i][0] != b[i][0]]
                new = [r[0] for r in self.conn.execute(
                    "SELECT id FROM conjunctions WHERE first_seen_at > ?"
                    " AND first_seen_at <= ?", (since, now))]
                self.refreshed = (runs[0]["started_at"], now)
                self._changes = {
                    "run": runs[0]["id"], "previous run": runs[1]["id"], "new": len(new),
                    "new critical": sum(b.get(i, ("",))[0] == "critical" for i in new),
                    "new elevated": sum(b.get(i, ("",))[0] == "elevated" for i in new),
                    "resolved": self.conn.execute(
                        "SELECT COUNT(*) FROM conjunctions WHERE first_seen_at <= ?"
                        " AND time_of_closest_approach >= ?"
                        " AND time_of_closest_approach < ?",
                        (since, since, now)).fetchone()[0],
                    "level changes": len(moved),
                    "up": sum(y > x for x, y in moved), "down": sum(y < x for x, y in moved),
                    "to critical": sum(y == 2 for _, y in moved),
                    "to nominal": sum(y == 0 for _, y in moved)}
        return self._changes

    # orbit changes, approaches ..........................................................
    def orbit_changes(self) -> dict[str, dict[str, list[tuple[float, float]]]]:
        """family -> {number: [(height change km, tilt change deg)]}, last 8 days.
        'MMS 3' is family 'MMS', number '3'; a name without a number has ''."""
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
    """'1 in 2,500' -> (4e-4, tolerance for how the 2,500 was rounded)."""
    digits, scale = m[1].replace(",", ""), _SCALE.get((m[2] or "").lower(), 1.0)
    n = float(digits) * scale
    zeros = len(digits) - len(digits.rstrip("0")) if "." not in digits else 0
    return 1.0 / n, 0.5 * 10.0 ** zeros * scale / (n * n)


_PC_PATTERNS = (
    (_SCI, lambda m: (float(m[1]) * 10.0 ** -int(m[2]),
                      _half_unit(m[1]) * 10.0 ** -int(m[2]))),
    (re.compile(rf"\b1 in ({NUM})(?: (thousand|million))?\b", re.I), _one_in),
    (re.compile(rf"({NUM}) in (?:a|one) (thousand|million|hundred)\b", re.I),
     lambda m: (_num(m[1]) / _SCALE[m[2].lower()], _half_unit(m[1]) / _SCALE[m[2].lower()])),
    (re.compile(rf"({NUM}) times (?:10|ten) to the (?:minus|negative) (\d+)\b", re.I),
     lambda m: (_num(m[1]) * 10.0 ** -int(m[2]), _half_unit(m[1]) * 10.0 ** -int(m[2]))),
)


def _probabilities(text: str):
    for pat, read in _PC_PATTERNS:
        for m in pat.finditer(text):
            yield m, *read(m)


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


def _times(text: str):
    """(match, (month, day) or None, second of the day) for every time written."""
    taken: list[tuple[int, int]] = []
    for form, pat in _TIME_PATTERNS:
        for m in pat.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            if _LIMIT.search(text[max(0, m.start() - 12):m.start()]):
                continue
            h, mi, s = (int(x or 0) for x in m.groups()[-3:])
            day = None
            if form == "md":
                day = (int(m[1]), int(m[2]))
                day = day[::-1] if day[0] > 12 else day         # "17-10" can only be 17 October
            elif form == "Md":
                day = (_MONTHS[m[1][:3].lower()], int(m[2]))
            elif form == "dM":
                day = (_MONTHS[m[2][:3].lower()], int(m[1]))
            if h < 24 and mi < 60:
                yield m, day, h * 3600 + mi * 60 + s


def _time_matches(day, sod: int, targets: list[datetime]) -> bool:
    for x in targets:
        for near in (x - timedelta(seconds=TCA_TOLERANCE_S), x,
                     x + timedelta(seconds=TCA_TOLERANCE_S)):
            if day is not None and day != (near.month, near.day):
                continue
            off = abs(x.hour * 3600 + x.minute * 60 + x.second - sod)
            if min(off, 86400 - off) <= TCA_TOLERANCE_S:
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


_PAIR = re.compile(r"([A-Z][A-Z0-9][\w()./+ -]*?)\s*(?:/|↔|⟷|\bvs\.?|\band\b|&|–|—|×)\s*"
                   r"([A-Z][\w()./+ -]*[\w)])")


def _family(name: str) -> tuple[str, str]:
    """'QIANFAN-205' -> ('QIANFAN', '205'); 'WGS F4' -> ('WGS F', '4')."""
    name = name.strip().upper()
    m = re.fullmatch(r"(.*?[A-Z])[\s-]*(\d+)", name)
    return (m[1], m[2]) if m else (name, "")


_NUMBER_LIST = re.compile(
    r"[\s-]*((?:\d+|\d*x+)(?:\s*(?:,\s*and|,|/|and|&|-|–|to)\s*(?:\d+x*|\d*x+)(?![\w.]*\s*km))*)",
    re.I)


def _members(numbers: dict, written: str) -> list[str]:
    """Which of a family's numbers '1-4', '201/205/207' or '38xxx' names."""
    out: list[str] = []
    tokens = re.findall(r"\d+x*|x+|-|–|\bto\b", written, re.I)
    for k, t in enumerate(tokens):
        if t[0] in "-–t":
            lo, hi = tokens[k - 1:k] or ["x"], tokens[k + 1:k + 2] or ["x"]
            if lo[0].isdigit() and hi[0].isdigit() and 0 < int(hi[0]) - int(lo[0]) < 50:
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
    "someone": re.compile(
        r"\b(?:someone|somebody|an operator|operators?) can act\b|\bactionable\b", re.I),
    "steer": re.compile(
        r"\bcan (?:steer|man(?:eu|oeu)ver|move|dodge)\b|\bsteerable\b|\bsteers\b", re.I),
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


def _status_claims(seg: str, at: int, objects: list[dict]) -> list[Claim]:
    truth = {
        "nobody": not any(o["works"] or o["steers"] for o in objects),
        "someone": any(o["works"] or o["steers"] for o in objects),
        "steer": any(o["steers"] for o in objects),
        "works": any(o["works"] for o in objects),
        "dead": any(not o["works"] for o in objects),
        "debris": all(o["object_type"] != "PAYLOAD" for o in objects),
    }
    fact = "; ".join(f"{o['name']}: {_describe(o)}" for o in objects)
    out: list[Claim] = []
    for key, pat in _SAYS.items():
        for m in pat.finditer(seg):
            if not any(c.start < at + m.end() and at + m.start() < c.end for c in out):
                out.append(Claim("status", m.group(0), at + m.start(), at + m.end(),
                                 truth[key], fact))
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


def _described_until(text: str, a: int, b: int) -> int:
    """End of the sentences in text[a:b] that describe the event named at `a`."""
    cut = _OTHER_TOPIC.search(text, a, b)
    b = cut.start() if cut else b
    for m in re.finditer(r"[.;]\s+", text[a:b]):
        if not _STILL_ABOUT_IT.match(text, a + m.end(), b):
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
        start = m.start() - len(before) + min(n[0] for n in named) if lead else m.start()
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
        end = _described_until(text, id_end, b)
        joined = follows and re.search(r"(?:\band|,|&|/)\s*$", text[id_end:b]) and not re.search(
            rf"{NUM}\s*(?:m|km)\b|e-\d|:\d\d", text[id_end:b])
        out.append((a, end, [event_id, *shared]))
        shared = [event_id, *shared] if joined else []
    return out


def _event_claims(facts: Facts, text: str, a: int, b: int, ids: list[int]) -> list[Claim]:
    seg = text[a:b]
    head = re.search(rf"#?\b{ids[0]}\b", seg)
    ev = facts.event(ids[0])
    if ev is None:
        return [Claim("event", head.group(0), a + head.start(), a + head.end(), False,
                      "no such event")]
    group = [ev] + [e for e in map(facts.event, ids[1:]) if e]
    pair = " / ".join(o["name"] for o in ev["objects"])
    out = [Claim("event", head.group(0), a + head.start(), a + head.end(), True, pair)]

    def add(kind, m, ok, fact):
        out.append(Claim(kind, m.group(0).strip(), a + m.start(), a + m.end(), ok, fact))

    found = [f for f in (_find_name(o["name"], seg) for o in ev["objects"]) if f]
    out += [Claim("name", seg[x:y], a + x, a + y, True, pair) for x, y in found]
    if not found:
        m = _PAIR.search(re.split(r"[,:;.]", seg[head.end():], maxsplit=1)[0])
        if m:
            out.append(Claim("name", m.group(0), a + head.end() + m.start(),
                             a + head.end() + m.end(), False, pair))

    def held(m, value, tol, now, ever) -> bool:
        """Right now, or an earlier value in a phrase about change."""
        if _hits(value, tol, now):
            return True
        was = _PAST.search(seg[:m.start()]) or _NEXT_IS_ARROW.match(seg, m.end())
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
                add(key, m, held(m, _num(m[1]) * scale, tol,
                                 [r[key] for e in group for r in e["current"]],
                                 [r[key] for e in group for r in e["messages"]]), label)
        for m in re.finditer(r"\b(\d+) (?:CDMs?|messages?)\b", seg):
            add("cdms", m, int(m[1]) in [len(e["messages"]) for e in group],
                f"{len(ev['messages'])} messages")
    for m, value, tol in _probabilities(seg):
        add("pc", m, held(m, value, tol, [p for e in group for p in e["pcs"]],
                          [p for e in group for p in e["every_pc"]]),
            f"collision probability {ev['latest_pc'] or 0.0:.2e}")
    for m, day, sod in _times(seg):
        add("tca", m, _time_matches(day, sod, [_dt(e["tca"]) for e in group]),
            f"closest approach {ev['tca']}")
    # "elevated" is this event's level; "elevated events" and "just under critical" are not
    words = [m for m in re.finditer(r"\b(critical|elevated|nominal)\b", seg, re.I)
             if not re.match(r"\s+(?:\w+\s+)?(?:events?|additions?|ones|threshold|cluster|pairs?|list)\b",
                             seg[m.end():], re.I)
             and not re.search(r"\b(?:under|below|near|above|the|only|top|new|next|highest|other)\s+\**$",
                               seg[:m.start()], re.I)]
    for k, m in enumerate(words):
        past = k < len(words) - 1 or _PAST.search(seg[:m.start()])
        add("level", m, any(m[1].lower() in (e["levels"] if past else {e["level"]})
                            for e in group), f"level {ev['level']}")
    return out + _status_claims(seg, a, [o for e in group for o in e["objects"]])


# --- totals --------------------------------------------------------------------------------------

_WHOLE = (r"(?=(?: (?:events?|conj\w*|passes))?\**\s*(?:$|[.,;:|·/()\n]|and\b|&|active\b|now\b"
          r"|right now\b|out of\b|on the board\b|are active\b))")
_TOTALS = (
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
    ("critical", rf"\bcritical:?\s+\**({{d}})\b(?!\s*(?:m|km)\b)"),
    ("elevated", rf"({{n}})\**\s+(?:are |rated |events? )?elevated\b{_WHOLE}"),
    ("elevated", rf"\belevated:?\s+\**({{d}})\b(?!\s*(?:m|km)\b)"),
    ("active", r"({n})\**\s+active\b(?! payload| satellite| spacecraft)"),
    ("active", r"\bactive(?: conj\w*| events?)?:?\s+\**({d})\b"),
    ("tracked", r"({n})\**\s+(?:tracked|catalog(?:ed|ued)?|objects?)\b"),
    ("tracked", r"\bcatalog:?\s+(?:holds\s+)?\**({d})\b"),
    ("new", r"({n})\**\s+new\b(?! critical| elevated| Starlink)"),
    ("level changes", r"({n})\**\s+(?:level|risk)[- ]changes?\b"),
    ("down", r"({n})\**\s+(?:events? )?(?:were |was )?(?:de-?escalat\w+|downgrad\w+)(?! to\b)"),
    ("up", r"({n})\**\s+(?:events? )?(?:were |was )?(?:escalat\w+|upgrad\w+)(?! to\b)"),
    ("resolved", r"({n})\**\s+(?:events? )?(?:were |was )?resolved\b(?!\s+critical)"),
)
_TOTAL_NAMES = {
    "decision": "critical events someone can act on", "nobody": "critical events nobody can act on",
    "active": "active events", "tracked": "tracked objects", "critical": "critical events",
    "elevated": "elevated events", "new": "new events", "new critical": "new critical events",
    "new elevated": "new elevated events", "resolved": "resolved events",
    "down": "events that dropped a level", "up": "events that rose a level",
    "to critical": "events that rose to critical", "to nominal": "events that dropped to nominal"}
# "170 new events (2 critical, 8 elevated)" and "since run 12: 3 critical" count a part
_PART_OF = re.compile(r"\b(?:new|since|resolved|changes?|including|incl\.?|top|led by|of which)\b"
                      r"[^.\n]*$", re.I)


# "OBJECT AV has 3 new elevated events", "moved up to elevated: 7", "the remaining 14"
_NOT_THE_TOTAL = re.compile(r"\b(?:has|have|had|with|in|on|to|from|for|remaining|another|other|just|of"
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
    known = {**facts.totals(), **{k: (v, v) for k, v in facts.changes().items()}}
    for key, pat in _TOTALS:
        for m in re.finditer(pat.replace("{n}", number).replace("{d}", NUM), text, re.I):
            a, b, raw = m.start(1), m.end(1), m[1]
            if key not in known or any(c.start < b and a < c.end for c in out):
                continue
            if key in ("critical", "elevated", "active") and _PART_OF.search(text[:a]):
                continue
            value = _num(raw) if raw[0].isdigit() else _words_to_int(raw)
            if ((key == "tracked" and value < 1000) or _NOT_THE_TOTAL.search(text[:m.start()])
                    or (key in _MOVES and _NAME_BEFORE.search(text[:a]))
                    or (key != "tracked" and raw.isdigit() and len(raw) > 5)
                    or (value < 2 and not raw[0].isdigit())):
                continue
            lo, hi = known[key]
            count = f"{lo:,}" if lo == hi else f"{lo:,} to {hi:,}"
            out.append(Claim("total", raw, a, b,
                             _said(value, lo, hi) if spoken else lo <= value <= hi,
                             f"{count} {_TOTAL_NAMES.get(key, key)}"))
    if "run" in known:
        for m in re.finditer(r"\brun (\d+)\b", text, re.I):
            ok = int(m[1]) in (known["run"][0], known["previous run"][0])
            out.append(Claim("run", m.group(0), m.start(), m.end(), ok,
                             f"latest refresh is run {known['run'][0]}"))
    return out


def _weather_claims(facts: Facts, text: str) -> list[Claim]:
    w, out = facts.weather or {}, []
    for pat, key, label in (
            (r"\bKp(?: index)?(?: of| is| at|:)?\s*(\d(?:\.\d+)?)", "kp", "Kp now"),
            (r"\b(?:forecast (?:max(?:imum)?|peak)|max(?:imum)? forecast)(?: of| is|:)?(?: Kp)?"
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
    """Rounded or cut off after the last digit shown: 302.5 may be 302 or 303."""
    lo, hi = sorted((_num(m[1]), _num(m[2] or m[1])))
    unit, slack = 2.0 * _half_unit(m[1]), _slack(m.string, m.start(), hi)
    return any(lo - 0.51 * unit - slack <= abs(v) < hi + unit + slack
               for v in values if v is not None)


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
                         _time_matches(day, sod, when), f"orbit change {hit['maneuver_at']}"))
    return out + _status_claims(line, at, [hit["mover"], hit["target"]])


def _named(families: dict, seg: str) -> list[tuple[int, int, list]]:
    """(start, end, [(satellite, its changes)]) for each family named in `seg`;
    "WGS F4" beats "WGS" where both could be read."""
    out: list[tuple[int, int, list]] = []
    for family, numbers in sorted(families.items(), key=lambda f: -len(f[0])):
        words = r"[^A-Za-z0-9\n]{0,3}".join(map(re.escape, re.findall(r"[A-Z0-9]+", family)))
        for m in re.finditer(rf"(?<![A-Za-z0-9]){words}(?![A-Za-z])", seg, re.I):
            listed = _NUMBER_LIST.match(seg, m.end())
            if listed and not re.fullmatch(r"\d{5,}", listed[1]):       # not a catalog number
                chosen = _members(numbers, listed[1])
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
            if near_by:
                group = [x for g in near_by for x in g] if all(near_by) else []
            elif re.search(r"[A-Z]{2,}[\w-]*[\s-]?[A-Z]?\d", between):
                group = []                  # a satellite with no recorded change
            if (not 0 < len(group) <= MAX_NAMED or _EXPECTED.match(seg, m.end())
                    or _NOT_A_CHANGE.search(seg[:m.start()])):
                continue
            values = [x[k] for _, changes in group for x in changes]
            if _num(m[1]) >= ORBIT_SIZE_KM > max(map(abs, values)):
                continue
            near = min(values, key=lambda v: abs(abs(v) - _num(m[1])))
            label = ", ".join(n for n, _ in group[:4])
            out.append(Claim("orbit", m.group(0), at + part.start() + m.start(),
                             at + part.start() + m.end(), _in_range(m, values),
                             f"nearest change recorded for {label}: {near:+.2f} {unit}"))
    return out


# --- the whole entry -------------------------------------------------------------------------------

# what a reader would take as a fact: a number with a unit, or a probability
_FIGURE = re.compile(rf"{NOT_IN_WORD}{NUM}\s*(?:km/s|m/s|km|m|°|%|meters?|metres?|CDMs?)(?![\w/])"
                     rf"|{_SCI.pattern}", re.I)


def _unchecked(text: str, claims: list[Claim]) -> int:
    return sum(1 for m in _FIGURE.finditer(text)
               if not any(c.start < m.end() and m.start() < c.end for c in claims))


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


def check_summary(facts: Facts, text: str) -> list[Claim]:
    """Every checkable statement in the written log, in reading order."""
    claims: list[Claim] = []
    rest = list(text)                       # the text without its event descriptions
    by_line: dict[int, list[dict]] = {}     # line number -> the events it describes
    for a, b, ids in _event_spans(facts, text):
        claims += _event_claims(facts, text, a, b, ids)
        rest[a:b] = " " * (b - a)
        ev = facts.event(ids[0])
        by_line.setdefault(text.count("\n", 0, a), []).extend([ev] if ev else [])
    rest = "".join(rest)
    for at, line in _lines(rest):
        about = _approach_claims(facts, at, line)
        claims += about or _orbit_claims(facts, at, line)
    claims += _total_claims(facts, rest, spoken=False) + _weather_claims(facts, rest)
    for key in ("nobody", "someone"):
        for m in _SAYS[key].finditer(rest):
            if any(c.start < m.end() and m.start() < c.end for c in claims):
                continue
            about = _events_meant(rest, m, by_line)
            odd = next((e for e in about if (e["who"] == "nobody") != (key == "nobody")), None)
            if about:
                claims.append(Claim(
                    "status", m.group(0), m.start(), m.end(), odd is None,
                    f"#{(odd or about[0])['id']} "
                    + ("involves" if (odd or about[0])["who"] != "nobody" else "does not involve")
                    + " a working satellite"))
    return _tidy(claims)


def _events_meant(text: str, m, by_line: dict[int, list[dict]]) -> list[dict]:
    """The critical events a remark like "nobody can act" is about: the list right
    below it when it is a heading, else the list right above it."""
    line = text.count("\n", 0, m.start())
    if line in by_line:                     # "nobody can act on 33; the top one is #12"
        return [e for e in by_line[line] if e["level"] == "critical"]
    tail = text[m.end():].split("\n")[0]
    step = 1 if re.fullmatch(r"[^.;]{0,30}:?\**\s*", tail) and line + 1 in by_line else -1
    k, out, rows = line + step, [], text.split("\n")
    while k in by_line and not any(_SAYS[w].search(rows[k]) for w in ("nobody", "someone")):
        out += by_line[k]
        k += step
    return [e for e in out if e["level"] == "critical"]


def check_spoken(facts: Facts, text: str, summary: str) -> list[Claim]:
    """The spoken version may only repeat what the written log is about."""
    events = [e for e in (facts.event(i[0]) for _, _, i in _event_spans(facts, summary)) if e]
    claims = _total_claims(facts, text, spoken=True) + _weather_claims(facts, text)
    nearby = [a for a in facts.approaches() if _find_name(a["mover"]["name"], text)]
    if events:
        miss = [m["miss"] for e in events for m in e["messages"]]
        pcs = [p for e in events for p in e["every_pc"]]
        when = [_dt(e["tca"]) for e in events] + [
            _dt(a[k]) for a in nearby for k in ("maneuver_at", "closest_at") if a[k]]
        # "change of watch, 19:21 UTC": the log's own time, or its data's
        t, until = _dt(facts.refreshed[0]), _dt(facts.end)
        while t <= until:
            when.append(t)
            t += timedelta(seconds=TCA_TOLERANCE_S)
        for m in re.finditer(rf"{NOT_IN_WORD}({NUM})\s*(?:meters?|metres?|m)\b(?!/)", text):
            if _LIMIT_KM.search(text[:m.start()]):
                continue
            claims.append(Claim("miss", m.group(0), m.start(), m.end(),
                                _hits(_num(m[1]), _half_unit(m[1]) + 0.5, miss),
                                "miss distances of the events in this log"))
        for m, value, tol in _probabilities(text):
            claims.append(Claim("pc", m.group(0), m.start(), m.end(), _hits(value, tol, pcs),
                                "probabilities of the events in this log"))
        for m, day, sod in _times(text):
            claims.append(Claim("tca", m.group(0), m.start(), m.end(),
                                _time_matches(day, sod, when), "times of the events in this log"))
    for s in _SENTENCE.finditer(text):
        claims += _approach_claims(facts, s.start(), s.group(0))
        about = next((e for e in events if any(_find_name(o["name"], s.group(0))
                                               for o in e["objects"])), None)
        if about:                           # "ORBCOMM FM 3, an active payload"
            claims += _status_claims(s.group(0), s.start(), about["objects"])
    return _tidy(claims)


def check(facts: Facts, summary: str, spoken: str) -> dict:
    """The stored result: counts plus every claim, for the pages to mark up."""
    written, said = check_summary(facts, summary), check_spoken(facts, spoken, summary)
    every = written + said
    return {
        "checked": len(every), "ok": sum(c.ok for c in every),
        "wrong": sum(not c.ok for c in every),
        "unchecked": _unchecked(summary, written) + _unchecked(spoken, said),
        "data_until": facts.end,
        "claims": [asdict(c) for c in written],
        "spoken_claims": [asdict(c) for c in said],
    }


def problems(result: dict) -> list[str]:
    """One plain line per wrong statement, to send back to the model."""
    return [f'{where}: "{c["text"]}" is wrong. The database says: {c["fact"]}.'
            for where, key in (("summary_md", "claims"), ("spoken", "spoken_claims"))
            for c in result[key] if not c["ok"]]
