"""How accurate are the SI watch logs, and how good is the program that checks them?

1. Audit. Every log written before the fact-check existed is checked now, against
   the data as it stood when the log was written. Each wrong statement is sorted
   by its cause: a Kessler tool that gave the model a wrong total, a dead
   satellite called active, or a slip by the model itself.

2. Planted errors. Statements that were right are made wrong, one at a time, and
   the log is checked again. `digit` changes one digit (or number word);
   `mix-up` swaps in the same kind of value from elsewhere in the same log, which
   is how a model usually gets a number wrong. Every change is big enough to
   mislead: 5% of a figure, five minutes of a time. Caught means the check reports
   a wrong statement. Marked means it can't tell, and the page says so.

   The checker was improved on these same logs, so expect a little less on new ones.

    .venv/bin/python scripts/validation/si_logs.py [--store]

--store keeps each audit beside its log, so the pages can show it.
"""
import argparse
import bisect
import json
import multiprocessing
import random
import re
from collections import Counter

from common import read_only, save, share

from backend.app import db
from backend.app.assistant import factcheck

# Two bugs in Kessler's tools gave the model the length of a shortened list as if
# it were the total: 60 new or resolved events, and 50 orbit changes.
LIST_LENGTHS = {60: "events", 50: "orbit changes"}
KINDS = ("event", "name", "miss", "speed", "pc", "tca", "total", "orbit", "cdms",
         "level", "run")
LEVELS = ("critical", "elevated", "nominal")
PAIR = re.compile(r"/|\b(?:versus|vs|against|and|with|pass\w*|meets)\b", re.I)
SMALL = [w for w, n in factcheck._WORDS.items() if 2 <= n <= 19]

_conn = _first = _born = None


def _open():
    """Per process: the database, and what is needed to look back in time."""
    global _conn, _first, _born
    _conn = read_only()
    _first = sorted((r[0], r[1]) for r in _conn.execute(
        "SELECT message_time, MIN(id) FROM cdm_messages WHERE source = 'screening'"
        " GROUP BY message_time"))
    _born = sorted(r[0] for r in _conn.execute(
        "SELECT MIN(ingested_at) FROM tle_history GROUP BY satellite_id"))


def facts_then(created_at: str) -> factcheck.Facts:
    """The database as it was when a log was written."""
    started = _conn.execute("SELECT MAX(finished_at) FROM refresh_runs WHERE finished_at <= ?",
                            (created_at,)).fetchone()[0] or created_at
    k = bisect.bisect_right(_first, (created_at, 1 << 62))
    return factcheck.Facts(_conn, started, created_at,
                           last_message_id=_first[k][1] - 1 if k < len(_first) else None,
                           tracked=bisect.bisect_right(_born, created_at))


def rebuilt(claim: dict) -> bool:
    """A count of active events that is right within 0.2%. Closest-approach times
    move by minutes with every refresh, so for an old log that count can't be
    rebuilt exactly; nothing else in the audit gets this allowance."""
    m = re.search(r"([\d,]+) active events$", claim["fact"])
    if claim["ok"] or claim["kind"] != "total" or not m or not claim["text"][0].isdigit():
        return False
    said, was = (float(x.replace(",", "")) for x in (claim["text"], m[1]))
    return abs(said - was) <= 0.002 * was


def cause(claim: dict) -> str:
    if claim["kind"] == "status":
        return "dead satellite called active"
    said = re.sub(r"\D", "", claim["text"])
    n = int(said) if said else factcheck._words_to_int(claim["text"])
    if claim["kind"] == "total" and n in LIST_LENGTHS:
        return "wrong total from a Kessler tool"
    return "slip by the model"


# --- planted errors ----------------------------------------------------------------

def change_digit(text: str, rng: random.Random) -> str | None:
    spots = [m.start() for m in re.finditer(r"\d", text)]
    if not spots:                                   # "Seventeen"
        words = [w for w in SMALL if w != text.lower()]
        return rng.choice(words) if text.lower() in factcheck._WORDS else None
    at = rng.choice(spots)
    return text[:at] + rng.choice([d for d in "0123456789" if d != text[at]]) + text[at + 1:]


def shape(text: str) -> str:
    """Mix-ups swap like with like: a run number for a run number."""
    return re.sub(r"[\d.,]+", "9", text.lower())


def value(text: str) -> float | None:
    """The one figure in a text, for telling a real change from a rounding."""
    said = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)
    sci = re.search(r"(\d(?:\.\d+)?)\s*e-?(\d+)", text)
    if sci:
        return float(sci[1]) * 10.0 ** -int(sci[2])
    return float(said[0].replace(",", "")) if len(said) == 1 else None


def is_material(kind: str, old: str, new: str) -> bool:
    """Would a reader be misled? 5% of a figure, five minutes of a time."""
    if kind == "tca" or (kind == "run" and ":" in old):
        clock = [re.search(r"(\d\d):(\d\d)", t) for t in (old, new)]
        a, b = (int(c[1]) * 60 + int(c[2]) for c in clock)
        return abs(a - b) >= 5 or old[:clock[0].start()] != new[:clock[1].start()]
    a, b = value(old), value(new)
    if kind in ("miss", "speed", "pc", "orbit") and a is not None and b is not None:
        return abs(a - b) >= 0.05 * max(a, b)
    return True


def plants(result: dict, rng: random.Random):
    """(field, claim, replacement, how) for one right statement of each kind."""
    for field, key in (("summary_md", "claims"), ("spoken", "spoken_claims")):
        for kind in KINDS:
            right = [c for c in result[key] if c["kind"] == kind and c["ok"]]
            if not right:
                continue
            c = rng.choice(right)
            if kind == "name":              # one satellite, not "A versus B"
                right = [x for x in right if not PAIR.search(x["text"])]
                c = rng.choice(right) if right else c
            others = sorted({x["text"] for x in right if x["text"] != c["text"]
                             and (kind == "name" or shape(x["text"]) == shape(c["text"]))
                             and is_material(kind, c["text"], x["text"])})
            if kind == "level":
                others = [x for x in LEVELS if x != c["text"].lower()]
            if others and (kind != "name" or right):
                yield field, c, rng.choice(others), "mix-up"
            if kind not in ("name", "level"):
                tries = (change_digit(c["text"], rng) for _ in range(20))
                new = next((t for t in tries if t and is_material(kind, c["text"], t)), None)
                if new:
                    yield field, c, new, "digit"


def examine(log: dict) -> dict:
    """One log: its audit, and what happened to each planted error."""
    facts = facts_then(log["created_at"])
    text = {"summary_md": log["summary_md"], "spoken": log["spoken"] or ""}
    result = factcheck.check(facts, text["summary_md"], text["spoken"])
    for c in result["claims"] + result["spoken_claims"]:
        if rebuilt(c):
            c["ok"] = True
            result["ok"], result["wrong"] = result["ok"] + 1, result["wrong"] - 1
    base = factcheck.check(facts, text["summary_md"], text["spoken"])["wrong"]
    out = []
    rng = random.Random(log["id"])
    for field, c, new, how in plants(result, rng):
        bad = dict(text)
        bad[field] = text[field][:c["start"]] + new + text[field][c["end"]:]
        again = factcheck.check(facts, bad["summary_md"], bad["spoken"])
        loose = again["loose" if field == "summary_md" else "spoken_loose"]
        where = range(c["start"], c["start"] + len(new))
        out.append((c["kind"], how,
                    "caught" if again["wrong"] > base
                    else "marked" if again["unchecked"] > result["unchecked"]
                    or any(a in where for a, _ in loose) else "missed",
                    c["text"], new, field, c["start"]))
    return {"id": log["id"], "check": result, "planted": out}


# --- totals --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", action="store_true", help="keep each audit beside its log")
    ap.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 2))
    args = ap.parse_args()
    conn = read_only()
    logs = []
    for r in conn.execute("SELECT id, created_at, summary_md, spoken, meta_json"
                          " FROM watchlog ORDER BY id"):
        check = (json.loads(r["meta_json"]) if r["meta_json"] else {}).get("check")
        if not check or check.get("audited"):       # checked live: not part of the audit
            logs.append({k: r[k] for k in ("id", "created_at", "summary_md", "spoken")})
    with multiprocessing.Pool(args.workers, initializer=_open) as pool:
        done = pool.map(examine, logs, chunksize=2)

    claims = [c for d in done for c in d["check"]["claims"] + d["check"]["spoken_claims"]]
    wrong = [(d["id"], c) for d in done
             for c in d["check"]["claims"] + d["check"]["spoken_claims"] if not c["ok"]]
    causes = Counter(cause(c) for _, c in wrong)
    planted = [p for d in done for p in d["planted"]]
    by_kind = {}
    for kind in KINDS:
        n = Counter(p[2] for p in planted if p[0] == kind)
        if sum(n.values()):
            by_kind[kind] = {"planted": sum(n.values()), "caught": n["caught"],
                             "marked": n["marked"], "missed": n["missed"]}
    total = Counter(p[2] for p in planted)
    save("si_logs", {
        "audit": {
            "logs": len(logs), "from": logs[0]["created_at"], "to": logs[-1]["created_at"],
            "statements": len(claims), "wrong": len(wrong),
            "wrong_percent": share(len(wrong), len(claims)),
            "causes": dict(causes.most_common()),
            "logs_with_a_wrong_statement": len({i for i, _ in wrong}),
            "numbers_not_checked": sum(d["check"]["unchecked"] for d in done),
        },
        "planted_errors": {
            "planted": len(planted), "caught": total["caught"], "marked": total["marked"],
            "missed": total["missed"], "caught_percent": share(total["caught"], len(planted)),
            "noticed_percent": share(total["caught"] + total["marked"], len(planted)),
            "by_kind": by_kind,
            "by_type": {how: {"planted": sum(p[1] == how for p in planted),
                              "caught": sum(p[1] == how and p[2] == "caught" for p in planted)}
                        for how in ("digit", "mix-up")},
        },
    })
    print("\nslips by the model:")
    for i, c in wrong:
        if cause(c) == "slip by the model":
            print(f"  log {i}: {c['kind']} {c['text']!r}, database: {c['fact']}")
    print("\nsome planted errors that were missed:")
    missed = [p for p in planted if p[2] == "missed"]
    for p in random.Random(1).sample(missed, min(25, len(missed))):
        print("  ", p)

    if args.store:
        rw = db.get_conn()
        for d in done:
            row = rw.execute("SELECT meta_json FROM watchlog WHERE id = ?", (d["id"],)).fetchone()
            meta = json.loads(row["meta_json"]) if row["meta_json"] else {}
            meta["check"] = {**d["check"], "audited": True, "rounds": 0, "corrected": []}
            rw.execute("UPDATE watchlog SET meta_json = ? WHERE id = ?",
                       (json.dumps(meta, ensure_ascii=False), d["id"]))
        rw.commit()
        print(f"stored {len(done)} audits")


if __name__ == "__main__":
    main()
