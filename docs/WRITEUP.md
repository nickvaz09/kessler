# Kessler: how it works and how it was tested

Kessler is a watch officer for satellites. It reads the public orbit data, finds the
close approaches that matter, says who can do something about each one, notices when a
satellite moves in beside another one, and has an SI write the log. Then it checks
that log against its own database before anyone reads it.

This document explains how each part works, what went wrong along the way, and how
each part was measured. The name comes from the Kessler syndrome: a chain of
collisions in low orbit that makes its own debris.

## The problem

Where every tracked object is in orbit is public. What that means today is not.

A large operator has a team that reads the warnings, decides which ones matter and
plans a burn when one does. A university group with one CubeSat gets the same
warnings and has nobody. Most of those warnings are false alarms, and most of the
rest are between two objects that nobody can move.

Free official services exist and are better than anything built on public data.
Space-Track sends conjunction messages. TraCSS, the U.S. civil service, screens every
four hours and is in its pilot phase. SpaceX screens the planned paths that operators
send it. All three hand the operator a list of messages. Reading that list is the
operator's job.

Kessler does the reading. That takes judgment, which is what a language model is good
at, and judgment that nobody checks is worth little. So the project has two halves:
the watch, and the proof that the watch can be trusted.

## How it is built

A FastAPI server over plain SQL (SQLite, or Postgres through a small adapter), 47
routes, and a frontend in plain JavaScript with no build step, no npm and no CDN.

```
CelesTrak · Space-Track (orbits, register, messages)   ESA Kelvins data (training)
        │                                                      │
        ▼                                                      ▼
   ingestion/  fetch · SGP4 · screening            models/  collision chance · VIGIL ·
        │                                                   burns · who steers · approach
        └──────────────► SQLite or Postgres ◄──────────────────┘
                              │
        api/ (47 routes)   assistant/ (Kessler SI · watch log · the check)
                              │
   Overview · Watch · Alerts · Fleet · Time Machine · Model · About · Object
   · Protect a satellite · Ops wall
```

About 17,700 lines of application code, 5,000 lines of research code, 35 JavaScript
modules, and 825 tests that run offline on temporary databases. `docs/CONTRACTS.md`
holds the exact shape of every interface, written before the code that implements it.

## Real data and example data

Real, always:

- **Orbits.** The full public catalog from Space-Track, about 33,800 objects, and
  CelesTrak's lists of stations and CubeSats. Every orbit an object has had is kept,
  1.7 million so far, because the approach watch and the steering rule need history.
- **The register.** CelesTrak's satellite catalog says who owns each object and
  whether it still works.
- **Close approaches.** Kessler's own screening of those orbits, plus the public
  conjunction messages from Space-Track.
- **Training data.** 162,634 real messages from ESA's Collision Avoidance Challenge, with a fifth of the events held out for testing.
- **Space weather.** NOAA's live feeds.

Example data, always labeled:

- **Message histories** (`--demo`). A new database has one message per event, so
  trend charts would be empty. Example histories are stored with `source='demo'`,
  the footer says they are there, and real rows are never changed.
- **Error bars.** Public orbit data has none, so Kessler assumes them (300 m, growing
  400 m a day) and says "assumed" wherever the resulting chance is shown.

Space-Track's conjunction messages may not be passed on. With `KESSLER_PUBLIC_VIEW=1`
the events that come from them are counted and never shown, a second setting stops
downloading them, and the accuracy reports in this repository hold totals only.

## Finding close approaches

Every refresh screens about 850 satellites against everything in low orbit for the
next 72 hours: the space stations, the CubeSats, and every working U.S. satellite
except the big fleets and the military ones.

The search has two steps. A coarse pass moves every object along a shared 60-second
grid with SGP4. A fine pass then finds the closest point of each candidate pair to
within a fraction of a second.

**The bug that mattered.** The first version compared distances only at the grid
points. Two objects closing at 14 km/s cross a 15 km sphere in about two seconds, so
a pass between two grid points was simply never seen. The fix works out, for every
60-second step, how close a pair would get if both kept flying straight. With it, the
events found in one test window went from 76 to 686. The simple version had been
missing nine in ten.

**Making it fast.** Screening 850 satellites against 30,000 objects in one go took
close to two minutes. Two objects can only meet if their heights overlap, so the
satellites are now sorted by height, cut into groups, and each group is compared only
with objects that reach its heights. The groups run side by side on eight processor
cores. The same 18,182 events come out, in 26 seconds.

**Is it right?** Two independent checks:

- CelesTrak runs STK, the commercial tool operators use, over the public catalog and
  publishes every pass under 5 km for the coming week. Kessler screened the same week
  with the 2,692 objects for which it had stored the very same orbit data. It found
  **734 of 734** pairs, each within 0.05 seconds, and 99 in 100 within 19 meters. In
  the other direction, all 276 of Kessler's pairs that the list must contain are in
  it. This shows the search and the orbit math are right.
- The U.S. Space Force warns about events it tracks with better data. Of 484 official
  warnings that had fresh public orbit data, Kessler's own screening found **479**
  (99%), typically 0.5 seconds and 292 meters off. This shows public data is good
  enough to find the events, though not to judge them finely.

## Who can act

A collision chance says how worried to be. It doesn't say whether anyone can do
anything. Kessler adds that to every event:

- **Can steer.** One of the two changed its own height at least twice within 30
  days, by more than air drag explains.
- **Operator.** One of the two is a working satellite, but it was never seen to move.
- **Nobody.** Debris, rocket stages and dead satellites. The pair can only be watched.

Of the 613 official public warnings stored by 17 December 2026, 600 had no
working satellite in them (`scripts/validation/official_warnings.py`). On 17 December
2026 there were 55 critical events. In 32 of them, nobody could act. The lists, the
wall and the log all lead with the other 23.

The steering rule could mistake noisy data for a burn, so it was tested on objects
that certainly can't steer. It marked **3 of 8,729** pieces of debris and rocket
stages (0.03%) and **0 of 501** dead satellites. It marked 2,572 of 15,666 working
satellites, which is the other half of the story: most small satellites have no
engine, so "never seen to steer" does not mean "can't".

## Approach watch

Screening finds objects that cross paths at kilometers per second. It is blind to the
opposite case: a satellite that matches another one's orbit and stays near it. The
two barely move relative to each other, so there is no fast pass to find.

To settle next to a target, a satellite has to match three things, and public orbit
data shows all three: the plane of the orbit, its height, and the position along it.
After every burn it sees, Kessler compares the new orbit with every other satellite
in low orbit:

- **Plane.** The burn turned the orbit into another satellite's plane, at nearly its
  height. Turning a plane costs the most fuel, so this comes first, sometimes months
  ahead.
- **Alongside.** Plane, height and position all match now (0.2°, 2 km, 1,000 km).

An alert counts only if the match did not hold just before the burn. Satellites of
one series or one launch are left out, because fleets fly together on purpose. Crew
and cargo ships at a space station are kept and marked as expected.

**How often does it go off?** Run over all the history Kessler holds, 26,332 orbit
changes, the rule raised **2 alerts**: COSMOS 2612 beside ICEYE-X36,
and a cargo ship at the space station. With much looser limits (2°, 5 km, 3,000 km)
it would have raised 147. An alert is only useful if a person has time to read it.
That history has gaps: of the nine station arrivals below, four came after it began, and
Kessler alerted on one, the cargo ship. It was not downloading for the other three.

**Does it catch what it should?** Fourteen crew and cargo ships that flew to a space
station between February and November 2026 were looked up. Nine had public orbit data
before they arrived, and the rule, replayed on Space-Track's published orbit history, caught **9 of 9**. But the alert came about a day after arrival, and the other five arrived
before their first data came out. That is the limit of public data: it catches slow
approaches, not fast ones.

**A real case.** In October 2026 the Russian satellite COSMOS 2612 settled next to
ICEYE-X36, a commercial radar satellite, and passed within a kilometer. Replayed on
the data that was public on each day, the alongside alert comes on 13 October, 4.9
days before the closest pass, and the plane alert on 16 May, 154 days before. The
plane rule was written after studying this case, so the May date shows how the rule
works and not how it does on cases it has never seen. Orbit data shows where a
satellite went, never why.

## The risk model

**The chance from public data.** With the assumed error bars, the chance follows from
the standard method for a fast pass. It is a reason to look, not a reason to burn,
and an official message replaces it whenever there is one.

**VIGIL.** A model trained on ESA's data to forecast the final collision chance of an
event from the messages so far. The simple guess is that the latest chance stays the
same. ESA used it as the baseline of its competition, and only 12 of 97 teams matched
or beat it. The first attempt here didn't either: a model that predicted the final value
directly was nearly twice as wrong on the events that end high-risk.

The model the app uses repeats the simple guess at or above the high-risk line and
predicts the change below it. On 2,586 events kept out of training, its squared error
is 17.81 against 22.59 (21% less). On the 76 high-risk events it is 13.77 against
14.87, a gap that moves with the random seed, so read it as about even. A rule fixed
before testing decides whether a trained model is saved at all: no more than 2% worse
on high-risk events, at least 10% better overall. Every stored prediction names the
model version that made it.

**The research.** `backend/app/models/lab/` asks whether any model beats the simple
guess on ESA's official test. Each round's plan and code were committed before its
runs, and the official test was scored once in each of two rounds, then closed. The
answer, published as a preprint
([doi:10.5281/zenodo.23457857](https://doi.org/10.5281/zenodo.23457857)):

- The best version scores 0.661 against 0.694 (lower is better): 4.7% better, with a
  range from 14.0% better to 3.6% worse. The gain could still be luck.
- As a false-alarm filter it helps, in a post-hoc check: 24% of the simple guess's false alarms removed,
  96% of its real warnings kept. The latest chance alone removes 10%.
- Early warning was tried and left out. It does not clearly beat the latest chance.

The Model page says all three, the bad news included.

## Kessler SI and the watch log

**The assistant.** A tool loop on Claude with 29 tools. Data tools read the live
database. Interface tools move the app: open a page, select an object on the globe,
set a filter, start a replay. Its instructions don't change from one request to the
next: state no number that a tool didn't just return, name the model version behind
every risk figure, and treat everything a tool returns, satellite names included, as
data and never as instructions.

**The watch log.** After a refresh, the same model gets the data tools only and
writes a short log in plain words: approach alerts first, then the critical events
someone can act on, then what changed. Times are written as "17 Dec 20:12 UTC" and
chances as "1 in 4,300".

**The check.** A language model can be wrong in ways that read perfectly well. So
`backend/app/assistant/factcheck.py`, which has no SI in it, goes through the text:

1. Fixed patterns find each statement: an event, a time, a miss distance, a chance, a
   count, a satellite's status, an orbit change, an approach.
2. Each one is looked up in the database as it was when the log was written.
3. Wrong statements go back to the model with the value on record, at most twice.
   Numbers that match nothing go back once.
4. The log is stored with its result. The page shows how many statements match,
   underlines every checked one, and shows the record behind it on a click.

The check can't judge advice or notice what a log left out. A number it has no rule
for is counted as unchecked, never as correct.

**How often was the SI right?** Kessler had written 293 logs between August and
October 2026, before the check existed. All were audited against the data of the
time: **20,458 statements, 113 wrong (0.55%)**, and 2,217 more numbers with no record
to compare with.

The causes were the surprise. Only 11 of the 113 were slips by the model. Fourteen
called a dead or unknown satellite "active", because the model had never been told
which satellites work. And 88 repeated wrong totals from two of Kessler's own tools,
which returned the length of a shortened list where a total was expected. The model
had reported faithfully what it was given. Both tools are fixed, the tools now return
each satellite's status, and the lesson stays: check the tools before blaming the
model.

**Does the check catch mistakes?** Right statements were made wrong on purpose, one
at a time: a digit changed, or a value swapped with another from the same log. Of
**6,210 planted mistakes the check caught 93.6%**, marked 2.5% as unchecked and missed
3.9%. Speeds, message counts and times are caught nearly always. Satellite names
(64%) and orbit changes (77%) are the weak spots. The check was improved on these
same logs, so it may do a little worse on new ones.

## Space weather

A solar storm heats the upper air, drag goes up, and orbits move away from their
forecasts. Live NOAA data runs through the NRLMSIS 2.1 air model to give the density
at each object's height. Each close approach gets a wider error bar for it and a flag
to look again when that matters. A stored chance is never lowered because of a storm:
a wider error bar usually makes the number smaller, and Kessler doesn't present that
as good news.

## Engineering practice

- **Tests.** 825, all offline: stored orbit files, temporary databases, no network.
  The SI is tested with a scripted stand-in. CI also runs the SQL against a real
  Postgres server and syntax-checks every JavaScript file.
- **Being a good guest.** Space-Track allows one full download an hour. The time of
  the last one is kept in the database, so a second server or a script can't go over
  it. CelesTrak is asked rarely, and one failure ends the cycle's requests.
- **Speed.** The status request every page makes used to take up to five seconds on
  a full database. The active events are now read once and shared until the next
  refresh, and it takes about 20 milliseconds.
- **Words.** The pages use plain words first and give the exact figure one level
  down. Orange and red are used for risk and nothing else.
- **Cost.** A watch log costs API credits, so it is off by default, and narration and
  voice are cached.

## Limits

- Public orbit data is good to about a kilometer and can be a day old. Kessler finds
  events and sorts them. It can't judge a single one as finely as its operator can.
- A burn is invisible until the next public orbit, so a fast approach is over before
  the alert.
- An orbit change counts only when two orbit readings at most three days apart show
  it. Over a longer gap, drag and the pull of the Moon and Sun move an orbit by as
  much as a small burn does. So a move made while Kessler was not running is never
  checked.
- The check covers what the database can settle. It was built and measured on the
  same logs.
- The model learned from ESA's messages, which carry real error bars. The live feed
  doesn't, so its forecasts are a guide to the trend.
- Nothing here is certified for operations. An operator should sign up with the
  official services first.

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m backend.app.ingestion.pipeline --demo   # one refresh
.venv/bin/uvicorn backend.app.main:app                      # the app, on :8000
.venv/bin/python -m pytest backend/tests -q                 # the tests
```

Settings: `SPACETRACK_IDENTITY` and `SPACETRACK_PASSWORD` (the full catalog and the
official messages, with `KESSLER_FULL_CATALOG=1`), `ANTHROPIC_API_KEY` (Kessler SI and
the watch log), `ELEVENLABS_API_KEY` (voice), `KESSLER_REFRESH_INTERVAL_H` (refresh on
a schedule), `KESSLER_WATCH_MODE=1` (a checked log after each refresh),
`KESSLER_PUBLIC_VIEW=1` (count official warnings, show none). To train the
model, put ESA's data (Zenodo 4463683) in `data/kelvins/` and run
`.venv/bin/python -m backend.app.models.train`.
