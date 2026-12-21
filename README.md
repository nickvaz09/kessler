# Kessler

**An SI watch officer for satellites, and a check on everything it says.**

[![CI](https://github.com/nickvaz09/kessler/actions/workflows/ci.yml/badge.svg)](https://github.com/nickvaz09/kessler/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)
[![DOI](https://zenodo.org/badge/1423835405.svg)](https://doi.org/10.5281/zenodo.23448061)

![Kessler's Overview page: a live globe of the tracked objects, the close approaches someone can act on, and the open approach alert](docs/images/kessler-overview.jpg)

On each refresh, Kessler reads the public orbit data. It finds the close approaches
that matter, says who can do something about each one, notices when a satellite moves
in beside another one, and writes a short watch log in plain words. Before anyone
reads that log, a second program with no SI in it looks up every time, distance,
chance and count in the database and marks whatever doesn't match.

About 34,000 objects are tracked in orbit, and anyone can download where they are.
Knowing what that data means today is the hard part. A big operator has a team for
it. A university group with one CubeSat gets the same warnings and has nobody.
Kessler is free, open source and runs on a laptop.

## What it does

- **Finds close approaches.** Every refresh screens about 850 satellites against the
  whole catalog for the next 72 hours: the space stations, the CubeSats and every
  working U.S. satellite in low orbit, except the big fleets and the military ones,
  which have their own teams. Official conjunction messages from Space-Track are used
  first wherever they exist.
- **Says who can act.** Most official warnings are between two objects nobody can move:
  in 600 of the 613 stored by 17 December 2026, neither object was a working
  satellite. Kessler reads the public satellite register and each satellite's own orbit
  history and sorts every event into *can steer*, *works but was never seen to steer*
  or *nobody*. On 17 December 2026, 32 of the 55 critical events were between objects
  nobody controls. The other 23 come first.
- **Notices a satellite moving in beside another one.** After every burn it sees,
  Kessler checks whether the satellite ended up in the orbit of somebody else's
  satellite: same plane, same height, close along the track. Docking flights to the
  space stations are told apart and labeled.
- **Writes the watch log, then checks it.** An SI model (Claude) looks through the
  live data with read-only tools and writes a short log: what changed, what needs a
  person, what can wait. A fixed set of patterns then finds each statement and looks
  it up. Wrong ones go back to the model to be corrected, at most twice. Whatever is
  still wrong or can't be looked up is marked on the page, with the value on record.
- **Answers questions.** Kessler SI is an assistant with 29 tools. It reads the live
  data, drives the interface, plans avoidance burns, writes printable reports and
  narrates an encounter. It may only state numbers it has just fetched.
- **Forecasts how an alert will end.** VIGIL, a model trained on ESA's public
  collision-avoidance data, predicts the final collision chance from the messages so
  far. Every stored prediction names the model version that made it.
- **Plans a way out.** One click gives the smallest burn, at several lead times, that
  takes an event below the alert line, and replays the encounter before and after.
- **Follows space weather.** Live NOAA data shows what a storm does to air drag at
  each satellite's height, and which close approaches to look at again.
- **Protects one satellite.** Type a name, paste orbit data or describe a planned
  orbit. A minute later there is a list of what comes near it, in plain words.
- **Replays 2009.** The Iridium 33 and Cosmos 2251 collision, run through Kessler's
  own screening on the orbit data that was public before it happened.

![The Watch page: the latest SI log with every checked statement underlined, and the count of statements that match the records](docs/images/kessler-watch.jpg)

## How well it works

Each part was tested against something outside of it. The scripts are in
`scripts/validation/`, their results in `reports/validation/`, and the Watch page
shows them with the misses next to the hits.

| Question | Result | What to keep in mind |
|---|---|---|
| How often is the SI's watch log right? | **99.4%** of 20,458 statements in 293 logs. 88 of the 113 wrong ones repeated wrong totals from two of Kessler's own tools, both fixed since | 2,217 more numbers had no record to compare with |
| Does the check catch mistakes? | **93.6%** of 6,210 mistakes planted on purpose were caught, 2.5% were marked as unchecked and 3.9% were missed | The check was improved on the same logs it is measured on |
| Does the screening agree with the standard tool? | **734 of 734** comparable passes that CelesTrak's SOCRATES lists with STK were found, each within 0.05 s, and 99 in 100 within 19 m (the largest gap was 138 m). All 276 that Kessler found the other way round are in the SOCRATES list | Same orbit data on both sides, so this tests the search and the math |
| Does it find what the U.S. Space Force warns about? | **479 of 484** official warnings (99%), typically 0.5 s and 292 m off | 129 more warnings had no fresh public orbit data |
| How often does the approach alert go off? | **2 alerts from 26,332** orbit changes: a Russian satellite beside a commercial one, and a cargo ship visiting the space station | The record has gaps: of the 9 arrivals in the next row, 4 came after it began, and Kessler alerted on 1, the cargo ship. It was not downloading for the other 3 |
| Does it catch a known arrival? | **9 of 9** ships whose orbit was public before they reached a space station, in a replay of Space-Track's published orbit history | Public data is slow. The alert came about a day after arrival, and 5 more ships arrived before their first data came out |
| Is "can steer" right? | **3 of 8,729** pieces of debris and rocket stages were wrongly marked (0.03%), and 0 of 501 dead satellites | Many working satellites never move, so "never seen to steer" is not "can't" |
| Is the forecast better than no forecast? | **21% less error** than assuming the latest chance stays the same, on 2,586 events kept out of training | About even on the 76 high-risk events. On ESA's official test the gain could still be luck (see Research) |

## A real case

On 12 October 2026 the Russian satellite COSMOS 2612 lowered its orbit and settled
next to ICEYE-X36, a commercial radar satellite. Five days later it passed within a
kilometer. Replayed on the orbit data that was public on each of those days, Kessler
raises its alert on 13 October at 03:55 UTC, 4.9 days before the closest pass. The
earlier sign, a turn into the same orbital plane, shows up on 16 May, 154 days before.

![The replay of the case: the three things a satellite has to match to settle next to another one, and the distance between the two over the final days](docs/images/kessler-case.jpg)

An honest limit: the plane rule was written after studying this case, so the May date
shows how the rule works, not how it does on a case it has never seen. The 26,332
orbit changes in the table above are the test for that. The Watch page replays the
case step by step, next to the independent analyses of it
([arXiv:2611.29531](https://arxiv.org/abs/2611.29531),
[KeepTrack](https://keeptrack.space/deep-dive/cosmos-2612-iceye-x36-rendezvous)).
Orbit data shows where a satellite went, not why.

## How it compares

If you fly a satellite, sign up with the official services first. They work from
better tracking data than the public gets. Kessler doesn't replace them. It does the
reading they leave to the operator.

| | What it gives | Who can use it |
|---|---|---|
| [Space-Track.org](https://www.space-track.org) (U.S. Space Force) | The official catalog and conjunction messages | Anyone with a free account; operators get the messages for their own satellites |
| [TraCSS](https://space.commerce.gov/traffic-coordination-system-for-space-tracss/) (U.S. Office of Space Commerce) | Screening every four hours from the high-accuracy catalog and operators' own orbit plans. In its pilot phase | Registered operators, free |
| [SpaceX space-safety platform](https://docs.space-safety.starlink.com/) | Screening within a minute of an operator sending its planned path | Operators, free |
| [CelesTrak SOCRATES Plus](https://celestrak.org/SOCRATES/) | A public list of every pass under 5 km in the coming week | Anyone |
| **Kessler** | From the same public data: events sorted by who can act, approach alerts, a checked log in plain words, an assistant, avoidance plans | Anyone, on their own computer |

Others work on approach detection too, for example
[PairWatch](https://arxiv.org/abs/2610.39679).

## Limits

- Public orbit data is good to about a kilometer and can be a day old. A collision
  chance worked out from it is a reason to look, not a reason to burn.
- An approach alert comes as fast as the data does. A fast flight is over before the
  first public orbit appears.
- Kessler has to see a move to judge it. It compares two orbit readings at most three
  days apart, so a move made while Kessler was not running is never checked.
- The check covers what the database can settle. A wrong judgment in the log ("this
  can wait") is not something it can catch.
- Nothing here is certified for operations.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Optional but recommended: a free Space-Track account for the full catalog and the
# official messages, and an Anthropic key for Kessler SI and the watch log.
cp .env.example .env   # edit, then: set -a; source .env; set +a

# One refresh: download the catalog, screen the next 72 hours, score every event.
# Without Space-Track credentials the catalog is small (CelesTrak's full list is
# closed to scripts). --demo adds labeled example message histories, so the trend
# charts have something to show on a new database (see "Real and demo data").
.venv/bin/python -m backend.app.ingestion.pipeline --demo

# The app, on http://127.0.0.1:8000
.venv/bin/uvicorn backend.app.main:app --reload
```

Set `KESSLER_REFRESH_INTERVAL_H=6` to refresh on a schedule and `KESSLER_WATCH_MODE=1`
to have the SI write a checked log after each refresh (this spends API credits). The
accuracy reports can be measured again on your own data:

```bash
.venv/bin/python scripts/validation/si_logs.py            # the logs, and planted mistakes
.venv/bin/python scripts/validation/official_warnings.py
.venv/bin/python scripts/validation/approaches.py
.venv/bin/python scripts/validation/steering.py
.venv/bin/python scripts/validation/socrates.py socrates.csv   # see the script for the file
```

## Architecture

```
CelesTrak · Space-Track (orbits, register, messages)   ESA Kelvins data (training)
        │                                                      │
        ▼                                                      ▼
backend/app/ingestion/                          backend/app/models/
  celestrak.py / spacetrack.py   fetch            pc.py           collision chance
  satcat.py      who owns it, does it work        risk_model.py   VIGIL (xgboost)
  propagate.py   SGP4                             anomaly.py      burns, who steers
  screening.py   close-approach search            approach.py     approach watch
  pipeline.py    one refresh, start to end        maneuver.py     avoidance plan
        │                                         lab/            the research code
        └──────────► SQLite or Postgres ◄──────────────┘
                          │        backend/app/assistant/   Kessler SI, watch log,
                          │                                 and the check (factcheck.py)
                          │        backend/app/scenarios/   Time Machine
                          │        backend/app/spaceweather.py, snapshot.py
                          ▼
                backend/app/api/   (FastAPI, 47 routes)
                          │
                frontend/   (plain JavaScript, no build step, light and dark)
   Overview · Watch · Alerts · Fleet · Time Machine · Model · About · Object
   · Protect a satellite · Ops wall · Slides
```

The slides are a page of the app too: `/deck.html` is a short presentation that reads
its numbers from the running app, `/deck.html?full` adds the longer cut, and
`/deck.html?slides=title,gap,audit` shows only the slides named. Arrow keys move
between slides.

## API

| Endpoint | Purpose |
|---|---|
| `GET /status` | Catalog size, event counts by who can act, open approaches, data age |
| `GET /objects`, `GET /objects/{norad_id}` | Tracked objects; one object with its orbit history and events |
| `GET /objects/{norad_id}/neighbors` | Satellites flying close to this one in the same orbit |
| `GET /objects/{norad_id}/track`, `/passes` | Ground track; passes over a ground station |
| `GET /conjunctions` | Active events by risk (`?risk=&who=steer\|operator\|nobody\|someone`) |
| `GET /conjunctions/{id}` | Every message and prediction for one event |
| `GET /conjunctions/{id}/ephemeris` | Both objects around the closest point (drives the simulator) |
| `POST /conjunctions/{id}/maneuver`, `/avoidance-plan` | A what-if burn; the smallest burn that clears the alert line |
| `GET /approaches`, `GET /approaches/{id}` | Approach alerts, with the distance over time |
| `GET /approaches/cases`, `/cases/{slug}` | Real cases replayed on the data public at the time |
| `GET /watchlog` | The SI watch logs, each with its check (`POST /watchlog/run` writes one) |
| `GET /validation` | The accuracy reports |
| `GET /risk/{id}`, `/explain` | The model's forecast and what moved it |
| `GET /model/card`, `/model/benchmark` | How the model was trained and tested |
| `GET /changes`, `/anomalies`, `/reentry` | What changed between refreshes; orbit changes; objects coming down |
| `GET /fleet/positions` | Where everything is right now (drives the globe) |
| `GET/POST /user-objects`, `/from-catalog`, `/{id}/screen`, `/{id}/window-scan` | Your own satellites and planned orbits |
| `GET /scenarios`, `/scenarios/{id}`, `/ephemeris`, `/debris` | Time Machine |
| `GET /spaceweather`, `/impact`, `/orbit` | Live NOAA conditions and what they do to orbits |
| `POST /assistant/chat`, `/chat/stream`, `GET /assistant/tools` | Kessler SI |
| `POST /assistant/narrate`, `/tts` | Narration for a replay, and its voice |
| `GET /reports/{id}` | Printable reports written by the assistant |
| `POST /ingest/refresh` | Development only: run a refresh |

Interactive docs are at `/docs`. The exact response shapes are in `docs/CONTRACTS.md`,
the design notes for the larger features are in `docs/v2/`, and `docs/WRITEUP.md` tells
how each part works, what went wrong along the way and how it was tested.

## Kessler SI and the watch log

Kessler SI is the assistant at the bottom right of every page. It runs on the server
as a tool loop on `claude-opus-5-5` (change it with `KESSLER_SI_MODEL`). Its data
tools read the live database, and its interface tools move the app: open a page,
select an object on the globe, set a filter, start a replay. Reports it writes are
built from database rows and served at `/reports/{id}`. It needs `ANTHROPIC_API_KEY`
on the server. Without one, the app says so in plain words.

The watch log uses the same data tools, read-only. What comes back goes through
`backend/app/assistant/factcheck.py` before it is stored:

1. Fixed patterns find the statements: an event, a time, a miss distance, a chance, a
   count, a satellite's status, an orbit change.
2. Each one is looked up in the database as it was when the log was written.
3. Wrong statements go back to the model with the value on record, at most twice.
   Numbers that match nothing go back once.
4. The log is stored with its result: how many statements were checked, how many
   matched, and where each leftover is in the text. The page shows a green count or a
   red one, and a click on a marked phrase shows the value on record.

The check has no SI in it, so it can't be talked into anything.

## Risk model

- **Collision chance from public data.** Public orbit data comes without error
  bars, so Kessler assumes them: 300 m at the time of measurement, growing by 400 m
  a day. The chance then follows from the standard method for a fast pass. The
  assumptions are in `backend/app/config.py` and `backend/app/models/pc.py`. They
  are fair defaults, not an operator's numbers, and an official message replaces
  them whenever there is one.
- **Trained model (`vigil-0.4`).** `backend/app/models/train.py` trains an xgboost
  regressor on the ESA Kelvins Collision Avoidance Challenge dataset (162,634 CDMs,
  12,929 usable events; public archive at https://zenodo.org/record/4463683, unzip
  `train_data.csv` into `data/kelvins/`). The simple guess is that the latest chance
  stays the same. It is ESA's published baseline and it is hard to beat. At or above
  the high-risk line VIGIL repeats that guess. Below the line it predicts how far the
  chance will move from its latest value. On 2,586 events kept out of training, the
  squared error is **17.81 against 22.59** for the simple guess (21% less), a figure
  that low-risk events dominate. On the 76 high-risk events it is **13.77 against
  14.87**, and that gap changes with the random seed (13.77 to 14.93), so read it as
  about even.
- **The bar it had to clear.** `train.py` holds a rule set before testing: no more
  than 2% worse than the simple guess on high-risk events, and at least 10% better
  overall. A model that fails is not saved, and the app keeps using a plain rule
  (`heuristic-0.1`). Every stored prediction names its `model_version`.

## Research: the VIGIL Lab

The paper is on Zenodo as a preprint: *Is the latest message still the best forecast? A
pre-registered re-evaluation of machine learning for satellite collision risk*,
https://doi.org/10.5281/zenodo.23457857.

`backend/app/models/lab/` re-evaluates machine learning on ESA's Collision Avoidance
Challenge in four pre-registered rounds. Each round's plan and frozen code were
committed before its real-data runs, and ESA's official test set was scored once in
each of the first two rounds, then closed. The
plans and their results are in `docs/v2/vigil-lab.md`, every report is in `reports/`,
and `scripts/paper_assets.py` rebuilds every figure, table and number in the paper
from those reports (it needs matplotlib). This repository starts from a clean snapshot
of the project; the original commit history, which dates each pre-registration, is
kept as a git bundle that editors and reviewers can ask for, and
`scripts/check_history.py` checks it against the paper.

- On the official score, no model beats the simple guess (0.694, lower is better)
  with confidence. The first version got 0.682. The second, with its decision line
  set for the test's published mix of events, got 0.661: 4.7% better, with a range
  from 14.0% better to 3.6% worse, so the gain could still be luck.
- As a false-alarm filter it helps, in a post-hoc check: it removes 24% of the simple guess's false
  alarms and keeps 96% of its real warnings. The latest chance alone, used the same
  way, removes 10%.
- Early warning (VIGIL-E) was tried and left out: it does not clearly beat the
  latest chance at picking the events that turn serious.

## Real and demo data

A new database has one message per event per refresh, so trends need several
refreshes, as in real operations. `--demo` adds earlier example messages worked out
from the real geometry. They are stored with `source='demo'`, the page footer says
that example data is present, and real rows are never changed.

With `SPACETRACK_IDENTITY` and `SPACETRACK_PASSWORD` set, each refresh also downloads
the newest public conjunction messages from Space-Track.org (`source='spacetrack'`).
Those messages carry no relative speed, so Kessler takes it from its own screening of
the same event, or from SGP4 on both objects' latest orbit data. A message with no
speed to be had is skipped and counted, never filled in. When an event has official
messages, the lists and the model use them ahead of Kessler's own estimate.

## Deployment

SQLite needs no setup. Set `KESSLER_DATABASE_URL=postgresql://...` to use Postgres
instead (a small adapter in `backend/app/db.py` translates the SQL). `deploy/` has a
Dockerfile and a `docker-compose.yml` that run the app on Postgres:

```bash
cd deploy && docker compose up --build
```

Space-Track's conjunction messages may not be passed on. Set `KESSLER_PUBLIC_VIEW=1`
on any screen other people can see: a public server, a recording, a talk. The events
that come from those messages still count in every total, but no list, page, tool or
log shows them, and the top bar says "Public view". `KESSLER_SPACETRACK_CDMS=0` goes
further and stops downloading them. A snapshot file holds them too: keep it private.

## Running without a network

1. **Take a snapshot first.** After a good refresh, run
   `.venv/bin/python -m backend.app.snapshot export data/snapshots/demo.json.gz`.
   Later, start with `KESSLER_SNAPSHOT=data/snapshots/demo.json.gz` and an empty
   database. The app loads the snapshot and the header says "Offline snapshot" with
   its real age, so nothing pretends to be live.
2. **The 2009 collision.** Time Machine replays the orbit data Space-Track published
   before the event, and says so on screen. To fetch it again with your own
   credentials: `.venv/bin/python scripts/fetch_scenario_tles.py`.
3. **The approach cases.** `scripts/fetch_approach_cases.py` downloads the orbit
   history behind the replayed cases, and `scripts/backfill_approaches.py` runs the
   approach rule over all the history a database already holds.
4. **Keys.** Kessler SI and the watch log need `ANTHROPIC_API_KEY`, and the voice
   needs `ELEVENLABS_API_KEY`. Without them, the app says so in plain words.

## Development

```bash
.venv/bin/python -m pytest backend/tests -q   # offline, on temporary databases
for f in frontend/js/*.js; do node --check "$f"; done
```

The SQL stays portable between SQLite and Postgres. The frontend is plain JavaScript
with its fonts in the repository: no CDN, no npm, no build step.

## Not done yet

- Use the real error bars when an official message carries them
  (`pc.compute_pc_from_covariance` is written but not wired in).
- Run the approach rule on the supplemental orbit data some operators publish, which
  is faster than the public catalog.
- Measure the check on logs written after it was built, as they accumulate.

## Credits

- Orbit data and the satellite register: [CelesTrak](https://celestrak.org) and
  [Space-Track.org](https://www.space-track.org) (the U.S. Space Force's public
  catalog). The list Kessler's screening is compared with is CelesTrak's
  [SOCRATES Plus](https://celestrak.org/SOCRATES/).
- Risk-model training data: the ESA Kelvins Collision Avoidance Challenge dataset
  ([Zenodo 4463683](https://zenodo.org/record/4463683)).
- Collision facts in Time Machine: NASA Orbital Debris Quarterly News, April 2009.
  Its orbit data, and that of the replayed approach cases, is Space-Track's archive
  (gp_history), shared under USSPACECOM's blanket approval for basic data with
  citation.
- Earth imagery and coastlines: see `frontend/textures/CREDITS.txt`.
- Space weather: [NOAA SWPC](https://www.swpc.noaa.gov) live feeds, and air density
  from NRLMSIS 2.1 via [pymsis](https://github.com/SWxTREC/pymsis).
- Fonts: Inter and JetBrains Mono (SIL OFL), vendored in `frontend/fonts/`.

The repository holds no bulk data: only the trained model, the reports, and the orbit
data of a few objects (the 2009 replay, the approach cases and the test files). The
accuracy reports give totals only, because Space-Track's conjunction messages may not
be passed on. Data from CelesTrak, Space-Track.org, ESA and NOAA stays under its
providers' terms.

## Citing

For the VIGIL Lab results, cite the paper:

> Vazquez, N. (2026). Is the latest message still the best forecast? A pre-registered
> re-evaluation of machine learning for satellite collision risk. Zenodo.
> https://doi.org/10.5281/zenodo.23457857

For the software, GitHub's "Cite this repository" button gives a citation from
`CITATION.cff`. Every release is archived on Zenodo:
https://doi.org/10.5281/zenodo.23448061 always points to the latest version, and v1.0 is
https://doi.org/10.5281/zenodo.23448062.

## License

MIT; see `LICENSE`. The vendored fonts and imagery keep their own licenses
(`frontend/fonts/`, `frontend/textures/CREDITS.txt`).
