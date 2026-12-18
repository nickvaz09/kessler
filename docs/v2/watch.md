# Watch: who can act, approach watch, the checked log, accuracy

This note specifies what was added on top of `docs/CONTRACTS.md` to turn Kessler from
a monitor into a watch officer. Everything here is read-only for the browser except
`POST /watchlog/run`.

## 1. The register, and who can act

`backend/app/ingestion/satcat.py` stores CelesTrak's satellite catalog (SATCAT) once
a day: `satellites.ops_status`, `owner`, `launch_date`. `satcat.is_working(code)` is
true for `+ P B S X`, false for `- D`, and `None` for `?` or no code.
`satcat.owner_name(code)` gives a plain name for every owner code.
`python -m backend.app.ingestion.satcat satcat.csv` loads a file by hand.

`backend/app/models/anomaly.py` records every orbit change it finds in the
`maneuvers` table (`satellite_id, from_epoch, to_epoch, kind, delta_sma_km,
delta_inc_deg, found_at`). Two element sets more than three days apart don't make
an orbit change (`MAX_PAIR_DAYS`): over a longer gap one burn can't be told from slow
drift. `scripts/backfill_approaches.py` builds the table again from the history. It
keeps the differences across wider gaps under a `kind` that ends in `_gap`, which
nothing counts. They are there so that a statement in an old log can be looked up. A satellite **steers** when it changed its own height at
least twice within 30 days in a low, near-circular orbit above 350 km. The time of
the latest such change is kept in `satellites.steers_at`.

Every object in every response carries the same six fields:

```
works: true|false|null     status: "operational"|…|null (payloads only)
owner: "US"|null           owner_name: "United States"|null
steers: bool               steered_at: ISO|null
```

Every close approach carries `who`, from `api.conjunctions.who_can_act`:

| `who` | Meaning |
|---|---|
| `steer` | one of the two steers, so its operator can move it |
| `operator` | one of the two works, but was never seen to steer |
| `nobody` | no working satellite on record |

`GET /conjunctions?who=steer|operator|nobody|someone` filters on it (`someone` is
`steer` or `operator`). `GET /status` adds `critical_actionable` (critical events
with `who` other than `nobody`), `critical_steerable`, `critical_nobody`,
`approaches_open`, `satellites_screened`, `data_age_h` and `stale`.

## 2. The watch list

`config.WATCHLIST_OWNERS` (default `("US",)`, off with `KESSLER_WATCHLIST=0`) adds
every working low-orbit payload of those owners to the screening, except the names
matching `config.WATCHLIST_EXCLUDE` (large fleets and military series). Stations and
CubeSats report passes under 15 km, the watch list under 2 km
(`WATCHLIST_THRESHOLD_KM`).

`screening.screen_all(catalog, tiers, *, start, window_hours, workers)` takes
`tiers = [(norad ids, threshold_km), …]`, sorts the primaries by height, cuts them
into groups of at most 40 that span at most 60 km, gives each group only the objects
that reach its heights, and runs the groups in `KESSLER_SCREEN_WORKERS` processes.
It returns `(events, satellites_screened)`. The events are the ones `screen()`
returns for the same input. Any script that calls it needs an
`if __name__ == "__main__":` guard, because the workers are spawned.

## 3. Approach watch

`backend/app/models/approach.py`. After every recorded orbit change of a low-orbit
payload, the mover's new orbit is compared with every other low-orbit payload:

| Kind | Rule (`config.APPROACH_*`) |
|---|---|
| `plane` | the burn brought the two orbital planes at least 0.1° closer, to within 0.2°, with heights within 5 km |
| `alongside` | planes within 0.2°, heights within 2 km, and within 1,000 km along the orbit |

Either counts only if it did not hold just before the burn. Same series or same
launch is left out. A crew or cargo ship at a space station is kept with
`expected: true`. An alert stays open until the pair drifts past 1.0°, 10 km or
3,000 km, or one of them has had no orbit data for 30 days.

Table `approaches`: `mover_id, target_id, kind, maneuver_at, detected_at, origin
('live'|'replay'), expected, delta_sma_km, delta_inc_deg, dv_ms, before_json,
after_json, latest_json, closest_km, closest_at, last_checked_at, status
('active'|'ended')`, unique on `(mover_id, target_id, maneuver_at)`.
`origin: 'replay'` marks an alert found by running the rule over stored history
(`scripts/backfill_approaches.py`), and every page that shows it says so.

```
GET /approaches?limit=
  {open, count, items: [Approach], rule: {plane_deg, height_km, along_km, turn_deg,
   turn_height_km}, checked_7d: {orbit_changes, satellites}, cases: [{slug, title,
   summary}]}

Approach = {id, kind, status, origin, expected, mover: Object, target: Object,
  same_owner, maneuver_at, detected_at, delta_sma_km, delta_inc_deg, dv_ms,
  before: Gap, after: Gap,
  latest: Gap + {at, drift_km_day, range_km, next72_min_km, next72_min_at, data_age_h},
  closest_km, closest_at, last_checked_at}
Gap = {plane_deg, height_km, along_km}

GET /approaches/{id}
  Approach + {bin_hours, distance: [[ISO, min_km, max_km], …], rule,
   burns: [{satellite: "mover"|"target", at, kind, delta_sma_km, delta_inc_deg}],
   also: [Approach]}                       404 when unknown

GET /objects/{norad_id}/neighbors
  {norad_id, items: [{id, norad_id, name, intl_designator, plane_deg, height_km,
   along_km, together}], approaches: [Approach]}

GET /approaches/cases            {cases: [{slug, title, summary}]}
GET /approaches/cases/{slug}
  {slug, title, summary, consent, reports: [{at, text, source, url}], mover, target,
   period: [ISO, ISO], alerts: [{kind, mover, target, before, after, dv_ms, expected,
   maneuver_at, known_at, delta_sma_km, delta_inc_deg}], burns, gaps: [[ISO,
   plane_deg, height_km, along_km], …], distance, close_up, closest: {km, at, note},
   lead: {first_alert_at, first_days, alongside_at, alongside_days}, element_sets,
   source, rule}
```

`checked_7d` counts what the rule looked at (`approach.judged`): orbit changes by
payloads in low orbit, one for each satellite and element set.

A case is a stored orbit history (`backend/app/scenarios/approaches/<slug>.json`, fetched
with `scripts/fetch_approach_cases.py`) replayed with the live rule, using at each
moment only the orbits that were public by then (`known_at`).

## 4. The watch log and its check

`service.watch_pass` runs one tool loop with the data tools only and returns
`summary_md` (at most 1,800 characters of markdown bullets, in plain words: times as
"17 Dec 20:12 UTC", chances as "1 in 4,300" copied from a tool's `odds` field) and
`spoken` (at most 450 characters).

`backend/app/assistant/factcheck.py` then checks both texts. `check(facts, summary,
spoken)` returns claims of these kinds: `event, miss, speed, pc, tca, level, cdms,
name, total, status, orbit, approach, run, weather`. Wrong claims go back to the
model with the database's value for at most `FACTCHECK_ROUNDS = 2` rounds. Numbers
no rule covers go back once. The result is stored in `watchlog.meta_json`.

```
GET /watchlog?limit=&before=
  {entries: [{id, created_at, model, summary_md, spoken, spoken_sig, check}],
   total, can_write}

check = {checked, ok, wrong, unchecked, data_until,
  claims:        [{kind, text, start, end, ok, fact}],   offsets into summary_md
  spoken_claims: [{kind, text, start, end, ok, fact}],   offsets into spoken
  loose: [[start, end], …], spoken_loose: [[start, end], …],   numbers with no rule
  rounds, corrected: [str], audited?: true}
```

`before` is an entry id and pages backward. `can_write` is true when the server has
an API key. `audited: true` marks an older entry that was checked afterwards by
`scripts/validation/si_logs.py --store`. `check` is `null` for an entry never
checked. `POST /watchlog/run` writes one entry (503 without a key, 429 when the
latest entry is under 30 minutes old).

Frontend: `KWatch` (`js/watchkit.js`) renders a log with its checks
(`renderLog(md, check)`, `badge(check)`, `wireChecks(root, checkOf)`), and the
approach pieces (`whoChip`, `statusLine`, `approachTitle`, `approachStory`,
`distanceChart`). A checked phrase is underlined, a wrong one is red, and selecting
either shows `fact`.

## 5. Accuracy reports

`scripts/validation/<name>.py` writes `reports/validation/<name>.json` (totals only),
and `GET /validation` serves `{reports: {<name>: {measured_at, …}}}`. A missing or
unreadable report is left out.

| Report | Measures |
|---|---|
| `si_logs` | `audit` (every statement in the stored logs against the data of the time, with causes) and `planted_errors` (`planted = caught + marked + missed`, also `by_kind`) |
| `approaches` | `record` (alerts over all stored history, and the count at looser limits) and `station_visits` |
| `official_warnings` | Kessler's screening next to public Space-Track warnings |
| `socrates` | Kessler's screening next to CelesTrak's SOCRATES Plus list, on the same orbits |
| `steering` | objects that can't steer, marked as steering |

The assistant reads the same reports through `get_accuracy` (29 tools in all;
`get_approaches` is the other new one).

## 6. Shared reads

`api.conjunctions.active_summaries(conn, now=None)` returns the active events once
per data state: the key is the database path, the register's update time, the
latest refresh run and the highest ids of `conjunctions`, `cdm_messages` and
`risk_predictions`. A copy is reused for at most `KESSLER_ACTIVE_CACHE_S` seconds
(default 300; 0 turns it off, as the tests do). Callers get copies and must not rely
on events that have passed since.

The server warms `/status` and `/model/card` in a background thread at start.

### The public view

Space-Track's conjunction messages may not be passed on. `config.public_view()`
(`KESSLER_PUBLIC_VIEW=1`, read on every call) is the view for a screen other people
can see. An event is `official` when it has a message from Space-Track
(`source='spacetrack'`).
Official events count in every total and are shown nowhere:

- `query_summaries` and `active_summaries` leave them out unless the caller passes
  `everything=True`. Only code that counts may ask for everything (`/status`, the
  totals of `/changes`, the count behind `withheld`).
- `GET /conjunctions` adds `withheld`: how many events matched the filters and were
  left out. `count` and `items` describe what is shown.
- Every route and tool that takes an event id asks `require_shown(conn, id)` first:
  404 with "comes from an official warning". That covers the event, its ephemeris,
  maneuver, avoidance plan, risk, explanation, narration and report.
- `/status` always has `official_events` (active ones) and `public_view`.
  Every summary item has `official`.
- `GET /watchlog`: a stored log that names an official event (in its text, its
  spoken version or a checked statement), or that has no check to prove it names
  none, comes with `withheld: true`, empty texts and a check cut down to its totals.
  A log written while the view is on is written from tools that leave official events
  out, so it can be shown.
- The SI's list tool returns `withheld` and a `note` when it leaves events out, and
  its instructions tell it to give totals from `get_status` and nothing else.

The fact-check counts with its own SQL, so "36 critical events nobody can act on" is
still verified in the public view.

## 7. The benchmark card

`GET /model/card` `benchmark` (built by `models/lab/benchmark_card.py` from the
reports under `reports/`, each named with its hash in `sources`):

```
vigil: {L, delta_pct_vs_baseline, ci975_pct: [lo, hi], placement, first_look_L,
        decision, gate_status, locked_before_testing, code}
false_alarms: {calls, stay_high_risk, removed_pct, kept_pct,
               latest_risk_removed_pct, latest_risk_kept_pct, evaluation}
early_warning: {research: {pr_auc, latest_risk_pr_auc, …}, app_features: {…}}
```

## 8. Pages

- **Overview** leads with the critical events someone can act on, then the open
  approach alert. The right column shows the latest log with its check.
- **Watch** (`watch.html`): the latest log, the check, approach alerts, the replayed
  cases, the accuracy figures and tables, and every earlier log. `watch.html?log=286`
  links to one log: it is shown unfolded above the earlier ones, however old it is.
- **Alerts**: a `who` chip on every row and a "someone can act" filter.
- **Object**: close approaches first, then neighbors in the same orbit, the register
  status and owner.
- **Ops wall**: what needs action first, then the approach alert.

Dates are day-first in UTC ("17 Dec, 19:59 UTC", `FMT.when`). Collision chances are
shown as odds ("1 in 4,300", `FMT.pcOdds`) with the exact figure one level down.
