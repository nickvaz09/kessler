/* Kessler - "How often is Kessler right?" on the Watch page: what the accuracy
   tests measured (GET /validation, written by scripts/validation). The figures,
   then every table behind them. A report the server doesn't have is left out. */
'use strict';

(() => {
  const esc = FMT.esc;
  const n = FMT.num;

  const pct = (part, of, digits = 1) => {
    const v = (100 * part) / of;
    return `${v.toFixed(v === 100 ? 0 : digits)}%`;
  };
  const day = (iso) => KWatch.dayOf(iso, { year: true });

  const CAUSE = {
    'wrong total from a Kessler tool': ['Repeated a wrong total from one of Kessler’s own tools', 'Both tools fixed'],
    'dead satellite called active': ['Called a dead or unknown satellite active', 'The SI now gets each satellite’s status'],
    'slip by the model': ['Misread or mistyped a value', 'The check sends these back to the SI'],
  };
  const KIND = {
    tca: 'Time of closest approach', miss: 'Miss distance', speed: 'Relative speed',
    pc: 'Collision chance', cdms: 'Number of messages', total: 'Counts', run: 'Data update',
    level: 'Risk level', event: 'Event number', orbit: 'Orbit change', name: 'Satellite name',
  };

  /* --- the figures ----------------------------------------------------------- */

  function tiles(r) {
    const out = [];
    const add = (figure, title, text) => out.push({ figure, title, text });
    if (r.si_logs) {
      const a = r.si_logs.audit;
      const p = r.si_logs.planted_errors;
      const tool = a.causes['wrong total from a Kessler tool'] || 0;
      add(pct(a.statements - a.wrong, a.statements), 'of the SI’s checked statements were right',
        `${n(a.wrong)} of ${n(a.statements)} were wrong in its first ${n(a.logs)} logs. ${n(tool)} of those came from two bugs in Kessler’s own tools, now fixed.`);
      add(pct(p.caught, p.planted, 0), 'of planted mistakes were caught',
        `${n(p.planted)} right statements were made wrong on purpose. The check caught ${n(p.caught)}, marked ${n(p.marked)} as unchecked and missed ${n(p.missed)}.`);
    }
    if (r.official_warnings) {
      const w = r.official_warnings;
      add(pct(w.found, w.compared, 0), 'of official U.S. collision warnings were found',
        `Kessler found ${n(w.found)} of ${n(w.compared)} on its own. It was typically ${w.time_error_s.median} seconds and ${n(w.miss_error_m.median)} meters off.`);
    }
    if (r.socrates) {
      const s = r.socrates;
      add(`${n(s.found)} of ${n(s.pairs)}`, 'close approaches listed by the standard tool were found',
        `CelesTrak lists them with STK, the commercial tool operators use. On the same orbits Kessler found each one at the same moment, and 99 in 100 within ${n(Math.ceil(s.miss_difference_m.p99))} meters.`);
    }
    if (r.approaches) {
      const v = r.approaches.station_visits;
      const rec = r.approaches.record;
      add(`${n(v.caught)} of ${n(v.seen_before_arrival)}`, 'ships seen flying to a space station raised an alert',
        `But public orbit data is slow: the alert usually came ${Math.round(v.hours_from_arrival_to_alert_median)} hours after the ship arrived, and ${n(v.ships - v.seen_before_arrival)} more ships got there before their first data came out.`);
      const real = rec.alerts.filter((a) => !a.expected);
      const visits = rec.alerts.length - real.length;
      add(n(rec.alerts.length), `alerts from ${n(rec.orbit_changes)} orbit changes since July`,
        `${real.map((a) => esc(a.mover)).join(', ') || 'None'} moved in next to another operator’s satellite. The other${visits === 1 ? ' was a ship' : 's were ships'} arriving at a space station.`);
    }
    if (r.steering) {
      const d = r.steering.groups['debris and rocket stages'];
      const dead = r.steering.groups['dead satellites'];
      add(`${d.percent}%`, 'of dead objects were mistaken for ones that can steer',
        `${n(d.seen_to_steer)} of ${n(d.objects)} pieces of debris and rocket stages, and ${n(dead.seen_to_steer)} of ${n(dead.objects)} dead satellites.`);
    }
    return out;
  }

  /* --- the tables behind them --------------------------------------------------- */

  const table = (head, rows) =>
    `<div class="tbl-scroll"><table class="tbl"><thead><tr>${head.map((h) =>
      `<th${h.num ? ' class="num"' : ''}>${h.name}</th>`).join('')}</tr></thead><tbody>${rows.map((r) =>
      `<tr>${r.map((c, i) => `<td${head[i].num ? ' class="num"' : ''}>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  const num = (name) => ({ name, num: true });
  const txt = (name) => ({ name });

  function block(title, note, body, at) {
    return `<section class="acc"><h3>${title}</h3><p>${note}</p>${body}` +
      `<p class="acc__at">Measured ${esc(day(at))}</p></section>`;
  }

  function blocks(r) {
    const out = [];
    if (r.si_logs) {
      const a = r.si_logs.audit;
      const p = r.si_logs.planted_errors;
      out.push(block('What was wrong in the logs',
        `All ${n(a.logs)} logs from ${esc(day(a.from))} to ${esc(day(a.to))}, before the check existed, compared with the data Kessler had at the time. ${n(a.numbers_not_checked)} more numbers had no record to compare with.`,
        table([txt('Mistake'), num('Found'), txt('Since then')], Object.entries(a.causes)
          .sort((x, y) => y[1] - x[1]).map(([k, v]) => [(CAUSE[k] || [esc(k)])[0], n(v), (CAUSE[k] || ['', ''])[1]])),
        r.si_logs.measured_at));
      const kinds = Object.entries(p.by_kind).sort((x, y) => y[1].caught / y[1].planted - x[1].caught / x[1].planted);
      out.push(block('Planted mistakes, by type',
        'One digit changed, or a value swapped with another one from the same log. The check was improved on these same logs, so it may catch a little less in new ones.',
        table([txt('Changed'), num('Planted'), txt('Caught'), num('Marked'), num('Missed')], kinds.map(([k, v]) => {
          const share = (100 * v.caught) / v.planted;
          return [KIND[k] || esc(k), n(v.planted),
            `<span class="acc-bar"><i style="width:${share.toFixed(1)}%"></i></span><span class="acc-pct">${share.toFixed(share > 99.5 && share < 100 ? 1 : 0)}%</span>`,
            n(v.marked), n(v.missed)];
        })), r.si_logs.measured_at));
    }
    if (r.official_warnings) {
      const w = r.official_warnings;
      out.push(block('Official collision warnings',
        `The U.S. Space Force publishes warnings for events it tracks with better data. ${n(w.no_fresh_orbit_data)} of ${n(w.warnings)} were left out because there was no fresh public orbit data for them.`
          + (w.no_working_satellite == null ? '' : ` In ${n(w.no_working_satellite)} of the ${n(w.warnings)}, neither object was a working satellite.`),
        table([txt('Kessler’s own pass came within'), num('Warnings found')],
          Object.entries(w.found_percent_by_km).map(([km, share]) => [`${km} km`, `${share.toFixed(1)}%`])),
        w.measured_at));
    }
    if (r.socrates) {
      const s = r.socrates;
      out.push(block('Next to the standard tool',
        `CelesTrak runs STK over the public catalog and lists every pass under ${n(s.within_km)} km in the coming week (SOCRATES Plus, ${n(s.listed_passes)} passes). Kessler screened the same week with the ${n(s.objects_with_the_same_orbit)} objects for which it had stored the very same orbit data. This shows the search and the orbit math are right. Whether public orbit data is good enough is what the official warnings measure.`,
        table([txt('Compared'), num('Result')], [
          ['Pairs in the SOCRATES list', n(s.pairs)],
          ['Found by Kessler', `${n(s.found)} <span class="dim">(${pct(s.found, s.pairs, 1)})</span>`],
          ['Difference in time, typical', `${s.time_difference_s.median.toFixed(3)} s`],
          ['Difference in time, largest', `${s.time_difference_s.max.toFixed(3)} s`],
          ['Difference in miss distance, typical', `${s.miss_difference_m.median} m`],
          ['Difference in miss distance, 99 in 100 under', `${s.miss_difference_m.p99} m`],
          ['Difference in miss distance, largest', `${s.miss_difference_m.max} m`],
          ['Kessler’s pairs with one working satellite', n(s.kessler_pairs_with_one_working_satellite)],
          ['Missing from the SOCRATES list', n(s.not_listed)],
        ]), s.measured_at));
    }
    if (r.approaches) {
      const v = r.approaches.station_visits;
      const late = (x) => {
        if (!x.in_public_data_before_arrival) return '<span class="dim">Not in public data before it arrived</span>';
        if (!x.alert_known_at) return 'Missed';
        return `${Math.round((Date.parse(x.alert_known_at) - Date.parse(x.arrived)) / 3600000)} h after it arrived`;
      };
      out.push(block('Ships that flew to a space station',
        'The rule can only see a ship that has public orbit data before it arrives. Fast trips are over before the first data comes out. That is the limit of public data: it catches slow approaches, not quick ones.',
        table([txt('Ship'), txt('Arrived'), txt('Alert')], v.visits.map((x) =>
          [esc(x.ship), esc(day(x.arrived)), late(x)])), r.approaches.measured_at));
      const rec = r.approaches.record;
      const limit = (l) => [`${l.plane_deg}°`, `${n(l.height_km)} km`, `${n(l.along_km)} km`];
      const now = rec.alerts.filter((a) => a.kind === 'alongside').length;
      out.push(block('Why the limits are this tight',
        `The same ${n(rec.orbit_changes)} orbit changes, judged with looser limits. An alert is only useful if a person has time to read it.`,
        table([txt('Planes'), txt('Heights'), txt('Along the orbit'), num('Alerts')],
          [[...limit(rec.limits).map((x) => `<strong>${x}</strong>`), `<strong>${n(now)}</strong>`],
            ...rec.looser_limits.map((l) => [...limit(l), n(l.pairs)])]), r.approaches.measured_at));
    }
    if (r.steering) {
      const name = { 'working satellites': 'Working satellites', 'debris and rocket stages': 'Debris and rocket stages', 'dead satellites': 'Dead satellites' };
      out.push(block('Who can steer',
        '“Can steer” comes from orbit changes a satellite made itself. Dead objects can’t do that, so each one marked is a mistake. Many working satellites never move either.',
        table([txt('Group'), num('Objects'), num('Seen to steer')],
          Object.entries(r.steering.groups).map(([k, g]) => [name[k] || esc(k), n(g.objects), `${n(g.seen_to_steer)} <span class="dim">(${g.percent}%)</span>`])),
        r.steering.measured_at));
    }
    return out;
  }

  async function load() {
    const res = await fetch('/validation', { headers: { Accept: 'application/json' } });
    if (!res.ok) throw new Error(`/validation: ${res.status}`);
    const { reports } = await res.json();
    const figures = tiles(reports);
    if (!figures.length) return;
    document.getElementById('score').innerHTML =
      `<dl class="score">${figures.map((t, i) =>
        `<div class="score__tile${i === 0 && figures.length % 3 === 1 ? ' score__tile--lead' : ''}"><dd class="score__fig">${t.figure}</dd><dt>${t.title}</dt><dd class="score__txt">${t.text}</dd></div>`).join('')}</dl>` +
      `<details class="score__more"><summary>See how each number was measured</summary><div class="acc-grid">${blocks(reports).join('')}</div></details>`;
    document.getElementById('accuracy').hidden = false;
  }

  load().catch(() => { /* the section stays hidden */ });
})();
