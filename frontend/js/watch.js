/* Kessler - the Watch page.
   - Latest log: the SI's change-of-watch entry with every checked statement
     marked (watchkit.js), the check's result, and what was fixed first.
   - Approach watch: open alerts with their distance chart.
   - Cases: real approaches replayed by the live rule, with a play button.
   - Earlier logs, each with its own check.
   The accuracy figures are in accuracy.js. */
'use strict';

(() => {
  const $ = (id) => document.getElementById(id);
  const esc = FMT.esc;
  const POLL_MS = 60000;
  const PAST_PAGE = 12;

  FMT.startUtcClock($('utc-clock'));

  async function get(path) {
    const res = await fetch(path, { headers: { Accept: 'application/json' } });
    if (!res.ok) throw Object.assign(new Error(`${path}: ${res.status}`), { status: res.status });
    return res.json();
  }

  /* --- the latest log ------------------------------------------------------ */

  let entries = [];
  let total = 0;                        /* logs on the server */
  let older = false;                    /* more than the first 50 are loaded */
  const open = new Set();           /* earlier logs unfolded by the reader */
  let pastShown = PAST_PAGE;
  /* watch.html?log=286 puts that one log, unfolded, above the earlier ones: a link
     to a single log, however far back it is */
  const pinId = Number(new URLSearchParams(window.location.search).get('log')) || 0;
  let pinned = null;

  function checkOf(span) {
    const box = span.closest('[data-log]');
    const id = box && box.dataset.log;
    const e = entries.find((x) => String(x.id) === id) || (pinned && String(pinned.id) === id ? pinned : null);
    return e && e.check;
  }

  function claimRows(check) {
    return (check.claims || []).map((c) =>
      `<tr class="${c.ok ? '' : 'is-bad'}"><td>${esc(c.text)}</td>` +
      `<td>${KWatch.KIND[c.kind] || ''}</td><td>${esc(c.fact)}</td>` +
      `<td class="${c.ok ? 'yes' : 'no'}">${c.ok ? KWatch.TICK : KWatch.CROSS}<span class="sr-only">${c.ok ? 'matches' : 'does not match'}</span></td></tr>`).join('');
  }

  function renderCheck(e) {
    const c = e.check;
    if (!c) {
      $('check-body').innerHTML = '<p class="dim">This log was written before the check existed.</p>';
      return;
    }
    const fixed = c.corrected || [];
    const parts = [
      `<div class="check-big ${c.wrong ? 'is-bad' : 'is-ok'}">${FMT.num(c.ok)} <span>of ${FMT.num(c.checked)}</span></div>`,
      `<p class="check-sub">statements match Kessler’s records${c.wrong ? `. ${FMT.num(c.wrong)} ${c.wrong === 1 ? 'is' : 'are'} marked in red.` : '.'}</p>`,
    ];
    if (fixed.length) {
      parts.push('<h3 class="check-h">Fixed before saving</h3><ul class="fixes">' + fixed.map((f) =>
        `<li><del>${esc(f.text)}</del><span>${esc(f.fact)}</span></li>`).join('') + '</ul>');
    }
    if (c.unchecked) {
      parts.push(`<p class="check-note">${FMT.num(c.unchecked)} ${c.unchecked === 1 ? 'number has' : 'numbers have'} no record to compare with. ${c.unchecked === 1 ? 'It is' : 'They are'} shown with a dotted line.</p>`);
    }
    if ((c.claims || []).length) {
      parts.push(`<details class="check-all"><summary>See every check</summary><div class="tbl-scroll"><table class="tbl"><thead><tr><th>Log says</th><th>About</th><th>Database says</th><th><span class="sr-only">Result</span></th></tr></thead><tbody>${claimRows(c)}</tbody></table></div></details>`);
    }
    $('check-body').innerHTML = parts.join('');
  }

  function renderLatest() {
    const e = entries[0];
    const box = $('log-body');
    if (!e) {
      box.innerHTML = '<div class="empty"><strong>No logs yet</strong>The SI writes one after a data update when the watch is switched on.</div>';
      $('check-body').innerHTML = '<p class="dim">Nothing to check yet.</p>';
      $('log-badge').innerHTML = '';
      $('log-meta').textContent = '';
      $('log-legend').hidden = true;
      return;
    }
    if (box.dataset.log === String(e.id)) { tickMeta(); return; }
    box.dataset.log = e.id;
    box.innerHTML = e.withheld ? KWatch.withheld(true) : KWatch.renderLog(e.summary_md, e.check);
    $('log-badge').innerHTML = KWatch.badge(e.check);
    $('log-legend').hidden = !e.check || !!e.withheld;
    renderCheck(e);
    tickMeta();
  }

  function tickMeta() {
    const e = entries[0];
    if (e) $('log-meta').textContent = `${FMT.when(e.created_at)} · ${FMT.rel(e.created_at)}`;
  }

  /* first words of a log, without its markup */
  function gist(md) {
    const lines = String(md || '').split('\n').map((l) => l.replace(/^[\s#*-]+/, '').replace(/\*\*|`/g, '').trim())
      .filter((l) => l && !/^(watch log|change[- ]of[- ]watch|watch handover|watch)\b/i.test(l));
    return lines[0] || 'Log entry';
  }

  function renderPast() {
    const past = entries.slice(1).filter((e) => !pinned || e.id !== pinned.id);
    const box = $('past-list');
    if (!past.length && !pinned) {
      box.innerHTML = '<div class="empty">Earlier logs will collect here.</div>';
      return;
    }
    box.innerHTML = (pinned ? [pinned] : []).concat(past.slice(0, pastShown)).map((e) => {
      const isOpen = open.has(e.id);
      return `<article class="past__item${isOpen ? ' is-open' : ''}${e === pinned ? ' is-pinned' : ''}" data-log="${esc(e.id)}">` +
        `<button type="button" class="past__row" aria-expanded="${isOpen}">` +
          `<span class="past__when">${esc(FMT.when(e.created_at, { day: false }))}</span>` +
          `<span class="past__gist">${esc(e.withheld ? 'Not shown in the public view' : gist(e.summary_md))}</span>${KWatch.badge(e.check)}` +
          '<svg class="past__chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>' +
        '</button>' +
        (isOpen ? `<div class="past__body log">${e.withheld ? KWatch.withheld() : KWatch.renderLog(e.summary_md, e.check)}` +
          (e.check && e.check.audited ? '<p class="past__note">Written before the check existed. Checked later against the data Kessler had at the time.</p>' : '') + '</div>' : '') +
        '</article>';
    }).join('') + (total - 1 > pastShown
      ? `<button class="load-more" type="button" id="past-more">Show more · ${FMT.num(pastShown)} of ${FMT.num(total - 1)}</button>` : '');
  }

  async function morePast(btn) {
    if (entries.length - 1 < pastShown + PAST_PAGE && entries.length < total) {
      btn.disabled = true;
      const data = await get(`/watchlog?limit=50&before=${entries[entries.length - 1].id}`).catch(() => null);
      if (!data) { btn.disabled = false; btn.textContent = 'Couldn’t load more. Try again'; return; }
      entries = entries.concat(data.entries);
      older = entries.length > 50;
    }
    pastShown += PAST_PAGE;
    renderPast();
  }

  $('past-list').addEventListener('click', (ev) => {
    const more = ev.target.closest('#past-more');
    if (more) { morePast(more); return; }
    const row = ev.target.closest('.past__row');
    if (!row) return;
    const id = Number(row.parentElement.dataset.log);
    if (open.has(id)) open.delete(id); else open.add(id);
    renderPast();
    const again = $('past-list').querySelector(`[data-log="${id}"] .past__row`);
    if (again) again.focus({ preventScroll: true });
  });

  KWatch.wireChecks(document.querySelector('main'), checkOf);

  /* --- write one now ---------------------------------------------------------- */

  const runBtn = $('log-run');
  async function runLog() {
    runBtn.disabled = true;
    const steps = ['Reading the data…', 'Writing the log…', 'Checking it…'];
    let k = 0;
    runBtn.textContent = steps[0];
    const timer = setInterval(() => { k = Math.min(k + 1, steps.length - 1); runBtn.textContent = steps[k]; }, 11000);
    $('error-banner').hidden = true;
    try {
      const res = await fetch('/watchlog/run', { method: 'POST' });
      const body = await res.json();
      if (!res.ok) throw Object.assign(new Error(body.detail || res.statusText), { status: res.status });
      await loadLogs();
      $('log-body').scrollIntoView({ behavior: 'smooth', block: 'center' });
    } catch (err) {
      $('error-banner').textContent = err.status === 429
        ? 'The latest log is less than 30 minutes old, so Kessler is keeping that one.'
        : 'The SI couldn’t write a log right now. The rest of the page is up to date.';
      $('error-banner').title = err.message;
      $('error-banner').hidden = false;
    } finally {
      clearInterval(timer);
      runBtn.disabled = false;
      runBtn.textContent = 'Write a new log';
    }
  }
  runBtn.addEventListener('click', runLog);

  async function loadLogs() {
    const data = await get('/watchlog?limit=50');
    const next = Array.isArray(data.entries) ? data.entries : [];
    const changed = data.total !== total || (next[0] && next[0].id) !== (entries[0] && entries[0].id);
    /* keep the older pages already opened */
    entries = older && next.length ? next.concat(entries.filter((e) => e.id < next[next.length - 1].id)) : next;
    total = data.total;
    renderLatest();
    if (changed) renderPast();
    runBtn.hidden = !data.can_write;
  }

  async function loadPinned() {
    if (!pinId || pinned) return;
    const data = await get(`/watchlog?limit=1&before=${pinId + 1}`);
    const e = (data.entries || [])[0];
    if (!e || e.id !== pinId) return;             /* no such log: the page stays as it is */
    pinned = e;
    open.add(e.id);
    renderPast();
    const top = $('past-title').getBoundingClientRect().top + window.scrollY - 76;
    window.scrollTo({ top: Math.max(0, top) });
  }

  /* --- approach alerts ---------------------------------------------------------- */

  function fact(label, value, sub) {
    return `<div class="fact"><dt>${label}</dt><dd>${value}</dd>${sub ? `<span>${sub}</span>` : ''}</div>`;
  }

  function approachCard(a, rule) {
    const l = a.latest || a.after;
    const active = a.status === 'active';
    const h = Math.abs(l.height_km);
    const facts = [
      fact('Apart now', esc(KWatch.kmText(KWatch.apart(a))), active && l.next72_min_km != null
        ? `nearest in 72 h: ${esc(KWatch.kmText(l.next72_min_km))}` : ''),
      fact('Between their planes', `${l.plane_deg.toFixed(l.plane_deg < 0.1 ? 3 : 2)}°`, `alert limit ${rule.plane_deg}°`),
      fact('Height difference', h < 1 ? `${Math.round(h * 1000)} m` : FMT.km(h, 1), `alert limit ${rule.height_km} km`),
      fact('Nearest so far', esc(KWatch.kmText(a.closest_km)), a.closest_at ? esc(FMT.when(a.closest_at, { day: false })) : ''),
    ];
    const side = (o) => `<a href="/object.html?id=${encodeURIComponent(o.norad_id)}">${esc(o.name)}</a> <span class="dim">${KWatch.statusLine(o)}</span>`;
    return `<article class="panel ap" id="A${esc(a.id)}">` +
      '<div class="ap__hd">' +
        `<span class="chip ${active && !a.expected ? 'chip--elevated' : 'chip--nominal'}">${a.expected ? 'Expected' : active ? 'Open' : 'Over'}</span>` +
        `<span class="ap__id">Approach A${esc(a.id)}</span></div>` +
      `<h3 class="ap__title">${KWatch.approachTitle(a)}</h3>` +
      `<p class="ap__story">${KWatch.approachStory(a)}</p>` +
      `<p class="ap__sides">${side(a.mover)}<span class="ap__arrow" aria-hidden="true">→</span>${side(a.target)}</p>` +
      `<dl class="facts">${facts.join('')}</dl>` +
      '<div class="ap__chart"><h4>Distance between them</h4><div data-chart></div></div>' +
      `<p class="ap__note">${a.origin === 'replay'
        ? `Kessler’s approach rule is newer than this event. Run on the data Kessler had already downloaded, it raises this alert at ${esc(FMT.when(a.detected_at, { day: false }))}.`
        : `Alert raised ${esc(FMT.when(a.detected_at, { day: false }))}.`} Orbit data shows where a satellite went, not why.</p>` +
      '</article>';
  }

  function smallRow(a) {
    return `<li><span class="chip chip--nominal">${a.expected ? 'Expected' : 'Over'}</span>` +
      `<span>${KWatch.approachTitle(a)}</span><span class="dim">${esc(KWatch.dayOf(a.maneuver_at, { year: true }))}</span></li>`;
  }

  async function loadApproaches() {
    const data = await get('/approaches');
    const box = $('ap-list');
    const main = data.items.filter((a) => a.status === 'active' && !a.expected);
    const rest = data.items.filter((a) => !main.includes(a));
    const key = JSON.stringify(data.items.map((a) => [a.id, a.status, a.last_checked_at]));
    if (box.dataset.key !== key) {
      box.dataset.key = key;
      box.innerHTML = (main.length ? main.map((a) => approachCard(a, data.rule)).join('')
        : '<div class="panel empty"><strong>Nobody is moving in on anybody</strong>No satellite is in another operator’s orbit after a recent orbit change.</div>') +
        (rest.length ? `<ul class="panel ap-rest">${rest.slice(0, 6).map(smallRow).join('')}</ul>` : '');
      for (const a of main) drawApproach(a);
    }
    const c = data.checked_7d;
    const count = (n, word) => `<strong>${FMT.num(n)}</strong> ${word}${n === 1 ? '' : 's'}`;
    $('ap-foot').innerHTML = c.orbit_changes
      ? `In the last 7 days Kessler checked ${count(c.orbit_changes, 'orbit change')} by ${count(c.satellites, 'satellite')}.`
      : 'Kessler has checked no orbit changes in the last 7 days. It needs orbit data from before and after a change, at most three days apart, so the count starts again after a pause.';
  }

  async function drawApproach(a) {
    const host = document.querySelector(`#A${a.id} [data-chart]`);
    if (!host) return;
    try {
      const d = await get(`/approaches/${a.id}`);
      KWatch.distanceChart(host, {
        points: d.distance, stepHours: d.bin_hours,
        name: `Distance between ${a.mover.name} and ${a.target.name} since ${FMT.when(d.distance[0][0])}`,
        marks: [
          { at: a.detected_at, label: `Alert ${KWatch.dayOf(a.detected_at)}`, tone: 'alert' },
          { at: a.closest_at, label: `Nearest ${KWatch.dayOf(a.closest_at)}` },
        ],
      });
    } catch (_) {
      host.innerHTML = '<div class="empty">The distance history isn’t available right now.</div>';
    }
  }

  /* --- cases --------------------------------------------------------------------- */

  const MATCHES = [
    { i: 1, name: 'Plane', what: 'angle apart', limit: 'plane_deg', unit: '°', lo: 0.001, hi: 10 },
    { i: 2, name: 'Height', what: 'difference', limit: 'height_km', unit: ' km', lo: 0.01, hi: 1000 },
    { i: 3, name: 'Position', what: 'distance along the orbit', limit: 'along_km', unit: ' km', lo: 1, hi: 30000 },
  ];
  const caseCache = new Map();
  let theCase = null;
  let playing = null;

  /* a report has a date but no time: it comes after that day's events */
  const momentOf = (e) => Date.parse(e.at) + (e.dayOnly ? 86399000 : 0);

  function story(c) {
    const before = (iso) => {
      const d = (Date.parse(c.closest.at) - Date.parse(iso)) / 86400000;
      return d >= 2 ? `${d < 20 ? d.toFixed(1) : Math.round(d)} days before the nearest pass` : '';
    };
    const list = c.alerts.map((a) => {
      const own = a.mover.name === c.mover.name || a.mover.name === c.target.name;
      return {
        at: a.known_at, tone: 'alert', who: 'Kessler’s rule',
        text: a.kind === 'plane' ? `${a.mover.name} turned into ${a.target.name}’s orbital plane`
          : `${a.mover.name} moved in next to ${a.target.name}`,
        sub: [a.kind === 'plane'
          ? `${a.before.plane_deg.toFixed(2)}° apart before the burn, ${a.after.plane_deg.toFixed(2)}° after`
          : `height gap ${FMT.km(Math.abs(a.before.height_km), 0)} before the burn, ${FMT.km(Math.abs(a.after.height_km), 1)} after`,
        own ? before(a.known_at) : ''].filter(Boolean).join(' · '),
      };
    });
    list.push({ at: c.closest.at, tone: '', who: 'Orbit data', text: `Nearest pass: ${KWatch.kmText(c.closest.km)}`, sub: '' });
    for (const r of c.reports) {
      list.push({ at: r.at, tone: 'report', who: r.source, text: r.text, url: r.url, dayOnly: true, sub: '' });
    }
    return list.sort((a, b) => momentOf(a) - momentOf(b));
  }

  function renderCase(c, cases) {
    stopCase();
    const box = $('case');
    const events = story(c);
    theCase = { c, events, marks: null };
    box.innerHTML =
      '<div class="case__hd">' +
        `<div class="seg" role="group" aria-label="Case">${cases.map((x) =>
          `<button class="btn" type="button" data-case="${esc(x.slug)}" aria-pressed="${x.slug === c.slug}">${esc(x.title.split(/:| and /)[0])}</button>`).join('')}</div>` +
        '<button class="btn btn--primary" type="button" id="case-play"></button>' +
      '</div>' +
      `<h3 class="case__title">${esc(c.title)}</h3>` +
      `<p class="case__sum">${esc(c.summary)} <span class="dim">${esc(c.consent)}</span></p>` +
      '<div class="case__grid">' +
        `<ol class="case__story">${events.map((e, i) =>
          `<li class="ev ${e.tone ? `ev--${e.tone}` : ''}" data-ev="${i}"><time>${esc(e.dayOnly ? KWatch.dayOf(e.at) : FMT.when(e.at, { day: false }))}</time>` +
          `<div><strong>${esc(e.text)}</strong>${e.sub ? `<span>${esc(e.sub)}</span>` : ''}` +
          `<span class="ev__who">${e.url ? `<a href="${esc(e.url)}" rel="noopener" target="_blank">${esc(e.who)}</a>` : esc(e.who)}</span></div></li>`).join('')}</ol>` +
        '<div class="case__charts">' +
          '<h4>To settle next to a target, a satellite has to match three things</h4>' +
          '<div id="case-matches"></div>' +
          '<h4>The final approach</h4><div id="case-close"></div>' +
        '</div>' +
      '</div>' +
      (c.slug === 'cosmos-2612'
        ? '<p class="case__note">An honest limit: the plane rule was added after studying this case, so this replay shows how the rule works, not how well it does on cases it has never seen. For that, see <a href="#accuracy">how often Kessler is right</a>.</p>' : '');
    box.hidden = false;
    playLabel(false);
    KWatch.distanceChart($('case-close'), {
      points: c.close_up, stepHours: 1.6, height: 220,
      name: `Distance between ${c.mover.name} and ${c.target.name} during the final approach`,
      marks: [
        ...c.alerts.filter((a) => a.kind === 'alongside').map((a) => ({ at: a.known_at, label: 'Alert', tone: 'alert' })),
        { at: c.closest.at, label: `Nearest pass, ${KWatch.kmText(c.closest.km)}` },
      ],
    });
    drawMatches(null);
  }

  /* three small charts, one time axis: the part of each line inside its limit
     is blue. `until` (ms) hides everything later, for the play button. */
  function drawMatches(until) {
    const { c, events } = theCase;
    const host = $('case-matches');
    const W = Math.max(280, host.clientWidth);
    const rowH = 92;
    const M = { l: 62, r: 14, t: 8, b: 24 };
    const t0 = Date.parse(c.period[0]);
    const t1 = Date.parse(c.period[1]);
    const x = (t) => M.l + ((t - t0) / (t1 - t0)) * (W - M.l - M.r);
    const end = until == null ? t1 : until;
    host.textContent = '';
    const H = M.t + rowH * 3 + M.b;
    const svg = KWatch.svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img',
      'aria-label': `Plane, height and position of ${c.mover.name} relative to ${c.target.name}, with the alert limits` }, host);
    const defs = KWatch.svg('defs', {}, svg);
    for (const [t, label] of KWatch.timeTicks(t0, t1, Math.floor((W - M.l - M.r) / 64))) {
      if (x(t) < M.l || x(t) > W - M.r - 8) continue;
      KWatch.svg('text', { x: x(t), y: H - 6, class: 'ax-text', 'text-anchor': 'middle' }, svg).textContent = label;
    }
    MATCHES.forEach((m, k) => {
      const y0 = M.t + k * rowH + 20;
      const y1 = M.t + (k + 1) * rowH - 6;
      const L = Math.log10;
      const y = (v) => y1 - ((L(Math.min(m.hi, Math.max(m.lo, v))) - L(m.lo)) / (L(m.hi) - L(m.lo))) * (y1 - y0);
      const lim = c.rule[m.limit];
      KWatch.svg('text', { x: 0, y: y0 + 10, class: 'match__name' }, svg).textContent = m.name;
      KWatch.svg('line', { x1: M.l, x2: W - M.r, y1, y2: y1, class: 'ax-grid' }, svg);
      for (const [id, top, h] of [['out', y0 - 2, y(lim) - y0 + 2], ['in', y(lim), y1 - y(lim) + 2]]) {
        const cp = KWatch.svg('clipPath', { id: `cp-${k}-${id}` }, defs);
        KWatch.svg('rect', { x: M.l - 4, y: top, width: Math.max(0, x(end) - M.l + 4), height: Math.max(0, h) }, cp);
      }
      let d = '';
      let prev = null;
      for (const g of c.gaps) {
        const t = Date.parse(g[0]);
        d += `${prev == null || t - prev > 4 * 86400000 ? 'M' : 'L'}${x(t).toFixed(1)} ${y(Math.abs(g[m.i])).toFixed(1)}`;
        prev = t;
      }
      KWatch.svg('path', { d, class: 'match__line', 'clip-path': `url(#cp-${k}-out)` }, svg);
      KWatch.svg('path', { d, class: 'match__line match__line--in', 'clip-path': `url(#cp-${k}-in)` }, svg);
      KWatch.svg('line', { x1: M.l, x2: W - M.r, y1: y(lim), y2: y(lim), class: 'match__limit' }, svg);
      const label = KWatch.svg('text', { x: W - M.r, y: y0 - 8, class: 'match__limit-text', 'text-anchor': 'end' }, svg);
      label.textContent = `limit ${FMT.num(lim)}${m.unit}`;
      const lx = W - M.r - label.getComputedTextLength() - 8;
      KWatch.svg('line', { x1: lx - 20, x2: lx, y1: y0 - 12, y2: y0 - 12, class: 'match__limit' }, svg);
    });
    for (const e of events) {
      const t = Date.parse(e.at);
      if (e.tone === 'report' || t > end) continue;
      KWatch.svg('line', { x1: x(t), x2: x(t), y1: M.t, y2: H - M.b, class: `case__ev${e.tone === 'alert' ? ' case__ev--alert' : ''}` }, svg);
    }
    if (until != null) KWatch.svg('line', { x1: x(end), x2: x(end), y1: M.t, y2: H - M.b, class: 'dist__cross' }, svg);
    MATCHES.forEach((m, k) => {          /* last, so no line crosses the words */
      const t = KWatch.svg('text', { x: M.l, y: M.t + k * rowH + 12, class: 'ax-text match__what' }, svg);
      t.textContent = m.what;
      /* a plain box behind the words: Safari paints a text outline over the letters */
      const b = t.getBBox();
      svg.insertBefore(KWatch.svg('rect', { x: b.x - 4, y: b.y, width: b.width + 8, height: b.height, class: 'match__what-bg' }), t);
    });
    for (const li of $('case').querySelectorAll('.ev')) {
      const t = momentOf(events[Number(li.dataset.ev)]);
      li.classList.toggle('is-later', t > end);
    }
  }

  /* playback: equal time for each stretch between events, so nothing
     important flashes by */
  function stopCase() {
    if (playing) cancelAnimationFrame(playing);
    playing = null;
  }
  function playLabel(on) {
    const b = $('case-play');
    if (b) b.textContent = on ? 'Stop' : 'Play it back';
  }
  function playCase() {
    const { c, events } = theCase;
    const stops = [Date.parse(c.period[0]), ...events.filter((e) => e.tone !== 'report').map((e) => Date.parse(e.at))];
    stops.push(Math.min(Date.parse(c.period[1]), stops[stops.length - 1] + 12 * 86400000));
    const each = 2600;
    const t0 = performance.now();
    playLabel(true);
    /* bring the whole replay into view, so the charts aren't cut off below the fold */
    $('case').scrollIntoView({ block: 'start',
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    (function step(now) {
      const k = (now - t0) / each;
      const i = Math.floor(k);
      if (i >= stops.length - 1) { stopCase(); drawMatches(null); playLabel(false); return; }
      drawMatches(stops[i] + (stops[i + 1] - stops[i]) * (k - i));
      playing = requestAnimationFrame(step);
    })(t0);
  }

  let caseList = [];
  async function showCase(slug) {
    if (!caseCache.has(slug)) caseCache.set(slug, await get(`/approaches/cases/${slug}`));
    renderCase(caseCache.get(slug), caseList);
  }

  $('case').addEventListener('click', (ev) => {
    const pick = ev.target.closest('[data-case]');
    if (pick && pick.getAttribute('aria-pressed') !== 'true') showCase(pick.dataset.case).catch(() => {});
    if (ev.target.closest('#case-play')) {
      if (playing) { stopCase(); drawMatches(null); playLabel(false); } else playCase();
    }
  });
  window.addEventListener('resize', () => { if (theCase && !playing) drawMatches(null); });

  async function loadCases() {
    caseList = (await get('/approaches/cases')).cases;
    if (caseList.length) await showCase(caseList[0].slug);
    else $('cases').hidden = true;
  }

  /* --- start ---------------------------------------------------------------------- */

  async function poll() {
    const [logs, approaches] = await Promise.allSettled([loadLogs(), loadApproaches()]);
    const failed = [logs, approaches].find((r) => r.status === 'rejected');
    if (failed) {
      $('error-banner').textContent = 'Some of this page couldn’t be updated. Kessler will keep trying every minute.';
      $('error-banner').title = String(failed.reason && failed.reason.message);
      $('error-banner').hidden = false;
    } else if (!runBtn.disabled && !$('error-banner').title.includes('watch')) {
      $('error-banner').hidden = true;
    }
  }

  poll().then(() => loadPinned().catch(() => {})).then(() => {
    if (window.location.hash) {
      const target = document.getElementById(window.location.hash.slice(1));
      if (target) target.scrollIntoView({ block: 'start' });
    }
  });
  loadCases().catch(() => { $('cases').hidden = true; });
  setInterval(poll, POLL_MS);
  setInterval(tickMeta, 15000);
})();
