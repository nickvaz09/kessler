/* Kessler - shared pieces of the watch: the checked log, approach alerts and
   the distance chart. Used by the Watch page, the Overview sheet, Alerts and
   object pages. Needs format.js.

   The log is written by a language model and checked by a program
   (backend/app/assistant/factcheck.py). Every checked statement comes with its
   place in the text, so the pages can show what was verified, against what,
   and what nobody could verify. */
'use strict';

const KWatch = (() => {
  const esc = FMT.esc;

  /* --- the log, with its checks ------------------------------------------ */

  const KIND = {
    event: 'Event', name: 'Satellite', miss: 'Miss distance', speed: 'Relative speed',
    pc: 'Collision chance', tca: 'Closest approach', level: 'Risk level',
    cdms: 'Messages', total: 'Count', run: 'Data', status: 'Who can act',
    orbit: 'Orbit change', approach: 'Approach', weather: 'Space weather',
  };

  const TICK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.6 8.4l2.9 2.9 5.9-6.4" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  const CROSS = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.4 4.4l7.2 7.2M11.6 4.4l-7.2 7.2" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg>';

  /* Python counts code points, JavaScript counts UTF-16 units: they differ
     after an emoji. Returns a function that maps one to the other. */
  function offsets(text) {
    if (!/[\ud800-\udbff]/.test(text)) return (i) => i;
    const at = [0];
    for (const ch of text) at.push(at[at.length - 1] + ch.length);
    return (i) => at[Math.min(i, at.length - 1)];
  }

  /* "#254094" opens the event, "approach A1" the alert */
  function linked(text) {
    return esc(text)
      .replace(/#(\d{3,9})\b/g, '<a class="log-ref" href="/?conj=$1">#$1</a>')
      .replace(/\b([Aa]pproach A)(\d{1,9})\b/g, '<a class="log-ref" href="/watch.html#A$2">$1$2</a>');
  }

  /* Markdown (headings, bullets, bold, code, internal links) to HTML, with a
     marked span around every checked statement and unchecked number. */
  function renderLog(md, check) {
    const text = String(md || '').replace(/\u0000/g, '');
    const map = offsets(text);
    const marks = [];
    if (check) {
      (check.claims || []).forEach((c, i) => marks.push(
        { a: map(c.start), b: map(c.end), i,
          cls: (c.ok ? 'ck--ok' : 'ck--bad') + (c.kind === 'pc' && c.text.length < 16 ? ' ck--tight' : '') }));
      for (const [a, b] of check.loose || []) marks.push({ a: map(a), b: map(b), cls: 'ck--loose', i: -1 });
      marks.sort((x, y) => x.a - y.a);
    }

    function marked(s, at) {
      let out = '';
      let i = 0;
      for (const m of marks) {
        const a = Math.max(m.a - at, i);
        const b = Math.min(m.b - at, s.length);
        if (b <= a) continue;
        out += linked(s.slice(i, a)) +
          `<span class="ck ${m.cls}" data-ck="${m.i}">${linked(s.slice(a, b))}</span>`;
        i = b;
      }
      return out + linked(s.slice(i));
    }

    const TOKEN = /\*\*([^*\n]+)\*\*|`([^`\n]+)`|\[([^\]\n]+)\]\((\/(?!\/)[^)\s]*)\)/g;
    function inline(s, at) {
      let out = '';
      let last = 0;
      for (const m of s.matchAll(TOKEN)) {
        out += marked(s.slice(last, m.index), at + last);
        if (m[1] != null) out += `<strong>${inline(m[1], at + m.index + 2)}</strong>`;
        else if (m[2] != null) out += `<code>${esc(m[2])}</code>`;
        else out += `<a href="${esc(m[4])}">${esc(m[3])}</a>`;
        last = m.index + m[0].length;
      }
      return out + marked(s.slice(last), at + last);
    }

    const out = [];
    let depth = 0;                       /* open <ul> levels */
    const lists = (n) => {
      while (depth < n) { out.push('<ul>'); depth += 1; }
      while (depth > n) { out.push('</ul>'); depth -= 1; }
    };
    let at = 0;
    for (const line of text.split('\n')) {
      const bullet = /^(\s*)[-*] +/.exec(line);
      const head = /^#{1,4} +/.exec(line);
      const body = line.replace(/\s+$/, '');
      if (bullet) {
        lists(bullet[1].length >= 2 && depth ? 2 : 1);
        out.push(`<li>${inline(body.slice(bullet[0].length), at + bullet[0].length)}</li>`);
      } else if (body.trim()) {
        lists(0);
        const skip = head ? head[0].length : 0;
        const html = inline(body.slice(skip), at + skip);
        out.push(head ? `<h4>${html}</h4>` : `<p>${html}</p>`);
      }
      at += line.length + 1;
    }
    lists(0);
    return out.join('');
  }

  /* "54 of 54 checked" */
  function badge(check) {
    if (!check) {
      return '<span class="ck-badge ck-badge--none" title="Written before the checker existed, or the check itself failed">Not checked</span>';
    }
    if (check.wrong) {
      return `<span class="ck-badge ck-badge--bad">${CROSS}${FMT.num(check.wrong)} of ${FMT.num(check.checked)} wrong</span>`;
    }
    if (!check.checked) return '<span class="ck-badge ck-badge--none">Nothing to check</span>';
    return `<span class="ck-badge ck-badge--ok">${TICK}${FMT.num(check.ok)} of ${FMT.num(check.checked)} match</span>`;
  }

  /* The public view (/status public_view) counts official warnings and shows
     none of them. A log that quotes one comes without its words (`withheld`). */
  function withheld(latest) {
    return '<div class="log-held"><strong>Not shown in the public view</strong>' +
      'This log quotes an official warning, and those may not be passed on. Its check still counts.' +
      (latest ? ' A log written in the public view quotes none, so a new one can be shown.' : '') + '</div>';
  }

  /* One floating card for every marked statement inside `root`.
     checkOf(span) returns the check the span belongs to. */
  function wireChecks(root, checkOf) {
    let card = null;
    let current = null;
    function hide() {
      if (card) card.hidden = true;
      if (current) current.classList.remove('is-open');
      current = null;
    }
    function show(span) {
      const check = checkOf(span);
      if (!check) return;
      if (!card) {
        card = document.createElement('div');
        card.className = 'ck-card';
        card.setAttribute('role', 'status');
        document.body.appendChild(card);
      }
      if (current) current.classList.remove('is-open');
      current = span;
      span.classList.add('is-open');
      const c = (check.claims || [])[Number(span.dataset.ck)];
      card.innerHTML = c
        ? `<div class="ck-card__hd ${c.ok ? 'is-ok' : 'is-bad'}">${c.ok ? TICK : CROSS}` +
            `<span>${KIND[c.kind] || 'Statement'}</span><span class="ck-card__res">${c.ok ? 'matches' : 'does not match'}</span></div>` +
          `<div class="ck-card__fact"><span>Database</span>${esc(c.fact)}</div>`
        : '<div class="ck-card__hd"><span>Not checked</span></div>' +
          '<div class="ck-card__fact">Kessler has no record to compare this number with.</div>';
      card.hidden = false;
      const r = span.getClientRects()[0] || span.getBoundingClientRect();
      const w = card.offsetWidth;
      const h = card.offsetHeight;
      const left = Math.max(10, Math.min(window.innerWidth - w - 10, r.left + r.width / 2 - w / 2));
      const top = r.top - h - 8 > 60 ? r.top - h - 8 : r.bottom + 8;
      card.style.left = `${Math.round(left)}px`;
      card.style.top = `${Math.round(top)}px`;
    }
    root.addEventListener('pointerover', (ev) => {
      const span = ev.target.closest('.ck');
      if (span && root.contains(span)) show(span);
    });
    root.addEventListener('pointerout', (ev) => {
      if (ev.pointerType === 'mouse' && ev.target.closest('.ck')) hide();
    });
    root.addEventListener('click', (ev) => {
      const span = ev.target.closest('.ck');
      if (span && !ev.target.closest('a')) show(span);
    });
    document.addEventListener('click', (ev) => { if (!ev.target.closest('.ck')) hide(); });
    window.addEventListener('scroll', hide, { passive: true, capture: true });
  }

  /* --- who can act -------------------------------------------------------- */

  const WHO = {
    steer: ['Can steer', 'who--steer', 'One of them has been seen changing its own orbit, so its operator can move it'],
    operator: ['Operator can act', 'who--operator', 'One of them is a working satellite, so there is an operator to warn'],
    nobody: ['Nobody can act', 'who--no', 'Debris, rocket bodies and dead satellites: nobody can move either one'],
  };
  function whoChip(who) {
    const w = WHO[who];
    return w ? `<span class="who ${w[1]}" title="${w[2]}">${w[0]}</span>` : '';
  }

  const TYPE = { DEBRIS: 'Debris', 'ROCKET BODY': 'Rocket body' };
  /* "Operational · Russia", "Debris · China" */
  function statusLine(o) {
    const words = TYPE[o.object_type] ||
      (o.status ? o.status.charAt(0).toUpperCase() + o.status.slice(1) : 'No status on record');
    return [words, o.owner_name].filter(Boolean).map(esc).join(' · ');
  }

  /* --- approach alerts ----------------------------------------------------- */

  const DAY = { day: false };
  const dayOf = (iso, opts) => FMT.when(iso, { ...DAY, ...opts }).replace(/, .*$/, '');
  /* public orbit data is good to about a kilometer */
  const kmText = (km) => (km == null ? '—' : km < 1 ? 'under 1 km' : FMT.km(km, km < 10 ? 1 : 0));

  function apart(a) {
    const l = a.latest || a.after || {};
    return l.range_km != null ? l.range_km : Math.abs(l.along_km || 0);
  }

  function approachTitle(a) {
    const m = esc(a.mover.name);
    const t = esc(a.target.name);
    const open = a.status === 'active';
    if (a.expected) return `${m} ${open ? 'is at' : 'visited'} ${t}`;
    if (a.kind === 'plane') return `${m} turned into ${t}’s orbital plane`;
    return open ? `${m} is in ${t}’s orbit, ${esc(kmText(apart(a)))} away`
      : `${m} flew in ${t}’s orbit`;
  }

  function approachStory(a) {
    const m = esc(a.mover.name);
    const from = a.mover.owner_name ? ` (${esc(a.mover.owner_name)})` : '';
    const to = a.target.owner_name ? ` (${esc(a.target.owner_name)})` : '';
    const km = Math.abs(a.delta_sma_km);
    const move = a.kind === 'plane'
      ? `${m}${from} turned its orbit by ${Math.abs(a.delta_inc_deg).toFixed(2)}°`
      : `${m}${from} ${a.delta_sma_km < 0 ? 'dropped' : 'climbed'} ${FMT.km(km, km < 10 ? 1 : 0)}`;
    const what = a.kind === 'plane'
      ? `, into the plane of ${esc(a.target.name)}${to} at almost the same height. It isn’t alongside yet; that step can come months later.`
      : `, into the orbit of ${esc(a.target.name)}${to}${a.status === 'active' ? ', and has stayed there since.' : '.'}`;
    return `On ${esc(dayOf(a.maneuver_at))} ${move}${what}`;
  }

  /* --- distance chart -------------------------------------------------------- */

  const SVG = 'http://www.w3.org/2000/svg';
  function el(name, attrs, parent) {
    const n = document.createElementNS(SVG, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const DAY_MS = 86400000;

  /* round UTC dates across [t0, t1], at most `max` of them */
  function timeTicks(t0, t1, max) {
    const days = (t1 - t0) / DAY_MS;
    const out = [];
    const step = [1, 2, 3, 7, 14].find((s) => days / s <= max);
    if (step) {
      for (let t = Math.ceil(t0 / DAY_MS) * DAY_MS; t <= t1; t += step * DAY_MS) out.push(t);
    } else {
      const d = new Date(t0);
      const every = Math.max(1, Math.ceil(days / 30.4 / max));
      for (let m = d.getUTCMonth() + 1; ; m += every) {
        const t = Date.UTC(d.getUTCFullYear(), m, 1);
        if (t > t1) break;
        out.push(t);
      }
    }
    return out.map((t) => {
      const d = new Date(t);
      return [t, step ? `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}` : MONTHS[d.getUTCMonth()]];
    });
  }

  /* How far apart two satellites are over time, log scale: the line is the
     nearest pass in each step, the wash reaches to the farthest.
       o.points  [[iso, nearest km, farthest km], ...]
       o.marks   [{at, label, tone}] vertical flags; tone 'alert' or ''
       o.stepHours  width of one step (a longer gap breaks the line)
       o.name    what the chart shows, for screen readers
     Distances under 1 km sit on the floor: public orbit data can't tell them
     apart. Redraws itself when its box changes width. */
  function distanceChart(host, o) {
    const pts = o.points.map(([at, lo, hi]) => ({ at, t: Date.parse(at), lo, hi }));
    host.classList.add('dist');
    host.innerHTML = '<div class="dist__plot"></div><div class="chart-tip" role="status"></div>' +
      '<details class="dist__table"><summary>Show as a table</summary><div class="tbl-scroll"></div></details>';
    const plot = host.firstElementChild;
    const tip = plot.nextElementSibling;
    if (!pts.length) { plot.innerHTML = '<div class="empty">No orbit data for this period.</div>'; return; }
    const H = o.height || 250;
    const M = { l: 74, r: 18, t: 44, b: 26 };
    const t0 = pts[0].t;
    const t1 = pts[pts.length - 1].t;
    const floor = 1;
    const top = Math.max(1, Math.ceil(Math.log10(Math.max(...pts.map((p) => p.hi))) - 0.02));
    const gap = (o.stepHours || 24) * 2.2 * 3600e3;

    function draw() {
      const W = Math.max(280, plot.clientWidth);
      const x = (t) => M.l + ((t - t0) / (t1 - t0 || 1)) * (W - M.l - M.r);
      const y = (km) => H - M.b - (Math.log10(Math.max(km, floor)) / top) * (H - M.t - M.b);
      plot.textContent = '';
      const svg = el('svg', {
        width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', tabindex: 0,
        'aria-label': o.name,
      }, plot);
      for (let k = 0; k <= top; k += 1) {
        el('line', { x1: M.l, x2: W - M.r, y1: y(10 ** k), y2: y(10 ** k), class: 'ax-grid' }, svg);
        el('text', { x: M.l - 10, y: y(10 ** k) + 4, class: 'ax-text', 'text-anchor': 'end' }, svg)
          .textContent = k === 0 ? '≤ 1 km' : `${FMT.num(10 ** k)} km`;
      }
      for (const [t, label] of timeTicks(t0, t1, Math.floor((W - M.l - M.r) / 74))) {
        if (x(t) < M.l + 8 || x(t) > W - M.r - 12) continue;
        el('text', { x: x(t), y: H - 7, class: 'ax-text', 'text-anchor': 'middle' }, svg).textContent = label;
      }
      let line = '';
      const runs = [[]];
      pts.forEach((p, i) => {
        if (i && p.t - pts[i - 1].t > gap) runs.push([]);
        runs[runs.length - 1].push(p);
      });
      let wash = '';
      for (const run of runs) {
        line += run.map((p, i) => `${i ? 'L' : 'M'}${x(p.t).toFixed(1)} ${y(p.lo).toFixed(1)}`).join('');
        wash += run.map((p, i) => `${i ? 'L' : 'M'}${x(p.t).toFixed(1)} ${y(p.hi).toFixed(1)}`).join('') +
          [...run].reverse().map((p) => `L${x(p.t).toFixed(1)} ${y(p.lo).toFixed(1)}`).join('') + 'Z';
      }
      el('path', { d: wash, class: 'dist__wash' }, svg);
      el('path', { d: line, class: 'dist__line' }, svg);
      /* flags sit in two rows, placed so that no label touches another one
         or is crossed by another flag's line */
      const flags = (o.marks || []).map((m) => ({ ...m, t: Date.parse(m.at) }))
        .filter((m) => m.t >= t0 - DAY_MS && m.t <= t1 + DAY_MS)
        .map((m) => {
          const mx = Math.min(W - M.r, Math.max(M.l, x(m.t)));
          const width = m.label.length * 6.4 + 10;
          const flip = mx + width > W - M.r;
          return { ...m, mx, flip, a: flip ? mx - width : mx, b: flip ? mx : mx + width };
        });
      const clashes = (rows) => flags.reduce((sum, f, i) => sum + rows[i] * 0.1 +
        flags.reduce((n, g, j) => (i === j ? n : n +
          (rows[i] === rows[j] && f.a < g.b + 8 && g.a < f.b + 8 ? 10 : 0) +
          (rows[j] <= rows[i] && g.mx > f.a && g.mx < f.b ? 1 : 0)), 0), 0);
      const best = Array.from({ length: 2 ** flags.length },
        (_, k) => flags.map((f, i) => (k >> i) & 1))
        .reduce((a, b) => (clashes(b) < clashes(a) ? b : a));
      for (const [i, m] of flags.entries()) {
        const { mx, flip } = m;
        const row = best[i];
        const g = el('g', { class: `flag ${m.tone ? `flag--${m.tone}` : ''}` }, svg);
        el('line', { x1: mx, x2: mx, y1: 12 + row * 17, y2: H - M.b, class: 'flag__line' }, g);
        el('circle', { cx: mx, cy: 12 + row * 17, r: 3.5, class: 'flag__dot' }, g);
        el('text', { x: flip ? mx - 8 : mx + 8, y: 16 + row * 17, class: 'flag__text', 'text-anchor': flip ? 'end' : 'start' }, g)
          .textContent = m.label;
      }
      const cross = el('line', { y1: M.t - 6, y2: H - M.b, class: 'dist__cross', visibility: 'hidden' }, svg);
      const dot = el('circle', { r: 4.5, class: 'dist__dot', visibility: 'hidden' }, svg);
      let at = -1;
      function focus(i) {
        at = Math.max(0, Math.min(pts.length - 1, i));
        const p = pts[at];
        for (const [k, v] of [['x1', x(p.t)], ['x2', x(p.t)], ['visibility', 'visible']]) cross.setAttribute(k, v);
        for (const [k, v] of [['cx', x(p.t)], ['cy', y(p.lo)], ['visibility', 'visible']]) dot.setAttribute(k, v);
        tip.innerHTML = `<strong>${esc(kmText(p.lo))}</strong> at the nearest<br>` +
          `<span class="tip-label">${esc(FMT.when(p.at, DAY))}<br>farthest ${esc(kmText(p.hi))}</span>`;
        tip.style.display = 'block';
        const w = tip.offsetWidth;
        tip.style.left = `${x(p.t) + 14 + w > W ? x(p.t) - w - 14 : x(p.t) + 14}px`;
        tip.style.top = `${Math.max(M.t, Math.min(H - 90, y(p.lo) - 30))}px`;
      }
      function blur() {
        tip.style.display = 'none';
        cross.setAttribute('visibility', 'hidden');
        dot.setAttribute('visibility', 'hidden');
      }
      svg.addEventListener('pointermove', (ev) => {
        const px = ev.clientX - svg.getBoundingClientRect().left;
        let best = 0;
        for (let i = 1; i < pts.length; i += 1) {
          if (Math.abs(x(pts[i].t) - px) < Math.abs(x(pts[best].t) - px)) best = i;
        }
        focus(best);
      });
      svg.addEventListener('pointerleave', blur);
      svg.addEventListener('blur', blur);
      svg.addEventListener('focus', () => { if (at < 0) focus(pts.length - 1); });
      svg.addEventListener('keydown', (ev) => {
        const step = { ArrowLeft: -1, ArrowRight: 1 }[ev.key];
        if (!step) return;
        ev.preventDefault();
        focus(at + step);
      });
    }

    draw();
    let last = plot.clientWidth;
    if (window.ResizeObserver) {
      new ResizeObserver(() => {
        if (Math.abs(plot.clientWidth - last) < 2) return;
        last = plot.clientWidth;
        draw();
      }).observe(plot);
    }
    host.querySelector('details').addEventListener('toggle', (ev) => {
      const box = ev.target.querySelector('.tbl-scroll');
      if (!ev.target.open || box.firstChild) return;
      box.innerHTML = '<table class="tbl"><thead><tr><th>Nearest moment</th><th class="num">Nearest</th>' +
        `<th class="num">Farthest</th></tr></thead><tbody>${pts.map((p) =>
          `<tr><td>${esc(FMT.when(p.at, DAY))}</td><td class="num">${esc(kmText(p.lo))}</td>` +
          `<td class="num">${esc(kmText(p.hi))}</td></tr>`).join('')}</tbody></table>`;
    });
  }

  return {
    KIND, TICK, CROSS, renderLog, withheld, badge, wireChecks, whoChip, statusLine,
    apart, approachTitle, approachStory, kmText, dayOf, distanceChart, svg: el, timeTicks,
  };
})();
