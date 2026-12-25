// Everything on screen that has to do with time: the strip under the drawing, how a load varies, and the charts of a whole run.
import { h, ic, btn, seg, pick, sw, sec } from './ui.js'; import { UNITS, SIGNALS, VARIES, WARM, WHEN, fresh, lively, varied, signal, at, clockText, nearest, fair, distinct, starts, LOADED, whenOf } from './time.js'; import { carries } from './job.js'; import { ticks, lineChart } from './plot.js'; import { value } from './expr.js'; import { fmt, QTY, WORN, stepped, yields } from './catalog.js'; import { CHANCE, chanceOf } from './lives.js';
const NS = 'http://www.w3.org/2000/svg', el = (t, a = {}, ...k) => { const e = document.createElementNS(NS, t); for (const i in a) if (a[i] !== undefined) e.setAttribute(i, a[i]); e.append(...k); return e; };
const TU = m => m.time?.unit || 's', SHORT = { ramp: 'ramps', pulse: 'for a while', cycle: 'on and off', swing: 'swings', table: 'by a table' };
// What runs along the bottom of a result: time in the unit of the project, or for steady loads that go on a little at a time how much of them is on.
// Once the load comes off again the numbers run back down to nothing.
const RU = a => a.clock?.load ? '%' : TU(a.m), back = (C, t) => C.load?.go === 'off' && t > 1 ? 2 - t : t, txt = (a, t) => clockText(back(a.clock, t), a.clock.end, RU(a));
export const stampOf = (a, t) => a.clock.load ? `${txt(a, t)}% of the load${a.clock.load.go === 'off' && t > 1 ? t > 2 - 1e-9 ? ', at the end' : ', coming off' : ''}` : `${txt(a, t)} ${RU(a)}`;
export const says = (m, sig) => m.time?.on && lively(sig) ? `, ${SHORT[sig.kind]}` : '';

// ---- Set up: is it steady, or followed over time
export function timeSection(ui) {
  const a = ui.app, m = a.m, t = m.time, ph = m.physics, up = o => a.commit(() => { Object.assign(m.time, o); }), u = TU(m), beam = ph.mode === 'beam', eddy = ph.magnetic && Object.values(m.regions).some(r => induced(a, r)), choose = (label, k, L, now = t[k]) => pick(label, now, L, v => up({ [k]: v }), { k: 't' + k });
  return sec('Time', seg([['still', 'Steady'], ['run', 'Over time']], t.on ? 'run' : 'still', v => up({ on: v === 'run' }), 'Time'), !t.on ? h('p.hint', {}, yields(m) ? 'Loads go on slowly and stay on. Choose how under Yielding.' : 'Shows how things are once they stop changing.') : [
    ui.field('Follow it for', t.end, v => up({ end: v }), { unit: u, k: 'tend' }), choose('Count time in', 'unit', Object.entries(UNITS).filter(([k]) => k !== '%').map(([k, q]) => [k, q[1]])),
    (ph.heat || ph.flow || eddy || ph.structure && t.mass && !beam) && h('h4', {}, 'At the start'),
    ph.heat && choose('Temperatures', 'heat', [['even', 'all at the starting temperature'], ['settled', 'already settled']]), ph.flow && choose('Fluid', 'flow', [['still', 'stands still'], ['settled', 'already flows']], starts(ui.app.m)), eddy && choose('Magnetic field', 'field', [['none', 'starts from nothing'], ['settled', 'already there']]), ph.structure && t.mass && !beam && choose('Parts', 'rest', [['free', 'at rest, not loaded'], ['settled', 'at rest under the first load']]),
    ph.structure && !beam && sw('Parts have mass', t.mass, v => up({ mass: v }), 'They keep moving after a knock and can swing. Leave it off when loads change slowly: the part then simply follows them, which solves much faster.'), ph.structure && !beam && t.mass && ui.field('Damping', t.damping, v => up({ damping: v }), { unit: '%', k: 'tdamp', help: 'How quickly swinging dies out. About 0.5% for bare metal, 2% for bolted parts, 5% or more for rubber.' }),
    h('p.hint', {}, 'Open a condition to choose how it changes. In any formula, t is the time in seconds.'),
    ui.fold('steps', 'Time steps', h('div.f.wide', {}, h('span', {}, 'Steps are'), seg([['quick', 'Quick'], ['normal', 'Normal'], ['precise', 'Precise']], t.tol, v => up({ tol: v }), 'Time steps')), choose('Moments to keep', 'frames', [['auto', 'automatic'], ['30', '30'], ['60', '60'], ['120', '120'], ['240', '240']]), ui.field('Longest step', t.step, v => up({ step: v }), { unit: u, opt: true, ph: 'automatic', k: 'tstep' }), h('p.hint', {}, 'The solver picks its own steps, short while things change fast. It stops exactly where a load switches.')),
  ]);
}
export const induced = (a, r) => { const mt = a.m.materials[r.mat]; return !!mt && mt.kind === 'solid' && (mt.sigma ?? '') !== '' && !Object.values(a.m.bcs).some(b => b.kind === 'coil' && b.regions?.includes(r.id)) && (r.eddy ?? carries(mt)); };
// metal in a changing field: does it carry currents of its own?
export function eddySwitch(ui, r) {
  const a = ui.app, m = a.m, mt = m.materials[r.mat]; if (!m.time.on || !m.physics.magnetic || m.physics.mode === 'beam' || mt?.kind !== 'solid' || (mt.sigma ?? '') === '' || Object.values(m.bcs).some(b => b.kind === 'coil' && b.regions?.includes(r.id))) return null;
  return h('div', {}, sw('Currents flow in it', r.eddy ?? carries(mt), v => a.commit(() => { m.regions.find(q => q.id === r.id).eddy = v; }), 'A changing magnetic field drives currents round in solid metal. They heat it and push back.'), !(r.eddy ?? carries(mt)) && h('p.hint', {}, 'Off, as for iron built from thin sheets.'));
}

// ---- how one value changes. sig: the pattern, set: stores it, o.kind: the condition it belongs to
export function varyBox(ui, sig, set, o = {}) {
  const a = ui.app, m = a.m; if (!m.time?.on) return null; const u = TU(m), unit = UNITS[u][0]; let end = 0; try { end = a.num(m.time.end); } catch { } const s = sig || { kind: 'steady' }, V = VARIES[o.kind] || [['', o.what || 'It', []]], now = varied(o.kind, s) || V[0], warm = now[2].some(k => WARM.has(k)), put = q => set({ ...s, ...q }), F = SIGNALS[s.kind]?.[1] || [];
  const start = k => { if (k === 'steady') return set(undefined); const q = fresh(k, end || 10); if (s.of) q.of = s.of; if (k === 'swing') q.freq = String(+(5 / (end * unit || 1)).toPrecision(2)); set(q); };
  return h('div.vary', {}, V.length > 1 && lively(s) && pick('What changes', now[0], V.map(([k, n]) => [k, n.toLowerCase()]), v => put({ of: v }), { k: (o.k || '') + 'of' }), pick('Over time', s.kind, Object.entries(SIGNALS).map(([k, [n]]) => [k, n.toLowerCase()]), start, { k: (o.k || '') + 'sig' }), lively(s) && [
    F.map(([k, label, w]) => ui.field(label, s[k], v => put({ [k]: v }), { unit: w === 'time' ? u : w, k: `${o.k || ''}sg${k}` })), s.kind === 'table' && table(ui, s, put, u, o.k || ''), preview(a, s, end, u, unit),
    h('p.hint', {}, warm ? '0% is the starting temperature and 100% is the temperature above.' : `100% is the ${o.what ? o.what.toLowerCase() : 'value'} above.`)]);
}
function table(ui, s, put, u, k0) {
  const R = s.rows || [], keep = L => put({ rows: L.map(r => [String(r[0]), String(r[1])]) }), cell = (i, k) => h('input', { type: 'text', inputmode: 'decimal', value: String(R[i][k]), 'aria-label': `${k ? 'Share in %' : `Time in ${u}`}, row ${i + 1}`, 'data-k': `${k0}tb${i}${k}`, onkeydown: e => e.key === 'Enter' && e.target.blur(), onchange: e => { const L = R.map(r => [...r]); L[i][k] = e.target.value.trim().replace(/^(-?\d+),(\d+)$/, '$1.$2') || '0'; if (!k) L.sort((p, q) => p[0] - q[0]); keep(L); }, onpaste: e => { const t = e.clipboardData?.getData('text') || '', L = t.trim().split(/\r?\n/).map(l => l.trim().split(/[\t;]+|\s+|,(?=\s)/).map(q => +q.replace(',', '.'))).filter(r => r.length >= 2 && r.slice(0, 2).every(Number.isFinite)).map(r => [r[0], r[1]]); if (L.length < 2) return; e.preventDefault(); L.sort((p, q) => p[0] - q[0]); keep(L); ui.toast(`${L.length} rows taken over.`); } });
  return h('div', {}, h('div.bh', { tabindex: '0' }, h('table', {}, h('tr', {}, h('th', {}, `Time, ${u}`), h('th', {}, 'Share, %'), h('th')), R.map((_, i) => h('tr', {}, h('td', {}, cell(i, 0)), h('td', {}, cell(i, 1)), h('td', {}, R.length > 2 && btn('', () => keep(R.filter((_, j) => j !== i)), { i: 'x', c: 'ghost', aria: `Remove row ${i + 1}` })))))), h('div.row', {}, btn('Add a row', () => { const [t1, p1] = R.at(-1) || [0, 0], [t0] = R.at(-2) || [0]; keep([...R, [+(+t1 + Math.max(+t1 - +t0, 1e-3)).toPrecision(4), p1]]); }, { c: 'small.quiet', i: 'plus' })), h('p.hint', {}, 'You can paste two columns from a spreadsheet into any cell. Straight lines join the rows.'));
}
// what the pattern looks like, drawn like the pen of a chart recorder. A fast one shows its first rounds only
function preview(a, s, end, u, unit) {
  let f, q; try { q = signal(s, a.env, unit, end * unit); f = q.f; } catch (e) { return h('p.badline', {}, e.message); } let span = end; if (s.kind === 'swing') span = Math.min(end, 5 / q.fast / unit); if (s.kind === 'cycle') span = Math.min(end, 8 * a.num(s.period) + a.num(s.from)); if (!(span > 0)) return null;
  const n = 400, v = Array.from({ length: n + 1 }, (_, i) => at(f, Math.max(1e-9 * end, i / n * span * (1 - 1e-9)) * unit) * 100), hi = Math.max(100, ...v), lo = Math.min(0, ...v), W = 300, H = 74, X = i => 1 + i / n * (W - 2), Y = p => 6 + (hi - p) / (hi - lo) * (H - 12), g = el('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' });
  g.append(el('path', { d: `M0 ${Y(0)}H${W}`, class: 'z' }), el('path', { d: 'M' + v.map((p, i) => `${X(i).toFixed(1)} ${Y(p).toFixed(1)}`).join('L'), class: 'p' })); const lab = (t, p) => h('i', { style: `top:${(Y(p) / H * 100).toFixed(1)}%` }, t);
  return h('figure.pen', { role: 'img', 'aria-label': `From ${fmt(v[0], 3)}% to ${fmt(v.at(-1), 3)}%` }, h('div.pen-b', {}, g, lab(`${fmt(hi, 3)}%`, hi), lo < 0 ? lab(`${fmt(lo, 3)}%`, lo) : lab('0', 0)), h('figcaption', {}, h('span', {}, '0'), h('span', {}, span < end * .999 ? `the first ${fmt(span, 3)} ${u} of ${fmt(end, 3)}` : `${fmt(end, 3)} ${u}`)));
}

// ---- measurements of a run
export function whenBox(ui, id, p, up) {
  const m = ui.app.m, load = stepped(m) ? { go: LOADED[m.physics.goes] ? m.physics.goes : 'up' } : null; if (!m.time?.on && !load || p.qty === 'first' || p.qty === 'gives' || p.qty in WORN) return null; const form = p.kind === 'formula', now = form && (p.when || 'once') === 'once' ? 'once' : whenOf(p, load), u = TU(m), L = Object.entries(load ? LOADED[load.go] : WHEN).map(([k, n]) => [k, n.toLowerCase()]);
  return [pick(form ? 'Work it out' : load ? 'Read it' : 'Over time', now, form ? [['once', 'from the numbers shown here'], ...L] : L, v => up(q => { q.when = v; if (v === 'reach') q.level ??= String(+(ui.app.read[id]?.v || 1).toPrecision(2)); }), { k: 'pwh' }), now === 'reach' && ui.field('The value to reach', p.level, v => up(q => { q.level = v; }), { k: 'plv' }), !load && !['once', 'end'].includes(now) && ui.field('Count from', p.since, v => up(q => { if (v) q.since = v; else delete q.since; }), { unit: u, opt: true, ph: 'the start', k: 'psi' })];
}
// the words under a measurement: which number of the run it is
const numOr = (v, env) => { try { return value(v, env); } catch { return v; } };
export function whenText(a, p, o) {
  if (p.qty in WORN) return p.kind === 'formula' ? '' : a.m.life && p.qty !== 'swing' ? CHANCE[chanceOf(a.m.life)][0] : ''; const m = a.m, load = a.clock?.load; if (load && !m.time?.on) {
    if (p.qty === 'first' || p.qty === 'gives' || p.kind === 'formula' && (p.when || 'once') === 'once') return ''; const w = whenOf(p, load), at = o?.t !== undefined ? stampOf(a, o.t) : '';
    return { end: load.go === 'off' && load.gives === null ? 'with the load off again' : load.go === 'limit' || load.gives !== null ? at && `at ${at}, ${load.gives !== null ? 'just before it gives way' : 'where the run stops'}` : '', full: 'with all of the load on', max: `highest, at ${at}`, min: `lowest, at ${at}`, reach: `load to reach ${p.level}${unitOfProbe(p)}` }[w] || '';
  }
  if (!m.time?.on) return ''; const w = p.when || (p.kind === 'formula' ? 'once' : 'end'), u = TU(m), t = o?.t !== undefined ? clockText(o.t, endOf(m, a.env) || o.t || 1, u) + ' ' + u : '';
  return { once: '', end: 'at the end', max: t ? `highest, at ${t}` : 'highest over time', min: t ? `lowest, at ${t}` : 'lowest over time', avg: p.since ? `average after ${fmt(numOr(p.since, a.env), 3)} ${u}` : 'average over time', sum: 'added up over time', reach: `time to reach ${p.level}${unitOfProbe(p)}` }[w] || '';
}
const unitOfProbe = p => { const u = p.kind === 'formula' ? p.unit : QTY[p.qty]?.[1]; return u ? ` ${u}` : ''; };
const endOf = (m, env) => { try { return value(m.time.end, env) * UNITS[TU(m)][0]; } catch { return 0; } };

// ---- the strip under the drawing: a chart recorder with the chosen measurement on its paper
const inkWide = t => { const g = inkWide.g ??= document.createElement('canvas').getContext('2d'); g.font = '500 12px "National Park",system-ui,sans-serif'; return g.measureText(t).width; };
function scale(v, read, p) { let [lo, hi, cut] = fair(v); const lim = read?.limit !== undefined && !['reach', 'sum'].includes(p.when) ? read.limit : null; if (lim !== null && lim > lo - (hi - lo) * .6 && lim < hi + (hi - lo) * .6) { lo = Math.min(lo, lim); hi = Math.max(hi, lim); } if (!(hi - lo > 1e-9 * Math.max(Math.abs(hi), 1e-30))) { const d = Math.abs(hi) * .5 || 1; lo -= d; hi += d; } return { lo, hi, cut, lim }; }
export class Strip {
  constructor(ui, host) {
    this.ui = ui; this.host = host; this.tape = h('div.tape', { role: 'slider', tabindex: '0', 'aria-label': 'Moment shown' }); this.cur = h('i.cur', {}, h('b')); this.ghost = h('i.ghost', { hidden: true }, h('b')); this.play = btn('', () => this.app.playRun(), { i: 'play', s: 20, c: 'pl', aria: 'Play' }); this.name = h('label.over'); this.num = h('b.num'); this.when = h('span.tm'); host.append(this.play, h('div.what', {}, this.name, this.num, this.when), this.tape);
    const t = this.tape; let hold = false; const go = e => { const r = t.getBoundingClientRect(), C = this.app.clock; if (C) this.app.seek((e.clientX - r.left - this.x0) / (r.width - this.x0 - this.x1) * C.end); };
    t.addEventListener('pointerdown', e => { if (!this.app.clock) return; hold = true; t.setPointerCapture(e.pointerId); this.ghost.hidden = true; go(e); }); t.addEventListener('pointermove', e => { if (hold) go(e); else if (e.pointerType === 'mouse') this.hover(e); }); const end = () => { if (hold) { hold = false; this.ui.settled(); } }; t.addEventListener('pointerup', end); t.addEventListener('pointercancel', end); t.addEventListener('pointerleave', () => { this.ghost.hidden = true; });
    t.addEventListener('keydown', e => { const a = this.app, C = a.clock, i = a.shown?.i; if (!C || i === undefined) return; const n = C.times.length, d = { ArrowRight: i + 1, ArrowUp: i + 1, ArrowLeft: i - 1, ArrowDown: i - 1, PageUp: i + 10, PageDown: i - 10, Home: 0, End: n - 1 }[e.key]; if (d === undefined) return; e.preventDefault(); a.seek(C.times[Math.max(0, Math.min(n - 1, d))]); this.ui.settled(); }); new ResizeObserver(() => this.paint()).observe(t);
  }
  get app() { return this.ui.app; }
  // which measurement is on the paper
  get id() { const S = this.app.series || {}, ok = i => S[i]?.v?.length && this.app.m.probes[i]; return ok(this.pickd) ? this.pickd : Object.keys(this.app.m.probes).find(ok); }
  draw() {
    const a = this.app, C = a.clock, on = !!C && a.timed && (a.mode === 'results' || a.study.tab === 'whatif'); this.host.hidden = !on; if (document.body.classList.contains('timed') !== on) { document.body.classList.toggle('timed', on); a.view.resize?.(); } if (!on) return; const P = a.m.probes, id = this.id, L = Object.entries(P).filter(([i]) => a.series[i]?.v?.length);
    this.host.classList.toggle('long', !!id && P[id].name.length > 17); this.name.replaceChildren(h('span', {}, id ? P[id].name : 'Nothing measured yet'), ...(L.length > 1 ? [ic('down', 14), h('select', { 'aria-label': 'Measurement on the strip', onchange: e => { this.pickd = e.target.value; this.draw(); } }, L.map(([i, p]) => h('option', { value: i, selected: i === id }, p.name)))] : [])); this.paint(); this.move();
  }
  paint() {
    const a = this.app, C = a?.clock, t = this.tape; if (!C || this.host.hidden) return; const W = t.clientWidth, H = t.clientHeight, u = RU(a), k = UNITS[u][0], end = C.end / k; if (W < 60) return; const id = this.id, s = id && a.series[id], p = a.m.probes[id], x1 = this.x1 = 14, B = 24, sc = s && scale(s.v, a.read[id], p), x0 = this.x0 = sc ? 16 + Math.max(...[sc.lo, sc.hi].map(q => inkWide(fmt(q, 3)))) : 10, X = v => x0 + v / end * (W - x0 - x1), g = el('svg', { width: W, height: H, 'aria-hidden': 'true' }), big = ticks(0, end, Math.max(2, Math.min(10, W / 72))), st = big[1] - big[0];
    for (let i = 0; i * st / 5 <= end * 1.0001; i++) { const x = Math.round(X(i * st / 5)) + .5, M = i % 5 === 0; g.append(el('path', { d: `M${x} 0V${H - B}`, class: M ? 'g2' : 'g1' }), el('path', { d: `M${x} ${H - B}v${M ? 7 : 4}`, class: 'tk' })); } this.marks = []; for (const v of big) { const x = X(v), last = x > W - 26, e = el('text', { x: v ? last ? W - 3 : x : x, y: H - 5, 'text-anchor': v ? last ? 'end' : 'middle' : 'middle' }, fmt(back(C, v * k) / k) + (v === big.at(-1) ? ` ${u}` : '')), w = inkWide(e.textContent), m = v && last ? W - 3 - w / 2 : x; g.append(e); this.marks.push([e, m - w / 2, m + w / 2]); }
    if (s) {
      const read = a.read[id], { lo, hi, lim } = sc, T = 9, Y = q => T + (hi - q) / (hi - lo) * (H - B - T - 8); this.Y = Y;
      if (lo < 0 && hi > 0) g.append(el('path', { d: `M${x0} ${Math.round(Y(0)) + .5}H${W}`, class: 'g2' })); if (lim !== null && lim >= lo && lim <= hi) g.append(el('path', { d: `M${x0} ${Y(lim)}H${W}`, class: 'lm' }));
      let d = '', pen = false; s.v.forEach((q, i) => { if (!Number.isFinite(q)) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(C.times[i] / k).toFixed(1)} ${Y(q).toFixed(1)}`; pen = true; }); const cid = 'tape-cut'; g.append(el('clipPath', { id: cid }, el('rect', { x: x0 - 2, y: 0, width: W - x0 + 2, height: H - B })), el('path', { d, class: 'tr', 'clip-path': `url(#${cid})` })); if (['max', 'min', 'reach'].includes(p.when) && read?.t !== undefined && Number.isFinite(read.v)) { const x = X(read.t / k), y = Y(p.when === 'reach' ? value(p.level ?? '0', a.env) : read.v); if (Number.isFinite(y) && y > 0 && y < H - B) g.append(el('path', { d: `M${x} ${y - 5}l5 5l-5 5l-5 -5z`, class: 'dm' })); }
      for (const [q, y] of [[hi, 12], [lo, H - B - 5]]) { g.append(el('text', { x: 6, y, class: 'yl' }, fmt(Math.abs(q) < 1e-9 * (hi - lo) ? 0 : q, 3))); }
    }
    t.querySelector('svg')?.remove(); t.prepend(g); t.append(this.ghost, this.cur); this.move();
  }
  // the pointer and the numbers beside it
  move() {
    const a = this.app, C = a?.clock, S = a?.shown; if (!C || !S || this.host.hidden) return; const u = RU(a), W = this.tape.clientWidth, x = this.x0 + S.t / C.end * (W - this.x0 - this.x1), id = this.id, s = id && a.series[id], t = txt(a, S.t); this.cur.style.transform = `translateX(${x.toFixed(1)}px)`; const b = this.cur.firstChild; b.textContent = t; const w = b.offsetWidth / 2; const at = Math.max(w, Math.min(W - w, x)); b.style.transform = `translateX(${(at - x - w).toFixed(1)}px)`; for (const [e, l, r] of this.marks || []) e.style.opacity = l < at + w + 5 && r > at - w - 5 ? 0 : 1;      // no number half under the marker
   
    if (s) { const j = Math.min(C.times.length - 1, S.i + 1), v = S.mix ? s.v[S.i] * (1 - S.mix) + s.v[j] * S.mix : s.v[S.i]; this.num.replaceChildren(Number.isFinite(v) ? fmt(v, 3) : '–', h('u', {}, ' ' + s.unit)); } else this.num.replaceChildren(); this.when.textContent = C.load ? back(C, S.t) < 1e-9 && S.t > 1 ? 'load off again' : back(C, S.t) < S.t ? `${t}%, easing off` : `at ${t}% load` : `at ${t} ${u}`; const run = !!a.running; if (this.was !== run) { this.was = run; this.play.replaceChildren(ic(run ? 'pause' : 'play', 20)); this.play.setAttribute('aria-label', run ? 'Pause' : 'Play'); }
    this.tape.setAttribute('aria-valuemin', '0'); this.tape.setAttribute('aria-valuemax', String(C.times.length - 1)); this.tape.setAttribute('aria-valuenow', String(S.i)); this.tape.setAttribute('aria-valuetext', `${t} ${u}`);
  }
  hover(e) {
    const a = this.app, C = a.clock; if (!C || a.running) { this.ghost.hidden = true; return; } const r = this.tape.getBoundingClientRect(), W = r.width - this.x0 - this.x1, i = nearest(C.times, Math.max(0, Math.min(1, (e.clientX - r.left - this.x0) / W)) * C.end), x = this.x0 + C.times[i] / C.end * W, id = this.id, s = id && a.series[id], b = this.ghost.firstChild, u = RU(a); this.ghost.hidden = i === a.shown?.i; this.ghost.style.transform = `translateX(${x}px)`; b.textContent = `${s && Number.isFinite(s.v[i]) ? `${fmt(s.v[i], 3)} ${s.unit}, ` : ''}${txt(a, C.times[i])} ${u}`; const w = b.offsetWidth; b.style.transform = `translateX(${x + w + 8 > r.width ? -w - 5 : 5}px)`;
  }
}
// every measurement over the whole run, one chart each. Clicking one shows that moment on the drawing
export function runCharts(ui, host) {
  const a = ui.app, C = a.clock, m = a.m, u = RU(a), load = C.load, k = UNITS[u][0], xs = C.times.map(t => t / k), L = distinct(m, Object.keys(m.probes).filter(i => a.series[i]?.v?.length)).map(i => [i, m.probes[i]]); if (!L.length) { host.append(h('p.hint', {}, 'Nothing is measured yet.')); return; }
  for (const [id, p] of L) { const s = a.series[id], o = a.read[id], [lo, hi, cut] = fair(s.v); lineChart(host, { title: p.name, unit: s.unit, ...(cut && { span: [lo, hi], sub: 'first instant left out' }), xlab: load ? load.go === 'off' ? 'Load put on, then taken off, %' : 'Load, %' : `Time, ${u}`, ...(load?.go === 'off' && { xtext: v => fmt(back(C, v * k) / k) }), short: 'Value', xs, ys: s.v.map(v => Number.isFinite(v) ? v : NaN), limit: o?.limit !== undefined && !['reach', 'sum'].includes(p.when) ? o.limit : undefined, plain: true, now: a.shown ? a.shown.t / k : undefined, onpick: i => { a.seek(C.times[i]); ui.settled(); }, picks: 'Click to show this moment' }); }
}
export function runCsv(a) { const C = a.clock, u = RU(a), k = UNITS[u][0], S = Object.entries(a.m.probes).filter(([i]) => a.series[i]?.v?.length), q = t => /[",]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t; return [[C.load ? 'Load (%)' : `Time (${u})`, ...S.map(([i, p]) => q(`${p.name}${a.series[i].unit ? ` (${a.series[i].unit})` : ''}`))].join(','), ...C.times.map((t, i) => [+(back(C, t) / k).toPrecision(7), ...S.map(([id]) => Number.isFinite(a.series[id].v[i]) ? +a.series[id].v[i].toPrecision(6) : '')].join(','))].join('\n'); }
