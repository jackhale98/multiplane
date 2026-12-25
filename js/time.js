// Change over time: how a load varies, the instants the solver has to hit, and what a measurement says about a whole run.
import { bind, value, names, ExprError } from './expr.js';
export const UNITS = { µs: [1e-6, 'microseconds'], ms: [1e-3, 'milliseconds'], s: [1, 'seconds'], min: [60, 'minutes'], h: [3600, 'hours'], '%': [.01, 'percent of the load'] };      // the last one is for steady loads that go on a little at a time
// How a load can vary. Fields are [key, label, unit, default, optional]; "time" stands for the unit the project counts in.
export const SIGNALS = {
  steady: ['Stays the same', []],
  ramp: ['Ramps up or down', [['a', 'At first', '%', '0'], ['b', 'In the end', '%', '100'], ['from', 'Starts after', 'time', '0'], ['over', 'Takes', 'time', '10']]],
  pulse: ['On for a while', [['from', 'On after', 'time', '0'], ['to', 'Off after', 'time', '10']]],
  cycle: ['On and off, repeating', [['period', 'One round takes', 'time', '10'], ['on', 'On for', '% of it', '50'], ['from', 'First on after', 'time', '0']]],
  swing: ['Swings back and forth', [['freq', 'Frequency', 'Hz', '50'], ['low', 'Lowest point', '%', '-100'], ['phase', 'Starts at an angle of', '°', '0']]],
  table: ['Follows a table', []],
};
// Which value of a condition the pattern works on. Where there is a choice, the first is the usual one.
export const VARIES = {
  displacement: [['', 'Movement', ['ux', 'uy', 'uz']]], pressure: [['', 'Pressure', ['p']]], force: [['', 'Force', ['Fx', 'Fy', 'Fz']]], traction: [['', 'Load', ['tx', 'ty', 'tz']]], moment: [['', 'Moment', ['M']]], ref: [['', 'Force and moment', ['Fx', 'Fy', 'M']], ['h', 'Set movement', ['hx', 'hy', 'ht']]], face: [['', 'Pressure', ['p']]], warp: [['', 'Difference', ['dT']]], faceair: [['Tinf', 'Surroundings', ['Tinf']], ['h', 'Coefficient', ['h']]], temperature: [['', 'Temperature', ['T']]], convection: [['Tinf', 'Surroundings', ['Tinf']], ['h', 'Coefficient', ['h']]], heatflux: [['', 'Heat', ['q']]], heatpower: [['', 'Heat', ['P']]], radiation: [['', 'Surroundings', ['Tamb']]],
  inlet: [['U', 'Speed', ['U']], ['T', 'Temperature', ['T']]], outlet: [['', 'Pressure', ['p']]], movingwall: [['', 'Speed', ['U']]], voltage: [['', 'Voltage', ['V']]], current: [['', 'Current', ['I']]], coil: [['', 'Current', ['I', 'U']]], electrode: [['', 'Voltage', ['U', 'Q']]], foil: [['', 'Voltage', ['U', 'Q']]], charge: [['', 'Charge', ['Q', 'rho']]], film: [['', 'Charge', ['Q', 's']]],
};
export const WARM = new Set(['T', 'Tinf', 'Tamb']);      // on a temperature, 0% is the starting temperature and 100% the value given
export const varied = (kind, sig) => VARIES[kind]?.find(q => q[0] === sig?.of) || VARIES[kind]?.[0];
export const lively = sig => !!sig?.kind && sig.kind !== 'steady';
export function fresh(kind, end) {      // a sensible start for a pattern, scaled to the time that is followed
  const n = v => String(+v.toPrecision(2)), o = { kind }; for (const [k, , , d] of SIGNALS[kind]?.[1] || []) o[k] = d; if (kind === 'ramp') o.over = n(end / 4); if (kind === 'pulse') o.to = n(end / 2); if (kind === 'cycle') o.period = n(end / 5); if (kind === 'table') o.rows = [['0', '0'], [n(end / 4), '100'], [n(end), '100']]; return o;
}
const T = ['var', 't'], call = (f, ...a) => ['call', f, ...a], less = (a, b) => typeof a === 'number' && typeof b === 'number' ? a - b : ['-', a, b];
const MANY = 400;
// The share of a load as a formula of t in seconds, with the instants where it bends (stops) or leaps (jumps)
export function signal(sig, env, unit, end) {
  const o = { f: 1, stops: [], jumps: [] }; if (!lively(sig)) return o; const F = SIGNALS[sig.kind]?.[1]; if (!F) return o; const v = {}; for (const [k, label, u] of F) try { v[k] = value(sig[k], env) * (u === 'time' ? unit : u[0] === '%' ? .01 : 1); } catch (e) { throw new ExprError(`${label}: ${e.message}`); }
  if (F.some(([k, , u]) => u === 'time' && v[k] < 0)) throw new ExprError('A time can\'t be below zero.'); const inside = l => l.filter(t => t > 0 && t < end);
  if (sig.kind === 'ramp') { if (v.over > 0) { o.f = ['+', v.a, ['*', v.b - v.a, call('min', 1, call('max', 0, ['/', less(T, v.from), v.over]))]]; o.stops = [v.from, v.from + v.over]; } else { o.f = v.from > 0 ? call('if', less(T, v.from), v.b, v.a) : v.b; o.stops = o.jumps = [v.from]; } }
  if (sig.kind === 'pulse') { if (!(v.to > v.from)) throw new ExprError('It has to switch on before it switches off.'); o.f = ['*', v.from > 0 ? call('step', less(T, v.from)) : 1, call('step', less(v.to, T))]; o.stops = o.jumps = [v.from, v.to]; }
  if (sig.kind === 'cycle') { if (!(v.period > 0)) throw new ExprError('One round must take longer than zero.'); if (!(v.on > 0 && v.on < 1)) throw new ExprError('The share it is on must be between 0 and 100%.'); const n = (end - v.from) / v.period; if (n > MANY) throw new ExprError(`It would switch on ${Math.round(n)} times, which takes too long to follow. Follow a shorter time, or use its average instead.`); const on = call('step', less(v.on * v.period, call('mod', less(T, v.from), v.period))); o.f = v.from > 0 ? ['*', call('step', less(T, v.from)), on] : on; for (let i = 0; i <= n; i++) o.stops.push(v.from + i * v.period, v.from + (i + v.on) * v.period); o.jumps = o.stops; }
  if (sig.kind === 'swing') { if (!(v.freq > 0)) throw new ExprError('The frequency must be above zero.'); if (v.freq * end > MANY) throw Object.assign(new ExprError(`It would swing ${Math.round(v.freq * end)} times, which takes too long to follow. Follow a shorter time.`), { swings: v.freq }); o.f = ['+', (1 + v.low) / 2, ['*', (1 - v.low) / 2, call('sin', ['+', ['*', 2 * Math.PI * v.freq, T], v.phase * Math.PI / 180])]]; o.fast = v.freq; }
  if (sig.kind === 'table') { const R = (sig.rows || []).map(([t, p]) => [value(t, env) * unit, value(p, env) / 100]); if (R.length < 2) throw new ExprError('The table needs at least two rows.'); for (let i = 1; i < R.length; i++) { if (R[i][0] < R[i - 1][0]) throw new ExprError('The times in the table must go up.'); if (R[i][0] === R[i - 1][0]) { o.jumps.push(R[i][0]); R[i][0] += 1e-9 * end; } } o.f = ['table', T, R]; if (R.length <= MANY) o.stops = R.map(r => r[0]); }
  o.stops = inside(o.stops); o.jumps = inside(o.jumps); return o;
}
// Where a formula of t that somebody typed bends or leaps: every place where one of its functions switches over
const SIDE = { min: (a, b) => a < b, max: (a, b) => a < b, abs: a => a < 0, step: a => a > 0, if: c => c > 0, mod: (a, b) => Math.floor(a / b) }, LEAPS = ['step', 'if', 'mod'];
export function turns(f, end, o = { stops: [], jumps: [] }) {
  if (!Array.isArray(f)) return o; for (const q of f.slice(1)) turns(q, end, o); const side = f[0] === 'call' && SIDE[f[1]]; if (!side) return o; const A = f.slice(2, side.length + 2), n = names(['', ...A]); if (!n.has('t') || n.size > 1) return o;
  const at = t => side(...A.map(q => bind(q, { t }))), N = 4000; let last = at(0), found = []; for (let i = 1; i <= N; i++) { let hi = end * i / N, lo = end * (i - 1) / N; const now = at(hi); if (now === last) continue; for (let k = 0; k < 60; k++) { const m = (lo + hi) / 2; if (at(m) === last) lo = m; else hi = m; } found.push(+hi.toPrecision(12)); last = now; }
  found = found.filter(t => t > 1e-9 * end && t < end * (1 - 1e-9)); if (found.length <= MANY) { o.stops.push(...found); if (LEAPS.includes(f[1])) o.jumps.push(...found); } return o;
}
export const at = (f, t) => typeof f === 'number' ? f : bind(f, { t });
export function sample(f, end, n = 240) { const o = []; for (let i = 0; i <= n; i++) o.push(at(f, Math.min(end, (i + 1e-6) / n * end))); return o; }
// how fast a varying value changes, as an angular frequency: its steepest slope against its largest value
export function pace(f, end) { if (typeof f === 'number') return 0; const v = sample(f, end, 4000), top = Math.max(...v.map(Math.abs)); let s = 0; for (let i = 1; i < v.length; i++) s = Math.max(s, Math.abs(v[i] - v[i - 1])); return top ? Math.min(s / top * 4000 / end, 600 / end + 0) || 0 : 0; }
export const top = (f, end) => typeof f === 'number' ? Math.abs(f) : Math.max(...sample(f, end).map(Math.abs));

// ---- reading a run
export const WHEN = { end: 'At the end', max: 'Highest over time', min: 'Lowest over time', avg: 'Average over time', sum: 'Added up over time', reach: 'Time to reach a value' };
// the same for steady loads that go on step by step, by where the story ends: with all of the load on, with it off again, or when the metal gives way
const WAY = { max: 'Highest on the way', min: 'Lowest on the way', reach: 'Load at which it reaches a value' }; export const LOADED = { up: { end: 'With all of the load on', ...WAY }, off: { end: 'With the load off again', full: 'With all of the load on', ...WAY }, limit: { end: 'Just before it gives way', full: 'With 100% of the load on', ...WAY } };
// which of these a measurement asks for. load: the story of the load, if there is one
export const whenOf = (p, load) => { const w = p.when && p.when !== 'once' ? p.when : 'end'; return load ? w in LOADED[load.go] ? w : 'end' : w === 'full' ? 'end' : w; };
const SUM = { W: 'J', A: 'A·s', N: 'N·s', 'cm³/s': 'cm³', 'L/min': '' };
export const unitOf = (u, when, tu) => when === 'reach' ? tu : when === 'sum' ? SUM[u] || (u ? u + '·s' : 's') : u;
// One number out of a whole run: { v, i: the moment it belongs to, t }. `v` may hold gaps (null).
export function reduce(when, t, v, { since = 0, level, stops = [], unit = 1 } = {}) {
  const I = t.map((_, i) => i).filter(i => t[i] >= since * (1 - 1e-9) && Number.isFinite(v[i])); if (!I.length) return null; const last = I.at(-1);
  if (when === 'max' || when === 'min') {
    const s = when === 'max' ? 1 : -1; let k = I[0]; for (const i of I) if (s * v[i] > s * v[k]) k = i; const o = { v: v[k], i: k, t: t[k] }, j = I.indexOf(k), a = I[j - 1], b = I[j + 1];
    // the true top lies between the kept moments: a parabola through the three highest finds it, unless the load leaps there
    if (a !== undefined && b !== undefined && !stops.some(q => Math.abs(q - t[k]) < 1e-9 * (Math.abs(q) + 1))) { const p = t[a] - t[k], q = t[b] - t[k], e = v[a] - v[k], f = v[b] - v[k], A = (e / p - f / q) / (p - q), B = e / p - A * p, d = -B / (2 * A), r = q / -p; if (s * A < 0 && r > .4 && r < 2.5 && d > p && d < q) { const w = v[k] + B * d / 2; if (Math.abs(w - v[k]) <= Math.max(Math.abs(e), Math.abs(f)) * .5) { o.v = w; o.t = t[k] + d; } } } return o;
  }
  if (when === 'avg' || when === 'sum') { let s = 0; for (let j = 1; j < I.length; j++) s += (v[I[j]] + v[I[j - 1]]) / 2 * (t[I[j]] - t[I[j - 1]]); const d = t[last] - t[I[0]]; return { v: when === 'sum' ? s : d > 0 ? s / d : v[last], i: last, t: t[last] }; }
  if (when === 'full') { const b = I.find(i => t[i] >= 1 - 1e-9); if (b === undefined) return null; const a = I[I.indexOf(b) - 1], f = a === undefined ? 1 : (1 - t[a]) / (t[b] - t[a]); return { v: a === undefined ? v[b] : v[a] + (v[b] - v[a]) * f, i: b, t: 1 }; }      // where the whole load is on for the first time
  if (when === 'reach') { const s = Math.sign(level - v[I[0]]); if (!s) return { v: (t[I[0]] - since) / unit, i: I[0], t: t[I[0]] }; for (let j = 1; j < I.length; j++) { const [a, b] = [I[j - 1], I[j]]; if (s * (level - v[b]) <= 0) { const q = t[a] + (t[b] - t[a]) * (level - v[a]) / (v[b] - v[a]); return { v: (q - since) / unit, i: b, t: q }; } } return { v: Infinity, i: last, t: t[last] }; }
  return { v: v[last], i: last, t: t[last] };
}
export const nearest = (times, t) => { let a = 0, b = times.length - 1; while (b - a > 1) { const c = (a + b) >> 1; times[c] <= t ? a = c : b = c; } return t - times[a] < times[b] - t ? a : b; };
// a time in the project's unit, with as many digits as its length asks for
export const clockText = (t, end, unit) => { if (unit === '%') return String(+(100 * t).toFixed(1)); const u = UNITS[unit][0], d = Math.max(0, 2 - Math.floor(Math.log10(end / u) + 1e-9)); return (t / u).toFixed(Math.min(6, d)); };
// The fields of a run at one moment, unpacked from the kept values when they are asked for
export class Moments {
  constructor(arrays, clock) { this.A = arrays; this.n = clock.times.length; this.map = arrays['~map']; this.of = {}; for (const k in arrays) if (k[0] === '~' && k !== '~map') this.of[k.slice(1)] = arrays[k]; }
  has(k) { return k in this.of; }
  raw(k, i) { const S = this.of[k], w = S.length / this.n; return S.subarray(i * w, (i + 1) * w); }
  get(k, i) { const S = this.of[k], a = this.A[k]; if (!S || i === this.n - 1) return a; const w = S.length / this.n, o = i * w, out = new Float32Array(a.length); if (w === a.length) out.set(S.subarray(o, o + w)); else for (let j = 0; j < out.length; j++) out[j] = S[o + this.map[j]]; return out; }
  view(i) { const self = this, got = {}; return new Proxy(this.A, { get: (A, k) => typeof k === 'string' && self.has(k) ? got[k] ??= self.get(k, i) : A[k] }); }
}
// a flow or a heat flow that starts at once is nearly without limit in the first instant. The paper leaves that out when it would flatten the rest
export function fair(v) { const q = v.filter(Number.isFinite), lo = Math.min(...q), hi = Math.max(...q); if (q.length < 16) return [lo, hi, false]; const r = v.slice(Math.ceil(v.length * .1)).filter(Number.isFinite), a = Math.min(...r), b = Math.max(...r), d = b - a; return r.length > 9 && d > 0 && hi - lo > 5 * d && hi - lo > .6 * Math.max(Math.abs(a), Math.abs(b)) ? [Math.max(lo, a - .5 * d), Math.min(hi, b + .5 * d), true] : [lo, hi, false]; }
// the same quantity in the same place, read in two ways: one curve, one label
export const sameCurve = p => JSON.stringify(Object.entries(p).filter(([k]) => !['name', 'when', 'since', 'level', 'target'].includes(k)).sort());
export function distinct(m, ids) { const seen = new Set(); return ids.filter(i => { const k = sameCurve(m.probes[i]); return !seen.has(k) && seen.add(k); }); }
// How the fluid begins, unless it was chosen: already flowing when a warm-up is followed, at rest when the flow itself is.
export const starts = m => m.time.flow || (m.physics.heat ? 'settled' : 'still');
