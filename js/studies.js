// Sweeps, sensitivity, optimisation, mesh check. All run many variants of the same model on the worker pool.
import { build, readProbes, unknowns } from './job.js'; import { WORN } from './catalog.js';
const lean = j => ({ ...j, ccx: false, lean: true });      // only the numbers, not the pictures
export async function variant(pool, m, over, { signal, log, opt } = {}) {
  const b = build(m, over, { lean: true, ...opt }); if (!b.job || b.bad.length) return { over, error: b.bad[0]?.msg || 'This variant can\'t be built.' };
  const r = await pool.run(lean(b.job), { signal, log }); if (r.aborted) return { over, aborted: true }; if (r.meta.error) return { over, error: r.meta.error }; return { over, env: b.env, meta: r.meta, probes: readProbes(m, r.meta, b.env) };
}
export async function batch(pool, m, list, { signal, onone, opt } = {}) { pool.warm(Math.min(list.length, pool.max)); let n = 0; return Promise.all(list.map(async (o, i) => { const r = await variant(pool, m, o, { signal, opt }); r.i = i; if (!r.aborted) onone?.(r, ++n, list.length); return r; })); }
export const range = (a, b, n) => Array.from({ length: n }, (_, i) => n < 2 ? a : a + (b - a) * i / (n - 1));
export async function convergence(pool, m, { signal, onone } = {}) {      // the same model on ever finer meshes
  let sc = [1.5, 1, .67, .45], n = 0, limited = false; pool.warm(Math.min(sc.length, pool.max));
  if (pool.cap) {      // a phone: one coarse solve tells how fine the finest mesh can be, then the others are spaced from there
    const r = await variant(pool, m, {}, { signal, opt: { scale: 1.5, adapt: 0 } }), d = r.meta ? unknowns(r.meta) : 0, f = 1.5 * (r.meta?.eased || 1) * (d * 1.15 / pool.cap) ** .65; if (f > .45) { limited = true; sc = [2.744, 1.96, 1.4, 1].map(k => k * f); }
  }
  const over = !!m.time?.on, runs = sc.map(async (s, i) => { const r = await variant(pool, m, {}, { signal, opt: { scale: s, adapt: 0 } }); r.scale = s; r.i = i; if (!r.aborted) onone?.(r, ++n, sc.length + (over ? 1 : 0)); return r; });
  const tight = over && variant(pool, m, {}, { signal, opt: { scale: sc[1], adapt: 0, tol: .15 } }).then(r => { if (!r.aborted) onone?.(r, ++n, sc.length + 1); return r; }), rs = await Promise.all(runs), t = await tight; return Object.assign(judge(m, rs, t), { limited });
}
export function judge(m, rs, tight) {      // `tight`: the second mesh again with much shorter time steps
  const ok = rs.filter(r => r.probes), out = { runs: rs, probes: {} };
  for (const id in m.probes) {
    const q = ok.map(r => ({ h: r.scale, v: r.probes[id]?.v, dofs: unknowns(r.meta) })).filter(p => Number.isFinite(p.v)); if (m.probes[id].qty === 'life' && ok.length === rs.length && ok.length && ok.every(r => r.probes[id]?.v === Infinity)) { out.probes[id] = { q, endless: true, verdict: 'settled', missing: 0, last: 0, order: NaN, est: NaN, band: 0 }; continue; } if (q.length < 3) { out.probes[id] = { q, verdict: 'unknown', missing: rs.length - q.length, why: rs.find(r => r.error)?.error || ok.map(r => r.probes[id]?.error).find(Boolean) || '', last: NaN, order: NaN, est: NaN, band: Infinity }; continue; }
    const life = m.probes[id].qty === 'life', fine = life ? .1 : WORN[m.probes[id].qty] ? .02 : .01;      // a life goes with a high power of the stress, so it is judged by its order of magnitude, and a tenth more or less means nothing
    const v = q.map(p => life ? Math.log10(p.v) : p.v), n = v.length, d = v.slice(1).map((x, i) => x - v[i]), d2 = Math.abs(d[n - 2]), d1 = Math.abs(d[n - 3]), d0 = n > 3 ? Math.abs(d[n - 4]) : NaN, ref = life ? 1 / Math.LN10 : Math.max(Math.abs(v[n - 1]), 1e-12), last = d2 / ref, r = q[n - 2].h / q[n - 1].h;
    const order = d1 > 0 && d2 > 0 ? Math.log(d1 / d2) / Math.log(r) : NaN, mono = d[n - 2] * d[n - 3] > 0, all = d.every(x => x * d[0] > 0); let verdict, est = NaN;
    const jump = d0 >= 0 && d1 > 2 * d0 && d1 > 4 * d2 && d1 > fine * ref;      // still for a while, then a leap: the last small step says little
    // steps that all go one way and don't get smaller lead nowhere. A tiny drift can be the rounding of the mesh
    const climb = all && order < .15 && last > .3 * fine, low = WORN[m.probes[id].qty] === 'min', away = low ? v[n - 1] < v[0] : Math.abs(v[n - 1]) > Math.abs(v[0]), far = life ? v[0] - v[n - 1] > .3 : low ? v[0] / v[n - 1] > 1.12 : Math.abs(v[n - 1] / v[0]) > 1.12; const p = mono ? Math.max(.15, Math.min(order, 4)) : 1; let band = 1.25 * d2 / (r ** p - 1) / ref;
    if (!mono) band = Math.max(band, 1.25 * Math.abs(v[n - 1] - v[n - 3]) / ref); if (jump) band = Math.max(band, 1.25 * d1 / ref);
    if (last < 1e-6 && !jump) { verdict = 'settled'; band = 0; } else if (climb || all && away && order < .8 && far) verdict = away ? 'growing' : 'moving'; else { const s = Math.max(last, band / 2); verdict = s < fine ? 'settled' : s < 5 * fine ? 'close' : 'moving'; }
    if (mono && !jump && order > .15 && verdict !== 'growing') { est = v[n - 1] + (v[n - 1] - v[n - 2]) / (r ** p - 1); if (life) est = 10 ** est; }
    out.probes[id] = { q, fine, last, order, verdict, est, band: verdict === 'growing' ? Infinity : band, missing: rs.length - q.length };
    const a = rs[1]?.probes?.[id]?.v, b = tight?.probes?.[id]?.v; if (Number.isFinite(a) && Number.isFinite(b)) { const o = out.probes[id]; o.steps = Math.abs(life ? Math.log10(a / b) : a - b) / ref; if (verdict !== 'growing') { o.band += o.steps; if (o.steps > 5 * fine) o.verdict = 'moving'; else if (o.steps > fine && o.verdict === 'settled') o.verdict = 'close'; } } else if (tight && !tight.aborted) out.probes[id].untimed = true;
  } return out;
}
export async function sensitivity(pool, m, env, names, pct, { signal, onone } = {}) {
  const list = [{}]; for (const n of names) for (const s of [-1, 1]) list.push({ [n]: env[n] * (1 + s * pct / 100) }); const rs = await batch(pool, m, list, { signal, onone }); return { base: rs[0], rows: names.map((n, i) => ({ name: n, lo: rs[1 + 2 * i], hi: rs[2 + 2 * i] })) };
}
// Parallel pattern search: poll every direction at once, move to the best, shrink when nothing improves.
// Derivative-free, respects bounds, survives failed variants, and always keeps the best feasible design.
export async function optimise(pool, m, env, { goal, vars, budget = 40 }, { signal, onstep } = {}) {
  const sgn = goal.sense === 'max' ? -1 : 1, k = vars.length, seen = new Map(), log = []; let scale = null;
  // when a value should be reached as late as possible, never reaching it is best
  const val = r => { if (!r.probes) return [Infinity, Infinity]; const o = r.probes[goal.probe]?.v, never = o === Infinity && goal.sense === 'max'; if (!Number.isFinite(o) && !never) return [Infinity, Infinity]; let miss = 0; for (const id in r.probes) miss += r.probes[id].pass === false ? r.probes[id].rel : 0; return [miss, sgn * o]; };
  const better = (a, b) => a[0] > 1e-9 || b[0] > 1e-9 ? (Math.abs(a[0] - b[0]) > 1e-9 ? a[0] < b[0] : a[1] < b[1]) : a[1] < b[1] - 1e-9 * Math.abs(b[1]);
  const over = u => Object.fromEntries(vars.map((v, i) => [v.name, v.step ? Math.round((v.lo + u[i] * (v.hi - v.lo)) / v.step) * v.step : v.lo + u[i] * (v.hi - v.lo)])), key = u => Object.values(over(u)).map(x => x.toPrecision(9)).join();
  const run = async us => { const fresh = us.filter((u, i) => !seen.has(key(u)) && us.findIndex(w => key(w) === key(u)) === i).slice(0, Math.max(0, budget - log.length)); pool.warm(Math.min(fresh.length, pool.max)); await Promise.all(fresh.map(async u => { const r = await variant(pool, m, over(u), { signal }); if (r.aborted) return; r.u = u; r.score = val(r); seen.set(key(u), r); r.n = log.push(r); if (!best || better(r.score, best.score)) { best = r; r.best = true; } onstep?.(log, best); })); return us.map(u => seen.get(key(u))).filter(Boolean); };
  let best = null; const clamp = x => Math.max(0, Math.min(1, x)); let x = vars.map(v => clamp((env[v.name] - v.lo) / (v.hi - v.lo))); const start = [x], g = k === 1 ? [0, .25, .5, .75, 1].map(t => [t]) : [vars.map(() => .5), ...vars.flatMap((_, i) => [.15, .85].map(t => vars.map((_, j) => j === i ? t : .5)))]; await run([...start, ...g]); if (!best) return { log, best };
  const first = seen.get(key(x)); let d = k === 1 ? .125 : .22; while (log.length < budget && d > .004 && !signal?.aborted) { const c = best, dirs = vars.flatMap((_, i) => [1, -1].map(s => c.u.map((t, j) => j === i ? clamp(t + s * d) : t))); if (k > 1) dirs.push(c.u.map((t, j) => clamp(t + d * .7 * (j % 2 ? -1 : 1))), c.u.map((t, j) => clamp(t - d * .7 * (j % 2 ? -1 : 1)))); await run(dirs); if (best === c) d *= .45; } return { log, best, first, done: d <= .004 };
}
