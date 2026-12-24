// Constrained sketch: PlaneGCS solving, region detection, crossing detection. Lengths in mm.
import { make_gcs_wrapper } from '../vendor/planegcs/index.js';
import { value } from './expr.js'; import { meet, pairs } from './trace.js';
let gcs, from; export async function init(locateFile) { from = locateFile; gcs = await make_gcs_wrapper(locateFile); gcs.debug_mode = 0; }
const TAU = Math.PI * 2, hyp = Math.hypot;
export const uid = (o, k) => { let i = 1; while (k + i in o) i++; return k + i; };
export const P = (s, id) => s.points[id];
export const radius = (s, c) => c.type === 'circle' ? c.r : hyp(P(s, c.a).x - P(s, c.c).x, P(s, c.a).y - P(s, c.c).y);
export function arcAngles(s, c) { const o = P(s, c.c), a = Math.atan2(P(s, c.a).y - o.y, P(s, c.a).x - o.x); let b = Math.atan2(P(s, c.b).y - o.y, P(s, c.b).x - o.x); while (b <= a + 1e-9) b += TAU; return [a, b]; }   // always counter-clockwise a -> b
export function sample(s, c, n = 32) {
  if (c.type === 'line') { const a = P(s, c.a), b = P(s, c.b); return [[a.x, a.y], [b.x, b.y]]; }
  const o = P(s, c.c), r = radius(s, c), [a, b] = c.type === 'circle' ? [0, TAU] : arcAngles(s, c), m = Math.max(4, Math.ceil(n * (b - a) / TAU * 2)), q = [];
  for (let i = 0; i <= m; i++) { const t = a + (b - a) * i / m; q.push([o.x + r * Math.cos(t), o.y + r * Math.sin(t)]); } return q;
}
export const curveLen = (s, c) => c.type === 'line' ? hyp(P(s, c.a).x - P(s, c.b).x, P(s, c.a).y - P(s, c.b).y) : radius(s, c) * (c.type === 'circle' ? TAU : (([a, b]) => b - a)(arcAngles(s, c)));
export function midOf(s, c) { if (c.type === 'line') { const a = P(s, c.a), b = P(s, c.b); return [(a.x + b.x) / 2, (a.y + b.y) / 2]; } const o = P(s, c.c), r = radius(s, c), t = c.type === 'circle' ? Math.PI / 4 : (([a, b]) => (a + b) / 2)(arcAngles(s, c)); return [o.x + r * Math.cos(t), o.y + r * Math.sin(t)]; }
export const endpoints = c => c.type === 'circle' ? [] : [c.a, c.b];
// centres of held arcs and joints inside a followed curve: nothing for the user to grab
const calm = new WeakMap(); export function quiet(s) {
  let q = calm.get(s.curves); if (q && q.n === Object.keys(s.curves).length && q.h === Object.values(s.curves).reduce((n, c) => n + !!c.held, 0)) return q.set; const on = {}, set = new Set(); for (const c of Object.values(s.curves)) for (const k of ['a', 'b', 'c']) if (c[k]) (on[c[k]] ??= []).push([c, k]); for (const p in on) if (p !== 'O' && !s.points[p]?.keep && (on[p].every(([c, k]) => k === 'c' && c.held) || on[p].length === 2 && on[p].every(([c, k]) => k !== 'c' && c.held && c.run && c.run === on[p][0][0].run))) set.add(p); calm.set(s.curves, { set, n: Object.keys(s.curves).length, h: Object.values(s.curves).reduce((n, c) => n + !!c.held, 0) }); return set;
}
export const DIMS = { len: 'Length', dist: 'Distance', dx: 'Horizontal distance', dy: 'Vertical distance', pl: 'Distance to line', rad: 'Radius', dia: 'Diameter', ang: 'Angle' };
export const GEO = { h: 'Horizontal', v: 'Vertical', par: 'Parallel', perp: 'Perpendicular', tan: 'Tangent', eq: 'Equal', on: 'On curve', mid: 'Midpoint', sym: 'Symmetric', fix: 'Fixed', conc: 'Same centre' };
export function measure(s, k) {
  const c = s.curves[k.c], p = P(s, k.p), q = P(s, k.q);
  switch (k.type) {
    case 'len': return curveLen(s, c); case 'dist': return hyp(p.x - q.x, p.y - q.y); case 'dx': return Math.abs(q.x - p.x); case 'dy': return Math.abs(q.y - p.y); case 'rad': return radius(s, c); case 'dia': return 2 * radius(s, c);
    case 'pl': { const a = P(s, c.a), b = P(s, c.b); return Math.abs((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)) / curveLen(s, c); }
    case 'ang': { const d = s.curves[k.d], u = [P(s, c.b).x - P(s, c.a).x, P(s, c.b).y - P(s, c.a).y], w = [P(s, d.b).x - P(s, d.a).x, P(s, d.b).y - P(s, d.a).y]; return Math.abs(Math.atan2(u[0] * w[1] - u[1] * w[0], u[0] * w[0] + u[1] * w[1])) * 180 / Math.PI; }
  }
}
const tangentAt = (s, c, d) => endpoints(c).find(p => endpoints(d).includes(p));
// What has to move together: points, arcs and circles that share a point or a relation. Every group is solved by itself, and
// an edge that is held stays where it is, so a drawing with hundreds of edges stays quick.
const parts = c => c.type === 'circle' ? [c.c] : c.type === 'arc' ? [c.a, c.b, c.c] : [c.a, c.b];
function groups(s) {
  const fixed = new Set(['O']), up = new Map(), at = new Map(), out = []; let lone = 0; for (const k of Object.values(s.cons)) if (k.type === 'fix') fixed.add(k.p); for (const [id, c] of Object.entries(s.curves)) if (c.held) { fixed.add(id); parts(c).forEach(p => fixed.add(p)); }
  const top = i => { let t = i; while (up.get(t) !== t) t = up.get(t); while (up.get(i) !== t) { const n = up.get(i); up.set(i, t); i = n; } return t; }, tie = l => { l = l.filter(i => !fixed.has(i)); for (const i of l) { if (!up.has(i)) up.set(i, i); up.set(top(i), top(l[0])); } return l[0]; };
  const all = id => [...parts(s.curves[id]), ...(s.curves[id].type === 'line' ? [] : [id])], of = k => [k.p, k.q].filter(Boolean).concat(k.c ? all(k.c) : [], k.d ? all(k.d) : []), first = new Map(); for (const [id, c] of Object.entries(s.curves)) if (c.type !== 'line' && !c.held) tie(all(id)); for (const [id, k] of Object.entries(s.cons)) if (k.type !== 'fix') first.set(id, tie(of(k)));
  const g = i => { const t = i === undefined ? {} : top(i); if (!at.has(t)) { at.set(t, { points: new Set(), curves: new Set(), cons: [], fixed }); out.push(at.get(t)); } return at.get(t); }; for (const [id, c] of Object.entries(s.curves)) if (c.type !== 'line' && !c.held) g(id).curves.add(id); for (const [id, i] of first) { const k = s.cons[id], q = g(i); q.cons.push(id); for (const p of [k.p, k.q]) p && q.points.add(p); for (const c of [k.c, k.d]) c && q.curves.add(c); }
  for (const p in s.points) if (!fixed.has(p)) { if (up.has(p)) g(p).points.add(p); else lone++; } for (const q of out) for (const c of q.curves) parts(s.curves[c]).forEach(p => q.points.add(p)); return { out, lone, fixed };
}
function primitives(s, grp, dims, drag) {
  const o = [], fixed = grp.fixed;
  for (const id of grp.points) { const p = s.points[id]; o.push({ id, type: 'point', x: p.x, y: p.y, fixed: fixed.has(id) }); }
  for (const id of grp.curves) {
    const c = s.curves[id]; if (c.type === 'circle' && c.held) o.push({ id: id + '#', type: 'circle_radius', c_id: id, radius: c.r });
    if (c.type === 'line') o.push({ id, type: 'line', p1_id: c.a, p2_id: c.b });
    else if (c.type === 'circle') o.push({ id, type: 'circle', c_id: c.c, radius: c.r });
    else { const [a, b] = arcAngles(s, c); o.push({ id, type: 'arc', c_id: c.c, radius: radius(s, c), start_angle: a, end_angle: b, start_id: c.a, end_id: c.b }, { id: id + '#', type: 'arc_rules', a_id: id }); }
  }
  for (const id of grp.cons) {
    const k = s.cons[id], c = s.curves[k.c], d = s.curves[k.d], v = dims[id], push = (t, q) => o.push({ id, type: t, ...q });
    const prop = (p, a) => ({ o_id: p, prop: a });
    switch (k.type) {
      case 'h': k.c ? push('horizontal_l', { l_id: k.c }) : push('horizontal_pp', { p1_id: k.p, p2_id: k.q }); break;
      case 'v': k.c ? push('vertical_l', { l_id: k.c }) : push('vertical_pp', { p1_id: k.p, p2_id: k.q }); break;
      case 'par': push('parallel', { l1_id: k.c, l2_id: k.d }); break;
      case 'perp': push('perpendicular_ll', { l1_id: k.c, l2_id: k.d }); break;
      case 'conc': push('p2p_coincident', { p1_id: c.c, p2_id: d.c }); break;
      case 'tan': {      // at a shared endpoint, use the well-conditioned form: radius perpendicular to line / centres in line
        const t = c.type !== 'circle' && d.type !== 'circle' && tangentAt(s, c, d), [l, r, li, ri] = c.type === 'line' ? [c, d, k.c, k.d] : [d, c, k.d, k.c];
        if (t && l.type === 'line') push('perpendicular_pppp', { l1p1_id: r.c, l1p2_id: t, l2p1_id: l.a, l2p2_id: l.b });
        else if (t) push('point_on_line_ppp', { p_id: t, lp1_id: c.c, lp2_id: d.c });
        else if (l.type === 'line') push(r.type === 'circle' ? 'tangent_lc' : 'tangent_la', r.type === 'circle' ? { l_id: li, c_id: ri } : { l_id: li, a_id: ri });
        else { const a = c.type === 'arc', b = d.type === 'arc'; a && b ? push('tangent_aa', { a1_id: k.c, a2_id: k.d }) : !a && !b ? push('tangent_cc', { c1_id: k.c, c2_id: k.d }) : push('tangent_ca', { c_id: a ? k.d : k.c, a_id: a ? k.c : k.d }); }
        break; }
      case 'eq': if (c.type === 'line') push('equal_length', { l1_id: k.c, l2_id: k.d }); else { const a = c.type === 'arc', b = d.type === 'arc'; a && b ? push('equal_radius_aa', { a1_id: k.c, a2_id: k.d }) : !a && !b ? push('equal_radius_cc', { c1_id: k.c, c2_id: k.d }) : push('equal_radius_ca', { c1_id: a ? k.d : k.c, a2_id: a ? k.c : k.d }); } break;
      case 'on': c.type === 'line' ? push('point_on_line_pl', { p_id: k.p, l_id: k.c }) : c.type === 'circle' ? push('point_on_circle', { p_id: k.p, c_id: k.c }) : push('point_on_arc', { p_id: k.p, a_id: k.c }); break;
      case 'mid': push('point_on_line_pl', { p_id: k.p, l_id: k.c }); o.push({ id: id + '#', type: 'point_on_perp_bisector_pl', p_id: k.p, l_id: k.c }); break;
      case 'sym': push('p2p_symmetric_ppl', { p1_id: k.p, p2_id: k.q, l_id: k.c }); break;
      case 'len': push('p2p_distance', { p1_id: c.a, p2_id: c.b, distance: v }); break;
      case 'dist': push('p2p_distance', { p1_id: k.p, p2_id: k.q, distance: v }); break;
      case 'dx': case 'dy': { const a = k.type[1], m = P(s, k.q)[a] - P(s, k.p)[a], sg = k.sign ?? (m < 0 ? -1 : 1); push('difference', { param1: prop(k.p, a), param2: prop(k.q, a), difference: sg * v }); break; }
      case 'pl': push('p2l_distance', { p_id: k.p, l_id: k.c, distance: v }); break;
      case 'rad': c.type === 'circle' ? push('circle_radius', { c_id: k.c, radius: v }) : push('arc_radius', { a_id: k.c, radius: v }); break;
      case 'dia': c.type === 'circle' ? push('circle_diameter', { c_id: k.c, diameter: v }) : push('arc_diameter', { a_id: k.c, diameter: v }); break;
      case 'ang': { const u = [P(s, c.b).x - P(s, c.a).x, P(s, c.b).y - P(s, c.a).y], w = [P(s, d.b).x - P(s, d.a).x, P(s, d.b).y - P(s, d.a).y], sg = Math.sign(u[0] * w[1] - u[1] * w[0]) || 1; push('l2l_angle_ll', { l1_id: k.c, l2_id: k.d, angle: sg * v * Math.PI / 180 }); break; }
    }
  }
  if (drag) for (const [a, v] of [['x', drag.x], ['y', drag.y]]) o.push({ id: '~' + a, type: 'coordinate_' + a, p_id: drag.p, [a]: v, temporary: true });
  return o;
}
const known = new Map(), ROOM = 2.5e5;      // what the last groups came to. ROOM: the largest table the solver has memory for
function attempt(s, dims, drag) {
  const G = groups(s), all = { ok: true, conflict: [], redundant: [], dof: 2 * G.lone }, moved = []; if (drag && !G.out.some(g => g.points.has(drag.p)) && !G.fixed.has(drag.p)) moved.push([[drag.p, drag.x, drag.y]]);
  for (const g of G.out) { const r = one(s, g, dims, drag && g.points.has(drag.p) ? drag : null); all.ok &&= r.ok; all.vast ||= r.vast; all.dof += r.dof; all.conflict.push(...r.conflict); all.redundant.push(...r.redundant); if (r.moved?.length) moved.push(r.moved); }
  if (all.ok) { all.sketch = structuredClone(s); for (const l of moved) for (const [id, x, y] of l) if (y === undefined) all.sketch.curves[id].r = x; else Object.assign(all.sketch.points[id], { x, y }); } return all;
}
function one(s, g, dims, drag) {
  const round = [...g.curves].filter(c => s.curves[c].type !== 'line' && !s.curves[c].held), arcs = round.filter(c => s.curves[c].type === 'arc').length, free = 2 * [...g.points].filter(p => !g.fixed.has(p)).length + round.length + 2 * arcs, rules = 4 * arcs + g.cons.length; if (!g.cons.length && !arcs && !drag) return { ok: true, conflict: [], redundant: [], dof: free };
  const still = () => { const off = g.cons.filter(k => k in dims && Math.abs(measure(s, s.cons[k]) - dims[k]) > 1e-6 * Math.max(1, Math.abs(dims[k]))); return { ok: !off.length, vast: true, conflict: off, redundant: [], dof: Math.max(0, free - rules) }; }; if (free * rules > ROOM || !gcs) return still();
  const list = primitives(s, g, dims, drag), key = JSON.stringify(list); let r = !drag && known.get(key); if (r) known.delete(key); else try { r = run(s, list, new Set(g.cons)); } catch (e) { console.warn('Out of room for this group.', e.message); gcs = null; init(from); r = still(); } if (!drag) known.set(key, r); if (known.size > 600) known.delete(known.keys().next().value); return r;
}
function run(s, list, own) {
  gcs.clear_data(); gcs.push_primitives_and_params(list); const st = gcs.solve(), ok = st === 0 || st === 1;     // success or converged
  const base = i => i.replace(/#$/, ''), conflict = [...new Set(gcs.get_gcs_conflicting_constraints().map(base))].filter(i => own.has(i)), redundant = [...new Set(gcs.get_gcs_redundant_constraints().map(base))].filter(i => own.has(i)), dof = gcs.gcs.dof(); if (!ok || conflict.length) return { ok: false, conflict, redundant, dof };
  gcs.apply_solution(); const moved = [], same = (a, b) => Math.abs(a - b) <= 1e-13 * Math.abs(b);
  for (const q of gcs.sketch_index.get_primitives()) { if (q.type === 'point') { if (!Number.isFinite(q.x + q.y)) return { ok: false, conflict, redundant, dof }; const p = s.points[q.id]; if (!q.fixed && !(same(q.x, p.x) && same(q.y, p.y))) moved.push([q.id, q.x, q.y]); } else if (q.type === 'circle') { if (!(q.radius > 0)) return { ok: false, conflict, redundant, dof }; if (!same(q.radius, s.curves[q.id].r) && !s.curves[q.id].held) moved.push([q.id, q.radius]); } }
  return { ok: true, moved, conflict, redundant, dof };
}
// Solve all constraints. Large dimension changes are walked in steps so shapes don't flip.
export function solve(s, env, { drag } = {}) {
  const want = {}, err = {}; let big = 0;
  for (const [id, k] of Object.entries(s.cons)) if (k.type in DIMS) try { const v = value(k.expr, env); if (k.type !== 'ang' && !(v > 0) && !(v === 0 && ['dx', 'dy', 'pl'].includes(k.type))) throw new Error('Must be greater than zero.'); want[id] = v; const m = measure(s, k); big = Math.max(big, Math.abs(v - m) / Math.max(Math.abs(m), 1e-6)); } catch (e) { err[id] = e.message; want[id] = measure(s, k); }
  if (drag) { const r = attempt(s, want, drag); return { ...r, err }; }
  const s0 = structuredClone(s); for (const k of Object.values(s0.cons)) if (k.type === 'dx' || k.type === 'dy') k.sign ??= P(s0, k.q)[k.type[1]] < P(s0, k.p)[k.type[1]] ? -1 : 1;
  const n0 = big > .15 ? Math.min(24, Math.ceil(big / .15)) : 1;
  // a short edge next to a big change can land the wrong way round; then smaller steps are taken
  const turned = q => Object.entries(s0.curves).some(([id, c]) => { if (c.type !== 'line') return false; const d = z => [P(z, c.b).x - P(z, c.a).x, P(z, c.b).y - P(z, c.a).y], a = d(s0), b = d(q); return a[0] * b[0] + a[1] * b[1] < 0; }); let first = null;
  for (const n of [...(n0 > 1 ? [n0] : []), 1, 8, 24]) {
    let cur = s0, r; for (let i = 1; i <= n; i++) { const d = {}; for (const id in want) { const m = measure(s0, s0.cons[id]); d[id] = m + (want[id] - m) * i / n; } r = attempt(cur, d); if (!r.ok) break; cur = r.sketch; }
    if (r.ok) { for (const [id, k] of Object.entries(cur.cons)) delete k.sign; const o = { ...r, err }; if (!turned(cur)) return o; first ??= o; } else if (n === 1 && !first) return { ...r, err }; if (n >= 24) return first;
  }
}
// ---- regions -------------------------------------------------------------
const area = q => { let a = 0; for (let i = 0, j = q.length - 1; i < q.length; j = i++) a += q[j][0] * q[i][1] - q[i][0] * q[j][1]; return a / 2; };
export const inside = (q, x, y) => { let c = false; for (let i = 0, j = q.length - 1; i < q.length; j = i++) if (q[i][1] > y !== q[j][1] > y && x < (q[j][0] - q[i][0]) * (y - q[i][1]) / (q[j][1] - q[i][1]) + q[i][0]) c = !c; return c; };
export function faces(s) {
  const he = [], out = {}, loops = [];                       // half edges: every curve once in each direction
  for (const [id, c] of Object.entries(s.curves)) {
    if (c.construction) continue; const q = sample(s, c);
    if (c.type === 'circle') { loops.push({ q, edges: [[id, 1]], area: area(q) }); loops.push({ q: [...q].reverse(), edges: [[id, -1]], area: -area(q) }); continue; }
    for (const d of [1, -1]) {
      const pts = d > 0 ? q : [...q].reverse(), from = d > 0 ? c.a : c.b, to = d > 0 ? c.b : c.a, a = P(s, from); let dir, cv = 0;
      if (c.type === 'line') dir = Math.atan2(pts[1][1] - a.y, pts[1][0] - a.x); else { const o = P(s, c.c); dir = Math.atan2(a.y - o.y, a.x - o.x) + d * Math.PI / 2; dir = Math.atan2(Math.sin(dir), Math.cos(dir)); cv = d / radius(s, c); }
      const e = { id, d, pts, from, to, dir, cv }; he.push(e); (out[from] ??= []).push(e);
    }
  }
  for (let go = true; go;) { go = false; for (const n in out) if (out[n].length === 1) { const e = out[n][0], t = out[e.to]; out[n] = []; out[e.to] = t.filter(q => q.id !== e.id); he.forEach(q => { if (q.id === e.id) q.dead = true; }); go = true; } }     // ignore dangling ends
  for (const n in out) out[n].sort((a, b) => Math.abs(a.dir - b.dir) > 1e-7 ? a.dir - b.dir : a.cv - b.cv);
  for (const e of he) { if (e.used || e.dead) continue; const q = [], ed = []; let c = e; while (!c.used) { c.used = true; q.push(...c.pts.slice(0, -1)); ed.push([c.id, c.d]); const l = out[c.to], i = l.findIndex(o => o.id === c.id && o.d === -c.d); c = l[(i - 1 + l.length) % l.length]; } loops.push({ q, edges: ed, area: area(q) }); }
  const f = loops.filter(l => l.area > 1e-9).map(l => ({ outer: l, holes: [] })).sort((a, b) => a.outer.area - b.outer.area);
  for (const l of loops.filter(l => l.area < -1e-9)) { const own = new Set(l.edges.map(e => e[0])), [x, y] = l.q[0]; const h = f.find(g => g.outer.area > -l.area + 1e-9 && !g.outer.edges.some(e => own.has(e[0])) && inside(g.outer.q, x, y)); if (h) { h.holes.push(l); l.parent = h; } else l.parent = null; }
  const side = {}; f.forEach((g, i) => { for (const l of [g.outer, ...g.holes]) for (const [id, d] of l.edges) (side[id] ??= [-1, -1])[d > 0 ? 0 : 1] = i; });
  const inner = new Set(f.flatMap(g => g.holes.flatMap(h => h.edges.map(e => e[0])))); f.forEach(g => { g.curves = [...new Set([g.outer, ...g.holes].flatMap(l => l.edges.map(e => e[0])))]; g.area = g.outer.area + g.holes.reduce((a, l) => a + l.area, 0); g.nested = g.outer.edges.some(e => inner.has(e[0])); g.label = labelPoint(g); });
  return { faces: f, side };
}
function labelPoint(g) {      // a point well inside the region, for its name and for hit tests
  const xs = g.outer.q.map(p => p[0]), ys = g.outer.q.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), all = [g.outer.q, ...g.holes.map(h => h.q)]; let best = [-1, 0, 0];
  const d = (x, y) => { let m = 1e99; for (const q of all) for (let i = 0, j = q.length - 1; i < q.length; j = i++) { const [ax, ay] = q[j], [bx, by] = q[i], l = (bx - ax) ** 2 + (by - ay) ** 2 || 1, t = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / l)); m = Math.min(m, hyp(x - ax - t * (bx - ax), y - ay - t * (by - ay))); if (m <= best[0]) return m; } return m; };
  for (let i = 1; i < 24; i++) for (let j = 1; j < 24; j++) { const x = x0 + (x1 - x0) * i / 24, y = y0 + (y1 - y0) * j / 24; if (contains(g, x, y)) { const m = d(x, y); if (m > best[0]) best = [m, x, y]; } } return best.slice(1);
}
export function centroid(g) { let A = 0, X = 0, Y = 0; for (const l of [g.outer, ...g.holes]) { let a = 0, x = 0, y = 0; const q = l.q; for (let i = 0; i < q.length; i++) { const [x0, y0] = q[i], [x1, y1] = q[(i + 1) % q.length], c = x0 * y1 - x1 * y0; a += c / 2; x += (x0 + x1) * c / 6; y += (y0 + y1) * c / 6; } const s = (l === g.outer ? 1 : -1) * Math.sign(a); A += s * a; X += s * x; Y += s * y; } return [X / A, Y / A]; }
export const contains = (g, x, y) => inside(g.outer.q, x, y) && !g.holes.some(h => inside(h.q, x, y));
// ---- crossings -----------------------------------------------------------
export const piece = (s, c) => { const o = c.c && P(s, c.c); if (c.type === 'circle') return { c: [o.x, o.y], r: c.r }; const a = P(s, c.a), b = P(s, c.b); return { a: [a.x, a.y], b: [b.x, b.y], u: c.type === 'line' ? 0 : (([v, w]) => Math.tan((w - v) / 4))(arcAngles(s, c)) }; };      // as exact geometry
export function crossings(s) {
  const c = Object.entries(s.curves).filter(e => !e[1].construction).map(([id, c]) => ({ id, c, g: piece(s, c), l: curveLen(s, c) })), o = [], L = Math.max(1e-9, ...c.map(q => q.l));
  for (const [i, j] of [...pairs(c.map(q => q.g), 1e-9 * L)].sort((a, b) => a[0] - b[0] || a[1] - b[1])) {
    const A = c[i], B = c[j], on = over(s, A, B); if (on) { o.push({ a: A.id, b: B.id, ...on }); continue; } const least = Math.min(A.l, B.l), sh = endpoints(A.c).filter(p => endpoints(B.c).includes(p)).map(p => P(s, p)), tol = 1e-3 * least;
    for (const [x, y] of meet(A.g, B.g, 1e-7 * least)) if (!sh.some(k => hyp(k.x - x, k.y - y) < Math.max(tol, 1e-6) * 20) && !o.some(k => hyp(k.x - x, k.y - y) < tol)) o.push({ a: A.id, b: B.id, x, y });
  } return o;
}
// two edges on top of each other: the same edge twice, or lines that leave one corner in the same direction
function over(s, A, B) {
  const p = A.c, q = B.c; if (p.type !== q.type) return null; const twin = () => { const [x, y] = midOf(s, p); return { x, y, twin: true }; };
  if (p.type !== 'line') { const a = P(s, p.c), b = P(s, q.c); return hyp(a.x - b.x, a.y - b.y) < 1e-6 && (p.type === 'circle' ? Math.abs(p.r - q.r) < 1e-6 : p.a === q.a && p.b === q.b) ? twin() : null; }
  const e = [p.a, p.b].filter(k => k === q.a || k === q.b); if (e.length === 2) return twin(); if (!e.length) return null; const o = P(s, e[0]), [u, v] = [p, q].map(c => { const f = P(s, c.a === e[0] ? c.b : c.a); return { x: f.x - o.x, y: f.y - o.y, f }; }), lu = hyp(u.x, u.y), lv = hyp(v.x, v.y), n = lu < lv ? u : v; return u.x * v.x + u.y * v.y > 0 && Math.abs(u.x * v.y - u.y * v.x) / Math.max(lu, lv, 1e-12) < 1e-6 ? { x: n.f.x, y: n.f.y } : null;
}
// keep one of two equal edges. Whatever was said about the other one now holds for it; returns the sizes it took over
export function unite(s, keep, gone) {
  const moved = [], has = (...t) => Object.values(s.cons).some(q => t.includes(q.type) && q.c === keep); (s.merged ??= []).push([gone, keep, s.curves[gone].from]);
  for (const [k, q] of Object.entries(s.cons)) { if (q.c !== gone && q.d !== gone) continue; if (['h', 'v'].includes(q.type) ? has('h', 'v') : ['len', 'rad', 'dia'].includes(q.type) && has('len', 'rad', 'dia')) { delete s.cons[k]; continue; } for (const e of ['c', 'd']) if (q[e] === gone) q[e] = keep; if (q.type in DIMS) moved.push(k); if (q.c === q.d || Object.entries(s.cons).some(([i, o]) => i !== k && o.type === q.type && o.p === q.p && o.q === q.q && (o.c === q.c && o.d === q.d || o.c === q.d && o.d === q.c))) delete s.cons[k]; }
  delete s.curves[gone]; return moved.filter(k => s.cons[k]);
}
export function split(s, id, x, y, pid) {     // put a point on a curve and divide it there
  const c = s.curves[id]; pid ??= uid(s.points, 'p'); s.points[pid] ??= { x, y };
  if (c.type === 'circle') return pid; const n = uid(s.curves, 'c'), far = c.b; s.curves[n] = { ...c, a: pid, name: undefined, from: id }; c.b = pid;
  for (const [k, q] of Object.entries(s.cons)) if (c.type === 'line' && (q.c === id || q.d === id)) { if (q.type === 'len') s.cons[k] = { type: 'dist', p: c.a, q: far, expr: q.expr, ...(q.off !== undefined && { off: q.off }) }; else if (q.type === 'eq') delete s.cons[k]; }
  if (!c.held) s.cons[uid(s.cons, 'k')] = c.type === 'line' ? { type: 'par', c: id, d: n } : { type: 'eq', c: id, d: n }; return pid;
}
export function circleToArcs(s, id, p, q) { const c = s.curves[id], n = uid(s.curves, 'c'); const h = c.held && { held: true }; s.curves[id] = { type: 'arc', c: c.c, a: p, b: q, name: c.name, ...h }; s.curves[n] = { type: 'arc', c: c.c, a: q, b: p, from: id, ...h }; for (const k of Object.values(s.cons)) if (k.c === id && k.type === 'on') k.type = 'on'; return n; }
export function removeCurve(s, id) { const c = s.curves[id]; if (!c) return; delete s.curves[id]; for (const [k, q] of Object.entries(s.cons)) if (q.c === id || q.d === id) delete s.cons[k]; prune(s); }
// where two lines would meet if their corner weren't rounded: it stays for as long as something is measured from it
const sharp = (s, p) => { const K = Object.values(s.cons); return s.points[p].sharp && K.filter(k => k.own && k.p === p && s.curves[k.c]).length === 2 && K.some(k => !k.own && (k.p === p || k.q === p)); };
export function prune(s) { const used = new Set(['O', ...Object.keys(s.points).filter(p => s.points[p].keep || sharp(s, p))]); for (const c of Object.values(s.curves)) for (const p of [c.a, c.b, c.c]) if (p) used.add(p); for (const p in s.points) if (!used.has(p)) delete s.points[p]; for (const [k, q] of Object.entries(s.cons)) if ((q.p && !s.points[q.p]) || (q.q && !s.points[q.q]) || (q.c && !s.curves[q.c]) || (q.d && !s.curves[q.d])) delete s.cons[k]; }
export function mergePoints(s, keep, gone) { if (keep === gone) return; if (gone === 'O') [keep, gone] = [gone, keep]; (s.joined ??= {})[gone] = keep; if (keep === 'O' && s.points[gone].keep) s.points.O.keep = true; for (const c of Object.values(s.curves)) for (const k of ['a', 'b', 'c']) if (c[k] === gone) c[k] = keep; for (const [id, q] of Object.entries(s.cons)) { for (const k of ['p', 'q']) if (q[k] === gone) q[k] = keep; if (q.p && q.p === q.q) delete s.cons[id]; } delete s.points[gone]; for (const [id, c] of Object.entries(s.curves)) if (c.type === 'line' && c.a === c.b) removeCurve(s, id); }
// ---- places along a curve: position and direction at a fraction t of its length (start to end; anticlockwise if round)
export function along(s, c, t) { if (c.type === 'line') { const a = P(s, c.a), b = P(s, c.b), l = hyp(b.x - a.x, b.y - a.y) || 1; return [a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, (b.x - a.x) / l, (b.y - a.y) / l]; } const o = P(s, c.c), r = radius(s, c), [a, b] = c.type === 'circle' ? [0, Math.PI * 2] : arcAngles(s, c), q = a + (b - a) * t; return [o.x + r * Math.cos(q), o.y + r * Math.sin(q), -Math.sin(q), Math.cos(q)]; }
export function dist(s, c, x, y) { if (c.type === 'line') { const a = P(s, c.a), b = P(s, c.b), l = (b.x - a.x) ** 2 + (b.y - a.y) ** 2 || 1, t = Math.max(0, Math.min(1, ((x - a.x) * (b.x - a.x) + (y - a.y) * (b.y - a.y)) / l)); return hyp(x - a.x - t * (b.x - a.x), y - a.y - t * (b.y - a.y)); } const o = P(s, c.c), r = radius(s, c), d = Math.abs(hyp(x - o.x, y - o.y) - r); if (c.type === 'circle') return d; const [a, b] = arcAngles(s, c); let q = Math.atan2(y - o.y, x - o.x); while (q < a) q += Math.PI * 2; return q <= b ? d : Math.min(...[c.a, c.b].map(i => hyp(x - P(s, i).x, y - P(s, i).y))); }
// ---- the origin, and what is still free to move
export const tied = s => Object.values(s.curves).some(c => [c.a, c.b, c.c].includes('O')) || Object.values(s.cons).some(k => k.type === 'fix' || k.p === 'O' || k.q === 'O');
export function toOrigin(s, { p, c }) {     // put a point, a centre or a line on the origin. A drawing nothing holds yet moves over whole, so it keeps its shape
  const q = c && s.curves[c], id = p || (q.type !== 'line' && q.c); let to; if (id) to = P(s, id); else { const a = P(s, q.a), b = P(s, q.b), dx = b.x - a.x, dy = b.y - a.y, t = -(a.x * dx + a.y * dy) / (dx * dx + dy * dy); to = { x: a.x + t * dx, y: a.y + t * dy }; }
  if (!tied(s)) for (const [i, o] of Object.entries({ ...s.points })) if (i !== 'O') s.points[i] = { x: o.x - to.x, y: o.y - to.y }; if (id) mergePoints(s, 'O', id); else s.cons[uid(s.cons, 'k')] = { type: 'on', p: 'O', c };
}
export function freedom(s, env) {     // pull every point a little each way and see which ones follow
  const out = new Set(), want = {}; for (const [id, k] of Object.entries(s.cons)) if (k.type in DIMS) want[id] = measure(s, k); void env; const used = new Set([...Object.values(s.curves).flatMap(c => [c.a, c.b, c.c]).filter(Boolean), ...Object.keys(s.points).filter(p => s.points[p].keep)]); let L = 1; for (const q of Object.values(s.points)) L = Math.max(L, Math.abs(q.x), Math.abs(q.y));
  const G = groups(s), by = new Map(), T = performance.now(); for (const g of G.out) for (const p of g.points) by.set(p, g);
  for (const p of used) { if (G.fixed.has(p)) continue; const g = by.get(p); if (!g) { out.add(p); continue; } if (performance.now() - T > 300) return null; for (const [x, y] of [[1, .37], [-.41, 1]]) { const o = P(s, p), d = L * 2e-3, r = one(s, g, want, { p, x: o.x + x * d, y: o.y + y * d }), m = r.ok && r.moved?.find(q => q[0] === p); if (m && hyp(m[1] - o.x, m[2] - o.y) > d * .02) { out.add(p); break; } } } return out;
}
export function fillet(s, pid, r, expr) {     // replace a corner between two lines by a tangent arc with its own radius dimension
  const at = Object.entries(s.curves).filter(([, c]) => !c.construction && endpoints(c).includes(pid)); if (at.length !== 2 || at.some(([, c]) => c.type !== 'line')) return null;
  const o = P(s, pid), dir = at.map(([, c]) => { const q = P(s, c.a === pid ? c.b : c.a), l = hyp(q.x - o.x, q.y - o.y); return [(q.x - o.x) / l, (q.y - o.y) / l, l]; }), cos = dir[0][0] * dir[1][0] + dir[0][1] * dir[1][1], half = Math.acos(Math.max(-1, Math.min(1, cos))) / 2; if (half < .05 || half > Math.PI / 2 - .02) return null;
  const t = Math.min(r / Math.tan(half), .45 * Math.min(dir[0][2], dir[1][2])); r = t * Math.tan(half); const b = [dir[0][0] + dir[1][0], dir[0][1] + dir[1][1]], bl = hyp(...b), D = r / Math.sin(half);
  for (const [, c] of at) if (c.held) { delete c.held; delete c.run; for (const p of [c.a, c.b]) if (p !== 'O' && !Object.values(s.cons).some(k => k.type === 'fix' && k.p === p)) s.cons[uid(s.cons, 'k')] = { type: 'fix', p }; }      // the lines of a held corner stay where they were
  const np = (x, y) => { const id = uid(s.points, 'p'); s.points[id] = { x, y }; return id; }, ct = np(o.x + b[0] / bl * D, o.y + b[1] / bl * D), e = dir.map(d => np(o.x + d[0] * t, o.y + d[1] * t));
  at.forEach(([id, c], i) => { for (const k of ['a', 'b']) if (c[k] === pid) c[k] = e[i]; }); const cr = dir[0][0] * dir[1][1] - dir[0][1] * dir[1][0], id = uid(s.curves, 'c'); s.curves[id] = { type: 'arc', c: ct, a: cr > 0 ? e[1] : e[0], b: cr > 0 ? e[0] : e[1] };
  // the corner stays as a point where the two lines would meet, and dimensions keep measuring to it
  for (const q of Object.values(s.cons)) if (q.type === 'len') { const j = at.findIndex(([i]) => i === q.c); if (j >= 0) { const c = at[j][1], end = k => c[k] === e[j] ? pid : c[k]; q.p = end('a'); q.q = end('b'); q.type = 'dist'; delete q.c; } }
  if (Object.values(s.cons).some(q => q.p === pid || q.q === pid)) { if (pid !== 'O') s.points[pid].sharp = true; for (const [i] of at) s.cons[uid(s.cons, 'k')] = { type: 'on', p: pid, c: i, own: true }; }
  for (const [i] of at) s.cons[uid(s.cons, 'k')] = { type: 'tan', c: i, d: id }; s.cons[uid(s.cons, 'k')] = { type: 'rad', c: id, expr: expr ?? String(+r.toPrecision(3)) }; prune(s); return id;
}
