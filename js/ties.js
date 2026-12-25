// Reference points: from what the user set to what the solver gets, and which ties can't work together. Nothing here touches the page.
import * as S from './sketch.js'; import { curveName, pointName } from './job.js';
export const TIES = { spread: ['Spread', 'Shares the load over what it is tied to. The edge can still bend, stretch and grow with warmth.'], stiff: ['Stiff', 'What it is tied to moves as one rigid piece, as if welded to a thick block. It can\'t bend, stretch or grow with warmth.'] };
export const WAYS = { free: 'Free', held: 'Held or moved', spring: 'On a spring' };
export const AXES = [['x', 'Sideways', 'Fx', 'hx', 'kx'], ['y', 'Up and down', 'Fy', 'hy', 'ky'], ['t', 'Turning', 'M', 'ht', 'kt']];      // direction, name, load, set movement, spring
export const refsOf = m => Object.entries(m.bcs).filter(([, b]) => b.kind === 'ref');
export const refName = b => b?.name || 'Reference point';
export const wayOf = (b, k) => WAYS[b['w' + k]] ? b['w' + k] : 'free';
// the numbers that count now: a round part only has its axis, and a direction is free, held or on a spring
export const counts = (b, k, axi) => { if (axi && ['x', 'Fx', 'M', 'J', 'hx', 'ht', 'kx', 'kt'].includes(k)) return false; const [, h, d] = /^([hk])([xyt])$/.exec(k) || []; return !h || wayOf(b, d) === (h === 'h' ? 'held' : 'spring'); };
export const nextName = m => { const have = new Set(refsOf(m).map(([, b]) => b.name)); for (let i = 0; ; i++) { const n = 'Point ' + (i < 26 ? String.fromCharCode(65 + i) : i + 1); if (!have.has(n)) return n; } };

// ---- where it starts: in the middle of what it is tied to
export function middle(s, edges, points) {
  let A = 0, X = 0, Y = 0; for (const e of edges) { const c = s.curves[e]; if (!c) continue; const L = S.curveLen(s, c), n = 48; for (let i = 0; i < n; i++) { const [x, y] = S.along(s, c, (i + .5) / n); A += L / n; X += x * L / n; Y += y * L / n; } }
  const P = points.map(p => s.points[p]).filter(Boolean), w = A && P.length ? A / P.length : 1; for (const p of P) { A += w; X += w * p.x; Y += w * p.y; } return A ? [X / A, Y / A] : null;
}

// ---- one point as the solver takes it. c: { fields, num, get, vary, varies, add, at, label, sk, axi }
const NEST = { hx: ['hold', 'x'], hy: ['hold', 'y'], ht: ['hold', 'turn'], kx: ['spring', 'x'], ky: ['spring', 'y'], kt: ['spring', 'turn'] }, low = s => s[0].toLowerCase() + s.slice(1);
export function refJob(id, b, edges, points, c) {
  const { add, at, label } = c, o = { id, name: label, kind: b.tie === 'stiff' ? 'stiff' : 'spread', edges, points: points.map(p => [c.sk.points[p].x, c.sk.points[p].y]), at: [0, 0], Fx: 0, Fy: 0, M: 0, hold: {}, spring: {}, mass: 0, inertia: 0 };
  for (const [k, lab, , sc] of c.fields) {
    const what = `${label}, ${low(lab)}`, none = String(b[k] ?? '').trim() === '';
    if (k === 'x' || k === 'y') { const v = none ? undefined : c.num(b[k], what, at); if (v === undefined && none) add(`${label}: its place isn't set.`, at); o.at[k === 'x' ? 0 : 1] = v ?? 0; }
    else if (k === 'm' || k === 'J' || NEST[k]?.[0] === 'spring') { const v = none ? 0 : c.num(b[k], what, at, 0) * sc; if (NEST[k] ? !(v > 0) : v < 0) add(`${label}: ${low(lab)} ${NEST[k] ? 'must be more than zero' : 'can\'t be below zero'}.`, at); if (NEST[k]) o.spring[NEST[k][1]] = v; else o[k === 'm' ? 'mass' : 'inertia'] = v; }
    else { let v = none ? 0 : c.get(b[k], sc, what, at); if (c.varies.includes(k)) v = c.vary(v); if (NEST[k]) o.hold[NEST[k][1]] = v; else o[k] = v; }
  } return o;
}

// ---- ties that can't work together. Each is found before solving, with the place it happens
const ends = (s, e) => s.curves[e] ? S.endpoints(s.curves[e]) : [], P = (s, p) => [s.points[p].x, s.points[p].y];
function meet(s, a, b) {      // a, b: { edges, points } by name. Where they have something in common: an edge, a corner, or a point that lies on an edge
  const e = a.edges.find(e => b.edges.includes(e)); if (e) return { edge: e, edges: a.edges.filter(q => b.edges.includes(q)), say: curveName({ sketch: s }, e) };
  const pa = new Set([...a.points, ...a.edges.flatMap(e => ends(s, e))]), pb = new Set([...b.points, ...b.edges.flatMap(e => ends(s, e))]), p = [...pa].find(p => pb.has(p)); if (p) return { p, at: P(s, p), say: pointName({ sketch: s }, p) };
  for (const [u, v] of [[a, b], [b, a]]) for (const p of u.points) for (const e of v.edges) { const [x, y] = P(s, p); if (S.dist(s, s.curves[e], x, y) < 1e-6 * (1 + S.curveLen(s, s.curves[e]))) return { p, at: [x, y], say: pointName({ sketch: s }, p) }; } return null;
}
const still = v => v === 0;
export function clashes(refs, m, s, job, axi, add) {      // refs: [{ id, edges, points (names), job }], job: { bcs, contacts, glued }
  const stiff = refs.filter(r => r.job.kind === 'stiff'), name = r => r.job.name, spot = q => q.edge ? { edges: q.edges } : { at: q.at };
  for (const r of refs) {
    if (!axi && !r.edges.length && r.points.length === 1) add(`${name(r)} is tied to a single point, and that can't pass on a turn.`, { bc: r.id, at: P(s, r.points[0]), text: 'Tie it to at least two points, or to an edge. To push on one point only, use a Force there.' });
    const e = r.edges.find(e => job.glued.has(e)); if (e) add(`${curveName(m, e)} is in contact, so nothing can be tied to it.`, { bc: r.id, edges: [e], text: `Tie ${name(r)} to another edge of the part it should move.` });
  }
  stiff.forEach((a, i) => stiff.slice(i + 1).forEach(b => { const q = meet(s, a, b); if (q) add(`${name(a)} and ${name(b)} are both tied stiffly to ${q.say}.`, { bc: b.id, ...spot(q), text: 'It can\'t follow both. Make one of them a spread tie, or tie everything to one point.', loosen: b.id }); }));
  for (const r of stiff) for (const b of job.bcs) {
    if (!['fixed', 'roller', 'displacement'].includes(b.kind)) continue; const o = m.bcs[b.id], q = o && meet(s, r, { edges: b.edges, points: (o.points || []).filter(p => s.points[p]) }); if (!q) continue;
    const h = r.job.hold, line = b.edges[0] && s.curves[b.edges[0]], flat = line?.type === 'line' && (k => Math.abs(k[0]) < 1e-9 * Math.abs(k[1]) ? 'x' : Math.abs(k[1]) < 1e-9 * Math.abs(k[0]) ? 'y' : null)(['x', 'y'].map(k => S.P(s, line.b)[k] - S.P(s, line.a)[k]));
    const dirs = b.kind === 'fixed' ? ['x', 'y'] : b.kind === 'roller' ? flat && b.edges.length === 1 ? [flat] : ['x', 'y'] : ['x', 'y'].filter(k => b['u' + k] !== null && b['u' + k] !== undefined); if (!dirs.length || axi && !dirs.includes('y')) continue;
    if (dirs.filter(k => !axi || k === 'y').every(k => still(h[k]) && (b.kind !== 'displacement' || still(b['u' + k]))) && (axi || still(h.turn))) continue;      // both say the same: it stays put
    const how = b.kind === 'displacement' ? null : axi ? 'up and down' : dirs.length > 1 ? 'in every direction' : `${dirs[0] === 'x' ? 'sideways' : 'up and down'} and against turning`;
    add(`${name(r)} is tied stiffly to ${q.say}, which a support already holds.`, { bc: r.id, ...spot(q), text: `Both can't have their way. ${how ? `Hold ${name(r)} ${how} instead, or make` : 'Make'} it a spread tie.`, loosen: r.id });
  }
  // spread points that hold the same edges twice over, or edges that can't move anyway
  const key = r => [...r.edges].sort().join() + '|' + [...r.points].sort().join(), rows = r => { const h = r.job.hold, [x, y] = r.job.at; return axi ? h.y === undefined ? [] : [[0, 1, 0]] : [h.x !== undefined && [1, 0, -y], h.y !== undefined && [0, 1, x], h.turn !== undefined && [0, 0, 1]].filter(Boolean); }, sets = {};
  for (const r of refs) if (r.job.kind === 'spread' && rows(r).length) { (sets[key(r)] ??= []).push(r); const all = [...r.edges, ...r.points], firm = job.bcs.filter(b => b.kind === 'fixed'), shut = e => firm.some(b => b.edges.includes(e) || (m.bcs[b.id]?.points || []).includes(e)); if (all.length && all.every(shut)) add(`${name(r)} holds what a support already holds.`, { bc: r.id, edges: r.edges, text: 'One of the two is enough. Take the support off, or set the point free.' }); }
  for (const L of Object.values(sets)) { const A = []; for (const r of L) for (let v of rows(r)) { const big = Math.max(1, ...v.map(Math.abs)); for (const [q, i] of A) v = v.map((w, k) => w - q[k] * v[i] / q[i]); const i = v.reduce((a, w, k) => Math.abs(w) > Math.abs(v[a]) ? k : a, 0); if (Math.abs(v[i]) < 1e-9 * big) { add(`${name(L[0])} and ${name(r)} hold the same thing twice.`, { bc: r.id, edges: r.edges, text: 'They are tied to the same edges and hold them in the same direction. Set one of them free there.' }); break; } A.push([v, i]); } }
}
