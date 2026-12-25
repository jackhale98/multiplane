// Reference points: the card, the marks on the drawing, moving them about, results and checks.
import { h, btn, seg, sec, pick } from './ui.js'; import * as S from './sketch.js'; import { bind } from './expr.js'; import { fmt, newton, fieldsOf, AIMED } from './catalog.js'; import { edgeNames, pointName } from './job.js'; import { TIES, WAYS, AXES, refName, wayOf, middle } from './ties.js';
const hyp = Math.hypot, TAU = Math.PI * 2, neat = v => String(+(+v).toFixed(4));

// ---- where it sits
export const middleOf = (a, b) => middle(a.prep.sketch || a.m.sketch, b.edges, b.points);
export function aimAt(a, id, x, y) { a.commit(() => { const b = a.m.bcs[id]; b.place = 'own'; b.x = neat(a.m.physics.mode === 'axi' ? 0 : x); b.y = neat(y); }); a.ui.render(); }
// a place given by a formula stays as it was typed
export const byRule = b => b.place === 'own' && ['x', 'y'].some(k => !Number.isFinite(+b[k]));

export function remoteCard(ui, id, b) {
  const a = ui.app, m = a.m, axi = m.physics.mode === 'axi', set = f => a.commit(() => f(m.bcs[id])), F = Object.fromEntries(fieldsOf(b, m.physics).map(q => [q[0], q])), tie = b.tie === 'stiff' ? 'stiff' : 'spread', own = b.place === 'own';
  const fld = (k, o = {}) => F[k] && ui.field(F[k][1], b[k] ?? '', v => set(q => { q[k] = v; }), { unit: F[k][2], k: 'bc' + k, opt: F[k][6], ph: F[k][6] ? '0' : '', ...o }), where = [...edgeNames(m, b.edges), ...b.points.map(p => pointName(m, p))], mid = !own && where.length ? middleOf(a, b) : null;
  const heavy = String(b.m || '') !== '' || String(b.J || '') !== '', used = m.physics.gravity || (m.time?.on ? m.time.mass : m.physics.freq);
  return h('div.card.remote', { style: '--c:var(--structure)' }, h('h3', {}, h('i.dot'), 'Reference point'), h('p.hint', {}, 'Stands for something you don\'t draw, such as a motor, a pin or a long arm. It can sit anywhere, on the part or in open space.'),
    ui.text('Name', b.name || '', v => set(q => { q.name = v; }), 'bcname'),
    h('div.edges', {}, h('span', {}, where.length ? `Tied to ${where.join(', ')}` : 'Not tied to anything yet'), h('small', {}, 'Select edges, corners or points on the drawing to add or remove them.')),
    seg(Object.entries(TIES).map(([k, [t]]) => [k, t]), tie, v => set(q => { q.tie = v; }), 'How it is tied'), h('p.hint', {}, TIES[tie][1]),
    h('h4', {}, 'Where it sits'), axi ? h('p.hint', {}, 'On the axis. In a round part only pushes along the axis count, so its height makes no difference.')
      : [seg([['mid', 'In the middle'], ['own', 'Somewhere else']], own ? 'own' : 'mid', v => set(q => { if (v === 'mid') { q.place = 'mid'; return; } const c = middleOf(a, q) || [0, 0]; q.place = 'own'; q.x = neat(c[0]); q.y = neat(c[1]); }), 'Where it sits'),
        own ? [byRule(b) ? [fld('x'), fld('y')] : h('div.two', {}, fld('x'), fld('y')), h('div.row', {}, btn('Pick on the drawing', () => { a.setTool('aim'); if (ui.small) ui.sheet('low'); ui.toast(`${a.view.touch ? 'Tap' : 'Click'} where the point sits.`); }, { c: 'small.quiet', i: 'aim' })), h('p.hint', {}, 'Or drag it on the drawing.')] : h('p.hint', {}, mid ? `At x ${fmt(mid[0], 4)}, y ${fmt(mid[1], 4)} mm, in the middle of what it is tied to. Drag it on the drawing to put it elsewhere.` : 'In the middle of what it is tied to.')],
    h('h4', {}, 'What acts on it'), fld('Fx'), fld('Fy'), fld('M'), F.M && h('p.hint', {}, 'A plus moment turns anticlockwise.'), ui.varies(id, b),
    h('h4', {}, 'What holds it'), AXES.filter(q => !axi || q[0] === 'y').map(([k, n, , set_, spr]) => [pick(n, wayOf(b, k), Object.entries(WAYS), v => set(q => { if (v === 'free') delete q['w' + k]; else q['w' + k] = v; const f = v === 'held' ? set_ : spr; if (v !== 'free' && String(q[f] ?? '') === '') q[f] = v === 'held' ? '0' : k === 't' ? '100' : '1000'; }), { k: 'bcw' + k }), fld(set_), fld(spr)]),
    ui.fold('refmass', heavy ? 'It has mass' : 'Give it mass', fld('m'), fld('J'), h('p.hint', {}, `${axi ? '' : 'Inertia is about the point itself, as CAD programs give it for the centre of mass. '}${used || !heavy ? 'Mass adds weight when Gravity is on, and slows down vibration and quick movement.' : 'It has no effect yet: switch on Gravity, natural frequencies, or movement over time with mass.'}`)),
    h('div.row', {}, btn('Measure here', () => ui.newProbe({ kind: 'ref', of: id }), { c: 'small.quiet', i: 'probe' })),
    h('div.row', {}, btn('Done', () => { a.editBC = null; a.clear(); ui.render(); }, { c: 'small' }), btn('Remove', () => { a.editBC = null; a.clear(); a.commit(() => { delete m.bcs[id]; for (const [k, p] of Object.entries(m.probes)) if (p.kind === 'ref' && p.of === id) delete m.probes[k]; }); }, { c: 'small.quiet', i: 'trash' })));
}
// in a few words, for lists and tags
export function sayRef(b, axi, num) {
  const n = refName(b), o = []; try { const F = axi ? Math.abs(num(b.Fy || '0')) : hyp(num(b.Fx || '0'), num(b.Fy || '0')), M = axi ? 0 : num(b.M || '0'); if (F) o.push(newton(F).join(' ')); if (M) o.push(`${fmt(Math.abs(M), 3)} N·m`); } catch { o.push('load varies'); }
  const w = AXES.filter(q => !axi || q[0] === 'y').map(([k]) => wayOf(b, k)), held = w.filter(v => v === 'held').length; if (held) o.push('held'); if (w.includes('spring')) o.push('on a spring'); if (String(b.m || '') !== '') try { o.push(`${fmt(num(b.m), 3)} kg`); } catch { o.push('mass'); } return o.length ? `${n}: ${o.join(', ')}` : n;
}

// ---- on the drawing
// The place of the point after the part has moved, from how the places it is tied to have moved. As the solver does it: the rigid movement that fits them best.
function carried(v, s, q, P0) {
  if (!v.def) return { at: P0, turn: 0 }; const L = []; for (const e of q.edges) { const c = s.curves[e]; if (!c) continue; const own = v.sides(e)[0], w = S.curveLen(s, c) / 12; for (let i = 0; i < 12; i++) { const p = S.along(s, c, (i + .5) / 12).slice(0, 2); L.push([w, p, v.moved(p, v.def, own)]); } }
  const each = L.length && q.points.length ? L.reduce((t, l) => t + l[0], 0) / q.points.length : 1; for (const p of q.points) L.push([each, p, v.moved(p, v.def)]); if (!L.length) return { at: P0, turn: 0 };
  let W = 0, c = [0, 0], d = [0, 0]; for (const [w, p, u] of L) { W += w; for (const k of [0, 1]) { c[k] += w * p[k]; d[k] += w * u[k]; } } c = c.map(t => t / W); d = d.map(t => t / W);
  let sn = 0, cs = 0; for (const [w, p, u] of L) { const [a, b, x, y] = [p[0] - c[0], p[1] - c[1], u[0] - d[0], u[1] - d[1]]; sn += w * (a * y - b * x); cs += w * (a * x + b * y); }
  const big = v.app.m.physics.largeDeflection, t = big ? Math.atan2(sn, cs) : sn / (cs || 1), r = [P0[0] - c[0], P0[1] - c[1]]; return { at: big ? [d[0] + r[0] * Math.cos(t) - r[1] * Math.sin(t), d[1] + r[0] * Math.sin(t) + r[1] * Math.cos(t)] : [d[0] + r[0] - t * r[1], d[1] + r[1] + t * r[0]], turn: t };
}
export function remoteMarks(v, s, P, job, on, R, now) {      // now: { t, share } of the moment shown
  const g = v.g, a = v.app, axi = job.mode === 'axi', full = R ? 26 : v.big ? 34 : 30, val = (f, t = now.t) => { try { const q = bind(f ?? 0, { x: 0, y: 0, T: job.Tref, t }); return Number.isFinite(q) ? q : 0; } catch { return 0; } }, two = (w, f, dash = []) => { for (const [k, c] of [[w + 3, 'paper'], [w, 'structure']]) { g.globalAlpha = c === 'paper' ? .7 : 1; g.strokeStyle = v.col(c); g.lineWidth = k; g.setLineDash(dash); g.beginPath(); f(); g.stroke(); } g.setLineDash([]); g.globalAlpha = 1; };
  v.refPos = []; const base = now; for (const q of job.refs) {
    now = R || !job.time ? base : { ...base, t: v.peak(job, q) }; const stiff = q.kind === 'stiff', col = v.col('structure'), { at } = carried(v, s, q, q.at), [x, y] = v.sc(...at); v.refPos.push([q.id, [x, y]]); const feet = [];
    for (const e of q.edges) { const c = s.curves[e]; if (!c) continue; const own = v.own; v.own = v.def ? v.sides(e)[0] : undefined; const L = S.curveLen(s, c) * v.v.s, n = c.type === 'line' ? 1 : 32, rim = Array.from({ length: n + 1 }, (_, i) => on(...S.along(s, c, i / n).slice(0, 2)));
      if (stiff) two(3, () => rim.forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)));
      const k = c.type === 'circle' ? 6 : stiff ? Math.max(3, Math.min(5, Math.round(L / 60))) : Math.max(1, Math.min(5, Math.round(L / 46))); for (let i = 0; i < k; i++) feet.push(on(...S.along(s, c, c.type === 'circle' ? i / k : stiff ? i / (k - 1) : (i + .5) / k).slice(0, 2))); v.own = own; v.lifts[e] = Math.max(v.lifts[e] || 0, 5); }
    for (const p of q.points) feet.push(on(...p)); const c = feet.length ? [0, 1].map(k => feet.reduce((t, f) => t + f[k], 0) / feet.length) : [x, y];
    two(1, () => { for (const f of feet) { const l = hyp(f[0] - x, f[1] - y); if (l < 10) continue; g.moveTo(x + (f[0] - x) / l * 8, y + (f[1] - y) / l * 8); g.lineTo(...f); } }, stiff ? [] : [4, 3.5]); g.fillStyle = col; for (const f of feet) if (hyp(f[0] - x, f[1] - y) > 10) { g.beginPath(); g.arc(...f, 2, 0, TAU); g.fill(); }
    // what holds it, on the side away from the part
    const far = [x - c[0], y - c[1]], sx = far[0] > 12 ? 1 : far[0] < -12 ? -1 : -1, sy = far[1] < -12 ? -1 : 1, H = q.hold, K = q.spring, set = k => H[k] !== undefined, there = f => f === 0 ? 0 : !Array.isArray(f) || !job.time ? val(f) * now.share : R ? val(f) : Array.from({ length: 41 }, (_, i) => val(f, i / 40 * job.time.end)).reduce((a, b) => Math.abs(b) > Math.abs(a) ? b : a);
    const earth = (dx, dy, r, wide = 8) => { const p = (i, j) => [x + dx * i - dy * j, y + dy * i + dx * j]; g.moveTo(...p(r, -wide)); g.lineTo(...p(r, wide)); for (let j = -wide + 2; j <= wide; j += 4) { g.moveTo(...p(r, j)); g.lineTo(...p(r + 4.5, j - 3.5)); } }, wedge = (dx, dy, roll) => { const p = (i, j) => [x + dx * i - dy * j, y + dy * i + dx * j]; g.fillStyle = v.col('paper'); g.strokeStyle = col; g.lineWidth = 1.5; g.beginPath(); g.moveTo(...p(8, 0)); g.lineTo(...p(19, -7)); g.lineTo(...p(19, 7)); g.closePath(); g.fill(); g.stroke(); g.beginPath(); if (roll) for (const j of [-4, 4]) { const [i, k] = p(22.5, j); g.moveTo(i + 2.6, k); g.arc(i, k, 2.6, 0, TAU); } else earth(dx, dy, 20, 9); g.stroke(); v.busy.push([x + dx * 16, y + dy * 16, 24, 26, q.id]); };
    const spring = (dx, dy) => { two(1.5, () => { const p = (i, j) => [x + dx * i - dy * j, y + dy * i + dx * j]; g.moveTo(...p(8, 0)); g.lineTo(...p(11, 0)); for (let i = 0; i < 6; i++) g.lineTo(...p(13 + i * 3, i % 2 ? -4.5 : 4.5)); g.lineTo(...p(30, 0)); g.lineTo(...p(33, 0)); earth(dx, dy, 33); }); v.busy.push([x + dx * 22, y + dy * 22, 34, 30, q.id]); };
    const slide = (dx, dy, u) => { const l = Math.sign(u) * (full + 4); v.arrow(x + dx * Math.sign(u) * 9, y + dy * Math.sign(u) * 9, x + dx * l, y + dy * l, col, { w: 1.75, open: true, head: 8 }); v.busy.push([x + dx * l / 2, y + dy * l / 2, Math.abs(dx * l) + 14, Math.abs(dy * l) + 14, q.id]); };
    const ux = set('x') ? there(H.x) : 0, uy = set('y') ? there(H.y) : 0; if (ux) slide(1, 0, ux); if (uy) slide(0, -1, uy); const hx = set('x') && !ux, hy = set('y') && !uy; if (hx && hy) wedge(0, sy); else if (hx) wedge(sx, 0, true); else if (hy) wedge(0, sy, true); if (K.x) spring(sx, 0); if (K.y) spring(0, sy);
    if (K.turn) two(1.5, () => { for (let i = 0; i <= 40; i++) { const t = i / 40 * TAU * 1.75, r = 9.5 + i / 40 * 8, p = [x + r * Math.cos(t), y - r * Math.sin(t)]; i ? g.lineTo(...p) : g.moveTo(...p); } });
    // what acts on it
    const Fx = axi ? 0 : val(q.Fx) * now.share, Fy = val(q.Fy) * now.share, F = hyp(Fx, Fy), top = job.time ? Math.max(F, ...Array.from({ length: 41 }, (_, i) => hyp(axi ? 0 : val(q.Fx, i / 40 * job.time.end), val(q.Fy, i / 40 * job.time.end)))) : hyp(val(q.Fx), val(q.Fy)), M = axi ? 0 : val(q.M) * now.share; let tip = null;
    if (F > .04 * top && F > 0) { const u = [Fx / F, -Fy / F], k = Math.max(12, full * 1.25 * F / top), taken = (d, k, s) => (set(d) || K[d]) && Math.abs(u[k]) > .5 ? -Math.sign(u[k] * s) : 0, side = taken('y', 1, sy) || taken('x', 0, sx), pull = side ? side > 0 : u[0] * far[0] + u[1] * far[1] > 4, w = pull ? [9, k + 9] : [-k - 9, -9]; v.arrow(x + u[0] * w[0], y + u[1] * w[0], x + u[0] * w[1], y + u[1] * w[1], col, { w: 2.2, head: 10 }); const f = pull ? 1 : -1; tip = [x + f * u[0] * (k + 9), y + f * u[1] * (k + 9), f * u[0], f * u[1]]; v.busy.push([(x + tip[0]) / 2, (y + tip[1]) / 2, Math.abs(tip[0] - x) + 14, Math.abs(tip[1] - y) + 14, q.id]); }
    if (M) { const w = Math.sign(M), r = 15, A = Array.from({ length: 26 }, (_, i) => { const t = -.6 + i / 25 * 4.3, z = w > 0 ? t : Math.PI - t; return [x + r * Math.cos(z), y - r * Math.sin(z)]; }); two(1.75, () => A.slice(0, -2).forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p))); v.arrow(...A.at(-4), ...A.at(-1), col, { w: 1.75, head: 9 }); }
    // the point itself: a ring with a cross. With mass, two of its quarters are filled, as for a centre of mass. A square round it: it can't turn
    const box = set('turn'), r = 6.5; g.fillStyle = v.col('paper'); g.strokeStyle = col; g.lineWidth = 1.75; if (box) { g.beginPath(); g.rect(x - 9.5, y - 9.5, 19, 19); g.fill(); g.stroke(); } g.beginPath(); g.arc(x, y, r, 0, TAU); g.fillStyle = v.col(a.editBC === q.id && !R ? 'mark' : 'paper'); g.fill(); g.stroke();
    if (q.mass || q.inertia) { g.fillStyle = col; for (const t of [0, Math.PI]) { g.beginPath(); g.moveTo(x, y); g.arc(x, y, r, t, t + Math.PI / 2); g.closePath(); g.fill(); } } g.lineWidth = 1.25; g.beginPath(); g.moveTo(x - r, y); g.lineTo(x + r, y); g.moveTo(x, y - r); g.lineTo(x, y + r); g.stroke();
    v.busy.push([x, y, 36, 36, q.id]); const l = hyp(...far), n = l > 14 && !(hx && hy && sy > 0 && far[1] / l > .5) ? far.map(t => t / l) : [0, -1]; v.tips[q.id] = { at: tip || [x + n[0] * 14, y + n[1] * (M ? 20 : 12), ...n] };
  }
}

// ---- results
export const pointsNow = (a, meta = a.result?.meta) => { const C = meta?.clock, o = (C && a.shown ? C.balances?.[a.shown.near] : meta?.balance)?.refs || {}; return Object.entries(o); };
export function remoteResults(ui, stamp) {
  const a = ui.app, m = a.m, L = pointsNow(a).filter(([id]) => m.bcs[id]); if (!L.length) return []; const i = Math.min(a.opts.aimed ?? 0, L.length - 1), [id, q] = L[i], axi = m.physics.mode === 'axi', b = m.bcs[id], row = (n, v, u) => h('tr', {}, h('td', {}, n), h('td', {}, fmt(v)), h('td', {}, u)), hold = q.held.map((v, k) => v + q.spring[k]), size = Math.max(...L.flatMap(([, p]) => [p.load, p.held, p.spring].flatMap(t => t.slice(0, 2).map(Math.abs))), 1e-12), lever = Math.max(1e-3 * hyp(q.at[0] - q.about[0], q.at[1] - q.about[1]), .01 * a.view.size / 1e3), nil = (v, s) => Math.abs(v) < 1e-7 * s ? 0 : v, far = Math.max(hyp(q.move[0], q.move[1]), Math.abs(q.move[2]) * lever * 1e3);
  const on = AXES.map(([k]) => wayOf(b, k) !== 'free'); return [sec((L.length > 1 ? 'Reference points' : 'Reference point') + stamp, L.length > 1 ? pick('Show', String(i), L.map(([k], j) => [String(j), refName(m.bcs[k])]), v => { a.opts.aimed = +v; ui.render(); }, { k: 'aimed' }) : h('p.hint', {}, `${refName(b)}.`), h('table.bal', {},
    !axi && row('Moves sideways', nil(q.move[0], far), 'mm'), row('Moves up', nil(q.move[1], far), 'mm'), !axi && row('Turns', nil(q.move[2], far / lever / 1e3) * 180 / Math.PI, '°'),
    on[0] && !axi && row('Held sideways with', nil(hold[0], size), 'N'), on[1] && row('Held up with', nil(hold[1], size), 'N'), on[2] && !axi && row('Held against turning with', nil(hold[2], size * lever), 'N·m')))];
}
export function remoteAfter(app, add) {
  const m = app.m; if (m.physics.largeDeflection || m.physics.mode === 'axi') return; for (const [id, q] of pointsNow(app)) if (m.bcs[id] && Math.abs(q.move[2]) > .1) { add({ level: 'warn', title: `${refName(m.bcs[id])} turns by ${fmt(Math.abs(q.move[2]) * 180 / Math.PI, 3)}°`, text: 'The simple theory leaves out that its arm swings round as it turns. Large movement counts that.', at: q.at, fix: ['Use large movement', () => app.commit(() => { m.physics.largeDeflection = true; }, true)] }); break; }
}
export const pointLoads = job => (job?.refs || []).flatMap(q => q.points.map(at => ({ at, held: !!Object.keys(q.hold).length })));      // single points it is tied to: stress there has no true value
export const newMeasure = (m, id, qty = null) => { const b = m.bcs[id], held = AXES.some(([k]) => wayOf(b, k) !== 'free'), k = qty || (m.physics.mode === 'axi' ? wayOf(b, 'y') !== 'free' ? 'rFy' : 'ruy' : held ? wayOf(b, 'y') !== 'free' ? 'rFy' : wayOf(b, 'x') !== 'free' ? 'rFx' : 'rM' : 'ruy'); return { kind: 'ref', of: id, qty: k, agg: 'max', name: `${AIMED[k][0]}, ${refName(b)}` }; };
export const measures = m => Object.entries(AIMED).filter(([k]) => m.physics.mode !== 'axi' || k === 'ruy' || k === 'rFy');
