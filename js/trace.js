// Exact geometry of straight and round pieces, and curves of any other kind followed by arcs.
// A piece runs from a to b with a bulge u = tan(sweep / 4): 0 is straight, positive turns left. A ring is {c, r}.
const TAU = Math.PI * 2, hyp = Math.hypot, atan = Math.atan2;
export const gapOf = (p, q) => hyp(p[0] - q[0], p[1] - q[1]);
export function round(p) {      // centre, radius, starting angle and signed sweep
  if (p.c) return { c: p.c, r: p.r, t: 0, s: TAU }; const dx = p.b[0] - p.a[0], dy = p.b[1] - p.a[1], k = (1 - p.u * p.u) / (4 * p.u), c = [(p.a[0] + p.b[0]) / 2 - dy * k, (p.a[1] + p.b[1]) / 2 + dx * k];
  return { c, r: gapOf(p.a, c), t: atan(p.a[1] - c[1], p.a[0] - c[0]), s: 4 * Math.atan(p.u) };
}
export const at = (p, f) => { if (!p.c && !p.u) return [p.a[0] + (p.b[0] - p.a[0]) * f, p.a[1] + (p.b[1] - p.a[1]) * f]; const o = round(p), w = o.t + o.s * f; return [o.c[0] + o.r * Math.cos(w), o.c[1] + o.r * Math.sin(w)]; };
export const heading = (p, end) => { if (!p.u) return atan(p.b[1] - p.a[1], p.b[0] - p.a[0]); return atan(p.b[1] - p.a[1], p.b[0] - p.a[0]) + (end ? 1 : -1) * 2 * Math.atan(p.u); };      // direction at its start or end
export const long = p => { if (!p.c && !p.u) return gapOf(p.a, p.b); const o = round(p); return o.r * Math.abs(o.s); };
export const turn = a => { a = (a + Math.PI) % TAU; return (a < 0 ? a + TAU : a) - Math.PI; };      // an angle as the shorter way round
export function box(p) {
  if (p.c) return [p.c[0] - p.r, p.c[1] - p.r, p.c[0] + p.r, p.c[1] + p.r]; const b = [Math.min(p.a[0], p.b[0]), Math.min(p.a[1], p.b[1]), Math.max(p.a[0], p.b[0]), Math.max(p.a[1], p.b[1])]; if (!p.u) return b;
  const o = round(p); for (let i = 0; i < 4; i++) { const w = i * Math.PI / 2; let d = (w - o.t) * Math.sign(o.s) % TAU; if (d < 0) d += TAU; if (d < Math.abs(o.s)) { const x = o.c[0] + o.r * [1, 0, -1, 0][i], y = o.c[1] + o.r * [0, 1, 0, -1][i]; b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y); } } return b;
}
// where along the piece a direction from its centre lies: 0 at the start, 1 at the end, outside that beyond it (the nearer side)
const along = (o, w) => { let d = (w - o.t) * Math.sign(o.s) % TAU; if (d < 0) d += TAU; const s = Math.abs(o.s); return d > s && d - s > TAU - d ? (d - TAU) / s : d / s; };
export function nearest(p, q) {      // [distance, fraction along] from a point to a piece
  if (!p.c && !p.u) { const dx = p.b[0] - p.a[0], dy = p.b[1] - p.a[1], l = dx * dx + dy * dy || 1, f = Math.max(0, Math.min(1, ((q[0] - p.a[0]) * dx + (q[1] - p.a[1]) * dy) / l)); return [hyp(q[0] - p.a[0] - f * dx, q[1] - p.a[1] - f * dy), f]; }
  const o = round(p), f = along(o, atan(q[1] - o.c[1], q[0] - o.c[0])); return f >= 0 && f <= 1 ? [Math.abs(gapOf(q, o.c) - o.r), f] : f < 0 ? [gapOf(q, p.a), 0] : [gapOf(q, p.b), 1];
}
// where two pieces meet: [x, y, fraction along p, fraction along q]. Touching without crossing counts once. e is how close is close enough
export function meet(p, q, e = 0) {
  const A = !p.c && !p.u, B = !q.c && !q.u, out = [], put = (x, y, f, g, lp, lq) => { if ((p.c || f * lp >= -e && (f - 1) * lp <= e) && (q.c || g * lq >= -e && (g - 1) * lq <= e)) out.push([x, y, Math.max(0, Math.min(1, f)), Math.max(0, Math.min(1, g))]); };
  if (A && B) { const r = [p.b[0] - p.a[0], p.b[1] - p.a[1]], t = [q.b[0] - q.a[0], q.b[1] - q.a[1]], d = r[0] * t[1] - r[1] * t[0], lp = hyp(...r), lq = hyp(...t); if (Math.abs(d) < 1e-10 * lp * lq) return out; const ux = q.a[0] - p.a[0], uy = q.a[1] - p.a[1], f = (ux * t[1] - uy * t[0]) / d, g = (ux * r[1] - uy * r[0]) / d; put(p.a[0] + f * r[0], p.a[1] + f * r[1], f, g, lp, lq); return out; }
  if (A || B) { const l = A ? p : q, o = round(A ? q : p), dx = l.b[0] - l.a[0], dy = l.b[1] - l.a[1], L = hyp(dx, dy) || 1e-300, m = ((o.c[0] - l.a[0]) * dx + (o.c[1] - l.a[1]) * dy) / L, h = ((o.c[0] - l.a[0]) * dy - (o.c[1] - l.a[1]) * dx) / L, k = o.r * o.r - h * h, lo = o.r * Math.abs(o.s);
    if (Math.abs(h) > o.r + e) return out; const w = Math.abs(Math.abs(h) - o.r) <= e ? [0] : [-Math.sqrt(Math.max(0, k)), Math.sqrt(Math.max(0, k))]; for (const z of w) { const x = l.a[0] + (m + z) * dx / L, y = l.a[1] + (m + z) * dy / L, f = (m + z) / L, g = along(o, atan(y - o.c[1], x - o.c[0])); A ? put(x, y, f, g, L, lo) : put(x, y, g, f, lo, L); } return out; }
  const a = round(p), b = round(q), D = gapOf(a.c, b.c); if (D < 1e-12 + 1e-12 * a.r || D > a.r + b.r + e || D < Math.abs(a.r - b.r) - e) return out; const m = (D * D + a.r * a.r - b.r * b.r) / (2 * D), k = a.r * a.r - m * m, touch = Math.abs(D - a.r - b.r) <= e || Math.abs(D - Math.abs(a.r - b.r)) <= e, ux = (b.c[0] - a.c[0]) / D, uy = (b.c[1] - a.c[1]) / D;
  for (const z of touch ? [0] : [-Math.sqrt(Math.max(0, k)), Math.sqrt(Math.max(0, k))]) { const x = a.c[0] + m * ux - z * uy, y = a.c[1] + m * uy + z * ux; put(x, y, along(a, atan(y - a.c[1], x - a.c[0])), along(b, atan(y - b.c[1], x - b.c[0])), a.r * Math.abs(a.s), b.r * Math.abs(b.s)); } return out;
}
export function* pairs(list, e = 0) {      // pieces whose boxes come near each other
  const q = list.map((p, i) => [i, box(p)]).sort((a, b) => a[1][0] - b[1][0]); for (let i = 0; i < q.length; i++) { const [a, A] = q[i]; for (let j = i + 1; j < q.length; j++) { const [b, B] = q[j]; if (B[0] > A[2] + e) break; if (B[1] <= A[3] + e && B[3] >= A[1] - e) yield a < b ? [a, b] : [b, a]; } }
}
