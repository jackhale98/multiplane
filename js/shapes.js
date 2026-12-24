// Natural frequencies and buckling: what each shape is called, what a real part is likely to carry, and the whole beam in 3D.
import { fmt, ENDS } from './catalog.js';
const near = (a, b) => Math.abs(((a - b) % 180 + 270) % 180 - 90) < 8;
const way = d => d === null || d === undefined ? '' : near(d, 0) ? ' sideways' : near(d, 90) ? ' up and down' : ` at ${fmt(d, 2)}°`;
export const SETS = { buckling: 'b', frequencies: 'f' };
export const find = (modes, k) => { const set = Object.keys(SETS).find(s => SETS[s] === k?.[0]), i = +k?.slice(1), q = modes?.[set]?.[i]; return q ? { set, i, q, k } : null; };
export function name(modes, { q, i }) {
  if (!q.kind) return `Shape ${i + 1}`; if (q.kind === 'ripple') return modes.wall < .2 * Math.sqrt(modes.section.area * 1e6) ? 'Walls ripple' : 'Section changes shape'; return { bend: `Bends${way(q.lean)}`, twist: 'Twists', bendtwist: `Bends${way(q.lean)} and twists`, stretch: 'Stretches lengthways' }[q.kind];
}
export function note(modes, one) {
  const { q, set, i } = one;
  if (q.kind) { if (modes.ends === 'pp' || q.kind === 'ripple') return `${q.n} half wave${q.n > 1 ? 's' : ''} along the beam`; const t = name(modes, one), n = modes[set].slice(0, i + 1).filter((p, j) => name(modes, { q: p, i: j }) === t).length; return `${['Simplest', 'Second', 'Third', 'Fourth', 'Fifth', 'Sixth'][n - 1] || `${n}th`} shape of this kind`; }
  if (set === 'buckling' || !q.share || modes.floating) return ''; const L = q.share.map(v => v * 100), top = Math.max(...L); return top < 1 ? 'Shaking the supports hardly sets it off' : `Shaking the supports ${['sideways', 'up and down', 'out of the page'][L.indexOf(top)]} moves ${fmt(top, 2)}% of the mass this way`;
}
export const kilo = v => Math.abs(v) >= 1e6 ? [v / 1e6, 'MN'] : Math.abs(v) >= 1e3 ? [v / 1e3, 'kN'] : [v, 'N'];
export const amount = (modes, { q, set }) => set === 'frequencies' ? [q.value, 'Hz'] : modes.push ? kilo(q.value * modes.push) : [q.value, '× the loads'];
// A real beam is never perfectly straight, so it gives way before the perfect load and before it yields all through. Eurocode 3
// allows for that with a slenderness and a curve fitted to tests; curve c, for a bow that is neither small nor extreme.
export function limits(modes) {
  if (!modes?.push || !(modes.push > 0) || !modes.buckling?.length) return null; const N = q => q.value * modes.push, first = modes.buckling[0], ripple = modes.buckling.find(q => q.kind === 'ripple'), whole = modes.buckling.find(q => q.kind !== 'ripple'), Ny = modes.section.squash; let carry = null;
  if (Ny) { const s = whole ? Math.sqrt(Ny / N(whole)) : 0, f = .5 * (1 + .49 * (s - .2) + s * s); carry = s <= .2 ? Ny : Ny / (f + Math.sqrt(f * f - s * s)); if (ripple) carry = Math.min(carry, N(ripple)); }
  return { perfect: N(first), first: first.kind, squash: Ny, carry, sure: !!(whole || ripple), push: modes.unloaded ? 0 : modes.push };
}

// ---- the whole beam, drawn like an axonometric on the board: paper-coloured faces, ink edges, and the highlighter where it moves most
const VS = `#version 300 es
in vec3 p; in vec3 d; uniform mat3 M; uniform vec2 C; uniform vec3 T; uniform vec2 S; uniform float A,L,R,B; out vec3 v; out float m;
void main(){ v=M*(vec3(p.xy-C,(p.z-.5)*L)+d*A); gl_Position=vec4((v.xy*T.x+T.yz)/S*2.-1.,-v.z/R-B,1); m=max(length(d.xy),abs(d.z)*.2)*step(1e-9,A); }`;
const FACE = `#version 300 es
precision highp float; in vec3 v; in float m; uniform vec4 K,H; out vec4 o;
void main(){ vec3 n=normalize(cross(dFdx(v),dFdy(v))); n*=n.z<0.?-1.:1.; float s=.8+.2*max(0.,dot(n,normalize(vec3(-.45,.75,.55)))); o=vec4(mix(K.rgb,H.rgb,clamp(m,0.,1.)*.96)*s,1); }`;
const LINE = `#version 300 es
precision highp float; in vec3 v; in float m; uniform vec4 K,H; out vec4 o; void main(){ o=vec4(K.rgb*K.a,K.a); }`;
export class Solid {
  constructor(canvas) {
    const g = this.g = canvas.getContext('webgl2'); this.c = canvas; if (!g) return; const sh = (t, s) => { const o = g.createShader(t); g.shaderSource(o, s); g.compileShader(o); if (!g.getShaderParameter(o, g.COMPILE_STATUS)) throw new Error(g.getShaderInfoLog(o)); return o; };
    const make = f => { const p = g.createProgram(); g.attachShader(p, sh(g.VERTEX_SHADER, VS)); g.attachShader(p, sh(g.FRAGMENT_SHADER, f)); g.bindAttribLocation(p, 0, 'p'); g.bindAttribLocation(p, 1, 'd'); g.linkProgram(p); return { p, u: Object.fromEntries(['M', 'C', 'T', 'S', 'A', 'L', 'R', 'B', 'K', 'H'].map(k => [k, g.getUniformLocation(p, k)])) }; };
    this.face = make(FACE); this.line = make(LINE);
  }
  set(A, k, modes, q) {      // geometry once per shape; afterwards only the amount of movement changes
    if (this.A === A && this.k === k) return; this.A = A; this.k = k; const P = A.beam_points, E = A.beam_lines, F = A.beam_face, T = A.beam_tris, D = A[k + 'z'], X = A[k + 'e'], n = P.length / 2, m = q.slices, nf = F.length / 2, pos = new Float32Array((n * m + 2 * nf) * 3), dis = new Float32Array(pos.length); let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let i = 0; i < n; i++) { x0 = Math.min(x0, P[2 * i]); x1 = Math.max(x1, P[2 * i]); y0 = Math.min(y0, P[2 * i + 1]); y1 = Math.max(y1, P[2 * i + 1]); for (let j = 0; j < m; j++) { const o = (i * m + j) * 3; pos[o] = P[2 * i]; pos[o + 1] = P[2 * i + 1]; pos[o + 2] = j / (m - 1); for (let c = 0; c < 3; c++) dis[o + c] = D[o + c]; } }
    for (let i = 0; i < nf; i++) for (let e = 0; e < 2; e++) { const o = (n * m + i * 2 + e) * 3; pos[o] = F[2 * i]; pos[o + 1] = F[2 * i + 1]; pos[o + 2] = e; for (let c = 0; c < 3; c++) dis[o + c] = X[(i * 2 + e) * 3 + c]; }
    const faces = [], thin = [], bold = [], every = Math.max(1, Math.round((m - 1) / 36)); for (let l = 0; l < E.length; l += 2) { const a = E[l] * m, b = E[l + 1] * m; for (let j = 0; j < m - 1; j++) faces.push(a + j, b + j, a + j + 1, b + j, b + j + 1, a + j + 1); for (let j = 0; j < m; j++) if (j === 0 || j === m - 1) bold.push(a + j, b + j); else if (j % every === 0) thin.push(a + j, b + j); }
    for (let t = 0; t < T.length; t += 3) for (let e = 0; e < 2; e++) faces.push(...[0, 1, 2].map(c => n * m + T[t + c] * 2 + e)); for (const i of A.beam_corners) for (let j = 0; j < m - 1; j++) bold.push(i * m + j, i * m + j + 1);
    this.box = [x0, x1, y0, y1]; this.size = Math.hypot(x1 - x0, y1 - y0); this.long = Math.min(modes.length, 9 * this.size); this.short = this.long < modes.length; this.amp = this.size * { bend: .5, bendtwist: .42, twist: .36, ripple: .15, stretch: .1 }[q.kind];
    const g = this.g; if (!g) return; this.va ??= g.createVertexArray(); this.b ??= [0, 1, 2].map(() => g.createBuffer()); g.bindVertexArray(this.va); [pos, dis].forEach((a, i) => { g.bindBuffer(g.ARRAY_BUFFER, this.b[i]); g.bufferData(g.ARRAY_BUFFER, a, g.STATIC_DRAW); g.enableVertexAttribArray(i); g.vertexAttribPointer(i, 3, g.FLOAT, false, 0, 0); }); g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, this.b[2]); g.bufferData(g.ELEMENT_ARRAY_BUFFER, Uint32Array.from([...[faces, bold, thin]].flat()), g.STATIC_DRAW); g.bindVertexArray(null); this.n = [faces.length, bold.length, thin.length];
  }
  turn({ yaw, pitch }) { const [c, s, e, f] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)]; return [c, f * s, -e * s, 0, e, f, s, -f * c, e * c]; }      // columns
  at(M, x, y, z) { const q = [x - (this.box[0] + this.box[1]) / 2, y - (this.box[2] + this.box[3]) / 2, (z - .5) * this.long]; return [0, 1].map(r => M[r] * q[0] + M[3 + r] * q[1] + M[6 + r] * q[2]); }
  // scale and place it inside a rectangle of the page; cam.k and cam.x, cam.y add the user's own zoom and shift
  place(cam, [l, r, t, b]) { const M = this.turn(cam), [x0, x1, y0, y1] = this.box, P = [x0, x1].flatMap(x => [y0, y1].flatMap(y => [0, 1].map(z => this.at(M, x, y, z)))), lo = [0, 1].map(i => Math.min(...P.map(p => p[i])) - this.amp * .5), hi = [0, 1].map(i => Math.max(...P.map(p => p[i])) + this.amp * .5), s = Math.min((r - l) / (hi[0] - lo[0]), (b - t) / (hi[1] - lo[1])) * cam.k, X = (l + r) / 2 - (lo[0] + hi[0]) / 2 * s + cam.x, Y = (t + b) / 2 + (lo[1] + hi[1]) / 2 * s + cam.y; return { M, s, X, Y, sc: (x, y, z) => { const p = this.at(M, x, y, z); return [X + p[0] * s, Y - p[1] * s]; } }; }
  draw(f, amount, dpr, h, col) {
    const g = this.g, c = this.c; if (!g) return; const rgb = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16) / 255); g.viewport(0, 0, c.width, c.height); g.clearColor(0, 0, 0, 0); g.clearDepth(1); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT); g.enable(g.DEPTH_TEST); g.depthFunc(g.LEQUAL); g.enable(g.BLEND); g.blendFunc(g.ONE, g.ONE_MINUS_SRC_ALPHA); g.bindVertexArray(this.va);
    const go = (q, kind, A, K, from, n, bias = 0) => { g.useProgram(q.p); const u = q.u; g.uniformMatrix3fv(u.M, false, f.M); g.uniform2f(u.C, (this.box[0] + this.box[1]) / 2, (this.box[2] + this.box[3]) / 2); g.uniform3f(u.T, f.s * dpr, f.X * dpr, (h - f.Y) * dpr); g.uniform2f(u.S, c.width, c.height); g.uniform1f(u.A, A); g.uniform1f(u.L, this.long); g.uniform1f(u.R, (Math.hypot(this.size, this.long) / 2 + this.amp * 6) * 1.05); g.uniform1f(u.B, bias); g.uniform4f(u.K, ...K); g.uniform4f(u.H, ...rgb(col.mark), 1); g.drawElements(kind, n, g.UNSIGNED_INT, from * 4); }, [nf, nb, nt] = this.n, ink = rgb(col.ink), A = amount * this.amp;
    go(this.face, g.TRIANGLES, A, [...rgb(col.face), 1], 0, nf); go(this.line, g.LINES, A, [...ink, .22], nf + nb, nt, .0015); go(this.line, g.LINES, A, [...ink, 1], nf, nb, .002); g.depthMask(false); go(this.line, g.LINES, 0, [...ink, .3], nf, nb); g.depthMask(true); g.bindVertexArray(null); g.disable(g.DEPTH_TEST); g.disable(g.BLEND);
  }
}
export const endName = (ends, i) => ({ p: 'Pinned', f: 'Fixed', c: 'Free' })[{ pp: 'pp', ff: 'ff', fp: 'fp', fc: 'fc', free: 'cc' }[ends in ENDS ? ends : 'pp'][i]] + ' end';
