// The front page. Every picture on it is an answer from the solver, worked out beforehand by the scripts in front/ and stored
// in assets/front. Nothing is solved here: a pull on a letter mixes two solved pulls, a current mixes solved currents.
import { LUT, hex } from './ramps.js';
const $ = (s, r = document) => r.querySelector(s), put = (s, t) => { const e = $(s); if (e && e.textContent !== t) e.textContent = t; };
const still = matchMedia('(prefers-reduced-motion:reduce)'), clamp = (v, a, b) => Math.min(b, Math.max(a, v)), lerp = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t);
const ink = () => { const s = getComputedStyle(document.documentElement), v = k => s.getPropertyValue('--' + k).trim(); return { ink: v('ink'), paper: v('paper'), dim: v('dim'), muted: v('muted'), line: v('line'), grid: v('grid2'), mark: v('mark'), dimline: v('dimline'), bad: v('bad') }; };
let C = ink(); const FONT = '"National Park","Overpass",system-ui,sans-serif';
const said = v => Math.round(v).toLocaleString('en-US'), count = v => v >= 9e9 ? 'No limit' : v >= 1e6 ? `${(v / 1e6).toFixed(1)} million` : said(+v.toPrecision(3));

// ---- stored answers: front/pack.py writes them
async function read(name) {
  const r = await fetch(new URL(`../assets/front/${name}.bin`, import.meta.url)); if (!r.ok) throw Error(name + ' ' + r.status); const b = await r.arrayBuffer(), n = new DataView(b).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n)));
  h.get = k => { const [bits, at, size, lo, step] = h._[k], a = new (bits === 16 ? Uint16Array : Uint8Array)(b, 4 + n + at, size); return step === 1 && !lo ? a : Float32Array.from(a, v => lo + v * step); }; return h;
}

// ---- drawing coloured triangles, on the graphics card or, without one, by hand
const SPLIT = [0, 3, 5, 3, 1, 4, 5, 4, 2, 3, 4, 5];      // the solver's triangles have a node in the middle of each side: four small ones each
function mesh(t, x, y, keep) {
  const tri = []; for (let e = 0; e < t.length / 6; e++) if (!keep || keep(e)) for (const k of SPLIT) tri.push(t[6 * e + k]);
  const m = { tri: Uint16Array.from(tri), n: x.length, p: new Float32Array(2 * x.length), d: new Float32Array(2 * x.length), v: new Float32Array(x.length) }; for (let i = 0; i < m.n; i++) { m.p[2 * i] = x[i]; m.p[2 * i + 1] = y[i]; } return m;
}
// the outline of a mesh as closed loops of nodes: the sides that belong to one triangle only
function rims(t) { const side = new Map(), N = 65536; for (let e = 0; e < t.length; e += 6) for (const [a, b] of [[0, 3], [3, 1], [1, 4], [4, 2], [2, 5], [5, 0]]) { const p = t[e + a], q = t[e + b]; if (!side.delete(q * N + p)) side.set(p * N + q, 1); } const next = new Map(); for (const k of side.keys()) next.set(Math.floor(k / N), k % N); const out = []; while (next.size) { const s = next.keys().next().value, l = [s]; let p = next.get(s); next.delete(s); while (p !== s && p !== undefined) { l.push(p); const q = next.get(p); next.delete(p); p = q; } out.push(l); } return out; }
const VS = `#version 300 es
in vec2 p; in vec2 d; in float v; uniform vec4 M; uniform vec2 O,S; uniform float D; out float f;
void main(){ vec2 q=p+d*D; q=vec2(M.x*q.x+M.y*q.y,M.z*q.x+M.w*q.y)+O; gl_Position=vec4(q.x/S.x*2.-1.,1.-q.y/S.y*2.,0,1); f=v; }`, FS = `#version 300 es
precision highp float; in float f; uniform vec2 R; uniform sampler2D L; out vec4 o; void main(){ o=texture(L,vec2(clamp((f-R.x)/(R.y-R.x),0.,1.)*.996+.002,.5)); }`;
const RAMPS = {}, ramp = k => RAMPS[k] ??= (() => { const c = LUT[k].map(hex), px = new Uint8Array(1024); for (let i = 0; i < 256; i++) { const t = i / 255 * (c.length - 1), j = Math.min(c.length - 2, Math.floor(t)); for (let h = 0; h < 3; h++) px[4 * i + h] = lerp(c[j][h], c[j + 1][h], t - j); px[4 * i + 3] = 255; } return px; })();
const paint = (() => {
  const c = document.createElement('canvas'); let g = null; try { g = c.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true }); } catch { } let u, at, dead = !g || new URLSearchParams(location.search).has('flat'); const tex = {};
  const boot = () => { const p = g.createProgram(); for (const [k, s] of [[g.VERTEX_SHADER, VS], [g.FRAGMENT_SHADER, FS]]) { const o = g.createShader(k); g.shaderSource(o, s); g.compileShader(o); g.attachShader(p, o); } g.linkProgram(p); if (!g.getProgramParameter(p, g.LINK_STATUS)) { dead = true; return; } g.useProgram(p); u = Object.fromEntries(['M', 'O', 'S', 'D', 'R', 'L'].map(k => [k, g.getUniformLocation(p, k)])); at = Object.fromEntries(['p', 'd', 'v'].map(k => [k, g.getAttribLocation(p, k)])); }; if (!dead) boot(); c.addEventListener('webglcontextlost', () => { dead = true; for (const s of scenes) s.dirty = true; wake(); });
  const up = (m, k, w, fresh) => { m.b ??= {}; let b = m.b[k]; const born = !b; if (born) b = m.b[k] = g.createBuffer(); g.bindBuffer(g.ARRAY_BUFFER, b); if (born || fresh) g.bufferData(g.ARRAY_BUFFER, m[k], fresh ? g.DYNAMIC_DRAW : g.STATIC_DRAW); g.enableVertexAttribArray(at[k]); g.vertexAttribPointer(at[k], w, g.FLOAT, false, 0, 0); };
  // jobs: [{ m, M: [a,b,c,d], O: [x,y], D, R: [lo,hi], ramp, fresh }], put on a 2D canvas that is w by h
  return (x, w, h, dpr, jobs) => {
    if (dead) { for (const j of jobs) { const { m, M, O, D = 0 } = j, L = ramp(j.ramp), q = new Float32Array(2 * m.n); for (let i = 0; i < m.n; i++) { const X = m.p[2 * i] + m.d[2 * i] * D, Y = m.p[2 * i + 1] + m.d[2 * i + 1] * D; q[2 * i] = M[0] * X + M[1] * Y + O[0]; q[2 * i + 1] = M[2] * X + M[3] * Y + O[1]; } x.lineWidth = .7; for (let e = 0; e < m.tri.length; e += 3) { const [a, b, k] = [m.tri[e], m.tri[e + 1], m.tri[e + 2]], i = 4 * Math.round(clamp(((m.v[a] + m.v[b] + m.v[k]) / 3 - j.R[0]) / (j.R[1] - j.R[0]), 0, 1) * 255); x.fillStyle = x.strokeStyle = `rgb(${L[i]},${L[i + 1]},${L[i + 2]})`; x.beginPath(); x.moveTo(q[2 * a], q[2 * a + 1]); x.lineTo(q[2 * b], q[2 * b + 1]); x.lineTo(q[2 * k], q[2 * k + 1]); x.closePath(); x.fill(); x.stroke(); } } return; }
    const W = Math.round(w * dpr), H = Math.round(h * dpr); if (c.width < W || c.height < H) { c.width = Math.max(c.width, W); c.height = Math.max(c.height, H); } g.viewport(0, c.height - H, W, H); g.clearColor(0, 0, 0, 0); g.clear(g.COLOR_BUFFER_BIT); g.uniform2f(u.S, w, h);
    for (const j of jobs) { const m = j.m; if (!tex[j.ramp]) { tex[j.ramp] = g.createTexture(); g.bindTexture(g.TEXTURE_2D, tex[j.ramp]); g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, 256, 1, 0, g.RGBA, g.UNSIGNED_BYTE, ramp(j.ramp)); for (const [k, v] of [[g.TEXTURE_MIN_FILTER, g.LINEAR], [g.TEXTURE_MAG_FILTER, g.LINEAR], [g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE]]) g.texParameteri(g.TEXTURE_2D, k, v); } g.bindTexture(g.TEXTURE_2D, tex[j.ramp]); up(m, 'p', 2); up(m, 'd', 2, j.fresh); up(m, 'v', 1, j.fresh); if (!m.ib) { m.ib = g.createBuffer(); g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, m.ib); g.bufferData(g.ELEMENT_ARRAY_BUFFER, m.tri, g.STATIC_DRAW); } g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, m.ib); g.uniform4f(u.M, ...j.M); g.uniform2f(u.O, ...j.O); g.uniform1f(u.D, j.D || 0); g.uniform2f(u.R, ...j.R); g.drawElements(g.TRIANGLES, m.tri.length, g.UNSIGNED_SHORT, 0); }
    x.drawImage(c, 0, 0, W, H, 0, 0, w, h);
  };
})();

// ---- pictures that redraw only while they are on screen and something moves
const scenes = []; let going = false, last = 0;
const wake = () => { if (!going) { going = true; last = 0; requestAnimationFrame(loop); } };
function loop(t) { const dt = last ? Math.min(.05, (t - last) / 1000) : 1 / 60; last = t; let more = false; for (const s of scenes) if (s.on && s.ready && (s.dirty || s.live)) { s.dirty = false; s.live = !!s.draw(dt, t / 1000); more ||= s.live || s.dirty; } going = more; if (more) requestAnimationFrame(loop); }
class Scene {
  constructor(sel, files, near = '600px') {
    this.box = $(sel); this.cv = $('canvas', this.box); this.x = this.cv.getContext('2d'); this.on = false; scenes.push(this);
    new IntersectionObserver(l => { this.on = l.at(-1).isIntersecting; if (this.on) { this.dirty = true; wake(); } }, { rootMargin: '80px' }).observe(this.box);
    new ResizeObserver(() => this.size()).observe(this.cv); const come = new IntersectionObserver(l => { if (!l.some(q => q.isIntersecting)) return; come.disconnect(); read(files).then(d => { this.init(d); this.ready = true; this.box.dataset.ready = '1'; this.again(); }).catch(e => { console.error(e); this.box.dataset.failed = '1'; }); }, { rootMargin: near }); come.observe(this.box);
  }
  size() { const r = this.cv.getBoundingClientRect(); this.dpr = Math.min(2.5, devicePixelRatio || 1); this.w = Math.round(r.width); this.h = Math.round(r.height); this.cv.width = this.w * this.dpr; this.cv.height = this.h * this.dpr; this.layout?.(); this.again(true); }
  again(now) { this.dirty = true; if (now && this.ready && this.on) { this.dirty = false; this.live = !!this.draw(0, performance.now() / 1000); if (this.live) wake(); } else wake(); }
  clear() { const x = this.x; x.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); x.clearRect(0, 0, this.w, this.h); x.lineJoin = x.lineCap = 'round'; return x; }
  at(e) { const r = this.cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
}
function arrow(x, a, b, w, head) { const L = Math.hypot(b[0] - a[0], b[1] - a[1]); if (L < 2) return; const u = [(b[0] - a[0]) / L, (b[1] - a[1]) / L], h = Math.min(head, L * .6), k = [b[0] - u[0] * h, b[1] - u[1] * h]; x.lineWidth = w; x.beginPath(); x.moveTo(...a); x.lineTo(...k); x.stroke(); x.beginPath(); x.moveTo(...b); x.lineTo(k[0] - u[1] * h * .42, k[1] + u[0] * h * .42); x.lineTo(k[0] + u[1] * h * .42, k[1] - u[0] * h * .42); x.closePath(); x.fill(); }
function ground(x, x0, x1, y, step, len) { x.beginPath(); x.moveTo(x0, y); x.lineTo(x1, y); x.stroke(); x.save(); x.lineWidth = 1; x.beginPath(); for (let a = x0 + step * .6; a <= x1 + .1; a += step) { x.moveTo(a, y); x.lineTo(a - len, y + len); } x.stroke(); x.restore(); }
const outline = (x, m, loops, M, O, D) => { x.beginPath(); for (const l of loops) { l.forEach((i, k) => { const X = m.p[2 * i] + m.d[2 * i] * D, Y = m.p[2 * i + 1] + m.d[2 * i + 1] * D; x[k ? 'lineTo' : 'moveTo'](M[0] * X + M[1] * Y + O[0], M[2] * X + M[3] * Y + O[1]); }); x.closePath(); } };

// ---- the letters: pull one
const SLOW = 12;      // how much slower than the solver found it the flag swings on the page
const BIG = 60, TOP = 355, HOLD = 300, KERN = { LT: -7, TI: 1, PL: -1, AN: -1 };      // how much the bending is exaggerated; MPa where this steel stays bent; the load they stand under at rest
const REST = [[0, 1, .1], [1, -1, .06], [0, 1, 0], [1, .25, -.9], [0, 1, 0], [0, .9, .5], [0, 1, 0], [0, 1, 0], [1, 1, 0], [0, .9, .55]];      // for each letter: where it is held, and which way
class Letters extends Scene {
  init(d) {
    this.base = []; this.all = d.letters.map((l, i) => { const k = l.i, b = this.base[k] ??= this.solid(d, l); return { ...b, i, m: { ...b.m, d: new Float32Array(2 * b.n), v: new Float32Array(b.n), b: undefined, ib: undefined }, F: b.grab.map(() => [0, 0]), V: b.grab.map(() => [0, 0]), lag: .25 + i * .075, moved: true }; });
    for (const l of this.all) { const [g, a, b] = REST[l.i], n = Math.hypot(a, b), [p, q] = [l.cases[2 * g], l.cases[2 * g + 1]], both = Object.fromEntries(['sxx', 'syy', 'sxy'].map(k => [k, p[k].map((v, i) => (v * a + q[k][i] * b) / n)])), f = Math.min(HOLD / l.vm(both), 22 / BIG / (l.soft || 1)); l.rest = [a / n * f, b / n * f]; }
    this.pick = 3; this.t = 0; this.layout(); this.wire(); if (still.matches) for (const l of this.all) this.goal(l).forEach((f, g) => { l.F[g] = [...f]; });
  }
  solid(d, l) {
    const k = l.i, t = d.get(k + 't'), x = d.get(k + 'x'), y = d.get(k + 'y'), m = mesh(t, x, y), cases = l.grab.flatMap((_, g) => [0, 1].map(a => Object.fromEntries(['ux', 'uy', 'sxx', 'syy', 'sxy'].map(q => [q, d.get(`${k}${q}${2 * g + a}`)]))));
    const vm = c => { let top = 0; for (let i = 0; i < l.n; i++) if (y[i] > 5) top = Math.max(top, Math.sqrt(c.sxx[i] ** 2 + c.syy[i] ** 2 - c.sxx[i] * c.syy[i] + 3 * c.sxy[i] ** 2)); return top; };
    const near = l.grab.map(p => { let b = 0, e = 1e9; for (let i = 0; i < l.n; i++) { const q = Math.hypot(x[i] - p[0], y[i] - p[1]); if (q < e) { e = q; b = i; } } return b; });
    return { ...l, k, m, y, cases, loops: rims(t), near, vm, full: l.grab.map((_, g) => HOLD / vm(cases[2 * g])), soft: Math.abs(cases[0].ux[near[0]]) };
  }
  layout() {
    if (!this.all) return; const rows = [this.all.slice(0, 5), this.all.slice(5)], wide = r => r.reduce((s, l, i) => s + l.w + (i ? r[i - 1].right + l.left + (KERN[r[i - 1].c + l.c] || 0) : 0), 0), W = rows.map(wide), most = Math.max(...W), small = this.w < 620, side = small ? 16 : 44, up = small ? 18 : 34, gap = small ? 34 : 30, low = small ? 14 : 16;
    const s = this.s = Math.min((this.w - 2 * side) / (most + (small ? 6 : 28)), (this.h - up - low) / (2 * 96.4 + gap)), x0 = Math.max(side + 4 * s, (this.w - most * s) / 2); this.lines = [];
    rows.forEach((r, j) => { const y = up + (96.4 * (j + 1) + gap * j) * s, add = (most - W[j]) / (r.length - 1); let x = x0; r.forEach((l, i) => { if (i) x += (r[i - 1].right + l.left + (KERN[r[i - 1].c + l.c] || 0) + add) * s; l.O = [x, y]; x += l.w * s; }); this.lines.push([x0 - 8 * s, x0 + (most + 8) * s, y]); });
  }
  goal(l) { if (this.drag?.l === l) return l.grab.map((_, g) => g === this.drag.g ? this.drag.f : [0, 0]); if (this.t < l.lag && !still.matches) return l.grab.map(() => [0, 0]); const g = REST[l.i][0]; return l.grab.map((_, i) => i === g ? [...l.rest] : [0, 0]); }
  place(l, g) { const i = l.near[g], s = this.s; return [l.O[0] + (l.m.p[2 * i] + l.m.d[2 * i] * BIG) * s, l.O[1] - (l.m.p[2 * i + 1] + l.m.d[2 * i + 1] * BIG) * s]; }
  // adds up the solved unit pulls: exact, since this steel springs back in proportion
  bend(l) {
    const m = l.m, n = l.n, f = l.F.flat(), on = f.map((v, i) => i).filter(i => Math.abs(f[i]) > 1e-6); let top = 0, far = 0;
    for (let i = 0; i < n; i++) { let u = 0, v = 0, a = 0, b = 0, c = 0; for (const k of on) { const q = l.cases[k], w = f[k]; u += q.ux[i] * w; v += q.uy[i] * w; a += q.sxx[i] * w; b += q.syy[i] * w; c += q.sxy[i] * w; } m.d[2 * i] = u; m.d[2 * i + 1] = v; const s = m.v[i] = Math.sqrt(a * a + b * b - a * b + 3 * c * c); if (l.y[i] > 5 && s > top) top = s; const r = u * u + v * v; if (r > far) far = r; } l.top = top; l.far = Math.sqrt(far);
  }
  draw(dt) {
    let live = false; this.t += dt; const steps = Math.max(1, Math.ceil(dt / .004)), h = dt / steps;
    for (const l of this.all) { const G = this.goal(l), held = this.drag?.l === l, w = (held ? 34 : 17 * clamp(Math.sqrt(.19 / l.soft), 1, 2)), z = held ? .85 : .13; l.moving = false;
      l.F.forEach((F, g) => { const V = l.V[g], T = G[g], u = l.full[g]; for (let k = 0; k < steps; k++) for (const a of [0, 1]) { V[a] += (w * w * (T[a] - F[a]) - 2 * z * w * V[a]) * h; F[a] += V[a] * h; } if (Math.hypot(T[0] - F[0], T[1] - F[1]) > .002 * u || Math.hypot(...V) > .02 * u) l.moving = true; else if (F[0] !== T[0] || F[1] !== T[1]) { F[0] = T[0]; F[1] = T[1]; V[0] = V[1] = 0; l.moved = true; } }); if (l.moving) { live = true; l.moved = true; } l.fresh = l.moved; if (l.moved) { this.bend(l); l.moved = false; } if (this.t < l.lag) live = true; }
    const x = this.clear(), s = this.s, M = [s, 0, 0, -s]; this.back(x); x.strokeStyle = C.ink; for (const [a, b, y] of this.lines) { x.lineWidth = Math.max(1.5, s * .7); ground(x, a, b, y, Math.max(7, 4.6 * s), Math.max(5, 3.4 * s)); }
    paint(x, this.w, this.h, this.dpr, this.all.map(l => ({ m: l.m, M, O: l.O, D: BIG, R: [0, TOP], ramp: 'stress', fresh: l.fresh })));
    x.strokeStyle = C.ink; x.lineWidth = Math.max(1, s * .5); for (const l of this.all) { outline(x, l.m, l.loops, M, l.O, BIG); x.stroke(); }
    for (const l of this.all) l.F.forEach((F, g) => this.force(x, l, g, F)); this.tell(); return live;
  }
  back(x) { const s = this.s, step = 10 * s, y0 = this.lines[1][2], x0 = this.lines[0][0]; x.lineWidth = 1; x.strokeStyle = C.grid; x.beginPath(); for (let a = x0 % step; a < this.w; a += step) { x.moveTo(Math.round(a) + .5, 0); x.lineTo(Math.round(a) + .5, this.h); } for (let b = y0 % step; b < this.h; b += step) { x.moveTo(0, Math.round(b) + .5); x.lineTo(this.w, Math.round(b) + .5); } x.stroke(); }
  force(x, l, g, F) {
    const u = Math.hypot(...l.rest), f = Math.hypot(...F) / u, held = this.drag?.l === l && this.drag.g === g, p = this.place(l, g), s = this.s, hot = held || (this.over?.l === l && this.over.g === g) || (this.keys && this.pick === l.i && g === REST[l.i][0]); if (f < .04 && !hot) return;
    const L = held ? 0 : f * Math.max(17, 20 * s), to = held ? this.drag.p : [p[0] + F[0] / u / f * L, p[1] - F[1] / u / f * L]; x.strokeStyle = x.fillStyle = C.ink; if (f > .04) arrow(x, p, to, Math.max(1.4, s * .9), held ? Math.max(11, 5.5 * s) : Math.max(6.5, 5.5 * s));
    const r = Math.max(hot ? 6 : 3.5, (hot ? 3 : 1.9) * s); x.beginPath(); x.arc(p[0], p[1], r, 0, 7); x.fillStyle = C.mark; x.fill(); x.lineWidth = 1.5; x.stroke();
    if (held && f > .04) { const t = `${(Math.hypot(...F)).toFixed(1)} kN`, right = to[0] < this.w - 90; x.font = `650 17px ${FONT}`; x.textAlign = right ? 'left' : 'right'; x.textBaseline = 'middle'; const a = to[0] + (right ? 12 : -12), b = clamp(to[1] - 14, 14, this.h - 14); x.lineWidth = 5; x.strokeStyle = C.paper; x.strokeText(t, a, b); x.fillStyle = C.ink; x.fillText(t, a, b); }
  }
  tell() {
    const l = this.all[this.pick], f = Math.hypot(l.F.reduce((s, F) => s + F[0], 0), l.F.reduce((s, F) => s + F[1], 0)); put('#rl', l.c); put('#rf', `${f.toFixed(1)} kN, the weight of ${said(+(f * 101.97).toPrecision(2))} kg`); put('#rm', `${l.far.toFixed(2)} mm, drawn ${BIG} times larger`); put('#rs', l.top > TOP ? `${Math.round(l.top)} MPa: this steel would stay bent` : `${Math.round(l.top)} MPa`);
    const b = $('#scale'); b.style.setProperty('--at', `${clamp(l.top / TOP, 0, 1) * 100}%`); b.classList.toggle('over', l.top > TOP);
  }
  find(q, touch) { let best = null, e = 1e9; const s = this.s; for (const l of this.all) { const inside = q[0] > l.O[0] - 6 * s && q[0] < l.O[0] + (l.w + 10) * s && q[1] < l.O[1] + 2 * s && q[1] > l.O[1] - 104 * s; l.near.forEach((_, g) => { const p = this.place(l, g), d = Math.hypot(p[0] - q[0], p[1] - q[1]) + (inside ? 0 : 400); if (d < e && (inside || d - 400 < (touch ? 26 : 16))) { e = d; best = { l, g }; } }); } return best; }
  wire() {
    const c = this.cv, pull = e => { const D = this.drag, q = this.at(e), k = D.l.full[D.g] / (34 * this.s); let f = [(q[0] - D.from[0]) * k, (D.from[1] - q[1]) * k]; const n = Math.hypot(...f) / D.l.full[D.g], cap = 2.1; if (n > cap) f = f.map(v => v / n * cap); D.f = f; D.p = q; this.again(); };
    c.addEventListener('pointerdown', e => { if (e.button) return; const h = this.find(this.at(e), e.pointerType !== 'mouse'); if (!h) return; this.keys = false; this.pick = h.l.i; this.drag = { ...h, from: this.place(h.l, h.g), f: [0, 0], p: this.at(e), id: e.pointerId }; c.setPointerCapture(e.pointerId); this.box.classList.add('used'); pull(e); if (e.pointerType === 'mouse') e.preventDefault(); });
    c.addEventListener('pointermove', e => { if (this.drag) { if (e.pointerId === this.drag.id) pull(e); return; } if (e.pointerType !== 'mouse') return; const h = this.find(this.at(e)), o = this.over; if (h?.l !== o?.l || h?.g !== o?.g) { this.over = h; if (h) this.pick = h.l.i; c.style.cursor = h ? 'grab' : ''; this.again(); } });
    for (const k of ['pointerup', 'pointercancel', 'lostpointercapture']) c.addEventListener(k, () => { if (this.drag) { this.drag = null; this.again(); } }); c.addEventListener('pointerleave', () => { if (this.over && !this.drag) { this.over = null; this.again(); } });
    c.addEventListener('keydown', e => { const n = this.all.length, s = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (s) this.pick = (this.pick + s + n) % n; else if (e.key === 'Enter' || e.key === ' ') { const l = this.all[this.pick], g = REST[l.i][0]; l.V[g][0] -= 45 * l.full[g]; } else return; e.preventDefault(); this.keys = true; this.again(true); }); c.addEventListener('blur', () => { this.keys = false; this.again(); });
  }
}

// ---- the busbar: one part, four answers, each on its own plane
const PLANES = [
  { k: 'svm', name: 'Stress', ramp: 'stress', on: 'bar', big: 60 }, { k: 'speed', name: 'Water', ramp: 'flow', on: 'water' },
  { k: 'T', name: 'Temperature', ramp: 'heat', on: 'all' }, { k: 'J', name: 'Current', ramp: 'electric', on: 'bar' }];      // from the lowest to the highest
class Planes extends Scene {
  init(d) {
    const t = d.get('t'), x = d.get('x'), y = d.get('y'), r = d.get('r'), wet = e => { let s = 0; for (let k = 0; k < 6; k++) s += y[t[6 * e + k]]; return s / 6 < 8.01; }, water = new Set(); for (let e = 0; e < r.length; e++) if (wet(e)) water.add(r[e]); const only = { all: null, water: e => wet(e), bar: e => !wet(e) };
    this.d = d; this.p = PLANES.map(p => ({ ...p, m: mesh(t, x, y, only[p.on]), B: d.mix[p.k].map((_, j) => d.get(p.k + j)) })); for (const p of this.p) if (p.big) { p.U = ['ux', 'uy'].map(k => d.mix[k].map((_, j) => d.get(k + j))); p.loops = rims(t.filter((_, i) => !wet(Math.floor(i / 6)))); }
    this.hot = this.p.find(p => p.k === 'T'); this.cu = [...new Set(t.filter((_, i) => !wet(Math.floor(i / 6))))]; this.edges = Object.values(d.edges).flat(); this.I = 1600; const top = d.I.length - 1; for (const p of this.p) { this.fill(p, p.m.v, p.B, d.mix[p.k].map(c => c[top])); const used = [...new Set(p.m.tri)].map(i => p.m.v[i]).sort((a, b) => a - b); p.R = [p.k === 'T' ? 20 : 0, used[Math.floor(.985 * (used.length - 1))]]; }
    const s = $('#amps'); s.addEventListener('input', () => { this.I = +s.value; this.stale = true; this.again(true); }); this.I = +s.value; this.stale = true; addEventListener('scroll', () => { if (this.on) { this.again(); } }, { passive: true }); this.e = still.matches ? 1 : null;
  }
  fill(p, out, B, w) { out.fill(0); B.forEach((b, j) => { const k = w[j]; for (let i = 0; i < out.length; i++) out[i] += k * b[i]; }); }
  // a smooth curve through the four solved currents around this one
  mixed(c) { const I = this.d.I, n = I.length, t = (this.I - I[0]) / (I[1] - I[0]), i = clamp(Math.floor(t), 1, n - 3), r = t - i; return c[i - 1] * -r * (r - 1) * (r - 2) / 6 + c[i] * (r + 1) * (r - 1) * (r - 2) / 2 - c[i + 1] * (r + 1) * r * (r - 2) / 2 + c[i + 2] * (r + 1) * r * (r - 1) / 6; }
  solve() { const { mix } = this.d; for (const p of this.p) { this.fill(p, p.m.v, p.B, mix[p.k].map(c => this.mixed(c))); if (p.U) { const u = p.ub ??= new Float32Array(p.m.n); [0, 1].forEach(a => { this.fill(p, u, p.U[a], mix[a ? 'uy' : 'ux'].map(c => this.mixed(c))); for (let i = 0; i < p.m.n; i++) p.m.d[2 * i + a] = u[i]; }); } }
    const q = k => this.mixed(this.d.probes.map(v => v[k])), W = q('q3') * this.I, cold = Math.round(this.cu.reduce((a, i) => Math.min(a, this.hot.m.v[i]), 1e9)), top = Math.round(q('q1')); this.words = { J: `${said(this.I)} A`, T: `copper ${cold < top ? cold + ' to ' : ''}${top} °C`, speed: '15 mm/s', svm: `${Math.round(q('q2') / 1e6)} MPa` }; put('#ampsv', `${said(this.I)} A`); put('#w-heat', `${Math.round(W)} W`); put('#w-hot', `${top} °C`); put('#w-stress', this.words.svm); $('.alt', this.box).href = `app.html#example=busbar&current=${this.I}`; $('#amps').setAttribute('aria-valuetext', `${said(this.I)} amperes: hottest ${top} °C, highest stress ${this.words.svm}`); }
  // how far apart the planes have to be for the longest label to fit between two of them, whose front edge falls to the right
  apart(M, X, Y) { const x = this.x, F = this.w < 560 ? 14 : 17; x.font = `650 ${F}px ${FONT}`; let L = 39, long = x.measureText('Temperature ').width; x.font = `450 ${F}px ${FONT}`; long += 3 + x.measureText('copper 100 to 113 °C').width; const wide = M[0] * X + M[1] * Y, tall = M[2] * X - M[3] * Y; for (let i = 0; i < 12; i++) { const s = Math.min((this.w - 8) / wide, (this.h - 40) / (tall + 3 * L)); L = Math.max(39, M[2] * Math.min(X, (M[1] * Y + long / s) / M[0]) - M[3] * Y + (12 + .78 * F) / s); } return L; }
  draw() {
    const fresh = this.stale; if (fresh) { this.solve(); this.stale = false; }
    if (!still.matches) { const r = this.cv.getBoundingClientRect(), H = innerHeight, e = clamp((H * .8 - r.top) / (H * .55), 0, 1); this.e = Math.max(this.e || 0, ease(e)); } const e = this.e, x = this.clear(), n = 4, X0 = -5, X1 = 135, Y0 = -4, Y1 = 54;
    // seen from the front at first, then laid down and lifted apart
    const M1 = [.95, .47, .115, -.36], M0 = [1, 0, 0, -1], M = M1.map((v, i) => lerp(M0[i], v, e)), wide = M[0] * (X1 - X0) + M[1] * (Y1 - Y0), tall = M[2] * (X1 - X0) - M[3] * (Y1 - Y0), L = this.apart(M1, X1 - X0, Y1 - Y0), lift = lerp(0, L, e), s = Math.min((this.w - 8) / wide, (this.h - 40) / (tall + 3 * L)), k = M.map(v => v * s), left = (this.w - wide * s) / 2 - M[0] * X0 * s - M[1] * Y0 * s, mid = this.h / 2 + 12 + (tall / 2 - M[2] * X1 - M[3] * Y0) * s, at = i => [left, mid + (1.5 - i) * lift * s], P = (i, a, b) => { const o = at(i); return [k[0] * a + k[1] * b + o[0], k[2] * a + k[3] * b + o[1]]; };
    const small = this.w < 560; this.room = []; x.textBaseline = 'alphabetic';
    this.p.forEach((p, i) => {
      const c = [[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]].map(q => P(i, ...q)); if (i && e > .02) { x.strokeStyle = C.dimline; x.lineWidth = 1; x.setLineDash([5, 4]); x.beginPath(); const u = [[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]].map(q => P(i - 1, ...q)); c.forEach((q, j) => { x.moveTo(...q); x.lineTo(...u[j]); }); x.stroke(); x.setLineDash([]); }
      x.beginPath(); c.forEach((q, j) => x[j ? 'lineTo' : 'moveTo'](...q)); x.closePath(); x.globalAlpha = .84; x.fillStyle = C.paper; x.fill(); x.globalAlpha = 1; x.strokeStyle = C.ink; x.lineWidth = 1.25; x.stroke(); x.globalAlpha = i === n - 1 ? 1 : ease(clamp(e * 3, 0, 1)); paint(x, this.w, this.h, this.dpr, [{ m: p.m, M: k, O: at(i), D: p.big || 0, R: p.R, ramp: p.ramp, fresh }]);
      x.lineWidth = 1; x.strokeStyle = C.ink; x.beginPath(); if (p.big) { outline(x, p.m, p.loops, k, at(i), p.big); x.stroke(); x.beginPath(); } else for (const l of this.edges) for (let j = 0; j < l.length; j += 2) x[j ? 'lineTo' : 'moveTo'](...P(i, l[j], l[j + 1])); x.stroke();
    });
    // the labels come last, with a rim in the colour of the page, so that no dashed line runs through them
    x.globalAlpha = ease(clamp((e - .55) / .4, 0, 1)); x.strokeStyle = C.paper; x.lineWidth = 5; x.textAlign = 'left'; const F = small ? 14 : 17, write = (t, a, b, bold) => { x.font = `${bold ? 650 : 450} ${F}px ${FONT}`; x.fillStyle = bold ? C.ink : C.dim; x.strokeText(t, a, b); x.fillText(t, a, b); return x.measureText(t).width; };
    this.p.forEach((p, i) => { const q = P(i, X0, Y1), y = q[1] - 7, w = write(p.name + ' ', q[0], y, true) + 3, end_ = q[0] + w + write(this.words[p.k], q[0] + w, y); if (i < n - 1) { const a = P(i + 1, X0, Y0), b = P(i + 1, X1, Y0), end = Math.min(b[0], end_); this.room.push(y - .78 * F - a[1] - (b[1] - a[1]) * (end - a[0]) / (b[0] - a[0])); } }); x.globalAlpha = 1;
    return false;
  }
}

// ---- the breeze: one round of the swirls, over and over
class Breeze extends Scene {
  init(d) { const t = d.get('t'); this.d = d; this.m = mesh(t, d.get('x'), d.get('y')); this.T = d.get('T'); this.f = d.frames; this.ph = 0; this.play = !still.matches; this.set(0);
    const s = $('#when'), b = $('#play'); s.addEventListener('input', () => { this.play = false; this.ph = s.value / 1000; this.button(); this.again(); }); b.addEventListener('click', () => { this.play = !this.play; this.button(); this.again(); }); this.button();
    const N = 120, q = d.push, lo = Math.min(...q), hi = Math.max(...q), y = v => 34 - (v - lo) / (hi - lo) * 28; $('#push').setAttribute('d', Array.from({ length: N + 1 }, (_, i) => { const a = i / N * q.length, j = Math.floor(a) % q.length, r = a % 1; return `${i ? 'L' : 'M'}${(i / N * 400).toFixed(1)} ${y(lerp(q[j], q[(j + 1) % q.length], r)).toFixed(1)}`; }).join('')); this.scrub = s; }
  button() { const b = $('#play'); b.textContent = this.play ? 'Pause' : 'Play'; }
  set(ph) { const n = this.d.n, a = ph * this.f, i = Math.floor(a) % this.f, j = (i + 1) % this.f, r = a % 1, T = this.T, v = this.m.v; for (let k = 0; k < n; k++) v[k] = T[i * n + k] * (1 - r) + T[j * n + k] * r; }
  draw(dt) {
    if (this.play) { this.ph = (this.ph + dt / 3) % 1; this.scrub.value = this.ph * 1000; } this.set(this.ph); this.scrub.style.setProperty('--at', this.ph); const x = this.clear(), s = Math.max(this.w / 130, Math.min(this.h / 56, this.w / 84)), over = this.w - 130 * s, X = clamp(this.w * .3 - 26 * s, over, 0), free = this.h > 56 * s ? ($('.text', this.box).offsetHeight + this.h - 90) / 2 : this.h / 2, Y = free + 28 * s, M = [s, 0, 0, -s], O = [X, Y];
    paint(x, this.w, this.h, this.dpr, [{ m: this.m, M, O, R: [20, 60], ramp: 'heat', fresh: true }]); const c = [X + 26 * s, Y - 27 * s]; x.beginPath(); x.arc(...c, 5 * s + .9, 0, 7); x.fillStyle = '#fcf4a3'; x.fill(); x.fillStyle = '#17191b'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.font = `700 ${Math.max(13, 2.6 * s)}px ${FONT}`; x.fillText('60 °C', c[0], c[1] + 1); return this.play;
  }
}

// ---- the bracket: twelve radii, and how long each one lasts
class Corner extends Scene {
  init(d) {
    this.d = d; this.p = d.sizes.map((z, i) => { const t = d.get(i + 't'), m = mesh(t, d.get(i + 'x'), d.get(i + 'y')), ux = d.get(i + 'ux'), uy = d.get(i + 'uy'); m.v = d.get(i + 'svm'); for (let k = 0; k < m.n; k++) { m.d[2 * k] = ux[k]; m.d[2 * k + 1] = uy[k]; } return { ...z, m, loops: rims(t) }; }); const s = $('#radius'); this.i = +s.value; s.addEventListener('input', () => { this.go(+s.value); }); this.slider = s; this.layout(); this.chart(); new ResizeObserver(() => this.chart()).observe($('#lives')); this.go(this.i);
    const c = this.cv, set = e => { const q = this.at(e), a = [(q[0] - this.O[0]) / this.s, (this.O[1] - q[1]) / this.s], r = Math.max(0, ((a[0] - 22) + (58 - a[1])) / 2) / (1 - Math.SQRT1_2); let b = 0; this.p.forEach((z, i) => { if (Math.abs(z.r - r) < Math.abs(this.p[b].r - r)) b = i; }); this.go(b); };
    const hit = e => { const q = this.at(e), k = this.knob(), t = e.pointerType === 'mouse' ? 26 : 40; return Math.hypot(q[0] - k[0], q[1] - k[1]) < t; };
    c.addEventListener('pointerdown', e => { if (e.button || !hit(e)) return; this.held = e.pointerId; c.setPointerCapture(e.pointerId); e.preventDefault(); }); c.addEventListener('touchstart', e => { const t = e.touches[0]; if (hit({ clientX: t.clientX, clientY: t.clientY })) e.preventDefault(); }, { passive: false }); c.addEventListener('pointermove', e => { if (this.held === e.pointerId) set(e); else if (e.pointerType === 'mouse') { const h = hit(e); c.style.cursor = h ? 'nwse-resize' : ''; if (h !== this.hot) { this.hot = h; this.again(); } } }); for (const k of ['pointerup', 'pointercancel', 'lostpointercapture']) c.addEventListener(k, () => { this.held = undefined; });
  }
  knob() { const z = this.p[this.i], q = z.r * (1 - Math.SQRT1_2); return [this.O[0] + (22 + q) * this.s, this.O[1] - (58 - q) * this.s]; }
  go(i) { this.i = i; this.slider.value = i; const z = this.p[i]; put('#radiusv', `${z.r} mm`); put('#life', count(z.life)); put('#lifeu', z.life >= 9e9 ? 'expected at this load' : 'load cycles until 1 in 100 has cracked'); put('#peak', `${Math.round(z.peak)} MPa`); $('.alt', this.box).href = `app.html#example=bracket&radius=${z.r}&life=on`; this.slider.setAttribute('aria-valuetext', `${z.r} millimetres: ${z.life >= 9e9 ? 'no limit' : said(+z.life.toPrecision(3)) + ' load cycles'}`); document.querySelectorAll('#lives .dot').forEach((c, k) => c.classList.toggle('now', k === i)); this.again(); }
  layout() { if (!this.p) return; const side = this.w < 560 ? 26 : 46; this.s = Math.min((this.w - side - 14) / 104, (this.h - 60) / 88); this.O = [side + (this.w - side - 14 - 104 * this.s) / 2, (this.h + 80 * this.s) / 2 - 12]; }
  draw() {
    const x = this.clear(), z = this.p[this.i], s = this.s, O = this.O, M = [s, 0, 0, -s], at = (a, b) => [O[0] + a * s, O[1] - b * s], D = 30; x.strokeStyle = C.dimline; x.lineWidth = 1; x.setLineDash([5, 4]); outline(x, z.m, z.loops, M, O, 0); x.stroke(); x.setLineDash([]);
    x.strokeStyle = C.ink; x.save(); x.translate(...at(0, 40)); x.rotate(Math.PI / 2); x.lineWidth = 2; ground(x, -47 * s, 47 * s, 0, 9, 7); x.restore(); paint(x, this.w, this.h, this.dpr, [{ m: z.m, M, O, D, R: [0, 300], ramp: 'stress' }]); outline(x, z.m, z.loops, M, O, D); x.strokeStyle = C.ink; x.lineWidth = 1.5; x.stroke();
    const h = at(82, 69), dy = 4 * s; x.fillStyle = x.strokeStyle = C.ink; arrow(x, [h[0], h[1] + dy], [h[0], h[1] + dy + 23 * s], 2.4, 13); x.font = `650 16px ${FONT}`; x.textAlign = 'center'; x.textBaseline = 'top'; x.fillText('2,000 N', h[0], h[1] + dy + 24.5 * s);
    // the radius as a dimension, with its arrow on the arc, to be dragged
    const k = this.knob(), q = [k[0] + 17 * s, k[1] + 17 * s]; x.lineWidth = 1.5; arrow(x, q, k, 1.5, 11); x.beginPath(); x.moveTo(...q); x.lineTo(q[0] + 34, q[1]); x.stroke(); x.textAlign = 'left'; x.textBaseline = 'bottom'; x.font = `650 18px ${FONT}`; x.fillText(`R ${z.r}`, q[0] + 5, q[1] - 2); x.beginPath(); x.arc(...k, this.held !== undefined || this.hot ? 9 : 7, 0, 7); x.fillStyle = C.mark; x.fill(); x.stroke(); return false;
  }
  chart() {
    const v = $('#lives'), W = v.clientWidth || 360, H = v.clientHeight || 230, L = 74, R = 14, T = 14, B = 34, X = r => L + (r - 2) / 10 * (W - L - R), lo = 4.9, hi = 6.3, ever = T + 8, Y = l => l >= 9e9 ? ever : H - B - (Math.log10(l) - lo) / (hi - lo) * (H - B - T - 34), P = this.p; v.setAttribute('viewBox', `0 0 ${W} ${H}`); const row = (y, t) => `<path class="g" d="M${L} ${y}H${W - R}"/><text x="${L - 10}" y="${y}" text-anchor="end" dominant-baseline="central">${t}</text>`, cut = P.findIndex(p => p.life >= 9e9), line = l => l.map((p, i) => `${i ? 'L' : 'M'}${X(p.r).toFixed(1)} ${Y(p.life).toFixed(1)}`).join('');
    v.innerHTML = row(ever, 'no limit') + row(Y(1e6), '1 million') + row(Y(3e5), '300,000') + row(Y(1e5), '100,000') + [2, 4, 6, 8, 12].map(r => `<text x="${X(r) + (r === 12 ? 8 : 0)}" y="${H - 8}" text-anchor="${r === 12 ? 'end' : 'middle'}">${r}${r === 12 ? ' mm' : ''}</text>`).join('') + `<path class="l" d="${line(P.slice(0, cut))}"/><path class="l up" d="M${X(P[cut - 1].r)} ${Y(P[cut - 1].life)}L${X(P[cut].r)} ${ever}"/><path class="l" d="${line(P.slice(cut))}"/>` + P.map((p, i) => `<circle class="dot${i === this.i ? ' now' : ''}" cx="${X(p.r)}" cy="${Y(p.life)}" r="4.5"/>`).join(''); v.onclick = e => { const r = v.getBoundingClientRect(), a = (e.clientX - r.left) * W / r.width; let b = 0; P.forEach((p, i) => { if (Math.abs(X(p.r) - a) < Math.abs(X(P[b].r) - a)) b = i; }); this.go(b); };
  }
}

// ---- the flag: one swing at each of five speeds of the oil, or the shape it rests in
class Flag extends Scene {
  init(d) {
    const t = d.get('t'), x = d.get('x'), y = d.get('y'), r = d.get('r'), soft = e => r[e] === d.soft; this.d = d; this.c = d.get('c'); this.oil = mesh(t, x, y, e => !soft(e)); this.cloth = mesh(t, x, y, soft); this.cloth.d = this.oil.d; this.loops = rims(t.filter((_, i) => soft(Math.floor(i / 6))));
    this.runs = d.runs.map((q, i) => { const o = { ...q, B: Object.fromEntries(Object.entries(q.mix).map(([k, c]) => [k, c.map((_, j) => d.get(`${i}${k}${j}`))])) }; if (q.round) { this.set(o, 0); o.past = Array.from({ length: 9 }, (_, j) => { this.set(o, j / 9); return this.loops.map(l => l.map(n => [x[n] + this.oil.d[2 * n], y[n] + this.oil.d[2 * n + 1]])); }); } return o; });
    this.ph = .1; this.play = !still.matches; const s = this.slider = $('#oil'), b = $('#wave'); this.i = +s.value; s.addEventListener('input', () => { this.i = +s.value; this.tell(); this.again(true); }); b.addEventListener('click', () => { this.play = !this.play; this.tell(); this.again(); }); this.tell();
  }
  tell() { const q = this.runs[this.i], w = (q.swing[1] - q.swing[0]) / 2, b = $('#wave'); put('#oilv', `${q.U.toFixed(2)} m/s`); put('#f-tip', q.round ? `±${w.toFixed(1)} mm` : 'still'); put('#f-rate', q.round ? (1 / q.round).toFixed(1) : '0'); put('#f-drag', `${(q.drag * 1000).toFixed(0)} mN`); this.slider.setAttribute('aria-valuetext', `${q.U.toFixed(2)} metres a second: ${q.round ? 'the flag swings' : 'the flag hangs still'}`); b.textContent = this.play ? 'Pause' : 'Play'; b.disabled = !q.round; }
  set(q, ph) {      // the shapes stored for this speed, mixed for this moment of the swing
    const { oil, cloth, c } = this, F = q.round ? this.d.frames : 1, a = ph * F, i = Math.floor(a) % F, j = (i + 1) % F, r = a % 1, add = (k, out, at, n) => q.B[k].forEach((b, m) => { const w = lerp(q.mix[k][m][i], q.mix[k][m][j], r); for (let e = 0; e < n; e++) out[at(e)] += w * b[e]; });
    oil.d.fill(0); oil.v.fill(0); cloth.v.fill(0); add('ux', oil.d, e => 2 * e, oil.n); add('uy', oil.d, e => 2 * e + 1, oil.n); add('speed', oil.v, e => e, oil.n); add('svm', cloth.v, e => c[e], c.length);
  }
  layout() { const wall = this.wall = this.w < 700 ? 16 : 26; this.s = Math.max(this.w / 140, (this.h - 2 * wall) / 41); this.h0 = (this.h + 41 * this.s) / 2; }
  draw(dt) {
    const q = this.runs[this.i], x = this.clear(), s = this.s, M = [s, 0, 0, -s], O = [clamp(this.w / 2 - 36 * s, this.w - 140 * s, 0), this.h0], at = p => [O[0] + p[0] * s, O[1] - p[1] * s], end = Math.min(this.w, O[0] + 140 * s); if (this.play && q.round) this.ph = (this.ph + dt / q.round / SLOW) % 1; this.set(q, this.ph);
    paint(x, this.w, this.h, this.dpr, [{ m: this.oil, M, O, D: 1, R: [0, 720], ramp: 'flow', fresh: true }, { m: this.cloth, M, O, D: 1, R: [0, 1.4], ramp: 'heat', fresh: true }]);
    x.strokeStyle = '#fff'; x.lineWidth = 1; x.globalAlpha = .5; for (const g of q.past || []) { x.beginPath(); for (const l of g) { l.forEach((p, i) => x[i ? 'lineTo' : 'moveTo'](...at(p))); x.closePath(); } x.stroke(); } x.globalAlpha = 1; x.lineWidth = 1.5; outline(x, this.oil, this.loops, M, O, 1); x.stroke();
    x.strokeStyle = C.ink; x.lineWidth = 2; ground(x, O[0], end, this.h0 + 1, 9, 7); x.save(); x.scale(1, -1); ground(x, O[0], end, 41 * s - this.h0 + 1, 9, 7); x.restore(); const c = at([20, 20]); x.beginPath(); x.arc(...c, 5 * s, 0, 7); x.fillStyle = C.paper; x.fill(); x.stroke();
    return this.play && !!q.round;
  }
}

// ---- start
const all = [new Letters('#letters', 'letters', '0px'), new Planes('#planes', 'bar'), new Breeze('#breeze', 'post'), new Corner('#corner', 'corner'), new Flag('#flag', 'flag')];
const repaint = () => { C = ink(); for (const s of all) s.again(); }; matchMedia('(prefers-color-scheme:dark)').addEventListener('change', repaint); new MutationObserver(repaint).observe(document.documentElement, { attributeFilter: ['data-theme'] }); document.fonts?.ready.then(repaint);
// someone who has drawn something here before goes back to it
try { const m = JSON.parse(localStorage.getItem('multiplane')); if (m?.sketch && !m.example && Object.keys(m.sketch.curves || {}).length) { const b = $('#start'); b.href = 'app.html'; b.textContent = m.name && m.name !== 'Untitled' ? `Carry on with “${m.name.length > 28 ? m.name.slice(0, 27).trim() + '…' : m.name}”` : 'Carry on with your drawing'; $('#fresh').hidden = false; } } catch { }
// fetches the app quietly, so that it opens at once and may use several cores
if ('serviceWorker' in navigator && window === top && !navigator.connection?.saveData) { const go = () => setTimeout(() => navigator.serviceWorker.register('sw.js').catch(() => { }), 1500); document.readyState === 'complete' ? go() : addEventListener('load', go, { once: true }); }
globalThis.front = { scenes: all };
