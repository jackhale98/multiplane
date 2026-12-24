// A bent plate seen at an angle, like an axonometric on the board: the result in colour on both faces, the thickness
// as a rim, ink along every edge. The flat page is the same view seen straight on.
const VS = `#version 300 es
in vec2 p; in vec3 d, e; in float v, w, h; in vec3 b; in vec2 s, t; uniform mat3 M; uniform vec2 C, S; uniform vec3 T; uniform float D, X, F, R; out float f; out vec3 c; out vec3 n;
void main(){ vec3 u=mix(d,e,X)*D; vec2 g=mix(s,t,X)*D; vec3 q=M*vec3(p+u.xy-C,u.z+F*h); gl_Position=vec4((q.xy*T.x+T.yz)/S*2.-1.,-q.z/R,1); f=mix(v,w,X); c=b; n=M*vec3(-g,1.); }`;
const LOOK = `uniform vec2 R2; uniform float B; uniform sampler2D L; vec3 paint(float f){ float t=clamp((f-R2.x)/max(R2.y-R2.x,1e-30),0.,1.), u=t; if(B>0.) u=(min(floor(t*B),B-1.)+.5)/B; return texture(L,vec2(u*.996+.002,.5)).rgb; }`;
const FS = `#version 300 es
precision highp float; in float f; in vec3 c, n; ${LOOK} uniform float N; uniform vec4 K; out vec4 o;
void main(){ if(f>1e29) discard; vec3 k=paint(f); if(B>0.){ float s=clamp((f-R2.x)/max(R2.y-R2.x,1e-30),0.,1.)*B, w=fwidth(s), e=abs(fract(s-.5)-.5)/max(w,1e-6); if(s>.02&&s<B-.02) k*=mix(.78,1.,clamp(e,0.,1.)); }
 if(N>0.){ vec3 a=c/max(fwidth(c),vec3(1e-6)); k=mix(K.rgb,k,1.-N*(1.-clamp(min(a.x,min(a.y,a.z)),0.,1.))); }
 vec3 m=normalize(n); m*=m.z<0.?-1.:1.; o=vec4(k*(.8+.24*max(0.,dot(m,normalize(vec3(-.5,.62,.6))))),1); }`;
const RV = `#version 300 es
in vec3 q; in float v; out float f; void main(){ gl_Position=vec4(q,1); f=v; }`;
const RF = `#version 300 es
precision highp float; in float f; ${LOOK} uniform vec4 K; out vec4 o; void main(){ if(K.a>0.){ o=vec4(K.rgb*K.a,K.a); return; } if(f>1e29) discard; o=vec4(paint(f)*.66,1); }`;
const rgb = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16) / 255);

// where the eye is: turned about the axis out of the page, and raised from the edge (0) to straight above (90 degrees)
export const START = { turn: -.5, rise: .6 };
export function eye(turn, rise) { const [c, s, a, b] = [Math.cos(turn), Math.sin(turn), Math.sin(rise), Math.cos(rise)]; return [c, s * a, -s * b, -s, c * a, -c * b, 0, b, a]; }      // columns
export const see = (M, x, y, z) => [M[0] * x + M[3] * y + M[6] * z, M[1] * x + M[4] * y + M[7] * z, M[2] * x + M[5] * y + M[8] * z];

export class Sheet {
  constructor(field) {
    this.f = field; const g = this.g = field.g; if (!g) return; const sh = (t, s) => { const o = g.createShader(t); g.shaderSource(o, s); g.compileShader(o); if (!g.getShaderParameter(o, g.COMPILE_STATUS)) throw new Error(g.getShaderInfoLog(o)); return o; };
    const make = (v, f, A, U) => { const p = g.createProgram(); g.attachShader(p, sh(g.VERTEX_SHADER, v)); g.attachShader(p, sh(g.FRAGMENT_SHADER, f)); g.linkProgram(p); return { p, a: Object.fromEntries(A.map(k => [k, g.getAttribLocation(p, k)])), u: Object.fromEntries(U.map(k => [k, g.getUniformLocation(p, k)])) }; };
    this.face = make(VS, FS, ['p', 'd', 'e', 'v', 'w', 'h', 'b', 's', 't'], ['M', 'C', 'S', 'T', 'D', 'X', 'F', 'R', 'R2', 'B', 'L', 'N', 'K']); this.rim = make(RV, RF, ['q', 'v'], ['R2', 'B', 'L', 'K']); this.buf = g.createBuffer();
  }
  // the edges of the plate and the lines between regions, found once from the mesh. thick: mm, by region
  set(A, thick) {
    if (this.A === A) return; this.A = A; const { x, y, region: r } = A, n = r.length, at = new Map(), here = e => r[e] >= 0 && !Number.isNaN(A.uz[e * 6]), key = i => `${Math.round(x[i] * 1e5)},${Math.round(y[i] * 1e5)}`; this.half = Float32Array.from(r, i => i >= 0 ? thick[i] / 2 : 0); this.lines = [];
    for (let e = 0; e < n; e++) if (here(e)) for (const [a, b, m] of [[0, 1, 3], [1, 2, 4], [2, 0, 5]]) { const i = e * 6, k = [key(i + a), key(i + b)].sort().join(' '), q = at.get(k); q ? q.b = e : at.set(k, { n: [i + a, i + m, i + b], a: e, b: -1 }); }
    for (const q of at.values()) if (q.b < 0) this.lines.push([...q.n, this.half[q.a], this.half[q.a], 1]); else if (r[q.a] !== r[q.b]) { const [s, t] = [this.half[q.a], this.half[q.b]]; this.lines.push([...q.n, Math.max(s, t), s === t ? 0 : Math.min(s, t), s === t ? 0 : 2]); }
    this.most = Math.max(...this.half); this.f.up('h', this.f.expand((i, o, j) => { const e = Math.floor(i / 6); o[j] = this.half[e] * (here(e) ? 1 : .96); }, 1));      // a fluid stays put, a hair lower, so that a part drawn moving over it hides it
  }
  // o: M, C, s, X, Y (place on the page), h (height of the page), dpr, D (how much larger the movement is drawn), reach (depth), bands, range, mesh, ink
  draw(o) {
    const { g, f } = this, c = f.c; if (!g) return; const r = o.dpr, W = c.width, H = c.height, X = f.M ? f.mix : 0; g.viewport(0, 0, W, H); g.clearColor(0, 0, 0, 0); g.clearDepth(1); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT); if (!f.n || !f.key) return;
    g.enable(g.DEPTH_TEST); g.depthFunc(g.LEQUAL); g.bindTexture(g.TEXTURE_2D, f.t); const T = [o.s * r, o.X * r, (o.h - o.Y) * r], look = u => { g.uniform2f(u.R2, ...(o.range || f.range)); g.uniform1f(u.B, o.bands || 0); }, F = this.face; g.useProgram(F.p); look(F.u); g.uniformMatrix3fv(F.u.M, false, o.M); g.uniform2f(F.u.C, ...o.C); g.uniform2f(F.u.S, W, H); g.uniform3f(F.u.T, ...T); g.uniform1f(F.u.D, o.D); g.uniform1f(F.u.X, X); g.uniform1f(F.u.R, o.reach); g.uniform1f(F.u.N, o.mesh ? .55 : 0); g.uniform4f(F.u.K, .05, .05, .08, 1);
    const on = []; for (const [k, w] of [['p', 2], ['d', 3], ['e', 3], ['v', 1], ['w', 1], ['h', 1], ['b', 3], ['s', 2], ['t', 2]]) { const a = F.a[k]; if (a < 0) continue; on.push(a); g.bindBuffer(g.ARRAY_BUFFER, f.b[f.M ? k : { e: 'd', w: 'v', t: 's' }[k] || k]); g.enableVertexAttribArray(a); g.vertexAttribPointer(a, w, g.FLOAT, false, 0, 0); }
    for (const s of [1, -1]) { g.uniform1f(F.u.F, s); g.drawArrays(g.TRIANGLES, 0, f.n * 12); } on.forEach(a => g.disableVertexAttribArray(a));
    // rim and ink are worked out here: there are few of them, and WebGL has no thick lines
    const { x, y } = this.A, val = f.values(), move = f.mover(), z = q => -q / o.reach, clip = q => [(q[0] * T[0] + T[1]) / W * 2 - 1, (q[1] * T[0] + T[2]) / H * 2 - 1, z(q[2])], side = [], ink = [], wide = o.wide * r, line = (p, q, k) => { let a = (q[0] - p[0]) * W, b = (q[1] - p[1]) * H; const l = Math.hypot(a, b) || 1; a /= l; b /= l; const nx = -b * k / W, ny = a * k / H, ex = a * k / W * .5, ey = b * k / H * .5, lift = .0025, P = [p[0] - ex, p[1] - ey, p[2] - lift], Q = [q[0] + ex, q[1] + ey, q[2] - lift]; for (const [v, d] of [[P, 1], [Q, 1], [P, -1], [Q, 1], [Q, -1], [P, -1]]) ink.push(v[0] + nx * d, v[1] + ny * d, v[2], 0); };
    for (const [a, m, b, h, low, rim] of this.lines) { const N = [a, m, b].map(i => { const u = move(i), P = [x[i] + u[0] * o.D - o.C[0], y[i] + u[1] * o.D - o.C[1], u[2] * o.D]; return [h, low, -low, -h].map(t => clip(see(o.M, P[0], P[1], P[2] + t))).concat([val(i)]); }); for (const [p, q] of [[N[0], N[1]], [N[1], N[2]]]) {
      const quad = (i, j) => { for (const [n, k] of [[p, i], [q, i], [p, j], [q, i], [q, j], [p, j]]) side.push(...n[k], n[4]); }; if (rim === 1) quad(0, 3); else if (rim === 2) { quad(0, 1); quad(2, 3); } line(p[0], q[0], wide); line(p[3], q[3], wide); if (rim === 2) { line(p[1], q[1], wide * .7); line(p[2], q[2], wide * .7); } } }
    const G = this.rim; g.useProgram(G.p); look(G.u); g.bindBuffer(g.ARRAY_BUFFER, this.buf); g.bufferData(g.ARRAY_BUFFER, join(side, ink), g.DYNAMIC_DRAW); for (const [k, w, at] of [['q', 3, 0], ['v', 1, 12]]) { g.enableVertexAttribArray(G.a[k]); g.vertexAttribPointer(G.a[k], w, g.FLOAT, false, 16, at); }
    g.uniform4f(G.u.K, 0, 0, 0, 0); g.drawArrays(g.TRIANGLES, 0, side.length / 4); g.enable(g.BLEND); g.blendFunc(g.ONE, g.ONE_MINUS_SRC_ALPHA); g.uniform4f(G.u.K, ...rgb(o.ink), 1); g.drawArrays(g.TRIANGLES, side.length / 4, ink.length / 4); g.disable(g.BLEND); g.disable(g.DEPTH_TEST); Object.values(G.a).forEach(a => g.disableVertexAttribArray(a));
  }
}
const join = (a, b) => { const o = new Float32Array(a.length + b.length); o.set(a); o.set(b, a.length); return o; };
