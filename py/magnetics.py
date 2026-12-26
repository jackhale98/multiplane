"""Magnetic fields: coils, magnets and iron, the open space around them, and over time the currents that a changing field induces.

The unknown is the vector potential. In a flat part it points out of the page: B = (dA/dy, -dA/dx). In a round part it runs
round the axis, and the unknown is a = A / r, which is smooth on the axis: B = (-r da/dz, 2 a + r da/dr).

Nothing outside the part is drawn, yet the field fills all of space. So the mesher adds the air around the part out to a
circle, and beyond that a ring that stands for everything else: distance R1 (R2 - R1) / (R2 - s) in real space is s in the
ring, so its outer edge is infinity. A field that fades as any power of distance is smooth in there. There is no box to choose.
"""
import math
import numpy as np
from ngsolve import *
import engine
from engine import EngineError, MM

MU0 = 4e-7 * math.pi; NU0 = 1 / MU0
AIR, FAR = "~air", "~far"
ORDER = 3; IRON = 6


# ------------------------------------------------------------------ the space around the part
def straight(s): return len(s["pts"]) == 2


def surround(job):
    """Segments that close off the air around the drawing. Cuts it at mirror lines and, for a round part, at the axis."""
    segs, axi = job["segs"], job["mode"] == "axi"; P = np.array([p for s in segs for p in s["pts"]], float); lo, hi = P.min(0), P.max(0); size = float(np.hypot(*(hi - lo))); tol = 1e-6 * size
    lines = [dict(p=np.zeros(2), d=np.array([0.0, 1.0]), way="axis")] if axi else []
    side = lambda L, q: L["d"][0] * (np.atleast_2d(q)[:, 1] - L["p"][1]) - L["d"][1] * (np.atleast_2d(q)[:, 0] - L["p"][0])
    for b in job["bcs"]:
        if b["kind"] != "mirror": continue
        for s in (s for s in segs if s["id"] in b["edges"]):
            if not straight(s): raise EngineError("mirror", "A mirror line must be a straight edge.", edges=[s["id"]])
            a, c = np.array(s["pts"][0], float), np.array(s["pts"][-1], float); d = (c - a) / np.linalg.norm(c - a); same = [L for L in lines if abs(side(L, a)[0]) < tol and abs(side(L, c)[0]) < tol]
            if same and same[0]["way"] == "axis": continue
            if same and (same[0]["way"], same[0]["eway"]) != (b["way"], b.get("eway", "along")): raise EngineError("mirror", "Two different kinds of mirror are set on the same line. Keep one.", edges=[s["id"]])
            if same: same[0]["edges"].append(s["id"]); continue
            lines.append(dict(p=a, d=d, way=b["way"], eway=b.get("eway", "along"), edges=[s["id"]]))
    for L in lines:      # the part lies on the left of every line
        v = side(L, P)
        if v.max() > tol and v.min() < -tol: raise EngineError("mirror", "The part lies on both sides of the mirror line. Draw only one side of it.", edges=L.get("edges"))
        if v.min() < -tol: L["d"] = -L["d"]
    if len(lines) > 2: raise EngineError("mirror", "At most two mirror lines can be used." if not axi else "A round part can have one mirror line, across its axis.", edges=lines[-1].get("edges"))
    mid = (lo + hi) / 2
    if len(lines) == 2:
        A = np.array([lines[0]["d"], -lines[1]["d"]]).T
        if abs(np.linalg.det(A)) < 1e-6: raise EngineError("mirror", "Two mirror lines must meet at a point.", edges=lines[1].get("edges"))
        c = lines[0]["p"] + lines[0]["d"] * np.linalg.solve(A, lines[1]["p"] - lines[0]["p"])[0]
    elif lines: L = lines[0]; c = L["p"] + L["d"] * float(np.dot(mid - L["p"], L["d"]))
    else: c = mid
    R1 = 1.3 * float(np.hypot(*(P - c).T).max()); R2 = 2 * R1; out = []; key = lambda q: (float(q[0]), float(q[1]))
    on = lambda s: next((L for L in lines if straight(s) and np.abs(side(L, s["pts"])).max() < tol), None)
    ends = np.array([p for s in segs for p in (s["pts"][0], s["pts"][-1])], float)
    for i, L in enumerate(lines):
        t = lambda q: float(np.dot(np.asarray(q, float) - c, L["d"])); at = {round(t(q), 9): key(q) for q in ends[np.abs(side(L, ends)) < tol]}
        way = 0 if len(lines) == 1 else 1 if side(lines[1 - i], c + L["d"])[0] > 0 else -1      # both ways from the centre, or one
        for r in (R1, R2):
            for g in ((-1, 1) if way == 0 else (way,)): at[round(g * r, 9)] = key(c + g * r * L["d"])
        if way: at.setdefault(0.0, key(c))
        q = sorted(k for k in at if way == 0 or k * way > -tol); have = [sorted((t(s["pts"][0]), t(s["pts"][-1]))) for s in segs if on(s) is L]
        for a, b in zip(q, q[1:]):
            m = (a + b) / 2
            if b - a < tol or any(u - tol < m < v + tol for u, v in have): continue
            out.append(dict(id=f"~{'along' if L['way'] == 'along' else 'cut'}{i}", pts=[at[a], at[b]], left=FAR if abs(m) > R1 else AIR, right=0))      # the inside is on the left
    if not lines: th = [0.0, 2 * math.pi]
    elif len(lines) == 1: a = math.atan2(lines[0]["d"][1], lines[0]["d"][0]); th = [a, a + math.pi]
    else:
        q = [L["d"] * (1 if side(lines[1 - i], c + L["d"])[0] > 0 else -1) for i, L in enumerate(lines)]; a, b = (math.atan2(d[1], d[0]) for d in q); th = [a, b] if (b - a) % (2 * math.pi) < math.pi else [b, a]
        th[1] = th[0] + (th[1] - th[0]) % (2 * math.pi)
    corner = {}      # the arcs must end exactly on the points of the lines
    for s in out:
        for p in s["pts"]: corner[(round(p[0], 6), round(p[1], 6))] = p
    fit = lambda p: corner.get((round(p[0], 6), round(p[1], 6)), key(p))
    n = max(1, math.ceil((th[1] - th[0]) / (math.pi / 2) - 1e-9)); da = (th[1] - th[0]) / n; pt = lambda r, a: c + r * np.array([math.cos(a), math.sin(a)])
    for r, l, g, k in ((R1, AIR, FAR, "~R1"), (R2, FAR, 0, "~R2")):
        for i in range(n):
            a = th[0] + i * da; e = th[0] if i == n - 1 and not lines else a + da; out.append(dict(id=k, pts=[fit(pt(r, a)), key(pt(r / math.cos(da / 2), a + da / 2)), fit(pt(r, e))], left=l, right=g))
    return dict(segs=out, lines=lines, c=c, R1=R1, R2=R2, arc=th[1] - th[0], void=[on(s) is not None for s in segs], open=not any(L["way"] == "along" for L in lines))


def gaps(job, sp):
    """Narrow strips of air between two edges, as (point, width). The field there decides the force, so the mesh must see them."""
    X, N, S = [], [], []; k = 0; L = 2 * sp["R1"]
    for s, v in zip(job["segs"], sp["void"]):
        if v or (s["left"] and s["right"]): continue
        p = [np.array(q, float) for q in s["pts"]]; n = int(np.clip(np.linalg.norm(p[-1] - p[0]) / L * 500, 4, 240)); u = (np.arange(n) + .5) / n; q = np.array([p[0] + (p[-1] - p[0]) * a for a in u]) if len(p) == 2 else None
        if q is None: w = np.dot(p[1] - p[0], p[2] - p[0]); w = w / np.linalg.norm(p[1] - p[0]) / max(np.linalg.norm(p[2] - p[0]), 1e-300) * 1.0; b = np.c_[(1 - u) ** 2, 2 * u * (1 - u) * w, u ** 2]; q = b @ np.array(p) / b.sum(1)[:, None]
        t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; m = np.c_[t[:, 1], -t[:, 0]] * (1 if s["left"] else -1)      # out of the region, into the air
        X.append(q); N.append(m); S.append(np.full(n, k)); k += 1
    if not X: return []
    X, N, S = np.vstack(X), np.vstack(N), np.concatenate(S); out = []
    for i in range(0, len(X), 400):
        d = X[None] - X[i:i + 400, None]; r = np.hypot(d[..., 0], d[..., 1]) + 1e-300; face = ((d * N[i:i + 400, None]).sum(2) > .8 * r) & ((d * N[None]).sum(2) < -.8 * r) & (S[None] != S[i:i + 400, None]); r[~face] = 1e300; j = r.argmin(1); g = r[np.arange(len(j)), j]
        for a in np.flatnonzero(g < .12 * L): out.append(((X[i + a] + X[j[a]]) / 2, float(g[a]))); sp.setdefault("pairs", []).append((X[i + a], X[j[a]]))
    return out


CORNER = 5.0
def corners(job, h, own=None):
    """Corners of iron and magnets that stick out into the air, as (point, triangle size). The field is sharpest there, and much of the force sits there."""
    dom = job["domains"]; pm = (job.get("magnetics") or {}).get("magnets", {}); own = own or (lambda k: bool(k) and (dom[k - 1]["id"] in pm or bool(dom[k - 1]["mat"].get("bh")) or dom[k - 1]["mat"].get("mur") not in (None, 1, 1.0))); at = {}
    for s in job["segs"]:
        p = [np.array(q, float) for q in s["pts"]]
        if own(s["left"]) == own(s["right"]): continue
        for a, b in ((p[0], p[1]), (p[-1], p[-2])): at.setdefault((round(a[0], 6), round(a[1], 6)), []).append(((b - a) / np.linalg.norm(b - a), float(np.linalg.norm(p[-1] - p[0]))))
    return [(np.array(k), min(h, *(l for _, l in v)) / CORNER) for k, v in at.items() if len(v) == 2 and v[0][0] @ v[1][0] > -.94]      # turns by more than 20 degrees


# ------------------------------------------------------------------ iron
def steel(pts):
    """H for a given B from measured points, as (spline, last B of the data)."""
    B, H, last = curve(pts); return BSpline(2, [0.0] + B.tolist(), H.tolist()), last


def curve(pts):
    """The points of a smooth curve through the data that never turns back, then as air once the iron is full. As (B, H, last B of the data)."""
    q = np.array(sorted((float(b), float(h)) for b, h in pts)); q = q[q[:, 0] > 0]; b, h = np.r_[0, q[:, 0]], np.r_[0, q[:, 1]]
    if len(q) < 2 or (np.diff(b) <= 0).any() or (np.diff(h) <= 0).any(): raise EngineError("bh", "A magnetisation curve needs at least two points, and B must rise with H.")
    s = np.diff(h) / np.diff(b); w1, w2 = 2 * np.diff(b)[1:] + np.diff(b)[:-1], np.diff(b)[1:] + 2 * np.diff(b)[:-1]; m = np.r_[s[0], (w1 + w2) / (w1 / s[:-1] + w2 / s[1:]), max(s[-1], 1.0)]      # Fritsch and Butland: keeps it rising
    B = np.unique(np.concatenate([np.linspace(b[i], b[i + 1], 9) for i in range(len(s))])); i = np.clip(np.searchsorted(b, B, "right") - 1, 0, len(s) - 1); d = np.diff(b)[i]; t = (B - b[i]) / d
    H = (1 + 2 * t) * (1 - t) ** 2 * h[i] + t * (1 - t) ** 2 * d * m[i] + t * t * (3 - 2 * t) * h[i + 1] + t * t * (t - 1) * d * m[i + 1]
    return np.r_[B, b[-1] + np.array([1.0, 60.0])], np.r_[H, h[-1] + NU0 * np.array([1.0, 60.0])], float(b[-1])


def places(V):
    """Where each unknown sits. Some cubic shape functions average to zero, so it is the centre of their square that counts."""
    u, v = V.TnT(); out = []
    for c in (CF(1), x, y):
        M = BilinearForm(c * u * v * dx).Assemble(); a, col, row = (np.asarray(q) for q in M.mat.CSR()); row = row.astype(np.intp); at = np.repeat(np.arange(len(row) - 1), np.diff(row)); on = at == col; d = np.zeros(len(row) - 1); d[at[on]] = a[on]; out.append(d)
    return np.c_[out[1] / out[0], out[2] / out[0]]


class Memory:
    """What makes a field slow to change. In a solid conductor the current is J = -s (dA/dt + e): e is the same all over a piece and
    makes its net current what it has to be, nothing for a loose piece and the coil's current for a solid bar. A coil fed with a
    voltage takes a current that depends on how fast its flux grows. Both add a term of rank one per piece to the equations, which
    is put in after the factorisation. A here is the whole potential, that of the field from outside included."""
    def __init__(self, F):
        self.F = F; r = self.r = F.r; mesh, w, V = r.mesh, r.w, F.V; u, v = V.TnT(); ax = x if r.axi else CF(1); g = 1 / x if r.axi else CF(1); self.k = k = 2 * math.pi if r.axi else r.job["thickness"] * MM; T0 = self.T0 = CF(float(r.job.get("Tref", 20))) if F.warm is None else F.warm; sig = self.sig = {d: r.expr(r.dom[d]["mat"]["sigma"], T0) for d in F.eddy}; self.solves = 0
        self.M = BilinearForm(V); self.M += 0 * x * u * v * dx
        if F.eddy: self.M += (mesh.MaterialCF(sig, default=0) * ax * ax * u * v * w) * dx(definedon=r.mats(F.eddy))
        solid = {p["region"]: (i, F.turn * p["way"]) for i, c in enumerate(F.coils) if c.get("solid") for p in c["parts"] if p["region"] in F.eddy}; loose = [] if r.axi else [g_ for g_ in r.bodies([d for d in F.eddy if d not in solid]) if not any(F.on_along(e) for e in r.seg if r.edge_sides(e) & set(g_))]
        self.bits = []
        for ids, own in [([d], q) for d, q in solid.items()] + [(g_, None) for g_ in loose]:
            sg = mesh.MaterialCF({d: sig[d] for d in ids}, default=0); D = dx(definedon=r.mats(ids)); self.bits.append(dict(ids=ids, form=LinearForm(sg * g * ax * v * w * D), size=sg * g * g * w * D, own=own, e=Parameter(0.0)))
        # the potential of an even field from outside, where it matters
        ids = sorted({*F.eddy, *(p["region"] for c in F.coils if c.get("U") is not None for p in c["parts"])}); self.out = []; cx, cy = np.array(F.space["c"]) * MM
        for f in ((CF(0), CF(.5)) if r.axi else (y - cy, -(x - cx))):
            q = GridFunction(V)
            if ids and F.winds: q.Set(f, definedon=r.mats(ids))
            self.out.append(q.vec.FV().NumPy().copy())
        self.weigh(); self.Yd = GridFunction(V); self.Je = self.density(self.Yd, [b["e"] for b in self.bits])
        self.heat = (r.on["heat"] or F.hard) and bool(F.eddy); self.L = L2(mesh, order=2, definedon=r.mats(F.eddy)) if self.heat else None; self.Q = GridFunction(self.L) if self.heat else None; self.qq = mesh.MaterialCF({d: j * j / sig[d] for d, j in self.Je.items()}, default=0)
        self.tmp, self.t2 = self.M.mat.CreateColVector(), self.M.mat.CreateColVector(); self.held = None; self.N = None; self.free = np.zeros(V.ndof, bool); self.free[F.S.idx] = True

    def density(self, rate, e):
        """The current in every solid conductor for a field that changes at this rate."""
        ax, g = (x, 1 / x) if self.r.axi else (CF(1), CF(1)); o = {d: -self.sig[d] * (ax * rate + q * g) for b, q in zip(self.bits, e) for d in b["ids"]}; o.update({d: -self.sig[d] * ax * rate for d in self.F.eddy if d not in o}); return o

    def weigh(self):
        """Everything that depends on how well the metal conducts."""
        F, r, k, T0 = self.F, self.r, self.k, self.T0; mesh, w = r.mesh, r.w; self.M.Assemble()
        for b in self.bits: b["m"] = b["form"].Assemble().vec.FV().NumPy().copy(); b["s"] = float(Integrate(b["size"], mesh))
        self.W, self.R, self.volt = [], {}, []
        for i, c in enumerate(F.coils):
            mine = [b for b in self.bits if b["own"] and b["own"][0] == i]
            if mine: W = sum(k * b["own"][1] / b["s"] * b["m"] for b in mine); R = k * k * sum(1 / b["s"] for b in mine)
            else:
                W = F.winding(c); ids = [p["region"] for p in c["parts"]]; have = all(r.dom[d]["mat"].get("sigma") not in (None, 0) for d in ids)
                R = float(Integrate(mesh.MaterialCF({d: F.wound[d] ** 2 / c["fill"] / r.expr(r.dom[d]["mat"]["sigma"], T0) for d in ids}, default=0) * w * dx(definedon=r.mats(ids)), mesh)) if have else 0.0
            if c.get("U") is not None:
                if not R: raise EngineError("coil", "A coil fed with a voltage needs a material that conducts, because its resistance decides the current.", regions=[p["region"] for p in c["parts"]])
                if F.loose and F.nets[c["id"]]: raise EngineError("coil", "A coil fed with a voltage needs its return side in the drawing, or a mirror line the field runs along.", regions=[p["region"] for p in c["parts"]])
                self.volt.append(i)
            self.W.append(W); self.R[c["id"]] = R + float(c.get("Rx") or 0)
        self.ranks = [(b["m"], -1 / b["s"]) for b in self.bits] + [(self.W[i], 1 / self.R[F.coils[i]["id"]]) for i in self.volt]
        # what each current and each part of the outside field adds to the loads
        def one(I, o, net=0.0): F.feed(I, o); F.netp.Set(net); F.ff.Assemble(); return F.ff.vec.FV().NumPy().copy()
        z = [0.0] * len(F.coils); self.base = one(z, (0, 0)); sheet = one(z, (0, 0), 1.0) - self.base if F.loose else 0 * self.base; self.feeds = [W + F.nets[c["id"]] * sheet for W, c in zip(self.W, F.coils)]; self.winds = [one(z, o) - self.base if F.winds else 0 * self.base for o in ((1, 0), (0, 1))]

    def lift(self, o): return o[0] * self.out[0] + o[1] * self.out[1]

    def mass(self, v):
        self.tmp.FV().NumPy()[:] = v; self.t2.data = self.M.mat * self.tmp; q = self.t2.FV().NumPy().copy()
        for z, c in self.ranks: q += c * float(z @ v) * z
        return q

    def change(self, vec): return vec + self.up - self.before
    def pull(self, vec): return self.mass(self.change(vec)) / self.h
    def energy(self, vec): d = self.change(vec); return .5 * float(d @ self.mass(d)) / self.h

    def solve(self, mat, g, renew=False):
        S = self.F.S; self.solves += 1
        if renew or self.held != self.h:
            if self.N is None: self.N = self.M.mat.CreateMatrix()
            self.N.AsVector().data = mat.AsVector() + (1 / self.h) * self.M.mat.AsVector(); d = S.solve(self.N, g); self.held = self.h
            if self.ranks: self.Z = np.array([S.again(z) for z, _ in self.ranks]); z = np.array([z[S.idx] for z, _ in self.ranks]); self.zz = z; self.cap = np.linalg.inv(np.diag([self.h / c for _, c in self.ranks]) + z @ self.Z.T)
        else: d = S.again(g)
        return d - (self.cap @ (self.zz @ d)) @ self.Z if self.ranks else d

    def begin(self, y0):
        F, c = self.F, self.r.clock; self.y0 = y0; big = 0.0; self.nv = self.r.mesh.nv
        for q, f in zip(F.coils, self.feeds): big += (c.top(q["U"]) / self.R[q["id"]] if q.get("U") is not None else c.top(q["amps"])) * float(np.abs(F.S.again(f)).max())
        big += sum(c.top(q) * float(np.abs(a).max()) for q, a in zip(F.gust, self.out)); self.floor = max(.02 * big, 1e-6 * float(np.abs(y0).max()), 1e-300); self.seen = 0.0; self.lost = [np.zeros(self.L.ndof if self.heat else 1)]; self.sq = [np.zeros(len(F.coils))]; self.sum = [self.lost[0].copy(), self.sq[0].copy()]

    def amps(self, rate):      # of every coil, now
        c = self.r.clock; return [(c.value(q["U"]) - float(self.W[i] @ rate)) / self.R[q["id"]] if q.get("U") is not None else c.value(q["amps"]) for i, q in enumerate(self.F.coils)]

    def volts(self, i): q = self.F.coils[i]; return self.R[q["id"]] * q["I"] + float(self.W[i] @ self.Yd.vec.FV().NumPy())

    def show(self, rate, I):
        self.Yd.vec.FV().NumPy()[:] = rate
        for b in self.bits: b["e"].Set(-(float(b["m"] @ rate) + (self.k * b["own"][1] * I[b["own"][0]] if b["own"] else 0)) / b["s"])

    def stage(self, before, h, t, guess):
        F, c = self.F, self.r.clock; c.set(t); o = [c.value(q) for q in F.gust]; I = [0.0 if q.get("U") is not None else c.value(q["amps"]) for q in F.coils]; F.feed(I, o); fv = self.base + o[0] * self.winds[0] + o[1] * self.winds[1]
        for i, (q, f) in enumerate(zip(F.coils, self.feeds)): fv = fv + (c.value(q["U"]) / self.R[q["id"]] if q.get("U") is not None else I[i]) * f
        self.before, self.h, self.up = before, h, self.lift(o); vec = F.A.vec.FV().NumPy(); vec[:] = guess - self.up; vec[~self.free] = 0
        try: F.settle(fv, self)
        except FloatingPointError: self.held = None; raise
        return vec + self.up

    def judge(self, err, u):
        self.seen = max(self.seen, float(np.abs(u - self.y0)[:self.nv].max())); d = np.zeros(len(err)); d[self.F.S.idx] = self.solve(None, self.mass(err) / self.held); return float(np.abs(d[:self.nv]).max()) / max(self.seen, self.floor) / self.r.clock.tol

    def each(self, t, h, parts, want):
        """Add up what a step turns into heat, and note the sum at the moments that are kept."""
        c = self.r.clock; a, b = 0 * self.sum[0], 0 * self.sum[1]
        for g, s, k in parts:
            c.set(t + s * h); I = self.amps(k); b += g * h * np.square(I)
            if self.heat: self.show(k, I); self.Q.Set(self.qq); a += g * h * self.Q.vec.FV().NumPy()
        for q in want: s = min(1.0, (q - t) / h); self.lost.append(self.sum[0] + s * a); self.sq.append(self.sum[1] + s * b)
        self.sum = [self.sum[0] + a, self.sum[1] + b]


class Field:
    ac = None; warm = None; hard = False      # see swing.py: currents that alternate, averaged over a swing, the temperature they feel, and whether solid iron saturates in them
    def __init__(self, run):
        r = self.r = run; m = r.job.get("magnetics") or {}; self.coils, self.magnets, self.outside = m.get("coils", []), m.get("magnets", {}), m.get("outside", (0, 0)); self.space = r.mesh._space; mesh = r.mesh
        self.area = {d: float(Integrate(CF(1) * dx(definedon=r.mats([d])), mesh)) for d in r.dom}; self.all = "|".join([*r.dom, AIR]); self.near = mesh.Materials(self.all); self.far = mesh.Materials(FAR)
        self.J = {}      # amps per square metre, out of the page. Round a round part the current runs along the angle, which on the drawn side points into the page
        self.turn = -1 if r.axi else 1; self.clock = r.clock; self.when = {c["id"]: c.get("I", 0.0) for c in self.coils}; self.wound = {p["region"]: self.turn * p["way"] * c["N"] / self.area[p["region"]] for c in self.coils for p in c["parts"]}; self.coils = [{**c, "I": self.amp(c), "amps": c.get("I", 0.0)} for c in self.coils]
        for c in self.coils:
            for p in c["parts"]: self.J[p["region"]] = self.wound[p["region"]] * c["I"]
        self.blow = self.outside if not r.clock else [r.clock.value(q) for q in m.get("outside", (0, 0))]; self.gust = m.get("outside", (0, 0)); self.outside = self.blow
        mat = lambda d: r.dom[d]["mat"]; self.iron = [d for d in r.dom if mat(d).get("bh")]; self.pm = [d for d in self.magnets if d in r.dom]
        for d in r.dom:
            if d in self.pm and d in self.J: raise EngineError("magnet", "A region can be a coil or a magnet, not both.", regions=[d])
        self.soft = [d for d in r.dom if d not in self.pm and (d in self.iron or isinstance(mat(d).get("mur"), (int, float)) and abs(mat(d)["mur"] - 1) > .01 or isinstance(mat(d).get("mur"), list))]
        solid = [p["region"] for c in self.coils if c.get("solid") for p in c["parts"]]; self.eddy = [d for d in r.dom if mat(d).get("sigma") not in (None, 0) and (d in solid or d in m.get("eddy", []) and d not in self.J)] if r.clock or self.ac else []
        self.active = [d for d in r.dom if d in self.soft or d in self.pm or d in self.J or d in self.eddy]; self.winds = any(isinstance(q, list) or q for q in self.gust)
        if r.clock:
            if not self.J and not self.pm and not self.winds: raise EngineError("nosource", "Nothing makes a magnetic field yet. Add a coil or a magnet.")
            return
        if not self.J and not self.pm and not any(self.outside): raise EngineError("nosource", "Nothing makes a magnetic field yet. Add a coil or a magnet.")
        if any(c["parts"] and (c["N"] * c["I"] == 0) for c in self.coils) and not self.pm and not any(self.outside) and not any(self.J.values()): raise EngineError("nosource", "The coils carry no current, and there is no magnet, so there is no field.")

    def amp(self, c): return float(c["I"]) if not self.clock else 0.0 if c.get("U") is not None else self.clock.value(c.get("amps", c.get("I")))

    def heat(self):
        """What the coils turn into heat, as heat sources the thermal solve understands: (N I / area)^2 / (fill x conductivity)."""
        out = []
        for c in self.coils:
            for p in c["parts"]:
                s = self.r.dom[p["region"]]["mat"].get("sigma")
                if s in (None, 0) or p["region"] in self.eddy: continue
                if self.clock: I = self.when[c["id"]] if c.get("U") is None else ["call", "sqrt", ["table", ["var", "t"], self.square[c["id"]]]]; k = ["*", self.wound[p["region"]], I]; out.append(dict(region=p["region"], Q=["/", ["*", k, k], ["*", c["fill"], s]], coil=c["id"])); continue
                out.append(dict(region=p["region"], Q=["/", self.J[p["region"]] ** 2 / c["fill"], s], coil=c["id"]))
        return out

    # -------------------------------------------------------------- the solve
    def curl(self, u, g=None):
        g = grad(u) if g is None else g; return CF((-x * g[1], 2 * u + x * g[0])) if self.r.axi else CF((g[1], -g[0]))

    def ring(self, u, v):
        """The rest of space, seen through the ring."""
        cx, cy = self.space["c"] * MM; R1, R2 = self.space["R1"] * MM, self.space["R2"] * MM; X, Y = x - cx, y - cy; s = sqrt(X * X + Y * Y); e = CF((X, Y)) / s; t = CF((-Y, X)) / s; left = IfPos(R2 - s - 1e-7 * R2, R2 - s, 1e-7 * R2)
        if not self.r.axi: return NU0 * (left / s * (grad(u) * e) * (grad(v) * e) + s / left * (grad(u) * t) * (grad(v) * t))
        k = R1 * (R2 - R1); G = lambda q: x * grad(q) + CF((2 * q, 0)); return NU0 / k * (left * left * (G(u) * e) * (G(v) * e) + s * s * (G(u) * t) * (G(v) * t))

    def direction(self, d):
        m = self.magnets[d]
        if m["kind"] == "radial":
            X, Y = (x - m["x"] * MM) if not self.r.axi else x, (y - m["y"] * MM) if not self.r.axi else CF(0); q = sqrt(X * X + Y * Y + 1e-24); return CF((X / q, Y / q)) * (-1 if m.get("in") else 1)
        a = math.radians(m["angle"]); return CF((math.cos(a), math.sin(a)))

    def prepare(self):
        """The equations of the field, with the currents and the field from outside as numbers that can be changed later."""
        r, mesh, w = self.r, self.r.mesh, self.r.w; import time; t = time.time(); T = r.G.get("T"); dom = r.dom; mat = lambda d: dom[d]["mat"]
        if self.warm is not None: T = self.warm
        if T is None and (self.clock or self.ac): T = CF(float(r.job.get("Tref", 20)))
        along = [e for L in self.space["lines"] if L["way"] == "along" for e in L["edges"]]; geo = {s["id"] for s in self.space["segs"]}
        lineon = [s["id"] for s, v in zip(r.job["segs"], self.space["void"]) if v]      # every drawn edge that lies on a mirror line, not just the one that was picked
        if along: along = [e for e in lineon if self.on_along(e)] + [g for g in geo if g.startswith("~along")]
        V = self.V = H1(mesh, order=ORDER, dirichlet="|".join(["~R2"] + along)); u, v = V.TnT(); self.A = GridFunction(V)
        # reluctivity, remanence and curves
        self.nu = mesh.MaterialCF({d: 1 / (MU0 * r.expr(mat(d).get("mur") or 1.0, T)) for d in dom if d not in self.iron or d in self.pm}, default=NU0)
        for d in self.pm:
            if mat(d).get("Br") in (None, 0): raise EngineError("magnet", "This region is set as a magnet, but its material has no magnetic strength. Choose a magnet material.", regions=[d])
        self.Br = mesh.MaterialCF({d: r.expr(mat(d)["Br"], T) * self.direction(d) for d in self.pm}, default=CF((0, 0)))
        self.curves = {}; self.full = {}
        for d in self.iron:
            if d not in self.pm: self.curves[d], self.full[d] = steel(mat(d)["bh"])
        self.out = [Parameter(float(q)) for q in self.outside]; b0 = self.b0 = CF(tuple(self.out)) if not r.axi else CF((0, self.out[1])); self.Jp = {d: Parameter(j) for d, j in self.J.items()}; self.Jz = mesh.MaterialCF(self.Jp, default=0); flat = [d for d in dom if d not in self.curves]; B = lambda q: self.curl(q); ax = x if r.axi else CF(1); F = self.near; plain = mesh.Materials("|".join([*flat, AIR]))
        if self.winds or any(self.outside):
            o_ = self.outside if not self.clock else [self.clock.top(q) for q in self.gust]
            for L in self.space["lines"]:
                n = abs(L["d"][0] * o_[1] - L["d"][1] * o_[0]) if L["way"] == "along" else abs(np.dot(L["d"], o_)) if L["way"] == "across" else abs(o_[0])
                if n > 1e-9 * math.hypot(*o_): raise EngineError("mirror", "The field from outside doesn't fit the mirror line. It has to run along a line the field runs along, and straight through a line the field crosses." if L["way"] != "axis" else "Around a round part, the field from outside can only point up or down.", edges=L.get("edges"))
        o = 2 * ORDER + (1 if r.axi else 0); none = 0 * x * u * v * dx; K = BilinearForm(V); K += none; K += (self.nu * InnerProduct(B(u), B(v)) * w).Compile() * dx(definedon=plain, bonus_intorder=1); depth = 2 * math.pi if r.axi else r.job["thickness"] * MM; K += (self.ring(u, v) * (depth * x if r.axi else depth)).Compile() * dx(definedon=self.far, bonus_intorder=4); self.Kf = K
        f = self.ff = LinearForm(V); f += (self.Jz * ax * v * w) * dx(definedon=F)
        if self.pm: f += (self.nu * InnerProduct(self.Br, B(v)) * w) * dx(definedon=r.mats(self.pm))
        if self.winds: f += ((NU0 - self.nu) * InnerProduct(b0, B(v)) * w) * dx(definedon=plain)
        # Current that doesn't come back within the drawing would make the potential grow without end. An even sheet of return
        # current on the circle takes that part away. A sheet like that makes no field inside the circle, so nothing changes there.
        self.count(); nets = {c["id"]: sum(p["way"] for p in c["parts"]) * c["N"] for c in self.coils}; self.nets = nets; self.loose = not r.axi and self.space["open"] and (any(nets.values()) and (self.clock is not None or self.ac is not None) or abs(self.net) > 1e-6 * max(sum(abs(j) * self.area[d] for d, j in self.J.items()), 1e-300)); self.netp = Parameter(self.net)
        if self.loose: f += -self.netp / (self.space["arc"] * self.space["R1"] * MM) * v * w * ds(definedon=mesh.Boundaries("~R1"))
        self.fresh = True; self.lasting = not any(engine.uses(mat(d).get("mur"), "T") for d in dom); self.keen = any(q["qty"] == "mind" for q in r.job["probes"]); K.Assemble(); free = np.array(list(V.FreeDofs()), bool); idx = np.flatnonzero(free); self.S = engine.DirectSolver(idx, places(V)); self.a = None; self.b2 = lambda q: InnerProduct(B(q) + b0, B(q) + b0)
        if self.curves and not self.ac:
            a = self.a = BilinearForm(V); a += none; tiny = 1e-12; same = {TRIG: IntegrationRule(TRIG, IRON + (1 if r.axi else 0))}; one = 0 * u * v * dx(intrules={TRIG: IntegrationRule([(1 / 3, 1 / 3)], [.5])}); self.slope = BilinearForm(V); self.slope += one; self.push = LinearForm(V); b_ = B(self.A) + b0; m_ = sqrt(self.b2(self.A) + tiny)
            for d, c in self.curves.items():      # its first and second derivative written out, which is quicker than letting the program find them
                nu = c(m_) / m_; more = (c.Differentiate()(m_) - nu) / (m_ * m_); q = dx(definedon=r.mats([d]), intrules=same); self.push += (nu * w).Compile() * InnerProduct(b_, B(v)) * q; self.slope += ((nu * w).Compile() * InnerProduct(B(u), B(v)) + (more * w).Compile() * InnerProduct(b_, B(u)) * InnerProduct(b_, B(v))) * q
            if self.winds: self.push += -NU0 * w * InnerProduct(b0, B(v)) * dx(definedon=r.mats(list(self.curves)))
            for d, c in self.curves.items(): a += Variation((c.Integrate()(sqrt(self.b2(u) + tiny)) * w).Compile() * dx(definedon=r.mats([d]), intrules=same))      # summed at the same points, so that it falls exactly as the equations say
            if self.winds: a += Variation((-NU0 * InnerProduct(b0, B(u)) * w).Compile() * dx(definedon=r.mats(list(self.curves))))
        r.G["A"] = self.A; r.meta["dofsM"] = int(len(idx)); r.tick("setup", t)

    def count(self): self.net = float(sum(j * self.area[d] for d, j in self.J.items())); return self.net

    def feed(self, amps, outside=None):
        """Change the currents and the field from outside."""
        for c, I in zip(self.coils, amps):
            c["I"] = float(I)
            for p in c["parts"]: d = p["region"]; self.J[d] = self.wound[d] * c["I"]; self.Jp[d].Set(self.J[d])
        self.netp.Set(self.count())
        if outside is not None: self.outside = [float(q) for q in outside]; [q.Set(k) for q, k in zip(self.out, self.outside)]

    def settle(self, fv, held=None):
        """The field that balances these sources. held: what resists a change of the field over a step in time, see Memory."""
        r, S, K = self.r, self.S, self.Kf; import time; gf = self.A; vec = gf.vec.FV().NumPy(); idx = S.idx; hist = []
        if self.a is None:
            t = time.time()
            if held is None: vec[idx] = S.solve(K.mat, fv) if self.fresh or engine.DirectSolver.last is not S and not S.own else S.again(fv); self.fresh = False; self.K = K.mat
            else: g = held.pull(vec) - fv; g += (K.mat * gf.vec).Evaluate().FV().NumPy(); vec[idx] -= held.solve(K.mat, g)
            r.tick("linear solve", t); return hist
        a, push, slope_ = self.a, self.push, self.slope; lin = gf.vec.CreateVector(); E = lambda: a.Energy(gf.vec) + .5 * InnerProduct(gf.vec, (K.mat * gf.vec).Evaluate()) - float(fv @ vec) + (held.energy(vec) if held else 0); now = E() if held is None else None; near = r.near if held is None else 2e-5
        last = None; careful = False
        for it in range(40):
            t = time.time(); push.Assemble(); lin.data = K.mat * gf.vec; renew = held is None or held.held != held.h or last is not None and last > .2 or careful
            if renew: slope_.Assemble(); slope_.mat.AsVector().data += K.mat.AsVector()
            r.tick("assemble", t); g = push.vec.FV().NumPy() + lin.FV().NumPy() - fv
            if held: g = g + held.pull(vec)
            t = time.time(); d = S.solve(slope_.mat, g) if held is None else held.solve(slope_.mat, g, renew); r.tick("linear solve", t); old = vec.copy(); s = 1.0; slope = float(g[idx] @ d)
            size = max(np.abs(old[idx]).max(), np.abs(d).max(), 1e-300); e = float(np.abs(d).max() / size); last = e / hist[-1] if hist and not renew else None; hist.append(e); done = e < near or now is not None and slope <= 1e-13 * max(abs(now), 1e-300)
            gain = e / hist[-2] if len(hist) > 1 else 0.0; brief = held is not None and e < .1 and gain < .5; careful = held is not None and not brief and len(hist) > 1      # close by and closing in, there is no need to look at the energy
            if brief: vec[idx] = old[idx] - d; now = None
            elif now is None: now = E()
            while not brief:      # the answer has the least energy, so every step has to lower it
                vec[idx] = old[idx] - s * d; new = E()
                if done or new <= now - 1e-4 * s * slope or s < 1e-4: break
                s *= .5
            if not brief: now = new
            r.steps += 1
            if held is None and not self.clock: r.log(f"magnetic field, step {it + 1}: change {e:.1e}")
            if not np.isfinite(e): raise EngineError("diverged", "The magnetic field could not be solved.") if held is None else FloatingPointError()
            if done: break
        else: raise EngineError("diverged", "The magnetic field did not settle. Check the magnetisation curve of the iron.") if held is None else FloatingPointError()
        self.K = slope_.mat; return hist

    def solve(self):
        r = self.r
        if not hasattr(self, "V"): self.prepare()
        elif not self.lasting: self.Kf.Assemble(); self.fresh = True      # the iron or the air has another temperature now
        if self.clock: self.feed([self.amp(c) for c in self.coils], [self.clock.value(q) for q in self.gust])
        self.ff.Assemble(); r.meta["newtonM"] = self.settle(self.ff.vec.FV().NumPy()); r.meta["residualM"] = self.S.worst
        if not hasattr(self, "B"): self.fields()
        self.fade()
        if not self.clock and not self.r.shape: self.coil_data()      # now, while the solver still holds these equations

    def fade(self): self.__dict__.pop("_coils", None); self.__dict__.pop("_f", None)
    def reshape(self): self.lasting = False      # the parts have moved

    # -------------------------------------------------------------- over time
    def remembers(self): return bool(self.eddy) or any(c.get("U") is not None for c in self.coils) or bool(self.coils) and any(q["qty"] == "mvolt" for q in self.r.job["probes"])      # the voltage needs to know how fast the field changes

    def march(self):
        """Follow the field through time. A changing field drives currents through every solid conductor, and these hold it back."""
        import march, time; r, c = self.r, self.clock; self.prepare(); self.mem = m = Memory(self); start = c.settled.get("magnetic"); c.set(0); I0 = [0.0] * len(self.coils) if not start else [c.value(q["U"]) / m.R[q["id"]] if q.get("U") is not None else c.value(q["amps"]) for q in self.coils]
        out0 = [c.value(q) for q in self.gust]; self.feed(I0, out0); self.ff.Assemble(); self.settle(self.ff.vec.FV().NumPy()); y0 = self.A.vec.FV().NumPy() + m.lift(out0); m.begin(y0)
        t, Y, dY = march.march(c, y0, m.stage, m.judge, "magnetic field at", opening=False, each=m.each); r.steps += m.solves; self.track = dict(t=t, Y=Y, rate=dY); n = len(t); amps = []
        for i in range(n): c.set(t[i]); amps.append(m.amps(dY[i]))
        self.track["I"] = amps; W = np.array(m.lost); q = np.diff(np.array(m.sq), axis=0) / np.diff(t)[:, None] if len(m.sq) > 1 else None; mid = lambda s: np.maximum(np.concatenate([s[:1], (s[:-1] + s[1:]) / 2, s[-1:]]), 0)      # loss at each moment, so that the energy between moments is right
        self.square = {k["id"]: [[float(a), float(b)] for a, b in zip(t, mid(q)[:, i])] for i, k in enumerate(self.coils)}
        if self.eddy and r.on["heat"]:
            P = mid(np.diff(W, axis=0) / np.diff(t)[:, None]); g = GridFunction(m.L); c.follow(t, P, g.vec.FV().NumPy()); self.warmth = [dict(region=d, Q=["par", g], eddy=True) for d in self.eddy]
        else: self.warmth = []
        r.meta["residualM"] = self.S.worst; self.fields()

    def recall(self, i):
        """Back to one of the kept moments."""
        k = self.track; o = [self.clock.value(q) for q in self.gust]; self.feed(k["I"][i], o); self.A.vec.FV().NumPy()[:] = k["Y"][i] - self.mem.lift(o); self.mem.show(k["rate"][i], k["I"][i]); self.fade()

    def tangent(self):      # the equations of a small change from here
        if self.a is None: return self.Kf.mat
        self.slope.Assemble(); self.slope.mat.AsVector().data += self.Kf.mat.AsVector(); return self.slope.mat

    def adrift(self): return self.loose      # is there current that comes back only far outside the drawing?

    def stored(self):
        """Energy in the field: what the drawing and the air around it hold, and what the rest of space does."""
        r = self.r
        if self.adrift(): raise EngineError("probe", "The current doesn't come back within the drawing, so the stored energy has no limit. Add the return side of the coil.")
        if any(self.outside): raise EngineError("probe", "With a field from outside, the stored energy has no limit.")
        depth = 2 * math.pi * x if r.axi else r.job["thickness"] * MM; return float(Integrate(self.w * r.w * dx(definedon=self.near), r.mesh) + .5 * Integrate(self.ring(self.A, self.A) * depth * dx(definedon=self.far, bonus_intorder=4), r.mesh))

    def beyond(self, p):
        """The field at a point outside the circle of air, read through the ring."""
        r = self.r; c = np.array(self.space["c"]); q = np.array(p, float) - c; s = float(np.hypot(*q)); R1, R2 = self.space["R1"], self.space["R2"]; k = R1 * (R2 - R1); z = min(R2 - k / s, R2 * (1 - 1e-6)); e = q / s; t = np.array([-e[1], e[0]]); at = (c + e * z) * MM
        try: m = r.mesh(*map(float, at))
        except Exception: raise EngineError("probe", "This point lies beyond the mirror line.")
        A = self.A(m); g = np.array(grad(self.A)(m)); along, across = (R2 - z) ** 2 / k, z / s      # how the ring squeezes space, outwards and round
        if r.axi: X, x0 = p[0] * MM, float(at[0]); G = x0 * x0 * g + np.array([2 * x0 * A, 0]); G = (G @ e) * along * e + (G @ t) * across * t; return np.array([-G[1], G[0]]) / X + np.array([0, self.outside[1]]) if abs(X) > 1e-9 else np.array([0.0, 2 * A * (z / s) ** 2 + self.outside[1]])
        G = (g @ e) * along * e + (g @ t) * across * t - (engine.MM ** -1 * MU0 * self.net / self.space["arc"] / s * e if self.loose else 0); return np.array([G[1], -G[0]]) + np.array(self.outside)

    def on_along(self, e):
        q = [np.array(p, float) for s in self.r.seg[e] for p in s["pts"]]; tol = 1e-6 * self.space["R1"]; return any(L["way"] == "along" and all(abs(L["d"][0] * (p[1] - L["p"][1]) - L["d"][1] * (p[0] - L["p"][0])) < tol for p in q) for L in self.space["lines"])

    def current(self):
        """All the current there is, induced currents included."""
        return self.Jz if not self.eddy else self.r.mesh.MaterialCF({**{d: j for d, j in self.Jp.items() if d not in self.eddy}, **self.mem.Je}, default=0)

    def fields(self):
        """B, H, the energy put in and what is left to give, everywhere but in the ring."""
        r, mesh = self.r, self.r.mesh; self.B = B = self.curl(self.A) + self.b0; b = sqrt(InnerProduct(B, B) + 1e-24); h = {d: c(b) for d, c in self.curves.items()}
        self.H = mesh.MaterialCF({d: h[d] / b * B for d in h}, default=self.nu * (B - self.Br)); wq = {d: c.Integrate()(b) for d, c in self.curves.items()}; self.w = mesh.MaterialCF(wq, default=.5 * self.nu * InnerProduct(B - self.Br, B - self.Br)); self.co = InnerProduct(self.H, B) - self.w
        self.mur = mesh.MaterialCF({d: b / (MU0 * h[d] + 1e-12) for d in h}, default=1 / (MU0 * self.nu))
        self.flux = self.A * (x * x * 2 * math.pi if r.axi else 1) + (self.out[1] * math.pi * x * x if r.axi else self.out[0] * y - self.out[1] * x); self.fade(); self.Jall = self.current()

    # -------------------------------------------------------------- forces
    def nodal(self):
        """The force on every node: minus the work the magnetic stress does when that node moves. Stress = H B - (H.B - w), so
        this covers iron that saturates, magnets and the coils alike. Its sum over a body is the force on the body, found from the air
        right next to it. Inside a magnet the stress is made symmetric: its magnetisation turns with it."""
        if hasattr(self, "_f"): return self._f
        r, mesh, w = self.r, self.r.mesh, self.r.w; U = VectorH1(mesh, order=2); v = U.TestFunction(); H, B, co = self.H, self.B, self.co; m = .5 * (H[0] * B[1] + H[1] * B[0]); g = Grad(v)
        f = LinearForm(U); f += -((H[0] * B[0] - co) * g[0, 0] + (H[1] * B[1] - co) * g[1, 1] + m * (g[0, 1] + g[1, 0]) - (co * v[0] / x if r.axi else 0)).Compile() * w * dx(definedon=self.near, bonus_intorder=1); f.Assemble(); self._f = (U, f.vec.FV().NumPy().copy()); return self._f

    def load(self, V):
        """The same forces, on the solid parts the structure is solved for."""
        U, f = self.nodal(); D = self.r.mats(self.r.solids); a, b = (np.array(list(q.GetDofs(D)), bool) for q in (V, U)); assert a.sum() == b.sum(); out = np.zeros(V.ndof); out[a] = f[b]; return out

    def lorentz(self, ids, at):
        """Force on the wires alone, from the current and the field they sit in."""
        D = self.r.mats(ids); w = self.r.w * self.turn; fx, fy = -self.Jall * self.B[1], self.Jall * self.B[0]; I = lambda c: float(Integrate(c * w * dx(definedon=D), self.r.mesh)); return np.array([0.0 if self.r.axi else I(fx), I(fy), 0.0 if self.r.axi else I((x - at[0] * MM) * fy - (y - at[1] * MM) * fx)])

    def bodies(self): return self.r.bodies(self.active)

    def centre(self, ids):
        D = self.r.mats(ids); I = lambda c: float(Integrate(c * dx(definedon=D), self.r.mesh)); a = I(CF(1)); return [0.0 if self.r.axi else I(x) / a / MM, I(y) / a / MM]

    def spot(self, ids):      # its middle on the drawing
        with self.r.drawn(): return self.centre(ids)

    def pull(self, ids, at=None):
        """Force and turning moment on whole bodies about a point."""
        U, f = self.nodal(); mesh = self.r.mesh; D = self.r.mats(ids); at = at or self.centre(ids); on = np.array(list(U.GetDofs(D)), bool); h = U.ndof // 2; nv = mesh.nv; F = [float(f[k:k + nv][on[k:k + nv]].sum()) for k in (0, h)]
        if self.r.axi: return np.array([0.0, F[1], 0.0])
        g = GridFunction(U); g.Set(CF((-(y - at[1] * MM), x - at[0] * MM)), definedon=D); return np.array([*F, float(g.vec.FV().NumPy()[on] @ f[on])])

    def force(self, ids, at=None):
        """Force on some regions. Whole bodies come from the stress around them, wires from their current. Iron or a magnet that touches
        something else magnetic has no force of its own: it depends on what happens in the joint."""
        ids = [d for d in ids if d in self.active]; at = at or (self.centre(ids) if ids else [0, 0])
        if not ids: raise EngineError("probe", "This region isn't magnetic and carries no current, so the field doesn't push on it.")
        out = np.zeros(3); wire = lambda d: (d in self.J or d in self.eddy) and d not in self.soft and d not in self.pm
        for g in self.bodies():
            mine = [d for d in g if d in ids]; rest = [d for d in g if d not in ids]
            if not mine: continue
            if not rest: out += self.pull(g, at)
            elif all(wire(d) for d in mine): out += self.lorentz(mine, at)
            elif all(wire(d) for d in rest): out += self.pull(g, at) - self.lorentz(rest, at)
            else: raise EngineError("probe", "These parts touch, so there is no separate force on one of them. Measure them together, or leave a thin gap between them.", regions=rest)
        return out

    # -------------------------------------------------------------- coils
    def winding(self, c, amps=1.0):
        """What one coil adds to the equations for this current, and at the same time what reads its flux."""
        v = self.V.TestFunction(); q = self.r.mesh.MaterialCF({p["region"]: self.turn * p["way"] * c["N"] * amps / self.area[p["region"]] for p in c["parts"]}, default=0); f = LinearForm(q * (x if self.r.axi else 1) * v * self.r.w * dx(definedon=self.r.mats([p["region"] for p in c["parts"]]))).Assemble(); return f.vec.FV().NumPy().copy()

    def coil_data(self):
        """Of each coil: the flux its turns take up, how that grows with its current, resistance and heat."""
        if hasattr(self, "_coils"): return self._coils
        r, vec = self.r, self.A.vec.FV().NumPy(); W = [self.winding(c) for c in self.coils]; out = []; T = r.G.get("T"); ready = not self.clock and not r.shape
        for c, q in zip(self.coils, W):
            ids = [p["region"] for p in c["parts"]]; lone = not r.axi and self.space["open"] and abs(sum(p["way"] for p in c["parts"])) > 0; o = dict(id=c["id"], regions=ids, N=c["N"], I=c["I"])
            if not lone:
                extra = float(Integrate((self.flux - self.A * (x * x * 2 * math.pi if r.axi else 1)) / (2 * math.pi * x if r.axi else 1) * r.mesh.MaterialCF({p["region"]: self.turn * p["way"] * c["N"] / self.area[p["region"]] for p in c["parts"]}, default=0) * r.w * dx(definedon=r.mats(ids)), r.mesh)) if any(self.outside) else 0.0
                o["linked"] = float(q @ vec) + extra
                if not self.clock or self.keen:
                    if not ready: self.S.solve(self.tangent(), q); self.fresh = ready = True
                    d = self.S.again(q); o["L"] = float(q[self.S.idx] @ d); o["mutual"] = {c2["id"]: float(W[k][self.S.idx] @ d) for k, c2 in enumerate(self.coils) if c2 is not c}
            s = r.prop("sigma", T if T is not None else CF(20.0)); have = all(r.dom[d]["mat"].get("sigma") not in (None, 0) for d in ids); D = r.mats(ids); area = sum(self.area[d] for d in ids)
            if have: k = self.r.mesh.MaterialCF({p["region"]: (c["N"] / self.area[p["region"]]) ** 2 / c["fill"] for p in c["parts"]}, default=0); o["R"] = float(Integrate(k / s * r.w * dx(definedon=D), r.mesh)); o["loss"] = o["R"] * c["I"] ** 2
            if have and any(d in self.eddy for d in ids): o["loss"] = float(Integrate(self.mem.qq * r.w * D_, r.mesh)) if (D_ := dx(definedon=D)) else 0.0      # a solid bar: with the crowding of its current
            o["density"] = max(c["N"] * abs(c["I"]) / self.area[d] / c["fill"] for d in ids); out.append(o)
        self._coils = out; return out

    # -------------------------------------------------------------- results
    def demag(self):
        """The share of what a magnet can stand that the field against it uses up. Above about 0.9 it loses strength for good."""
        r = self.r; T = r.G.get("T"); have = [d for d in self.pm if r.dom[d]["mat"].get("Hcj") not in (None, 0)]; return have, r.mesh.MaterialCF({d: -InnerProduct(self.H, self.direction(d)) / r.expr(r.dom[d]["mat"]["Hcj"], T) for d in have}, default=0)

    def size(self, d): r = self.r; P = r.P.reshape(-1, 6, 2)[np.flatnonzero(r.elreg == list(r.dom).index(d)), :3]; a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]; return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2      # of every triangle

    def report(self):
        r = self.r; mesh = r.mesh; o = dict(coils=self.coil_data(), bodies=[]); regs = list(r.dom)
        for g in self.bodies(): c = self.centre(g); F = self.pull(g, c); o["bodies"].append(dict(regions=g, at=self.spot(g), Fx=F[0], Fy=F[1], torque=F[2]))
        ax = 1 if r.axi else 0; F = np.array([[b["Fx"], b["Fy"]] for b in o["bodies"]]).reshape(-1, 2)[:, ax:]; free = len(F) > 1 and not any(self.outside) and not self.adrift() and all(L["way"] == "axis" for L in self.space["lines"]); o["balance"] = float(np.linalg.norm(F.sum(0)) / max(np.linalg.norm(F, axis=1).max(), .05 * abs(self.stored()) / (self.space["R1"] * MM), 1e-300)) if free else None      # what the parts do to each other has to cancel
        o["space"] = dict(c=[float(q) for q in self.space["c"]], R1=self.space["R1"]); o["stored"] = None if self.adrift() or any(self.outside) else self.stored(); o["net"] = self.net if self.loose else 0.0; o["mirrors"] = [L["way"] for L in self.space["lines"] if L["way"] != "axis"]; at = lambda d: np.flatnonzero(np.repeat(r.elreg == regs.index(d), 6))
        o["gap"] = self.space.get("gap"); share = lambda d, q, top: float((r.arr[q][at(d)].reshape(-1, 6).mean(1) > top) @ self.size(d) / self.size(d).sum())
        o["iron"] = [dict(region=d, top=float(r.arr["B"][at(d)].max()), data=self.full[d], over=share(d, "B", self.full[d])) for d in self.curves]; o["magnets"] = []
        for d in self.pm:
            m = dict(region=d, Br=float(Integrate(r.expr(r.dom[d]["mat"]["Br"], r.G.get("T")) * dx(definedon=r.mats([d])), mesh)) / self.area[d])
            if "demag" in r.arr and np.isfinite(r.arr["demag"][at(d)]).any(): v = r.arr["demag"][at(d)].reshape(-1, 6).mean(1); a = self.size(d); k = np.argsort(v); k = int(k[np.searchsorted(np.cumsum(a[k]), .99 * a.sum())]); m.update(used=float(v[k]), at=r.P[at(d)[6 * k + 3:6 * k + 6]].mean(0).tolist(), lost=share(d, "demag", .9))      # all but the worst hundredth: at a sharp corner the field has no finite value
            o["magnets"].append(m)
        return o

    def probe(self, p):
        q, ids = p["qty"], p.get("regions", [])
        if q == "mstored": return self.stored()
        if q in ("mFx", "mFy", "mTq"): return float(self.force(ids, p.get("about"))[("mFx", "mFy", "mTq").index(q)])
        if q == "meddy":
            mine = [d for d in ids if d in self.eddy]
            if not mine: raise EngineError("probe", "No current is induced here. That takes a solid conductor and a field that changes over time.")
            return float(Integrate(self.mem.qq * self.r.w * dx(definedon=self.r.mats(mine)), self.r.mesh))
        cs = [c for c in self.coil_data() if set(c["regions"]) & set(ids)]
        if not cs: raise EngineError("probe", "This region isn't part of a coil.")
        if q == "mcur": return float(cs[0]["I"])
        if q == "mvolt":
            i = [c["id"] for c in self.coils].index(cs[0]["id"])
            if not hasattr(self, "mem") or not self.mem.R[cs[0]["id"]]: raise EngineError("probe", "The voltage of a coil needs a material that conducts, and a coil that is followed over time.")
            return float(self.mem.volts(i))
        if q == "mloss" or q == "mres":
            if any("loss" not in c for c in cs): raise EngineError("probe", "The material of this coil has no electrical conductivity.")
            return float(sum(c["loss" if q == "mloss" else "R"] for c in cs))
        k = "linked" if q == "mlink" else "L"
        if k not in cs[0]: raise EngineError("probe", "This coil has no return side in the drawing, so its flux has no fixed value. Add the return side, or a mirror line the field runs along.")
        return float(cs[0][k])

    def edge_flux(self, edges):
        """Flux through edges, out of the region: the change of the potential along them."""
        r = self.r; n = specialcf.normal(2); t = CF((-n[1], n[0])); g = grad(self.A).Trace()      # the region is on the left
        c = -2 * math.pi * (x * x * (g * t) + 2 * x * self.A * t[0]) if r.axi else (g * t) * r.w
        return float(Integrate((c + InnerProduct(self.b0, n) * r.w) * ds(definedon=r.bnd(edges)), r.mesh))


def of(r):
    """The solver for this job: steady, followed through time, or alternating and averaged over a swing."""
    if not (r.job.get("magnetics") or {}).get("swing"): return Field(r)
    import swing; return swing.Swing(r)
