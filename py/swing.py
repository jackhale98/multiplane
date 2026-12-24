"""Alternating currents, averaged over a swing.

Mains current swings fifty times a second while a part takes minutes to warm up. Instead of following every swing, the field is
taken to swing evenly, A(t) = Re(A^ exp(i w t)), and one solve gives its size and its lag everywhere. The heat, the mean force and
the losses follow from that, so a warm-up of hours costs no more than one with steady currents.

The unknown has two parts, what swings with the clock and what lags a quarter swing behind, and a third one, the steady part, when
there are magnets or steady currents as well: A(t) = A0 p0 + A1 p1 + A2 with p0 = cos, p1 = -sin, p2 = 1 / sqrt 2. These satisfy
2 <pa pb> = 1 or 0 on average over a swing, so that every equation of the steady field carries over to each part. In iron H is not in
proportion to B. There every part gets the share of H(B(t)) that swings along with it, summed over the angles of a swing. That is the
first term of the harmonic series, the usual choice for machines and heating.

In solid iron that saturates, one even wave is not enough: the field moves in as a steep front, and the currents come in bursts. The
heat can then be anything from a tenth to more than half off. So from the even wave, a few real swings are followed step by step, and
what they differ by is added to the heat, the forces and everything else. While a part warms up that is done again whenever the metal
or the currents have changed a good deal; in between, the difference is taken to grow and shrink along with the even wave.
"""
import math, json, time
import numpy as np
from ngsolve import *
from ngsolve.comp import IntegrationRuleSpace
import engine, magnetics
from engine import EngineError, MM, uses, ev
from magnetics import Field, Memory, ORDER, MU0, NU0, IRON

ROOT = math.sqrt(2)


class Real:
    """The same field, followed step by step over a few real swings that start from the even wave. Steps are equal and of second order
    (BDF2). The heat of a step can be read from the slope at its end or from the change across it. When currents come in bursts the
    first is too high and the second too low by about as much, so their mean is used."""
    STEPS, KEPT = 32, 16      # of every half swing
    TOL = 1e-2, 5e-4      # when a step counts as solved: the largest change left in B and in flux
    def __init__(self, F):
        self.F, self.mem = F, F.mem; r = F.r; quick = r.clock and r.clock.tol >= 4e-3; self.STEPS, self.limit = (16, .12) if quick else (32, .05); v, self.c, self.rp = (np.asarray(q) for q in F.Kf.mat.CSR()); self.S = engine.DirectSolver(F.idx, F.xy); p = np.array([v.point[0] for v in r.mesh.vertices]); on = np.array(list(F.V.GetDofs(r.mats(F.active))), bool)[:len(p)]
        self.flux = np.zeros(F.V.ndof); self.flux[:len(p)] = np.minimum(1, p / p[on].max()) ** 2 if r.axi else 1.0; self.free = np.zeros(F.V.ndof, bool); self.free[F.idx] = True; self.steps = self.rounds = self.made = 0; self.iron = np.concatenate([s[0] for s in F.spots]); w = GridFunction(F.pt[0].space); w.Interpolate(r.w * specialcf.mesh_size ** 2, definedon=F.where); w = w.vec.FV().NumPy()[self.iron]; area = float(Integrate(r.w * dx(definedon=F.where), r.mesh)); self.share = np.sqrt(NU0 * area * w / w.sum())      # sizes are read off as flux. Close to the axis of a round part the unknown is large where next to no flux passes
    height = property(lambda self: len(self.rp) - 1)
    def CSR(self): return self.v, self.c, self.rp

    def factor(self, h):
        F, m = self.F, self.mem; t = time.time()
        for p, q in zip(F.pt, self.D): p.vec.FV().NumPy()[:] = q
        F.slope.Assemble(); self.v = np.asarray(F.slope.mat.CSR()[0]) + F.kv + F.mv / h; F.r.tick("assemble", t); t = time.time(); self.made += 1
        if m.ranks: k = self.S.solve(self, m.ranks[0][0]); self.Z = np.array([k] + [self.S.again(z) for z, _ in m.ranks[1:]]); self.zz = np.array([z[F.idx] for z, _ in m.ranks]); self.cap = np.linalg.inv(np.diag([h / c for _, c in m.ranks]) + self.zz @ self.Z.T)
        else: self.S.solve(self, np.ones(F.V.ndof))
        F.r.tick("linear solve", t)

    def slopes(self):
        self.D = np.empty((3, self.F.np))
        for at, Bn, Hn, _ in self.F.spots: b = self.b[:, at]; v, up = Swing.curve(np.sqrt((b * b).sum(0)), Bn, Hn); self.D[:, at] = v + up * b[0] ** 2, up * b[0] * b[1], v + up * b[1] ** 2
    def bent(self, b): d = b - self.b; D = self.D; return np.array([D[0] * d[0] + D[1] * d[1], D[1] * d[0] + D[2] * d[1]]) + self.h
    def place(self, b, h):
        """As in Swing: where B went too far, take the B that fits the H instead."""
        self.b, self.h = b.copy(), np.empty_like(b)
        for at, Bn, Hn, _ in self.F.spots: p = b[:, at]; q = np.sqrt((p * p).sum(0)) + 1e-300; z = np.clip(np.interp((h[:, at] * p).sum(0) / q, Hn, Bn) / q, 0, 1); p = z * p; self.b[:, at] = p; self.h[:, at] = Swing.curve(z * q, Bn, Hn)[0] * p

    def step(self, before, h, th, guess):
        """One implicit step: the field at this angle that balances the sources and what the metal holds back."""
        F, m = self.F, self.mem; V = F.V_ @ F.phi(th); k = len(F.coils); o = V[k:]; up = m.lift(o); f = (m.base if F.m == 3 else 0) + sum((v / m.R[c["id"]] if c.get("U") is not None else v) * z for v, c, z in zip(V, F.coils, m.feeds)) + (o[0] * m.winds[0] + o[1] * m.winds[1] if F.winds else 0); self.steps += 1
        for i in (0, 1): F.O[0][i].Set(float(o[i]))
        x_ = guess - up; x_[~self.free] = 0; b = F.inside([x_])[0]
        if self.b is None: self.b = b; self.h = np.empty_like(b); self.place(b, np.array([np.full(F.np, 1e30)] * 2) * np.sign(b))
        else: self.place(b, self.bent(b))
        new = True; last = 1e300; ease = 1.0; far = lambda q: math.sqrt(float((q * q).sum()))
        for it in range(60):
            if new: self.slopes()
            if new or not self.mine(): self.factor(h)
            g = F.times(F.Kf.mat, x_) - f + F.pushes(self.bent(b)) + m.mass(x_ + up - before) / h
            if F.winds: g -= o[0] * F.gusts[0] + o[1] * F.gusts[1]
            t = time.time(); d = self.S.again(g); d = d - (self.cap @ (self.zz @ d)) @ self.Z if m.ranks else d; F.r.tick("linear solve", t); x_[F.idx] -= d; b = F.inside([x_])[0]; w = self.bent(b); self.rounds += 1
            if not np.isfinite(w).all(): break
            old = self.h; self.place(b, w if ease == 1 else old + ease * (w - old)); e = far(b - self.b) / max(far(b), 1e-300); move = float(np.abs(d * self.flux[F.idx]).max()) / self.size
            if e < self.TOL[0] and move < self.TOL[1]: self.sum = self.sum + self.D; self.many += 1; return x_ + up
            now = max(e, move); new = now > .2 * last; last = now
            if it > 15 and it % 6 == 0: ease = max(.3, .7 * ease)
        raise EngineError("diverged", "The real swings of the field could not be followed. In Set up, choose even waves for saturated steel.")
    def mine(self): return hasattr(self.S, "redo") if self.S.slow else engine.DirectSolver.last is self.S

    def leap(self, d):
        """A steady field takes many swings to soak into solid iron. From what one swing moved it: how far it still has to go."""
        F = self.F; hold = self.D; self.D = self.sum / self.many; self.factor(1e30); q = self.S.again(self.mem.mass(d)) * F.om / 2 / math.pi; self.D = hold; o = np.zeros(len(d)); o[F.idx] = q; return o

    def half(self, y, y0, th):
        """Half a swing on from y, with y0 a step before it: the fields, their rates, the currents, and the mean heat, current and voltage squared."""
        F, m, n = self.F, self.mem, self.STEPS; h = math.pi / F.om / n; Z, K, A = [y], [], []; heat = np.zeros(m.L.ndof); k = len(F.coils); sq = np.zeros(k); vq = sq.copy(); R = np.array([m.R[c["id"]] for c in F.coils]); W = np.array(m.W).reshape(k, -1); past = None; fed = np.array([c.get("U") is not None for c in F.coils], bool)
        for i in range(n):
            a_ = th + (i + 1) * math.pi / n; u = self.step((4 * y - y0) / 3, 2 * h / 3, a_, 2 * y - y0); a, b = (3 * u - 4 * y + y0) / (2 * h), (u - y) / h; V = F.V_[:k] @ F.phi(a_); I = np.where(fed, (V - W @ a) / np.where(fed, R, 1), V); past = I if past is None else past; mid = (I + past) / 2; F.r.steps += 1
            for q, c in ((a, I), (b, mid)): m.show(q, c); m.Q.Set(m.qq); heat += m.Q.vec.FV().NumPy() / (2 * n); vq += (R * c + W @ q) ** 2 / (2 * n)
            sq += I * I / n; y0, y, past = y, u, I; Z.append(u); K.append(a); A.append(I)
        return dict(Z=Z, K=K, A=A, heat=heat, sq=sq, vq=vq), y, y0

    def follow(self, X, V):
        """From the even wave X to swings that repeat. Returns their parts: the even ones first, then whatever else the swings are made of."""
        F, m, N, n = self.F, self.mem, self.KEPT, self.STEPS; q = n // N; two = F.m == 3; o = V[len(F.coils):]; Y = F.lift(X, o); size = self.size = float((np.sqrt((Y * Y).sum(0)) * self.flux).max()); parts = []; self.b = None; warm = F.tuned is not None; self.sum = 0; self.many = 0
        if warm: P = F.rows if q == 1 else F.fine(True); Y = F.lift(F.now_, F.out_); y, y0 = (P[0] @ Y, P[-1] @ Y) if two else (-P[0] @ Y, P[-1] @ Y)      # on from the last ones, as they are now
        else: y, y0 = F.phi(math.pi) @ Y, F.phi(math.pi - math.pi / n) @ Y
        at = 0 if warm and two else 1; need = 2 + two - warm; mended = False      # at: how many half swings past angle nought
        for go in range(1, 13):
            F.log(f"following real swings, half {go}"); H, y, y0 = self.half(y, y0, math.pi * (at % 2)); at += 1; parts = [*parts, H][-2:]
            if go < need or two and (go - need) % 2: continue
            first = parts[0]["Z"] if two else H["Z"]; off = self.leap(y - first[0]) if two else y + first[0]; self.gap = float((np.abs(off) * self.flux).max()) / size      # half a swing on, everything has to be the other way round
            if self.gap < self.limit * (.4 if two else 1): break
            if two: y, y0 = y + off, y0 + off
            if not two and not mended: y, y0 = (y - first[0]) / 2, (y0 - (parts[0]["Z"][-2] if len(parts) > 1 else first[0] - (first[1] - first[0]))) / 2; self.b = None      # what dies out slowly is halved each time by taking the middle
            mended = not mended
        use = parts if two else [H]; n = N * len(use); flip = 1 if two or at % 2 else -1; k = 2 / n; ang = np.arange(1, n + 1) * math.pi / N; P = np.array([F.phi(a) for a in ang]); pick = lambda s, f: np.array([v for H in use for v in f(H[s])[q - 1::q]]) * flip
        Z, dZ, amps = pick("Z", lambda z: z[1:]), pick("K", lambda z: z), pick("A", lambda z: z)
        for i, a in enumerate(ang): Z[i] -= m.lift(o @ F.phi(a))
        rest = Z - P @ (k * P.T @ Z); [q.Set(0.0) for l in F.O for q in l]; b = np.concatenate([F.inside(rest[i:i + F.M]) for i in range(0, n, F.M)])[..., self.iron] * self.share; b = b.reshape(n, -1); G = b @ b.T + rest @ np.array([F.times(F.Kf.mat, z) for z in rest]).T      # weighed by the field they carry
        e, U = np.linalg.eigh((G + G.T) / 2); e, U = e[::-1][:F.more], U[:, ::-1][:, :F.more]; on = e > 1e-9 * max(float(e[0]), 1e-300); P = np.hstack([P, U * on * math.sqrt(n / 2)]); mean = lambda s: sum(H[s] for H in use) / len(use)
        X = k * P.T @ Z; rate = k * P.T @ dZ; Y = X[:2] + np.array([m.lift(o[:, a]) for a in (0, 1)]); rate[0], rate[1] = -F.om * Y[1], F.om * Y[0]      # exact for whatever repeats
        return dict(X=X, rate=rate, I=(k * P.T @ amps.reshape(n, -1)).T, heat=mean("heat"), sq=mean("sq"), volts=mean("vq"), rows=np.vstack([P[-1:] * (1 if two else -1), P[:-1]]))      # from angle nought


class Block:
    """Equations for all parts at once, as one matrix. Every pair of parts has the same pattern."""
    height = property(lambda self: len(self.r) - 1)
    def __init__(self, mat, m):
        v, c, r = (np.asarray(q) for q in mat.CSR()); r = r.astype(np.intp); n = len(r) - 1; k = np.diff(r); nz = len(c); row = np.repeat(np.arange(n), k); inner = np.arange(nz) - r[row]; self.m, self.nz = m, nz
        self.r = np.concatenate([np.arange(m)[:, None] * m * nz + m * r[:-1], ], axis=None); self.r = np.r_[self.r, m * m * nz]; self.at = [m * r[row] + b * k[row] + inner for b in range(m)]; self.v = np.zeros(m * m * nz); self.c = np.empty(m * m * nz, c.dtype)
        for a in range(m):
            for b in range(m): self.c[a * m * nz + self.at[b]] = c + b * n
    def put(self, a, b, v): self.v[a * self.m * self.nz + self.at[b]] = v
    def CSR(self): return self.v, self.c, self.r


class Swing(Field):
    """The field of alternating currents. Shares sources, space, forces and results with the steady field."""
    def __init__(self, run):
        m = run.job["magnetics"]; self.ac = m["swing"]; self.om = 2 * math.pi * float(self.ac["f"])
        if not self.om > 0: raise EngineError("frequency", "The frequency has to be more than zero.")
        self.tref = float(run.job.get("Tref", 20)); self.still = None
        if run.on["heat"]: self.warm = GridFunction(H1(run.mesh, order=2, **run.part)); self.warm.vec[:] = self.tref
        super().__init__(run); r = run; steady = lambda c: bool(c.get("steady")); self.m = 3 if self.pm or any(steady(c) for c in self.coils) else 2; self.n = 16 if self.m == 3 else 8 if self.iron else 4      # angles of a swing. Without a steady part the second half mirrors the first
        self.hard = self.ac.get("real", True) is not False and any(d in self.eddy for d in self.iron if d not in self.pm); self.more = (4 if run.clock else 6) if self.hard else 0; self.M = self.m + self.more; self.tunes = []; self.tuned = None; self.real = None
        self.th = np.arange(self.n) * (2 if self.m == 3 else 1) * math.pi / self.n; self.k = None; self.P = np.array([self.phi(t) for t in self.th]); self.rows = np.hstack([self.P, np.zeros((self.n, self.more))])
        self.hands = []      # how each coil's value splits into parts
        for c in self.coils: p = math.radians(float(c.get("phase") or 0)); self.hands.append(np.array([0, 0, ROOT]) if steady(c) else ROOT * np.array([math.cos(p), math.sin(p), 0]))
        self.hands = np.array(self.hands).reshape(-1, 3)[:, :self.m]; self.gale = ROOT * np.eye(3)[0][:self.m]      # the field from outside swings with the clock
        self.given = [c["U"] if c.get("U") is not None else c["amps"] for c in self.coils] + list(self.gust); self.slack = 1e-3 if not r.clock else max(5e-4, min(5e-3, r.clock.tol)) * (4 if any(q["mat"].get("bh") for q in r.dom.values()) else 1)      # a field that lags behind the metal's conductivity by a little moves a balance of heat in and out by a lot

    def phi(self, th): return np.array([math.cos(th), -math.sin(th), 1 / ROOT])[:self.m]
    def value(self, a): return self.clock.value(a) if self.clock else float(ev(a, {"pi": math.pi})) if isinstance(a, list) else float(a or 0)
    def top(self, a): return self.clock.top(a) if self.clock else abs(self.value(a))
    def amp(self, c): return self.value(c["U"] if c.get("U") is not None else c.get("amps", c.get("I")))      # only to see that there is something
    def remembers(self): return False

    def begin(self):
        """Set up the equations and solve the field for the starting temperature."""
        if hasattr(self, "V"): return
        r = self.r; mesh, m = r.mesh, self.m; self.log = r.log; self.prepare(); V = self.V; self.mem = Memory(self); n = V.ndof; self.nv = mesh.nv; t = time.time()
        M = self.M; self.C = [GridFunction(V) for _ in range(M)]; self.Y = [GridFunction(V) for _ in range(M)]; self.E = [[Parameter(0.0) for _ in self.mem.bits] for _ in range(M)]; self.Jc = [self.mem.density(y_, e) for y_, e in zip(self.Y, self.E)]; self.O = [[Parameter(0.0), Parameter(0.0)] for _ in range(M)]
        self.squares = {c["id"]: Parameter(0.0) for c in self.coils}; self.I = np.zeros((len(self.coils), M)); self.out_ = np.zeros((2, M)); self.X = np.zeros((m, n))
        if self.mem.heat: self.g = GridFunction(self.mem.L); self.gg = mesh.MaterialCF({d: .5 * sum(j[d] * j[d] for j in self.Jc[:m]) for d in self.eddy}, default=0); self.mem.qq = mesh.MaterialCF({d: j * j for d, j in self.mem.Je.items()}, default=0) if self.hard else self.mem.qq; self.gw = self.g * r.w * dx(definedon=r.mats(self.eddy))
        idx = self.S.idx; self.block = Block(self.Kf.mat, m); self.xy = self.S.xy; self.big = engine.DirectSolver(np.concatenate([idx + a * n for a in range(m)]), np.vstack([self.S.xy] * m)); self.S = self.big; self.idx = idx; self.kv = np.asarray(self.Kf.mat.CSR()[0]); self.mv = np.asarray(self.mem.M.mat.CSR()[0]); self.t1, self.t2 = self.Kf.mat.CreateColVector(), self.Kf.mat.CreateColVector(); r.meta["dofsM"] = int(m * len(idx))
        self.touched = [q for q in (["sigma"] if self.eddy or any(c.get("U") is not None for c in self.coils) else []) + ["mur"] if self.warm is not None and any(uses(r.dom[d]["mat"].get(q), "T") for d in r.dom)]
        self.mark = GridFunction(L2(mesh, order=0, dim=max(1, len(self.touched)))); self.markcf = CF(tuple(r.prop(q, self.warm, 1.0) for q in self.touched)) if self.touched else None; self.seen = None
        if self.curves:
            b = lambda a: self.curl(self.C[a]) + (CF(tuple(self.O[a])) if not r.axi else CF((0, self.O[a][1]))); u, v = V.TnT(); D = self.where = r.mats(list(self.curves)); Q = IntegrationRuleSpace(mesh, order=IRON // 2, definedon=D); q = dx(definedon=D, intrules=Q.GetIntegrationRules()); self.q = q; w = r.w
            self.bi = [b(a) for a in range(M)]; self.pt = [GridFunction(Q) for _ in range(3)]; p = self.pt; B = self.curl; self.push = LinearForm(V); self.push += (p[0] * B(v)[0] + p[1] * B(v)[1]) * w * q; self.slope = BilinearForm(V); self.slope += 0 * u * v * dx(intrules={TRIG: IntegrationRule([(1 / 3, 1 / 3)], [.5])}); self.slope += ((p[0] * B(u)[0] + p[1] * B(u)[1]) * B(v)[0] + (p[1] * B(u)[0] + p[2] * B(u)[1]) * B(v)[1]) * w * q
            self.spots = []
            for d in self.curves: Bn, Hn, _ = magnetics.curve(r.dom[d]["mat"]["bh"]); W = np.r_[0, np.cumsum(np.diff(Bn) * (Hn[1:] + Hn[:-1]) / 2)]; self.spots.append((np.flatnonzero(np.array(list(Q.GetDofs(r.mats([d]))), bool)), Bn, Hn, W))
            self.np = Q.ndof; self.D = None; self.gusts = [LinearForm(NU0 * InnerProduct(CF(o), self.curl(v)) * w * q).Assemble().vec.FV().NumPy().copy() for o in ((1, 0), (0, 1))] if self.winds else None
        self.groups = self.sorts(); r.tick("setup", t); self.fresh = False; self.off = 1.0; self.solved = None; self.meet(True); self.check(); self.fields()

    # -------------------------------------------------------------- real swings
    def uneven(self):
        """How far H is from an even wave in the solid iron, as a share of its square."""
        a = b = 0.0
        for (at, Bn, Hn, _), d in zip(self.spots, self.curves):
            if d not in self.eddy: continue
            h = self.hs[..., at]; B = (self.P @ self.bs[..., at].reshape(self.m, -1)).reshape(self.n, 2, -1); q = np.sqrt((B * B).sum(1)); H = np.interp(q, Bn, Hn); full = float((H * H).mean(0).sum()); a += full - .5 * float((h * h).sum()); b += full
        return a / b if b else 0.0

    def apart(self, q):
        """How far the metal and the currents have moved since these real swings were followed."""
        d = float((np.abs(self.V_ - q["V"]) * self.weights[:, None]).max(initial=0)) / ROOT
        if self.touched: a, b = self.now, q["marks"]; on = (a != 0) & (b != 0); d = max(d, float(np.abs(np.log(np.abs(a[on] / b[on]))).max(initial=0)))
        return d

    def near_(self): c = self.clock; o = [q for q in self.tunes if not c or q["t"] <= c.now * (1 + 1e-9) + 1e-300]; return min(o, key=self.apart) if o else None

    def check(self):
        """Follow real swings where the even wave is not enough and none like these have been followed yet."""
        if not self.hard or not self.V_.any(): return
        self.measure(self.V_); q = self.near_()
        if q is not None and self.apart(q) <= (.5 if self.clock else .1): return
        if self.uneven() < 2e-3: return
        X, rate, I = self.one; self.real = self.real or Real(self)
        z = self.real.follow(X, self.V_); m = self.m; self.lay(X, rate, I, self.V_[len(self.coils):]); self.g.Set(self.gg); g1 = self.g.vec.FV().NumPy().copy(); all_ = self.total(); wide = lambda a: np.vstack([a, np.zeros((self.more, *a.shape[1:]))]); U = np.array([self.mem.R[c["id"]] * i + z["rate"] @ w for c, i, w in zip(self.coils, z["I"], self.mem.W)]).reshape(len(self.coils), -1)
        self.tunes.append(dict(t=self.clock.now if self.clock else 0.0, V=self.V_.copy(), marks=self.now.copy() if self.touched else None, rows=z["rows"], X=z["X"] - wide(X), rate=z["rate"] - wide(rate), I=z["I"] - wide(I.T).T, heat=z["heat"] - g1, all=all_, size=self.measure(self.V_), even=self.shed(g1) / max(self.shed(z["heat"]), 1e-300), sq=z["sq"] - .5 * (z["I"] ** 2).sum(1), volts=z["volts"] - .5 * (U ** 2).sum(1)))
        self.put(X, self.V_)

    def shed(self, v):      # the heat in the solid iron
        g = self.g.vec.FV().NumPy(); hold = g.copy(); g[:] = v; o = sum(float(Integrate(self.g / self.mem.sig[d] * self.r.w * dx(definedon=self.r.mats([d])), self.r.mesh)) for d in self.curves if d in self.eddy); g[:] = hold; return o
    def total(self): return float(Integrate(self.gw, self.r.mesh))      # what goes with the heat in all solid parts together

    def tune(self, X, rate, I, V):
        """What the real swings differ by, added to the even wave."""
        q = self.near_(); self.tuned = q; n = len(self.coils); o = np.hstack([V[n:], np.zeros((2, self.more))]); self.odd = np.zeros((2, n))
        if q is None: self.rows = np.hstack([self.P, np.zeros((self.n, self.more))]); wide = lambda a: np.vstack([a, np.zeros((self.more, a.shape[1]))]); return wide(X), wide(rate), wide(I.T).T, o
        s = math.sqrt(self.measure(V) / q["size"]); all_ = self.total(); self.rows = q["rows"]; self.g.vec.FV().NumPy()[:] += (all_ / q["all"] if q["all"] else 0.0) * q["heat"]; X_, r_, I_ = s * q["X"], s * q["rate"], s * q["I"]; m = self.m; X_[:m] += X; r_[:m] += rate; I_[:, :m] += I; self.odd = s * s * np.array([q["sq"], q["volts"]]); return X_, r_, I_, o

    def fine(self, all_=False):
        """What the parts are at twice as many angles as were kept. In between: a cubic through the four around it, which doesn't ring where the swings have corners."""
        P = self.rows; n = len(P)
        if self.clock and not all_: return P
        s = 1 if self.m == 3 else -1; get = lambda k: P[k % n] * (1 if 0 <= k < n else s); o = np.empty((2 * n, P.shape[1])); o[::2] = P
        for i in range(n): o[2 * i + 1] = (9 * (P[i] + get(i + 1)) - get(i - 1) - get(i + 2)) / 16
        return o

    @staticmethod
    def most(o):
        while len(o) > 1: o = [IfPos(p - q, p, q) for p, q in zip(o[::2], o[1::2])] + o[len(o) & ~1:]      # in pairs: in one long row, every step would work out all those before it twice
        return o[0]

    # -------------------------------------------------------------- iron
    def inside(self, X):
        """The parts of B in every point inside the iron."""
        for q, v in zip(self.C, X): q.vec.FV().NumPy()[:] = v
        b = np.empty((len(X), 2, self.np)); g = self.pt[0]
        for a in range(len(X)):
            for i in (0, 1): g.Interpolate(self.bi[a][i], definedon=self.where); b[a, i] = g.vec.FV().NumPy()
        return b

    @staticmethod
    def curve(q, X, Y):      # Y over X for lengths q, and what the slope of the curve adds in the direction of travel
        j = np.clip(np.searchsorted(X, q, "right") - 1, 0, len(X) - 2); s = (Y[j + 1] - Y[j]) / (X[j + 1] - X[j]); z = np.maximum(q, 1e-9); v = np.where(q > 1e-9, (Y[j] + s * (q - X[j])) / z, s); return v, (s - v) / (z * z)

    def answer(self, k, b, slope=False):
        """The parts of H for these parts of B: the share of H(B(t)) that swings along with each. On request also how they change."""
        _, Bn, Hn, _ = self.spots[k]; P, c = self.P, 2 / self.n; B = (P @ b.reshape(self.m, -1)).reshape(self.n, 2, -1); v, up = self.curve(np.sqrt((B * B).sum(1)), Bn, Hn); h = c * (P.T @ (v[:, None] * B).reshape(self.n, -1)).reshape(self.m, 2, -1)
        return h if not slope else {(i, j): c * np.array([((P[:, i] * P[:, j])[:, None] * (v * (p == q) + up * B[:, p] * B[:, q])).sum(0) for p, q in ((0, 0), (0, 1), (1, 1))]) for i in range(self.m) for j in range(i, self.m)}

    def slopes(self):
        """How H changes with B in every point, from where the iron is thought to be."""
        for k, s in enumerate(self.spots):
            for q, d in self.answer(k, self.bs[..., s[0]], True).items(): self.D[q][:, s[0]] = d

    def place(self, b, h):
        """Move the iron to where the field now puts it. b is the B found, h the H that the straight-line law gave for it. Along with a coil
        it is H that the current sets, while B jumps about. So where B went too far, take the B that fits the H instead: that never overshoots."""
        for k, (at, Bn, Hn, _) in enumerate(self.spots):
            p = b[..., at]; want = (h[..., at] * p).sum((0, 1)); B = (self.P @ p.reshape(self.m, -1)).reshape(self.n, 2, -1); q = np.sqrt((B * B).sum(1)); c = 2 / self.n; lo, hi, z = (np.full(len(at), v) for v in (0.0, 1.0, 1.0))
            for _ in range(40):      # the share of B at which H, along B, comes to what is wanted
                j = np.clip(np.searchsorted(Bn, z * q, "right") - 1, 0, len(Bn) - 2); s = (Hn[j + 1] - Hn[j]) / (Bn[j + 1] - Bn[j]); f = c * ((Hn[j] + s * (z * q - Bn[j])) * q).sum(0) - want; hi, lo = np.where(f > 0, z, hi), np.where(f > 0, lo, z)
                new = z - f / np.maximum(c * (s * q * q).sum(0), 1e-300); new = np.where((new <= lo) | (new >= hi), (lo + hi) / 2, new); go = (np.abs(f) > 1e-11 * np.abs(want)) & (hi - lo > 1e-14)
                if not go.any(): break
                z = np.where(go, new, z)
            self.bs[..., at] = z * p; self.hs[..., at] = self.answer(k, z * p)

    def bent(self, b):      # what the slopes make of a change in B
        o = np.zeros_like(b)
        for (i, j), (xx, xy_, yy) in self.D.items():
            for p, q in {(i, j), (j, i)}: o[p, 0] += xx * b[q, 0] + xy_ * b[q, 1]; o[p, 1] += xy_ * b[q, 0] + yy * b[q, 1]
        return o

    def inner(self):
        """The mean stress and energy at every point inside the iron."""
        o = {k: np.zeros(self.np) for k in ("xx", "yy", "xy", "w")}; P, bs = (self.rows, self.inside(self.now_)) if self.tuned else (self.P, self.bs)
        for at, Bn, Hn, Wn in self.spots:
            B = (P @ bs[..., at].reshape(P.shape[1], -1)).reshape(len(P), 2, -1); q = np.sqrt((B * B).sum(1)); H = self.curve(q, Bn, Hn)[0][:, None] * B; j = np.clip(np.searchsorted(Bn, q, "right") - 1, 0, len(Bn) - 2)
            for n, z in (("xx", H[:, 0] * B[:, 0]), ("yy", H[:, 1] * B[:, 1]), ("xy", H[:, 0] * B[:, 1]), ("w", Wn[j] + (q - Bn[j]) * (np.sqrt((H * H).sum(1)) + Hn[j]) / 2)): o[n][at] = z.mean(0)
        return o

    def pushes(self, h):
        for i in (0, 1): self.pt[i].vec.FV().NumPy()[:] = h[i]
        self.push.Assemble(); return self.push.vec.FV().NumPy().copy()

    # -------------------------------------------------------------- the equations
    def times(self, mat, v): self.t1.FV().NumPy()[:] = v; self.t2.data = mat * self.t1; return self.t2.FV().NumPy().copy()
    def lift(self, X, o): return X if not self.winds else X + np.array([self.mem.lift(o[:, a]) for a in range(self.m)])

    def load_of(self, V):
        """The sources for these coil values and this field from outside, both split into parts."""
        me = self.mem; o = V[len(self.coils):]; f = np.zeros((self.m, self.V.ndof))
        for a in range(self.m):
            for i, (c, z) in enumerate(zip(self.coils, me.feeds)):
                if V[i, a]: f[a] += V[i, a] * (1 / me.R[c["id"]] if c.get("U") is not None else 1.0) * z
            if self.winds: f[a] += o[0, a] * me.winds[0] + o[1, a] * me.winds[1]
        if self.m == 3: f[2] += ROOT * me.base
        return f

    def residual(self, X, V, f):
        g = np.array([self.times(self.Kf.mat, q) for q in X]) - f; Y = self.lift(X, V[len(self.coils):]); g[0] -= self.om * self.mem.mass(Y[1]); g[1] += self.om * self.mem.mass(Y[0])
        if self.curves:
            o = V[len(self.coils):]
            for a in range(self.m):
                for i in (0, 1): self.O[a][i].Set(float(o[i, a]))
            h = self.hs + self.bent(self.inside(X) - self.bs)
            for a in range(self.m):
                g[a] += self.pushes(h[a])
                if self.winds: g[a] -= o[0, a] * self.gusts[0] + o[1, a] * self.gusts[1]
        return g

    def factor(self):
        """Take the equations as they are now apart, for quick solves."""
        r, m, b = self.r, self.m, self.block; t = time.time(); T = {}
        if self.curves:
            for k, d in self.D.items():
                for p, q in zip(self.pt, d): p.vec.FV().NumPy()[:] = q
                self.slope.Assemble(); T[k] = np.asarray(self.slope.mat.CSR()[0]).copy()
        for i in range(m):
            for j in range(m):
                q = T.get((min(i, j), max(i, j)), 0) + (self.kv if i == j else 0) + (-self.om * self.mv if (i, j) == (0, 1) else self.om * self.mv if (i, j) == (1, 0) else 0); b.put(i, j, q)
        r.tick("assemble", t); t = time.time(); n = self.V.ndof; self.cap = None; z = self.mem.ranks
        if z:
            U = []
            for q, _ in z:
                for a in (0, 1): u = np.zeros(m * n); u[a * n:(a + 1) * n] = q; U.append(u)
            Z = [self.big.solve(b, U[0])]; Z += [self.big.again(u) for u in U[1:]]; self.Z = np.array(Z); self.zz = np.array([u[self.big.idx] for u in U]); k = len(z); c = np.zeros((2 * k, 2 * k))
            for i, (_, s) in enumerate(z): c[2 * i, 2 * i + 1] = 1 / (self.om * s); c[2 * i + 1, 2 * i] = -1 / (self.om * s)
            self.cap = np.linalg.inv(c + self.zz @ self.Z.T)
        else: self.big.solve(b, np.ones(m * n))
        self.off = 0.0; r.tick("linear solve", t); r.steps += 1; r.meta["residualM"] = self.big.worst

    def mine(self): return hasattr(self.big, "redo") if self.big.slow else engine.DirectSolver.last is self.big
    def invert(self, g):
        t = time.time(); d = self.big.again(g.ravel()); d = d - (self.cap @ (self.zz @ d)) @ self.Z if self.cap is not None else d; o = np.zeros_like(g); o.ravel()[self.big.idx] = d; self.r.tick("linear solve", t); return o

    def settle(self, V, X):
        """The field that balances these sources, starting from X."""
        f = self.load_of(V); size = lambda q: float(np.abs(q).max()); hist = []
        if not self.curves:
            if not self.mine() or self.off > .06: self.factor()
            for it in range(25):
                if it > 12 or len(hist) > 1 and hist[-1] > .5 * hist[-2]: self.factor()
                d = self.invert(self.residual(X, V, f)); X = X - d; e = size(d) / max(size(X), 1e-300); hist.append(e)
                if self.off == 0 or e < 1e-7: return X
            raise EngineError("diverged", "The magnetic field could not be solved.")
        cold = self.D is None or self.off > .06
        if self.D is None:      # to begin with, one permeability everywhere
            m = self.m; nu = np.zeros(self.np); self.bs = np.zeros((m, 2, self.np)); self.hs = np.zeros_like(self.bs)
            for at, Bn, Hn, _ in self.spots: nu[at] = np.interp(1.5, Bn, Hn) / 1.5
            self.D = {(i, j): np.array([nu, 0 * nu, nu]) * (i == j) for i in range(m) for j in range(i, m)}
            new = False
        else: new = not self.mine() or self.off > .06
        goal = 1e-4 if self.clock else 1e-6; last = 1e300; best = 1e300; ease = 1.0; far = lambda q: math.sqrt(float((q * q).sum()))
        for it in range(80):
            if it > 11 and last > .02: return self.careful(X, V, f, goal)
            if new: self.slopes()
            if new or not self.mine(): self.factor()
            Y = X - self.invert(self.residual(X, V, f)); b = self.inside(Y); h = self.hs + self.bent(b - self.bs)
            if not np.isfinite(h).all(): raise EngineError("diverged", "The magnetic field could not be solved.")
            self.place(b, h if ease == 1 else self.hs + ease * (h - self.hs)); e = far(b - self.bs) / max(far(b), 1e-300); move = size(Y - X) / max(size(Y), 1e-300); X = Y
            if not self.clock: self.log(f"magnetic field, step {it + 1}: change {max(e, move):.1e}")
            if e < goal and move < 10 * goal: return X
            new = max(e, .1 * move) > .15 * last or cold and it < 2; last = max(e, .1 * move)
            if it > 15 and it % 6 == 0: ease = max(.3, .7 * ease) if last > .5 * best else ease; best = min(best, last)
        raise EngineError("diverged", "The magnetic field did not settle. Check the magnetisation curve of the iron.")

    def careful(self, X, V, f, goal):
        """Slower but sure: every step has to bring the equations closer to balance. For iron that a steady field has filled on one side."""
        size = lambda q: float(np.abs(q).max())
        def look(X):
            self.bs = b = self.inside(X); self.hs = h = np.empty_like(b)
            for k, s in enumerate(self.spots): h[..., s[0]] = self.answer(k, b[..., s[0]])
            return self.residual(X, V, f)
        g = look(X)
        for it in range(120):
            self.slopes(); self.factor(); d = self.invert(g); W = self.weights_(); norm = lambda q: float((q.ravel()[self.big.idx] ** 2 * W).sum()); now = norm(g); s = 1.0
            while True:
                Y = X - s * d; q = look(Y); then = norm(q)
                if then <= (1 - .2 * s) * now or s < 1e-3: break
                s *= .5
            X, g = Y, q; e = s * size(d) / max(size(X), 1e-300); self.log(f"magnetic field, careful step {it + 1}: change {e:.1e}") if not self.clock else None
            if e < 10 * goal and s == 1: return X
        raise EngineError("diverged", "The magnetic field did not settle. Check the magnetisation curve of the iron.")

    def weights_(self):      # what one unit of each unknown weighs in the equations
        if not hasattr(self, "diag"): v, c, r = self.block.CSR(); self.diag = np.flatnonzero(np.asarray(c) == np.repeat(np.arange(len(r) - 1), np.diff(r)))
        d = np.abs(self.block.v[self.diag])[self.big.idx]; return 1 / np.maximum(d, 1e-12 * d.max())

    # -------------------------------------------------------------- keeping up with time and temperature
    def heed(self):
        """Feel the temperature of the heat solve."""
        T = self.r.G.get("T")
        if self.warm is not None and T is not None: self.warm.vec.FV().NumPy()[:] = T.vec.FV().NumPy()

    def drift(self):
        """By how much the materials have changed since the field last took notice."""
        if not self.touched: return 0.0 if self.seen is not None else 1.0
        self.mark.Set(self.markcf, definedon=self.r.mats(list(self.r.dom))); v = self.mark.vec.FV().NumPy().copy(); self.now = v; return 1.0 if self.seen is None else float(np.abs(v / np.where(self.seen == 0, 1, self.seen) - 1)[self.seen != 0].max(initial=0))

    def weigh(self):
        if self.touched:
            if "mur" in self.touched: self.Kf.Assemble(); self.kv = np.asarray(self.Kf.mat.CSR()[0])
            self.mem.weigh(); self.mv = np.asarray(self.mem.M.mat.CSR()[0])
        self.seen = self.now if self.touched else True

    def sorts(self):
        """Sources that rise and fall together, as (their common course, what they are when it stands at one). Constant ones form one group."""
        o = {}; k = len(self.coils)
        for i, a in enumerate(self.given):
            hand = self.hands[i] if i < k else self.gale
            if not self.top(a): continue
            timed = self.clock is not None and isinstance(a, list) and uses(a, "t"); key = json.dumps(a) if timed else ""; V = o.setdefault(key, (a if timed else None, np.zeros((k + 2, self.m))))[1]; V[i] += (1.0 if timed else self.value(a)) * hand
        if self.m == 3 and "" not in o and np.abs(self.mem.base).max() > 0: o[""] = (None, np.zeros((k + 2, self.m)))
        return list(o.values())

    def state(self): return sum((self.value(a) if a is not None else 1.0) * V for a, V in self.groups) if self.groups else np.zeros((len(self.coils) + 2, self.m))

    def meet(self, exact=False):
        """Bring the field up to date: with the sources at this moment, and with the temperatures when they have moved far enough."""
        d = self.drift()
        if d > (1e-9 if exact else self.slack): self.weigh(); self.off += d; self.solved = None; self.r.meta["fieldSolves"] = self.r.meta.get("fieldSolves", 0) + 1
        V = self.state()
        if not self.curves:
            if self.solved is None:
                base = self.mem.base; old = getattr(self, "basis", None); self.basis = []
                for i, (a, q) in enumerate(self.groups):
                    self.mem.base = base if a is None else 0 * base; self.basis.append(self.settle(q, old[i] if old else np.zeros((self.m, self.V.ndof))))
                self.mem.base = base; self.solved = True
            X = sum((self.value(a) if a is not None else 1.0) * b for (a, _), b in zip(self.groups, self.basis)); k = 1.0
        else:
            size = self.measure(V); k = 1.0; X = self.X
            if self.solved is not None and (np.abs(V - self.solved) * self.weights[:, None]).max(initial=0) <= (1e-9 if exact else .8 * self.slack): k = math.sqrt(size / self.measure(self.solved)) if self.measure(self.solved) else 0.0
            else: X = self.X = self.settle(V, self.X * (math.sqrt(size / self.measure(self.solved_)) if hasattr(self, "solved_") and self.measure(self.solved_) else 1.0)) if size else 0 * self.X; self.solved = self.solved_ = V.copy()
            X = k * X
        self.put(X, V)

    def measure(self, V):
        """One number for how strong the sources are, magnets aside."""
        if not hasattr(self, "weights"): self.weights = np.array([1 / t if t else 0.0 for t in map(self.top, self.given)])
        return float(((V * self.weights[:, None]) ** 2).sum()) if self.m == 2 else 1.0

    def lay(self, X, rate, I, o):
        """Give these parts to everything that reads the field and its currents."""
        me = self.mem
        for a in range(len(X)):
            self.C[a].vec.FV().NumPy()[:] = X[a]; self.Y[a].vec.FV().NumPy()[:] = rate[a]
            for i in (0, 1): self.O[a][i].Set(float(o[i, a]))
            for q, e in zip(me.bits, self.E[a]): e.Set(-(float(q["m"] @ rate[a]) + (me.k * q["own"][1] * I[q["own"][0]][a] if q["own"] else 0)) / q["s"])

    def put(self, X, V):
        """Lay this field and its currents out for the results."""
        me, k = self.mem, len(self.coils); o = V[k:]; self.keep = getattr(self, "keep", {}); Y = self.lift(X, o); rate = np.zeros_like(X); rate[0] = -self.om * Y[1]; rate[1] = self.om * Y[0]; self.V_ = V.copy(); m = self.m
        I = np.array([[(V[i, a] - float(me.W[i] @ rate[a])) / me.R[c["id"]] if c.get("U") is not None else V[i, a] for a in range(m)] for i, c in enumerate(self.coils)]).reshape(k, m); self.one = (X.copy(), rate, I)
        if me.heat: self.lay(X, rate, I, o); self.g.Set(self.gg)
        self.odd = np.zeros((2, k))
        if self.hard: self.measure(V); X, rate, I, o = self.tune(X, rate, I, V)
        self.now_, self.out_, self.rate, self.I = X, o, rate, I; self.lay(X, rate, I, o); [q.Set(float(v)) for l, k_ in zip(getattr(self, "Ip", []), self.I) for q, v in zip(l, k_)]
        for i, c in enumerate(self.coils): self.squares[c["id"]].Set(.5 * float(I[i] @ I[i]) + float(self.odd[0, i]))
        self.k = None; self._fs = {}; self.fade(); self.__dict__.pop("mean", None); self.__dict__.pop("_m", None); self.at()

    def solve(self): self.begin(); self.heed(); self.meet(True); self.check() if not self.clock else None
    def reshape(self):      # the parts have moved
        self.Kf.Assemble(); self.kv = np.asarray(self.Kf.mat.CSR()[0]); self.mem.weigh(); self.mv = np.asarray(self.mem.M.mat.CSR()[0]); self.solved = None; self.off = max(self.off, 1e-9)      # the equations worked out last are close to these, but not the same

    def follow(self):
        """After a heat solve: whether the field had to change with the temperatures. Not much more than a dozen rounds are ever needed."""
        if not self.touched: return False
        old = self.warm.vec.FV().NumPy().copy(); self.heed(); new = self.warm.vec.FV().NumPy(); d = float(np.abs(new - old).max()); 
        if d <= max(1e-4 * float(np.abs(new - self.tref).max()), 2e-3): return False
        self.meet(True); self.check(); return True

    def heat(self):
        out = []; dom = self.r.dom
        for c in self.coils:
            for p in c["parts"]:
                d = p["region"]; s = dom[d]["mat"].get("sigma")
                if s not in (None, 0) and d not in self.eddy: out.append(dict(region=d, Q=["/", ["*", self.wound[d] ** 2 / c["fill"], ["par", self.squares[c["id"]]]], s], coil=c["id"]))
        return out + ([dict(region=d, Q=["/", ["par", self.g], dom[d]["mat"]["sigma"]], eddy=True) for d in self.eddy] if self.mem.heat else [])

    # -------------------------------------------------------------- one moment of a swing
    def at(self, i=0):
        """Everything the steady field knows how to work out, at one of the angles of a swing."""
        p = self.rows[i]; self.A.vec.FV().NumPy()[:] = p @ self.now_; self.feed(self.I @ p, self.out_ @ p); self.mem.show(p @ self.rate, self.I @ p)
    def moments(self, fn):
        """What a function of the momentary field gives at every angle of a swing."""
        out = []
        for i in range(len(self.rows)):
            self.at(i); self.k = i; self.__dict__.pop("_f", None)
            if i in self._fs: self._f = self._fs[i]
            out.append(fn())
            if hasattr(self, "_f"): self._fs[i] = self._f
        self.k = None; self.__dict__.pop("_f", None); self.at(); return np.array(out)

    def peak(self, q):
        """The value furthest from zero that a quantity reaches between the angles it is known at."""
        if self.tuned:      # real swings have corners: a parabola through the largest and the two beside it
            q = q.reshape(len(q), -1); i = np.abs(q).argmax(0); a, b, c = (np.take_along_axis(q, ((i + k) % len(q))[None], 0)[0] for k in (-1, 0, 1)); w = a - 2 * b + c; return b - np.where(w * b < 0, (c - a) ** 2 / (8 * np.where(w == 0, 1, w)), 0)
        n = len(q); a = np.arange(n) * 2 * math.pi / n; z = np.linspace(0, 2 * math.pi, 145)[:-1]; I = sum((1.0 if 2 * h in (0, n) else 2.0) * np.cos(h * (z[:, None] - a)) for h in range(n // 2 + 1)) / n
        g = I @ q; i = np.abs(g).argmax(0); return np.take_along_axis(g, i[None], 0)[0]

    # -------------------------------------------------------------- results over a whole swing
    def fields(self):
        super().fields(); r, mesh, m = self.r, self.r.mesh, self.M; w = self.w; flat = lambda a: a == 2 and self.m == 3; self.Bc = [self.curl(q) + (CF(tuple(o)) if not r.axi else CF((0, o[1]))) for q, o in zip(self.C, self.O)]
        self.Jall_ = [mesh.MaterialCF({**{d: self.wound[d] * self.amp_(i, a) for i, c in enumerate(self.coils) for d in [p["region"] for p in c["parts"]] if d not in self.eddy}, **self.Jc[a]}, default=0) for a in range(m)]
        self.Hc = [self.nu * (b - (ROOT * self.Br if flat(a) else CF((0, 0)))) for a, b in enumerate(self.Bc)]      # outside iron
        self.wc = .25 * sum(self.nu * InnerProduct(b - (ROOT * self.Br if flat(a) else CF((0, 0))), b - (ROOT * self.Br if flat(a) else CF((0, 0)))) for a, b in enumerate(self.Bc)); self.plain = mesh.Materials("|".join([*(d for d in r.dom if d not in self.curves), magnetics.AIR]))

    def amp_(self, i, a):
        if not hasattr(self, "Ip"): self.Ip = [[Parameter(float(q)) for q in k] for k in self.I]
        return self.Ip[i][a]

    def means(self):
        """The mean stress and energy inside the iron, at its points."""
        if not hasattr(self, "mean"): self.mean = self.inner()
        out = []
        for k in ("xx", "yy", "xy", "w"):
            if k not in self.keep: self.keep[k] = GridFunction(self.pt[0].space)
            self.keep[k].vec.FV().NumPy()[:] = self.mean[k]; out.append(self.keep[k])
        return out

    def nodal(self):
        """The force on every node, on average over a swing. At one angle of it: as for a steady field."""
        if self.k is not None: return super().nodal()
        if hasattr(self, "_m"): return self._m
        r = self.r; mesh, w = r.mesh, r.w; U = VectorH1(mesh, order=2); v = U.TestFunction(); g = Grad(v); f = LinearForm(U); S = lambda q: .5 * sum(q(h, b) for h, b in zip(self.Hc, self.Bc)); co = S(lambda h, b: InnerProduct(h, b)) - self.wc
        form = lambda xx, yy, xy, co: (-((xx - co) * g[0, 0] + (yy - co) * g[1, 1] + xy * (g[0, 1] + g[1, 0]) - (co * v[0] / x if r.axi else 0)) * w).Compile()
        f += form(S(lambda h, b: h[0] * b[0]), S(lambda h, b: h[1] * b[1]), S(lambda h, b: .5 * (h[0] * b[1] + h[1] * b[0])), co) * dx(definedon=self.plain, bonus_intorder=1)
        if self.curves: a, b, c, e = self.means(); f += form(a, b, c, a + b - e) * self.q
        f.Assemble(); self._m = (U, f.vec.FV().NumPy().copy()); return self._m

    def lorentz(self, ids, at):
        if self.k is not None: return super().lorentz(ids, at)
        D = self.r.mats(ids); w = self.r.w * self.turn; axi = self.r.axi; S = lambda i: .5 * sum(j * b[i] for j, b in zip(self.Jall_, self.Bc)); fx, fy = -S(1), S(0); I = lambda c: float(Integrate(c * w * dx(definedon=D), self.r.mesh)); return np.array([0.0 if axi else I(fx), I(fy), 0.0 if axi else I((x - at[0] * MM) * fy - (y - at[1] * MM) * fx)])

    def adrift(self):      # coils that are each other's return side, such as three phases, add up to nothing at every moment
        if not self.loose: return False
        q = np.array([self.nets[c["id"]] * np.asarray(self.I[i], float) for i, c in enumerate(self.coils)]); return bool(np.abs(q.sum(0)).max() > 1e-6 * max(np.abs(q).sum(0).max(), 1e-300))

    def stored(self):
        r = self.r; super().stored() if self.adrift() or any(self.out_.ravel()) else None
        depth = 2 * math.pi * x if r.axi else r.job["thickness"] * MM; o = float(Integrate(self.wc * r.w * dx(definedon=self.plain), r.mesh) + .25 * sum(Integrate(self.ring(c, c) * depth * dx(definedon=self.far, bonus_intorder=4), r.mesh) for c in self.C))
        return o + (float(Integrate(self.means()[3] * r.w * self.q, r.mesh)) if self.curves else 0.0)

    def coil_data(self):
        """Of each coil: rms current and voltage, the power it draws and what it looks like from outside."""
        if hasattr(self, "_coils"): return self._coils
        r, me = self.r, self.mem; out = []; T0 = me.T0; rms = lambda q, more=0.0: math.sqrt(max(.5 * float(q @ q) + float(more), 0.0))
        for i, (c, q) in enumerate(zip(self.coils, self.hands)):
            ids = [p["region"] for p in c["parts"]]; solid = any(d in self.eddy for d in ids); D = dx(definedon=r.mats(ids)); I = self.I[i]; o = dict(id=c["id"], regions=ids, N=c["N"], I=rms(I, self.odd[0, i]), steady=bool(c.get("steady")), phase=math.degrees(math.atan2(I[1], I[0])) if I[:2].any() else 0.0); o["density"] = max(c["N"] * o["I"] / self.area[d] / c["fill"] for d in ids)
            have = all(r.dom[d]["mat"].get("sigma") not in (None, 0) for d in ids); R = me.R[c["id"]]
            if have and not solid: R = float(c.get("Rx") or 0) + float(Integrate(r.mesh.MaterialCF({d: self.wound[d] ** 2 / c["fill"] / r.expr(r.dom[d]["mat"]["sigma"], T0) for d in ids}, default=0) * r.w * D, r.mesh))      # as warm as it is now
            if have: o["loss"] = self.eddy_loss(ids) if solid and self.tuned else float(Integrate(sum(j * j for j in self.Jall_) / 2 / r.mesh.MaterialCF({d: me.sig[d] for d in ids if d in me.sig}, default=1) * r.w * D, r.mesh)) if solid else (R - float(c.get("Rx") or 0)) * o["I"] ** 2; o["R"] = o["loss"] / o["I"] ** 2 if o["I"] else R - float(c.get("Rx") or 0)
            if not (self.loose and self.nets[c["id"]]):
                link = np.array([float(me.W[i] @ y_) for y_ in self.rate]); U = (R if have else 0.0) * I + link; o["U"] = rms(U, self.odd[1, i]); o["power"] = .5 * float(U @ I); S = o["U"] * o["I"]
                if not o["steady"] and o["I"]: o["Z"] = o["U"] / o["I"]; o["L"] = float(link[1] * I[0] - link[0] * I[1]) / float(I[:2] @ I[:2]) / self.om; o["pf"] = o["power"] / S if S else 0.0
                o["linked"] = math.hypot(link[0], link[1]) / self.om if not self.tuned else float(np.abs(self.fine() @ np.array([0.0 if a == 2 and self.m == 3 else float(me.W[i] @ q) for a, q in enumerate(self.lift(self.now_, self.out_))])).max()); o["bare"] = not have
            out.append(o)
        self._coils = out; return out

    def eddy_loss(self, ids):
        if self.tuned: return sum(float(Integrate(self.g / self.mem.sig[d] * self.r.w * dx(definedon=self.r.mats([d])), self.r.mesh)) for d in ids)
        return float(Integrate(sum(q[d] * q[d] / self.mem.sig[d] * self.r.w / 2 * dx(definedon=self.r.mats([d])) for d in ids for q in self.Jc[:self.m]), self.r.mesh)) if ids else 0.0

    def views(self, R):
        """What the pictures show. R: the smoothed parts of B."""
        r, m = self.r, self.m; mesh = r.mesh; sq = lambda q: sum(b[q] * b[q] for b in R[:2]); T = self.fine() if self.tuned else None
        top = self.reach(R)
        bx, by = (sqrt(sq(i) + 1e-24) + (sqrt(R[2][i] ** 2 / 2 + 1e-24) if m == 3 else 0) if T is None else sqrt(self.most([(lambda q: q * q)(sum(float(p) * b[i] for p, b in zip(t, R))) for t in T]) + 1e-24) for i in (0, 1)); b = self.raw_top(); h = mesh.MaterialCF({d: c(b) for d, c in self.curves.items()}, default=self.nu * b); mu = mesh.MaterialCF({d: b / (MU0 * c(b) + 1e-12) for d, c in self.curves.items()}, default=1 / (MU0 * self.nu))
        lines = lambda a: self.C[a] * (x * x * 2 * math.pi if r.axi else 1) + (self.O[a][1] * math.pi * x * x if r.axi else self.O[a][0] * y - self.O[a][1] * x)
        F = dict(B=(top, None), Bx=(bx, None), By=(by, None), H=(h, None), flux=(lines(0), None), fluxq=(-lines(1), None))
        if m == 3: F["flux0"] = (lines(2) / ROOT, None)
        if self.soft: F["mur"] = (mu, self.soft)
        if self.J or self.eddy: j2 = sum(j * j for j in self.Jall_[:m]) / 2; F["Jc"] = (sqrt((j2 if T is None else mesh.MaterialCF({d: IfPos(self.g, self.g, 0) for d in self.eddy}, default=j2)) + 1e-300), [d for d in r.dom if d in self.J or d in self.eddy])
        have, cf = self.demag()
        if have: F["demag"] = (cf, have)
        return F

    def reach(self, B):
        """The largest size that a field reaches during a swing, from its parts."""
        if self.tuned: return sqrt(self.most([(lambda u, v: u * u + v * v)(*(sum(float(p) * b[i] for p, b in zip(t, B)) for i in (0, 1))) for t in self.fine()]) + 1e-24)
        sq = lambda i, j: sum(b[i] * b[j] for b in B[:2]); xx, yy, xy_ = sq(0, 0), sq(1, 1), sq(0, 1)
        if self.m == 2: return sqrt((xx + yy) / 2 + sqrt((xx - yy) ** 2 / 4 + xy_ ** 2 + 1e-40) + 1e-24)      # half the long way across the ellipse it goes round
        o = []      # with a steady part: the largest at any of these angles
        for t in np.arange(48) * math.pi / 24: p = self.phi(t); u, v = (sum(p[a] * B[a][i] for a in range(3)) for i in (0, 1)); o.append(u * u + v * v)
        return sqrt(self.most(o) + 1e-24)

    def raw_top(self): return self.reach(self.Bc)

    def demag(self):
        r = self.r; T = self.warm if self.warm is not None else CF(self.tref); have = [d for d in self.pm if r.dom[d]["mat"].get("Hcj") not in (None, 0)]; o = {}
        for d in have: u = self.direction(d); h = [InnerProduct(q, u) for q in self.Hc]; o[d] = (self.most([-sum(float(p) * k for p, k in zip(t, h)) for t in self.fine()]) if self.tuned else sqrt(h[0] * h[0] + h[1] * h[1] + 1e-24) - h[2] / ROOT) / r.expr(r.dom[d]["mat"]["Hcj"], T)
        return have, r.mesh.MaterialCF(o, default=0)

    def report(self):
        o = super().report(); ax = 1 if self.r.axi else 0
        for b in o["bodies"]:
            q = self.peak(self.moments(lambda: Field.pull(self, b["regions"]))); b["Fxp"], b["Fyp"], b["torquep"] = (float(k) for k in q)
        ins = [c.get("power") for c in o["coils"]]; loss = sum(c.get("loss", 0.0) + self.rx(c["id"]) * c["I"] ** 2 for c in o["coils"]); held = self.eddy_loss([d for d in self.eddy if d not in self.J]); o["swing"] = dict(f=self.om / 2 / math.pi, induced=held, steady=self.m == 3)
        if self.tuned: o["swing"]["real"] = dict(runs=len(self.tunes), even=self.tuned["even"], gap=self.real.gap)
        if self.om and ins and all(q is not None for q in ins) and not any(self.out_.ravel()) and not any(c.get("bare") for c in o["coils"]): o["swing"].update(drawn=float(sum(ins)), lost=float(loss + held))
        return o

    def rx(self, id): return next(float(c.get("Rx") or 0) for c in self.coils if c["id"] == id)

    def beyond(self, p):
        """Out there: the largest field during a swing, and how far each direction gets."""
        hold = self.outside; out = []
        for a in range(self.M):
            self.A.vec.FV().NumPy()[:] = self.now_[a]; self.outside = [float(q) for q in self.out_[:, a]]; self.net = sum(p_["way"] * c["N"] * self.I[i][a] * self.turn for i, c in enumerate(self.coils) for p_ in c["parts"]); out.append(super().beyond(p))
        self.outside = hold; self.at(); b = np.array(out); w = self.fine() @ b if self.tuned else np.array([self.phi(q) for q in np.linspace(0, 2 * math.pi, 361)]) @ b[:self.m]; return np.abs(w).max(0), float(np.hypot(*w.T).max())

    def probe(self, p):
        q, ids = p["qty"], p.get("regions", [])
        if q in ("mFxp", "mFyp", "mTqp"):
            i = ("mFxp", "mFyp", "mTqp").index(q); return float(np.reshape(self.peak(self.moments(lambda: Field.force(self, ids, p.get("about"))[i])), -1)[0])
        if q == "meddy":
            mine = [d for d in ids if d in self.eddy]
            if not mine: raise EngineError("probe", "No current is induced here. That takes a solid conductor.")
            return self.eddy_loss(mine)
        if q in ("mcur", "mvolt", "mloss", "mres", "mlink", "mind", "mpow", "mpf", "mimp"):
            cs = [c for c in self.coil_data() if set(c["regions"]) & set(ids)]
            if not cs: raise EngineError("probe", "This region isn't part of a coil.")
            k = dict(mcur="I", mvolt="U", mloss="loss", mres="R", mlink="linked", mind="L", mpow="power", mpf="pf", mimp="Z")[q]; c = cs[0]
            if c["bare"] if "bare" in c else False:
                if q in ("mvolt", "mpow", "mpf", "mimp"): raise EngineError("probe", "The material of this coil has no electrical conductivity.")
            if k in ("loss", "R") and k not in c: raise EngineError("probe", "The material of this coil has no electrical conductivity.")
            if k not in c: raise EngineError("probe", "This coil has no return side in the drawing, so its voltage and flux have no fixed value. Add the return side, or a mirror line the field runs along." if "U" not in c else "A steady current has none of this." if c["steady"] else "This coil carries no current.")
            return float(sum(c_[k] for c_ in cs) if q in ("mloss", "mpow") else c[k])
        return super().probe(p)

    def edge_flux(self, edges):
        """The most flux that passes these edges during a swing."""
        hold = self.b0; q = []
        for a in range(self.M if self.tuned else self.m): self.at_part(a); q.append(super().edge_flux(edges))
        self.at()
        if self.tuned: return float(np.abs(self.fine() @ np.array(q)).max())
        return math.hypot(q[0], q[1]) + (abs(q[2]) / ROOT if self.m == 3 else 0.0)
    def at_part(self, a): self.A.vec.FV().NumPy()[:] = self.now_[a]; [o.Set(float(q)) for o, q in zip(self.out, self.out_[:, a])]
