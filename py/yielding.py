"""Metal that yields.

Stress grows with stretch until the metal starts to flow; from there on part of the stretch stays for good. The rule is that of von
Mises, with any strength curve: how much stress the metal takes after so much permanent stretch. The curve can scale with
temperature, and part of the hardening can move along with the load instead of growing the same way for push and pull.

Everything is worked out at three points of every triangle, for all triangles at once, and handed to the solver as forces and
stiffness, next to the parts that stay elastic. Those three points also carry a straight field over the triangle, which is what
drawings and measurements read. With large movement the same rule works on logarithmic strain (Miehe, Apel, Lambrecht 2002),
which stays right for stretches of any size.
"""
import math, time
import numpy as np
from ngsolve import *
from ngsolve.fem import IntegrationRule
import engine
from engine import EngineError, MM

LAT = [(1, 0), (0, 1), (0, 0), (.5, .5), (0, .5), (.5, 0)]      # corners and edge middles of a triangle
GP = [(1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)]
CORNERS = np.linalg.inv(np.array([[p, q, 1 - p - q] for p, q in GP]))      # from those three points to the corners
ENDS = ((0, 1), (1, 2), (0, 2))      # which corners an edge middle lies between
NP = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "atan": np.arctan, "abs": np.abs, "step": lambda a: (np.asarray(a) > 0) * 1.0, "min": np.minimum, "max": np.maximum,
      "if": lambda c, a, b: np.where(np.asarray(c) > 0, a, b), "mod": lambda a, b: a - b * np.floor(a / b)}


def number(a, env):
    """A formula worked out for many points at once."""
    if isinstance(a, (int, float)): return float(a)
    if a[0] == "var":
        if a[1] not in env: raise EngineError("expr", f"'{a[1]}' can't be used here.")
        return env[a[1]]
    if a[0] == "call": return NP[a[1]](*[number(q, env) for q in a[2:]])
    if a[0] == "neg": return -number(a[1], env)
    if a[0] == "par": return float(a[1].Get())
    l, r = number(a[1], env), number(a[2], env); return l + r if a[0] == "+" else l - r if a[0] == "-" else l * r if a[0] == "*" else l / r if a[0] == "/" else l ** r


def mises(a): return np.sqrt(.5 * ((a[..., 0] - a[..., 1]) ** 2 + (a[..., 1] - a[..., 2]) ** 2 + (a[..., 2] - a[..., 0]) ** 2) + 3 * a[..., 3] ** 2)


def wanted(r):
    """The regions whose metal can yield here."""
    if not r.job["physics"].get("yields") or r.calm or r.beam or r.plate or not r.on["structure"]: return []
    ids = [d for d in r.solids if r.dom[d]["mat"].get("hard") and r.dom[d]["mat"].get("yield")]
    if ids and r.job["physics"].get("follow") and (r.on["magnetic"] or r.on["static"]): raise EngineError("yields", "Metal that yields and a field that follows the movement don't work together yet. Switch one of them off.")
    return ids


class Law:
    """What many points of metal do, each with its own past. Strains and permanent strains are [xx, yy, zz, xy], shear as the whole angle.
    A past is (permanent strain, how much of it in all, by how much the middle of the elastic range has moved)."""
    def __init__(self, kinds, which, free):      # kinds: (strength curve [[stretch, times the first strength], ...], share that moves); which: the kind of every point; free: nothing holds the points through the thickness
        self.free = free; self.calm = False; self.which = which;      # calm: as if nothing could yield
        self.kinds = [(np.array([q[0] for q in c], float), np.array([q[1] for q in c], float)) for c, _ in kinds]; self.shift = np.array([m for _, m in kinds], float)[which]
        self.sets = [np.flatnonzero(which == k) for k in range(len(kinds))]
    def strength(self, p, i=None):
        """How many times the first strength after so much permanent stretch, and how fast that grows."""
        R, H = np.ones(len(p)), np.zeros(len(p)); w = self.which if i is None else self.which[i]
        for k, (x_, y_) in enumerate(self.kinds):
            if len(x_) < 2: R[w == k] = y_[0]; continue
            j = w == k; q = p[j]; n = np.clip(np.searchsorted(x_, q, "right") - 1, 0, len(x_) - 1); s = np.r_[np.diff(y_) / np.diff(x_), 0.0]; R[j] = y_[n] + s[n] * (q - x_[n]); H[j] = s[n]
        return R, H
    def soaked(self, p0, p1, b0, way, s):
        """The work that went into flowing on from p0 to p1, exact for a flow that keeps its direction."""
        W = np.zeros(len(p0))
        for k, (x_, y_) in enumerate(self.kinds):
            j = self.sets[k]; at = np.r_[0.0, np.cumsum(np.diff(x_) * .5 * (y_[1:] + y_[:-1]))]
            def upto(q): n = np.clip(np.searchsorted(x_, q, "right") - 1, 0, len(x_) - 1); return at[n] + (q - x_[n]) * .5 * (y_[n] + np.interp(q, x_, y_))
            W[j] = upto(p1[j]) - upto(p0[j])
        dp = p1 - p0; return s * W + self.shift * s * dp * (1 - self.strength(p0)[0]) + 1.5 * dp * ((b0[:, :3] * way[:, :3]).sum(1) + 2 * b0[:, 3] * way[:, 3])
    def back(self, e, past, m, i=None):
        """From the whole strain to the stress, the new past, and three numbers and a direction that give the stiffness."""
        ep, p, b = past; G, K, s, th = m; sh = self.shift
        if i is not None: ep, p, b, sh = ep[i], p[i], b[i], sh[i]; G, K, s, th = G[i], K[i], s[i], th[i]
        d = e - ep; tr = d[:, 0] + d[:, 1] + d[:, 2] - 3 * th; mid = (tr / 3 + th)[:, None]; d = np.concatenate([d[:, :3] - mid, .5 * d[:, 3:]], 1); dev = 2 * G[:, None] * d; xi = dev - b
        q = np.sqrt(1.5 * (xi[:, 0] ** 2 + xi[:, 1] ** 2 + xi[:, 2] ** 2 + 2 * xi[:, 3] ** 2)); R0, _ = self.strength(p, i); top = s * (1 + (1 - sh) * (R0 - 1)); dp, H = np.zeros(len(q)), np.zeros(len(q))
        on = np.flatnonzero(q > top * (1 + 1e-11)) if not self.calm else ()
        if len(on):      # what flows: 3 G p + strength(p) has to come to a known sum
            j = on if i is None else i[on]; g, z = 3 * G[on], s[on]; want = q[on] + g * p[on] + z * sh[on] * (R0[on] - 1); lo = p[on].copy(); hi = lo + (q[on] - top[on]) / g; x_ = lo.copy()
            for _ in range(60):
                R, h = self.strength(x_, j); f = want - g * x_ - z * R; lo = np.where(f >= 0, x_, lo); hi = np.where(f < 0, x_, hi); n = x_ + f / (g + z * h); n = np.where((n < lo) | (n > hi), .5 * (lo + hi), n)
                if (np.abs(n - x_) <= 1e-15 + 1e-14 * n).all(): x_ = n; break
                x_ = n
            dp[on] = x_ - p[on]; R, h = self.strength(x_, j); H[on] = h
        way = xi / np.maximum(q, 1e-300)[:, None]; flow = 1.5 * dp[:, None] * way; dev = dev - 2 * G[:, None] * flow; pr = K * tr; sig = np.concatenate([dev[:, :3] + pr[:, None], dev[:, 3:]], 1)
        R1, _ = self.strength(p + dp, i); b1 = b + (sh * s * (R1 - R0))[:, None] * way; new = (ep + flow * np.array([1, 1, 1, 2.0]), p + dp, b1)
        th_ = np.where(dp > 0, 1 - 3 * G * dp / np.maximum(q, 1e-300), 1.0); c2 = np.where(dp > 0, 3 * G * (3 * G / (3 * G + s * H) - (1 - th_)), 0.0); return sig, new, (K, 2 * G * th_, c2, way)
    def answer(self, e, past, m, ez=None):
        """The same, with the thickness free to change where nothing holds it. ez: a guess for how much. Returns also how much it does."""
        if not self.free: return (*self.back(e, past, m), e[:, 2])
        G, K, s, th = m; e = e.copy(); e[:, 2] = ez if ez is not None else 0.0; sig, new, st = self.back(e, past, m); sig, new, st = sig, [q.copy() for q in new], [q.copy() for q in st]; stiff = K + 4 / 3 * G
        for it in range(60):
            i = np.flatnonzero(np.abs(sig[:, 2]) > 1e-12 * s + 1e-15 * stiff)
            if not len(i): break
            slope = st[0][i] + st[1][i] * 2 / 3 - st[2][i] * st[3][i, 2] ** 2; e[i, 2] -= sig[i, 2] / (slope if it < 8 else stiff[i]); a, b, c = self.back(e[i], past, m, i); sig[i] = a
            for q, v in zip(new, b): q[i] = v
            for q, v in zip(st, c): q[i] = v
        sig[:, 2] = 0; return sig, tuple(new), tuple(st), e[:, 2]
    def stiffness(self, st):
        """How the stress answers a little more strain: (points, 4, 4)."""
        K, c1, c2, w = st; D = np.zeros((len(K), 4, 4)); D[:, :3, :3] = (K - c1 / 3)[:, None, None]; i = np.arange(3); D[:, i, i] += c1[:, None]; D[:, 3, 3] = .5 * c1; D -= c2[:, None, None] * w[:, :, None] * w[:, None, :]
        if self.free: D = D - D[:, :, 2:3] * D[:, 2:3, :] / D[:, 2:3, 2:3]
        return D


def logs(C):
    """Logarithmic strain of parts that stretch in the page, and what turns stress and stiffness for it into those for the usual large strain. C: [xx, yy, zz, xy] of FtF.
    Everything runs over smooth functions of the two stretches, so equal ones need no special care."""
    m = .5 * (C[:, 0] + C[:, 1]); d = .5 * (C[:, 0] - C[:, 1]); o = C[:, 3]; r_ = np.hypot(d, o); r = r_ / m; one = r_ > 1e-14 * m; c, s = np.where(one, d / np.maximum(r_, 1e-300), 1.0), np.where(one, o / np.maximum(r_, 1e-300), 0.0)      # cos and sin of twice the angle to the larger stretch
    l1, l2 = m + r_, m - r_; small = r < 1e-2; r2 = r * r; q = np.where(small, .5, r); phi = np.where(small, 1 + r2 / 3 + r2 ** 2 / 5 + r2 ** 3 / 7, np.arctanh(q) / q); dphi = np.where(small, r * (2 / 3 + r2 * (4 / 5 + r2 * 6 / 7)), (1 / (1 - q * q) - np.arctanh(q) / q) / q)
    t = phi / (2 * m); t1 = (dphi * (1 - r) - phi) / (4 * m * m); t2 = (-dphi * (1 + r) - phi) / (4 * m * m)
    a, b = .5 * np.log(l1), .5 * np.log(l2); e = np.stack([.5 * (a + b) + .5 * (a - b) * c, .5 * (a + b) - .5 * (a - b) * c, .5 * np.log(C[:, 2]), (a - b) * s], 1); return e, (l1, l2, C[:, 2], t, t1, t2, c, s)


def turned(st, D, k):
    """Stress and stiffness for the usual large strain, from those for logarithmic strain."""
    l1, l2, l3, t, t1, t2, c, s = k; n = len(c); Q = np.zeros((n, 4, 4)); a, b = .5 * (1 + c), .5 * (1 - c)      # strains, seen along the two stretches
    Q[:, 0, 0] = a; Q[:, 0, 1] = b; Q[:, 0, 3] = .5 * s; Q[:, 1, 0] = b; Q[:, 1, 1] = a; Q[:, 1, 3] = -.5 * s; Q[:, 2, 2] = 1; Q[:, 3, 0] = -s; Q[:, 3, 1] = s; Q[:, 3, 3] = c
    co = np.stack([a * st[:, 0] + b * st[:, 1] + s * st[:, 3], b * st[:, 0] + a * st[:, 1] - s * st[:, 3], st[:, 2], .5 * s * (st[:, 1] - st[:, 0]) + c * st[:, 3]], 1)
    g = np.stack([1 / l1, 1 / l2, 1 / l3, 2 * t], 1); S = (Q * (g * co)[:, :, None]).sum(1)
    if D is None: return S, None
    P = np.zeros((n, 4, 4)); P[:] = Q; P[:, :3, 3] = Q[:, :3, 3]; E = np.zeros((n, 4, 4)); T1, T2, T3, T4 = co.T
    E[:, 0, 0] = -2 * T1 / l1 ** 2; E[:, 1, 1] = -2 * T2 / l2 ** 2; E[:, 2, 2] = -2 * T3 / l3 ** 2; E[:, 0, 3] = E[:, 3, 0] = 4 * T4 * t1; E[:, 1, 3] = E[:, 3, 1] = 4 * T4 * t2; E[:, 3, 3] = 2 * (T1 * t1 + T2 * t2)
    # strains along the stretches: log ones are g times the usual ones; back to the page with the same turn
    R = back_turn(c, s); A = np.matmul(R, g[:, :, None] * Q); return S, np.matmul(np.swapaxes(A, 1, 2), np.matmul(D, A)) + np.matmul(np.swapaxes(Q, 1, 2), np.matmul(E, Q))


def back_turn(c, s):      # strains along the stretches, back on the page
    n = len(c); a, b = .5 * (1 + c), .5 * (1 - c); R = np.zeros((n, 4, 4)); R[:, 0, 0] = a; R[:, 0, 1] = b; R[:, 0, 3] = -.5 * s; R[:, 1, 0] = b; R[:, 1, 1] = a; R[:, 1, 3] = .5 * s; R[:, 2, 2] = 1; R[:, 3, 0] = s; R[:, 3, 1] = -s; R[:, 3, 3] = c; return R


class Metal:
    """The parts of a model that can yield. Stands in for the stiffness form of the structure: Apply gives the forces inside, AssembleLinearization the stiffness.
    What the metal has been through only changes with commit(), so a search for balance can try any movement in between."""
    def __init__(self, r, V, gf, ids, T):
        self.r, self.V, self.gf, self.ids, self.vec = r, V, gf, ids, gf.vec.FV().NumPy(); mesh = r.mesh; D = r.mats(ids); self.mode = r.job["mode"]; self.big = bool(r.job["physics"].get("largeDeflection")); self.n = V.ndof; self.h = h = V.ndof // 2; nv = mesh.nv
        H = H1(mesh, order=2, definedon=r.mats(r.solids)); g = GridFunction(H); v = g.vec.FV().NumPy(); six = mesh.MapToAllElements(IntegrationRule(points=LAT, weights=[1 / 6] * 6), D); see = lambda: np.array(g(six)).reshape(-1, 6)
        v[:] = 0; v[nv:] = 1; c = see()[:, 3:]; v[:] = np.arange(len(v)); a = see(); a[:, 3:] = (a[:, 3:] - .5 * np.stack([a[:, i] + a[:, j] for i, j in ENDS], 1)) / c; c *= 4; self.dof = np.rint(a).astype(np.intp)      # which unknowns belong to every triangle, read from a field that holds their numbers
        if np.abs(a - self.dof).max() > 1e-3: raise EngineError("internal", "The unknowns of the structure couldn't be told apart.")
        X = np.array(CF((x, y))(six)).reshape(-1, 6, 2); self.ne = len(X); L = np.array([(p, q, 1 - p - q) for p, q in GP]); dL = np.array([[1., 0], [0, 1], [-1, -1]]); dN, N, w, P = [], [], [], []
        for l in L:      # the shape functions of the movement, and how the triangle is laid out on the page
            n_ = np.concatenate([np.broadcast_to(l, (self.ne, 3)), np.stack([c[:, k] * l[i] * l[j] for k, (i, j) in enumerate(ENDS)], 1)], 1); d_ = np.concatenate([np.broadcast_to(dL, (self.ne, 3, 2)), np.stack([c[:, k, None] * (l[i] * dL[j] + l[j] * dL[i]) for k, (i, j) in enumerate(ENDS)], 1)], 1)
            g_ = np.concatenate([(4 * l - 1)[:, None] * dL, np.stack([4 * (l[i] * dL[j] + l[j] * dL[i]) for i, j in ENDS])]); s_ = np.r_[l * (2 * l - 1), [4 * l[i] * l[j] for i, j in ENDS]]; J = np.einsum("nka,kb->nab", X, g_); det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            inv = np.stack([np.stack([J[:, 1, 1], -J[:, 0, 1]], 1), np.stack([-J[:, 1, 0], J[:, 0, 0]], 1)], 1) / det[:, None, None]; dN.append(np.matmul(d_, inv)); N.append(n_); w.append(np.abs(det) / 6); P.append(np.einsum("nka,k->na", X, s_))
        f = lambda q: np.stack(q, 1).reshape(3 * self.ne, *q[0].shape[1:]); self.dN, self.N, self.w, self.P = f(dN), f(N), f(w), f(P); self.at = mesh.MapToAllElements(IntegrationRule(points=GP, weights=[1 / 6] * 3), D); self.w = self.w * self.read(r.w)
        self.where = np.repeat(np.array([ids.index(e.mat) for e in mesh.Elements(VOL) if e.mat in ids]), 3); self.axi = self.mode == "axi"; self.Nr = self.N / self.P[:, :1] if self.axi else None; m = len(self.w); self.all = np.concatenate([self.dof, self.dof + h], 1)
        mats = [r.dom[d]["mat"] for d in ids]; self.law = Law([(q["hard"], float(q.get("shift") or 0)) for q in mats], self.where, self.mode == "stress"); self.past = (np.zeros((m, 4)), np.zeros(m), np.zeros((m, 4))); self.ez = np.zeros(m); self.work = np.zeros(m); self.pos = None; self.seen = None
        self.src = T; self.Tref = float(r.job.get("Tref", 20)); self.share = 1.0; self.T = None
        if T is not None: self.T = GridFunction(T.space); self.T.Set(self.Tref); self.cold = self.T.vec.FV().NumPy().copy(); self.warm = self.cold.copy(); self.soft = any(engine.uses(q.get(k), "T") for q in mats for k in ("E", "nu", "yield", "alpha"))
        self.fits = L2(mesh, order=1, definedon=D); self.own = np.array([self.fits.GetDofNrs(ElementId(VOL, e.nr)) for e in mesh.Elements(VOL) if e.mat in ids]).reshape(-1, 3); g = GridFunction(self.fits); v = g.vec.FV().NumPy(); M = []
        for k in range(3): v[:] = 0; v[self.own[:, k]] = 1; M.append(self.read(g).reshape(-1, 3))
        self.inv = np.linalg.inv(np.stack(M, 2)); self.shown = [GridFunction(self.fits) for _ in range(6)]; self.caps = {d: Parameter(0.0) for d in ids}; self.props(); self.f0 = self.bc0 = None
        self.sig = CF(tuple(self.shown[:4])); self.ep = self.shown[4]
    def read(self, cf): return np.array(cf(self.at)).reshape(-1)

    def props(self):      # what the metal is like at every point, as warm as it is now
        T = self.read(self.T) if self.T is not None else np.full(len(self.w), 20.0 if self.r.still is None else float(self.r.still)); o = np.zeros((5, len(self.w)))
        for k, d in enumerate(self.ids):
            i = self.law.sets[k]; m = self.r.dom[d]["mat"]; e = {"x": self.P[i, 0] / MM, "y": self.P[i, 1] / MM, "r": self.P[i, 0] / MM, "z": self.P[i, 1] / MM, "pi": math.pi, "T": T[i]}
            for j, q in enumerate(("E", "nu", "yield", "alpha")): o[j, i] = number(m.get(q) or 0.0, e)
        E, nu, s, al, _ = o; self.m = (E / 2 / (1 + nu), E / 3 / (1 - 2 * nu), np.maximum(s, 1e-6 * E), al * (T - self.Tref) if self.src is not None else np.zeros(len(T))); self.seen = None; self.dust = 4e-16 * float(np.sqrt((np.square(E * self.w)[:, None] * np.square(self.dN).reshape(len(T), -1)).sum())) if self.big else 0.0      # dust: what rounding alone leaves of the forces, however small the load

    # ---- in place of the stiffness form
    def strain(self, vec):
        u = np.stack([vec[self.dof], vec[self.dof + self.h]], 1); g = np.matmul(np.repeat(u, 3, 0), self.dN); hoop = np.einsum("nk,nk->n", self.Nr, np.repeat(u[:, 0], 3, 0)) if self.axi else 0 * g[:, 0, 0]; return g, hoop
    def look(self, vec):
        """Stress everywhere for this movement, from what the metal went through before."""
        if self.seen is not None and np.array_equal(self.seen, vec): return
        self.g, self.hoop = g, hoop = self.strain(vec)
        if self.big:
            F = g + np.eye(2); C = np.stack([F[:, 0, 0] ** 2 + F[:, 1, 0] ** 2, F[:, 0, 1] ** 2 + F[:, 1, 1] ** 2, (1 + hoop) ** 2, F[:, 0, 0] * F[:, 0, 1] + F[:, 1, 0] * F[:, 1, 1]], 1)
            if not np.isfinite(C).all() or (F[:, 0, 0] * F[:, 1, 1] <= F[:, 0, 1] * F[:, 1, 0]).any() or (hoop <= -1).any(): raise FloatingPointError
            e, self.k = logs(C)
        else: e = np.stack([g[:, 0, 0], g[:, 1, 1], hoop, g[:, 0, 1] + g[:, 1, 0]], 1)
        if not np.isfinite(e).all(): raise FloatingPointError
        self.sg, self.new, self.st, self.ez1 = self.law.answer(e, self.past, self.m, self.ez); self.S = turned(self.sg, None, self.k)[0] if self.big else self.sg; self.seen = vec.copy(); self.D = None
    def forces(self, vec):
        self.look(vec); S = self.S * self.w[:, None]; dN = self.dN
        if self.big: F = self.g + np.eye(2); P = np.stack([np.stack([S[:, 0], S[:, 3]], 1), np.stack([S[:, 3], S[:, 1]], 1)], 1); P = np.matmul(P, np.swapaxes(F, 1, 2)); f = np.matmul(dN, P)
        else: f = np.matmul(dN, np.stack([np.stack([S[:, 0], S[:, 3]], 1), np.stack([S[:, 3], S[:, 1]], 1)], 1))
        if self.axi: f[:, :, 0] += self.Nr * (S[:, 2] * ((1 + self.hoop) if self.big else 1))[:, None]
        f = f.reshape(self.ne, 3, 6, 2).sum(1); self.effort = float(np.sqrt((f ** 2).sum())); f = np.concatenate([f[:, :, 0], f[:, :, 1]], 1); return np.bincount(self.all.reshape(-1), f.reshape(-1), self.n)
    def Apply(self, v, res): self.a.Apply(v, res); res.FV().NumPy()[:] += self.forces(v.FV().NumPy())
    @property
    def mat(self): return self.a.mat
    def tangent(self, elastic=False):
        st = self.st if not elastic else (self.m[1], 2 * self.m[0], 0 * self.m[0], self.st[3]); D = self.law.stiffness(st)
        if self.big: _, D = turned(self.sg, D, self.k)
        dN = self.dN; m = len(self.w); B = np.zeros((m, 4, 12)); F = self.g + np.eye(2) if self.big else np.broadcast_to(np.eye(2), (m, 2, 2))
        for a in (0, 1): o = 6 * a; f0, f1 = F[:, a, :1], F[:, a, 1:]; B[:, 0, o:o + 6] = f0 * dN[:, :, 0]; B[:, 1, o:o + 6] = f1 * dN[:, :, 1]; B[:, 3, o:o + 6] = f0 * dN[:, :, 1] + f1 * dN[:, :, 0]
        if self.axi: B[:, 2, :6] = self.Nr * ((1 + self.hoop)[:, None] if self.big else 1)
        K = np.matmul(np.swapaxes((B * self.w[:, None, None]).reshape(self.ne, 12, 12), 1, 2), np.matmul(D, B).reshape(self.ne, 12, 12))
        if self.big:      # stress that turns along with the part
            S = self.S * self.w[:, None]; G = np.matmul(np.matmul(dN, np.stack([np.stack([S[:, 0], S[:, 3]], 1), np.stack([S[:, 3], S[:, 1]], 1)], 1)), np.swapaxes(dN, 1, 2)).reshape(self.ne, 3, 6, 6).sum(1); K[:, :6, :6] += G; K[:, 6:, 6:] += G
            if self.axi: K[:, :6, :6] += np.matmul((self.Nr[:, :, None] * S[:, 2, None, None]).reshape(self.ne, 3, 6).swapaxes(1, 2), self.Nr.reshape(self.ne, 3, 6))
        return K
    def places(self):      # where the numbers of every triangle go in the stiffness
        _, c, r = (np.asarray(q) for q in self.a.mat.CSR()); r = r.astype(np.intp); n = len(r) - 1; key = np.repeat(np.arange(n, dtype=np.int64), np.diff(r)) * n + c; I = np.repeat(self.all, 12, 1).reshape(-1).astype(np.int64); J = np.tile(self.all, (1, 12)).reshape(-1); want = I * n + J; p = np.searchsorted(key, want)
        if (key[np.minimum(p, len(key) - 1)] != want).any(): raise EngineError("internal", "The stiffness of the metal doesn't fit the equations.")
        self.pos = p
    def AssembleLinearization(self, v, elastic=False):
        self.look(v.FV().NumPy()); self.a.AssembleLinearization(v)
        if self.pos is None: self.places()
        m = self.a.mat.AsVector().FV().NumPy(); m += np.bincount(self.pos, self.tangent(elastic).reshape(-1), len(m)); self.flows = bool((self.new[1] > self.past[1]).any()) and not elastic

    # ---- the past
    def commit(self):
        self.look(self.vec); p0, p1 = self.past[1], self.new[1]; self.led = self.st[3].copy(), p1 > p0; self.work += self.law.soaked(p0, p1, self.past[2], self.st[3], self.m[2]); self.flowing = bool((p1 > p0).any()); self.past = tuple(q.copy() for q in self.new); self.ez = self.ez1.copy(); self.seen = None; return float((p1 - p0).max(initial=0))
    def keep(self): return [q.astype(np.float32) for q in (*self.past, self.ez, self.work)] + [None if self.T is None else self.T.vec.FV().NumPy().copy(), None if self.f0 is None else self.f0.copy(), None if self.bc0 is None else self.bc0.copy(), self.r.press.Get(), self.hold, self.r.ties.grasp() if self.r.ties else None]
    def recall(self, k):
        *p, T, f, b, on, self.hold, grasp = k; grasp and self.r.ties.regrasp(grasp); self.led = None; self.r.press.Set(on); a, p, b_, z, w = (q.astype(float) for q in p); self.past = (a, p, b_); self.ez, self.work, self.f0, self.bc0 = z, w, f, b; self.seen = None
        if T is not None: self.T.vec.FV().NumPy()[:] = T; self.warm = T.copy(); self.props()
    def peek(self):      # what it would be if this movement were final
        own = self.past, self.ez, self.work.copy(), self.flowing, self.led; self.commit(); k = self.keep(); self.past, self.ez, self.work, self.flowing, self.led = own; self.seen = None; return k
    fuss = 0.0; led = None      # fuss: how far off the stress may be, as a share of the strength, because a step takes the flow as straight. 0: not asked. led: which way it flowed in the last step, and where
    def strayed(self):
        """How far off the stress of this step may be: half the angle by which the flow has turned since the last step, where it goes on flowing."""
        self.look(self.vec); dp = self.new[1] - self.past[1]
        if self.led is None: return 0.0
        i = np.flatnonzero((dp > 0) & self.led[1])
        if not len(i): return 0.0
        d = self.st[3][i] - self.led[0][i]; o = .5 * np.sqrt(1.5 * ((d[:, :3] ** 2).sum(1) + 2 * d[:, 3] ** 2)) * np.minimum(1, 30 * self.m[0][i] * dp[i] / self.m[2][i]); return float(np.quantile(o, .98))
    def calm(self, on): self.law.calm = on; self.seen = None      # as if nothing could yield
    def moves(self): return bool((self.new[1] > self.past[1]).any())      # does anything flow?
    def lost(self):
        """The forces of the strain that has become permanent since the last commit, as if it were elastic."""
        if not self.moves(): return np.zeros(self.n)
        d = self.new[0] - self.past[0]; s = 2 * self.m[0][:, None] * np.concatenate([d[:, :3], .5 * d[:, 3:]], 1)
        if self.mode == "stress": k = self.m[1] + 4 / 3 * self.m[0]; s[:, :2] -= ((self.m[1] - 2 / 3 * self.m[0]) / k * s[:, 2])[:, None]; s[:, 2] = 0      # the thickness gives way
        s = s * self.w[:, None]; f = np.matmul(self.dN, np.stack([np.stack([s[:, 0], s[:, 3]], 1), np.stack([s[:, 3], s[:, 1]], 1)], 1))
        if self.axi: f[:, :, 0] += self.Nr * s[:, 2:3]
        f = f.reshape(self.ne, 3, 6, 2).sum(1); f = np.concatenate([f[:, :, 0], f[:, :, 1]], 1); return np.bincount(self.all.reshape(-1), f.reshape(-1), self.n)
    def forget(self):
        self.r.press.Set(0.0)
        for q in (*self.past, self.ez, self.work): q[:] = 0
        self.flowing = False; self.led = None; self.skim = None; self.peak = 0.0; self.f0 = np.zeros(self.n); self.bc0 = np.zeros(self.n); self.hold = self.none(); self.seen = None
        if self.T is not None: self.warm = self.cold.copy(); self.mix(0.0)
    def none(self): return [0.0] * (len(self.r.held) + (9 * len(self.r.ties.refs) if self.r.ties else 0))
    def aim(self): self.push0 = self.r.press.Get(); num = self.r.clock.value if self.r.clock else float; self.hold0 = list(self.hold); self.goal = [self.share * num(q[6]) for q in self.r.held] + (self.r.ties.goals(self.share) if self.r.ties else [])      # where the held points go next
    def part(self, q): self.r.press.Set(self.push0 + q * (self.share - self.push0)); self.hold = [a + q * (b - a) for a, b in zip(self.hold0, self.goal)]; self.mix(q)      # this far on the way from the last moment to the next
    def there(self):
        if self.T is not None: self.warm = self.T.vec.FV().NumPy().copy()
    def mix(self, q):
        """As warm as this far on the way from the last moment to the next."""
        if self.T is None: return
        now = self.warm + q * (self.cold + self.share * (self.src.vec.FV().NumPy() - self.cold) - self.warm); v = self.T.vec.FV().NumPy()
        if not np.array_equal(v, now) or q == 0: v[:] = now; self.props()

    # ---- what is shown
    def show(self):
        """The stress as it is felt, how much stretch stays, and the energy it took, as straight fields over every triangle."""
        self.look(self.vec); s = self.sg
        if self.big:      # on the page as it is now, over the area as it is now
            F = self.g + np.eye(2); z = np.exp(self.ez1) if self.mode == "stress" else 1 + self.hoop; J = (F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]) * z; S = self.S; P = np.stack([np.stack([S[:, 0], S[:, 3]], 1), np.stack([S[:, 3], S[:, 1]], 1)], 1); q = np.matmul(np.matmul(F, P), np.swapaxes(F, 1, 2)) / J[:, None, None]; s = np.stack([q[:, 0, 0], q[:, 1, 1], S[:, 2] * z * z / J, q[:, 0, 1]], 1)
        # a straight field through three points can overshoot at the corners. The metal can't: it never carries more than it has hardened to
        top = self.m[2] * self.law.strength(self.new[1])[0]; mid = s.reshape(-1, 3, 4).mean(1); C = np.matmul(CORNERS, s.reshape(-1, 3, 4)); far = C - mid[:, None]; lim = top.reshape(-1, 3).max(1); t = np.ones(len(mid))
        over = lambda i, t: (mises(mid[i, None] + t[:, None, None] * far[i]) > lim[i, None] * (1 + 1e-9)).any(1); i = np.flatnonzero(over(slice(None), t))
        if len(i):
            if self.skim is None: self.skim = [float(q) / MM for q in self.P[3 * i[(mises(C[i]) / lim[i, None]).max(1).argmax()]:][:3].mean(0)]      # where the stress first gets to the strength
            lo, hi = np.zeros(len(i)), np.ones(len(i))
            for _ in range(20): z = .5 * (lo + hi); b = over(i, z); hi = np.where(b, z, hi); lo = np.where(b, lo, z)
            t[i] = lo
        s = (mid[:, None] + t[:, None, None] * (s.reshape(-1, 3, 4) - mid[:, None])).reshape(-1, 4)
        for k, d in enumerate(self.ids): self.caps[d].Set(float(top[self.law.sets[k]].max(initial=0)))
        for g, v in zip(self.shown, (s[:, 0], s[:, 1], s[:, 3], s[:, 2], self.new[1], self.work)): g.vec.FV().NumPy()[self.own] = np.matmul(self.inv, v.reshape(-1, 3, 1))[:, :, 0]
    def tell(self, i, last):
        """What to say about the metal at one of the kept moments: how far it moved at most with the load on and at the end, how much of it yielded and where the most."""
        r, o = self.r, self.r.meta["path"]; names = [d["id"] for d in r.job["domains"]]; on = np.repeat(np.isin(r.elreg, [names.index(d) for d in self.ids]), 6); far = lambda: float(np.nanmax(np.hypot(r.arr["ux"][on], r.arr["uy"][on]), initial=0))
        if o["go"] == "off" and i == o.get("full"): o["went"] = far()
        if i == o.get("full", last) and i != last:      # is the metal pulled apart or pressed together where it stretches most?
            for q in o["worst"]: q["mean"] = self.mean(q["i"])
        if i != last: return
        if o["go"] == "off": o["left"] = far(); o["locked"] = float(np.nanmax(r.arr["svm"][on], initial=0))
        o["soaked"] = self.energy(); w = self.w; o["spread"] = float(w[self.past[1] > 1e-7].sum() / w.sum()); o["worst"] = []
        for d in self.ids:
            j = np.flatnonzero(np.repeat(r.elreg == names.index(d), 6)); v = np.nan_to_num(r.arr["ep"][j]); k = int(v.argmax()) if len(v) else 0
            if len(v) and v[k] > 1e-7: o["worst"].append(dict(region=d, ep=float(v[k]), at=[float(q) for q in r.P[j[k]]], i=int(j[k]), mean=self.mean(j[k])))
        if not o["worst"] and self.skim: o["skim"] = self.skim      # the strength is reached, but in a spot too small for any of the points where the metal is followed
    def mean(self, i): a = self.r.arr; return float(np.nan_to_num(sum(a[k][i] for k in ("sxx", "syy", "szz") if k in a)) / 3)
    def energy(self, ids=None): i = np.isin(self.where, [self.ids.index(d) for d in ids or self.ids if d in self.ids]); return float((self.work * self.w)[i].sum())

    def deck(self, d, val, Tref):
        """The strength curve for CalculiX, at a few temperatures if it depends on them."""
        m = self.r.dom[d]["mat"]; Ts = [Tref] if not engine.uses(m["yield"], "T") else list(np.linspace(float(np.nanmin(self.r.arr["T"])), float(np.nanmax(self.r.arr["T"])), 8)); sh = float(m.get("shift") or 0)
        if 0 < sh < 1: return ["** Part of the hardening moves along with the load, which this file can't say. It grows the same way for push and pull here"] + self.deck_(m, val, Ts, "ISOTROPIC")
        return self.deck_(m, val, Ts, "KINEMATIC" if sh else "ISOTROPIC")
    def deck_(self, m, val, Ts, how): return [f"*PLASTIC, HARDENING={how}"] + [f"{val('yield', T) / 1e6 * k:.9g}, {p:.9g}, {T:.6g}" for T in Ts for p, k in (m["hard"] if len(m["hard"]) > 1 else [*m["hard"], [m["hard"][0][0] + 1, m["hard"][0][1]]])]

    # ---- finding balance
    def settle(self, fv, start=0.0, bc=None, least=.002):
        """From the present state to the one that carries these loads, a little at a time where the metal flows. Loads, set movements and warmth change together."""
        if not start: self.vec[:] = 0; self.forget()
        r = self.r; bc = self.held() if bc is None else bc; self.aim(); f0, b0 = self.f0.copy(), self.bc0.copy(); lv = 0.0; st = 1.0 if start else self.first(fv, bc); fail = None
        while lv < 1:
            to = min(1.0, lv + st); keep = self.vec.copy()
            try: self.part(to); n = self.balance(f0 + to * (fv - f0), b0 + to * (bc - b0))
            except (FloatingPointError, EngineError) as e: n = None; fail = e
            if n is not None and self.big and r.folds(): n = None; fail = "folds"
            if n is None:
                self.vec[:] = keep; self.seen = None; st *= .25
                if st < least: self.part(lv); self.f0, self.bc0 = f0 + lv * (fv - f0), b0 + lv * (bc - b0); self.there(); raise Gives(lv, fail)
                continue
            z = self.strayed() / self.fuss if self.fuss and start else 0.0
            if z > 1 and to - lv > .02: self.vec[:] = keep; self.seen = None; st = (to - lv) * max(.9 / z, .15); continue
            st = min((to - lv if z else st) * (max(.5, min(2, .9 / max(z, .01))) if z else 2 if n < 7 else 1), self.most if not start else 1.0); self.commit(); lv = to; r.ties and r.ties.keep(self.vec); self.along and self.along(lv); r.meta["flown"] = r.meta.get("flown", 0) + 1
        self.f0, self.bc0 = fv.copy(), bc.copy(); self.there()
    most = .1; along = None      # along: told how far it got after every small step
    def first(self, fv, bc):
        """All is elastic at first. How far does that reach?"""
        r = self.r; self.part(1.0); vec = self.vec; keep = vec.copy(); s = self.m[2]; self.law.calm = True
        try:
            self.seen = None; self.balance(fv, bc, once=True); self.look(vec); k = float((mises(np.matmul(CORNERS, self.sg.reshape(-1, 3, 4))) / s.reshape(-1, 3).min(1)[:, None]).max(initial=0))
        except FloatingPointError: k = 1e9
        self.law.calm = False; vec[:] = keep; self.seen = None; self.reach = 1 / max(k, 1e-9); return 1.0 if k < 1 and not self.big else min(max(.999 * self.reach, .01), 1.0)
    def balance(self, f, bc, once=False):
        """The movement for these loads and set movements, or an error when there is none. The energy of one step of yielding has a single lowest point, so a search that never overshoots it gets there."""
        r, vec, S = self.r, self.vec, self.eq; res = self.res; free = self.free; step = np.zeros(self.n); step[~free] = bc[~free] - vec[~free]; push = bool(np.abs(step).max(initial=0) > 0); t = time.time(); low = None; begin = vec.copy()
        def left(): self.Apply(self.gf.vec, res); q = res.FV().NumPy() - f; self.grips(None, q); return q
        q = left(); r.tick("assemble", t); n_f = float(np.linalg.norm(f)); last = np.inf
        for it in range(1 if once else 25):
            self.peak = max(self.peak, self.effort); scale = max(self.effort, n_f, .01 * self.peak, 1e9 * self.dust, 1e-300); err = float(np.linalg.norm(S.felt(q))) / scale
            if not push and it and (err < 1e-9 or err < 1e-6 and size < 1e-9 or err < 1e-7 and err > .3 * last): return it
            push = push or bool(r.ties) and r.ties.far(vec); last = err; t = time.time(); same = self.stiff is not None and not self.big and not self.warmE and not self.stiff and not (self.new[1] > self.past[1]).any() and engine.DirectSolver.last is S
            if not same: self.AssembleLinearization(self.gf.vec); self.grips(self.a.mat, np.zeros(self.n)); self.stiff = self.flows
            rhs = q
            if push: self.t1.FV().NumPy()[:] = step; self.t2.data = self.a.mat * self.t1; rhs = q + self.t2.FV().NumPy() + (r.ties.shoved(step) if r.ties else 0)
            r.tick("assemble", t); t = time.time(); d = S.again(rhs, True) if same else S.solve(self.a.mat, rhs); r.tick("linear solve", t); t = time.time(); r.steps += 1; step[S.idx] = -d; size = float(np.abs(d).max(initial=0)) / max(float(np.abs(vec).max()), 1e-300)
            if not np.isfinite(d).all() or float(np.abs(step).max()) > 1e3 * max(self.size, 1e-9): raise FloatingPointError
            base = vec.copy(); at = float(step[S.idx] @ q[S.idx]); k = 1.0; vec[:] = base + step
            if once: return 1
            try: q = left()
            except FloatingPointError: q = None
            if not push:      # does it overshoot? The slope of the energy along the way tells
                a_, b_, gb = 0.0, None, None; ga = at; g = float(step[S.idx] @ q[S.idx]) if q is not None else np.inf
                for _ in range(12):
                    if abs(g) <= .7 * abs(at) and g < 1e300: break
                    if g < 0 and k >= 1: break      # still downhill after the whole step: good enough
                    if g > 0: b_, gb = k, g
                    else: a_, ga = k, g
                    k = .5 * (a_ + b_) if not np.isfinite(gb) else min(max(a_ - ga * (b_ - a_) / (gb - ga), a_ + .1 * (b_ - a_)), b_ - .1 * (b_ - a_)); vec[:] = base + k * step
                    try: q = left(); g = float(step[S.idx] @ q[S.idx])
                    except FloatingPointError: g = np.inf
                if q is None: raise FloatingPointError
            elif q is None: raise FloatingPointError
            r.tick("assemble", t); step[:] = 0; push = False
        raise FloatingPointError
    def wire(self, a, free, S, held, grips, warmE):
        """The rest of the structure: what stays elastic, what is held, and the solver."""
        self.a, self.free, self.eq, self.held, self.warmE = a, free, S, held, warmE; self.grips = lambda m, q: grips(m, q, 1.0); self.res, self.t1, self.t2 = (self.gf.vec.CreateVector() for _ in range(3)); self.stiff = None; self.hold = self.none(); self.size = MM * float(np.abs(np.array([p for s in self.r.job["segs"] for p in s["pts"]])).max()); self.forget(); return self


def slowly(r, times, ready):
    """Loads that change slowly over time: every kept moment follows from the one before."""
    M, C, q = r.metal, r.contact, r.solid; out, kept, info = [], [], dict(go="time", gives=None, reach=None); M.fuss = 5 * r.clock.tol
    for i, t in enumerate(times):
        ready(i); f = q["loads"](); r.log(f"moment {i + 1} of {len(times)}")
        try: (C or M).settle(f, 1.0 if i else 0.0)
        except Gives as e:
            info["gives"] = float(times[i - 1] + e.share * (t - times[i - 1])) if i else 0.0
            if i < 2: raise EngineError("gives", f"The metal gives way almost at once: it flows on without carrying the load. Lower the load or make the part stronger.")
            break
        out.append((M.keep(), M.vec.copy(), f.copy(), C.keep() if C else None, r.held)); kept.append(t)
    info["full"] = len(kept) - 1; return out, kept, info


def letgo(r, F):
    """The load comes off again. Edges that were moved are let go: what held them there turns into a force that fades. Only where nothing else
    holds the part, such as a loose tool, they move back to where they began. Returns those forces and the contact to go on with."""
    M, q, C, U = r.metal, r.solid, r.contact, r.supports; M.look(M.vec); M.Apply(M.gf.vec, M.res); left = M.res.FV().NumPy() - F
    if C: left = left - C.push(C.look(M.vec, 1.0))
    pins = r.ties.refs if r.ties else []; far = M.hold[len(r.held):]; aim = {(i, j) for i, p in enumerate(pins) for j in range(3) if p.on[j] and abs(far[9 * i + 3 + j]) > 1e-12 * (M.size if j < 2 else 1)}; ask = set(aim); aim and r.ties.note(M.vec, left, far)
    V = q["V"]; h = V.ndof // 2; bc = q["held"](); size = max(float(np.abs(bc).max(initial=0)), 1e-300); at = lambda es, k: np.flatnonzero(np.array(list(V.GetDofs(r.bnd(es))), bool)[k * h:(k + 1) * h]) + k * h
    go = [(k, es) for k, es in U["moved"] if es and np.abs(bc[at(es, k)]).max(initial=0) > 1e-9 * size]; pts = [i for i, p in enumerate(r.held) if abs(M.hold[i]) > 1e-12 * M.size]; keep = r.held
    while go or pts or aim:
        for i, j in ask: pins[i].on[j] = (i, j) not in aim
        stay = [set(s).union(*(es for k, es in U["moved"] if k == i and (k, es) not in go)) for i, s in enumerate(U["still"])]; W = VectorH1(r.mesh, order=2, definedon=q["D"], dirichletx="|".join(sorted(stay[0])) or "__none__", dirichlety="|".join(sorted(stay[1])) or "__none__"); free = np.array(list(W.FreeDofs()), bool)
        if r.ties: free[r.ties.own] = True
        r.held = [p if i not in pts else (*p[:5], 0.0, p[6]) for i, p in enumerate(keep)]; was = r.held; r.held = [p for p in was if p[5]]; loose = r.adrift(V, free, U["pen"]); r.held = was; bad = set()
        for I, _ in loose: bad |= set(I.tolist())
        if C: bad = {i for i in bad if C.unheld([(I, 1) for I, _ in loose]) is not None}
        n = len(go) + len(pts) + len(aim); aim = {(i, j) for i, j in aim if not bad & set(pins[i].n.tolist())}; go = [(k, es) for k, es in go if not bad & set((at(es, k) - k * h).tolist())]; pts = [i for i in pts if not bad & set((keep[i][3] - keep[i][2] * h).tolist())]
        if len(go) + len(pts) + len(aim) == n: break
    else:
        for i, j in ask: pins[i].on[j] = True
        r.held = keep; return 0.0, C
    f = np.where(free & ~M.free, left, 0.0)
    for i in pts: _, _, _, n_, s_, K, _ = keep[i]; f[n_] -= K * float(s_ @ M.vec[n_] - M.hold[i]) * s_
    for i, j in aim: p = pins[i]; p.more[j] = p.lam[j]; f[p.d] += p.J0[j] * p.lam[j]
    S = engine.DirectSolver(np.flatnonzero(free), M.eq.xy, r.ties); M.free, M.eq, M.stiff = free, S, None
    if C: new = U["grow"](free, S, [I for I, _ in loose]); new.recall(C.keep()); new.fv0, new.bc0, new.trend, new.adrift = C.fv0 + f, C.bc0, None, loose; r.contact = C = new
    M.f0 = M.f0 + f; return f, C


def climb(r, path):
    """Loads that go on a little at a time, all together: up to the full ones, then off again if asked, or on and on until the metal gives way.
    Returns the kept moments, [(state, movement, loads, contact)], and how far along each is: 0 nothing, 1 the full load, 2 off again."""
    M, q, C = r.metal, r.solid, r.contact; n = max(4, int(path.get("steps") or 16)); go = path.get("go", "up"); vec = M.vec; out, times = [], []; M.share = 1.0; F = q["loads"](); info = dict(go=go, gives=None)
    M.vec[:] = 0; M.forget(); grown = 0.0      # grown: what let-go edges still feel
    def note(t, f): out.append((M.keep(), vec.copy(), f, C.keep() if C else None, r.held)); times.append(t)
    mid = []; M.along = lambda q: mid.append((q, M.keep(), vec.copy(), C.keep() if C else None))      # the small steps of the present one, kept only if it turns out to be the last
    def step(t, share):
        mid.clear()
        M.share = share; r.log(f"load {100 * share:.0f}%"); f = share * F; (C or M).settle(f + share * grown, 1.0 if out else 0.0); note(t, f)
    if C: step(0.0, 0.0); reach = 0.0
    else: M.aim(); M.first(F, q["held"]()); reach = min(M.reach, 1.0) if go != "limit" else M.reach; M.part(0.0); note(0.0, 0 * F)
    info["reach"] = None if C else float(M.reach); top = 1.0; now = 0.0
    k = max(1, min(n - 1, round(n * reach))) if reach and go != "limit" else 4; early = [reach * (i + 1) / k for i in range(k)] if reach else []
    late = [reach + (1 - reach) * (i + 1) / max(1, n - len(early)) for i in range(max(1, n - len(early)))] if reach < 1 and go != "limit" else []; todo = [*early, *late]; h = .05 * reach if go == "limit" else 0; p0 = 0.0
    try:
        while todo or go == "limit":
            if todo: t = todo.pop(0)
            else:      # on and on: longer steps while little happens
                p = float(M.past[1].max(initial=0))
                if p > float(path.get("most") or .5) or now > 1e3 * reach: info["far"] = True; break
                h *= 1.4 if p - p0 < .02 else .6 if p - p0 > .06 else 1.0; p0 = p; t = now + h
            was = now; now = t; step(t, t)
    except Gives as e:
        go_ = now - was; now = was + e.share * go_; info["gives"] = now; far = lambda v: float(np.abs(v - out[0][1]).max()); a = far(vec) / 24; last = far(out[-1][1])
        for q, k, v, c in mid[:-1]:      # how it goes on moving while the load hardly grows
            if far(v) - last > a and far(vec) - far(v) > .5 * a: t = was + q * go_; out.append((k, v, t * F, c, r.held)); times.append(t); last = far(v)
        if now - times[-1] > 1e-6 * max(now, 1e-9): M.share = now; note(now, now * F)
    info["top"] = float(now if go == "limit" or info["gives"] is not None else 1.0); info["full"] = len(times) - 1
    if C and r.judge and r.judge():      # is the mesh fine enough where the parts touch by now?
        C.finish(now * F); mark = C.rough(r.mesh.ne)
        if mark.any(): raise Rough(mark)
    if go == "off" and info["gives"] is None:
        grown, C = letgo(r, F)
        for i in range(m := max(3, n // 3)): s = 1 - (i + 1) / m; step(2 - s, s)
    return out, times, info


class Rough(Exception):
    """The mesh is too coarse where parts touch."""
    def __init__(self, mark): super().__init__(); self.mark = mark
class Gives(Exception):
    """The metal flows on without carrying more."""
    def __init__(self, share, why): super().__init__(share); self.share, self.why = share, why
