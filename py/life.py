"""How long a part lasts when its load comes and goes.

The part is followed through one round of its loads, or through several where friction or metal that yields still settles. That leaves the
stress at every point of the mesh at every moment of a round. At each point the rounds are taken apart into closed swings (rainflow
counting), each swing is given the amplitude that does the same harm with no steady stress under it, a strength curve says how many of those
the material takes, and the shares are added up (Miner).

Where metal flows at a peak, the stress there is less and the strain more than an elastic solution says; Neuber's rule finds both. With
yielding switched on the metal has been followed as it is, and nothing needs to be corrected.
"""
import math, time
import numpy as np
from ngsolve import *
import engine, march
from engine import EngineError, MM

FULL = 10.0      # log10 of the number of rounds beyond which nothing is told apart: endless
GRID = np.linspace(0, FULL, 401)
GOALS = [1e4, 1e5, 1e6, 1e7, 1e10]      # repeats for which the load is found. The last stands for ever


class Metal:
    """What a material takes. m: curve (log10 of the number of swings, amplitude with no steady stress under it), E, K and n of the cyclic stress-strain
    curve (none for brittle metal), g: how much steady stress matters (Walker), limit: is there an amplitude it takes for ever, notch: how much
    more a steep stress takes, rough: what the finish leaves, by: "shear" for metal that flows, "pull" for brittle metal, "weld" for a joint,
    share: how much of its strength nearly all parts have, band: how far most parts stray from the average, as a factor on the strength."""
    def __init__(self, m):
        p = np.array(m["curve"], float); self.by = m.get("by", "shear"); self.E = float(m["E"]); self.g = float(m.get("g", .5)); self.limit = bool(m.get("limit")); x, y = p[:, 0], np.log10(p[:, 1]); s = (y[1] - y[0]) / (x[1] - x[0]) if len(x) > 1 else -.1; e = (y[-1] - y[-2]) / (x[-1] - x[-2]) if len(x) > 1 else -.1
        a = np.interp(GRID, x, y); a = np.where(GRID < x[0], y[0] + s * (GRID - x[0]), a); far = GRID > x[-1]; k = -1 / e if e < 0 else 1e9
        self.flat = 10 ** y[-1] if self.limit else 0.0      # it takes this for ever, as long as nothing larger comes along
        a = np.where(far, y[-1] - (GRID - x[-1]) / (max(2 * k - 1, 1) if self.limit else k), a); self.a = 10 ** a; self.la = a - np.arange(len(a)) * 1e-12
        self.K, self.n = (float(m["K"]), float(m["n"])) if m.get("K") else (None, None); self.notch = m.get("notch"); self.rough = float(m.get("rough", 1.0)); self.top = float(m.get("Rm") or 0); self.share = float(m.get("share") or 0); self.band = float(m.get("band") or 1.3)
        if self.K:      # an elastic stress and the real one that goes with it
            t = np.geomspace(1e-6, 4, 1200) * self.K; self.nx, self.ny = np.sqrt(t * (t + self.E * (t / self.K) ** (1 / self.n))), t
    def real(self, e): return np.sign(e) * np.interp(np.abs(e), np.r_[0, self.nx], np.r_[0, self.ny]) if self.K else e
    def support(self, G):
        """How much more a peak takes that fades fast going inward. G: its relative slope, per mm."""
        if not self.notch: return np.ones_like(G)
        p = 10 ** -(self.notch[0] + self.top / self.notch[1]); G = np.clip(G, 0, 100); return 1 + p * np.where(G <= .1, G * 10 ** .5, np.where(G <= 1, np.sqrt(G), np.sqrt(np.sqrt(G))))
    def swings(self, a):      # log10 of how many swings of this amplitude it takes
        with np.errstate(divide="ignore"): return np.interp(-np.log10(np.maximum(a, 1e-300)), -self.la, GRID, left=0.0, right=1e9)
    def worn(self, N):      # what the finish leaves: nothing lost where the part breaks after a few swings
        return self.rough ** np.clip((N - 3) / 3, 0, 1)


class Round:
    """Stress at many points through one round. add() takes one moment after the other."""
    def __init__(self, r):
        self.r = r; self.S, self.P, self.when, self.cf = [], [], [], None
    def ready(self):
        """Which places are looked at, and the formula for their stress."""
        r = self.r; ids = [d["id"] for d in r.job["domains"]]; self.which = np.array([ids.index(d) for d in r.solids]); at = np.flatnonzero(np.repeat(np.isin(r.elreg, self.which), 6)); P = r.P[at]; key = np.round(P / (r.tolp * 3)).astype(np.int64); key -= key.min(0)
        _, one, back = np.unique((key[:, 0] * (key[:, 1].max() + 1) + key[:, 1]) * (len(r.dom) + 2) + np.repeat(r.elreg, 6)[at] + 1, return_index=True, return_inverse=True); self.at, self.one, self.back = at, at[one], back.reshape(-1); self.X = r.P[self.one]; self.reg = np.repeat(r.elreg, 6)[self.one]
        self.metal = np.zeros(len(self.one), bool)
        if r.metal: self.metal = np.isin(self.reg, [ids.index(d) for d in r.metal.ids])
    def formula(self):
        r = self.r; ir = IntegrationRule(points=[(1, 0), (0, 1), (0, 0), (.5, .5), (0, .5), (.5, 0)], weights=[1 / 6] * 6)
        if r.plate: m, b = r.R["m"], r.R["b"]; self.cf = CF((*(p + q for p, q in zip(m, b)), *(p - q for p, q in zip(m, b)))).Compile()
        else: self.cf = CF(tuple(r.R["s"])).Compile()
        self.mp = r.own.MapToAllElements(ir, VOL)
    def add(self, i=None):      # i: which moment, where they don't come in order
        r = self.r; self.when.append(len(self.when) if i is None else i)
        if self.cf is None: self.ready(); self.formula()
        v = np.array(self.cf(self.mp)); v = v.reshape(-1, v.shape[-1])[self.one]
        if r.plate: v = np.concatenate([np.c_[q[:, 0], q[:, 1], q[:, 2], 0 * q[:, 0]] for q in (v[:, :3], v[:, 3:])])
        self.S.append(v.astype(np.float64)); self.P.append(self.stretch() if r.metal else None)
    def stretch(self):
        """The lasting strain at the same places, from the three points inside every triangle."""
        import yielding; M = self.r.metal; e = np.matmul(yielding.CORNERS, M.past[0].reshape(-1, 3, 4)); e = np.concatenate([e, np.stack([.5 * (e[:, a] + e[:, b]) for a, b in ((0, 1), (1, 2), (0, 2))], 1)], 1)      # corners, then edge middles
        ids = [d["id"] for d in self.r.job["domains"]]; full = np.zeros((len(self.r.elreg), 6, 4)); full[np.isin(self.r.elreg, [ids.index(d) for d in M.ids])] = e; full = full.reshape(-1, 4)[self.at]; n = np.bincount(self.back); return np.stack([np.bincount(self.back, full[:, k]) / n for k in range(4)], 1)
    def pick(self, i): self.S, self.P = [self.S[k] for k in i], [self.P[k] for k in i]


def spun(S):      # stress less its mean, so that the length of the result is the von Mises stress: (moments, points, 4)
    m = (S[..., 0] + S[..., 1] + S[..., 3]) / 3; return np.stack([S[..., 0] - m, S[..., 1] - m, S[..., 3] - m, math.sqrt(2) * S[..., 2]], -1) * math.sqrt(1.5), 3 * m


def along(S, by):
    """One number that stands for the stress at a point as it swings: (moments, points). Also what is steady under it."""
    if by == "shear":
        d, tr = spun(S); far = lambda q: np.argmax(((d - q) ** 2).sum(-1), 0); i = np.arange(S.shape[1]); a = far(d[0]); b = far(d[a, i]); u = d[b, i] - d[a, i]; n = np.sqrt((u ** 2).sum(-1)); u = u / np.maximum(n, 1e-300)[:, None]; e = (d * u).sum(-1)
        flip = ((e - e.mean(0)) * (tr - tr.mean(0))).sum(0); flip = np.where(np.abs(flip) < 1e-9 * np.maximum((e ** 2).sum(0), 1e-300), (e * tr).sum(0), flip); return e * np.where(flip < 0, -1.0, 1.0), tr
    # across the plane on which the pull changes the most
    i = np.arange(S.shape[1]); best = np.zeros(S.shape[1]); e = S[..., 3].copy(); w = np.ptp(S[..., 3], 0)
    for k in range(36):
        t = k * math.pi / 36; c, s = math.cos(t), math.sin(t); q = S[..., 0] * c * c + S[..., 1] * s * s + 2 * S[..., 2] * c * s; z = np.ptp(q, 0); up = z > w * (1 + 1e-9); e[:, up] = q[:, up]; w = np.maximum(w, z)
    return e, e


def cycles(e):
    """Every closed swing of a round that repeats, at every point: yields (where, from, to, i, j), i and j the moments. (moments, points)"""
    n, m = e.shape; o = np.argmax(np.abs(e), 0); every = np.arange(m); idx = (o + np.arange(n + 1)[:, None]) % n; v = np.take_along_axis(e, idx, 0); st = np.empty((n + 2, m)); im = np.empty((n + 2, m), np.int32); top = np.zeros(m, np.int64)
    for k in range(n + 1):
        x = v[k]; live = np.ones(m, bool) if k == 0 else x != st[top - 1, every]
        while k:      # going on the same way: the point before was no turn
            a = live & (top >= 2); a[a] = (x[a] - st[top[a] - 1, every[a]]) * (st[top[a] - 1, every[a]] - st[top[a] - 2, every[a]]) > 0
            if a.any(): top[a] -= 1
            # a swing closes when the next one is at least as large
            c = live & (top >= 3); w = every[c]; t = top[c]; c_ = np.abs(x[w] - st[t - 1, w]) >= np.abs(st[t - 1, w] - st[t - 2, w]) * (1 - 1e-12); c_ &= np.abs(st[t - 1, w] - st[t - 2, w]) <= np.abs(st[t - 2, w] - st[t - 3, w]) * (1 + 1e-12); w = w[c_]
            if not len(w):
                if not a.any(): break
                continue
            t = top[w]; yield w, st[t - 2, w], st[t - 1, w], im[t - 2, w], im[t - 1, w], st[0, w]; top[w] -= 2
        w = every[live]; st[top[w], w] = x[w]; im[top[w], w] = idx[k][w]; top[w] += 1
    w = every[top >= 3]      # what stays is the largest swing: from the start to the other end and back
    if len(w): yield w, st[0, w], st[1, w], im[0, w], im[1, w], st[0, w]


def harm(S, P, M, G, skin, f=1.0, book=None):
    """What one round does at every point. S: stress (moments, points, 4), P: lasting strain where the metal was followed, G: slope of the peak,
    skin: is it at the surface, f: share of the average strength. Returns log10 of the rounds it lasts, and the largest amplitude."""
    e, tr = along(S, M.by); n = e.shape[1]; k = M.support(G) if G is not None else np.ones(n); D = np.zeros(n); top = np.zeros(n); hit = []; far = np.zeros(n)
    lo, hi = e.min(0), e.max(0); start = np.where(hi >= -lo, hi, lo); other = np.where(hi >= -lo, lo, hi); t0, t1 = np.argmax(e == start, 0), np.argmax(e == other, 0)
    if P is None and M.K:      # stress at the two ends of the largest swing, as the metal really has it
        s0 = M.real(start / k); s1 = s0 + 2 * np.sign(other - start) * M.real(np.abs(other - start) / 2 / k); ease = np.where(np.abs(start) > 0, np.abs(s0) / np.maximum(np.abs(start / k), 1e-300), 1.0)
    f0 = f
    for w, a, b, i, j, _ in cycles(e):
        f = f0[w] if np.ndim(f0) else f0      # one share for all of them, or one each
        ea = np.abs(b - a) / 2 / k[w]; mean = (a + b) / 2 / k[w]; lift = (tr[i, w] + tr[j, w]) / 2 / k[w]
        if M.by == "weld": amp = ea
        else:
            if P is not None:      # followed as it is
                dp = P[j, w] - P[i, w]; ep = np.sqrt(2 / 3 * (dp[:, 0] ** 2 + dp[:, 1] ** 2 + dp[:, 2] ** 2 + .5 * dp[:, 3] ** 2)); sa = ea; ea = np.sqrt(ea * (ea + M.E * ep / 2)); sm = lift
            elif M.K:
                sa = M.real(ea); big = np.minimum(i, j) == np.minimum(t0[w], t1[w]); big &= np.maximum(i, j) == np.maximum(t0[w], t1[w]); N_ = len(e); step = (i - t0[w]) % N_; fall = step <= (t1[w] - t0[w]) % N_; way = np.sign(other[w] - start[w])
                x0 = np.where(fall, s0[w] + 2 * way * M.real(np.abs(a - start[w]) / 2 / k[w]), s1[w] - 2 * way * M.real(np.abs(a - other[w]) / 2 / k[w])); x1 = x0 + 2 * np.sign(b - a) * sa; sm = np.where(big, (s0[w] + s1[w]) / 2, (x0 + x1) / 2)
                sm = sm + ease[w] * (lift - mean); sm = np.maximum(sm, np.minimum(0, lift))      # a steady twist does little harm; a steady pull does, whichever way it points
            else: sa, sm = ea, lift
            amp = ea * (sa / np.maximum(np.maximum(sa + sm, sa / 3), 1e-300)) ** (M.g - 1)
        N = M.swings(amp / f)
        if M.rough < 1:
            for _ in range(4): N = np.where(skin[w], M.swings(amp / f / M.worn(np.minimum(N, FULL))), N)
        use = np.where(skin[w], M.worn(np.minimum(N, FULL)), 1.0) if M.rough < 1 else 1.0; felt = amp / f / use
        np.add.at(D, w, 10.0 ** -np.minimum(N, 300)); np.maximum.at(top, w, amp); np.maximum.at(far, w, felt)
        if book is not None and len(w): book.append(dict(at=w, amp=amp, lo=np.minimum(a, b), hi=np.maximum(a, b), N=N, i=i, j=j, real=(sa, sm) if M.by != "weld" else None))
    with np.errstate(divide="ignore"): L = -np.log10(D)
    if M.limit: L = np.where(far <= M.flat * (1 + 1e-9), FULL, L)      # nothing gets past what it takes for ever
    return np.clip(L, 0.0, FULL), top


class Life:
    """The whole question: where a part breaks first, and after how many rounds."""
    def __init__(self, r):
        self.r, self.q = r, r.job["life"]; self.metals = {k: Metal(v) for k, v in self.q["metals"].items()}; self.f = float(self.q.get("chance") or 1.0); self.fw = float(self.q.get("weld") or self.f); self.want = float(self.q.get("want") or 0); self.round = Round(r); self.info = {}; self.steady = not r.job.get("time")
    def judge(self):
        """Life everywhere, from the moments that were kept."""
        r, R = self.r, self.round; t = time.time(); R.pick(np.argsort(R.when, kind="stable")) if not self.steady else None; ids = [d["id"] for d in r.job["domains"]]; S = np.stack(R.S); P = np.stack(R.P) if R.P[0] is not None else None; n = len(R.one); faces = S.shape[1] // n; reg = np.tile(R.reg, faces); own = np.tile(R.metal, faces); X = np.tile(R.X, (faces, 1)); self.S, self.P, self.reg, self.X, self.own = S, P, reg, X, own
        skin = np.tile(self.skin(), faces); self.G = G = np.zeros(len(reg)); self.L, self.top = np.full(len(reg), np.nan), np.full(len(reg), np.nan); self.skin_ = skin
        for d, M in self.metals.items():
            w = np.flatnonzero(reg == ids.index(d))
            if not len(w): continue
            if M.notch and M.by != "weld" and not r.plate: G[w] = self.slope(w, M)
            for g, i in ((True, w[own[w]]), (False, w[~own[w]])):
                if len(i): self.L[i], self.top[i] = harm(S[:, i], P[:, i] if g else None, M, G[i], skin[i], self.share(M))
        self.L, self.top = (q.reshape(faces, n) for q in (self.L, self.top)); self.face = np.argmin(np.nan_to_num(self.L, nan=FULL + 1) - 1e-13 * np.nan_to_num(self.top), 0) if faces > 1 else np.zeros(n, int); i = np.arange(n)
        self.life, self.amp = self.L[self.face, i], self.top[self.face, i]; r.tick("fatigue", t)
    def share(self, M): return M.share or (self.fw if M.by == "weld" else self.f)      # of the average strength
    def skin(self):
        """Which points lie at a free surface."""
        r, R = self.r, self.round; T = r.P.reshape(-1, 6, 2); solid = np.isin(r.elreg, R.which); E = np.flatnonzero(solid); num = np.full(len(r.P), -1); num[R.at] = R.back; ends = ((0, 1, 3), (1, 2, 4), (0, 2, 5)); a = np.concatenate([num[E * 6 + p] for p, _, _ in ends]); b = np.concatenate([num[E * 6 + q] for _, q, _ in ends]); m = np.concatenate([num[E * 6 + q] for _, _, q in ends])
        X = R.X; key = np.round((X[a] + X[b]) / (r.tolp * 6)).astype(np.int64); key -= key.min(0); one = key[:, 0] * (key[:, 1].max() + 1) + key[:, 1]; _, back, count = np.unique(one, return_inverse=True, return_counts=True); free = count[back.reshape(-1)] == 1; skin = np.zeros(len(X), bool)
        if r.job["mode"] == "axi": free &= ~((np.abs(X[a][:, 0]) < r.tolp * 3) & (np.abs(X[b][:, 0]) < r.tolp * 3))
        for q in (a, b, m): skin[q[free]] = True
        return skin
    def slope(self, w, M):
        """How fast the swing fades around every point, against its size, per mm: the mean slope of the triangles there."""
        r, R = self.r, self.round; n = len(R.one); e, _ = along(self.S[:, w], M.by); s = np.zeros(n); s[w] = np.ptp(e, 0) / 2; E = np.flatnonzero(r.elreg == self.reg[w[0]]); T = r.P.reshape(-1, 6, 2)[E]; num = np.full(len(r.P), -1); num[R.at] = R.back; I = num[E[:, None] * 6 + np.arange(6)]; v = s[I]; g = np.zeros((len(E), 2)); A = np.zeros(len(E))
        for a, m, b in ((0, 3, 1), (1, 4, 2), (2, 5, 0)):      # around the edges of the triangle, by Simpson's rule
            d = T[:, b] - T[:, a]; f = (v[:, a] + 4 * v[:, m] + v[:, b]) / 6; g += f[:, None] * np.stack([d[:, 1], -d[:, 0]], 1); A += T[:, a, 0] * T[:, b, 1] - T[:, b, 0] * T[:, a, 1]
        w_ = np.abs(A); g *= 2 * np.sign(A)[:, None]; o = np.zeros((n, 2)); c = np.bincount(I.reshape(-1), np.repeat(w_, 6), n)
        for k in (0, 1): o[:, k] = np.bincount(I.reshape(-1), np.repeat(g[:, k], 6), n) / np.maximum(c, 1e-300)
        return np.hypot(*o[w].T) / np.maximum(s[w], 1e-300)
    def twice(self, i, f=1.0, book=None):
        """Life at chosen points, for another share of the strength."""
        o = np.zeros(len(i)); ids = [d["id"] for d in self.r.job["domains"]]
        for k, p in enumerate(i): d = ids[self.reg[p]]; q = [] if book is not None else None; own = self.own[p]; o[k] = harm(self.S[:, [p]], self.P[:, [p]] if own else None, self.metals[d], self.G[[p]], self.skin_[[p]], f, q)[0][0]; book is not None and book.append(q)
        return o
    def reserve(self, i):
        """How many times all its loads could grow before the part lasts just as long as it has to. Where the metal was followed as it yields: how
        many times weaker it could be."""
        if not self.want: return None
        ids = [d["id"] for d in self.r.job["domains"]]; o = np.full(len(i), np.nan); goal = math.log10(self.want)
        for d, M in self.metals.items():
            w = np.flatnonzero(self.reg[i] == ids.index(d))
            if not len(w): continue
            p = i[w]
            for g in (True, False):
                q = w[self.own[p] == g]
                if not len(q): continue
                a = i[q]; lo, hi = np.full(len(q), -3.0), np.full(len(q), 3.0); S, P = self.S[:, a], self.P[:, a] if g else None
                for _ in range(16): m = (lo + hi) / 2; L, _ = harm(S if g else S * (10 ** m)[None, :, None], P, M, self.G[a], self.skin_[a], self.share(M) / 10 ** m if g else self.share(M)); ok = L >= goal * (1 - 1e-9); lo, hi = np.where(ok, m, lo), np.where(ok, hi, m)
                o[q] = 10 ** ((lo + hi) / 2)
        return o
    def bears(self, i, goals):
        """How many times all the loads could grow at chosen points for the part to last so many repeats: (points, goals)."""
        ids = [d["id"] for d in self.r.job["domains"]]; o = np.full((len(i), len(goals)), np.nan); goal = np.log10(goals)
        for d, M in self.metals.items():
            for g in (True, False):
                w = np.flatnonzero((self.reg[i] == ids.index(d)) & (self.own[i] == g))
                if not len(w): continue
                a = np.repeat(i[w], len(goal)); G = np.tile(goal, len(w)); lo, hi = np.full(len(a), -3.0), np.full(len(a), 3.0); S, P = self.S[:, a], self.P[:, a] if g else None
                for _ in range(14): m = (lo + hi) / 2; L, _ = harm(S if g else S * (10 ** m)[None, :, None], P, M, self.G[a], self.skin_[a], self.share(M) / 10 ** m if g else self.share(M)); ok = L >= G * (1 - 1e-9); lo, hi = np.where(ok, m, lo), np.where(ok, hi, m)
                o[w] = 10 ** ((lo + hi) / 2).reshape(len(w), -1)
        return o
    def around(self, i):
        """Between which lives most parts crack at a chosen point."""
        M = self.metals[[d["id"] for d in self.r.job["domains"]][self.reg[i]]]; return float(self.twice([i], 1 / M.band)[0]), float(self.twice([i], M.band)[0])
    def fields(self):
        """What is drawn and measured: values at the corners and edge middles of every triangle."""
        r, R = self.r, self.round; n = len(R.one); full = lambda v: (lambda o: (o.__setitem__(R.at, v[R.back]), o)[1])(np.full(len(r.P), np.nan)); self.res = self.reserve(np.arange(n) + n * self.face) if self.want else None
        return {"life": full(self.life), "swing": full(self.amp), **({"fres": full(np.clip(self.res, 1e-3, 1e3))} if self.res is not None else {})}
    def peaks(self):
        """Points that are worse off than everything around them, so that the flank of a peak doesn't count as a place of its own."""
        r, R = self.r, self.round; num = np.full(len(r.P), -1); num[R.at] = R.back; I = num[np.flatnonzero(np.isin(r.elreg, R.which))[:, None] * 6 + np.arange(6)]; amp = np.nan_to_num(self.amp); s = np.where(self.life >= FULL, FULL + 1 - amp / max(float(amp.max()), 1e-300), np.nan_to_num(self.life, nan=99))
        T = r.P.reshape(-1, 6, 2)[np.flatnonzero(np.isin(r.elreg, R.which))]; a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; self.size = np.zeros(len(s)); np.maximum.at(self.size, I.reshape(-1), np.repeat(np.sqrt(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), 6))
        low = np.full(len(s), 1e9); np.minimum.at(low, I.reshape(-1), np.repeat(s[I].min(1), 6)); return s <= low + 1e-6
    def worst(self, n=6):
        """The places that go first, each with its life for nearly all parts and on average, between which lives most parts lie, how much load it takes, and what happens there."""
        r, R = self.r, self.round; ids = [d["id"] for d in r.job["domains"]]; X = R.X; L = max(np.ptp(X[:, 0]), np.ptp(X[:, 1])); left = np.isfinite(self.life) & (self.amp > 0) & self.peaks(); o = np.lexsort((-np.nan_to_num(self.amp), np.nan_to_num(self.life, nan=99))); out = []; spots = []
        for k in o:
            if not left[k]: continue
            near = np.hypot(*(X - X[k]).T) < .05 * L; left &= ~near; i = k + len(R.one) * self.face[k]; d = ids[R.reg[k]]; M = self.metals[d]; book = []; mean = float(self.twice([i], 1.0, book)[0]); low, high = self.around(i); spots.append(i)
            rows = sorted((dict(amp=float(q["amp"][0]), lo=float(q["lo"][0]), hi=float(q["hi"][0]), N=min(float(q["N"][0]), 99.0), i=int(q["i"][0]), j=int(q["j"][0]), **({"real": [float(q["real"][0][0]), float(q["real"][1][0])]} if q["real"] else {})) for q in book[0]), key=lambda q: q["N"])
            out.append(dict(at=X[k].tolist(), size=float(self.size[k]), region=d, life=float(self.life[k]), mean=mean, low=low, high=high, amp=float(self.amp[k]), skin=bool(self.skin_[k]), slope=float(self.G[i]), support=float(M.support(self.G[[i]])[0]), face=int(self.face[k]) if r.plate else None, swings=rows[:12], count=len(rows), **({"reserve": float(self.res[k])} if self.res is not None else {})))
            if len(out) >= n or self.life[k] >= FULL and len(out) >= 1: break
        if out and len(self.S) <= 3000:      # a record with tens of thousands of turns would take too long
            for q, b in zip(out, self.bears(np.array(spots), GOALS)): q["bears"] = b.tolist()
        return out
    def probe(self, p):
        """One measurement of life, of what is left of the strength, or of the swing."""
        r, R = self.r, self.round; v = {"life": self.life, "fres": self.res, "swing": self.amp}[p["qty"]]
        if v is None: raise EngineError("probe", "Say first how many repeats it has to last.")
        low = p["qty"] != "swing"; most = {}; arr = np.full(len(r.P), np.nan); arr[R.at] = v[R.back]
        if p["kind"] == "point":
            with r.apart():
                try: m = r.own(p["x"] * MM, p["y"] * MM)
                except Exception: raise EngineError("probe", "This point is outside the model.")
            q = arr[m.nr * 6:m.nr * 6 + 6]; a, b = m.pnt[0], m.pnt[1]; c = 1 - a - b
            if not np.isfinite(q).all(): raise EngineError("probe", "This quantity doesn't exist in the region at this point.")
            w = np.array([a * (2 * a - 1), b * (2 * b - 1), c * (2 * c - 1), 4 * a * b, 4 * b * c, 4 * a * c]); v = float(w @ q); at = [p["x"], p["y"]]; v = min(max(v, float(q.min())), float(q.max())); j = m.nr * 6 + int(np.argmax(w))
        else:
            if p["kind"] == "edge": i = r.edge_samples(p["edges"], r.solids).reshape(-1)
            else: ids = [d["id"] for d in r.job["domains"]]; i = np.flatnonzero(np.repeat(np.isin(r.elreg, [ids.index(d) for d in p["regions"]]), 6))
            i = i[np.isfinite(arr[i])] if len(i) else i
            if not len(i): raise EngineError("probe", "This quantity doesn't exist here.")
            j = i[np.argmin(arr[i]) if low else np.argmax(arr[i])]; v, at = float(arr[j]), r.P[j].tolist()
        if p["qty"] == "life": k = R.back[np.searchsorted(R.at, j)]; most = {n: 10 ** min(max(q + v - float(arr[j]), 0.0), FULL) for n, q in zip(("low", "high"), self.around(k + len(R.one) * self.face[k]))}      # most parts lie between these
        return {"value": 10 ** v if p["qty"] == "life" else v, "at": at, **most}
    def report(self):
        r = self.r; m = dict(worst=self.worst(), want=self.want, repeats=GOALS, full=FULL, **self.info); out = []
        for p in self.q.get("probes", []):
            try: out.append({"id": p["id"], **self.probe(p)})
            except EngineError as e: out.append({"id": p["id"], "error": e.msg})
        m["probes"] = out; return m


# ---------------------------------------------------------------- what the part goes through
def plan(q, bends, wears=False):
    """Shares of the load, moment by moment, and where the round that repeats begins. bends: the answer doesn't simply grow with the load. wears: what came before matters."""
    P = [float(v) for v in q.get("levels") or [0, 1]]; lo, hi = min(P), max(P); steps = 4 if bends else 1; up = [lo + (hi - lo) * k / steps for k in range(steps + 1)]
    if bends and lo < 0 < hi and not any(abs(u) < 1e-12 for u in up): up = sorted([*up, 0.0])
    down = up[::-1]; rounds = max(1, int(q.get("rounds") or (3 if wears else 1))) if bends else 1; first = [0.0] if bends and lo != 0 else []
    way = [*first, *([u for u in up if u > (0 if first else -1e99)] if lo <= 0 else up)]
    for _ in range(rounds): way += [*down[1:], *up[1:]]
    return P, lo, hi, way, 2 * steps if len(up) == steps + 1 else 2 * (len(up) - 1)


def follow(r):
    """Solve the structure at every share of the load, one after the other. The heat, the flow and the fields around it are there already."""
    job, q, on = r.job, r.job["life"], r.on; L = r.life; big = bool(job["physics"].get("largeDeflection")); import yielding, moving; tab = ["table", ["var", "t"], []]; T = r.G.get("T"); hot = q.get("warm") and T is not None; wet = q.get("flow") and on["flow"]; coils = bool(q.get("field"))
    wears = bool(job.get("contacts") or yielding.wanted(r)); bends = bool(wears or big or coils or (r.mag or r.est) and moving.wanted(r) or hot and r.warm_stiff()); P, lo, hi, way, period = plan(q, bends, wears); n = len(way); times = [float(i) for i in range(n)]; tab[2] += [[t, v] for t, v in zip(times, way)]
    def wrap(b, keys):
        o = {**b}
        for k in keys:
            a, _, c = k.partition("."); v = (o.get(a) or {}).get(c) if c else o.get(a)
            if v not in (None, 0): o[a] = {**o[a], c: ["*", tab, v]} if c else ["*", tab, v]
        return o
    new = {**job}
    for name, moves in (q.get("moves") or {}).items():      # which entries of which list come and go, and which of their values
        a, _, c = name.partition("."); src = new[a][c] if c else new[a]
        if isinstance(src, list): src = [wrap(b, moves[str(i)]) if str(i) in moves else b for i, b in enumerate(src)]
        else: src = wrap(src, moves)
        if c: new[a] = {**new[a], c: src}
        else: new[a] = src
    if q.get("spin") and new.get("omega"): new["omega"] = ["*", tab, new["omega"]]
    was = r.job, r.clock; meta = {k: r.meta.get(k) for k in ("residualS", "dofsS", "path", "follow", "contact")}; c = r.clock = march.Clock(dict(end=max(times[-1], 1.0))); c.log = r.log; c.times = times; r.job = new; c.set(0.0); own = r.mag, r.est, r.shape, r.pair
    if coils:
        r.shape = r.pair = None
        if r.mag and not r.mag.ac: import magnetics; r.mag = magnetics.of(r); r.G.pop("A", None); r.mag.solve()
        if r.est: import charges; r.est = charges.Static(r); r.est.solve()
    if hot: g = T.vec.FV().NumPy(); full = g.copy(); cold = float(job.get("Tref", 20)); gT = GridFunction(T.space); gT.Set(cold); base = gT.vec.FV().NumPy().copy(); c.follow(times, [base + max(v, 0.0) * (full - base) for v in way], g)
    r.log("one round of the load"); r.calm = False; r.solve_structure(); s = r.solid
    if wet:
        push = r.fluid_load().copy(); plain = s["loads"]
        def loads(more=True, fields=True): return plain(more, fields) + (push * (max(c.value(tab), 0.0) - 1) if more else 0)
        s["loads"] = loads
    def ready(i):
        c.set(times[i])
        if hot and r.twin: r.twin.bring(T)
        if coils and not follows:
            if r.mag and not r.mag.ac: r.mag.solve()
            if r.est: r.est.solve()
    follows = moving.wanted(r) and not r.metal; path = held = slow = None
    if r.metal: path, kept, info = yielding.slowly(r, times, ready)
    elif r.contact: import contact; held = contact.slowly(r, times, ready)
    elif follows: slow = moving.slowly(r, times, ready)
    if path is not None and len(path) < n: raise EngineError("gives", "The metal gives way before the first round is over, so there is nothing to repeat. Lower the load.")
    if slow is not None and len(slow[0]) < n: raise EngineError("snap", "The gap snaps shut on the way to the full load, so there is no round to repeat.")
    kept = range(n) if bends else (n - 2, n - 1) if n > 1 else range(n); R = L.round; grown = []
    for i in kept:
        ready(i)
        if path is not None:
            st, v, f, touch, r.held = path[i]; r.metal.recall(st); s["vec"][:] = v; r.loadvec = f
            if r.contact: r.contact.recall(touch); r.contact.finish(f)
            else: s["finish"](f)
            r.metal.show()
        elif held is not None: r.contact.recall(held[i][0]); r.contact.finish(held[i][1])
        elif slow is not None: s["vec"][:] = slow[1][i]; s["finish"](slow[2][i])
        else: f = s["loads"](); s["settle"](f, 1.0 if big and i else 0.0); s["finish"](f)
        if R.cf is None: r.recover()
        else: [g.again() for g in r.smooth]
        R.add()
    # does it come back to the same place, round after round?
    last = len(R.S) - 1; info = dict(rounds=(n - 1 - (len(way) - 1) % period) // period if bends else 1, moments=n)
    if wears and last >= period:
        a, b = R.S[last - period], R.S[last]; size = max(float(np.abs(b).max()), float(np.abs(a).max()), 1e-300); info["drift"] = float(np.abs(a - b).max() / size)
        if R.P[0] is not None:
            eq = lambda d: np.sqrt(2 / 3 * (d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2 + .5 * d[:, 3] ** 2)); d = eq(R.P[last] - R.P[last - period]); j = int(np.argmax(d)); w = np.max([eq(R.P[k] - R.P[last - period]) for k in range(last - period, last)], 0); info.update(creep=float(d[j]), creepAt=R.X[j].tolist(), flows=float(w.max()), flowsAt=R.X[int(np.argmax(w))].tolist())
    block = list(range(last - period, last)) if bends else [0, 1] if last else [0]; R.pick(block); have = np.array([way[-1 - (len(way) - 1 - i)] for i in ([*kept][k] for k in block)])
    if sorted(set(P)) != sorted({lo, hi}) or len(P) != 2:      # a record of its own: in between, from the way up or the way down
        m = len(have); S, E = R.S, R.P; iu = [int(np.argmin(have)) + k for k in range(m)]; iu = [k % m for k in iu]; hv = have[iu]; top = int(np.argmax(hv)); up = iu[:top + 1]; dn = [*iu[top:], iu[0]]
        def at(v, rising):
            l = up if rising else dn[::-1]; x = have[l]; k = int(np.clip(np.searchsorted(x, v, "right") - 1, 0, len(x) - 2)); t = (v - x[k]) / (x[k + 1] - x[k]); mix = lambda Q: (1 - t) * Q[l[k]] + t * Q[l[k + 1]]; return mix(S), mix(E) if E[0] is not None else None
        z = [at(v, v > P[k - 1]) for k, v in enumerate(P)]; R.S, R.P = [a for a, _ in z], [b for _, b in z]
    L.info.update(info, levels=P if len(P) <= 60 else None, count=len(P)); r.job, r.clock = was; r.mag, r.est, r.shape, r.pair = own; r.meta.update({k: v for k, v in meta.items() if v is not None}); [r.meta.pop(k, None) for k, v in meta.items() if v is None]


def of(r):
    """Whether this job asks for a life. A beam's section has no round to follow yet."""
    if not r.job.get("life") or not r.on["structure"] or r.beam: return None
    return Life(r)


def add(r, out, mask=None):
    """Work out the life and put it with the results. out: the answer as it is; mask: which of the points were kept."""
    L = r.life; follow(r) if L.steady else None; L.judge(); F = L.fields(); meta = r.meta; meta["life"] = L.report(); t = time.time(); arr = out["arrays"]
    for k, v in F.items():
        if np.isfinite(v).any(): meta["ranges"][k] = [float(np.nanmin(v)), float(np.nanmax(v))]
        if arr: arr[k] = (v if mask is None else v[mask]).astype(np.float32)
    r.tick("fatigue", t); meta["time"] = {k: round(v, 3) for k, v in r.time.items()}; meta["seconds"] = round(time.time() - r.t0, 3); return out
