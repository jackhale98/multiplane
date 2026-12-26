"""Change over time.

One stepper serves every kind of physics. Each step solves three implicit stages (Alexander's third-order method, which damps
whatever is too quick to follow), compares the answer with a second-order one, and sets the next step from the difference. Steps
end exactly where a load switches. The physics gives it one function: solve M (U - before) / h + F(U, t) = 0.
"""
import math, time, json
import numpy as np
from ngsolve import *
import engine
from engine import EngineError, ev, uses, MM

GAM = 0.4358665215084590; C = (GAM, (1 + GAM) / 2, 1.0); A21 = (1 - GAM) / 2; B1, B2 = -(6 * GAM * GAM - 16 * GAM + 1) / 4, (6 * GAM * GAM - 20 * GAM + 5) / 4
_b = (1 - 2 * GAM) / (1 - GAM); E1, E2, E3 = B1 - 1 + _b, B2 - _b, GAM      # what the second-order answer differs by
JUMP = 1e-4      # the first step, and the first after a sudden change, as a share of the whole time
MOST = 6000      # steps; beyond this the period is too long for what happens in it


class Clock:
    """The time of day in a job. Parts of a formula that only depend on t become numbers that are renewed at every stage."""
    def __init__(self, c):
        self.end = float(c["end"]); self.count = int(c.get("frames") or 60); self.tol = float(c.get("tol") or 2e-3); self.hmax = float(c.get("hmax") or 0) or self.end / 12; self.stops = sorted({float(e) for e in c.get("stops", []) if 0 < e < self.end}); self.jumps = set(float(e) for e in c.get("jumps", []))
        self.settled = c.get("start") or {}; self.inertia = bool(c.get("inertia")); self.damping = float(c.get("damping") or 0); self.eddy = bool(c.get("eddy", True)); self.now = 0.0; self.pars = {}; self.log = lambda *a: None; self.info = {}
        few = len(self.stops) <= 2 * self.count; soon = JUMP * self.end; must = sorted({0.0, self.end, *(self.stops if few else []), *([e + soon for e in self.jumps if 0 < e < self.end - soon] if few else [])}); near = .1 * self.end / self.count; m = np.array(must)      # right before and right after every switch
        self.times = sorted([*must, *(float(q) for q in np.linspace(0, self.end, self.count + 1) if np.abs(m - q).min() > near)]); self.sides = {*self.stops, self.end}; self.led = []
    def follow(self, t, V, vec): self.led.append((np.asarray(t), V, vec)); self.lead(self.led[-1])      # values that were worked out before, straight lines in between
    def lead(self, q): t, V, vec = q; i = int(np.clip(np.searchsorted(t, self.now, "right") - 1, 0, len(t) - 2)); s = min(1.0, max(0.0, (self.now - t[i]) / (t[i + 1] - t[i]))); vec[:] = (1 - s) * V[i] + s * V[i + 1]
    def value(self, a, **more): return float(a) if isinstance(a, (int, float)) else float(ev(a, {"t": self.now, "pi": math.pi, **more}))
    def fold(self, a):
        if not isinstance(a, list) or a[0] == "par" or not uses(a, "t"): return a
        live = lambda q: isinstance(q, list) and (q[0] == "par" or any(live(z) for z in q[1:]))
        if not live(a) and not any(uses(a, v) for v in ("x", "y", "r", "z", "T")):
            k = json.dumps(a)
            if k not in self.pars: self.pars[k] = (Parameter(self.value(a)), a)
            return ["par", self.pars[k][0]]
        return [a[0]] + [self.fold(q) if isinstance(q, list) else q for q in a[1:]]
    def top(self, a):      # the most a value gets to
        if not isinstance(a, list): return abs(float(a or 0))
        return max(abs(float(ev(a, {"t": float(t), "pi": math.pi, "x": 0.0, "y": 0.0, "r": 0.0, "z": 0.0, "T": 20.0}))) for t in np.union1d(np.linspace(0, self.end, 400), [q + d for q in self.stops for d in (-1e-9 * self.end, 1e-9 * self.end)]))
    def set(self, t):
        t = 1e-12 * self.end if t <= 0 else t * (1 - 1e-12) if t in self.sides else t      # at a switch: just before it. At the start: just after
        if t == self.now: return
        self.now = t
        for p, a in self.pars.values(): p.Set(self.value(a))
        for q in self.led: self.lead(q)


class Shut(Exception): """A gap has closed, and what comes after isn't worked out."""


def march(clock, u, stage, judge, label, alg=None, opening=True, each=None, ready=None, mark=None, exact=False, ahead=None):
    """From time 0 to the end. stage(before, h, t, guess) gives the solution of one stage; judge(error, u) the size of an error, 1 being
    just acceptable. Returns the kept moments with the solution and its rate at each. exact: a step ends at every one of them, for something that
    moves so far that a smooth curve between two steps misses by more than it is strained. ahead: every stage starts from how the rates have been changing,
    which saves work where each look at the equations is dear. ahead is called when a step goes over a jump that no step is short enough for."""
    t, end = 0.0, clock.end; stops = [*clock.stops, end]; want = clock.times; times, sol, rate = [], [], []; hmax = clock.hmax; steps = back = 0; h = JUMP * end; k0 = None; fresh = True; at = 1; hist = []; zero = np.zeros_like(u); told = 0
    first = u.copy(); u = u.copy(); bend = tried = None; flat = 0; alg = np.zeros(len(u), bool) if alg is None else alg
    while t < end * (1 - 1e-12):
        stop = next(s for s in stops if s > t * (1 + 1e-12) + 1e-14 * end); must = stop; past = [s for s in want if s > t * (1 + 1e-12) + 1e-14 * end] if exact else []; stop = min(stop, past[0]) if past else stop; left = stop - t; h = min(h, hmax)
        if h >= left * .999: h, land = left, True
        elif past and ahead and h > left / 6: h, land = left / math.ceil(left / h * .999), False      # even steps from one kept moment to the next, so that the equations of one serve the others
        elif h > .5 * left: h, land = .5 * left, False
        else: land = False
        t1 = stop if land else t + h; ok = True
        try:
            if ready: ready(u, t)
            g = GAM * h; on = ahead is not None and k0 is not None; U1 = stage(u, g, t + g, u + (g * (k0 + g * bend if on and bend is not None else k0) if k0 is not None else 0)); k1 = (U1 - u) / g; b = u + h * A21 * k1; U2 = stage(b, g, t + C[1] * h, b + g * (k1 + (C[1] - C[0]) / C[0] * (k1 - k0) if on else k1)); k2 = (U2 - b) / g
            b = u + h * (B1 * k1 + B2 * k2); U3 = stage(b, g, t1, b + g * (k2 + (1 - C[1]) / (C[1] - C[0]) * (k2 - k1) if on else k2)); k3 = (U3 - b) / g; e = judge(h * (E1 * k1 + E2 * k2 + E3 * k3), U3)
            if not math.isfinite(e): raise FloatingPointError
        except FloatingPointError: ok, e = False, None
        except Shut:
            ok, e = False, None
            if h < 1e-3 * max(t, JUMP * end): clock.shut = t; break
        if ahead and ok and e > 1 and k0 is None:      # right after something changed all at once: if a step five times as short is no better, twice over, the change itself is a jump, and the step goes over it
            flat = flat + 1 if tried and h < .5 * tried[0] and e > .5 * tried[1] else 0; tried = h, e
            if flat == 2: e, flat, tried = 1.0, 0, None; ahead()
        if not ok or e > 1:
            back += 1; h *= .2 if e is None else max(.2, .85 * e ** (-1 / 3)); fresh = fresh or not ok
            if h < 1e-12 * end or back > MOST: raise EngineError("diverged", f"The solution could not be followed beyond {span(t)}. Something changes too fast there, or the flow no longer has a smooth solution.")
            continue
        steps += 1; hist.append(h)
        if steps > MOST: raise EngineError("steps", f"This needs more than {MOST:,} time steps, and only {span(t)} of {span(end)} was reached. Solve a shorter time, or let the loads change more slowly.")
        if not times: clock.first = (U1.copy(), k1.copy()); times.append(0.0); q = first if opening else U1.copy(); q[alg] = U3[alg]; sol.append(q); rate.append(np.where(alg, 0, k1))      # what has no memory is there from the first instant
        if each: each(t, h, ((B1, C[0], k1), (B2, C[1], k2), (GAM, 1.0, k3)), [q for q in want[at:] if q <= t1 * (1 + 1e-12)])
        while at < len(want) and want[at] <= t1 * (1 + 1e-12):
            s = 1.0 if want[at] >= t1 else (want[at] - t) / h; z = s - 1
            if fresh or k0 is None: q = U3 + z * h * k3 + z * z * (u - U3 + h * k3); d = k3 + 2 * z * (u - U3 + h * k3) / h; q[alg] = U3[alg]
            else: m = h * k0; n = h * k3; q = (1 + 2 * s) * z * z * u + s * z * z * m + s * s * (3 - 2 * s) * U3 + s * s * z * n; d = (6 * s * z * (u - U3) + (3 * s - 1) * z * m + s * (3 * s - 2) * n) / h
            times.append(float(want[at])); sol.append(q if s < 1 else U3.copy()); rate.append(d if s < 1 else k3.copy()); at += 1
            if mark: mark(times[-1], sol[-1])
        bend = (k3 - k2) / (h * (1 - C[1])) if ahead else None; u, k0, t, fresh = U3, k3, t1, False; f = min(5.0, .85 * max(e, 1e-9) ** (-1 / 3)); full = h if not land else max(h, hist[-2] if len(hist) > 1 else h)
        h = full * f if f > 1.3 or f < 1 else full
        if land and stop == must and t < end: fresh = True; k0 = None; h = min(h, JUMP * end if t in clock.jumps else h)
        if time.time() - told > .25: told = time.time(); clock.log(f"{label} {span(t)} of {span(end)}")
    clock.info[label] = dict(steps=steps, rejected=back, least=min(hist, default=0), most=max(hist, default=0)); return times, sol, rate


def span(t):
    for f, u, k in ((86400, "days", 2), (3600, "h", 1.5), (60, "min", 2), (1, "s", 1), (1e-3, "ms", 1)):
        if t >= f * k: return f"{t / f:.3g} {u}"
    return f"{t * 1e6:.3g} µs" if t else "0 s"


class Fields:
    """Electric potential, temperature, flow: the coupled system of engine.solve_fields, with what each kilogram of material stores."""
    def __init__(self, run, **k): self.r = run; self.__dict__.update(k); self.mat = None; self.held = None; self.worst = 0.0; self.made = self.tries = 0

    def begin(self, start):
        r, X, c = self.r, self.gf.space, self.r.clock; self.vec = self.gf.vec.FV().NumPy(); self.nil = self.gf.vec.CreateVector(); self.nil[:] = 0; self.still, self.lv, self.res, self.tmp, self.w1 = (self.gf.vec.CreateVector() for _ in range(5)); self.lv[:] = 0
        self.fix.AssembleLinearization(self.nil); self.fix.Apply(self.nil, self.still); self.mh.Assemble()
        if self.ml is not self.mh: self.ml.Assemble()
        self.start = start.copy(); self.seen = {n: 0.0 for n in self.names}; self.dirich = None; self.alg = np.zeros(len(start), bool)
        for n in self.names:
            if n not in ("T", "u"): self.alg[self.rng[n]] = True
        self.idx = self.S.idx; self.tick = 0; nv = r.mesh.nv      # sizes are read at the corners of the triangles: there the unknowns are the values themselves
        self.at = {n: np.r_[slice(q.start, q.start + nv)] if n == "T" else np.r_[slice(q.start, q.start + nv), slice(q.start + (q.stop - q.start) // 2, q.start + (q.stop - q.start) // 2 + nv)] for n, q in self.rng.items() if n in ("T", "u")}

    def size(self, n): return max(self.seen[n], self.floor[n])

    def ready(self, u, t):      # the field of alternating currents feels the temperature at the start of every step
        sw = self.r.partners; self.r.clock.set(t); hold = self.vec.copy(); self.vec[:] = u; [q.heed() for q in sw]; self.vec[:] = hold; [(q.meet(), q.check()) for q in sw]

    def mine(self): return self.S.slow or engine.DirectSolver.last is self.S

    def load(self, t):      # everything that depends on time but not on the solution
        r = self.r; r.clock.set(t)
        for q in r.partners: q.meet()
        if self.loads is not None: self.loads.Apply(self.nil, self.lv)
        if self.dirich is None or self.timed: self.dirich = self.bounds()[~self.free]

    def matrix(self, h):
        t = time.time(); r = self.r
        if self.hotmass: self.mh.Assemble()
        if self.a is not None: self.a.AssembleLinearization(self.gf.vec); m = self.a.mat; m.AsVector().data += self.fix.mat.AsVector()
        else:
            if self.mat is None: self.mat = self.fix.mat.CreateMatrix()
            m = self.mat; m.AsVector().data = self.fix.mat.AsVector()
        m.AsVector().data += (1 / h) * self.ml.mat.AsVector(); self.held = h; self.now = m; self.made += 1; r.tick("assemble", t); return m

    def stage(self, before, h, t, guess):
        self.load(t); r = self.r; vec = self.vec; self.ih.Set(1 / h); vec[:] = guess; vec[~self.free] = self.dirich; self.old.vec.FV().NumPy()[:] = before; last = None; fresh = False
        for it in range(14):
            q = time.time(); self.tmp.data = self.gf.vec - self.old.vec; self.res.data = self.fix.mat * self.gf.vec + (1 / h) * (self.ml.mat * self.tmp); self.res.data += self.still + self.lv
            if self.a is not None: self.a.Apply(self.gf.vec, self.w1); self.res.data += self.w1
            r.tick("assemble", q); b = self.res.FV().NumPy()
            if self.held != h or not self.mine(): m = self.matrix(h); q = time.time(); d = self.S.solve(m, b); fresh = True
            else: q = time.time(); d = self.S.again(b)
            r.tick("linear solve", q); vec[self.idx] -= d; self.tick += 1
            if self.a is None: break
            full = np.zeros_like(vec); full[self.idx] = d; e = max((np.abs(full[self.rng[n]]).max() / max(self.size(n), np.abs(vec[self.rng[n]]).max()) for n in self.names if n in ("T", "u", "V", "W")), default=0.0); q = e / last if last else None
            if not np.isfinite(e) or np.abs(vec).max() > 1e14 or it > 5 and e > 1: self.held = None; raise FloatingPointError
            if e < self.near * (1 if not q else min(1, max(.02, (1 - q) / q if q < 1 else .02))): break
            if q and q > .3:
                if fresh and q > .9 and it > 6: self.held = None; raise FloatingPointError
                self.held = None; fresh = False; last = None; continue      # the kept equations no longer fit
            last = e
        else: self.held = None; raise FloatingPointError
        return vec.copy()

    def judge(self, err, u):
        """Errors in modes that are quicker than the step are let through: they die out by themselves."""
        r = self.r; self.tmp.FV().NumPy()[:] = err; self.tmp.FV().NumPy()[self.alg] = 0; self.w1.data = (1 / self.held) * (self.mh.mat * self.tmp) if self.held else self.tmp; d = self.S.again(self.w1.FV().NumPy()) if self.held else err[self.idx]; e = np.zeros_like(err); e[self.idx] = d; o = 0.0
        for n in self.names:
            if n not in ("T", "u"): continue
            g = self.at[n]; self.seen[n] = max(self.seen[n], float(np.abs(u[g] - (self.start[g] if n == "T" else 0)).max())); o = max(o, float(np.abs(e[g]).max()) / self.size(n))
        return o / r.clock.tol

    def run(self, start):
        c = self.r.clock; self.begin(start); self.near = min(1e-3, .05 * c.tol); c.log = self.r.log; t, X, dX = march(c, start, self.stage, self.judge, "at", alg=self.alg, ready=self.ready if self.r.partners else None); self.r.steps += self.tick; c.info["at"]["matrices"] = self.made; return t, X, dX


class Solid:
    """Parts whose own mass holds them back: M d'' + C d' + K d = loads. The unknowns of a step are the movement and its speed.
    Damping is a share of what would stop every swing, the same for the slowest swing and one four times as quick, less in between."""
    def __init__(self, run, extra):
        r = self.r = run; self.__dict__.update(r.solid); c = r.clock; self.metal = r.metal; self.kept = []; self.done = 0.0; self.pair = r.pair      # pair: the field that follows the movement
        if self.pair: self.S = self.pair.K
        V, S, vec = self.V, self.S, self.vec; self.lasts = 0.0; u, v = V.TnT(); self.extra = extra; self.n = V.ndof; self.M = BilinearForm(V); self.M += (self.inertia(u, v) if r.plate else r.prop("rho") * InnerProduct(u, v) * self.w) * dx(definedon=self.D); self.M += (r.P2.nothing(u, v) if r.plate else 0 * InnerProduct(Grad(u), Grad(v))) * dx(definedon=self.D); self.M.Assemble(); self.Mm = self.M.mat; self.ties = r.ties if not r.plate else None
        self.res = vec.copy(); self.t1, self.t2 = self.gf.vec.CreateVector(), self.gf.vec.CreateVector(); self.idx = S.idx; bcs = [b for b in r.job["bcs"] if b["kind"] in ("pressure", "traction", "force", "displacement", "moment")] + (r.job.get("refs") or []) + r.job.get("face", []) + r.job.get("warps", []); self.timed = bool(extra) or "T" in r.G or moves(bcs); self.held_ = None; self.fv = None
        c.set(0); vec[:] = 0; T = r.G.get("T"); calm = c.settled.get("structure"); hold = T.vec.FV().NumPy().copy() if T is not None else None
        if not calm and T is not None: tv = T.vec.FV().NumPy(); tv[:] = 0; tv[:r.mesh.nv] = float(r.job.get("Tref", 20))      # the unknowns at the corners are the values themselves, the others what is on top of that
        if calm and self.pair:
            import moving; self.pair.base = self.load()
            try: f0, _ = moving.rest(self.pair)
            except moving.Snap as e: raise moving.snapped(e.q, r)
            self.pair.K.inv = None
        elif calm: f0 = self.load()
        else: self.own.Assemble(); f0 = self.own.vec.FV().NumPy().copy() + (self.ties.weight() if self.ties else 0)
        if not self.adrift and not (calm and self.pair): self.settle(f0)
        if not calm: vec[~self.free] = 0 * vec[~self.free]
        if T is not None: T.vec.FV().NumPy()[:] = hold
        self.tune(); self.start = np.r_[vec, 0 * vec]; self.metal and self.metal.calm(True); self.a.AssembleLinearization(self.gf.vec); self.K = self.a.mat.CreateMatrix(); g = np.zeros(self.n); self.grips(self.a.mat, g); self.K.AsVector().data = self.a.mat.AsVector(); A = self.K; self.felt = hold.copy() if self.warmE and hold is not None else None
        if self.adrift: A = self.K.CreateMatrix(); A.AsVector().data = self.K.AsVector() + (6 / c.end) ** 2 * self.M.mat.AsVector(); self.ties and self.ties.weigh(1, (6 / c.end) ** 2)      # how far it could drift in the time given
        S.solve(A, f0, False); self.still = 0.0
        if self.adrift: getattr(S, "S", S).rough = True      # it can go a long way, against which its stiffness is rounding
        for q in np.linspace(0, 1, 9): c.set(q * c.end); d = S.again(self.load() + (self.drawnpull() if self.pair else 0) - f0 + (self.push(vec) if T is not None else 0)); self.still = max(self.still, float(np.abs(self.spread(d)[self.at_()]).max()))
        self.metal and self.metal.calm(False)
        self.set_ = float(np.abs(self.held()[self.at_()]).max()); z = np.random.default_rng(1).standard_normal(len(self.idx)); full = np.zeros(self.n); w1 = 0.0      # slowest swing
        if self.adrift: w1 = self.first_swing((6 / c.end) ** 2)
        for _ in range(0 if self.adrift else 40):
            full[self.idx] = z; m = self.mul(self.Mm, full); d = S.again(m); k = float(z @ m[self.idx]) / float(d @ m[self.idx]); z = d / np.abs(d).max(); done = abs(k - w1) < 1e-7 * abs(k); w1 = k
            if done: break
        self.w1 = math.sqrt(max(w1, 0)); D = c.damping; self.al, self.be = (0.0, 2 * D / self.w1) if self.adrift else (2 * D * self.w1 * 4 / 5, 2 * D / (5 * self.w1));      # drifting off must not be held back
        self.f1 = self.w1 / 2 / math.pi; self.h = None; self.seen = 0.0; self.made = 0; self.at = self.at_()
    def first_swing(self, shift, m=12):
        """The slowest swing of parts that can also move off as a whole: a few shapes at once, leaving out those that don't bend anything."""
        Z = np.random.default_rng(1).standard_normal((len(self.idx), m)); old = None; I = lambda A, V: np.column_stack([self.mul(A, self.spread(v))[self.idx] for v in V.T])
        z = Z[:, 0]; top = 1e-8 * float(z @ I(self.K, Z[:, :1])[:, 0]) / max(float(z @ I(self.Mm, Z[:, :1])[:, 0]), 1e-300)      # top: against the quickest swings, what drifts slower than this is lost in rounding
        if top > shift: A = self.K.CreateMatrix(); A.AsVector().data = self.K.AsVector() + top * self.M.mat.AsVector(); self.ties and self.ties.weigh(1, top); self.S.solve(A, self.mul(self.Mm, self.spread(z)), False)
        for _ in range(30):
            Z = np.column_stack([self.S.again(self.spread(q)) for q in I(self.Mm, Z).T]); Z, _r = np.linalg.qr(Z); K, M = Z.T @ I(self.K, Z), Z.T @ I(self.Mm, Z); L = np.linalg.inv(np.linalg.cholesky((M + M.T) / 2)); w, Q = np.linalg.eigh(L @ (K + K.T) / 2 @ L.T); Z = Z @ (L.T @ Q); real = w[w > 1e-5 * w[-1]]; now = float(real[0]) if len(real) else float(w[-1])
            if old and abs(now - old) < 1e-4 * now: break
            old = now
        return now
    def at_(self):
        if self.r.plate: return self.spots
        nv = self.r.mesh.nv; return np.r_[slice(0, nv), slice(self.n // 2, self.n // 2 + nv)]      # movement at the corners of the triangles
    def spread(self, d): q = np.zeros(self.n); q[self.idx] = d; return q
    def mul(self, m, v): self.t1.FV().NumPy()[:] = v; self.t2.data = m * self.t1; q = self.t2.FV().NumPy().copy(); return q + self.ties.times(v, float(m is self.K), float(m is self.Mm)) if self.ties and (m is self.Mm or m is self.K) else q
    def push(self, at):      # what changing temperature adds
        self.tune(); hold = self.vec.copy(); self.vec[:] = at; self.a.Apply(self.gf.vec, self.t1); q = -self.t1.FV().NumPy().copy(); self.vec[:] = hold; return q + self.mul(self.K, at)
    def load(self):
        if self.fv is None or self.timed: self.fv = self.loads(False); self.fv = self.fv + self.extra["now"] if self.extra else self.fv
        return self.fv
    def drawnpull(self): return self.pair.pull(np.zeros(self.n))
    def tug(self, at):
        import moving
        try: return self.pair.pull(at)
        except moving.Closed: self.h = None; raise Shut()
    def tune(self):      # metal that yields: as warm as it is now, with the held points where they are now
        if self.metal: self.metal.aim(); self.metal.part(1.0)
    def ready(self, u, t):      # a step has been taken, so what the metal went through in it is final
        if t > self.done: self.mark(t, u, True); self.done = t
    def mark(self, t, u, final=False):
        self.r.clock.set(t); self.tune(); self.vec[:] = u[:self.n]
        if final: self.metal.commit()
        else: self.kept.append(self.metal.peek())
    def far(self, d): k = self.n // 2; nv = self.r.mesh.nv; return float(np.hypot(d[:nv], d[k:k + nv]).max())
    def warmer(self):
        """The stiffness, where it changes with the temperature, as it is by now. The damping goes with it."""
        T = self.r.G["T"].vec.FV().NumPy()
        if self.felt is None or not np.abs(T - self.felt).max() > 1e-9 * max(float(np.abs(T).max()), 1.0): return
        t = time.time(); hold = self.vec.copy(); self.felt = T.copy(); self.vec[:] = self.start[:self.n]; self.metal and self.metal.calm(True); self.a.AssembleLinearization(self.gf.vec); self.grips(self.a.mat, np.zeros(self.n)); self.K.AsVector().data = self.a.mat.AsVector(); self.metal and self.metal.calm(False); self.vec[:] = hold; self.r.tick("assemble", t)
    def drag(self, v): return self.al * self.mul(self.Mm, v) + self.be * self.mul(self.K, v)
    def stage(self, before, h, t, guess):
        r = self.r; r.clock.set(t); f = self.load(); n = self.n; d0, v0 = before[:n], before[n:]; vec = self.vec; vec[:] = guess[:n]
        if self.held_ is None or self.timed: self.held_ = self.held()
        vec[~self.free] = self.held_[~self.free]; self.tune(); self.warmE and self.warmer(); M = self.metal; since = t - self.done; q = 1 / h ** 2 + self.al / h; s = 1 + self.be / h; last = prev = None; base = f; x, was = vec.copy(), None
        if self.pair: f = base + self.tug(x)
        for it in range(20):
            t_ = time.time(); self.a.Apply(self.gf.vec, self.t1); g = self.t1.FV().NumPy() - f; self.grips(None, g); dv = (vec - d0) / h; g += self.mul(self.Mm, (dv - v0) / h) + self.drag(dv) + (self.ties.round(vec, dv) if self.ties and self.big else 0); renew = self.h != h or last is not None and last > .3
            if M: g -= self.be / since * M.lost(); renew = renew or M.moves() or self.flows      # what flows away for good isn't held back: only the elastic part of the swing is damped
            if renew:
                if self.big or M:
                    self.a.AssembleLinearization(self.gf.vec); A = self.a.mat; self.flows = M and M.flows
                    if self.flows: A.AsVector().data += self.be / since * (A.AsVector() - self.K.AsVector()) if not self.big else 0 * A.AsVector()
                    self.grips(A, np.zeros(n))
                else: A = self.N if hasattr(self, "N") else self.K.CreateMatrix(); self.N = A; A.AsVector().data = self.K.AsVector()
                A.AsVector().data += q * self.M.mat.AsVector() + (s - 1) * self.K.AsVector(); self.ties and self.ties.weigh(s, q); r.tick("assemble", t_); t_ = time.time(); d = self.S.solve(A, g); self.h = h; self.made += 1
            else: d = self.S.again(g, True)
            r.tick("linear solve", t_); vec[self.idx] -= d; r.steps += 1
            if self.pair and (not self.big or float(np.abs(d).max()) < 1e-2 * max(float(np.abs(vec).max()), 1e-30)):      # how much the field still has to learn of the movement in this step. What it leads to falls with the square of the step
                gone = self.far(vec - x)
                if was: self.lasts = max(.7 * self.lasts, gone / was / h ** 2)
                if self.lasts * h * h * gone > .02 * r.clock.tol * max(self.seen, .2 * self.still) if self.lasts else gone > 0: was = gone; x = vec.copy(); f = base + self.tug(x); continue
            if not self.big and not self.warmE and not (M and (M.look(vec) or M.moves() or self.flows)): break
            e = float(np.abs(d).max()) / max(float(np.abs(vec).max()), 1e-30)
            if not math.isfinite(e): self.h = None; raise FloatingPointError
            if e < 1e-7: break
            last = e / prev if prev and not renew else None; prev = e
        else: self.h = None; raise FloatingPointError
        if self.big and r.folds(): self.h = None; raise FloatingPointError
        if self.ties: self.ties.keep(vec)
        return np.r_[vec, (vec - d0) / h]
    def judge(self, err, u):
        n = self.n; self.seen = max(self.seen, float(np.abs((u[:n] - self.start[:n])[self.at]).max())); d = self.S.again(self.mul(self.Mm, err[:n]) * (1 / self.h ** 2 + self.al / self.h)); e = float(np.abs(self.spread(d)[self.at]).max()) / max(self.seen, .2 * self.still, .2 * self.set_, 1e-14) / (.2 * self.r.clock.tol)
        return max(e, min(self.metal.strayed() / (5 * self.r.clock.tol), 4) ** 3) if self.metal else e      # metal that yields: does the flow turn too much for one step?
    def run(self):
        c = self.r.clock; M = self.metal; self.flows = False; self.kept = [M.peek()] if M else []; self.t, self.X, self.dX = march(c, self.start, self.stage, self.judge, "movement at", ready=self.ready if M else None, mark=self.mark if M else None, exact=self.big); c.info["movement at"]["f1"] = self.f1; c.info["movement at"]["matrices"] = self.made
    def show(self, i):
        n = self.n
        if self.pair: self.pair.pull(self.X[i][:n], 0)
        if self.metal: self.metal.recall(self.kept[i])
        self.vec[:] = self.X[i][:n]; self.warmE and self.warmer(); self.r.between = i < len(self.X) - 1; turn = self.ties.round(self.vec, self.X[i][n:]) if self.ties and self.big else 0; f = self.loads(); self.finish(f - self.mul(self.Mm, self.dX[i][n:]) - self.drag(self.X[i][n:]) - turn); self.r.loadvec = f; self.metal and self.metal.show()


# ------------------------------------------------------------------ the whole story
FLOWS = {"heat", "current", "Fx", "Fy", "torque"}
RAW = {"H", "mur", "demag"}      # not smoothed, so their values jump from triangle to triangle


def moves(a): return uses(a, "t") if isinstance(a, list) and a and isinstance(a[0], str) else any(moves(q) for q in (a.values() if isinstance(a, dict) else a)) if isinstance(a, (dict, list, tuple)) else False


def story(r, swims=False):
    """Solve a job over time: every physics from start to end, then the results at each kept moment."""
    job, on = r.job, r.on; way = None if job.get("time") else job["path"]; c = r.clock = Clock(job.get("time") or dict(end=1.0)); c.log = r.log; mg = es = None
    if not way: r.G = {}; r.mag = r.est = None      # way: not time but a load that goes on a little at a time, over fields that are there already
    more = []; base = job.get("sources", []); some = any(on[k] for k in ("heat", "electric", "flow", "axial")); m = None
    if way: some = False; on = {**on, "magnetic": False, "static": False}
    if moves([job["bcs"], job.get("sources"), job.get("magnetics"), job.get("electrostatics"), job.get("omega")]): c.hmax = min(c.hmax, 2 * c.end / c.count)      # something keeps changing: never step over it
    r.shape = r.pair = None; c.shut = None
    if on["magnetic"]:
        import magnetics; mg = magnetics.of(r)
        if mg.ac: r.log("solving the alternating field"); r.partners.append(mg); c.set(0); mg.begin()
        if mg.remembers(): mg.march(); r.G.pop("A", None)
        if on["heat"]: more += [*mg.heat(), *getattr(mg, "warmth", [])]
    if on["static"]:
        import charges; es = charges.Static(r)
        if es.heats(): r.log("solving the electric field"); r.partners.append(es); c.set(0); es.solve(); more += es.heat()
    if more: job = r.job = {**job, "sources": [*base, *more]}
    import swim, moving as mv; r.swims = some and not way and (c.inertia or swims) and swim.wanted(r); r.stream = None
    if r.swims: r.shape = mv.Shape(r); r.stream = mv.Stream(r)
    if some: r.solve_fields(); m = r.march
    if way: mg, es, on = r.mag, r.est, r.on
    times = c.times; n = len(times); r.mag, r.est = mg, es
    if mg and "A" not in r.G and hasattr(mg, "A"): r.G["A"] = mg.A
    for par, _ in (r.p0.values() if on["flow"] and not way else ()): par.Set(0.0)
    if "T" in r.G and m: gain = GridFunction(r._gX.space); r.gain = gain.components[m["names"].index("T")] if len(m["names"]) > 1 else gain
    def pieces(i):      # the fields that push on the structure, without their results
        r.__dict__.pop("_vr", None); c.set(times[i])
        if m: flows(i, True, None)
        if mg: mg.recall(i) if hasattr(mg, "track") else mg.solve()
        if es: es.solve()
    def together():
        nonlocal m, times, n
        r.solve_structure(); s = r.solid_ = swim.Together(r); r.log("flow and parts together"); s.run(); times = c.times = list(s.t); n = len(times); m = r.march
        if n < 2: raise EngineError("shut", "The parts squeeze the fluid shut right at the start, so there is nothing to follow. Raise the load more slowly, or draw them further apart.")
        return s
    def moving():
        extra = {}
        if follow:
            import moving; moving.start(r)
            if on["flow"]:
                F = []
                for i in range(n): c.set(times[i]); flows(i, True, None); F.append(r.fluid_load())
                extra["now"] = np.zeros(r.V.ndof); c.follow(times, F, extra["now"])
        elif on["flow"] or mg or es:
            F = []
            for i in range(n): pieces(i); F.append((r.fluid_load() if on["flow"] else 0) + (mg.load(r.V) if mg else 0) + (es.load(r.V) if es else 0))
            extra["now"] = np.zeros(r.V.ndof); c.follow(times, F, extra["now"])
        if "T" in r.G: g = m["names"].index("T"); s_ = r.rng["T"]; c.follow(times, [q[s_] for q in m["X"]], r.G["T"].vec.FV().NumPy())
        s = Solid(r, extra); s.run()
        if follow:
            K = []
            for q in s.X: r.shape.lay(r.V, q[:s.n]); K.append(r.shape.closed())
            moving.record(r, K, r.pair)
            if c.shut is not None: r.meta["follow"]["shut"] = dict(t=float(c.shut), touch=False)
        c.led = [q for q in c.led if q[2] is not extra.get("now") and not ("T" in r.G and q[1][0].size == r.G["T"].vec.size and q is c.led[-1])]; return s
    def show(i, first=False, X=None):
        c.set(times[i]); r.__dict__.pop("_vr", None); r.__dict__.pop("_ch", None)
        if r.swims: solid.place(i)
        if m: flows(i, first, X)
        if r.swims:
            with r.shape: [(q.reshape(), q.solve()) for q in (mg, es) if q]
        elif follow: solid or r.pair.pull(slow[0][i], 0)
        elif not way:
            if mg: mg.recall(i) if hasattr(mg, "track") else mg.solve()
            if es: es.solve()
        if on["structure"]:
            if getattr(r, "ties", None): r.ties.moment(i, times[i])
            shape(i)
        t = time.time()
        if first or r.beam: r.recover(); r.sample()
        else:
            for q in r.smooth: q.again()
            r.resample()
        r.tick("results", t)
    def shape(i):
        if r.beam: r.solve_structure(); return
        q = r.solid
        if solid: solid.show(i); return
        if path:
            st, v, f, touch_, r.held = path[i]; r.metal.recall(st); q["vec"][:] = v; r.loadvec = f
            if r.contact: r.contact.recall(touch_); r.contact.finish(f)
            else: q["finish"](f)
            r.metal.show(); return
        if r.contact: r.contact.recall(held[i][0]); r.loadvec = f = held[i][1]; r.contact.finish(f); return
        if follow: q["vec"][:] = slow[1][i]; r.loadvec = f = slow[2][i]; q["finish"](f); return
        f = q["loads"](); r.loadvec = f; q["settle"](f, 1.0 if q["big"] and shape.at is not None and abs(shape.at - i) == 1 else 0.0); q["finish"](f); shape.at = i
    shape.at = None
    def flows(i, first, X):
        m["vec"][:] = m["X"][i] if X is None else X; r.swims or m["level"]()
        if r.swims: solid.level()
        if m["hot"] or first:
            with r.aflow(): m["mass"].Assemble()
        v = r._gX.vec.CreateVector(); v.FV().NumPy()[:] = m["rate"][i]; r.rate = (m["mass"].mat * v).Evaluate().FV().NumPy().copy()
        if "T" in r.G:
            gain.vec.data = v
            if r.twin: r.twin.bring(r.G["T"])      # parts that touch have a mesh of their own, which needs the temperature of this moment too
    solid = slow = held = path = None; follow = False; touch = [None] * len(times)
    if way: r.solve_structure(); import yielding; path, times, info = yielding.climb(r, way); c.times = times; n = len(times); touch = [None] * n; c.end = times[-1]; r.meta["path"] = info
    elif r.swims: solid = together()
    elif on["structure"] and not r.beam:
        c.set(0); (m or mg or es) and pieces(0); r.solve_structure(); follow = mv.wanted(r) and not hasattr(mg, "track")
        if m and not swims and not c.inertia and swim.wanted(r):
            if swim.steers(r, pieces, n): r.log("the parts steer the flow"); r.job = {**job, "sources": base} if more else job; r.partners = []; r.steps = 0; [r.__dict__.pop(k, None) for k in ("_vr", "_vf", "_ch", "rate", "gain", "solid", "march")]; r.rate = None; return story(r, True)
            r.meta["follow"] = dict(flow="still")
        def before(i): c.set(times[i]); m and flows(i, True, None)
        if c.inertia:
            solid = moving(); times = c.times = list(solid.t)
            if r.metal: r.meta["path"] = dict(go="time", gives=None, reach=None, full=len(times) - 1)
        elif r.metal: import yielding; path, times, r.meta["path"] = yielding.slowly(r, times, pieces); c.times = times; n = len(times); touch = [None] * n; follow = False
        elif r.contact: import contact; held = contact.slowly(r, times, pieces)
        elif follow: slow = mv.slowly(r, times, before); times = c.times = times[:len(slow[0])]
        n = len(times)
        if follow and n < 2: raise EngineError("snap", "The gap closes at the very start, so there is nothing to follow. Raise the load more slowly, or solve a shorter time.")
    last = n - 1; show(last, True); near = np.repeat(r.elreg > -2, 6); at = np.flatnonzero(near); P = r.P[at]; key = np.round(P / (r.tolp * 3)).astype(np.int64); key -= key.min(0); _, one, back = np.unique((key[:, 0] * (key[:, 1].max() + 1) + key[:, 1]) * (len(r.dom) + 2) + np.repeat(r.elreg, 6)[at] + 1, return_index=True, return_inverse=True)
    names = [k for k in r.arr if k not in ("x", "y", "region")]; lean = bool(job.get("lean")); kept = {k: np.empty((n, len(at) if k in RAW else len(one)), np.float32) for k in (("svm",) if lean else names) if k in names}; span = {}; series = {p["id"]: dict(v=[None] * n, at=[None] * n) for p in job["probes"]}; books = [None] * n; pulls = [None] * n; drags = [None] * n; free = mg.bodies() if mg else []; loose = es.bodies() if es else []; wired = [None] * n
    for i in [last, *range(last)]:
        if i != last: show(i)
        c.log(f"results {i + 1} of {n}")
        if r.life and not way and times[i] >= float(job["life"].get("since", 0)) * (1 - 1e-9): r.life.round.add(i)
        for k in names:
            q = r.arr[k][at] if k in RAW else r.arr[k][at][one]
            if k in kept: kept[k][i] = q
            if np.isfinite(q).any(): a, b = float(np.nanmin(q)), float(np.nanmax(q)); s = span.setdefault(k, [a, b]); s[0] = min(s[0], a); s[1] = max(s[1], b)
        if r.metal: r.metal.tell(i, last)
        t = time.time(); got = r.measure()
        if i == 0 and m:      # nothing has moved yet at the very first instant; what flows is taken from the first stage
            r.between = True; show(0, X=m["first"][0]); r.between = False; got = [b if p["qty"] in FLOWS and p.get("agg") == "total" else a for p, a, b in zip(job["probes"], got, r.measure())]
        for q in got:
            s = series[q["id"]]; s["v"][i] = q.get("value"); s["at"][i] = q.get("at")
            if "error" in q: s["error"] = q["error"]
        books[i] = r.balance()
        if r.contact: touch[i] = r.contact.report()
        with r.bent(): pulls[i] = [[float(q) for q in mg.pull(g)] for g in free]; drags[i] = [[float(q) for q in es.pull(g)] for g in loose]; wired[i] = [[e.get("U"), e.get("Q")] for e in es.electrodes()[0]] if es else None; r.tick("measure", t)
    peak = int(np.nanargmax([np.nanmax(q) for q in kept["svm"]])) if "svm" in kept else last
    err = dict(r.err)
    if n > 1: show(peak)
    if n > 1 and peak != last and "structure" in err: own = r.smooth, r.R; r.recover(); err["structure"] = r.err["structure"]; r.smooth, r.R = own      # at the end there may be nothing left to judge the mesh by. What is drawn keeps reading its own smoothed values
    spots = r.hotspots(); show(last); t = time.time(); T = r.P.reshape(-1, 6, 2)[:, :3][r.elreg > -2]; e = np.linalg.norm(T - np.roll(T, 1, 1), axis=2); a = np.abs((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1])) / 2; ql = 4 * math.sqrt(3) * a / (e ** 2).sum(1)
    with r.bent():
        if mg: r.meta["magnetic"] = mg.report() | {"pulls": pulls}
        if es: r.meta["static"] = es.report() | {"pulls": drags, "wired": wired}
    if r.contact: r.meta["contact"] = touch[last]; r.meta["contacts"] = touch
    dofs = r.meta.get("dofs", 0) + r.meta.get("dofsS", 0) + r.meta.get("dofsM", 0) + r.meta.get("dofsE", 0)
    r.meta.update(probes=[{"id": k, **({"value": s["v"][last], "at": s["at"][last]} if s["v"][last] is not None else {"error": s.get("error", "This has no value here.")})} for k, s in series.items()], series=series, err=err, adapt=[*getattr(r, "hist", []), {"dofs": dofs, "err": err}], elements=int((r.elreg > -2).sum()), quality={"min": float(ql.min()), "mean": float(ql.mean())}, hotspots=spots, balance=books[last], ranges=span, warn=r.warn)
    r.meta["clock"] = dict(times=[float(q) for q in times], end=c.end, stops=c.stops, peak=peak, runs=c.info, balances=books, tol=c.tol, **({"load": {k: r.meta["path"][k] for k in ("go", "gives")}} if way else {})); r.tick("post", t); r.meta["time"] = {k: round(v, 3) for k, v in r.time.items()}; r.meta["seconds"] = round(time.time() - r.t0, 3)
    if job.get("ccx"):
        off = way and info["go"] == "off" and info["gives"] is None
        if off: ends = r.metal.free, r.held, r.ties.grasp() if r.ties else []; show(info["full"])
        r.meta["ccx"] = r.ccx_deck(ends if off else None)
        if off: show(last)
    if r.life: import life; look = lambda q: life.add(r, q, at)
    else: look = lambda q: q
    if lean: return look({"meta": r.meta, "arrays": {}, "run": r})
    out = {k: (v[at].astype(np.float32) if k != "region" else v[v > -2]) for k, v in r.arr.items()}; r.arr = out if r.open else r.arr
    return look({"meta": r.meta, "arrays": out | {"~" + k: q.reshape(-1) for k, q in kept.items()} | {"~map": back.astype(np.int32).reshape(-1)}, "run": r})
