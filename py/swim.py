"""Flow and parts that move each other over time: a flag that flutters, a valve that swings, a piston that pumps.

Every step solves the flow and the parts as one set of equations. Where they touch they share their unknowns: the fluid there moves as the part does,
and what the fluid pushes with is what the part feels. So the weight of the fluid that a light part has to drag along is in the equations themselves,
which is where solving the two in turns breaks down. The mesh goes along with the parts, and the flow is written for a mesh that moves at a known speed.
The unknowns of a step: the fields (speed, pressure, temperature), the movement of the parts, its speed, and where the mesh lies."""
import math, time
import numpy as np
from ngsolve import *
import engine, march, moving
from engine import EngineError, DirectSolver

LEAST = .06      # how much of its size a triangle beside the parts has to keep


def wanted(r):
    """Can flow and parts be stepped together in this job, and should they be?"""
    return bool(r.job["physics"].get("follow")) and bool(r.on["structure"]) and not r.beam and not r.plate and not hasattr(r.mag, "track") and moving.beside(r)


def steers(r, moment, n):
    """Do parts that simply follow their loads ever move far enough to change the way of the flow? Half a percent off the narrowest bit of a channel changes the flow through it by about one percent. moment(i): puts the fields there."""
    q = r.solid; was = r.swims; r.swims = True; sh = moving.Shape(r); r.swims = was; c = r.clock; many = sorted({0, n - 1, *(int(k) for k in np.linspace(0, n - 1, 9))}, reverse=True)
    hit = [e for e in (0.0, *c.jumps) if e or not (c.settled.get("heat") or c.settled.get("flow"))]; many = [i for i in many if not any(-1e-12 * c.end <= c.times[i] - e < 1.5 * march.JUMP * c.end for e in hit)] or many      # a fluid that is set going all at once pushes without limit, but for no time: that moves nothing
    for i in many:
        moment(i)
        try: f = q["loads"](); q["settle"](f, 0.0); sh.glide(q["V"], q["vec"])
        except (EngineError, moving.Closed): return True      # the push of the flow round the shape as drawn is far more than they would feel
        e = np.array(Norm(Sym(Grad(sh.g)))(r.mesh.MapToAllElements(moving.SPOTS, VOL))).reshape(-1, len(moving.SPOTS)).max(1)
        if e[sh.inair].max(initial=0) > .003: return True
    q["vec"][:] = 0; return False


def at_once(a, t=0.0):      # the same job with the clock stopped
    if isinstance(a, dict): return {k: at_once(v, t) for k, v in a.items()}
    if isinstance(a, (list, tuple)): return t if len(a) == 2 and a[0] == "var" and a[1] == "t" else [at_once(v, t) for v in a]
    return a


def begin(r, gf, level):
    """What flows at the start is there already. From here on pressures are what they are and not measured from the outlet, since the parts feel all of them.
    Where the flow and the parts have both settled, they start from the shape they have settled on together."""
    c = r.clock; vec = gf.vec.FV().NumPy(); p = r.rng["p"]; r.begun = None; done = (c.settled.get("heat") or c.settled.get("flow")) and not r.sought
    if done and (c.settled.get("structure") or not c.inertia):
        ph = r.job["physics"]; hot = bool(c.settled.get("heat")); job = at_once({k: v for k, v in r.job.items() if k not in ("time", "sources", "life", "snap", "ccx")}); r.log("settling flow and parts")
        q = engine.Run({**job, "sources": at_once(r.job.get("sources", [])), "physics": ph if hot else {**ph, "heat": False, "electric": False, "magnetic": False, "static": False}}, r.log); q.mesh = r.mesh; q.w, q.we = r.w, r.we; q.G = {}; q.tolp = r.tolp
        if hot: q.mag, q.est = r.mag, r.est
        try: q.solve_fields(); q.solve_structure()
        except EngineError as e:
            if e.code not in ("diverged", "washed", "buckled"): raise
            r.sought = EngineError("unsettled", "Flow and parts have no settled state at the start, so there is nothing to begin from. Let them start at rest instead."); r.shape.g.vec[:] = 0
        else:
            for n in q.names: r.G[n].vec.data = q.G[n].vec
            r.begun = q.G["d"].vec.FV().NumPy().copy()
            if q.shape: r.shape.g.vec.data = q.shape.g.vec
        for g in q.mag, q.est: g and (g.reshape(), g.solve())
    if r.begun is None:
        for k, (par, lvl) in r.p0.items():
            if not done: vec[p.start + r.pdofs[k]] = lvl
            elif c.settled.get("heat"): vec[p.start + r.pdofs[k]] += lvl
    for k, (par, lvl) in list(r.p0.items()): par.Set(0.0); r.p0[k] = (par, 0.0)


class Table:
    """The equations of both in one table: first the unknowns of the parts, then those of the fields. A field unknown that is also one of a part goes by the number it has there."""
    def __init__(self, n, m, to, fr): self.n, self.m, self.height = n, m, n + m; self.num = np.arange(n, n + m); self.num[fr] = to; self.wet = np.zeros(m, bool); self.wet[fr] = True; self.size = None
    def fill(self, A, B, h):
        """A: the fields, B: the parts. The parts count in distance and the fluid in speed, so what the speed of the shared ones does is worth 1 / h."""
        (v, c, r), (w, d, s) = ([np.asarray(q) for q in M.CSR()] for M in (A, B)); N = self.height
        if self.size != (len(v), len(w)):
            row = np.repeat(np.arange(self.m), np.diff(r.astype(np.intp))); col = c.astype(np.intp); own = np.repeat(np.arange(self.n), np.diff(s.astype(np.intp)))
            key, to = np.unique(np.r_[self.num[row].astype(np.int64) * N + self.num[col], own.astype(np.int64) * N + d], return_inverse=True); self.to = to.reshape(-1); self.c = (key % N).astype(np.int32); self.r = np.searchsorted(key, np.arange(N + 1, dtype=np.int64) * N).astype(np.intp); self.fast = self.wet[col]; self.size = (len(v), len(w))
        self.v = np.bincount(self.to, np.r_[np.where(self.fast, v / h, v), w], len(self.c)); return self
    def CSR(self): return self.v, self.c, self.r


class Together(march.Solid):
    """The parts and what flows round them. A state is one long row: fields, movement, its speed, the mesh."""
    best = 0.0      # how much every look at the equations gained when they were new
    def __init__(self, r):
        self.mass = 1.0 if r.clock.inertia else 0.0; settled = r.clock.settled
        if not self.mass: r.clock.settled = {**settled, "structure": True}
        super().__init__(r, None); r.clock.settled = settled; F = self.F = r.march["run"]; F.vec = self.u = F.gf.vec.FV().NumPy(); self.m = m = len(self.u); n = self.n; mesh = r.mesh; sh = self.shape = r.shape
        if r.begun is not None: self.start = np.r_[r.begun, 0 * r.begun]
        e = [q for q in r.seg if len(r.edge_sides(q)) == 2 and len(r.edge_sides(q) & set(r.planar)) == 1 and r.edge_sides(q) & set(r.solids)]; to, fr = (np.flatnonzero(np.array(list(sp.GetDofs(r.bnd(e))), bool)) for sp in (self.V, r.G["u"].space)); assert len(to) == len(fr); own = ~np.isin(to, [v + k * (n // 2) for v, k in r.guides()]); to, fr = to[own], fr[own]
        self.to, self.fr = to, fr + r.rng["u"].start; free = F.free.copy(); free[self.fr] = False; self.sealed = []
        for g in r.streams:      # a sealed space sets its own pressure when something can give way around it
            if r.touching(g, "outlet"): continue
            v = r.G["u"].space.TestFunction(); q = LinearForm((div(v) + (v[0] / x if r.axi else 0)) * r.w * dx(definedon=r.mats(g))).Assemble().vec.FV().NumPy(); q = np.abs(q[fr]) > 1e-9 * np.abs(q).max(initial=0); pin = r.rng["p"].start + r.pdofs[g[0]][0]; free[pin] = bool((q & self.free[to]).any())
            if not free[pin]: self.sealed.append(g)
        self.loose = free; self.both = DirectSolver(np.r_[self.S.idx, n + np.flatnonzero(free)], np.vstack([self.S.xy, F.S.xy]), r.ties); self.table = Table(n, m, to, self.fr); self.res_, self.w1_, self.tmp_ = (F.gf.vec.CreateVector() for _ in range(3)); self.rim = None; self.h_ = None; self.tick = 0; self.made = 0; nv = mesh.nv
        self.at_f = {k: np.r_[slice(q.start, q.start + nv)] if k == "T" else np.r_[slice(q.start, q.start + nv), slice(q.start + (q.stop - q.start) // 2, q.start + (q.stop - q.start) // 2 + nv)] for k, q in r.rng.items() if k in ("T", "u")}
        T = np.linspace(0, r.clock.end, 201 if self.timed else 1); go = []      # how fast things will move, about: what comes in, what is moved by hand, and a part that swings about its place. Far below that, at the start, speeds needn't be followed closely
        for t in T: r.clock.set(t); go.append(self.held()[self.at])
        r.clock.set(0); self.seen_ = {k: 0.0 for k in F.names}; self.before_ = dict(self.seen_); self.pace = .05 * max(r.brisk, float(np.abs(np.diff(np.array(go), axis=0)).max(initial=0)) / max(T[-1] / 200, 1e-300) if len(T) > 1 else 0.0, self.mass * self.still * self.w1); self.fields = [q for q in (r.mag, r.est) if q]; self.lasts = 0.0; self.near = min(1e-3, .05 * r.clock.tol); r.meta["dofs"] = int(free.sum()); r.meta["dofsS"] = len(self.S.idx)
        for q in self.fields:      # their equations take turns with these, so they are solved elsewhere
            if hasattr(getattr(q, "S", None), "aside"): q.S.aside = True
        sh.glide(self.V, self.start[:n]); self.start = np.r_[self.u, self.start, sh.g.vec.FV().NumPy()]; self.first_ = self.start[:m].copy()
        way_in = r.edges_of("inlet"); self.wide = bool(way_in) and bool(np.isin(self.fr, r.rng["u"].start + np.flatnonzero(np.array(list(r.G["u"].space.GetDofs(r.bnd(way_in))), bool))).any())      # an inlet that ends on a part changes with it

    def split(self, a): n, m = self.n, self.m; return a[:m], a[m:m + n], a[m + n:m + 2 * n], a[m + 2 * n:]
    def ready(self, a, t):
        r = self.r; r.clock.set(t); self.u[:] = a[:self.m]; [q.heed() for q in r.partners]; [(q.meet(), q.check()) for q in r.partners]
        top = float(np.abs(a[self.at_f["u"]]).max(initial=0))      # the hold on the volume is made for the speeds that occur
        if top > 1.5 * r.brisk: r.brisk = top; r.set_gd(); self.h_ = None
    def tug(self, at):
        """What electric and magnetic fields pull with, now that the parts are here."""
        r = self.r; f = np.zeros(self.n); r.near = 1e-4
        try:
            with self.shape:
                for q in self.fields: q.reshape(); q.solve(); f += q.load(self.V)
        finally: del r.near
        return f
    def size(self, k): return max(self.seen_[k], self.F.floor[k], self.pace if k == "u" else 0)
    def scale(self): return max(self.seen, .2 * self.still, .2 * self.set_, 1e-14)

    def stage(self, before, h, t, guess):
        try: return self.stage_(before, h, t, guess)
        except (FloatingPointError, march.Shut): self.shape.g.vec.FV().NumPy()[:] = self.split(before)[3]; self.shape.lean = None; raise      # a search that went astray leaves the mesh lying just anywhere, and the way back from there can be barred
    def stage_(self, before, h, t, guess):
        r, F, n, m = self.r, self.F, self.n, self.m; r.clock.set(t); [q.meet() for q in r.partners]; f = self.load(); u0, d0, v0, x0 = self.split(before); vec, u, sh = self.vec, self.u, self.shape; ug, dg, _, _ = self.split(guess); fluid = r.rng["u"]
        if self.held_ is None or self.timed: self.held_ = self.held()
        u[:] = ug; vec[:] = dg; vec[~self.free] = self.held_[~self.free]; self.warmE and self.warmer(); F.ih.Set(1 / h); F.old.vec.FV().NumPy()[:] = u0; M = self.mass; q = M / h ** 2 + M * self.al / h; s = 1 + M * self.be / h; last = was = None; new = False; pos, spd = sh.g.vec.FV().NumPy(), sh.speed.vec.FV().NumPy(); pull = 0; rim = None; learn = bool(self.fields)
        for it in range(25):
            try: sh.glide(self.V, vec, max(1e-12, min(1e-5, self.near * max(self.size("u"), float(np.abs(u[fluid]).max(initial=0))) * h / sh.span)))      # as closely as the speed of the mesh asks for
            except moving.Closed: self.h_ = None; raise march.Shut()
            if sh.least < LEAST: self.h_ = None; raise march.Shut()
            spd[:] = (pos - x0) / h; t_ = time.time(); dv = (vec - d0) / h
            with sh:
                if rim is None or self.wide: rim = self.rim = F.bounds() if self.rim is None or F.timed or self.wide else self.rim
                u[~F.free] = rim[~F.free]; u[self.fr] = dv[self.to] + rim[self.fr]; F.a.Apply(F.gf.vec, self.res_)
            R = self.res_.FV().NumPy()
            if learn: pull = self.tug(vec); at = vec.copy(); learn = False
            self.a.Apply(self.gf.vec, self.t1); g = self.t1.FV().NumPy() - f - pull; self.grips(None, g); g += M * self.mul(self.Mm, (dv - v0) / h) + self.damp(dv) + (self.ties.round(vec, dv) if self.ties and self.big else 0); G = np.r_[g, R]; G[self.to] += R[self.fr]; r.tick("assemble", t_)
            if self.h_ != h or DirectSolver.last is not self.both and not self.both.slow: self.matrix(h, q, s); t_ = time.time(); d = self.both.solve(self.now, G); new = True; fresh = it
            else: t_ = time.time(); d = self.both.again(G, True)
            r.tick("linear solve", t_); full = np.zeros(n + m); full[self.both.idx] = d; vec -= full[:n]; full = full[n:]; full[self.fr] = 0; u -= full; self.tick += 1; z = np.zeros(n); z[self.S.idx] = d[:len(self.S.idx)]
            e = max(float(np.abs(full[r.rng[k]]).max(initial=0)) / max(self.size(k), float(np.abs(u[r.rng[k]]).max(initial=0))) for k in F.names if k in ("T", "u", "V", "W")); gone = float(np.abs(z[self.at]).max(initial=0)) / max(self.scale(), float(np.abs(vec[self.at]).max(initial=0)))
            e = max(e, float(np.abs(z[self.to]).max(initial=0)) / h / max(self.size("u"), float(np.abs(u[fluid]).max(initial=0))), gone); q_ = e / last if last else None
            if not math.isfinite(e) or np.abs(u).max() > 1e14 or it > 6 and e > 1: self.h_ = None; raise FloatingPointError
            if e < self.near * (1 if not q_ else min(10, max(.02, (1 - q_) / q_ if q_ < 1 else .02))):      # by the pace so far, what is left after this is e q / (1 - q)
                if self.fields:      # how much those fields still have to learn of the movement in this step. What it leads to falls with the square of the step
                    far = self.far(vec - at)
                    if was: self.lasts = max(.7 * self.lasts, far / was / h ** 2)
                    if self.lasts * h * h * far > .02 * r.clock.tol * self.scale() if self.lasts else far > 0: was, learn, last = far, True, None; continue
                break
            if q_ and new and it - fresh == 1: self.best = q_
            if q_ and q_ > max(.3, 1.4 * self.best):
                if new and q_ > .9 and it > 8: self.h_ = None; raise FloatingPointError
                if not new: self.h_ = None; last = None; continue      # the kept equations no longer fit
            last = e
        else: self.h_ = None; raise FloatingPointError
        if self.big and r.folds(): self.h_ = None; raise FloatingPointError
        if self.ties: self.ties.keep(vec)
        dv = (vec - d0) / h; u[self.fr] = dv[self.to] + rim[self.fr]; return np.r_[u, vec, dv, pos]

    def damp(self, v): return self.drag(v) if self.mass else 0
    def matrix(self, h, q, s):
        t = time.time(); r, F = self.r, self.F
        with self.shape: F.a.AssembleLinearization(F.gf.vec)
        if self.big: self.a.AssembleLinearization(self.gf.vec); A = self.a.mat; self.grips(A, np.zeros(self.n))
        else: A = self.N = getattr(self, "N", None) or self.K.CreateMatrix(); A.AsVector().data = self.K.AsVector()
        A.AsVector().data += q * self.M.mat.AsVector() + (s - 1) * self.K.AsVector(); self.ties and self.ties.weigh(s, q); self.now = self.table.fill(F.a.mat, A, h); self.h_ = h; self.made += 1; r.tick("assemble", t)

    def judge(self, err, a):
        """Errors in modes that are quicker than the step are let through: they die out by themselves."""
        r, F, n, m = self.r, self.F, self.n, self.m; ef, ed, _, _ = self.split(err); u, d, _, _ = self.split(a); self.before_ = dict(self.seen_); self.seen = max(self.seen, float(np.abs((d - self.start[m:m + n])[self.at]).max(initial=0))); h = self.h_
        for k, at in self.at_f.items(): self.seen_[k] = max(self.seen_[k], float(np.abs(u[at] - (self.first_[at] if k == "T" else 0)).max(initial=0)))
        w = self.tmp_.FV().NumPy(); w[:] = 0
        for k in self.at_f: w[r.rng[k]] = ef[r.rng[k]]
        with self.shape: F.mh.Assemble()
        self.w1_.data = (1 / h) * (F.mh.mat * self.tmp_) if h else self.tmp_; R = self.w1_.FV().NumPy(); G = np.r_[self.mass * self.mul(self.Mm, ed) * (1 / h ** 2 + self.al / h), R]; G[self.to] += R[self.fr]; o = self.both.again(G); y = np.zeros(n + m); y[self.both.idx] = o; e = 0.0
        for k, at in self.at_f.items(): e = max(e, float(np.abs(y[n + at]).max(initial=0)) / self.size(k))
        z = np.zeros(n); z[self.S.idx] = o[:len(self.S.idx)] if self.mass else ed[self.S.idx]; return max(e, float(np.abs(z[self.at]).max(initial=0)) / self.scale() / .5) / r.clock.tol

    def calm(self, start):
        """Where flow and parts come to rest, when no search finds it: on through time from what there is, in steps so long and blunt that nothing goes on swinging."""
        r = self.r; r.log("flow and parts calm down"); a = start; once = self.shape.span / max(r.brisk, 1e-300); h = .01 * once; wait = 2; near = self.near; far = lambda b: max(float(np.abs((b - a)[self.at_f["u"]]).max(initial=0)) / self.size("u"), float(np.abs((b - a)[self.m:self.m + self.n][self.at]).max(initial=0)) / max(self.scale(), float(np.abs(b[self.m:self.m + self.n][self.at]).max(initial=0))), *(float(np.abs((b - a)[self.at_f[k]]).max(initial=0)) / self.size(k) for k in self.at_f if k != "u"))
        for i in range(400):
            was = self.tick
            try: self.ready(a, 0.0); b = self.stage(a, h, 0.0, a)
            except (FloatingPointError, march.Shut):
                h *= .4; wait = 3
                if h < 1e-6 * once: break
                continue
            e = far(b) * once / h; a = b; wait -= 1; self.near = near if e > .03 else min(near, 1e-5)
            if e < 1e-4 and h > .05 * once: a[self.m + self.n:self.m + 2 * self.n] = 0; self.h_ = None; self.near = near; return a      # in the time the flow takes to pass, next to nothing would change
            if wait < 1 and self.tick - was < 7 and h < 1e3 * once: h *= 2 if self.tick - was < 4 else 1.4
        self.near = near; raise r.sought

    def forget(self): self.seen_ = dict(self.before_)      # how fast things went in a jump is no measure for what comes after
    def run(self):
        r, c, m, n = self.r, self.r.clock, self.m, self.n; F = self.F; alg = np.zeros(len(self.start), bool)
        for k in F.names: alg[r.rng[k]] = k not in ("T", "u")
        if not self.mass: alg[m + n:m + 2 * n] = True
        if r.sought: self.start = self.calm(self.start); self.first_ = self.start[:m].copy()
        t, X, dX = march.march(c, self.start, self.stage, self.judge, "flow and parts at", alg=alg, ready=self.ready, exact=self.big, ahead=self.forget); r.steps += self.tick; info = c.info["flow and parts at"]; info["matrices"] = self.made
        if self.mass: info["f1"] = self.f1
        self.t = t; self.X = [q[m:m + 2 * n] for q in X]; self.dX = [q[m:m + 2 * n] for q in dX]; self.lies = [q[m + 2 * n:] for q in X]; self.goes = [q[m + 2 * n:] for q in dX]; M = r.march; M.update(t=t, X=[q[:m] for q in X], rate=[q[:m] for q in dX], first=(c.first[0][:m], c.first[1][:m])); M["done"](); r.meta["residual"] = self.both.worst
        K = []; least = 1.0
        for i in range(len(t)): self.place(i); K.append(self.shape.closed()); least = min(least, self.shape.left())
        j = int(np.argmax([k[0] for k in K])); r.meta["follow"] = dict(closed=K[j][0], at=K[j][1], gap=K[j][2], course=[k[0] for k in K]) if self.fields else {}; r.meta["follow"]["flow"] = dict(together=True, now=max(self.far(q[:n]) for q in self.X) / engine.MM, squeeze=1 - least)
        if c.shut is not None: r.meta["follow"]["shut"] = dict(t=float(c.shut), touch=False)
    def place(self, i): self.shape.g.vec.FV().NumPy()[:] = self.lies[i]; self.shape.speed.vec.FV().NumPy()[:] = self.goes[i]; self.r.__dict__.pop("_vr", None)
    def level(self):      # rigid walls all round: the average pressure is the one it was filled at, taken as zero
        r = self.r
        for g in self.sealed: D = r.mats(g); self.u[r.rng["p"].start + r.pdofs[g[0]]] -= Integrate(r.G["p"] * r.w * dx(definedon=D), r.mesh) / Integrate(r.w * dx(definedon=D), r.mesh)
    def show(self, i):
        n = self.n; self.vec[:] = self.X[i][:n]; self.warmE and self.warmer(); self.r.between = i < len(self.X) - 1; turn = self.ties.round(self.vec, self.X[i][n:]) if self.ties and self.big else 0; f = self.loads(); self.finish(f - self.mass * self.mul(self.Mm, self.dX[i][n:]) - self.damp(self.X[i][n:]) - turn); self.r.loadvec = f
