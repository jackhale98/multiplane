"""Parts that move change the field that pulls on them.

The mesh goes along with the parts: the air between them is stretched and squeezed, with its small triangles held stiffest. The
field is solved on that shape, and its forces are what the field does when a node moves, so they fit the movement exactly.
Pull and stiffness are then brought into balance. A pull that grows faster than the part pushes back has no balance: the gap
snaps shut. Where that begins is found by setting how far the parts have moved and asking which pull would hold them there.
"""
import math, time
import numpy as np
from ngsolve import *
import engine
from engine import EngineError, MM

LEAST = .12      # how thin a triangle of air may be squeezed, as a share of what it was, before the gap counts as closed
SPOTS = IntegrationRule([(1 / 3, 1 / 3), (0, 0), (1, 0), (0, 1), (.5, 0), (0, .5), (.5, .5)], [1 / 7] * 7)


def wanted(r):
    """Does the field follow the movement in this job? Only where it can: not in a beam's section or a plate."""
    return bool(r.job["physics"].get("follow")) and bool(r.on["structure"]) and not r.beam and not r.plate and (bool(r.mag or r.est) and not getattr(r.mag, "hard", False) or washed(r))


def washed(r):
    """Is there a flow beside a part, which can go another way once the part has moved? Over time it only follows when the two are stepped together (swim)."""
    return (not r.clock or r.swims) and beside(r)


def beside(r):
    import yielding; return bool(r.on["flow"]) and not getattr(r.mag, "hard", False) and not r.job.get("contacts") and not yielding.wanted(r) and any(len(q) == 2 and len(q & set(r.planar)) == 1 and q & set(r.solids) for q in map(r.edge_sides, r.seg))


class Closed(Exception): pass


class Stream:
    """A steady flow, and the heat it carries, that goes round the parts where they are by now."""
    def __init__(self, r): self.r = r
    def reshape(self): self.r.__dict__.pop("_vr", None)
    def solve(self):
        try: self.r.reflow()
        except FloatingPointError: raise Closed(0)
    def load(self, V): return self.r.fluid_load()


class Shape:
    """The mesh as it lies with the parts moved. Inside a `with` everything that is worked out feels the moved shape."""
    def __init__(self, r):
        self.r = r; mesh = self.mesh = r.mesh; sp = mesh._space or {}; W = self.W = VectorH1(mesh, order=2); self.g = GridFunction(W); self.speed = GridFunction(W); self.depth = 0; self.h = W.ndof // 2; self.nv = nv = mesh.nv; dofs = lambda q, s=W: np.array(list(s.GetDofs(q)), bool)
        air = [d for d in r.dom if d not in r.solids] + ["~air"]; self.air = mesh.Materials("|".join(air)); self.solid = dofs(r.mats(r.solids)); C = self.C = VectorH1(mesh, order=1); u, v = C.TnT(); self.v = v; B = lambda ids: mesh.Boundaries("|".join(ids))
        still = np.zeros((2, nv), bool); corner = lambda q: dofs(q)[:nv]; still[:, corner(mesh.Materials("~far"))] = True; es = r.job.get("electrostatics") or {}; thin = [e for q in [*es.get("electrodes", []), *es.get("films", [])] for e in q.get("edges", []) if e in r.seg]
        if thin: still[:, corner(B(thin))] = True      # metal foil that lies on no part stays where it was drawn
        self.slides = []; self.size = 1 / specialcf.mesh_size
        for i, L in enumerate(sp.get("lines", [])):      # along a mirror line the air may slide, but not cross it
            ids = [e for e, l in r.seg.items() if all(abs(L["d"][0] * (p[1] - L["p"][1]) - L["d"][1] * (p[0] - L["p"][0])) < 1e-6 * sp["R1"] for s in l for p in s["pts"])] + [s["id"] for s in sp["segs"] if s["id"] in (f"~along{i}", f"~cut{i}")]
            if not ids: continue
            on = corner(B(list(dict.fromkeys(ids)))); n = np.array([-L["d"][1], L["d"][0]])
            if abs(n[1]) < 1e-9: still[0, on] = True
            elif abs(n[0]) < 1e-9: still[1, on] = True
            else: self.slides.append((B(list(dict.fromkeys(ids))), n))
        self.guided = np.zeros((2, nv), bool); self.span = float(max(np.ptp([p.point[k] for p in self.mesh.vertices]) for k in (0, 1)))
        if washed(r):      # the rim of the fluid stays where it is; along a straight one the mesh may slide, but where one edge ends and the next begins stays put
            inside = {q["id"] for q in sp.get("segs", [])}
            for e in r.seg:
                if e not in inside and len(r.edge_sides(e)) == 1 and r.edge_sides(e) & set(r.fluids):
                    on = corner(B([e])); n = r.straight(e); ends = {}
                    for s in r.seg[e]:
                        for p in (s["pts"][0], s["pts"][-1]): k = tuple(round(q, 6) for q in p); ends[k] = ends.get(k, 0) + 1
                    if n is None: still[:, on] = True; continue
                    if abs(n[1]) < 1e-9: still[0, on] = True
                    elif abs(n[0]) < 1e-9: still[1, on] = True
                    else: self.slides.append((B([e]), n))
                    for p, k in ends.items(): still[:, r.vertex(p)] |= k == 1
            for v, k in r.guides(): self.guided[k, v] = True
        own = self.solid[:nv]; free = ~still & ~own & corner(self.air); self.free = BitArray(C.ndof); self.free.Clear()
        for i in np.flatnonzero(free.ravel()): self.free.Set(int(i))
        self.loose = np.flatnonzero(free.ravel()); self.rules = []; self.gone = 0.0; self.ends = None; self.D = Id(2) + Grad(self.g); self.at = None; self.least = 1.0

    def __enter__(self):
        if not self.depth: self.mesh.SetDeformation(self.g)
        self.depth += 1; return self
    def __exit__(self, *a):
        self.depth -= 1
        if not self.depth: self.mesh.UnsetDeformation()

    def match(self, V):
        """Which of our unknowns are those of the structure."""
        if self.at is None or self.at[0] is not V: a = np.array(list(V.GetDofs(self.r.mats(self.r.solids))), bool); assert a.sum() == self.solid.sum(); self.at = (V, a)
        return self.at[1]

    def guide(self, f): f[:self.nv][self.guided[0]] = 0; f[self.h:self.h + self.nv][self.guided[1]] = 0      # where a part slides along a wall, the wall stays straight

    def follower(self):
        """How the air follows a movement of the parts from the shape the mesh has now: a linear rule."""
        C, v = self.C, self.v; u = C.TrialFunction(); w = self.W.TrialFunction(); q = lambda u: self.size * (InnerProduct(Grad(u), Grad(v)) + InnerProduct(Grad(u), Grad(v).trans)) * dx(definedon=self.air)
        A = BilinearForm(C, symmetric=True); A += q(u); M = BilinearForm(trialspace=self.W, testspace=C); M += q(w)
        for B, n in self.slides: A += 1e6 * self.size * self.size * (u * CF(tuple(n))) * (v * CF(tuple(n))) * ds(definedon=B)
        A.Assemble(); M.Assemble(); return A.mat, A.mat.Inverse(self.free, inverse="sparsecholesky"), M.mat

    def carry(self, f, rule):
        A, inv, M = rule; x = M.CreateRowVector(); x.FV().NumPy()[:] = f; b = (M * x).Evaluate(); z = (inv * b).Evaluate(); res = b.CreateVector(); res.data = b - A * z; q = res.FV().NumPy()[self.loose]
        if len(q) and np.abs(q).max() > 1e-6 * max(np.abs(b.FV().NumPy()).max(), 1e-300): raise EngineError("internal", "The mesh could not follow the moving parts.")
        o = f.copy(); z = z.FV().NumPy(); nv, h = self.nv, self.h; o[:nv] -= z[:nv]; o[h:h + nv] -= z[nv:]; return o

    def lay(self, V, d):
        """Put the parts where d says. Returns how much the most squeezed bit of air has left."""
        f = np.zeros(self.W.ndof); f[self.solid] = d[self.match(V)]; self.guide(f); g = self.g.vec.FV().NumPy(); t = time.time(); size = float(np.abs(f).max(initial=0))
        if not self.rules: self.rules = [self.follower()]
        g[:] = sum(self.carry(f / len(self.rules), q) for q in self.rules); self.least = self.left()
        if self.least < .35 and (len(self.rules) == 1 or size > (1.2 if self.least > .24 else 1.02) * self.gone):      # a long way: in steps, each from the shape reached so far. The rules found on the way serve until the parts move a good bit further
            tot = np.zeros_like(f); rules = []
            for i in range(4):
                g[:] = tot
                with self: rules.append(self.follower())
                tot = tot + self.carry(f / 4, rules[-1])
            g[:] = tot; self.least = self.left()
            if self.least > LEAST: self.rules, self.gone = rules, size
        self.r.tick("mesh follows", t); return self.least

    def whole(self):
        """How much of what fills a bit of a part now was there before it was stretched, so that its weight stays the same."""
        J = Det(Id(2) - Grad(self.g)) * ((x - self.g[0]) / x if self.r.axi else 1); return self.mesh.MaterialCF({d: J for d in self.r.solids}, default=1)

    def glide(self, V, d, near=1e-7):
        """The same for a movement that goes on and on, such as a flag that flutters. Where the mesh lies then depends on where the parts are and not on how they got there,
        and no triangle can turn inside out: the air stands up against it more and more, like rubber that is squeezed. For small movements it is the rule above."""
        t = time.time(); g = self.g.vec.FV().NumPy(); nv, h, W, C = self.nv, self.h, self.W, self.C; lost = lambda F: Inv(F).trans; F = Id(2) + Grad(self.g)
        if not hasattr(self, "stand"):
            w, z = W.TnT(); G = Id(2) + Grad(w); q = self.stand = BilinearForm(W, nonassemble=True); q += (self.size * InnerProduct(G - lost(G), Grad(z))).Compile() * dx(definedon=self.air); self.push = self.g.vec.CreateVector(); self.lean = None
            for B, n in self.slides: q += 1e6 * self.size * self.size * (w * CF(tuple(n))) * (z * CF(tuple(n))) * ds(definedon=B)
        def rule():      # how the mesh answers to a small movement from where it is now
            u, w, v = C.TrialFunction(), W.TrialFunction(), C.TestFunction(); q = lambda u: (self.size * InnerProduct(Grad(u) + lost(F) * Grad(u).trans * lost(F), Grad(v))).Compile() * dx(definedon=self.air); A = BilinearForm(C); A += q(u); M = BilinearForm(trialspace=W, testspace=C); M += q(w)
            for B, n in self.slides: A += 1e6 * self.size * self.size * (u * CF(tuple(n))) * (v * CF(tuple(n))) * ds(definedon=B)
            A.Assemble(); M.Assemble(); self.lean = A.mat, A.mat.Inverse(self.free, inverse="sparsecholesky"), M.mat; self.short = A.mat.CreateColVector()
        f = np.zeros(W.ndof); f[self.solid] = d[self.match(V)]; self.guide(f); goal = f[self.solid]; b = self.push.FV().NumPy(); share = 1.0; lean = self.lean is None
        while True:
            if lean: rule(); lean = False
            was, gone = g.copy(), np.zeros_like(g); gone[self.solid] = goal - g[self.solid]; last = None; ok = not gone.any(); step = self.carry(gone, self.lean) if not ok else gone
            while not ok:      # everything goes along on a straight line first, as far as no triangle gives way
                g[:] = was + share * step
                if share == 1 and np.abs(step).max() < 1e-4 * self.span: break      # next to nothing
                if self.left() > .3 * min(self.least, 1): break
                share /= 2
                if share < .01: g[:] = was; raise Closed(0)
            for it in range(12):
                self.stand.Apply(self.g.vec, self.push); r = np.r_[b[:nv], b[h:h + nv]]; q = self.short; q.FV().NumPy()[:] = r; z = (self.lean[1] * q).Evaluate().FV().NumPy(); e = float(np.abs(z).max(initial=0))
                if not math.isfinite(e) or e > self.span: g[:] = was; raise Closed(0)
                g[:nv] -= z[:nv]; g[h:h + nv] -= z[nv:]
                if e < near * self.span: break
                if last and e > .3 * last: rule(); e = None
                last = e
            else: g[:] = was; raise Closed(0)
            self.least = self.left()
            if ok or share == 1: break
            lean = True; share = min(1.0, 2 * share)      # a long way: the next part of it from here
        self.r.tick("mesh follows", t); return g

    def left(self, regions=None):
        q = np.array(Det(self.D)(self.mesh.MapToAllElements(SPOTS, VOL))).reshape(-1, len(SPOTS)).min(1); air = np.array([e.mat not in self.r.solids and e.mat != "~far" for e in self.mesh.Elements(VOL)]) if not hasattr(self, "inair") else self.inair; self.inair = air; return float(q[air].min()) if air.any() else 1.0

    def closed(self):
        """How much of a narrow gap the movement takes up, at the place where that is most: the share, where, and how wide it was drawn."""
        if self.ends is None:      # the two sides of every narrow gap, a little way inside it
            keep = []
            for a, b in (self.mesh._space or {}).get("pairs", []):
                try: [self.mesh(*map(float, (p + s * .01 * (b - a)) * MM)) for p, s in ((a, 1), (b, -1))]; keep.append((a, b))
                except Exception: pass
            P = np.array(keep, float).reshape(-1, 2, 2); D = P[:, 1] - P[:, 0]; self.ends = P, D, np.hypot(*D.T), [self.mesh(*((q + s * .01 * D).T * MM)) for q, s in ((P[:, 0], 1), (P[:, 1], -1))] if keep else None
        P, D, w, at = self.ends
        if at is None: return 0.0, None, None
        u, v = (np.asarray(self.g(q)).reshape(-1, 2) / MM for q in at); k = 1 - np.hypot(*(D + (v - u) / .98).T) / w; i = int(np.argmax(k))
        if k[i] <= 1e-6: i = int(np.argmin(w))      # parts that move away from each other: the narrowest gap
        return float(k[i]), P[i].mean(0).tolist(), float(w[i])


class Keep:
    """Equations of a structure that stay the same for many answers. The compiled solver holds one set at a time, and the field needs it."""
    def __init__(self, S, free): self.idx, self.xy, self.S, self.on, self.worst, self.slow, self.inv = S.idx, S.xy, S, BitArray([bool(q) for q in free]), 0.0, False, None
    def solve(self, mat, rhs, step=True):
        self.mat = mat
        if self.S.fold: self.inv = None; return self.S.solve(mat, rhs, step)
        self.inv = mat.Inverse(self.on, inverse="sparsecholesky"); self.b, self.t = mat.CreateColVector(), mat.CreateColVector(); return self.again(rhs)
    def again(self, rhs, step=False):
        if self.S.fold: return self.S.again(rhs, step) if engine.DirectSolver.last is self.S or hasattr(self.S, "redo") else self.S.solve(self.mat, rhs, step)
        b = self.b.FV().NumPy(); b[:] = 0; b[self.idx] = rhs[self.idx]; top = np.abs(b).max(initial=0); z = (self.inv * self.b).Evaluate()
        for _ in range(4):
            self.t.data = self.b - self.mat * z; q = np.abs(self.t.FV().NumPy()[self.idx]).max(initial=0)
            if q <= 1e-11 * top: break
            z.data += self.inv * self.t
        else:
            if q > 1e-6 * top: return self.S.solve(self.mat, rhs)
        self.worst = max(self.worst, q / max(top, 1e-300)); return z.FV().NumPy()[self.idx].copy()


class Full(Exception): pass


class Mix:
    """Speeds up repeated rounds x -> g(x) by looking at how the last few went (Anderson)."""
    def __init__(self, m=6): self.X, self.F, self.m = [], [], m
    def next(self, x, g):
        f = g - x; self.X.append(x.copy()); self.F.append(f.copy()); self.X, self.F = self.X[-self.m:], self.F[-self.m:]
        if len(self.X) < 2: return g.copy()
        dF = np.array([b - a for a, b in zip(self.F, self.F[1:])]).T; dX = np.array([b - a for a, b in zip(self.X, self.X[1:])]).T; k = np.linalg.lstsq(dF, f, rcond=1e-10)[0]; return g - (dX + dF) @ k


class Coupling:
    """One structure and the fields that pull on it."""
    def __init__(self, r, S, a, V, gf, base, settle, big, free, grips, held):
        self.r, self.S, self.a, self.V, self.gf, self.base, self.settle_, self.big, self.free, self.grips, self.held = r, S, a, V, gf, base, settle, big, free, grips, held; self.vec = gf.vec.FV().NumPy(); self.h = V.ndof // 2; self.shape = r.shape; self.tol = 1e-6; self.rounds = 0; self.res = gf.vec.CreateVector(); self.K = Keep(S, free); self.ready = False; self.amps = None; self.first = None; self.near = 1e-4
        self.fields = [q for q in (r.mag, r.est) if q]; self.stream = r.stream
        if self.stream: self.fields.append(self.stream); self.tol = 1e-5
        self.share = 1.0; self.why = None      # how much of the push of the flow is on, and what stopped the structure

    def far(self, d): nv = self.r.mesh.nv; h = self.h; return float(np.hypot(d[:nv], d[h:h + nv]).max(initial=0))

    # ---- the field
    def pull(self, d, least=LEAST):
        """The forces of the field with the parts at d."""
        r = self.r; k = self.shape.lay(self.V, d)
        if not k > least: raise Closed(k)
        self.rounds += 1; f = np.zeros(self.V.ndof); r.near = self.near
        try:
            with self.shape:
                for q in self.fields: q.reshape(); q.solve(); f += q.load(self.V) * (self.share if q is self.stream else 1.0)
        finally: del r.near
        return f

    # ---- the structure
    def answer(self, f):
        """Where these forces bring the parts."""
        r = self.r
        if self.big:
            try: self.settle_(f, 1.0); return self.vec.copy()
            except EngineError as e:
                if self.stream and e.code == "buckled": self.why = e; raise Closed(0)      # the push of the flow round the shape as drawn can be far more than what the parts end up with
                raise
        t = time.time(); vec = self.vec; q = self.res.FV().NumPy(); vec[~self.free] = self.held()[~self.free]      # small movements: one set of equations for all rounds
        if not self.ready: self.a.AssembleLinearization(self.gf.vec); self.grips(self.a.mat, np.zeros(len(vec)))
        self.a.Apply(self.gf.vec, self.res); q -= f; self.grips(None, q, 1.0); vec[self.K.idx] -= self.K.again(q, True) if self.ready else self.K.solve(self.a.mat, q); self.ready = True; r.tick("linear solve", t); return vec.copy()

    def soft(self, f):
        """The change of shape that a small extra force makes."""
        if self.big: out = np.zeros(self.V.ndof); out[self.S.idx] = self.S.again(f) if engine.DirectSolver.last is self.S or hasattr(self.S, "redo") else self.fresh(f); return out
        if not self.ready: self.answer(self.base)
        out = np.zeros(self.V.ndof); out[self.K.idx] = self.K.again(f); return out

    def fresh(self, f): self.a.AssembleLinearization(self.gf.vec); self.grips(self.a.mat, np.zeros(self.V.ndof)); return self.S.solve(self.a.mat, f, False)

    # ---- the balance
    def balance(self, first=None, near=None):
        """The shape in which the parts carry their loads and the pull of the field on that very shape. first: the pull on the parts as drawn."""
        r = self.r; mix = Mix(); x = np.zeros(self.V.ndof) if near is None else near.copy(); fe = first if near is None and first is not None else self.pull(x); was = None; pair = None; size = 0.0
        for it in range(40):
            g = self.answer(self.base + fe); e = self.far(g - x); size = max(self.far(g), 1e-300); gain = e / was if was else None; was = e
            if it and (e <= self.tol * size or gain < .5 and e * gain / (1 - gain) <= .2 * self.tol * size) or self.far(g) < 1e-14: break
            if it > 12 and gain > .95 and e > .05 * size: raise Closed(0)
            x2 = mix.next(x, g); fe2 = self.pull(x2); pair = (x, fe, x2, fe2); x, fe = x2, fe2; r.log(f"pull and stiffness, round {it + 1}: change {e / size:.1e}")
        else: raise Closed(0)
        self.vec[:] = g; self.fe = fe; self.x = x; return self.base + fe

    def eased(self, back=True):
        """The share of the stiffness that the pull takes away: how much faster the pull grows than the part pushes back."""
        x, fe = self.vec.copy(), self.fe; v = self.soft(fe); top = float(v @ fe); size = self.far(v)
        if not top > 0 or not size > 0: return 0.0
        self.shape.lay(self.V, v); k = 1 - self.shape.least; s = min(1.0, .004 / max(k, 1e-12)); wide = self.pull(x - s * v); lam = float(v @ (fe - wide)) / (s * top); back and self.pull(x); return lam      # a look back at a slightly wider gap, and the field as it was again

    # ---- the limit
    def limit(self, lam=None):
        """How much stronger the pull could get before the gap snaps shut. Moves the parts along step by step and asks which pull holds them there. lam: the share of the stiffness that it takes at the balance, if there is one."""
        m = self.r.mag; I = [q.get("I") for q in m.coils] if m else []; self.amps = I if m and not self.r.est and m.curves and not m.ac and not m.clock and not m.magnets and not any(m.outside) and any(I) and None not in I else None      # how the pull grows with the current isn't known beforehand then
        self.near = 3e-4; self.law = 1.0; self.fed = 1.0
        try: return dict(self.search(lam), square=evenly(self.r) or bool(self.amps))
        finally:
            self.near = 1e-4
            if self.amps: m.feed(self.amps); m.A.vec.data *= self.fed ** (-.5 * self.law); self.amps = None

    def search(self, lam=None):
        r = self.r; n = self.V.ndof; now = self.vec.copy(); zero = np.zeros(n); d0 = self.answer(self.base) if np.abs(self.base).any() or np.abs(self.vec[~self.free]).any() else zero; f0 = self.first if self.first is not None and not d0.any() else self.pull(d0); u = self.soft(f0); c = f0; work = float(c @ u)
        if not work > 0: return dict(factor=math.inf)
        self.shape.lay(self.V, u); k = 1 - self.shape.least; t1 = .15 / k if k > 0 else 1.0; pts = [] if self.amps else [(0.0, math.sqrt(1 / work))]; seen = {}; d = d0 + t1 * u; mu = t1; level = t1 * work; top = None; shut = False; best = None
        if lam is not None and float(c @ (now - d0)) > 0:      # the balance is a first point. Between two flat plates the pull runs away from it at a third of the gap: a good place to look next
            here = float(c @ (now - d0)); pts.append((here, math.sqrt(1 / here))); seen[here] = (now, 1.0); best = (1.0, here, now); self.shape.lay(self.V, now - d0); k = max(1 - self.shape.least, 1e-9); q = lam / (2 + lam) if lam > 0 else 0.0
            far = max(1.2, min(.45 / k, 1 / (3 * q) if q > 1e-6 else 1e99)); level = far * here; d = d0 + far * (now - d0); x = min(far * q, .5); mu = far * ((1 - x) / (1 - q)) ** 2
        for turn in range(14):
            r.log(f"looking for the limit, step {turn + 1}")
            try: d, mu, f = self.hold(d0, c, level, d, mu)
            except Full: return dict(factor=math.inf)      # the steel is full: no current makes it pull hard enough
            except Closed:
                shut = True; high = pts[-1][0] if pts else 0.0
                if level < 1.03 * high or turn > 9: break
                level = .5 * (level + high); d = d0 + (d - d0) * level / max(float(c @ (d - d0)), 1e-300); continue
            pts.append((level, math.sqrt(max(mu, 0) / level))); pts.sort(); seen[level] = (d.copy(), mu)
            if best is None or mu > best[0]: best = (mu, level, d.copy())
            X = np.array([q[0] for q in pts]); Y = np.array([q[1] for q in pts]); s = X[-1]; near = np.argsort(np.abs(X - best[1]))[:5]; P = np.polyfit(X[near] / s, Y[near], len(near) - 1); z = np.linspace(0, 2.5, 5001); m = z * np.polyval(P, z) ** 2 * np.sign(np.polyval(P, z)); j = int(np.argmax(np.where(np.minimum.accumulate(np.r_[1, np.diff(m) > 0]) > 0, m, -np.inf)))      # the first hill
            goal = z[j] * s; peak = float(m[j] * s) if j < len(z) - 1 else math.inf; top = peak
            if j < len(z) - 1 and abs(peak - best[0]) < 3e-4 * best[0] and len(pts) > 2: best = (max(peak, best[0]), goal, d0 + (best[2] - d0) * goal / best[1]); break      # the top of the curve through these points
            if not shut and goal > 1.7 * s or not math.isfinite(peak): goal = 1.7 * s
            if shut and goal > s: goal = min(goal, .5 * (s + level) if level > s else s)
            if mu > 1e4 and not math.isfinite(peak): return dict(factor=math.inf)
            if any(abs(goal - q) < 1e-3 * s for q in X): break
            d = d0 + (d - d0) * goal / level; mu = goal * float(np.interp(goal, X, Y)) ** 2; level = goal
        if best is None: return dict(factor=math.inf)
        k = self.shape; k.lay(self.V, best[2]); a, at, w = k.closed(); touch = bool(shut and best[1] >= .97 * max(seen))      # touch: the parts meet before the pull runs away from them
        if touch and a < .3: return dict(factor=math.inf)      # nothing closes: they push each other away, or slide past
        return dict(touch=touch, factor=float(max(best[0], 0)), move=self.far(best[2] - d0), closed=a, at=at, d=best[2], d0=d0)

    def hold(self, d0, c, level, d, mu):
        """Shape and pull for a set movement. mu: how many times the pull, or where steel saturates in the field of a coil, how many times the square of its current."""
        mix = Mix(); x = d; was = None; gain = 1.0; law = self.law; old = None
        for it in range(40):
            if self.amps: m = self.r.mag; m.feed([q * math.sqrt(mu) for q in self.amps]); m.A.vec.data *= (mu / self.fed) ** (.5 * law); self.fed = mu      # the field to start from grows along
            f = self.pull(x)
            if self.big:
                self.vec[:] = x; g = self.answer(self.base + mu * f); w = self.soft(f); more = (level - float(c @ (g - d0))) / float(c @ w)
                if not abs(more) < 1e3 * max(abs(mu), 1e-30): raise Closed(0)
                mu += more; g = g + more * w
            else: w = self.soft(f); more = level / float(c @ w); g = d0 + more * w
            e = self.far(g - x); size = self.far(g - d0); gain = e / was if was else 1.0; was = e
            if self.amps:      # more: how much is missing. The pull grows as some power of the current, seen from the last two
                if not more > 0: raise Closed(0)
                a, b = math.log(mu), -math.log(more)
                if old and abs(a - old[0]) > 1e-9: law = min(1.5, max(.03, (b - old[1]) / (a - old[0])))
                old = a, b; self.law = law; mu *= math.exp(min(1.5, max(-1.5, -b / law)))
                if mu > 1e4: raise Full()
                if abs(more - 1) > 3e-4 * max(law, .1): x = mix.next(x, g); was = None; continue
            elif not self.big: mu = more
            if e < 1e-4 * size or gain < .5 and e * gain / (1 - gain) < 3e-5 * size: return g, mu, f
            x = mix.next(x, g)
        raise Closed(0)


def evenly(r):
    """Does the pull grow as the square of the voltages and currents? Not with magnets, charges or a field from outside, and not in steel that saturates."""
    m, e = r.mag, r.est; return not (m and (m.magnets or m.curves or any(isinstance(q, list) or q for q in m.outside)) or e and (e.job.get("charges") or e.job.get("films") or any(isinstance(q, list) or q for q in e.outside) or any(t.get("Q") for t in e.tabs)))


def amount(r, q):
    """The limit in the numbers people set: how many times the voltages and currents if nothing else pulls, and the voltage or current itself if there is just one."""
    f = q["factor"]; m, e = r.mag, r.est; pure = q.get("square"); o = dict(times=math.sqrt(f) if pure and math.isfinite(f) else f, of=" and ".join(k for k, on in (("voltages", e), ("currents", m)) if on) if pure else "pull")
    if pure and math.isfinite(f):
        U = volts(r); num = lambda v: isinstance(v, (int, float)); I = {round(abs(c["amps"]), 12) for c in m.coils if num(c.get("amps")) and c["amps"]} if m and not e and not getattr(r, "clock", None) and all(c.get("U") is None and num(c.get("amps", 0)) for c in m.coils) else ()      # amps: as people set it, which is the rms value of an alternating one
        if U: o["U"] = U * o["times"]
        elif len(I) == 1: o["I"] = I.pop() * o["times"]
    return o


def volts(r):
    """The one voltage that pulls the parts, if there is just one."""
    e = r.est; num = lambda v: isinstance(v, (int, float))
    if not e or r.mag or getattr(r, "clock", None) or not evenly(r): return None
    if not all(num(t.get("U")) or num(t.get("Q")) and not t["Q"] for t in e.tabs): return None
    u = {round(abs(t["U"]), 12) for t in e.tabs if num(t.get("U")) and t["U"]}; return u.pop() if len(u) == 1 else None


def snapped(q, r, when=""):
    """What to say when nothing holds the parts."""
    both = [n for n, k in (("magnetic", r.mag), ("electric", r.est)) if k]; share = q["factor"]
    if not math.isfinite(share): return EngineError("snap", f"The gap closes completely{when}: other loads push the parts onto each other. Contact isn't worked out.", at=q.get("at"))
    a = amount(r, q); f = a["times"]; said = f"{a['U']:.4g} V" if "U" in a else f"{a['I']:.4g} A" if "I" in a else f"{100 * f:.3g}% of {'this pull' if a['of'] == 'pull' else 'these ' + a['of']}"
    why = "The parts are pulled so close that they touch, and contact isn't worked out." if q.get("touch") else "The pull grows faster than the part can push back, and nothing holds it."; return EngineError("snap", f"The gap {'closes' if q.get('touch') else 'snaps shut'}{when}. {why} {'It was still open at' if q.get('touch') else 'It stays open up to'} {said}.", at=q.get("at"), factor=f)


class Snap(Exception):
    def __init__(self, q): super().__init__("snap"); self.q = q


def rest(c, first=None, near=None):
    """The balance, also when it lies so close to the limit that plain rounds don't get there. Returns (forces, the limit if it had to be found)."""
    try: return c.balance(first, near), None
    except Closed: pass
    if c.stream: return ramped(c), None
    c.vec[:] = 0; q = c.limit(); f = q["factor"]
    if not (math.isfinite(f) and f > 1): raise Snap(q)
    c.vec[:] = near = q["d0"] + (q["d"] - q["d0"]) * (1 - math.sqrt(max(0.0, 1 - 1 / f)))
    try: return c.balance(near=near), q
    except Closed: raise Snap({**q, "factor": 1.0})


def ramped(c):
    """The balance with a flow that bends a part a long way: its push is turned up a little at a time."""
    c.vec[:] = 0; near, at, step = np.zeros(c.V.ndof), 0.0, .25
    while at < 1:
        c.share = min(1.0, at + step); c.r.log(f"flow and parts at {100 * c.share:.0f}% of the push")
        try: f = c.balance(near=near); at = c.share; near = c.vec.copy(); step *= 1.5
        except Closed:
            c.vec[:] = near; step *= .4
            if step < .02 and not at and c.why: raise c.why      # it isn't the flow, then
            if step < .02: raise EngineError("washed", f"The flow bends the parts so far that no steady shape was found beyond {100 * at:.0f}% of its push. A channel may close, or the parts may start to flutter. Stiffer parts or a slower flow will settle. To see the flow round the shape as drawn, switch off \"The flow follows the parts\".")
    return f


def small(c, first):
    """Do the parts move so little that the flow stays as it is? Then nothing has to be solved again. Half a percent off the narrowest bit of a channel changes the flow through it by about one percent."""
    if len(c.fields) > 1 or not c.stream: return False
    try: g = c.answer(c.base + first)
    except Closed: return False
    c.shape.lay(c.V, g); q = np.array(Norm(Sym(Grad(c.shape.g)))(c.shape.mesh.MapToAllElements(SPOTS, VOL))).reshape(-1, len(SPOTS)).max(1); return bool(q[c.shape.inair].max(initial=0) < .003)


def slower(r, Z):
    """How the pull changes with each of these movements, as forces along each of them: what it takes from the stiffness of a vibration."""
    c = r.pair; x = c.vec.copy(); F = []; c.fields = [q for q in c.fields if q is not c.stream]      # a flow answers to a vibration in ways of its own, which aren't followed
    for z in Z.T: c.shape.lay(c.V, z); s = .002 / max(1 - c.shape.least, 1e-300); F.append((c.pull(x + s * z) - c.pull(x - s * z)) / 2 / s)
    c.pull(c.x); G = Z.T @ np.array(F).T; return (G + G.T) / 2


def settle(r, S, a, V, gf, base, first, settle_, big, free, grips, held):
    """The steady case: called by the structure in place of a single solve. Returns the forces that balance."""
    c = r.pair = Coupling(r, S, a, V, gf, base, settle_, big, free, grips, held); info = r.meta["follow"] = {}; c.first = first; find = bool(r.job.get("snap"))
    if small(c, first): r.shape = r.pair = r.stream = None; r.meta["follow"] = dict(flow="still"); vec = c.vec.copy(); c.vec[:] = 0; settle_(base + first); return base + first
    c.vec[:] = 0; c.ready = False
    try: fv, q = rest(c, first)
    except Snap as e: raise snapped(e.q, r)
    vec = c.vec.copy()
    if c.stream:
        try: alone = c.far(c.answer(base + first)) / MM
        except Closed: alone = None      # the flow round the shape as drawn would crush the parts
        info["flow"] = dict(rounds=c.rounds, alone=alone, now=c.far(vec) / MM, squeeze=1 - r.shape.least); c.vec[:] = vec; r.flowed = True
        if len(c.fields) == 1: return fv
        c.fields = [q_ for q_ in c.fields if q_ is not c.stream]; c.base = base + c.stream.load(V); c.first = None; c.fe = c.pull(c.x)      # how the pull of a field goes on is judged with the flow as it is now
    info["eased"] = lam = c.eased(not find); c.vec[:] = vec
    if find: q = q or c.limit(lam); info["snap"] = {k: v for k, v in q.items() if k not in ("d", "d0", "square")}; info["snap"].update(amount(r, q)); c.vec[:] = vec; c.pull(c.x)
    k, at, w = r.shape.closed(); info.update(closed=k, at=at, gap=w, rounds=c.rounds); return fv


# ------------------------------------------------------------------ over time
def start(r):
    q = r.solid; r.shape = Shape(r); r.pair = Coupling(r, q["S"], q["a"], q["V"], q["gf"], None, q["settle"], q["big"], q["free"], q["grips"], q["held"]); r.meta["follow"] = {}; return r.pair


def when(r, share, t0, t1):
    """The moment between two at which the sources have grown to this share of the pull they make at the second."""
    c = r.clock; now = c.now; f = r.est; m = r.mag; val = lambda a: c.value(a or 0) if not isinstance(a, list) or not any(engine.uses(a, k) for k in ("x", "y", "r", "z", "T")) else 0.0
    def size(t): c.set(t); return sum(v * v for v in ([val(q.get("U") if q.get("U") is not None else q.get("Q")) for q in f.tabs] + [val(q) for q in f.outside] if f else []) + ([val(q["amps"]) for q in m.coils if q.get("U") is None] if m else []))
    top = size(t1); a, b = t0, t1
    if top > 0 and size(t0) < share * top:
        for _ in range(40): k = (a + b) / 2; a, b = (k, b) if size(k) < share * top else (a, k)
    c.set(now); return b


def slowly(r, times, ready):
    """Loads that change slowly: the balance at every kept moment in turn, up to the one where the gap snaps shut."""
    c = start(r); q = r.solid; X, D, F, K = [], [], [], []; info = r.meta["follow"]; near = None; c.tol = 1e-5
    for i, t in enumerate(times):
        ready(i); c.base = q["loads"](True, False); c.ready = c.ready and not q["warmE"]; r.log(f"pull and stiffness at {i + 1} of {len(times)}")
        try: fv, _ = rest(c, near=near)
        except Snap as e:
            if i < 2: raise snapped(e.q, r)
            share = min(1.0, e.q["factor"]); info["shut"] = dict(t=float(when(r, share, times[i - 1], t)), touch=bool(e.q.get("touch"))); break
        X.append(c.x.copy()); D.append(c.vec.copy()); F.append(fv.copy()); K.append(r.shape.closed()); near = D[-1] if i < 1 else D[-1] + (D[-1] - D[-2]) * min(1.0, (times[min(i + 1, len(times) - 1)] - t) / max(t - times[i - 1], 1e-300)) * .9
        r.shape.lay(c.V, near)
        if r.shape.least < .3: near = D[-1]
    record(r, K, c); return X, D, F


def record(r, K, c):
    j = int(np.argmax([k[0] for k in K])); r.meta["follow"].update(closed=K[j][0], at=K[j][1], gap=K[j][2], course=[k[0] for k in K], rounds=c.rounds)
