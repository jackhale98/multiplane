"""Electrostatics: electrodes, charge and insulators, and the open space around them.

The unknown is the potential V, with E = -grad V and D = eps E, so that div D is the charge per volume. The air around the part
and the ring that stands for the rest of space are those of magnetics.py.

Metal is all at one voltage. So the field is a sum of a few shapes: one per piece of metal, standing at 1 V while the others are at
0 V, and one per source of charge. They are worked out once. What is left is a small table: how much charge each piece takes up per
volt on each other piece. Voltages that are set and charges that are set (nothing, for metal that isn't wired up) then follow from
a handful of equations, and so do capacitances. "Infinitely far away" is one more piece. In a round part it is at 0 V, as the
charge on a part can end its field out there. In a flat part, seen as a slice of something endless, no field can get that far: what is
far away takes whatever voltage makes all the charge add up to nothing.

Alternating voltages are averaged over a swing. A value is then E(t) = cos E0 - sin E1 + E2 / sqrt 2, the last part being what
stands still. An insulator that turns part of every swing into heat has a complex permittivity, eps (1 - i tan d).
"""
import math, json
import numpy as np
from ngsolve import *
import engine
from engine import EngineError, MM, ev, uses
from magnetics import AIR, CORNER, FAR, places

EPS0 = 8.8541878188e-12; ORDER = 3; ROOT = math.sqrt(2)
AIRHOLDS = 3e6      # V/m, what plain air stands
PASCHEN = 327.0     # V, the lowest voltage that can break down air at normal pressure, however small the gap


class Static:
    def __init__(self, run):
        r = self.r = run; mesh = r.mesh; j = self.job = r.job.get("electrostatics") or {}; self.space = mesh._space; self.clock = r.clock; mat = lambda d: r.dom[d]["mat"]
        self.f = j.get("f"); self.om = 2 * math.pi * float(self.f or 0); self.swings = self.f is not None
        if self.swings and not self.om > 0: raise EngineError("frequency", "The frequency has to be more than zero.")
        self.tabs = [{**t, "regions": [d for d in t.get("regions", []) if d in r.dom], "edges": [e for e in t.get("edges", []) if e in r.seg]} for t in j.get("electrodes", [])]; self.tabs = [t for t in self.tabs if t["regions"] or t["edges"]]
        self.fed = {d for t in self.tabs for d in t["regions"]}; self.metal = [d for d in r.dom if d in self.fed or mat(d).get("sigma") not in (None, 0)]; self.holds = [d for d in r.dom if d not in self.metal]
        self.live = [d for g in r.bodies(r.conductors) if r.touching(g, "voltage", "current") for d in g] if r.on["electric"] else []      # metal that carries a current: its voltage comes from there
        self.near = mesh.Materials("|".join([*r.dom, AIR])); self.far = mesh.Materials(FAR); self.outside = [q or 0.0 for q in j.get("outside", (0, 0))]
        self.lossy = [d for d in self.holds if mat(d).get("tand") not in (None, 0)] if self.swings else []
        self.still = self.swings and (any(self.steady(t) for t in self.tabs) or bool(j.get("charges")) or bool(j.get("films")))      # something that doesn't swing
        self.m = 1 if not self.swings else 3 if self.still else 2; self.q = .5 if self.swings else 1.0; self.warm = None; self.tref = float(r.job.get("Tref", 20)); self.slack = 1e-3 if not r.clock else max(5e-4, min(5e-3, r.clock.tol)); self._f = {}
        if r.on["heat"]: self.warm = GridFunction(H1(mesh, order=2, **r.part)); self.warm.vec[:] = self.tref

    def steady(self, t): return not self.swings or bool(t.get("steady")) or t.get("U") is None      # a charge that is put on a piece stays there
    def phi(self, th): return np.array([math.cos(th), -math.sin(th), 1 / ROOT])[:self.m] if self.swings else np.ones(1)
    def value(self, a): return self.clock.value(a) if self.clock else float(ev(a, {"pi": math.pi})) if isinstance(a, list) else float(a or 0)
    def heats(self): return self.r.on["heat"] and bool(self.lossy)
    def remembers(self): return False

    # -------------------------------------------------------------- pieces of metal
    def lines(self, way): return [(i, L) for i, L in enumerate(self.space["lines"]) if L.get("eway", "along" if L["way"] != "axis" else "axis") == way]
    def lying(self, L):
        """The drawn edges on a mirror line."""
        tol = 1e-6 * self.space["R1"]; return [e for e, l in self.r.seg.items() if all(abs(L["d"][0] * (p[1] - L["p"][1]) - L["d"][1] * (p[0] - L["p"][0])) < tol for s in l for p in s["pts"])]

    def pieces(self):
        """Metal that touches is one piece, and so is everything on one electrode."""
        r, V, mesh = self.r, self.V, self.r.mesh; geo = {s["id"] for s in self.space["segs"]}; dofs = lambda R: np.array(list(V.GetDofs(R)), bool); E = lambda ids: mesh.Boundaries("|".join(ids)); parts = []
        for d in self.metal: q = dofs(mesh.Materials(d)); parts.append(dict(on=q, metal=q, regions=[d], edges=[], tabs={i for i, t in enumerate(self.tabs) if d in t["regions"]}, live=d in self.live))
        for i, t in enumerate(self.tabs):
            for e in t["edges"]: q = dofs(E([e])); parts.append(dict(on=q, metal=q, regions=[], edges=[e], tabs={i}, live=False))
        zero = self.lines("across")
        for i, L in zero: parts.append(dict(on=dofs(E([*self.lying(L), *(g for g in geo if g in (f"~along{i}", f"~cut{i}"))])), regions=[], edges=[], tabs=set(), live=False, line=L))
        parts.append(dict(on=dofs(E(["~R2"])), regions=[], edges=[], tabs=set(), live=False, far=True)); out = []
        for p in parts:
            touch = [q for q in out if q["tabs"] & p["tabs"] or (q["on"] & p["on"]).any()]
            if len({i for q in [*touch, p] for i in q["tabs"]}) > 1:
                a, b = sorted({i for q in [*touch, p] for i in q["tabs"]})[:2]; raise EngineError("short", "Two electrodes touch each other. Metal that touches is at one voltage: leave a gap, or make them one electrode.", regions=[*self.tabs[a]["regions"], *self.tabs[b]["regions"]], edges=[*self.tabs[a]["edges"], *self.tabs[b]["edges"]])
            for q in touch:
                p = dict(on=p["on"] | q["on"], metal=p.get("metal", False) | q.get("metal", False), regions=q["regions"] + p["regions"], edges=q["edges"] + p["edges"], tabs=q["tabs"] | p["tabs"], live=q["live"] or p["live"], line=q.get("line") or p.get("line"), far=q.get("far") or p.get("far"))
            out = [q for q in out if not any(q is k for k in touch)] + [p]
        nv = mesh.nv
        for p in out:
            t = p["tab"] = self.tabs[min(p["tabs"])] if p["tabs"] else None; own = dict(regions=p["regions"], edges=p["edges"])
            if p["live"] and (t or p.get("line")): raise EngineError("electrode", "This metal carries a current, so its voltage comes from there. Take the electrode away, or take away the voltages and currents on its edges." if t else "Metal that carries a current can't lie on a mirror line with opposite voltages.", **own)
            if p.get("line") and t and not (t.get("U") is not None and not uses(t["U"], "t") and abs(self.value(t["U"])) < 1e-12): raise EngineError("mirror", "This electrode lies on a mirror line with opposite voltages. Such a line is at 0 V, so the electrode can only be at 0 V as well.", **own)
            if p.get("far") and not p.get("line") and p["regions"]: raise EngineError("internal", "Metal reaches the edge of space.")
            p["kind"] = "live" if p["live"] else "zero" if p.get("line") or p.get("far") and r.axi else "volts" if t and t.get("U") is not None else "charge"; p["one"] = np.where(p["on"], 1.0, 0.0); p["one"][nv:] = 0; p["at"] = np.flatnonzero(p["one"])
        held = [p for p in out if p["kind"] != "charge"]; away = next(p for p in out if p.get("far")); self.away = away; self.loose = False
        if not held: away["kind"] = "zero"; self.loose = True      # nothing is at a set voltage: far away is taken as 0 V, and charge that is left over sees its counterpart out there
        self.known = [i for i, p in enumerate(out) if p["kind"] in ("volts", "zero")]; self.free_ = [i for i, p in enumerate(out) if p["kind"] == "charge"]
        if not self.job.get("charges") and not self.job.get("films") and not any(isinstance(q, list) or q for q in self.outside) and not any(t.get("Q") for t in self.tabs):
            if not self.tabs and not self.live: raise EngineError("nosource", "Nothing makes an electric field yet. Add an electrode with a voltage, or some charge.")
            if len(held) < 2: raise EngineError("nosource", "A single voltage makes no field here: a field runs from one voltage to another. Add a second electrode, for example at 0 V.", **dict(regions=held[0]["regions"], edges=held[0]["edges"]) if held else {})
        return out

    # -------------------------------------------------------------- the equations
    def epsr(self, T): r = self.r; return {d: r.expr(r.dom[d]["mat"].get("epsr") or 1.0, T) for d in self.holds}

    def begin(self):
        """Set up the equations and find the shapes for the temperature there is."""
        if hasattr(self, "V"): return
        import time; r, mesh, w = self.r, self.r.mesh, self.r.w; t = time.time(); V = self.V = H1(mesh, order=ORDER); u, v = V.TnT(); self.N = self.pieces(); held = np.zeros(V.ndof, bool)
        for p in self.N: held |= p["on"]
        T = self.T = self.warm if self.warm is not None else CF(self.tref); mat = lambda d: r.dom[d]["mat"]; e = self.epsr(T); self.eps = mesh.MaterialCF({d: EPS0 * q for d, q in e.items()}, default=EPS0); self.tand = mesh.MaterialCF({d: r.expr(mat(d)["tand"], T) for d in self.lossy}, default=0)
        none = 0 * x * u * v * dx; depth = 2 * math.pi * x if r.axi else CF(r.job["thickness"] * MM); K = self.K = BilinearForm(V); K += none; K += (self.eps * w).Compile() * InnerProduct(grad(u), grad(v)) * dx(definedon=self.near, bonus_intorder=1); K += (EPS0 * self.ring(u, v) * depth).Compile() * dx(definedon=self.far, bonus_intorder=4)
        self.Kl = None
        if self.lossy: L = self.Kl = BilinearForm(V); L += none; L += (self.eps * self.tand * w).Compile() * InnerProduct(grad(u), grad(v)) * dx(definedon=r.mats(self.lossy), bonus_intorder=1)
        self.idx = np.flatnonzero(~held); self.S = engine.DirectSolver(self.idx, places(V)); self.t1, self.t2 = self.K_().CreateColVector(), self.K.mat.CreateColVector(); r.meta["dofsE"] = int(len(self.idx))
        self.sources(v); self.touched = self.warm is not None and any(uses(mat(d).get(k), "T") for d in self.holds for k in ("epsr", "tand")); self.seen = None; self.solved = False
        if self.touched: self.mark = GridFunction(L2(mesh, order=0, dim=2)); self.marks = CF((self.eps / EPS0, 1 + self.eps / EPS0 * self.tand))
        self.G = [GridFunction(V) for _ in range(self.m)]; self.wind = [[Parameter(0.0), Parameter(0.0)] for _ in range(self.m)]; self.E = [CF((a, b)) - grad(g) for (a, b), g in zip(self.wind, self.G)]; ref = self.ref; self.pot = [g - a * (x - ref[0]) - b * (y - ref[1]) for (a, b), g in zip(self.wind, self.G)]
        self.E2 = self.q * sum(InnerProduct(q, q) for q in self.E); r.tick("setup", t)

    def K_(self): self.K.Assemble(); return self.K.mat

    def ring(self, u, v):
        """The rest of space, seen through the ring: see magnetics.py."""
        cx, cy = self.space["c"] * MM; R1, R2 = self.space["R1"] * MM, self.space["R2"] * MM; X, Y = x - cx, y - cy; s = sqrt(X * X + Y * Y); e = CF((X, Y)) / s; t = CF((-Y, X)) / s; left = IfPos(R2 - s - 1e-7 * R2, R2 - s, 1e-7 * R2); a, b = (grad(u) * e) * (grad(v) * e), (grad(u) * t) * (grad(v) * t)
        return left / s * a + s / left * b if not self.r.axi else R1 * (R2 - R1) * (a / (s * s) + b / (left * left))

    def split(self, a):
        """A value as (what depends on time only, the rest)."""
        if self.clock and isinstance(a, list) and uses(a, "t"):
            place = lambda q: any(uses(q, k) for k in ("x", "y", "r", "z", "T"))
            if not place(a): return a, 1.0
            if a[0] == "*" and len(a) == 3 and not uses(a[2], "t") and not place(a[1]): return a[1], a[2]
            if a[0] == "*" and len(a) == 3 and not uses(a[1], "t") and not place(a[2]): return a[2], a[1]
            return None, a
        return 1.0, a

    def sources(self, v):
        """Everything that isn't metal at a voltage, each as its load on the equations: charge in regions and on edges, the field from outside."""
        r, mesh, w = self.r, self.r.mesh, self.r.w; self.src = []
        for q in self.job.get("charges", []):
            if q["region"] not in r.dom: continue
            if q["region"] in self.metal: raise EngineError("charge", "Charge moves freely in metal and can't be spread through it. Set this region as an electrode with a charge instead.", regions=[q["region"]])
            D = dx(definedon=r.mats([q["region"]])); amp, rest = self.split(q["Q"] if q.get("Q") is not None else q["rho"]); shape = CF(rest / float(Integrate(w * D, mesh))) if q.get("Q") is not None and not isinstance(rest, list) else r.expr(rest) if q.get("Q") is None else r.expr(rest) / float(Integrate(w * D, mesh)); self.src.append(dict(amp=amp, form=LinearForm(shape * v * w * D)))
        for q in self.job.get("films", []):
            B = ds(definedon=r.bnd(q["edges"])); amp, rest = self.split(q["Q"] if q.get("Q") is not None else q["s"]); area = float(Integrate(r.we * B, mesh)); shape = r.expr(rest) / (area if q.get("Q") is not None else 1); self.src.append(dict(amp=amp, form=LinearForm(shape * v * r.we * B)))
        for s in self.src: s["f"] = s["form"].Assemble().vec.FV().NumPy().copy(); s["sum"] = float(s["f"][:mesh.nv].sum())
        self.winds = [i for i, q in enumerate(self.outside) if isinstance(q, list) or q]; zero = self.lines("across"); self.ref = np.array(zero[0][1]["p"]) * MM if zero else np.zeros(2)
        if self.winds:
            top = [self.clock.top(q) if self.clock else abs(self.value(q)) for q in self.outside]; size = math.hypot(*top)
            for L in self.space["lines"]:
                way = "axis" if L["way"] == "axis" else L.get("eway", "along"); n = abs(top[0]) if way == "axis" else abs(L["d"][0] * top[1] - L["d"][1] * top[0]) if way == "along" else abs(np.dot(L["d"], top))
                if n > 1e-9 * size: raise EngineError("mirror", "Around a round part, the field from outside can only point up or down." if way == "axis" else "The field from outside doesn't fit the mirror line. It has to run along a line with equal voltages on both sides, and straight through a line with opposite ones.", edges=L.get("edges"))
        self.gust = [LinearForm(((self.eps - EPS0) * w).Compile() * grad(v)[i] * dx(definedon=r.mats(self.holds))) if self.holds else None for i in (0, 1)]
        self.sheet = LinearForm(-1 / (self.space["arc"] * self.space["R1"] * MM) * v * ds(definedon=mesh.Boundaries("~R1"))).Assemble().vec.FV().NumPy().copy() if self.loose and not r.axi else None      # what is left over ends on an even sheet, which makes no field inside it

    # -------------------------------------------------------------- shapes
    def times(self, z, lossy):
        def one(M, q): self.t1.FV().NumPy()[:] = q; self.t2.data = M * self.t1; return self.t2.FV().NumPy().copy()
        if not np.iscomplexobj(z): return one(self.K.mat, z) - (1j * one(self.Kl.mat, z) if lossy else 0)
        a = one(self.K.mat, z.real) + 1j * one(self.K.mat, z.imag); return a - 1j * (one(self.Kl.mat, z.real) + 1j * one(self.Kl.mat, z.imag)) if lossy else a

    def back(self, g):
        S = self.S; one = lambda q: S.solve(self.K.mat, q) if self.new or engine.DirectSolver.last is not S and not S.own else S.again(q)
        def go(q): d = one(q); self.new = False; return d
        return go(g) if not np.iscomplexobj(g) else go(g.real.copy()) + 1j * go(g.imag.copy())

    def respond(self, b, z, lossy):
        """The potential for these loads, with z on the metal. An insulator that loses part of a swing is dealt with in rounds, each with the plain equations."""
        z = z.astype(complex if lossy else float); g = b - self.times(z, lossy); k = 1 / (1 - .5j * self.most) if lossy else 1.0
        for it in range(600):
            d = k * self.back(g); z[self.idx] += d
            if not lossy or np.abs(d).max(initial=0) <= 1e-11 * np.abs(z).max(initial=1e-300): return z
            g = b - self.times(z, lossy)
        raise EngineError("diverged", "An insulator loses so much in every swing that it behaves like a conductor. Give it a conductivity instead, or a smaller loss.")

    def weigh(self):
        """Shapes and the table of charges, for the materials as they are now."""
        import time; t = time.time(); r = self.r; self.K.Assemble(); self.new = True; n = self.V.ndof; none = np.zeros(n); N = self.N
        if self.Kl is not None: self.Kl.Assemble(); self.most = max(float(np.max(np.array(self.tand(r.mesh.MapToAllElements(IntegrationRule([(1 / 3, 1 / 3), (0, 0), (1, 0), (0, 1)], [.125] * 4), VOL))))), 1e-9)
        for i in self.winds: self.gust[i].Assemble() if self.gust[i] is not None else None
        self.sets = {}
        for kind in (["ac"] if self.swings else []) + (["dc"] if not self.swings or self.still else []):
            los = kind == "ac" and self.Kl is not None; s = self.sets[kind] = dict(lossy=los); P = s["P"] = [None if p["kind"] == "live" else self.respond(none, p["one"], los) for p in N]; sums = lambda y: np.array([y[p["at"]].sum() for p in N]); s["sums"] = sums
            s["C"] = np.array([sums(self.times(z, los)) if z is not None else np.zeros(len(N)) for z in P]).T
            if kind == "dc":
                s["X"] = [self.respond(q["f"], none, False) if q["amp"] is not None else None for q in self.src]; s["Gx"] = [sums(self.times(z, False) - q["f"]) if z is not None else None for z, q in zip(s["X"], self.src)]
                if self.sheet is not None: z = self.respond(self.sheet, none, False); s["sheet"] = (z, sums(self.times(z, False) - self.sheet))
            s["W"] = {}
            for i in self.winds:      # the field from outside: what it adds has to undo it on the metal, whose voltage is the same all over
                z = np.zeros(n); g = GridFunction(self.V); g.Set((x, y)[i] - self.ref[i]); q = g.vec.FV().NumPy()
                for p in N:
                    if p["regions"] or p["edges"]: z[p["metal"]] = q[p["metal"]]
                f = self.gust[i].vec.FV().NumPy().copy() if self.gust[i] is not None else none; z = self.respond(f, z, los); s["W"][i] = (z, sums(self.times(z, los) - f))
        r.meta["residualE"] = self.S.worst; r.tick("linear solve", t)

    def state(self, kind):
        """Potential, voltage and charge of every piece, for the sources at this moment."""
        s, N, r = self.sets[kind], self.N, self.r; los = s["lossy"]; num = complex if kind == "ac" else float; U, Q = np.zeros(len(N), num), np.zeros(len(N), num); mine = lambda t: self.steady(t) == (kind == "dc"); base = np.zeros(len(N), num); full = np.zeros(self.V.ndof, num); total = 0.0
        for i, p in enumerate(N):
            t = p["tab"]
            if not t or not mine(t): continue
            if t.get("U") is not None: U[i] = self.value(t["U"]) * (np.exp(1j * math.radians(float(t.get("phase") or 0))) if kind == "ac" else 1)
            else: Q[i] = self.value(t["Q"] or 0); total += Q[i]
        if kind == "dc":
            for q, z, g in zip(self.src, s["X"], s["Gx"]):
                if z is None: f = q["form"].Assemble().vec.FV().NumPy().copy(); z = self.respond(f, np.zeros(self.V.ndof), False); g = s["sums"](self.times(z, False) - f); a = 1.0; total += float(f[:r.mesh.nv].sum())
                else: a = self.value(q["amp"]); total += a * q["sum"]
                full += a * z; base += a * g
        self.net = total if self.loose else 0.0
        if kind == "dc" and "sheet" in s: full += total * s["sheet"][0]; base += total * s["sheet"][1]
        if kind == ("ac" if self.swings else "dc"):
            for i in self.winds: a = self.value(self.outside[i]); full += a * s["W"][i][0]; base += a * s["W"][i][1]
            if self.live and "V" in r.G:      # voltages that come from a current
                g = GridFunction(self.V); g.Set(r.G["V"], definedon=r.mats(self.live)); z = np.zeros(self.V.ndof); on = np.any([p["on"] for p in N if p["kind"] == "live"], 0); z[on] = g.vec.FV().NumPy()[on]; self.fresh_live = z[on].copy(); z = self.respond(np.zeros(self.V.ndof), z, los); full += z; base += s["sums"](self.times(z, los))
        k, f = self.known, self.free_
        if f: U[f] = np.linalg.solve(s["C"][np.ix_(f, f)], Q[f] - base[f] - s["C"][np.ix_(f, k)] @ U[k])
        for i, z in enumerate(s["P"]):
            if z is not None and U[i]: full += U[i] * z
        Q = base + s["C"] @ U; return full, U, Q

    # -------------------------------------------------------------- keeping up with time and temperature
    def heed(self):
        T = self.r.G.get("T")
        if self.warm is not None and T is not None: self.warm.vec.FV().NumPy()[:] = T.vec.FV().NumPy()

    def meet(self, exact=False):
        """Bring the field up to date with the sources at this moment, and with the temperatures when they have moved far enough."""
        if self.touched:
            self.mark.Set(self.marks); v = self.mark.vec.FV().NumPy().copy()
            if self.seen is None or np.abs(v / np.where(np.abs(self.seen) < 1e-12, 1, self.seen) - 1)[np.abs(self.seen) > 1e-12].max(initial=0) > (1e-9 if exact else self.slack): self.seen = v; self.solved = False; self.r.meta["staticSolves"] = self.r.meta.get("staticSolves", 0) + 1
        if not self.solved: self.weigh(); self.solved = True
        o = [self.value(q) for q in self.outside]; put = lambda a, z: self.G[a].vec.FV().NumPy().__setitem__(slice(None), z)
        if not self.swings: z, self.U, self.Q = self.state("dc"); put(0, z); self.U0 = self.Q0 = None; self.blow = [o]
        else:
            z, self.U, self.Q = self.state("ac"); put(0, ROOT * z.real); put(1, ROOT * z.imag); self.U0 = self.Q0 = None; self.blow = [[ROOT * q for q in o], [0, 0], [0, 0]][:self.m]
            if self.still: z, self.U0, self.Q0 = self.state("dc"); put(2, ROOT * z)
        for l, q in zip(self.wind, self.blow): [a.Set(float(b)) for a, b in zip(l, q)]
        self._f = {}; self.__dict__.pop("_kept", None)

    def solve(self): self.begin(); self.heed(); self.meet(True); self.check()
    def reshape(self): self.solved = False; self.__dict__.pop("_caps", None)      # the parts have moved
    def check(self):
        """A loss factor that has gone below zero: beyond the point where an insulator can still get rid of its heat, the equations have such an answer, but nature hasn't."""
        if not self.touched or not self.lossy: return
        D = self.r.mats(self.lossy); q = GridFunction(L2(self.r.mesh, order=0)); q.Set(self.eps / EPS0 * self.tand, definedon=D); v = q.vec.FV().NumPy()
        if v.min() < -1e-9 * np.abs(v).max(): raise EngineError("runaway", "This insulator never settles: the warmer it gets, the more heat it makes, until it breaks down. Lower the voltage or the frequency, or cool it better. If you wrote its loss factor as a formula, check that it stays above zero.", regions=self.lossy)

    def follow(self):
        """After a heat solve: whether the field had to change with it."""
        moved = False
        if self.live and self.heats() and "V" in self.r.G: g = GridFunction(self.V); g.Set(self.r.G["V"], definedon=self.r.mats(self.live)); on = np.any([p["on"] for p in self.N if p["kind"] == "live"], 0); new = g.vec.FV().NumPy()[on]; old = getattr(self, "fresh_live", None); moved = old is None or np.abs(new - old).max(initial=0) > 1e-6 * np.abs(new).max(initial=1e-300)
        if self.touched: old = self.warm.vec.FV().NumPy().copy(); self.heed(); new = self.warm.vec.FV().NumPy(); moved = moved or float(np.abs(new - old).max()) > max(1e-4 * float(np.abs(new - self.tref).max()), 2e-3)
        if moved: self.meet(True); self.check()
        return moved

    def heat(self):
        """What the insulators turn into heat, for the thermal solve."""
        if not self.heats(): return []
        s = self.om * EPS0 * .5 * sum(InnerProduct(q, q) for q in self.E[:2]); m = lambda d: self.r.dom[d]["mat"]; return [dict(region=d, Q=["*", ["*", m(d)["tand"], m(d).get("epsr") or 1.0], ["par", s]], eddy=True) for d in self.lossy]

    # -------------------------------------------------------------- forces
    def nodal(self, a=None, b=None):
        """The force on every node, from the electric stress D E - D.E / 2. Without a and b: the average over a swing."""
        k = (a, b)
        if k in self._f: return self._f[k]
        r = self.r; U = self.UU = getattr(self, "UU", None) or VectorH1(r.mesh, order=2); v = U.TestFunction(); g = Grad(v); pairs = [(e, e, self.q) for e in self.E] if a is None else [(self.E[a], self.E[b], 1.0)]; xx, yy, xy_ = (sum(c * f(p, q) for p, q, c in pairs) for f in (lambda p, q: p[0] * q[0], lambda p, q: p[1] * q[1], lambda p, q: .5 * (p[0] * q[1] + p[1] * q[0]))); co = .5 * (xx + yy)
        f = LinearForm(U); f += (-self.eps * ((xx - co) * g[0, 0] + (yy - co) * g[1, 1] + xy_ * (g[0, 1] + g[1, 0]) - (co * v[0] / x if r.axi else 0)) * r.w).Compile() * dx(definedon=self.near, bonus_intorder=1); f.Assemble(); self._f[k] = f.vec.FV().NumPy().copy(); return self._f[k]

    def load(self, V):
        """The same forces, on the solid parts the structure is solved for."""
        f = self.nodal(); D = self.r.mats(self.r.solids); a, b = (np.array(list(q.GetDofs(D)), bool) for q in (V, self.UU)); assert a.sum() == b.sum(); out = np.zeros(V.ndof); out[a] = f[b]; return out

    def centre(self, ids):
        D = self.r.mats(ids); I = lambda c: float(Integrate(c * dx(definedon=D), self.r.mesh)); a = I(CF(1)); return [0.0 if self.r.axi else I(x) / a / MM, I(y) / a / MM]

    def felt(self):
        """Solid regions a field acts on."""
        r = self.r; m = lambda d: r.dom[d]["mat"]; charged = {q["region"] for q in self.job.get("charges", [])}; edged = {d for q in [*self.job.get("films", []), *self.tabs] for e in q.get("edges", []) if e in r.seg for d in r.edge_sides(e)}
        return [d for d in r.dom if d in self.metal or d in charged or d in edged or r.dom[d]["mat"]["kind"] == "solid" and (isinstance(m(d).get("epsr"), list) or abs((m(d).get("epsr") or 1) - 1) > 1e-3)]
    def bodies(self): return self.r.bodies(self.felt())

    def total(self, ids, at, f):
        """The sum of these forces over the nodes of some regions, with their turning moment."""
        if not ids: return np.zeros(3)
        U = self.UU; r = self.r; D = r.mats(ids); on = np.array(list(U.GetDofs(D)), bool); h = U.ndof // 2; nv = r.mesh.nv; F = [float(f[k:k + nv][on[k:k + nv]].sum()) for k in (0, h)]
        if r.axi: return np.array([0.0, F[1], 0.0])
        g = GridFunction(U); g.Set(CF((-(y - at[1] * MM), x - at[0] * MM)), definedon=D); return np.array([*F, float(g.vec.FV().NumPy()[on] @ f[on])])

    def spot(self, ids):      # its middle on the drawing
        with self.r.drawn(): return self.centre(ids)

    def groups(self, ids):
        """What to add up for the force on these regions, as (regions, sign). The force on metal is that on its surface. For an insulator that
        touches metal, the two are taken together and the metal is taken off again. Between insulators that touch there is no such line."""
        felt = self.felt(); ids = [d for d in ids if d in felt]
        if not ids: raise EngineError("probe", "The field doesn't act on this region: it isn't metal, holds no charge and lets the field through as air does.")
        M = [d for d in ids if d in self.metal]; out = [(M, 1)] if M else []; soft = [d for d in felt if d not in self.metal]
        for g in self.r.bodies(soft):
            mine = [d for d in g if d in ids]
            if not mine: continue
            if len(mine) < len(g): raise EngineError("probe", "These insulators touch, so there is no separate force on one of them. Measure them together, or leave a thin gap between them.", regions=[d for d in g if d not in ids])
            by = [d for d in self.metal if any(d in s and s & set(g) for s in (self.r.edge_sides(e) for e in self.r.seg))]; out += [([*g, *by], 1), (by, -1)]
        return out

    def force(self, ids, at=None, f=None):
        g = self.groups(ids); at = at or self.centre([d for d in ids if d in self.felt()]); f = self.nodal() if f is None else f; return sum(s * self.total(q, at, f) for q, s in g)

    def pull(self, ids, at=None): return self.total(ids, at or self.centre(ids), self.nodal())      # on a whole body

    def swinging(self, fn):
        """The largest size during a swing of a force made from the field twice."""
        n = self.m; F = np.zeros((n, n, 3))
        for a in range(n):
            for b in range(a, n): F[a, b] = F[b, a] = fn(self.nodal(a, b))
        P = np.array([self.phi(t) for t in np.linspace(0, 2 * math.pi, 361)]); return np.abs(np.einsum("ta,tb,abk->tk", P, P, F)).max(0)

    # -------------------------------------------------------------- results
    def reach(self, E):
        """The size of a field that goes round in a swing, at its largest."""
        if self.m == 1: return sqrt(E[0][0] ** 2 + E[0][1] ** 2 + 1e-12)
        sq = lambda i, j: sum(b[i] * b[j] for b in E[:2]); xx, yy, xy_ = sq(0, 0), sq(1, 1), sq(0, 1)
        if self.m == 2: return sqrt((xx + yy) / 2 + sqrt((xx - yy) ** 2 / 4 + xy_ ** 2 + 1e-20) + 1e-12)
        o = []
        for t in np.arange(32) * math.pi / 16: p = self.phi(t); u, v = (sum(float(p[a]) * E[a][i] for a in range(3)) for i in (0, 1)); o.append(u * u + v * v)
        while len(o) > 1: o = [IfPos(a - b, a, b) for a, b in zip(o[::2], o[1::2])] + ([o[-1]] if len(o) % 2 else [])
        return sqrt(o[0] + 1e-12)

    def spread(self):
        """The largest voltage between any two pieces of metal, or None when something else feeds the field too."""
        es = self.r.job.get("electrostatics") or {}
        if self.winds or self.live or es.get("charges") or es.get("films") or len(self.N) < 2: return None
        if not self.swings: return float(np.ptp(self.U))
        t = np.linspace(0, 2 * math.pi, 181)[:, None]; v = ROOT * (np.asarray(self.U)[None] * np.exp(1j * t)).real + (np.asarray(self.U0)[None] if self.still else 0); return float(np.ptp(v, axis=1).max())

    def views(self, R):
        """What the pictures show. R: the smoothed parts of E."""
        r = self.r; mesh = r.mesh; T = r.G.get("T") if r.G.get("T") is not None else self.T; mat = lambda d: r.dom[d]["mat"]; on = [*self.holds, AIR]; top = self.reach(R); far = lambda i: R[0][i] if self.m == 1 else sqrt(R[0][i] ** 2 + R[1][i] ** 2 + 1e-12) + (sqrt(R[2][i] ** 2 / 2 + 1e-12) if self.m == 3 else 0)
        F = dict(E=(top, on), Ex=(far(0), on), Ey=(far(1), on), D=(top * self.eps, on)); p = self.pot
        F["pot"] = (p[0] if self.m == 1 else sqrt(p[0] ** 2 + p[1] ** 2 + 1e-12) + (sqrt(p[2] ** 2 / 2 + 1e-12) if self.m == 3 else 0), None)
        if self.m > 1: F["pota"], F["potb"] = (p[0], None), (-p[1], None)
        if self.m == 3: F["potc"] = (p[2] / ROOT, None)
        have = [d for d in self.holds if mat(d).get("Ebd") not in (None, 0)]; share = top / mesh.MaterialCF({d: r.expr(mat(d)["Ebd"], T) for d in have}, default=AIRHOLDS); v = self.spread(); self.low = v is not None and 0 < v < PASCHEN
        if self.low: gas = [d for d in have if mat(d)["kind"] == "fluid" and isinstance(mat(d).get("rho"), (int, float)) and mat(d)["rho"] < 20]; lid = v / PASCHEN; share = mesh.MaterialCF({**{d: IfPos(share - lid, lid, share) for d in [*gas, AIR]}}, default=share)
        F["strain"] = (share, [*have, AIR])
        if self.lossy: F["qdi"] = (self.om * self.eps * self.tand * .5 * sum(q[0] ** 2 + q[1] ** 2 for q in R[:2]), self.lossy)
        return F

    def stored(self):
        """Energy in the field, on average over a swing."""
        if self.loose and abs(self.net) > 1e-9 * max(float(np.abs(self.Q).max(initial=0)), 1e-300) and not self.r.axi: raise EngineError("probe", "The charges in the drawing don't add up to nothing, so the stored energy has no limit. Add an electrode at 0 V, or opposite charge.")
        if self.winds: raise EngineError("probe", "With a field from outside, the stored energy has no limit.")
        r = self.r; depth = 2 * math.pi * x if r.axi else r.job["thickness"] * MM; return float(Integrate(.5 * self.eps * self.E2 * r.w * dx(definedon=self.near), r.mesh) + sum(.5 * self.q * Integrate(EPS0 * self.ring(g, g) * depth * dx(definedon=self.far, bonus_intorder=4), r.mesh) for g in self.G))

    def beyond(self, p):
        """Field and potential at a point outside the circle of air, read through the ring: (largest E, Ex, Ey, potential)."""
        r = self.r; c = np.array(self.space["c"]); q = np.array(p, float) - c; s = float(np.hypot(*q)); R1, R2 = self.space["R1"], self.space["R2"]; k = R1 * (R2 - R1); z = min(R2 - k / s, R2 * (1 - 1e-6)); e = q / s; t = np.array([-e[1], e[0]]); at = (c + e * z) * MM; E, P = [], []
        try: m = r.mesh(*map(float, at))
        except Exception: raise EngineError("probe", "This point lies beyond the mirror line.")
        for a, g in enumerate(self.G): d = np.array(grad(g)(m)); o = np.array(self.blow[a]); E.append(o - (d @ e) * (R2 - z) ** 2 / k * e - (d @ t) * z / s * t + (self.net / (EPS0 * self.space["arc"] * r.job["thickness"] * MM * s * MM) * e if self.sheet is not None and a == (2 if self.swings else 0) else 0)); P.append(float(g(m)) - float(o @ (np.array(p, float) * MM - self.ref)))
        if self.m == 1: return float(np.hypot(*E[0])), float(E[0][0]), float(E[0][1]), P[0]
        w = np.array([self.phi(q) for q in np.linspace(0, 2 * math.pi, 361)]); v = w @ np.array(E); return float(np.hypot(*v.T).max()), *(float(q) for q in np.abs(v).max(0)), float(np.abs(w @ np.array(P)).max())

    def capacitances(self):
        """What a source at each electrode sees, and between each two: how much charge moves per volt, with everything else as it is."""
        if hasattr(self, "_caps"): return self._caps
        s = self.sets["dc" if "dc" in self.sets else "ac"]; C = s["C"].real; own = [i for i, p in enumerate(self.N) if p["tab"]]; o, pairs = {}, []
        def seen(hold):
            f = [i for i in self.free_ if i not in hold]; h = list(hold); D = C[np.ix_(h, h)]; return D - C[np.ix_(h, f)] @ np.linalg.solve(C[np.ix_(f, f)], C[np.ix_(f, h)]) if f else D
        for i in own: hold = list(dict.fromkeys([i, *(k for k in range(len(self.N)) if k not in self.free_ and self.N[k]["kind"] != "live")])); c = float(seen(hold)[0, 0]); o[i] = c if c > 1e-9 * C[i, i] else None
        h = [i for i in range(len(self.N)) if i not in self.free_ and self.N[i]["kind"] != "live"]
        if len(h) > 1:
            M = seen(h); pairs = [(h[a], h[b], float(-M[a, b])) for a in range(len(h)) for b in range(a + 1, len(h)) if self.N[h[a]]["tab"] and self.N[h[b]]["tab"]]
        if not self.touched: self._caps = (o, pairs)
        return o, pairs

    def electrodes(self):
        """Every piece of metal: its voltage, its charge, its capacitance."""
        if hasattr(self, "_kept"): return self._kept
        caps, pairs = self.capacitances(); out = []; name = {}
        for i, p in enumerate(self.N):
            if p.get("far") and not p["regions"] and not p["edges"]: continue
            if not p["regions"] and not p["edges"]: continue
            t = p["tab"]; o = dict(id=t["id"] if t else None, regions=p["regions"], edges=p["edges"], kind=p["kind"], still=not self.swings or bool(t and self.steady(t)))
            if self.swings:
                if p["kind"] != "live": o["U"] = float(abs(self.U[i])); o["phase"] = float(math.degrees(np.angle(self.U[i]))) if abs(self.U[i]) > 1e-12 else 0.0
                o["Q"] = float(abs(self.Q[i])); o["I"] = self.om * o["Q"]
                if self.still: o["Q0"] = float(self.Q0[i]); o["U0"] = float(self.U0[i])
                if t and t.get("U") is not None and not self.steady(t): o["P"] = float((self.U[i] * np.conj(1j * self.om * self.Q[i])).real)
            else:
                o["Q"] = float(self.Q[i])
                if p["kind"] != "live": o["U"] = float(self.U[i])
            if i in caps and caps[i] is not None: o["C"] = caps[i]
            name[i] = len(out); out.append(o)
        self._kept = (out, [(name[a], name[b], c) for a, b, c in pairs if a in name and b in name]); return self._kept

    def lost(self, ids): return float(self.om * Integrate(self.eps * self.tand * .5 * sum(InnerProduct(q, q) for q in self.E[:2]) * self.r.w * dx(definedon=self.r.mats(ids)), self.r.mesh)) if ids else 0.0

    def report(self):
        r = self.r; out, pairs = self.electrodes(); regs = list(r.dom); o = dict(electrodes=out, pairs=pairs, bodies=[]); arr = r.arr
        for g in self.bodies():
            c = self.centre(g); F = self.pull(g, c); b = dict(regions=g, at=self.spot(g), Fx=F[0], Fy=F[1], torque=F[2])
            if self.swings: q = self.swinging(lambda f: self.total(g, c, f)); b.update(Fxp=float(q[0]), Fyp=float(q[1]), torquep=float(q[2]))
            o["bodies"].append(b)
        try: o["stored"] = self.stored()
        except EngineError: o["stored"] = None
        ax = 1 if r.axi else 0; F = np.array([[b["Fx"], b["Fy"]] for b in o["bodies"]]).reshape(-1, 2)[:, ax:]; free = len(F) > 1 and not self.winds and not self.net and all(L["way"] == "axis" for L in self.space["lines"]); o["balance"] = float(np.linalg.norm(F.sum(0)) / max(np.linalg.norm(F, axis=1).max(), .05 * abs(o["stored"] or 0) / (self.space["R1"] * MM), 1e-300)) if free else None
        o["low"] = bool(getattr(self, "low", False)); o["alone"] = len(o["bodies"]) == 1 and not self.winds and not self.net and all(L["way"] == "axis" for L in self.space["lines"])      # nothing outside to pull on: whatever is left is rounding
        o["space"] = dict(c=[float(q) for q in self.space["c"]], R1=self.space["R1"]); o["net"] = float(self.net); o["mirrors"] = [L.get("eway", "along") for L in self.space["lines"] if L["way"] != "axis"]; o["gap"] = self.space.get("gap"); o["insulators"] = []; sharp = np.array(self.space.get("sharp") or np.zeros((0, 2)))
        for d in [*self.holds, AIR]:
            at = np.flatnonzero(np.repeat(r.elreg == (regs.index(d) if d != AIR else -1), 6))
            if not len(at): continue
            v = arr["E"][at]; k = int(np.nanargmax(v)); p = r.P[at[k]]; e = dict(region=d if d != AIR else None, top=float(v[k]), at=p.tolist(), sharp=bool(len(sharp) and np.hypot(*(sharp - p).T).min() < 2.5 * self.size(at[k] // 6)))
            if "strain" in arr and np.isfinite(arr["strain"][at[k]]): e["used"] = float(np.nanmax(arr["strain"][at]))
            if d in self.lossy: e["lost"] = self.lost([d])
            o["insulators"].append(e)
        if self.swings: o["swing"] = dict(f=float(self.f), steady=self.m == 3, lost=self.lost(self.lossy))
        return o

    def size(self, e): p = self.r.P[6 * e:6 * e + 3]; return float(np.hypot(*(p - np.roll(p, 1, 0)).T).max())

    def probe(self, p):
        q, ids = p["qty"], p.get("regions", [])
        if q == "estored": return self.stored()
        if q in ("eFx", "eFy", "eTq"): return float(self.force(ids, p.get("about"))[("eFx", "eFy", "eTq").index(q)])
        if q in ("eFxp", "eFyp", "eTqp"):
            if not self.swings: raise EngineError("probe", "The highest force in a swing needs alternating voltages.")
            return float(self.swinging(lambda f: self.force(ids, p.get("about"), f))[("eFxp", "eFyp", "eTqp").index(q)])
        if q == "eloss":
            mine = [d for d in ids if d in self.lossy]
            if not mine: raise EngineError("probe", "No heat is made here by the field. That takes alternating voltages and an insulator with a loss factor.")
            return self.lost(mine)
        el = [e for e in self.electrodes()[0] if set(e["regions"]) & set(ids) or set(e["edges"]) & set(p.get("edges", []))]
        if not el: raise EngineError("probe", "This isn't metal, so it has no voltage or charge of its own.")
        k = dict(eQ="Q", eU="U", eC="C", eI="I")[q]
        if k in ("Q", "I"): return float(sum(e.get(k, 0.0) for e in el)) if len(el) == 1 or not self.swings else self.together(el, k)
        if k not in el[0]: raise EngineError("probe", "Its voltage comes from the current through it and differs from place to place. Measure the potential at a point." if k == "U" else "There is no other electrode for this one to hold charge against." if el[0]["id"] else "Only an electrode has a capacitance. This metal isn't wired to anything.")
        return float(el[0][k])

    def together(self, el, k):
        s = sum(self.Q[i] for i, p in enumerate(self.N) if any(set(p["regions"]) & set(e["regions"]) or set(p["edges"]) & set(e["edges"]) for e in el)); return float(abs(s)) * (self.om if k == "I" else 1)


def sharp(job, metal):
    """Corners of metal that stick out into an insulator, and the ends of thin electrodes. The field has no finite value there."""
    dom = job["domains"]; tabs = (job.get("electrostatics") or {}).get("electrodes", []); foil = {e for t in tabs for e in t.get("edges", [])}; own = lambda k: bool(k) and dom[k - 1]["id"] in metal; at = {}; ends = {}; key = lambda p: (round(p[0], 6), round(p[1], 6))
    for s in job["segs"]:
        p = [np.array(q, float) for q in s["pts"]]; l, r = own(s["left"]), own(s["right"])
        if l != r:
            for a, b, inside in ((p[0], p[1], 1 if l else -1), (p[-1], p[-2], -1 if l else 1)): d = b - a; at.setdefault(key(a), []).append((math.atan2(d[1], d[0]), inside))      # inside: 1 when the metal is to the left, going away from the corner
        elif s["id"] in foil and not l:
            for a, b in ((p[0], p[1]), (p[-1], p[-2])): d = b - a; ends.setdefault(key(a), []).append(math.atan2(d[1], d[0]))
    out = []
    for k, v in at.items():
        if len(v) != 2: continue
        (a, i), (b, j) = v
        if i == j: continue
        wedge = (b - a if i > 0 else a - b) % (2 * math.pi)      # how wide the metal is there
        if wedge < math.radians(160): out.append(k)
    for k, v in ends.items():
        if k in at: continue
        if len(v) == 1 or len(v) == 2 and abs(abs((v[0] - v[1] + math.pi) % (2 * math.pi) - math.pi) - math.pi) > math.radians(20): out.append(k)
    return out


def rims(job, sharp):
    """The ends of thin electrodes, as (point, triangle size). Charge crowds there."""
    foil = {e for t in (job.get("electrostatics") or {}).get("electrodes", []) for e in t.get("edges", [])}; out = []
    for s in job["segs"]:
        if s["id"] not in foil: continue
        a, b = np.array(s["pts"][0], float), np.array(s["pts"][-1], float); size = min(job["mesh"]["h"], float(np.hypot(*(b - a)))) / CORNER
        out += [(p, size) for p in (a, b) if any(np.hypot(*(np.array(q) - p)) < 1e-6 for q in sharp)]
    return out


def metals(job):
    fed = {d for t in (job.get("electrostatics") or {}).get("electrodes", []) for d in t.get("regions", [])}; return {d["id"] for d in job["domains"] if d["id"] in fed or d["mat"].get("sigma") not in (None, 0)}
