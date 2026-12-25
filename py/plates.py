"""Flat plates that bend out of the page.

The drawing is the plate seen from the front. It moves out of the page by w (towards you is plus) and tilts by t, and a point at the height z
above the middle moves in the page by u - z t. So the front face (z = +h/2) and the back face (z = -h/2) carry different stresses:
the stretch of the whole plate, plus or minus the bending. Shear through the thickness is counted, so thick plates are covered too.

With large movements the slope of the plate stretches it as well (von Karman), which is what holds a thin sheet once it
bends by more than about half its thickness.
"""
import math, time, numpy as np
from ngsolve import *
import engine; from engine import EngineError, DirectSolver, MM, dof_xy, uses

# Where triangles are more than about 100 times as wide as the plate is thick, shear is let go a little. It adds a millionth to the bending, and
# keeps the equations of a foil solvable.
KS = 5 / 6      # how unevenly shear is spread through the thickness
HIGH = 3        # order of the shape functions for bending


def spots(H):
    """Where every unknown sits, for shape functions of any order."""
    u, v = H.TnT(); d = [BilinearForm(c * u * v * dx, diagonal=True).Assemble().mat.AsVector().FV().NumPy().copy() for c in (CF(1), x, y)]; d[0][d[0] == 0] = 1; return np.c_[d[1] / d[0], d[2] / d[0]]


def reach(p):      # the length of a curved piece of edge
    return sum(w * float(np.hypot(*(np.array([g - .5, -2 * g, g + .5]) @ p))) for g, w in ((-.7745966692, 5 / 9), (0, 8 / 9), (.7745966692, 5 / 9)))


mises = lambda s: sqrt(s[0] ** 2 + s[1] ** 2 - s[0] * s[1] + 3 * s[2] ** 2 + 1e-300)


class Joined:
    """The shear part is worked out from averages along the edges of each triangle, which keeps a thin plate from seeming too stiff. It is always
    in proportion to the movement, so it is kept as a matrix of its own beside the part that may not be."""
    def __init__(self, rest, shear, T): self.rest, self.shear, self.T, self.key = rest, shear, T, None; self.tmp = None
    def fresh(self):
        k = self.T.vec.Norm() if self.T is not None else 0
        if k != self.key: self.shear.Assemble(); self.key = k
    def Apply(self, u, out):
        self.fresh(); self.rest.Apply(u, out); out.data += self.shear.mat * u
    def AssembleLinearization(self, u): self.fresh(); self.rest.AssembleLinearization(u); self.rest.mat.AsVector().data += self.shear.mat.AsVector()
    @property
    def mat(self): return self.rest.mat


class Plate:
    def __init__(self, r): self.r = r; r.P2 = self

    def solve(self):
        r = self.r; t = time.time(); mesh, h, he = r.mesh, r.w, r.we; ids = r.solids; D = r.mats(ids); T = r.G.get("T"); num = r.clock.value if r.clock else float; job = r.job; big = bool(job["physics"].get("largeDeflection")); on = lambda es: sorted({e for e in es if r.edge_sides(e) & set(ids)})
        # ---- what holds it
        ax = {e: r.edge_normal_axis(e) for e in r.edges_of("roller")}; fix = r.edges_of("fixed"); rest = r.bcs("hinge"); sets = r.bcs("displacement"); grip = [e for b in rest if b.get("inplane") for e in b["edges"]]
        mir = lambda k: [e for e, a in ax.items() if a == k]; pen = on(e for e, a in ax.items() if a is None); name = lambda es: "|".join(on(es)) or "__none__"
        fx, fy = fix + grip + mir("x") + [e for b in sets if b.get("ux") is not None for e in b["edges"]], fix + grip + mir("y") + [e for b in sets if b.get("uy") is not None for e in b["edges"]]
        fw = fix + [e for b in rest for e in b["edges"]] + [e for b in sets if b.get("uz") is not None for e in b["edges"]]; r.grasp = set(on(fx)), set(on(fy)), set(on(fw)); self.big = big
        wet = bool(r.on["flow"]); order = 3 if big and not wet else 2; U = VectorH1(mesh, order=order, definedon=D, dirichletx=name(fx), dirichlety=name(fy)); W = H1(mesh, order=HIGH, definedon=D, dirichlet=name(fw)); B = VectorH1(mesh, order=HIGH, orderinner=HIGH + 1, definedon=D, dirichletx=name(fix + mir("x")), dirichlety=name(fix + mir("y"))); S_ = HCurl(mesh, order=HIGH, type1=True, definedon=D)
        X = self.X = U * W * B; nu_, nw, nb = U.ndof, W.ndof, B.ndof; self.at = dict(u=slice(0, nu_), w=slice(nu_, nu_ + nw), t=slice(nu_ + nw, X.ndof)); r.V = U; free = np.array(list(X.FreeDofs()), bool); gf = self.gf = GridFunction(X); r.G["d"], r.G["w"], r.G["t"] = gf.components; hu, nv = nu_ // 2, mesh.nv
        E, nu = r.prop("E", T), r.prop("nu", T); r.Emod, r.numod = E, nu; Tref = float(job.get("Tref", 20)); r.dT = (T - Tref) if T is not None else CF(0); warp = self.warp = mesh.MaterialCF({d: r.expr(q["dT"]) for q in job.get("warps", []) for d in q["regions"]}, default=0); al = r.prop("alpha", T)
        lam, mu, beta = E * nu / (1 - nu * nu), E / (2 * (1 + nu)), E * al / (1 - nu); I2 = Id(2); C = lambda e: lam * Trace(e) * I2 + 2 * mu * e; sym = lambda g: .5 * (g + g.trans); stiff = self.D = r.maxprop("E") * self.top_h() ** 3 / 12; hm = job["mesh"]["h"] * job["mesh"].get("scale", 1.0) * MM
        # ---- points
        r.held = []; near = 1e5 * stiff / hm ** 2; tight = 1e5 * r.maxprop("E") * self.top_h()
        for b in r.points_of("fixed", "displacement", "hinge"):
            for p in b["points"]:
                nn, sn = r.at_point(p, U); nw_, sw = r.at_point(p, W); val = (0.0, 0.0, 0.0) if b["kind"] == "fixed" else (0.0, 0.0, 0.0) if b["kind"] == "hinge" and b.get("inplane") else (None, None, 0.0) if b["kind"] == "hinge" else (b.get("ux"), b.get("uy"), b.get("uz"))
                for k, g_ in enumerate(val):
                    if g_ is None: continue
                    g_ = 0.0 if not isinstance(g_, list) and not g_ else ["*", r.expr_at(g_, p), MM] if uses(g_, "t") else r.number(g_, p) * MM
                    r.held.append((b["id"], p, k, nn + k * hu if k < 2 else nw_ + nu_, sn if k < 2 else sw, tight if k < 2 else near, g_))
        # ---- the equations
        (u, w, t_), (v, s, e_) = X.TnT(); g = grad(w); e0 = sym(Grad(u)) + (.5 * OuterProduct(g, g) if big else 0 * I2); N = h * (C(e0) - beta * r.dT * I2); m = h ** 3 / 12 * (C(sym(Grad(t_))) + beta * warp / h * I2); Ih = lambda q: Interpolate(q, S_); a, shear = BilinearForm(X), BilinearForm(X)
        a += (InnerProduct(N, Grad(v)) + (InnerProduct(N * g, grad(s)) if big else 0) + InnerProduct(m, Grad(e_))).Compile() * dx(definedon=D); ease = 1 / (1 + 1e-4 * (specialcf.mesh_size / h) ** 2); shear += ease * KS * mu * h * InnerProduct(Ih(g - t_), Ih(grad(s) - e_)) * dx(definedon=D); n = specialcf.normal(2)
        r.yields = {}
        for e in pen: k_ = 1e4 * r.maxprop("E") / specialcf.mesh_size; m, at = r.rolls(e); a += (k_ * (u * m) * (v * m) * he + 1e4 * stiff / specialcf.mesh_size * (t_ * m) * (e_ * m)) * at; r.yields[e] = ("roller", lambda d, k_=k_, m=m: k_ * (d * m) * m)
        for b in r.bcs("spring"): k_ = r.expr(b["k"]); a += k_ * (InnerProduct(u, v) + w * s) * he * ds(definedon=r.bnd(b["edges"])); r.yields.update({e: ("spring", lambda d, k_=k_: k_ * d) for e in b["edges"]})
        for b in job.get("beds", []): a += r.expr(b["k"]) * w * s * dx(definedon=r.mats(b["regions"]))
        # ---- the loads
        grav = [*job.get("gravity", (0, 0)), 0.0][:3] if job["physics"].get("weight") else [0.0] * 3; cargo = self.cargo = mesh.MaterialCF({d: r.expr(q["m"]) / self.area(q["regions"]) for q in job.get("cargo", []) for d in q["regions"]}, default=0); mass = self.mass = r.prop("rho") * h + cargo
        fu, fz = LinearForm(X), LinearForm(X); own = LinearForm(X); fu += 0 * v[0] * dx(definedon=D); fz += 0 * s * dx(definedon=D); own += 0 * s * dx(definedon=D)
        for b in r.bcs("pressure"): fu += -r.expr(b["p"]) * (v * n) * he * ds(definedon=r.bnd(b["edges"]))
        for b in r.bcs("traction"):
            Q = ds(definedon=r.bnd(b["edges"])); fu += (r.expr(b["tx"]) * v[0] + r.expr(b["ty"]) * v[1]) * he * Q
            if b.get("tz") is not None: fz += r.expr(b["tz"]) * s * he * Q
        for b in r.bcs("force"):
            Q = ds(definedon=r.bnd(b["edges"])); L = float(Integrate(CF(1) * Q, mesh)); fu += (r.expr(b["Fx"]) * v[0] + r.expr(b["Fy"]) * v[1]) / L * Q
            if b.get("Fz") is not None: fz += r.expr(b["Fz"]) / L * s * Q
        for b in r.bcs("moment"):
            if any(len(r.edge_sides(q)) != 1 for q in b["edges"]): raise EngineError("moment", "A bending moment needs an outer edge. This edge lies between two regions.", edges=b["edges"])
            Q = ds(definedon=r.bnd(b["edges"])); fz += -r.expr(b["M"]) / float(Integrate(CF(1) * Q, mesh)) * (e_ * n) * Q
        for q in job.get("face", []): fz += r.expr(q["p"]) * s * dx(definedon=r.mats(q["regions"]))
        for f in (None, own):
            if grav[0] or grav[1]: (fu if f is None else f).__iadd__(mass * (grav[0] * v[0] + grav[1] * v[1]) * dx(definedon=D))
            if grav[2]: (fz if f is None else f).__iadd__(mass * grav[2] * s * dx(definedon=D))
        def pushes():
            q = np.zeros(X.ndof)
            for b in r.points_of("force"):
                for p in b["points"]:
                    nn, sn = r.at_point(p, U); nw_, sw = r.at_point(p, W); k = len(b["points"]); q[nn] += num(b["Fx"]) / k * sn; q[nn + hu] += num(b["Fy"]) / k * sn; q[nw_ + nu_] += num(b.get("Fz") or 0.0) / k * sw
            return q
        def loads(more=True): fu.Assemble(); fz.Assemble(); return fu.vec.FV().NumPy() + fz.vec.FV().NumPy() + pushes() + (np.r_[r.fluid_load(), np.zeros(X.ndof - nu_)] if wet and more else 0)
        iu, iw = [r.given(k) for k in ("ux", "uy")], r.given("uz"); plain = H1(mesh, order=order, definedon=D)
        def held(): return np.concatenate([r.put(plain, iu[0]), r.put(plain, iu[1]), r.put(W, iw), np.zeros(X.ndof - nu_ - W.ndof)])
        # ---- does anything happen within the page at all? If not, only the bending is solved
        moved = lambda v: v is not None and (isinstance(v, list) or v != 0); quiet = not big and not wet and T is None and not grav[0] and not grav[1] and not r.bcs("pressure") and not r.bcs("traction") and not iu[0] and not iu[1] and not any(moved(b["Fx"]) or moved(b["Fy"]) for b in job["bcs"] if b["kind"] == "force") and not any(k < 2 and (isinstance(g_, list) or g_) for _, _, k, _, _, _, g_ in r.held)
        self.quiet = quiet; take = free.copy(); take[:nu_] &= not quiet; xyu, xyw, xyt = dof_xy(H1(mesh, order=2, definedon=D)) if order == 2 else spots(H1(mesh, order=3, definedon=D)), spots(W), spots(B.components[0]); self.xy = np.vstack([xyu, xyu, xyw, xyt, xyt]); S = DirectSolver(np.flatnonzero(take), self.xy); self.S = S; self.idx = np.flatnonzero(take)
        loose = self.unheld(free, pen); adrift = None if quiet else r.check_supports(U, free[:nu_], pen)
        if adrift:      # nothing holds it within the page. That is fine as long as nothing pushes it there: it only needs a place to be
            f = fu.Assemble().vec.FV().NumPy() + pushes(); f = f + np.r_[r.fluid_load(), np.zeros(X.ndof - nu_)] if wet else f; nx = [f[a:a + nv] for a in (0, hu)]; P = np.array([p.point for p in mesh.vertices]); L = np.ptp(P, 0).max(); o = P.mean(0); net = [abs(float(nx[0].sum())), abs(float(nx[1].sum())), abs(float((P[:, 0] - o[0]) @ nx[1] - (P[:, 1] - o[1]) @ nx[0])) / L]
            if max(net) > 1e-6 * max(sum(float(np.abs(q).sum()) for q in nx), 1e-300) and sum(float(np.abs(q).sum()) for q in nx) > 0: raise adrift
            a += 1e-9 * r.maxprop("E") * self.top_h() / L ** 2 * InnerProduct(u, v) * dx(definedon=D)
        done = None; warmE = r.warm_stiff(); a = Joined(a, shear, T if warmE else None); grips, finish, settle = r.driver(a, gf, free, S, held, big, warmE, 3, True); vec = gf.vec.FV().NumPy(); self.a = a
        if r.clock:
            if loose and (not r.clock.inertia or r.clock.settled.get("structure")): raise loose
            r.loaded = True; r.meta["dofsS"] = int(take.sum()); r.tick("setup", t); r.solid = dict(a=a, V=X, free=free, vec=vec, gf=gf, S=S, loads=loads, settle=settle, finish=finish, held=held, grips=grips, own=own, adrift=bool(loose), warmE=warmE, big=big, D=D, w=h, inertia=self.inertia, spots=np.r_[slice(nu_, nu_ + nv)] if quiet else np.r_[slice(0, nv), slice(hu, hu + nv), slice(nu_, nu_ + nv)])
        else:
            fv = loads(); r.loadvec = fv.copy(); r.loaded = bool(np.abs(fv).any() or sets or T is not None or job.get("warps"))
            if loose:
                if r.loaded or not (job.get("modes") or {}).get("freq"): raise loose
                r.floating = True
            r.tick("setup", t); settle(fv); r.meta["residualS"] = S.worst; r.meta["dofsS"] = int(take.sum()); r.Kmat = a.mat; done = fv
        gu, gw, gt = gf.components; g = grad(gw); e0 = sym(Grad(gu)) + (.5 * OuterProduct(g, g) if big else 0 * I2); sm = C(e0) - beta * r.dT * I2; sb = -(h / 2) * (C(sym(Grad(gt))) + beta * warp / h * I2); q = ease * KS * mu * h * (g - gt); r.meta["slope"] = float(math.sqrt(max(np.nanmax(np.array((gt * gt)(mesh.MapToAllElements(IntegrationRule(points=[(1, 0), (0, 1), (0, 0)], weights=[1 / 6] * 3), VOL)))), 0)))
        self.sm, self.sb, self.qs = CF((sm[0, 0], sm[1, 1], sm[0, 1])), CF((sb[0, 0], sb[1, 1], sb[0, 1])), q; r.sig = CF((sm[0, 0] + sb[0, 0], sm[1, 1] + sb[1, 1], sm[0, 1] + sb[0, 1], CF(0))); r.pull = CF((sm[0, 0], sm[0, 1], sm[0, 1], sm[1, 1]), dims=(2, 2))
        if done is not None: finish(done)

    # ---- results
    def worst(self):
        """The higher von Mises stress of the two faces, straight from the solution."""
        a, b = (mises([p + k * q for p, q in zip(self.sm, self.sb)]) for k in (1, -1)); return IfPos(a - b, a, b)

    def fields(self):
        r = self.r; S = r.solids; m, b = r.R["m"], r.R["b"]; f, k = [p + q for p, q in zip(m, b)], [p - q for p, q in zip(m, b)]; vf, vb = mises(f), mises(k); top = lambda a, c: IfPos(a - c, a, c); mid = lambda s: (s[0] + s[1]) / 2; rad = lambda s: sqrt(((s[0] - s[1]) / 2) ** 2 + s[2] ** 2 + 1e-300); d, w = r.G["d"], r.G["w"]; vm = top(vf, vb); M = r.w * r.w / 6
        F = dict(svm=(vm, S), svf=(vf, S), svb=(vb, S), s1=(top(mid(f) + rad(f), mid(k) + rad(k)), S), s3=(-top(rad(f) - mid(f), rad(k) - mid(k)), S), sxx=(f[0], S), syy=(f[1], S), sxy=(f[2], S), bxx=(k[0], S), byy=(k[1], S), bxy=(k[2], S), mxx=(b[0] * M, S), myy=(b[1] * M, S), mxy=(b[2] * M, S), ux=(d[0], S), uy=(d[1], S), uz=(w, S), umag=(sqrt(d[0] ** 2 + d[1] ** 2 + w * w + 1e-300), S))
        Y = [i for i in S if r.dom[i]["mat"].get("yield")]
        if Y: F["sf"] = (r.prop("yield", None, 0) / (vm + 1.0), Y)
        return F

    def lift(self):
        """How hard the plate pulls on what lies beside it, out of the page and per length."""
        r = self.r; q = self.qs
        if self.big: g = grad(r.G["w"]); q = q + r.w * CF((self.sm[0] * g[0] + self.sm[2] * g[1], self.sm[2] * g[0] + self.sm[1] * g[1]))
        return q
    def sprung(self, edges):      # what elastic beds along these edges push back with
        r = self.r; o = 0.0
        for b in r.bcs("spring"):
            on = [e for e in b["edges"] if e in edges]
            if on: o -= float(Integrate(r.expr(b["k"]) * r.G["w"] * r.we * ds(definedon=r.bnd(on)), r.mesh))
        return o

    def bedding(self):      # what soft supports carry
        r = self.r; g, w = r.G["d"], r.G["w"]; o = [0.0, 0.0, 0.0]
        for b in r.bcs("spring"):
            for k, c in enumerate((g[0], g[1], w)): o[k] -= float(Integrate(r.expr(b["k"]) * c * r.we * ds(definedon=r.bnd(b["edges"])), r.mesh))
        for b in r.job.get("beds", []): o[2] -= float(Integrate(r.expr(b["k"]) * w * dx(definedon=r.mats(b["regions"])), r.mesh))
        return o

    def deck(self):
        """The same mesh and loads as a CalculiX input file, in shells with six nodes."""
        r = self.r; job, mesh = r.job, r.mesh; ids = r.solids; num, co = {}, []
        def node(p):
            k = (round(float(p[0]) / r.tolp / 3), round(float(p[1]) / r.tolp / 3)); got = next((num[q] for q in ((k[0] + i, k[1] + j) for i in (0, -1, 1) for j in (0, -1, 1)) if q in num), None)
            if got is None: got = num[k] = len(co) + 1; co.append((float(p[0]), float(p[1])))
            return got
        els = {d: [] for d in ids}; P = r.P.reshape(-1, 6, 2); order = [0, 1, 2, 3, 4, 5]
        for e in mesh.Elements(VOL):
            if e.mat not in els: continue
            q = P[e.nr]; area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]); els[e.mat].append((e.nr + 1, [node(q[i]) for i in (order if area > 0 else (0, 2, 1, 5, 4, 3))], e.nr))
        XY = np.array(co); nl = ", NLGEOM" if r.big else ""; o = ["*HEADING", "Exported from Multiplane. Units: mm, N, MPa, deg C. Out of the page is z.", "*NODE, NSET=NALL"] + [f"{i}, {a:.9g}, {b:.9g}, 0" for i, (a, b) in enumerate(co, 1)]; at = lambda c, p: float(CF(c)(mesh(*p)))
        for i, d in enumerate(ids, 1): o.append(f"*ELEMENT, TYPE=S6, ELSET=R{i}"); o += [f"{nr}, " + ", ".join(map(str, c)) for nr, c, _ in els[d]]
        Tref = float(job.get("Tref", 20)); heat = "T" in r.G
        for i, d in enumerate(ids, 1):
            m = r.dom[d]["mat"]; v = lambda k, T, z=0.0: float(CF(engine.ev(m.get(k) if m.get(k) is not None else z, {"T": T, "x": 0, "y": 0, "r": 0, "z": 0, "pi": math.pi}))(mesh(*r._mid()))); Ts = [Tref] if not heat or not any(uses(m.get(k), "T") for k in ("E", "nu", "alpha")) else list(np.linspace(np.nanmin(r.arr["T"]), np.nanmax(r.arr["T"]), 12))
            o += [f"*MATERIAL, NAME=M{i}", "*ELASTIC"] + [f"{v('E', t) / 1e6:.9g}, {v('nu', t):.9g}, {t:.6g}" for t in Ts] + [f"*EXPANSION, ZERO={Tref:.6g}"] + [f"{v('alpha', t):.9g}, {t:.6g}" for t in Ts] + [f"*SHELL SECTION, ELSET=R{i}, MATERIAL=M{i}", f"{float(r.dom[d].get('thickness') or job['thickness']):.9g}"]
        # supports: which nodes lie on which edges
        loc = {(0, 1): 3, (1, 2): 4, (0, 2): 5}; on = {}; sides = {}
        for be in mesh.Elements(BND):
            for el in mesh[be.edges[0]].elements:
                if mesh[el].mat in els: vs = list(mesh[el].vertices); a, b = vs.index(be.vertices[0]), vs.index(be.vertices[1]); t = [node(P[el.nr][k]) for k in (a, loc[(min(a, b), max(a, b))], b)]; on.setdefault(be.mat, set()).update(t); sides.setdefault(be.mat, []).append((t, P[el.nr][[a, loc[(min(a, b), max(a, b))], b]])); break
        near = lambda p: int(np.argmin(np.hypot(*(XY - np.array(p, float)).T))) + 1; hold = {}; keep = lambda n, k, v: hold.setdefault((n, k), v)
        for b in job["bcs"]:
            N = {n for e in b["edges"] for n in on.get(e, ())} | {near(p) for p in b.get("points", [])}; pt = {near(p) for p in b.get("points", [])}
            for n in sorted(N):
                p = XY[n - 1]
                if b["kind"] == "fixed": [keep(n, k, 0.0) for k in ((1, 2, 3) if n in pt else (1, 2, 3, 4, 5))]
                if b["kind"] == "hinge": [keep(n, k, 0.0) for k in ((1, 2, 3) if b.get("inplane") else (3,))]
                if b["kind"] == "displacement": [keep(n, k, r.number(b[c], p)) for k, c in ((1, "ux"), (2, "uy"), (3, "uz")) if b.get(c) is not None]
            if b["kind"] == "roller":
                for e in b["edges"]:
                    ax = r.edge_normal_axis(e)
                    for n in on.get(e, ()): [keep(n, k, 0.0) for k in ((1, 5) if ax == "x" else (2, 4) if ax == "y" else ())]      # a line at an angle can't be written this way
        o.append("*BOUNDARY"); o += [f"{n}, {k}, {k}, {v:.9g}" for (n, k), v in sorted(hold.items())]; warm = heat or job.get("warps")
        if warm: o += ["*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"NALL, {Tref:.9g}, 0"]
        o += [f"*STEP{nl}", "*STATIC"]
        if warm:
            o.append("*TEMPERATURE"); done = set(); TT = r.arr["T"].reshape(-1, 6) if heat else None
            for d in ids:
                g = sum((float(q["dT"]) for q in job.get("warps", []) if d in q["regions"] and not isinstance(q["dT"], list)), 0.0) / float(r.dom[d].get("thickness") or job["thickness"])
                for nr, c, e in els[d]:
                    for j, n in zip((0, 1, 2, 3, 4, 5), [node(p) for p in P[e]]):
                        if n not in done: done.add(n); o.append(f"{n}, {TT[e, j] if heat else Tref:.9g}, {g:.9g}")
        # loads, spread over the nodes the way the shapes of the elements ask for
        F = np.zeros((len(co) + 1, 6)); grav = [*job.get("gravity", (0, 0)), 0.0][:3] if job["physics"].get("weight") else [0.0] * 3; tri = [((.44594849, .44594849), .1116907948), ((.44594849, .1081030182), .1116907948), ((.1081030182, .44594849), .1116907948), ((.0915762135, .0915762135), .0549758718), ((.0915762135, .8168475730), .0549758718), ((.8168475730, .0915762135), .0549758718)]
        for d in ids:
            q = [w["p"] for w in job.get("face", []) if d in w["regions"]]
            if not q and not any(grav): continue
            for nr, c, e in els[d]:
                p = P[e]; n = [node(k) for k in p]
                for (a, b), wt in tri:
                    c_ = 1 - a - b; N = np.array([a * (2 * a - 1), b * (2 * b - 1), c_ * (2 * c_ - 1), 4 * a * b, 4 * b * c_, 4 * a * c_]); da = np.array([4 * a - 1, 0, 1 - 4 * c_, 4 * b, -4 * b, 4 * (c_ - a)]); db = np.array([0, 4 * b - 1, 1 - 4 * c_, 4 * a, 4 * (c_ - b), -4 * a]); x_ = N @ p; J = np.stack([da, db]) @ p * MM; dA = abs(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) * wt; m = at(self.mass, x_ * MM) if any(grav) else 0
                    for k, f in enumerate((m * grav[0], m * grav[1], m * grav[2] + sum(r.number(v, x_) for v in q))): F[n, k] += N * f * dA
        for b in job["bcs"]:
            if b["kind"] not in ("pressure", "traction", "force", "moment"): continue
            L = sum(reach(p) for e in b["edges"] for _, p in sides.get(e, [])) * MM
            for e in b["edges"]:
                h = min(float(r.dom[d].get("thickness") or job["thickness"]) for d in r.edge_sides(e) & set(ids)) * MM
                for n, p in sides.get(e, []):
                    for g, wt in ((-.7745966692, 5 / 9), (0, 8 / 9), (.7745966692, 5 / 9)):
                        N = np.array([g * (g - 1) / 2, 1 - g * g, g * (g + 1) / 2]); T = np.array([g - .5, -2 * g, g + .5]) @ p * MM; x_ = N @ p; l = np.hypot(*T); out = self.out(e, x_, T / l); w = l * wt
                        f = {"pressure": lambda: (*(-r.number(b["p"], x_) * h * out), 0, 0, 0), "traction": lambda: (r.number(b["tx"], x_) * h, r.number(b["ty"], x_) * h, r.number(b["tz"], x_) * h if b.get("tz") is not None else 0, 0, 0), "force": lambda: (float(b["Fx"]) / L, float(b["Fy"]) / L, float(b.get("Fz") or 0) / L, 0, 0), "moment": lambda: (0, 0, 0, -float(b["M"]) / L * out[1], float(b["M"]) / L * out[0])}[b["kind"]]()
                        for k, v in enumerate(f): F[n, k] += N * v * w * (1e3 if k > 2 else 1)
            for p in b.get("points", []) if b["kind"] == "force" else []: F[near(p), :3] += np.array([float(b["Fx"]), float(b["Fy"]), float(b.get("Fz") or 0)]) / len(b["points"])
        nz = [(n, k) for n in range(1, len(co) + 1) for k in range(5) if abs(F[n, k]) > 1e-12 * max(np.abs(F).max(), 1e-300)]
        if nz: o.append("*CLOAD"); o += [f"{n}, {k + 1}, {F[n, k]:.9g}" for n, k in nz]
        if job.get("beds") or r.bcs("spring"): o.insert(2, "** The soft supports of this model are left out: add springs to match them.")
        return "\n".join(o + ["*NODE PRINT, NSET=NALL", "U", "*NODE FILE, OUTPUT=3D", "U", "*EL FILE, OUTPUT=3D", "S", "*END STEP", ""])

    def out(self, e, p, t):
        """The direction that points away from the plate at a spot on its edge."""
        n = np.array([t[1], -t[0]]); s = 1e-3 * np.ptp(self.r.P, 0).max()
        for k in (1, -1):
            try: m = self.r.mesh(*((p - k * s * n) * MM)); ok = self.r.mesh[ElementId(VOL, m.nr)].mat in self.r.solids
            except Exception: ok = False
            if ok: return k * n
        return n

    def shapes(self, freq, buck, count):
        """Natural frequencies and buckling. Out of the page and within it together, so that a plate that is stretched, squeezed or bulged is judged as it stands."""
        import modes; from modes import Sparse, lowest, combine, starts, spread
        r = self.r; X, D = self.X, r.mats(r.solids); nu, nv, o, n = self.at["u"].stop, r.mesh.nv, self.at["w"].start, X.ndof; free = r.sfree.copy(); tied = (~free[:nu]).any() or any(k < 2 for _, _, k, _, _, _, _ in r.held) or r.bcs("spring"); alone = not tied and not (r.big and r.loaded)      # a plate that nothing holds in the page has its bending to itself
        free[:nu] &= not alone; idx = np.flatnonzero(free); (u, w, t), (v, s, e) = X.TnT(); comp = np.concatenate([np.full(k, c) for c, k in enumerate((nu // 2, nu // 2, self.at["w"].stop - o, (n - self.at["t"].start) // 2, (n - self.at["t"].start) // 2))]); st = starts(self.xy[idx], comp[idx], 3); out, factor = {}, None
        B = lambda f: BilinearForm(f).Assemble().mat; none = self.nothing((u, w, t), (v, s, e)) * dx(definedon=D); room = Sparse(r.Kmat.CreateMatrix(), idx, self.xy)
        inert = self.mass * (InnerProduct(u, v) + w * s + r.w ** 2 / 12 * InnerProduct(t, e)); M = B(inert * dx(definedon=D) + none); Ms = Sparse(M, idx)
        if r.loaded and not r.big and not self.quiet:
            a = self.sm; S = r.w * CF((a[0], a[2], a[2], a[1]), dims=(2, 2)); G = B((InnerProduct(S * grad(w), grad(s)) + InnerProduct(Grad(u) * S, Grad(v)) + r.w ** 2 / 12 * InnerProduct(Grad(t) * S, Grad(e))) * dx(definedon=D) + none); Gs = Sparse(G, idx)
            combine(room.mat, [(1, r.Kmat)]); room.new = True; m, Z = lowest(room.solve, lambda q: -Gs(q), st, count + 1, tol=1e-7, least=1e-4); ok = np.flatnonzero(m > 1e-4 * np.abs(m).max()) if len(m) and np.abs(m).max() > 1e-12 else []; factor = float(1 / m[ok[0]]) if len(ok) else math.inf
            if buck: out["buckling"] = [dict(value=float(1 / m[i]), shape=Z[:, i]) for i in ok[:count]]
        elif buck and r.loaded and not r.big: factor = math.inf; out["buckling"] = []
        if freq:
            L = np.ptp(self.xy, 0).max(); s_ = self.D / max(float(Integrate(self.mass * dx(definedon=D), r.mesh)), 1e-30) / L ** 2; use = factor is not None and 1 < factor < math.inf or factor is math.inf and not self.quiet      # a tiny shift keeps the equations solvable for a plate that floats freely or nearly so
            combine(room.mat, [(1, r.Kmat), (s_, M)] + ([(1, G)] if use else [])); room.new = True; rigid = 3 * len(r.bodies(r.solids)) * (bool(r.floating) + (not alone and not tied)); m, Z = lowest(room.solve, Ms, st, count + 1 + rigid, tol=1e-8); lam = 1 / m - s_; keep = np.flatnonzero(lam > 1e-4 * s_)[:count]; one = np.zeros((3, n))
            for k, a in enumerate((0, nu // 2, o)): one[k, a:a + nv] = 1
            full = Sparse(M, np.arange(n)); mass = float(one[2] @ full(one[2][:, None])[:, 0]); part = lambda q: [float(a) ** 2 / mass for a in one @ full(spread(q["shape"], idx, n)[:, None])[:, 0]]
            out["frequencies"] = [dict(value=math.sqrt(lam[i]) / 2 / math.pi, shape=Z[:, i] / math.sqrt(Z[:, i] @ Ms(Z[:, [i]])[:, 0])) for i in keep]; out["counted"] = "loads" if use or r.big and r.loaded else "beyond" if factor is not None and factor <= 1 else "none"
            for q in out["frequencies"]: q["share"] = part(q)
        if factor is not None: out["factor"] = factor
        out.update(unloaded=not r.loaded, floating=bool(r.floating))
        for q in out.get("frequencies", []) + out.get("buckling", []): g = GridFunction(X); g.vec.FV().NumPy()[:] = spread(q.pop("shape"), idx, n); q["cf"] = CF((g.components[0][0], g.components[0][1], g.components[1])); q["own"] = g
        return out

    def top_h(self): return max(float(d.get("thickness") or self.r.job["thickness"]) for i, d in self.r.dom.items() if i in self.r.solids) * MM
    def area(self, ids): return float(Integrate(CF(1) * dx(definedon=self.r.mats(ids)), self.r.mesh))

    def inertia(self, u, v):
        """What its mass resists: moving out of the page, tilting, and moving within the page where that takes part."""
        r = self.r; (a, w, t), (b, s, e) = u, v; q = self.mass * w * s + self.mass * r.w ** 2 / 12 * InnerProduct(t, e); return q if self.quiet else q + self.mass * InnerProduct(a, b)

    def nothing(self, a, b):      # adds nothing, but gives every matrix the same places
        (u, w, t), (v, s, e) = a, b; return 0 * (InnerProduct(Grad(u), Grad(v)) + grad(w) * grad(s) + InnerProduct(Grad(t), Grad(e)) + u * e + v * t + w * (v[0] + e[0]) + s * (u[0] + t[0]))

    def unheld(self, free, pen):
        """Ways a piece of the plate can still move out of the page: as a whole, or by tipping over."""
        r = self.r; mesh = r.mesh; P = np.array([p.point for p in mesh.vertices]); nu, nw = self.at["w"].start, self.at["t"].start; fw, ft = free[nu:nu + mesh.nv], [free[a:a + mesh.nv] for a in (nw, nw + (len(free) - nw) // 2)]; beds = {d for q in r.job.get("beds", []) for d in q["regions"]}; springs = r.edges_of("spring")
        for ids in r.bodies(r.solids):
            I = np.unique([v.nr for e in mesh.Elements(VOL) if e.mat in ids for v in e.vertices]); q = P[I]; o = q.mean(0); L = np.ptp(q, 0).max(); X = (q - o) / L; one = np.ones(len(I)); full = np.c_[one, X]
            rows = [np.zeros((0, 3)), full[~fw[I]], np.eye(3)[[1]] if (~ft[0][I]).any() else np.zeros((0, 3)), np.eye(3)[[2]] if (~ft[1][I]).any() else np.zeros((0, 3))]
            if beds & set(ids): rows.append(full)
            for _, p, k, _, _, _, _ in r.held:
                c = np.array(p) * MM
                if k == 2 and np.hypot(*(P[I] - c).T).min() < L and any(self.inside(c, ids)): rows.append(np.r_[1, (c - o) / L][None])
            for e in springs:
                vs = list({v.nr for el in mesh.Elements(BND) if el.mat == e for v in el.vertices} & set(I.tolist()))
                if vs: rows.append(np.c_[np.ones(len(vs)), (P[vs] - o) / L])
            for e in pen:
                for v_ in {v.nr for el in mesh.Elements(BND) if el.mat == e for v in el.vertices} & set(I.tolist()): rows.append(np.r_[0, r.across(e, P[v_])][None])
            _, sv, Vt = np.linalg.svd(np.vstack([*rows, np.zeros((3, 3))])); null = Vt[sv < 1e-8]
            if len(null):
                far = np.abs(null[:, 0]).max() > .9 and len(null) == 3; what = "move out of the page" if far or len(null) == 1 and abs(null[0, 0]) > .95 else "tip over"
                return EngineError("unsupported", f"{'One of the plates' if len(r.bodies(r.solids)) > 1 else 'The plate'} is free to {what}. Hold more of its edges, or a few points.", at=[float(c) for c in o / MM], regions=ids)

    def inside(self, c, ids):
        try: m = self.r.mesh(float(c[0]), float(c[1])); yield self.r.mesh[ElementId(VOL, m.nr)].mat in ids
        except Exception:
            P = np.array([[self.r.mesh[v].point for v in e.vertices] for e in self.r.mesh.Elements(VOL) if e.mat in ids]); yield bool(np.hypot(*(P.reshape(-1, 2) - c).T).min() < 1e-3 * np.ptp(P.reshape(-1, 2), 0).max())
