"""Natural frequencies and buckling.

Two views of a part:
- In the page: the drawn part vibrates or buckles within its own plane.
- Beams: the drawing is the cross-section of a beam that runs into the page. How the beam moves along its length is
  described by known functions, so the 2D mesh is enough for bending, twisting and thin walls that ripple.

Both come down to K x = c B x for the smallest c. K is the stiffness. For frequencies B is the mass and c the square of
the angular frequency. For buckling B is minus the effect of the stresses and c the number the loads would have to grow by.
"""
import math, time, numpy as np
from ngsolve import *
import engine; from engine import EngineError, DirectSolver, dof_xy, MM

sym = lambda a: (a + np.swapaxes(a, -1, -2)) / 2


# ----------------------------------------------------------------- eigenvalues
class Sparse:
    """A matrix from NGSolve on the free unknowns: multiplies, and factorises once for many solves."""
    def __init__(self, mat, idx, xy=None, ties=None, more=None): self.mat, self.idx, self.new, self.more = mat, idx, True, more; self.a, self.b = mat.CreateRowVector(), mat.CreateColVector(); self.S = DirectSolver(idx, xy, ties) if xy is not None else None
    def __call__(self, X):
        a, b = self.a.FV().NumPy(), self.b.FV().NumPy(); out = np.empty((len(self.idx), X.shape[1])); a[:] = 0
        for i in range(X.shape[1]): a[self.idx] = X[:, i]; self.b.data = self.mat * self.a; out[:, i] = (b + self.more(a) if self.more else b)[self.idx]
        return out
    def solve(self, R):
        out = np.empty_like(R); f = np.zeros(self.mat.height)
        for i in range(R.shape[1]): f[self.idx] = R[:, i]; out[:, i] = self.S.solve(self.mat, f, False) if self.new else self.S.again(f); self.new = False
        return out


def lowest(solve, B, start, want, steps=60, tol=1e-9, least=0.0):
    """The largest m of K^-1 B x = m x, so the smallest c = 1/m, by block Lanczos with everything kept orthogonal in K (which is
    positive definite). A block finds pairs of equal values, as a square bar has. Values below `least` of the largest size don't matter."""
    Q = KQ = H = last = None; R = B(start); p = R.shape[1]; still = 0
    for step in range(steps):
        X, KX = solve(R), R; size = np.einsum("ij,ij->j", X, KX).max()
        if Q is not None:
            for _ in range(2): c = KQ.T @ X; X = X - Q @ c; KX = KX - KQ @ c
        w, v = np.linalg.eigh(sym(X.T @ KX)); ok = w > 1e-18 * max(size, 1e-300)
        if not size > 0 or not ok.any(): break
        T = v[:, ok] / np.sqrt(w[ok]); X, KX = X @ T, KX @ T; R = B(X); n = 0 if Q is None else Q.shape[1]
        Q, KQ = (X, KX) if Q is None else (np.hstack([Q, X]), np.hstack([KQ, KX])); c = Q.T @ R; G = np.empty((Q.shape[1],) * 2); G[:, n:] = c; G[n:, :n] = c[:n].T
        if n: G[:n, :n] = H
        G[n:, n:] = sym(G[n:, n:]); H = G; m, V = np.linalg.eigh(H); m, V = m[::-1], V[:, ::-1]; k = min(want, len(m))
        still = still + 1 if last is not None and len(last) == k == want and np.all(np.abs(m[:k] - last) <= tol * np.abs(m).max()) else 0; last = m[:k].copy()
        if still == 2 or least and step > 9 and m[0] < least * np.abs(m).max(): break
    if H is None: return np.zeros(0), np.zeros((len(start), 0))
    return m[:k], Q @ V[:, :k]


def dense(K, B, vectors=False):
    """The same for small full matrices, or a stack of them: largest m first."""
    d = 1 / np.sqrt(np.maximum(np.einsum("...ii->...i", K), 1e-300)); s = lambda a: a * d[..., None] * d[..., None, :]; L = np.linalg.cholesky(s(K) + 1e-14 * np.eye(K.shape[-1]))
    C = np.linalg.solve(L, np.swapaxes(np.linalg.solve(L, s(B)), -1, -2))
    if not vectors: return np.linalg.eigvalsh(sym(C))[..., ::-1]
    m, v = np.linalg.eigh(sym(C)); return m[::-1], (np.linalg.solve(L.T, v) * d[:, None])[:, ::-1]


def few(K, B, want):
    """The first few of a larger full matrix. The compiled solver takes full matrices too, and is far quicker than numpy is in a browser."""
    n = len(K); d = 1 / np.sqrt(np.maximum(K.diagonal(), 1e-300)); s = lambda a: a * d[:, None] * d; K, B = s(K) + 1e-14 * np.eye(n), s(B); F, p = engine.FAST, np.zeros(n); ok = False
    if F is not None: DirectSolver.last = None; ok = F.pattern(n, np.arange(n + 1, dtype=np.int32) * n, np.tile(np.arange(n, dtype=np.int32), n), p, p.copy(), np.zeros(n, np.uint8)) >= 0
    if ok: v, x = K.ravel().copy(), np.empty(n); ok = 0 <= F.solve(v, np.ones(n), x) < 1e-6
    inv = None if ok else np.linalg.inv(K)
    def solve(R):
        nonlocal inv; X = np.empty_like(R)
        for i in range(R.shape[1] if inv is None else 0):
            b, x = np.ascontiguousarray(R[:, i]), np.empty(n); r = F.again(b, x); X[:, i] = x
            if not 0 <= r < 1e-6: inv = np.linalg.inv(K); break      # nearly singular
        return X if inv is None else inv @ R
    m, X = lowest(solve, lambda q: B @ q, np.random.default_rng(3).normal(size=(n, 4)), min(want, n), 90, 1e-9); return m, X * d[:, None]


def combine(target, parts):
    """target = sum of number x matrix. All come from the same space, so their stored values line up."""
    v = target.AsVector(); v[:] = 0
    for c, m in parts: v.data += float(c) * m.AsVector()
    return target


def starts(xy, comp, n):
    """Smooth starting shapes that hold a bit of every slow movement, plus a little noise so that nothing is left out."""
    X, Y = ((xy - xy.mean(0)) / max(np.ptp(xy, 0).max(), 1e-300)).T; r = np.random.default_rng(7); f = np.stack([X ** 0, X, Y, X * Y, X * X, Y * Y, X ** 3, Y ** 3, X * X * Y, X * Y * Y])
    return np.stack([(r.normal(size=(comp.max() + 1, 10))[comp].T * f).sum(0) + 1e-3 * r.normal(size=len(X)) for _ in range(n)], 1)


def follows(r, b):
    """The edges of a pressure that runs all the way round, or from one held edge to another. Only there does it act like the push of
    a fluid. On the open end of a column it keeps its direction, as someone who presses on the end of a strut means it to."""
    ends = {e: [tuple(np.round(q["pts"][i], 6)) for q in r.seg[e] for i in (0, -1)] for e in r.seg}; held = {p for k in ("fixed", "roller", "displacement") for e in r.edges_of(k) for p in ends[e]}; left, out = set(b["edges"]), []
    while left:
        group, new = set(), {left.pop()}
        while new: group |= new; at = {p for e in new for p in ends[e]}; new = {e for e in left if at & set(ends[e])}; left -= new
        P = [p for e in group for p in ends[e]]; out += list(group) if all(P.count(p) % 2 == 0 or p in held for p in P) else []
    return out


def turning(r, u, v):
    """A pressure stays at right angles to its edge as the edge turns. Leaving that out would put the collapse of a pipe a third too high."""
    n = specialcf.normal(2); t = CF((-n[1], n[0])); f = lambda a, b: b[0] * (Grad(a).Trace() * t)[1] - b[1] * (Grad(a).Trace() * t)[0] + ((b * n) * a[0] / x if r.axi else 0)
    return [(r.expr(b["p"]) * (f(u, v) + f(v, u)) / 2 * r.w * ds(definedon=r.bnd(follows(r, b)))).Compile() for b in r.bcs("pressure") if follows(r, b)]


# -------------------------------------------------------------- shapes in the page
def in_page(r, freq, buck, count):
    """After the structure has been solved, so its stiffness and stresses are known."""
    if r.ties and r.loaded and not r.big: r.ties.lean(r.G["d"].vec.FV().NumPy(), r.raw)
    V, w, D = r.V, r.w, r.mats(r.solids); idx = np.flatnonzero(r.sfree); xy1 = dof_xy(H1(r.mesh, order=2, definedon=D)); xy = np.vstack([xy1, xy1]); h = V.ndof // 2; u, v = V.TnT(); rho = r.prop("rho", r.G.get("T")); out = {}
    B = lambda *f: BilinearForm(sum(f)).Assemble().mat; M = B(rho * InnerProduct(u, v) * w * dx(definedon=D)); tied = r.ties; heavy = (lambda a: tied.times(a, 0, 1)) if tied else None; Ms = Sparse(M, idx, more=heavy); st = starts(xy[idx], np.repeat([0, 1], h)[idx], 3); factor = None; room = Sparse(B(InnerProduct(Grad(u), Grad(v)) * dx(definedon=D)), idx, xy, tied)
    def ready(shift, geo):
        room.new = True
        if tied:
            tied.weigh(1, shift)
            if room.S.fold: room.S.fold.geo = geo
    if r.loaded and not r.big:
        s = r.sig; S = CF((s[0], s[2], s[2], s[1]), dims=(2, 2)); G = B((InnerProduct(Grad(u) * S, Grad(v)) + (s[3] * u[0] * v[0] / x / x if r.axi else 0)) * w * dx(definedon=D), *turning(r, u, v)); Gs = Sparse(G, idx, more=tied and tied.leans)
        combine(room.mat, [(1, r.Kmat)]); ready(0, 0.0); m, X = lowest(room.solve, lambda q: -Gs(q), st, count + 1, tol=1e-7, least=1e-4); ok = np.flatnonzero(m > 1e-4 * np.abs(m).max()) if len(m) else []
        factor = float(1 / m[ok[0]]) if len(ok) else math.inf
        if buck: out["buckling"] = [dict(value=float(1 / m[i]), shape=X[:, i]) for i in ok[:count]]
    if freq:
        s = 1e-4 * r.maxprop("E") / max(r.maxprop("rho"), 1e-30) / np.ptp(xy[idx], 0).max() ** 2; use = factor is not None and factor > 1      # a tiny shift keeps the equations solvable for a part that floats freely or nearly so
        combine(room.mat, [(1, r.Kmat), (s, M)] + ([(1, G)] if use else [])); ready(s, 1.0 if use or r.big else 0.0); more = r.floating and 3 * len(r.bodies(r.solids)); m, X = lowest(room.solve, Ms, st, count + 1 + more, tol=1e-8); lam = 1 / m - s
        if r.pair and not r.floating:      # the pull of a field grows as the part moves towards it, which makes it swing more slowly
            import moving; X = X / np.sqrt(np.einsum("ij,ij->j", X, Ms(X))); lam, Y = np.linalg.eigh(np.diag(lam) - moving.slower(r, np.column_stack([spread(z, idx, V.ndof) for z in X.T]))); X = X @ Y; out["pulled"] = True
        keep = np.flatnonzero(lam > 1e-3 * s)[:count]; one = np.zeros((2, V.ndof))
        for k in (0, 1): one[k, k * h:k * h + r.mesh.nv] = 1
        E = one[:, idx]; full = Sparse(M, np.arange(V.ndof), more=heavy); mass = float(one[0] @ full(one[0][:, None])[:, 0]); part = lambda q: [float(a) ** 2 / mass for a in one @ full(spread(q["shape"], idx, V.ndof)[:, None])[:, 0]]
        out["frequencies"] = [dict(value=math.sqrt(lam[i]) / 2 / math.pi, shape=X[:, i] / math.sqrt(X[:, i] @ Ms(X[:, [i]])[:, 0])) for i in keep]; out["counted"] = "loads" if use or r.big and r.loaded else "beyond" if factor is not None else "none"
        for q in out["frequencies"]: q["share"] = part(q)      # how much of the mass answers when the supports shake sideways, and up and down
    if factor is not None: out["factor"] = factor
    out.update(unloaded=not r.loaded, floating=bool(r.floating))
    for q in out.get("frequencies", []) + out.get("buckling", []): g = GridFunction(V); a = spread(q.pop("shape"), idx, V.ndof); g.vec.FV().NumPy()[:] = a; q["cf"] = g
    return out


def spread(a, idx, n): f = np.zeros(n); f[idx] = a; return f


# ------------------------------------------------------------------------ beams
def places(H):
    """Where every unknown sits, for shape functions of any order."""
    u, v = H.TnT(); d = [BilinearForm(c * u * v * dx, diagonal=True).Assemble().mat.AsVector().FV().NumPy().copy() for c in (CF(1), x, y)]; d[0][d[0] == 0] = 1; return np.c_[d[1] / d[0], d[2] / d[0]]


ENDS = {"pp": (0, 0), "ff": (1, 1), "fp": (1, 0), "fc": (1, 2), "free": (2, 2)}      # each end: 0 pinned, 1 fixed, 2 free
P_ = np.polynomial.legendre.Legendre


class Beam:
    """The drawing is the section, x and y in the page; z runs along the beam. Everything starts from waves: sideways movement as sin kz and
    movement along the beam as cos kz solve the 3D equations exactly for a beam with pinned ends, one half wave of length pi/k at a time.
    A few section shapes taken from such waves, and those of simple beam theory, then stand in for the whole section."""
    def __init__(self, r):
        self.r, self.mesh, self.D = r, r.mesh, r.mats(r.solids); J = self.J = r.job.get("beam") or {}; self.L = r.job["thickness"] * MM; self.ends = J.get("ends", "pp"); T = r.G.get("T"); p = self.p = 3
        if len(r.bodies(r.solids)) > 1: raise EngineError("beam", "The section is in separate pieces. A beam needs one connected section.")
        self.E, self.nu, self.rho = r.prop("E", T), r.prop("nu", T), r.prop("rho", T); self.mu = self.E / 2 / (1 + self.nu); self.la = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu)) + 1e-12 * self.E
        self.heat = self.E * r.prop("alpha", T) / (1 - 2 * self.nu) * (T - float(r.job.get("Tref", 20))) if T is not None else None
        on = lambda k: [e for e in r.edges_of(k) if r.edge_sides(e) & set(r.solids)]; fx, fy, self.roll, self.bed = on("fixed"), on("fixed"), [], r.bcs("spring")      # edges held along the whole beam. They can still slide lengthways
        for e in on("roller"): ax = r.edge_normal_axis(e); (fx if ax == "x" else fy if ax == "y" else self.roll).append(e)
        for b in r.bcs("displacement"): fx += b["edges"] if b.get("ux") is not None else []; fy += b["edges"] if b.get("uy") is not None else []
        if any(b.get(k) not in (None, 0) for b in r.bcs("displacement") for k in ("ux", "uy")): raise EngineError("beam", "On a beam's section, Set movement can only hold an edge still. Use 0, or leave the direction blank.")
        self.fx, self.fy = "|".join(fx) or "__none__", "|".join(fy) or "__none__"
        self.H = H1(self.mesh, order=p, definedon=self.D); self.n = self.H.ndof; self.xy = places(self.H); self.used = np.array(list(self.H.GetDofs(self.D)), bool); self.Hx, self.Hy = (H1(self.mesh, order=p, definedon=self.D, dirichlet=q) for q in (self.fx, self.fy)); self.free = np.hstack([np.array(list(q.FreeDofs()), bool) & self.used for q in (self.Hx, self.Hy)])
        self.I = lambda f: Integrate(f * dx(definedon=self.D), self.mesh); self.form = lambda *f: BilinearForm(sum(f)).Assemble().mat; self.m = dx(definedon=self.D)
        nv = self.mesh.nv; self.P = np.array([v.point for v in self.mesh.vertices]); q = self.P[self.used[:nv]]; self.size = np.ptp(q, 0).max(); outer = [e for e in r.seg if len(r.edge_sides(e) & set(r.solids)) == 1]; self.wall = 2 * self.I(CF(1)) / Integrate(CF(1) * ds(definedon=r.bnd(outer)), self.mesh)      # typical wall thickness

    # the section itself ------------------------------------------------------
    def section(self):
        """Area, centre, bending and twisting stiffness, shear centre. Where materials differ, the stiffer one counts for more."""
        I, E, mu, m = self.I, self.E, self.mu, self.m; A, EA, mass = I(CF(1)), I(E), I(self.rho); self.cx, self.cy = cx, cy = I(E * x) / EA, I(E * y) / EA; X, Y = self.X, self.Y = x - cx, y - cy; Exx, Eyy, Exy = I(E * Y * Y), I(E * X * X), I(E * X * Y)
        p, q = self.H.TnT(); idx = np.flatnonzero(self.used)[1:]; self.warp = g = GridFunction(self.H); v = np.zeros(self.n)      # Saint-Venant's warping
        v[idx] = DirectSolver(idx, self.xy).solve(self.form(mu * grad(p) * grad(q) * m), LinearForm(mu * (Y * grad(q)[0] - X * grad(q)[1]) * m).Assemble().vec.FV().NumPy()); g.vec.FV().NumPy()[:] = v
        GJ = I(mu * ((grad(g)[0] - Y) ** 2 + (grad(g)[1] + X) ** 2)); sx, sy = np.linalg.solve([[Exy, -Eyy], [Exx, -Exy]], [-I(E * g * X), -I(E * g * Y)])      # the point about which twisting causes no bending
        om = g - sy * X + sx * Y; om = om - I(E * om) / EA; E0 = EA / A; df, mean = math.hypot((Exx - Eyy) / 2, Exy), (Exx + Eyy) / 2; self.shear = (sx, sy); self.stiff = dict(EA=EA, EIx=Exx, EIy=Eyy, EI1=mean + df, EI2=mean - df, GJ=GJ)
        cap = self.capacity = I(self.r.prop("yield", None, 0)) if all(self.r.dom[d]["mat"].get("yield") for d in self.r.solids) else None
        return dict(area=A, mass=mass, cx=cx / MM, cy=cy / MM, sx=(cx + sx) / MM, sy=(cy + sy) / MM, Ix=Exx / E0, Iy=Eyy / E0, I1=(mean + df) / E0, I2=(mean - df) / E0, angle=math.degrees(.5 * math.atan2(-2 * Exy, Exx - Eyy)) if df > 1e-6 * mean else None, J=GJ / (I(mu) / A), Cw=I(E * om * om) / E0, squash=cap, mixed=len({repr(self.r.dom[d]["mat"].get("E")) for d in self.r.solids}) > 1)

    # what the loads do to it ---------------------------------------------------
    def supports(self, u, v):
        n = specialcf.normal(2); on = lambda es: ds(definedon=self.r.bnd(es)); out = [self.r.expr(b["k"]) * InnerProduct(u, v) * on(b["edges"]) for b in self.bed]
        return out + ([1e4 * self.r.maxprop("E") / specialcf.mesh_size * (u * n) * (v * n) * on(self.roll)] if self.roll else [])

    def stress(self):
        """Push and bending spread over the section so that flat slices stay flat. Loads on its edges and heat add stresses in the page."""
        r, m, L, I, la, mu = self.r, self.m, self.L, self.I, self.la, self.mu; V = VectorH1(self.mesh, order=self.p, definedon=self.D, dirichletx=self.fx, dirichlety=self.fy); u, v = V.TnT(); n = specialcf.normal(2); e = lambda q: (Grad(q) + Grad(q).trans) / 2; h, nv = self.n, self.mesh.nv; fv = np.zeros(2 * h)
        def load(f): return LinearForm(f).Assemble().vec.FV().NumPy().copy()
        for k in ("pressure", "traction", "force"):
            for b in r.bcs(k): fv += load((-r.expr(b["p"]) * (v * n) if k == "pressure" else r.expr(b["tx"]) * v[0] + r.expr(b["ty"]) * v[1] if k == "traction" else (r.expr(b["Fx"]) * v[0] + r.expr(b["Fy"]) * v[1]) / r.edge_len(b["edges"])) * ds(definedon=r.bnd(b["edges"])))
        loads = bool(np.abs(fv).any()); one = self.used[:nv] * 1.0; P = self.P - [self.cx, self.cy]; rigid = np.zeros((3, 2 * h)); rigid[0, :nv] = one; rigid[1, h:h + nv] = one; rigid[2, :nv], rigid[2, h:h + nv] = -P[:, 1] * one, P[:, 0] * one
        free = self.free.copy()
        rows = [(rigid[:, :nv] * one)[:, ~free[:nv]].T, (rigid[:, h:h + nv] * one)[:, ~free[h:h + nv]].T]; to = lambda es: np.unique([v.nr for q in r.bnd(es).Elements() for v in q.vertices]).astype(int)      # which ways the held edges leave the section free to move
        for b in self.bed: q = to(b["edges"]); rows += [rigid[:, q].T, rigid[:, h + q].T]
        for f in self.roll: q = to([f]); a, b = np.array(r.seg[f][0]["pts"][0]), np.array(r.seg[f][0]["pts"][-1]); a = b - a; a = a / np.linalg.norm(a); rows.append((rigid[:, q] * a[1] - rigid[:, h + q] * a[0]).T)
        k = np.array([1, 1, 1 / self.size]); _, sv, Vt = np.linalg.svd(np.vstack(rows + [np.zeros((3, 3))]) * k); loose = Vt[sv < 1e-8] * k; self.held = not len(loose) == 3
        if len(loose):
            if loads and np.abs(loose @ (rigid @ fv)).max() > 1e-6 * np.abs(fv).sum(): raise EngineError("beam", "The loads on the section don't cancel out, so they would push the beam sideways. Hold an edge along its length, or give the bending they cause as a bending moment.")
        if len(loose) == 3:
            c = np.flatnonzero(one); a = c[np.argmin(P[c].sum(1))]; b = c[np.argmax(((P[c] - P[a]) ** 2).sum(1))]; free[[a, h + a, b if abs(P[b, 1] - P[a, 1]) > abs(P[b, 0] - P[a, 0]) else h + b]] = False      # nothing pulls on these three
        if self.heat is not None: fv += load(self.heat * div(v) * m)
        K = Sparse(self.form((la * div(u) * div(v) + 2 * mu * InnerProduct(e(u), e(v))) * m, *self.supports(u, v), *[1e-9 * r.maxprop("E") / self.size ** 2 * InnerProduct(u, v) * m] * (0 < len(loose) < 3)), np.flatnonzero(free), np.vstack([self.xy] * 2)); S = (CF(1), self.Y, self.X); cols = np.stack([fv] + [load(-la * s * div(v) * m) for s in S], 1); X = np.zeros_like(cols); X[free] = K.solve(cols[free]); self.relax = X[:, 1:]; g = [GridFunction(V) for _ in range(4)]
        for q, c in zip(g, X.T): q.vec.FV().NumPy()[:] = c
        zz = [la * div(g[0]) - (self.heat if self.heat is not None else 0)] + [la * div(q) + (la + 2 * mu) * s for q, s in zip(g[1:], S)]; R = np.array([[I(z * t) for z in zz] for t in S]); N, Mx, My = (float(self.J.get(k) or 0) for k in ("N", "Mx", "My"))
        self.loaded = bool(N or Mx or My or np.abs(fv).any()); self.only = not (Mx or My or np.abs(fv).any()); N = N if self.loaded else 1.0; self.N = N      # with no load at all, a push of one newton tells how much the beam can take
        c = np.linalg.solve(R[:, 1:], [-N, -Mx, -My] - R[:, 0]); d = GridFunction(V); a = X @ np.r_[1, c]
        if len(loose): q = loose @ rigid; q = q[:, np.r_[0:nv, h:h + nv]].T; w = np.linalg.lstsq(q, np.r_[a[:nv], a[h:h + nv]] * np.r_[one, one], rcond=None)[0]; a = a - w @ (loose @ rigid)      # shown without drifting or turning
        d.vec.FV().NumPy()[:] = a; ez = sum((float(k) * s for k, s in zip(c, S)), CF(0)); t = la * (div(d) + ez) - (self.heat if self.heat is not None else 0); q = e(d); self.sig = CF((t + 2 * mu * q[0, 0], t + 2 * mu * q[1, 1], 2 * mu * q[0, 1], t + 2 * mu * ez)); self.V, self.d, self.rigid = V, d, rigid

    # waves ---------------------------------------------------------------------
    def matrices(self):
        """K(k) = A0 + k (As + Al) + k^2 A2, and the effect of the stresses G(k) = G0 + k G1 + k^2 G2."""
        la, mu, m, s, g = self.la, self.mu, self.m, self.sig, grad; X = FESpace([self.Hx, self.Hy, self.H]); (U, V, W), (u, v, w) = X.TnT(); self.idx = np.flatnonzero(np.r_[self.free, self.used]); self.XY = np.vstack([self.xy] * 3); B = self.form; n = specialcf.normal(2); t = (-n[1], n[0])
        a, b = g(U)[0] + g(V)[1], g(u)[0] + g(v)[1]; dot = lambda p, q: p[0] * q[0] + p[1] * q[1]; S = lambda p: (s[0] * p[0] + s[2] * p[1], s[2] * p[0] + s[1] * p[1]); tr = lambda q: dot(g(q).Trace(), t); f = lambda A, C: C[0] * tr(A[1]) - C[1] * tr(A[0]); push = [(self.r.expr(q["p"]), ds(definedon=self.r.bnd(follows(self.r, q)))) for q in self.r.bcs("pressure") if follows(self.r, q)]
        self.A = dict(A0=B((la * a * b + 2 * mu * (g(U)[0] * g(u)[0] + g(V)[1] * g(v)[1]) + mu * (g(U)[1] + g(V)[0]) * (g(u)[1] + g(v)[0]) + mu * dot(g(W), g(w))) * m, *self.supports(CF((U, V)), CF((u, v)))), As=B(mu * (U * g(w)[0] + V * g(w)[1] + g(W)[0] * u + g(W)[1] * v) * m), Al=B(-la * (a * w + W * b) * m), A2=B((mu * (U * u + V * v) + (la + 2 * mu) * W * w) * m), M=B(self.rho * (U * u + V * v + W * w) * m),
            G0=B(sum(dot(S(g(p)), g(q)) for p, q in ((U, u), (V, v), (W, w))) * m, *[p * (f((U, V), (u, v)) + f((u, v), (U, V))) / 2 * d for p, d in push]), G1=B(CF(1e-200) * U * w * m, *[-p * (W * dot((u, v), n) + w * dot((U, V), n)) * d for p, d in push]), G2=B(s[3] * (U * u + V * v + W * w) * m))
        one = B(sum(p * q + p.Deriv() * q.Deriv() for p, q in ((U, u), (V, v), (W, w))) * m + sum(p * q for p in (U, V, W) for q in (u, v, w)) * m); self.room, self.room2 = Sparse(one, self.idx, self.XY), Sparse(one.CreateMatrix(), self.idx); self.Ms = Sparse(self.A["M"], self.idx); u, v = self.H.TnT(); self.mass = Sparse(BilinearForm(u * v * m).Assemble().mat, np.arange(self.n)); self.first = starts(self.XY[self.idx], np.repeat([0, 1, 2], self.n)[self.idx], 4)

    def wave(self, k):
        """The slowest vibrations and lowest buckling loads of an endless beam in waves of this length, from the whole mesh."""
        A, room = self.A, self.room; combine(room.mat, [(1, A["A0"]), (k, A["As"]), (k, A["Al"]), (k * k, A["A2"])]); room.new = True; combine(self.room2.mat, [(1, A["G0"]), (k, A["G1"]), (k * k, A["G2"])])
        a, X = lowest(room.solve, self.Ms, self.first, 4, 20, 1e-6); b, Y = lowest(room.solve, lambda q: -self.room2(q), self.first, 4, 20, 1e-6, 1e-4); return a, b, np.hstack([X, Y])

    def shapes(self):
        """Section shapes that stand in for the whole mesh. More are added until they agree with it wherever ripples come easiest."""
        n, d = self.n, self.used; t = time.time(); one = np.zeros(n); one[:self.mesh.nv] = d[:self.mesh.nv]
        def put(cf): q = GridFunction(self.H); q.Set(cf, definedon=self.D); return q.vec.FV().NumPy() * d
        px, py = put(self.X), put(self.Y); om = self.warp.vec.FV().NumPy() * d; f = self.free; z = 0 * one; self.basic = (np.stack([np.r_[one, z], np.r_[z, one], np.r_[-py, px], *self.relax.T, self.swell(om)], 1) * f[:, None], np.stack([one, px, py, om], 1)); self.U, self.W = [self.basic[0]], [self.basic[1]]
        lo, hi = max(min(3 * self.wall, self.size), .02 * self.size), max(10 * self.size, 30 * self.wall); self.span = lo, hi; ks = list(math.pi / np.geomspace(hi, lo, 5)); c = self.count * math.pi / self.L; done = []
        for turn in range(4):
            worst = 0.0
            for k in ks + ([c] if not turn and math.pi / hi < c < math.pi / lo else []):
                a, b, X = self.wave(k); done.append(k); F = np.zeros((3 * n, X.shape[1])); F[self.idx] = X; self.U.append(F[:2 * n]); self.W.append(F[2 * n:])
                if turn: worst = max(worst, abs(b[0] / dense(self.at(np.array([k])), -self.at(np.array([k]), "G"))[0, 0] - 1))
            self.reduce(); grid = math.pi / np.geomspace(lo, hi, 80); m = dense(self.at(grid), -self.at(grid, "G"))[:, 0]; top = [i for i in range(1, 79) if m[i] > m[i - 1] and m[i] >= m[i + 1] and m[i] > 0]; ks = [grid[i] for i in top if min(abs(math.log(grid[i] / k)) for k in done) > .03]
            if turn and worst < 2e-3 or not ks: break
        self.waves = len(done); self.easy = [float(math.pi / grid[i]) for i in top]; self.sig_ = (math.pi / grid, m); self.r.tick("section shapes", t)

    def swell(self, om):      # how the section thins and thickens where twisting stretches it lengthways
        u, v = self.V.TnT(); e = lambda q: (Grad(q) + Grad(q).trans) / 2; g = GridFunction(self.H); g.vec.FV().NumPy()[:] = om; f = LinearForm(-self.la * g * div(v) * self.m).Assemble().vec.FV().NumPy(); eps = 1e-7 * self.r.maxprop("E") / self.size ** 2; idx = np.flatnonzero(self.free); o = np.zeros(2 * self.n)
        o[idx] = Sparse(self.form((self.la * div(u) * div(v) + 2 * self.mu * InnerProduct(e(u), e(v)) + eps * InnerProduct(u, v)) * self.m), idx, np.vstack([self.xy] * 2)).solve(f[idx][:, None])[:, 0]; return o

    def reduce(self, basic=False):
        n = self.n; M = self.mass; M2 = lambda F: np.vstack([M(F[:n]), M(F[n:])])
        def tidy(F, M, first=None, least=1e-13):      # independent shapes only. Each counts the same however small: slight thinning matters as much as a large swing
            if first is not None: F = F / np.sqrt(np.maximum(np.einsum("ij,ij->j", F, M(F)), 1e-300)); F = F - first @ (M(first).T @ F); F = F - first @ (M(first).T @ F); F = F[:, np.einsum("ij,ij->j", F, M(F)) > 1e-12]
            MF = M(F); s = np.sqrt(np.einsum("ij,ij->j", F, MF)); ok = s > 1e-12 * s.max(); F, MF = F[:, ok] / s[ok], MF[:, ok] / s[ok]; w, v = np.linalg.eigh(sym(F.T @ MF)); ok = w > least * w.max(); F = F @ (v[:, ok] / np.sqrt(w[ok]))[:, ::-1]; return F if first is None else np.hstack([first, F])
        U, W = (tidy(q[0], m) for q, m in ((self.U, M2), (self.W, M)))      # those of beam theory are kept exactly: long beams depend on them
        if not basic: U, W = tidy(np.hstack(self.U[1:]), M2, U, 1e-9), tidy(np.hstack(self.W[1:]), M, W, 1e-9)
        nu, nw = U.shape[1], W.shape[1]; F = np.zeros((3 * n, nu + nw)); F[:2 * n, :nu] = U; F[2 * n:, nu:] = W; al = np.arange(3 * n); q = {k: sym(F.T @ Sparse(m, al)(F)) for k, m in self.A.items()}; q["nu"] = nu
        if basic: return q
        self.q, self.Us, self.Ws = q, U, W; B = self.basic[0][:, :3]; self.R = np.linalg.qr(U.T @ M2(B))[0]; self.S = U.T @ M2(B)      # sliding and turning as a whole, in terms of the shapes

    def at(self, k, what="K", q=None):
        q = q or self.q; k = np.atleast_1d(k)[:, None, None]; return q["A0"] + k * (q["As"] + q["Al"]) + k * k * q["A2"] if what == "K" else q["G0"] + k * q["G1"] + k * k * q["G2"]

    # the whole beam ------------------------------------------------------------
    def along(self, ends, L, many):
        """Smooth functions along the beam for sideways movement (Y) and movement along it (Z), with slopes, on Gauss points."""
        s, g = np.polynomial.legendre.leggauss(many + 6); s, g = (s + 1) / 2, g / 2; a, b = ENDS[ends]; e = np.polynomial.Polynomial
        def make(zero0, zero1, orders):
            f = (e([0, 1]) if zero0 else e([1.0])) * (e([1, -1]) if zero1 else e([1.0])); q = [P_.basis(j, domain=[0, 1]) for j in range(orders)]; F = np.array([f(s) * p(s) for p in q]); dF = np.array([f.deriv()(s) * p(s) + f(s) * p.deriv()(s) for p in q]); w, v = np.linalg.eigh((F * g) @ F.T); T = (v / np.sqrt(w)).T
            return T @ F, T @ dF / L, lambda z: T @ np.array([f(z) * p(z) for p in q])
        Y, dY, fy = make(a < 2, b < 2, many); Z, dZ, fz = make(a == 1, b == 1, many); I = lambda p, q: (p * g * L) @ q.T; return I(Y, Y), I(dY, dY), I(Y, dZ), I(dY, Z), I(Z, Z), I(dZ, dZ), fy, fz, g @ Y.T

    def join(self, q, f):
        """Stiffness, mass and stress effect of the whole beam: section shapes times functions along it."""
        YY, YdY, YZ, dYZ, ZZ, ZdZ = f[:6]; nu = q["nu"]; u, w = slice(0, nu), slice(nu, None); k = np.kron
        def put(uu, ww, uw=None): z = np.zeros((len(uu), len(ww))) if uw is None else uw; return np.block([[uu, z], [z.T, ww]])
        return (put(k(q["A0"][u, u], YY) + k(q["A2"][u, u], YdY), k(q["A0"][w, w], ZZ) + k(q["A2"][w, w], ZdZ), k(q["As"][u, w], dYZ) - k(q["Al"][u, w], YZ)), put(k(q["M"][u, u], YY), k(q["M"][w, w], ZZ)),
                put(k(q["G0"][u, u], YY) + k(q["G2"][u, u], YdY), k(q["G0"][w, w], ZZ) + k(q["G2"][w, w], ZdZ), -k(q["G1"][u, w], YZ)))

    def plate(self, f, many):
        """Whatever pushes on the free end of a cantilever keeps the shape of the section there: that end can move and turn, but not ripple.
        Seen in the right terms that is leaving some unknowns out: section shapes sorted into whole movements and the rest, and
        functions along the beam of which only the first reaches the end."""
        nu = self.q["nu"]; Q = np.linalg.qr(np.hstack([self.S, np.eye(nu)]))[0]; e = f[6](np.array([1.0]))[:, 0]; R = np.linalg.svd(e[None])[2]; q = {"nu": nu}
        for k in ("A0", "As", "Al", "A2", "M", "G0", "G1", "G2"): a = self.q[k].copy(); a[:nu] = Q.T @ a[:nu]; a[:, :nu] = a[:, :nu] @ Q; q[k] = a
        g = (R @ f[0] @ R.T, R @ f[1] @ R.T, R @ f[2], R @ f[3], f[4], f[5], lambda z: R @ f[6](z), f[7]); keep = np.ones((len(q["A0"]), many), bool); keep[3:nu, 0] = False; return q, g, Q, np.flatnonzero(keep)

    def modes(self, what, count):
        """The lowest few. Pinned ends: one wave at a time, exact. Other ends: a mix of smooth functions, plus short ripples, which hardly notice how the ends are held."""
        L, nu, out = self.L, self.q["nu"], []; push = self.loaded and what == "f" and self.grip > 1; s = np.linspace(0, 1, 401)
        def wave(n):
            K = self.at(n * math.pi / L) + (self.at(n * math.pi / L, "G") if push else 0); m, X = dense(K[0], self.q["M"] if what == "f" else -self.at(n * math.pi / L, "G")[0], True)
            return [dict(m=float(m[i]), u=X[:nu, i], w=X[nu:, i], n=int(n)) for i in range(min(len(m), count + 1)) if m[i] > 1e-9 * abs(m[0])]
        if self.ends == "pp":
            top = max(count, int(L / self.span[0]) if what == "b" else count); N = np.arange(1, top + 1)
            if what == "b" and top > 60: N = np.unique(np.r_[1:21, [int(max(1, round(L / e))) + d for e in self.easy for d in (-1, 0, 1)], np.geomspace(20, top, 25).astype(int)]); N = N[N > 0]
            for n in N: out += wave(n)
        else:
            many = count + 8; f = self.along(self.ends, L, many); q, Q = self.q, None; size = .03 * self.r.maxprop("E") * self.size ** 2 / max(self.r.maxprop("rho"), 1e-30) / L ** 4 if self.ends == "free" else 0
            if what == "b" and self.ends == "fc" and not self.J.get("loose"): q, f, Q, some = self.plate(f, many)
            K, M, G = self.join(q, f); K, B = K + (G if push else 0) + (size * M if size else 0), M if what == "f" else -G
            if Q is not None: X = np.zeros((len(K), count + 7)); K, B = K[some][:, some], B[some][:, some]; m, Y = few(K, B, count + 7); X = X[:, :len(m)]; X[some] = Y
            else: m, X = few(K, B, count + 7)
            i = np.flatnonzero(m > 1e-9 * np.abs(m).max(initial=0)); m = m[i]; X = X[:, i]
            if size: lam = 1 / m - size; i = lam > .02 * size; m, X = 1 / lam[i], X[:, i]
            out = [dict(m=float(a), C=(c[:nu * many].reshape(nu, many) if Q is None else Q @ c[:nu * many].reshape(nu, many), c[nu * many:].reshape(-1, many)), f=f) for a, c in zip(m, X.T)]
            if what == "b":
                for e in self.easy:
                    for n in range(max(5, int(L / e) - 1), int(L / e) + 3): out += [q for q in wave(n) if self.kind(q["u"], q["w"], q["n"] * math.pi / L)[0] == "ripple"][:2]
        out.sort(key=lambda q: -q["m"]); keep = []
        for q in out:
            if len(keep) >= count: break
            if "C" in q: a, b = q["C"][0] @ q["f"][6](s), q["C"][1] @ q["f"][7](s)
            else: a, b = q["u"][:, None] * np.sin(q["n"] * math.pi * s), q["w"][:, None] * np.cos(q["n"] * math.pi * s)
            ea, eb = (a * a).sum(0), (b * b).sum(0); at = int(np.argmax(ea)); q["kind"], q["lean"] = self.kind(a[:, at], b[:, int(np.argmax(eb))]); q["at"] = float(s[at]); v = a[:, at] / max(math.sqrt(ea[at]), 1e-300); c = v @ a; big = np.abs(c) > .08 * np.abs(c).max(); c = np.sign(c[big]); q["n"] = q.get("n") or int((np.diff(c) != 0).sum()) + 1; q["v"], q["a"], q["b"] = v, a, b
            if what == "b" and q["kind"] == "ripple" and any(p["kind"] == "ripple" and abs(p["v"] @ v) > .8 for p in keep): continue      # neighbouring wavelengths of one ripple
            q["value"] = math.sqrt(1 / q["m"]) / 2 / math.pi if what == "f" else 1 / q["m"]; keep.append(q)
        return keep

    def kind(self, u, w, k=0):
        """What a shape is, from how its section moves: as a whole (slides, turns) or by changing its form."""
        eu, ew = float(u @ u), float(w @ w)
        if ew > 4 * eu: return "stretch", None
        if float(((self.R.T @ u) ** 2).sum()) < .9 * eu: return "ripple", None
        a, b, c = np.linalg.lstsq(self.S, u, rcond=None)[0]; sx, sy = self.shear; a, b = a - c * sy, b + c * sx; r = math.sqrt((self.stiff["EIx"] + self.stiff["EIy"]) / self.stiff["EA"]); slide = math.hypot(a, b); lean = math.degrees(math.atan2(b, a)) % 180; lean = 0.0 if lean > 179.5 else lean
        return ("twist" if abs(c) * r > 2.5 * slide else "bend" if slide > 2.5 * abs(c) * r else "bendtwist"), None if self.stiff["EI1"] < 1.001 * self.stiff["EI2"] else lean

    def curve(self, many=40):
        """How the buckling load falls with length, the ends held the same way."""
        L = self.L; l = np.unique(np.r_[np.geomspace(max(self.span[0], L / 12), L * 4, many), L]); lam, m = self.sig_
        if self.ends == "pp":
            out = []
            for a in l:
                N = np.unique(np.clip([1, 2, 3, 4, 5, 6] + [int(a / e) + d for e in self.easy for d in (-1, 0, 1, 2)], 1, None)); K = N * math.pi / a; v = dense(self.at(K), -self.at(K, "G"))[:, 0]; out.append(float(1 / v.max()) if v.max() > 0 else None)
        else:
            q = self.reduce(True); out = []; high = max([math.log(e) for e in self.easy], default=None)
            for a in l:
                K, _, G = self.join(q, self.along(self.ends, a, 7)); v = dense(K, -G)[0]
                if high is not None and a >= min(self.easy): v = max(v, max(m[i] for i in range(len(lam)) if lam[i] <= a and lam[i] <= math.exp(high) * 1.05))
                out.append(float(1 / v) if v > 0 else None)
        return dict(L=(l / MM).tolist(), value=out)

    def outline(self, most=26):
        """The section's edges as lines through mesh corners, few enough to draw at every slice of the beam."""
        ways = {}; pts, at, lines, ends = [], {}, [], set()
        for e in self.mesh.Elements(BND):
            if self.used[e.vertices[0].nr] and self.used[e.vertices[1].nr]: a, b = (v.nr for v in e.vertices); ways.setdefault(e.mat, {}).setdefault(a, []).append(b); ways[e.mat].setdefault(b, []).append(a)
        for g in ways.values():
            left = {(min(a, b), max(a, b)) for a in g for b in g[a]}
            while left:
                a = next((v for v in g if len(g[v]) == 1 and any(v in q for q in left)), next(iter(left))[0]); way = [a]
                while True:
                    b = next((b for b in g[way[-1]] if (min(way[-1], b), max(way[-1], b)) in left), None)
                    if b is None: break
                    left.discard((min(way[-1], b), max(way[-1], b))); way.append(b)
                if way[0] != way[-1]: ends |= {way[0], way[-1]}
                if len(way) > most: way = [way[i] for i in np.linspace(0, len(way) - 1, most).round().astype(int)]
                for v in way:
                    if v not in at: at[v] = len(pts); pts.append(v)
                lines += [(at[a], at[b]) for a, b in zip(way, way[1:])]
        return np.array(pts), np.array(lines, dtype=np.int32), np.array([at[v] for v in ends if v in at], dtype=np.int32)


def beam(r, freq, buck, count, draw=True):
    """Everything about a beam seen as its section. The stresses are known by now, from Beam.stress()."""
    b = r.B; b.count = count; b.matrices(); b.shapes(); t = time.time(); out = dict(section=b.info, length=b.L / MM, ends=b.ends); free = b.ends == "free"; b.grip = math.inf
    def all_():
        q = {}
        if not free: q["buckling"] = b.modes("b", count); b.grip = q["buckling"][0]["value"] if q["buckling"] else math.inf
        if freq: q["frequencies"] = b.modes("f", count)
        return q
    got = all_(); done, off = [], 0.0      # look again at the wavelengths that turned out to matter, on the whole mesh
    for q in got.get("buckling", [])[:3] + got.get("frequencies", []):
        k = q["n"] * math.pi / b.L
        if math.pi / k < 1.5 * b.span[1] and all(abs(math.log(k / p)) > .15 for p in done) and len(done) < 5: done.append(k); a, c, X = b.wave(k); F = np.zeros((3 * b.n, X.shape[1])); F[b.idx] = X; b.U.append(F[:2 * b.n]); b.W.append(F[2 * b.n:])
    old = [q["value"] for k in ("buckling", "frequencies") for q in got.get(k, [])[:3]]; b.reduce(); got = all_(); new = [q["value"] for k in ("buckling", "frequencies") for q in got.get(k, [])[:3]]; out["agree"] = max([abs(a / c - 1) for a, c in zip(old, new)], default=0.0)
    if not free: out["factor"] = b.grip; out["push"] = b.N if b.only else None; out["unloaded"] = not b.loaded
    if not free and buck and draw: out["curve"] = b.curve(); lam, m = b.sig_; out["ripple"] = [dict(length=e / MM, value=float(1 / m[np.argmin(abs(lam - e))])) for e in b.easy]
    if freq: out["counted"] = "none" if not b.loaded else "loads" if b.grip > 1 else "beyond"
    out["wall"] = b.wall / MM; r.tick("whole beam", t)
    if not draw: return {**out, **{k: [{c: v for c, v in q.items() if c in ("value", "kind", "lean", "n", "at")} for q in got[k]] for k in got if buck or k != "buckling"}}      # one of many in a study: only the numbers
    P, lines, corners = b.outline(); nv = b.n; T = np.array([[v.nr for v in e.vertices] for e in b.mesh.Elements(VOL) if b.used[e.vertices[0].nr]]); C, T = np.unique(T, return_inverse=True)      # the walls, and the faces at both ends
    out["draw"] = dict(points=(b.P[P] / MM).astype(np.float32).ravel(), lines=lines.astype(np.float32).ravel(), corners=corners.astype(np.float32), face=(b.P[C] / MM).astype(np.float32).ravel(), tris=T.astype(np.float32).ravel())
    for k in ("buckling", "frequencies"):
        if k == "buckling" and not buck: got.pop(k, None); continue
        for q in got.get(k, []):
            ns = min(12 * max(q["n"], 3) + 1, 201); i = np.linspace(0, 400, ns).round().astype(int); U, W = b.Us @ q["a"][:, i], b.Ws @ q["b"][:, i]; D = np.stack([U[P], U[nv + P], W[P]], 2); big = max(float(np.abs(D[..., :2]).max()), .2 * float(np.abs(D).max()), 1e-300); q["whole"] = (D / big).astype(np.float32); q["face"] = np.stack([U[C][:, [0, -1]], U[nv + C][:, [0, -1]], W[C][:, [0, -1]]], 2).astype(np.float32) / np.float32(big); g = GridFunction(b.V); g.vec.FV().NumPy()[:] = b.Us @ q["v"]; q["cf"] = g
            for a in ("m", "u", "w", "C", "f", "v", "a", "b"): q.pop(a, None)
        if k in got: out[k] = got[k]
    return out


def run(r):
    """Finds the shapes and hands them over: numbers for the page, movement at every sample point for the drawing."""
    j = r.job["modes"]; freq, buck, count = bool(j.get("freq")), bool(j.get("buckling")), max(1, min(int(j.get("count") or 6), 12)); t = time.time(); o = beam(r, freq, buck, count, not j.get("lean")) if r.beam else r.P2.shapes(freq, buck, count) if r.plate else in_page(r, freq, buck, count); arrays = {}
    if r.beam and j.get("lean"): return o, arrays
    ir = IntegrationRule(points=[(1, 0), (0, 1), (0, 0), (.5, .5), (0, .5), (.5, 0)], weights=[1 / 6] * 6); mp = r.mesh.MapToAllElements(ir, VOL)
    for k, a in (("frequencies", "f"), ("buckling", "b")):
        for i, q in enumerate(o.get(k, [])):
            q.pop("own", None); v = np.array(q.pop("cf")(mp)).reshape(-1, 3 if r.plate else 2); big = max(float(np.abs(np.nan_to_num(v)).max()), 1e-300)
            for c in range(v.shape[1]): arrays[f"{a}{i}{'xyw'[c]}"] = (v[:, c] / big).astype(np.float32)
            if "whole" in q: w = q.pop("whole"); q["slices"] = w.shape[1]; arrays[f"{a}{i}z"] = w.reshape(-1); arrays[f"{a}{i}e"] = q.pop("face").reshape(-1)
    for k, v in o.pop("draw", {}).items(): arrays["beam_" + k] = np.ascontiguousarray(v)
    r.tick("shapes", t); return o, arrays
