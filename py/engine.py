"""2D multiphysics engine on NGSolve.

Input  : a "job" (plain dict): segments with left/right domains, materials,
         boundary conditions, probes. Lengths in mm, everything else SI, T in deg C.
Output : dict with "meta" (JSON-able) and "arrays" (numpy float32/int32).

Solve order: [electric + heat + flow] as ONE coupled Newton system, then structure,
loaded by the temperature and the fluid traction. Electric and magnetic forces, and a steady flow with its heat, can follow the parts
as they move (moving.py). Flow is either in the page (velocity and
pressure) or through it (settled flow along a channel seen in cross-section), or both in one channel.
"""
import contextlib, json, math, time
import numpy as np
from ngsolve import *
from ngsolve.fem import IntegrationRule
from netgen.geom2d import SplineGeometry
import netgen.meshing as ngm

ngsglobals.msg_level = 0
MM = 1e-3
SB = 5.670374419e-8


TURN = 2300.0    # Reynolds number above which flow along a channel counts as turbulent
CHANNEL = {"tflow": "flow", "tdrop": "drop", "twarm": "warm", "theat": "heat", "thtc": "h", "tre": "Re", "tbulk": "bulk"}      # measurements of a whole channel
MAGNETIC = ("mFx", "mFy", "mTq", "mlink", "mind", "mres", "mloss", "mstored", "meddy", "mcur", "mvolt", "mFxp", "mFyp", "mTqp", "mpow", "mpf", "mimp")      # measurements that belong to magnetics.py
GD = 0.02        # strength of the grad-div term, in units of density x speed x channel size
class EngineError(Exception):
    def __init__(self, code, msg, **where):
        super().__init__(msg); self.code, self.msg, self.where = code, msg, where


# ---------------------------------------------------------------- expressions
FN = {"sin": sin, "cos": cos, "tan": tan, "exp": exp, "log": log, "sqrt": sqrt, "atan": atan,
      "abs": lambda a: IfPos(a, a, -a), "step": lambda a: IfPos(a, 1, 0),
      "min": lambda a, b: IfPos(a - b, b, a), "max": lambda a, b: IfPos(a - b, a, b),
      "if": lambda c, a, b: IfPos(c, a, b), "mod": lambda a, b: a - b * floor(a / b)}
PLAIN = {**{k: getattr(math, k) for k in ("sin", "cos", "tan", "exp", "log", "sqrt", "atan")}, "abs": abs, "step": lambda a: float(a > 0), "min": min, "max": max, "if": lambda c, a, b: a if c > 0 else b, "mod": lambda a, b: a - b * math.floor(a / b)}


def ev(a, env):
    """Evaluate an expression tree (produced by js/expr.js). No Python eval anywhere."""
    if a is None: return None
    if isinstance(a, (int, float)): return float(a)
    op = a[0]
    if op == "var":
        if a[1] not in env: raise EngineError("expr", f"'{a[1]}' can't be used here.")
        return env[a[1]]
    if op == "call":
        args = [ev(q, env) for q in a[2:]]
        if all(isinstance(q, float) for q in args): return float(PLAIN[a[1]](*args))
        return FN[a[1]](*[q if isinstance(q, CoefficientFunction) else CF(q) for q in args])
    if op == "neg": return -ev(a[1], env)
    if op == "par": return a[1]
    if op == "table": return float(np.interp(ev(a[1], env), [q[0] for q in a[2]], [q[1] for q in a[2]]))      # only of time
    l, r = ev(a[1], env), ev(a[2], env)
    if op == "+": return l + r
    if op == "-": return l - r
    if op == "*": return l * r
    if op == "/": return l / r
    if op == "^":
        if isinstance(r, float) and r == int(r) and 0 < r < 6:
            o = l
            for _ in range(int(r) - 1): o = o * l
            return o
        return (l if isinstance(l, CoefficientFunction) else CF(l)) ** r
    raise EngineError("expr", f"Unknown operator {op}")


def arc_center(a, m, b):
    """The middle of a round piece of edge that runs from a to b, given where the tangents at its two ends meet."""
    a, m, b = (np.array(p[:2], float) for p in (a, m, b)); q = (a + b) / 2 - m; return m - q * float((m - a) @ (m - a)) / float(q @ (m - a))
def uses(a, name):
    return isinstance(a, list) and (name == "t" if a[0] == "par" else (a[0] == "var" and a[1] == name) or any(uses(q, name) for q in a[1:]))


SOUND = {"E": "stiffness", "yield": "yield strength", "k": "thermal conductivity", "cp": "heat capacity", "rho": "density", "mu": "viscosity"}
STATIC = ("eFx", "eFy", "eTq", "eFxp", "eFyp", "eTqp", "eQ", "eU", "eC", "eI", "eloss", "estored")      # and to charges.py


# ------------------------------------------------------------- linear algebra
def nested_dissection(G, xy, leaf=60):
    """Split on coordinates, order separators last. Keeps fill low for mixed systems."""
    n = G.shape[0]; out = np.empty(n, dtype=np.int64); side = np.zeros(n, dtype=np.int8)
    stack = [(np.arange(n), n)]
    while stack:
        ids, end = stack.pop()
        if len(ids) <= leaf: out[end - len(ids):end] = ids; continue
        p = xy[ids]; k = int(np.ptp(p[:, 1]) > np.ptp(p[:, 0])); L = p[:, k] < np.median(p[:, k])
        if L.all() or not L.any(): out[end - len(ids):end] = ids; continue
        side[ids] = np.where(L, 1, 2); R = ids[~L]; sub = G[R]
        own = np.repeat(np.arange(len(R)), np.diff(sub.indptr)); touch = np.zeros(len(R), bool)
        touch[own[side[sub.indices] == 1]] = True
        S, R = R[touch], R[~touch]; side[ids] = 0
        out[end - len(S):end] = S; end -= len(S)
        stack.append((R, end)); stack.append((ids[L], end - len(R)))
    return out


ROUGH = 1e-4     # forces that may be left over, against the load, where that is all double precision can give: a very stiff part that a soft one carries far
CARRIED = {"T", "q", "made", "speed", "vx", "vy", "vz", "p", "V", "J"}      # what is solved together with a flow
LEAP = 0.5       # when the second round of a step still changes the flow by more than this share of the first, the step was too long to follow
THREE = ((.5 - math.sqrt(.15), 5 / 18), (.5, 8 / 18), (.5 + math.sqrt(.15), 5 / 18))      # places and weights to average over a stretch from 0 to 1
COARSER = 2.5    # mesh size ratio of the coarse start
FAST = None      # the compiled multicore solver of native/mf.c, when the host has one (js/linear.js in the app, test/fast.py in tests)


class DirectSolver:
    """The compiled solver when there is one. Otherwise, or should it fail: SuperLU with scaling, our ordering, iterative refinement and a residual check.
    NGSolve's own Cholesky silently returns wrong answers for nonsymmetric matrices, so
    no result leaves this class without its residual having been verified."""
    last = None      # whose equations the compiled solver holds now
    still = None      # for a solution, what is small enough to be nothing in each equation: near the end of a search only rounding is left of the right-hand side
    also = None      # stored values that will soon count, though they are zero now
    aside = False      # leave the compiled solver to others that need it more: for equations that are symmetric, NGSolve's own does as well
    last_ones = slice(0, 0)      # unknowns with next to nothing on the diagonal, better left for the end
    def __init__(self, idx, xy, ties=None):
        self.idx, self.xy, self.perm, self.worst, self.fill, self.pos, self.gone, self.used, self.slow = idx, xy, None, 0.0, 0, None, None, None, FAST is None; self.missed = 3 * self.slow
        self.at, self.xy_, self.fold = idx, xy, None      # at: the unknowns that are solved for. With reference points some of idx follow from others
        if ties and ties.alive(): import ties as t; self.fold = t.Fold(ties, self)
    def felt(self, rhs): return self.fold.felt(rhs) if self.fold else rhs[self.idx]      # what is left over in each equation that is solved

    def pattern(self, v, c, r):
        """Which stored values matter: free rows and columns, and only where the entry or its mirror image is not zero."""
        m = len(self.at); at = np.full(len(r) - 1, -1, np.int32); at[self.at] = np.arange(m, dtype=np.int32)
        row = np.repeat(at, np.diff(r)); pos = np.flatnonzero((row >= 0) & (at[c] >= 0)); i, j = row[pos], at[c[pos]]
        count = lambda k: np.r_[0, np.cumsum(np.bincount(k, minlength=m))].astype(np.int32); ptr = count(i)
        twin = np.empty(len(j), np.int32); j = j.astype(np.int32)
        if FAST.mirror(m, ptr, j, twin) < 0: return False      # needs a symmetric pattern
        nz = v[pos] != 0; keep = nz | nz[twin] | (i == j)
        if self.used is not None and len(self.used) == len(keep): keep |= self.used      # a mesh that moves fills in what was zero by chance: what counted once keeps counting
        if self.also is not None: keep |= (self.fold.also() if self.fold else self.also)[pos]
        self.used = keep; self.pos, self.gone = pos[keep], pos[~keep]; i, j = i[keep], j[keep]
        late = np.ones(m, np.uint8); d = i == j; late[i[d & (v[self.pos] != 0)]] = 0; late[self.late_ if self.fold else self.last_ones] = 1; xy = self.xy_[self.at].astype(float)
        return FAST.pattern(m, count(i), j, xy[:, 0].copy(), xy[:, 1].copy(), late) >= 0

    def fast(self, mat, rhs):
        v, c, r = (np.asarray(a) for a in mat.CSR()); b = np.ascontiguousarray(rhs[self.at], dtype=float)
        if not np.isfinite(b).all(): raise FloatingPointError("not finite")
        if self.pos is None or DirectSolver.last is not self or v[self.gone].any():      # there is one compiled solver, shared by all
            if not self.pattern(v, c, r.astype(np.intp)): return None
        val = v[self.pos]; x = np.empty(len(b))
        if not np.isfinite(val).all(): raise FloatingPointError("not finite")
        DirectSolver.last = self; res = FAST.solve(val, b, x)          # relative residual of the scaled system, recomputed from the matrix itself
        self.rough = False
        if not 0 <= res < 1e-7:
            if self.still is None and not 0 <= res < ROUGH or not np.isfinite(x).all(): return None
            full = np.zeros(len(r) - 1); full[self.at] = x; row = np.repeat(np.arange(len(r) - 1), np.diff(r.astype(np.intp))); part = v * full[c]; left = b - np.bincount(row, part, len(r) - 1)[self.at]
            if not (np.abs(left) <= ((self.fold or self).still(x) if self.still else 0) + 3e-14 * np.bincount(row, np.abs(part), len(r) - 1)[self.at]).all(): return None      # what is left may be as large as the rounding in the terms it is the difference of
            res = 0.0; self.rough = True
        self.worst = max(self.worst, res); self.fill = int(FAST.fill()); return x

    def beside(self, mat, rhs):
        free = np.zeros(mat.height, bool); free[self.at] = True; b, z, t = mat.CreateColVector(), mat.CreateRowVector(), mat.CreateColVector()
        try: inv = mat.Inverse(BitArray([bool(q) for q in free]), inverse="sparsecholesky")
        except Exception: return None
        def own(q):
            v = b.FV().NumPy(); v[:] = 0; v[self.at] = q; top = float(np.abs(q).max(initial=0)); z.data = inv * b
            for _ in range(4):
                t.data = b - mat * z; e = float(np.abs(t.FV().NumPy()[self.at]).max(initial=0))
                if e <= 1e-12 * top: break
                t.FV().NumPy()[~free] = 0; z.data += inv * t
            self.off = e / top if top else 0.0; return z.FV().NumPy()[self.at].copy()
        x = own(np.ascontiguousarray(rhs[self.at], dtype=float))
        if not self.off < 1e-7: return None
        self.own, self.worst = own, max(self.worst, self.off); return x

    def again(self, rhs, step=False):      # another right-hand side for the matrix solved last. step: the next one on the way to a balance
        if self.fold: return self.fold.out(self.again_(self.fold.next(rhs, step)), step)
        return self.again_(rhs)
    def again_(self, rhs):
        b = np.ascontiguousarray(rhs[self.at], dtype=float)
        if self.slow: return self.redo(b)
        if DirectSolver.last is not self and not self.own: raise RuntimeError("the solver has moved on to other equations")
        if self.own: return self.own(b)
        x = np.empty(len(b)); res = FAST.again(b, x)
        if not 0 <= res < (ROUGH if self.rough else 1e-7): raise EngineError("singular", "The equations have no unique solution. Something is not held or not connected.")
        return x

    def solve(self, mat, rhs, step=True):
        if self.fold: return self.fold.out(self.solve_(*self.fold.into(mat, rhs, step)), step)
        return self.solve_(mat, rhs)
    own = None
    def solve_(self, mat, rhs):
        if self.aside:
            x = self.beside(mat, rhs)
            if x is not None: return x
            self.own = None
        if self.missed < 3:      # missing once may be bad luck
            x = self.fast(mat, rhs); self.slow = x is None; self.missed = self.missed + 1 if self.slow else 0
            if not self.slow: return x
        try: import scipy.sparse as sp, scipy.sparse.linalg as sla
        except ImportError: raise EngineError("scipy", "The solver needs one more part.")      # the app loads it and solves again
        v, c, r = mat.CSR(); n = mat.height      # borrowed views: copied by the slicing below
        A = sp.csr_matrix((np.asarray(v), np.asarray(c), np.asarray(r).astype(np.int64)), shape=(n, n))[self.at][:, self.at]
        b = rhs[self.at]
        if not np.isfinite(A.data).all() or not np.isfinite(b).all(): raise FloatingPointError("not finite")
        dr = np.ones(len(b)); dc = np.ones(len(b)); m = len(b); av = np.abs(A.data); ip = A.indptr; col = A.indices; row = np.repeat(np.arange(m), np.diff(ip))
        ne_ = np.diff(ip) > 0
        for _ in range(3):                         # Ruiz scaling, straight on the arrays
            rs = np.ones(m); rs[ne_] = np.maximum.reduceat(av, ip[:-1][ne_]); cs = np.zeros(m); np.maximum.at(cs, col, av)
            rs = 1 / np.sqrt(np.maximum(rs, 1e-300)); cs = 1 / np.sqrt(np.maximum(cs, 1e-300)); av *= rs[row] * cs[col]; dr *= rs; dc *= cs
        B = sp.csr_matrix((A.data * dr[row] * dc[col], col, ip), shape=(m, m))
        if self.perm is None:
            G = (abs(B) + abs(B.T)).tocsr(); self.perm = nested_dissection(G, self.xy_[self.at])
        q = self.perm; C = B[q][:, q].tocsc(); g = (dr * b)[q]
        # Pressure rows have no diagonal. A tiny shift lets us pivot on the diagonal and keep our ordering;
        # refinement against the unshifted matrix removes its effect. Full pivoting is the fallback.
        zero = np.abs(C.diagonal()) < 1e-14; shifted = (C - sp.diags(1e-8 * zero)).tocsc() if zero.any() else C
        for M_, opt in ((shifted, dict(permc_spec="NATURAL", diag_pivot_thresh=0.0 if zero.any() else 0.001, options=dict(SymmetricMode=True))),
                        (C, dict(permc_spec="COLAMD", diag_pivot_thresh=1.0))):
            try: lu = sla.splu(M_, **opt)
            except RuntimeError: continue          # exactly singular with this pivoting
            y = lu.solve(g); last = np.inf
            for _ in range(10):
                e = g - C @ y; ne = np.linalg.norm(e)
                if ne <= 1e-13 * np.linalg.norm(g) or not ne < 0.5 * last: break
                y += lu.solve(e); last = ne
            res = np.linalg.norm(g - C @ y) / max(np.linalg.norm(g), 1e-300)
            if np.isfinite(res) and (res < 1e-7 or (self.still is not None or res < ROUGH) and (np.abs((g - C @ y) / dr[q]) <= ((self.fold or self).still((dc * np.r_[y][np.argsort(q)]))[q] if self.still else 0) + 3e-14 * (abs(C) @ np.abs(y)) / dr[q]).all()):
                self.worst = max(self.worst, res); self.fill = int(lu.nnz)
                def redo(b):
                    g = (dr * b)[q]; y = lu.solve(g)
                    for _ in range(2): y += lu.solve(g - C @ y)
                    x = np.empty_like(y); x[q] = y; return dc * x
                self.redo = redo; x = np.empty_like(y); x[q] = y; return dc * x
        raise EngineError("singular", "The equations have no unique solution. Something is not held or not connected.")


def dof_xy(space):
    """Dof positions from basis-function centroids (vectorised, assembled in C++)."""
    v = space.TestFunction(); m, a, b = (LinearForm(f * v * dx).Assemble().vec.FV().NumPy().copy() for f in (CF(1), x, y))
    m[np.abs(m) < 1e-300] = 1; return np.c_[a / m, b / m]


# ------------------------------------------------------------------- the model
def build_mesh(job, scale=1.0):
    geo = SplineGeometry(); idx = {}; fine = ngm.MeshingParameters(); sp = None; nd = len(job["domains"])
    h = job["mesh"]["h"] * MM * scale
    if job["physics"].get("magnetic") or job["physics"].get("static"):      # everything that isn't drawn is air
        import magnetics as mg; sp = mg.surround(job); num = {mg.AIR: nd + 1, mg.FAR: nd + 2}; near = lambda k, v: k if k or v else nd + 1
    def pt(p, hp=None):
        k = (round(p[0], 7), round(p[1], 7))
        if k not in idx: idx[k] = geo.AppendPoint(p[0] * MM, p[1] * MM, **({"maxh": hp} if hp else {}))
        return idx[k]
    for i, s in enumerate(job["segs"]):
        hs = min(h, (s.get("h") or 1e9) * MM * scale); p = [pt(q) for q in s["pts"]]; l, r = (near(s[k], sp["void"][i]) for k in ("left", "right")) if sp else (s["left"], s["right"])
        geo.Append(["line" if len(p) == 2 else "spline3"] + p, leftdomain=l, rightdomain=r, bc=s["id"], maxh=hs)
    for i, d in enumerate(job["domains"], 1):
        geo.SetMaterial(i, d["id"])
        if d.get("h"): geo.SetDomainMaxH(i, min(h, d["h"] * MM * scale))
    for b in job["bcs"]:      # small triangles where a single point is pushed or held
        for p in b.get("points", []): fine.RestrictH(p[0] * MM, p[1] * MM, 0, h / 8)
    for x, y, e in job["mesh"].get("spots") or []: fine.RestrictH(x * MM, y * MM, 0, e * MM * scale)      # where swirls form
    for q in job.get("refs") or []:
        for p in q.get("points") or []: fine.RestrictH(p[0] * MM, p[1] * MM, 0, h / 8)
    big = h
    if sp:
        big = sp["R1"] * MM * min(.6, .4 * max(1.0, scale)) * (.5 if job["physics"].get("static") else 1)      # charge on a part is felt much further out than a coil
        for i, d in enumerate(job["domains"], 1): geo.SetDomainMaxH(i, min(h, (d.get("h") or 1e9) * MM * scale))
        for s in sp["segs"]: p = [pt(q) for q in s["pts"]]; geo.Append(["line" if len(p) == 2 else "spline3"] + p, leftdomain=num[s["left"]], rightdomain=num.get(s["right"], 0), bc=s["id"], maxh=big)
        geo.SetMaterial(nd + 1, mg.AIR); geo.SetMaterial(nd + 2, mg.FAR); geo.SetDomainMaxH(nd + 1, big / 2.5)
        tight = sp["tight"] = mg.gaps(job, sp); sp["gap"] = min((g for _, g in tight), default=None)
        for p, g in tight: fine.RestrictH(p[0] * MM, p[1] * MM, 0, max(g / 2, sp["R1"] / 2000) * MM * max(1.0, scale))
        sharp = mg.corners(job, job["mesh"]["h"]) if job["physics"].get("magnetic") else []
        if job["physics"].get("static"):
            import charges as ch; metal = ch.metals(job); of = lambda k: job["domains"][k - 1]; sp["sharp"] = ch.sharp(job, metal); sharp = [*sharp, *mg.corners(job, job["mesh"]["h"], lambda k: bool(k) and of(k)["mat"]["kind"] == "solid"), *mg.corners(job, job["mesh"]["h"], lambda k: bool(k) and of(k)["id"] in metal), *ch.rims(job, sp["sharp"])]
        for p, g in sharp: fine.RestrictH(p[0] * MM, p[1] * MM, 0, max(g, sp["R1"] / 2000) * MM * scale)
    g = job["mesh"].get("grading", 0.3)
    def worst(m): x = np.array(m.Coordinates()); t = x[m.Elements2D().NumPy()["nodes"][:, :3].astype(np.intp) - 1]; e = t - np.roll(t, 1, 1); return float((np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]) / (e ** 2).sum((1, 2))).min()) * 2 * math.sqrt(3)      # 1 for triangles with equal sides, 0 for flat ones
    best = -1.0
    for way in (dict(grading=g), dict(grading=.83 * g), dict(grading=.67 * g), dict(grading=1.5 * g), dict(grading=.67 * g, delaunay2d=True)):      # next to an edge a thousand times shorter than the others the usual way sometimes gives up, or leaves triangles as flat as a sheet. More gradual ones then do better
        try: m_ = geo.GenerateMesh(mp=fine, maxh=big, **way)
        except Exception: continue      # Netgen has no kind of its own for this
        if (q := worst(m_)) > best: m, best = m_, q
        if best > .05: break
    if best < 0: raise EngineError("mesh", "The drawing can't be divided into triangles. Look for edges far shorter than the ones next to them, or for places where edges all but touch.")
    m.SetGeometry(geo)
    mesh = Mesh(m); mesh.Curve(2); mesh._geo = geo; mesh._space = sp
    return mesh


def outward(job):
    """Turn every boundary so the region lies on its left (the solid one, where a solid meets a fluid). The solver's edge
    normal then always points out of the part. Without this, the direction an edge was drawn in would decide which way
    a pressure pushes or an inlet blows."""
    solid = [None] + [d["mat"]["kind"] == "solid" for d in job["domains"]]; segs = []
    for s in job["segs"]:
        l, r = s["left"], s["right"]; flip = (not l and r) or (l and r and solid[r] and not solid[l])
        segs.append({**s, "pts": s["pts"][::-1], "left": r, "right": l} if flip else s)
    return {**job, "segs": segs}


class Smooth:
    """The closest smooth field over some regions: what is drawn, and what the error is judged by. shape: the field lives on parts that have moved."""
    def __init__(self, ids, dim, mesh, cf, rules=None, shape=None):
        self.shape = shape; cf = cf if shape is None else [cf[i] * Det(Id(2) - Grad(shape.g)) for i in range(dim)]      # still summed over the shape as drawn
        D = mesh.Materials("|".join(ids)); H = H1(mesh, order=2, definedon=D); u, v = H.TnT(); self.M = BilinearForm(u * v * dx(definedon=D), symmetric=True).Assemble(); self.inv = self.M.mat.Inverse(H.FreeDofs(), inverse="sparsecholesky"); self.f = [self.term(cf[i], v, dx(definedon=D, intrules=rules) if rules else dx(definedon=D)) for i in range(dim)]; self.g = [GridFunction(H) for _ in range(dim)]; self.again()
    def term(self, c, v, d):
        try: return LinearForm(c * v * d)
        except Exception as e:      # a stress that is nothing everywhere, as the one across a slice that doesn't thin when it stretches, folds away
            if "TestFunction" not in str(e): raise
            return LinearForm(Parameter(0.0) * v * d)
    def again(self):
        for f, g in zip(self.f, self.g):
            with self.shape or contextlib.nullcontext(): f.Assemble()
            g.vec.data = self.inv * f.vec; r = f.vec.CreateVector(); r.data = f.vec - self.M.mat * g.vec      # Cholesky is fine here (SPD) but still verified
            if Norm(r) > 1e-8 * max(Norm(f.vec), 1e-300): raise EngineError("internal", "Smoothing failed its residual check.")


class Run:
    def __init__(self, job, log=lambda *a: None):
        self.job, self.log, self.t0, self.time = job, log, time.time(), {}; self._own = self.twin = self.contact = self.metal = self.life = self.sought = None; self.press = Parameter(1.0); self.odds = []; self.calm = False; self.judge = None; self.clock = None; self.smooth = []; self.brisk = 0.0; self.frozen = False; self.still = None; self.rate = None; self.mp = None      # frozen: one moment of a longer story
        self.axi = job["mode"] == "axi"; self.warn = []; self.meta = {}; self.seed, self.coarse, self.steps = None, False, 0; self.partners = []; self.est = None; self.shape = self.pair = self.stream = None; self.flowed = self.swims = False      # partners: fields that take turns with the temperature
        self.dom = {d["id"]: d for d in job["domains"]}
        ph = job["physics"]
        kind = lambda k: [d["id"] for d in job["domains"] if d["mat"]["kind"] == k]
        self.solids, self.fluids = kind("solid"), kind("fluid")
        self.on = {"flow": ph.get("flow") and bool(self.fluids), "heat": bool(ph.get("heat")),
                   "electric": bool(ph.get("electric")), "structure": ph.get("structure") and bool(self.solids), "magnetic": bool(ph.get("magnetic")), "static": bool(ph.get("static"))}; self.mag = None; self.open = self.on["magnetic"] or self.on["static"]      # open: the mesh also covers the air around the part
        self.conductors = [d["id"] for d in job["domains"] if d["mat"].get("sigma") not in (None, 0)] if self.on["electric"] else []
        self.beam = job["mode"] == "beam" and bool(self.on["structure"]); self.plate = job["mode"] == "plate" and bool(self.on["structure"]); self.P2 = None
        if self.on["electric"] and not self.conductors:
            raise EngineError("electric", "No region has an electrical conductivity, so there is nowhere for current to flow.")
        self.planar, self.ducts, self.axial = self.fluids, [], []; self.on["axial"] = False      # settled in through(), before every solve
        self.seg = {}
        for s in job["segs"]: self.seg.setdefault(s["id"], []).append(s)

    def thick(self):
        """How deep the drawing is: w on regions, we on edges. A region of a plate can have a thickness of its own; its edges count as thick as the thinner side."""
        job = self.job; own = {i: float(d["thickness"]) for i, d in self.dom.items() if d.get("thickness")}; every = {i: own.get(i, job["thickness"]) * MM for i in self.dom}
        if self.axi or not own: self.w = self.we = 2 * math.pi * x if self.axi else CF(job["thickness"] * MM); return
        self.w = self.mesh.MaterialCF(every, default=job["thickness"] * MM); self.we = self.mesh.BoundaryCF({e: min(every[i] for i in self.edge_sides(e)) for e in self.seg if self.edge_sides(e)}, default=job["thickness"] * MM)

    def bent(self): return self.shape or contextlib.nullcontext()      # inside this, fields are worked out on the shape the parts have taken
    def aflow(self): return self.shape if self.shape and self.stream else contextlib.nullcontext()      # and inside this a flow and its heat, if they went along

    @contextlib.contextmanager
    def drawn(self):      # and inside this on the shape as drawn again
        k = self.shape.depth if self.shape else 0
        if k: self.mesh.UnsetDeformation()
        try: yield
        finally: k and self.mesh.SetDeformation(self.shape.g)

    near = 1e-9      # how small the last step of a field solve has to be. Every step about squares the error, so parts that still move get by with less
    @property
    def own(self): return self._own or self.mesh      # the mesh of the structure: the same triangles, but parts that only touch share no nodes
    @contextlib.contextmanager
    def apart(self):      # inside this, everything is worked out on the mesh of the structure
        was = self.mesh; self.mesh = self.own
        try: yield
        finally: self.mesh = was
    def warmth(self):      # the temperature on that mesh
        T = self.G.get("T"); return T if T is None or self._own is None else self.twin.bring(T)

    def tick(self, k, t): self.time[k] = self.time.get(k, 0) + time.time() - t

    def unknowns(self):      # close to the number the solve will have: two per triangle for every quadratic field
        on = self.on; go = {r for q in self.job.get("through", []) for r in q["regions"]} if on["flow"] else set(); swirl = on["heat"] and any(self.job.get("gravity", (0, 0)))
        per = {d: 2 * bool(on["heat"]) + 2 * (d in self.conductors) + 2 * (d in go) + 4.5 * bool(on["flow"] and d in self.fluids and (d not in go or swirl)) + (21 if self.plate else 4) * bool(on["structure"] and d in self.solids) for d in self.dom}
        if self.beam: per = {d: v + 10 * (d in self.solids) for d, v in per.items()}
        return sum(per.get(e.mat, 0) + 4.5 * max(bool(on["magnetic"]) * (2 if (self.job.get("magnetics") or {}).get("swing") else 1), bool(on["static"])) for e in self.mesh.Elements(VOL))

    # helpers -------------------------------------------------------------
    def bcs(self, kind): return [b for b in self.job["bcs"] if b["kind"] == kind and b["edges"]]
    def faces(self): return self.job.get("faces", []) if self.on["heat"] and self.job["mode"] in ("stress", "plate") else []
    def bnd(self, edges): return self.mesh.Boundaries("|".join(edges) if edges else "__none__")
    def points_of(self, *kinds): return [b for b in self.job["bcs"] if b["kind"] in kinds and b.get("points")]
    def edges_of(self, kind): return [e for b in self.bcs(kind) for e in b["edges"]]
    def mats(self, ids): return self.mesh.Materials("|".join(ids) if ids else "__none__")
    @property
    def part(self): return {"definedon": self.mats(list(self.dom))} if self.open else {}
    def expr(self, a, T=None, **more):
        env = {"x": x / MM, "y": y / MM, "r": x / MM, "z": y / MM, "pi": math.pi, **more}
        if T is not None or self.still is not None: env["T"] = T if T is not None else CF(self.still)
        if self.clock: a = self.clock.fold(a)
        o = ev(a, env); return CF(o) if not isinstance(o, CoefficientFunction) else o
    def prop(self, name, T=None, default=0.0):
        return self.mesh.MaterialCF({d["id"]: self.expr(d["mat"].get(name) if d["mat"].get(name) is not None else default, T)
                                     for d in self.job["domains"]}, default=0)
    def edge_sides(self, e): return {self.job["domains"][k - 1]["id"] for s in self.seg[e] for k in (s["left"], s["right"]) if k}
    def bodies(self, ids):
        """Groups of regions joined by a shared edge."""
        g = {i: i for i in ids}
        def top(i):
            while g[i] != i: i = g[i]
            return i
        for e in self.seg:
            q = [i for i in self.edge_sides(e) if i in g]
            if len(q) == 2: g[top(q[0])] = top(q[1])
        return [[i for i in ids if top(i) == t] for t in dict.fromkeys(top(i) for i in ids)]
    def touching(self, ids, *kinds):
        """Conditions of these kinds that sit on these regions."""
        return [b for k in kinds for b in self.bcs(k) if any(self.edge_sides(e) & set(ids) for e in b["edges"])]
    def edge_len(self, edges): return Integrate(self.we * ds(definedon=self.bnd(edges)), self.mesh)
    def edge_normal_axis(self, e):
        """'x'/'y' if the edge is a straight axis-aligned line, else None."""
        P = [p for s in self.seg[e] for p in s["pts"]]
        if any(len(s["pts"]) > 2 for s in self.seg[e]): return None
        X, Y = [p[0] for p in P], [p[1] for p in P]; L = max(max(X) - min(X), max(Y) - min(Y))
        return "x" if max(X) - min(X) < 1e-9 * L + 1e-9 else "y" if max(Y) - min(Y) < 1e-9 * L + 1e-9 else None

    # ------------------------------------------------- flow through the page
    def through(self):
        """Fluid running along a channel that is seen in cross-section. The flow has settled: its speed W(x, y) no longer changes along
        the channel, pressure falls evenly, and fluid that takes up heat warms evenly. Finds each such channel, its size and walls,
        whether the flow is smooth or turbulent, and a close first guess for the coupled solve."""
        job, mesh = self.job, self.mesh; on = self.on; heat = on["heat"]; flow = bool(job["physics"].get("flow")); ask = job.get("through", []) if flow else []
        self.ducts, still = [], heat and any(job.get("gravity", (0, 0))); self.planar = list(self.fluids); self.axial = []; self.__dict__.pop("_ch", None)
        for g in self.bodies(self.fluids) if ask else []:
            cs = [c for c in ask if set(c["regions"]) & set(g)]; own = set(g)
            if not cs: continue
            if len(cs) > 1: raise EngineError("through", "Two different flows through the page are set for the same channel. Keep one.", regions=g)
            if self.touching(g, "inlet", "outlet"): raise EngineError("through", "This channel has an inlet or outlet in the page and flow through the page as well. Keep one of them.", regions=g)
            c = cs[0]; sides = {e: self.edge_sides(e) for e in self.seg}; free = self.edges_of("slip"); walls = [e for e, s in sides.items() if s & own and not (len(s) == 2 and s <= own) and not (len(s) == 1 and e in free)]
            if not walls: raise EngineError("through", "This channel has no walls. At least one of its edges must be a wall.", regions=g)
            D = self.mats(g); A = float(Integrate(CF(1) * dx(definedon=D), mesh)); P = float(Integrate(CF(1) * ds(definedon=self.bnd(walls)), mesh)); at0 = lambda n: float(Integrate(self.prop(n, CF(c["T"] if heat else 20.0)) * dx(definedon=D), mesh)) / A
            self.ducts.append(dict(c=c, ids=g, walls=walls, A=A, P=P, Dh=4 * A / P, rho=at0("rho"), mu=at0("mu"), spin=bool(self.touching(g, "movingwall")), rough=False, R=1.0, ut=0.0)); self.axial += g
        on["axial"] = bool(self.ducts)
        if self.ducts:
            t = time.time(); self.WS = H = H1(mesh, order=2, definedon=self.mats(self.axial), dirichlet="|".join(e for d in self.ducts for e in d["walls"])); z, s = H.TnT(); idx = np.flatnonzero(np.array(list(H.FreeDofs()))); where = dof_xy(H); self.W0 = GridFunction(H); vec = self.W0.vec.FV().NumPy()
            def shape(visc):      # the flow for a pressure drop of 1 Pa/m in every channel, and its average speed in each
                a = BilinearForm(visc * grad(z) * grad(s) * dx(definedon=self.mats(self.axial))).Assemble(); b = LinearForm(s * dx(definedon=self.mats(self.axial))).Assemble(); vec[:] = 0; vec[idx] = DirectSolver(idx, where).solve(a.mat, b.vec.FV().NumPy())
                return [float(Integrate(self.W0 * dx(definedon=self.mats(d["ids"])), mesh)) / d["A"] for d in self.ducts]
            mean = shape(self.per("mu"))
            for d, m in zip(self.ducts, mean):
                c = d["c"]; v = c["value"]; d["U"] = v if c["drive"] == "speed" else v / d["A"] if c["drive"] == "rate" else v * m; Re = d["rho"] * abs(d["U"]) * d["Dh"] / d["mu"]
                if not d["U"]: raise EngineError("through", "Nothing moves the fluid along this channel. Enter a speed, flow rate or pressure drop.", regions=d["ids"])
                d["rough"] = c.get("regime") == "turbulent" or c.get("regime", "auto") == "auto" and Re > TURN and not d["spin"]
                if d["rough"] and d["spin"]: raise EngineError("through", "Turbulent flow along a channel with a moving wall isn't covered. Choose smooth flow, or remove the moving wall.", regions=d["ids"])
                if d["rough"]: d["ut"] = math.sqrt(abs(v) * d["A"] / d["P"] / d["rho"]) if c["drive"] == "drop" else abs(d["U"]) * math.sqrt((0.79 * math.log(max(Re, 3000)) - 1.64) ** -2 / 8)
            if any(d["rough"] for d in self.ducts): self.wall_gap(); mean = shape(self.per("mu") + self.per("rho") * self.per("ut") * self.mixing(self.per("ut"), self.per("mu"))[1])
            for d, m in zip(self.ducts, mean):
                d["G0"] = d["c"]["value"] if d["c"]["drive"] == "drop" else d["U"] / m; d["U"] = d["G0"] * m; vec[np.array(list(H.GetDofs(self.mats(d["ids"]))), bool)] *= d["G0"]
            rank = {d["id"]: i for i, d in enumerate(job["domains"])}; self.ducts.sort(key=lambda d: min(rank[r] for r in d["ids"]))
            self.planar = [r for r in self.fluids if r not in self.axial or any(r in d["ids"] and (d["spin"] or still and not d["rough"]) for d in self.ducts)]; self.tick("setup", t)
        on["flow"] = flow and bool(self.planar)

    def per(self, k, other=0): return self.mesh.MaterialCF({r: float(d[k] if isinstance(k, str) else k(d)) for d in self.ducts for r in d["ids"]}, default=other)

    def wall_gap(self):
        """Distance to the nearest wall, for the turbulent channels, and the largest one in each."""
        H = H1(self.mesh, order=1); self.gap = GridFunction(H); out = self.gap.vec.FV().NumPy(); pts = np.array([p.point for p in self.mesh.vertices])
        for d in self.ducts:
            if not d["rough"]: continue
            on = set(d["walls"]); E = np.array([[v.nr for v in e.vertices] for e in self.mesh.Elements(BND) if e.mat in on]); a = pts[E[:, 0]]; b = pts[E[:, 1]] - a; L = (b * b).sum(1); ids = np.flatnonzero(np.array(list(H.GetDofs(self.mats(d["ids"]))), bool)); d["edges"] = len(E)
            for k in range(0, len(ids), 1000):
                q = pts[ids[k:k + 1000]][:, None, :] - a; t = np.clip((q * b).sum(2) / L, 0, 1); out[ids[k:k + 1000]] = np.sqrt(((q - t[..., None] * b) ** 2).sum(2).min(1))
            d["R"] = float(out[ids].max())

    def mixing(self, ut, mu):
        """Prandtl's mixing length after Nikuradse, damped at the walls after van Driest. With it, the same divided by a gradient it no longer needs."""
        d, R = self.gap, self.per("R", 1); e = IfPos(1 - d / R, 1 - d / R, 0); e2 = e * e; l = R * (0.14 - 0.08 * e2 - 0.06 * e2 * e2) * (1 - exp(-d * ut * self.per("rho", 1) / mu / 26)); return l, l * (1 - exp(-d * ut * self.per("rho", 1) / mu / 26)) * sqrt(e + 0.02)

    def eddy(self, W, G, mu):      # what turbulence adds to the viscosity
        l = self.mixing(sqrt(IfPos(G, G, -G) * self.per(lambda d: d["A"] / d["P"] / d["rho"]) + 1e-12), mu)[0]; return self.per("rho") * l * l * sqrt(InnerProduct(grad(W), grad(W)) + self.per(lambda d: 1e-10 * (d["U"] / d["Dh"]) ** 2 + 1e-20))

    def eddy_heat(self, mt, k, cp):      # and to the conductivity: Kays and Crawford's turbulent Prandtl number, 0.85 away from the walls
        q = 0.3 * mt * cp / k + 1e-9; s = math.sqrt(0.85); return cp * mt * (1 / 1.7 + q / s - q * q * (1 - exp(-1 / (q * s))))

    @property
    def wild(self): return [r for d in self.ducts if d["rough"] for r in d["ids"]]

    def conductivity(self):
        """Of every region, with what turbulence adds."""
        T = self.G["T"]; k = self.prop("k", T)
        if self.wild: k = k + self.mesh.MaterialCF({r: self.eddy_heat(self.eddy(self.G["W"], self.G["G"], self.prop("mu", T)), self.prop("k", T), self.prop("cp", T)) for r in self.wild}, default=0)
        return k

    def lasting(self, cf, ids):
        """What turbulence adds to the conductivity, for a flow that stays as it is: worked out once, at the points where it is needed."""
        from ngsolve.comp import IntegrationRuleSpace
        Q = IntegrationRuleSpace(self.mesh, order=7); g = GridFunction(Q); self.kq = (g, cf, Q.GetIntegrationRules(), self.mats(ids)); return g

    def channels(self):
        """What each channel does: flow, pressure drop, and the heat it takes away."""
        if hasattr(self, "_ch"): return self._ch
        self._ch = []; mesh, T, W = self.mesh, self.G.get("T"), self.G["W"] if self.ducts else None
        for d in self.ducts:
            D = self.mats(d["ids"]); B = self.bnd(d["walls"]); A = d["A"]; P_ = lambda n: self.expr(self.dom[d["ids"][0]]["mat"].get(n) or 0.0, T) if len({json.dumps(self.dom[q]["mat"], sort_keys=True) for q in d["ids"]}) == 1 else self.prop(n, T); every = [W, P_("rho"), P_("mu"), self.G["G"]]
            if T is not None: st = P_("rho") * P_("cp"); every += [P_("k"), P_("cp"), st * W, self.G["S"], st * W * T, st * W * self.G["S"] * self.w]
            I = [float(q) for q in Integrate(CF(tuple(every)), mesh, VOL, order=5, definedon=D)]; Q = I[0]; U = Q / A; rho, mu = I[1] / A, I[2] / A; Re = rho * abs(U) * d["Dh"] / mu; drop = I[3] / A
            o = dict(id=d["c"].get("id"), regions=d["ids"], speed=U, flow=Q, drop=drop, Re=Re, Dh=d["Dh"], area=A, top=float(np.max(np.abs(W.vec.FV().NumPy()[:mesh.nv][np.array(list(self.WS.GetDofs(D)), bool)[:mesh.nv]]))), turbulent=d["rough"], settle=10 * d["Dh"] if d["rough"] else 0.05 * Re * d["Dh"])
            if T is not None:
                Tv = T.vec.FV().NumPy()[:mesh.nv][np.array(list(self.WS.GetDofs(D)), bool)[:mesh.nv]]; o.update(low=float(Tv.min()), high=float(Tv.max())); k, cp = I[4] / A, I[5] / A; C = I[6]; S = I[7] / A; Tb = I[8] / C if C else float("nan"); Tw = float(Integrate(T * ds(definedon=B), mesh)) / d["P"]; q = S * C
                o.update(warm=S, heat=I[9], bulk=Tb, wall=Tw, h=q / (d["P"] * (Tw - Tb)) if abs(Tw - Tb) > 1e-9 else float("nan")); o["Nu"] = o["h"] * d["Dh"] / k; Pr = mu * cp / k
                if not d["rough"]: o["settle"] *= max(1.0, Pr)
            else: Pr = 1.0
            if d["rough"]: o["grain"] = d["P"] / d["edges"] * math.sqrt(abs(drop) * A / d["P"] / rho) * rho / mu * max(1.0, (Pr / 7) ** (1 / 3))      # wall elements, in units of the layer they have to show
            self._ch.append(o)
        return self._ch

    # ---------------------------------------------------------------- coupled
    def solve_fields(self):
        """Electric potential, temperature, velocity and pressure in one Newton system."""
        on, mesh, w, we = self.on, self.mesh, self.w, self.we; self.through()
        if not (on["electric"] or on["heat"] or on["flow"] or on["axial"]): return
        t = time.time(); names, spaces = [], []; clock = None if self.coarse or self.frozen else self.clock
        interfaces = [e for e in self.seg if len(self.edge_sides(e)) == 2 and len(self.edge_sides(e) & set(self.planar)) == 1]
        outer = [e for e in self.seg if len(self.edge_sides(e)) == 1]
        if on["electric"]:
            # metal that no voltage or current is attached to carries nothing: leave it out rather than ask for a voltage on it
            self.conductors = [d for g in self.bodies(self.conductors) if self.touching(g, "voltage", "current") for d in g]
            if not self.conductors: raise EngineError("electric", "Current needs somewhere to go: set a voltage (for example 0 V) on at least one edge.")
            names.append("V"); spaces.append(H1(mesh, order=2, definedon=self.mats(self.conductors), dirichlet="|".join(self.edges_of("voltage")) or "__none__"))
            for g in self.bodies(self.conductors):
                if not self.touching(g, "voltage"): raise EngineError("electric", "Current needs somewhere to go: set a voltage (for example 0 V) on at least one edge of every separate conductor.", regions=g)
        if on["heat"]:
            dirT = self.edges_of("temperature")
            names.append("T"); spaces.append(H1(mesh, order=2, dirichlet="|".join(dirT) or "__none__", **self.part))
            for g in self.bodies(list(self.dom)) if not clock or clock.settled.get("heat") else []:
                if not set(g) & (set(self.axial) | {q for b in self.faces() for q in b["regions"]}) and not self.touching(g, "temperature", "convection", "radiation", *["inlet"] * bool(on["flow"])):
                    raise EngineError("heat", "Heat has no way out: set a temperature, a convection or a radiation condition on at least one edge of every separate part.", regions=g)
        if on["flow"]:
            fo = [e for e in outer if self.edge_sides(e) & set(self.planar)]
            inl, outl = self.edges_of("inlet"), self.edges_of("outlet")
            slip = [e for e in fo if e in self.edges_of("slip") or (self.axi and self.on_axis(e))]
            moving = self.edges_of("movingwall")
            walls = [e for e in fo if e not in inl + outl + slip + moving] + interfaces
            dx_, dy_ = list(walls + inl + moving), list(walls + inl + moving)
            for e in slip:
                ax = self.edge_normal_axis(e)
                if ax is None: raise EngineError("slip", "A symmetry/slip edge must be a straight horizontal or vertical line.", edges=[e])
                (dx_ if ax == "x" else dy_).append(e)
            F = self.mats(self.planar); self.wet = set(dx_), set(dy_), set(moving + slip); self.walls = walls; self.streams = self.bodies(self.planar); self.p0 = {}
            for g in self.streams:
                if self.touching(g, "inlet") and not self.touching(g, "outlet"): raise EngineError("flow", "Fluid enters but can't leave: set an outlet on another edge of the same channel.", regions=g)
                # a high outlet pressure would drown the tiny pressure differences that drive the flow, so solve relative to it
                self.p0[g[0]] = (Parameter(0.0), next((float(b["p"]) for b in self.touching(g, "outlet") if isinstance(b.get("p"), (int, float))), 0.0))
            names += ["u", "p"]
            spaces += [VectorH1(mesh, order=2, definedon=F, dirichletx="|".join(dx_) or "__none__", dirichlety="|".join(dy_) or "__none__"), H1(mesh, order=1, definedon=F)]
        if on["axial"]:      # speed through the page; pressure drop and warming along the channel are one number per channel
            R_ = self.mats(self.axial); one = lambda: PlateauFESpace(H1(mesh, order=1, definedon=R_), [self.mats(d["ids"]) for d in self.ducts])
            names += ["W", "G"] + ["S"] * on["heat"]; spaces += [self.WS, one()] + [one()] * on["heat"]
        X = FESpace(spaces) if len(spaces) > 1 else spaces[0]
        gf = GridFunction(X); self._gX = gf; comp = gf.components if len(spaces) > 1 else (gf,)
        G = dict(zip(names, comp)); self.G = G; rng = {n: (X.Range(i) if len(spaces) > 1 else slice(0, X.ndof)) for i, n in enumerate(names)}
        rng = {k: slice(r.start, r.stop) for k, r in rng.items()}
        tr, te = X.TnT(); tr, te = (tr, te) if len(spaces) > 1 else ((tr,), (te,))
        U, W = dict(zip(names, tr)), dict(zip(names, te))
        lam = Parameter(1.0); self.lam = lam; self.kq = None
        Tt = U.get("T"); none = 0 * x * te[0] * dx if names[0] != "u" else 0 * x * te[0][0] * dx; neu = {}
        vol, fixed, moving_, rest_ = none, none, none, none       # everything; what never changes from step to step; what has to be redone in every step
        clock = None if self.coarse or self.frozen else self.clock; loads = None; live = False; late = lambda *q: clock is not None and any(uses(v, "t") for v in q)      # loads: what changes with time but not with the solution
        hot = lambda ids, *props: on["heat"] and any(uses(self.dom[d]["mat"].get(q_), "T") for d in ids for q_ in props)
        swims = self.swims and clock is not None; went = self.shape.speed if swims else 0      # the mesh goes along with parts that move, at this speed: what counts for a flow is how much faster than that it is
        def add(term, still, timed=False, keep=None):      # keep: what is left of this term, and whether it stays the same, once the flow is a given
            nonlocal vol, fixed, moving_, loads, live, rest_
            vol += term
            if kept and keep is not None:
                if not keep: return
                term, still = keep[0](), keep[1]
            rest_ += term
            if not still or swims: moving_ += term; live = True
            elif timed: loads = term if loads is None else loads + term
            else: fixed += term
        # a flow that has settled, and that neither heat nor time touches, is worked out once; only the rest is followed over time
        kept = self.kept = clock is not None and not swims and (on["flow"] or on["axial"]) and not hot(self.planar + self.axial, "mu") and not (on["flow"] and (not (clock.settled.get("flow") or clock.settled.get("heat")) or on["heat"] and any(self.job.get("gravity", (0, 0))) or late(*(b.get(q_) for b in self.bcs("inlet") for q_ in ("U",)), *(b.get("p") for b in self.bcs("outlet")), *(b.get("U") for b in self.bcs("movingwall")))))
        def I(cf, D=None, order=5):
            """One compiled integrator per physical term with a fitted quadrature order. Merging the terms into
            one form is ~15x slower to linearise."""
            rule = {TRIG: IntegrationRule(TRIG, order + (1 if self.axi else 0))}
            return cf.Compile() * (dx(definedon=D, intrules=rule) if D is not None else dx(intrules=rule))
        def addb(kind, edges, term, still=True, timed=False):
            nonlocal fixed, moving_, loads, live
            t_ = term * ds(definedon=self.bnd(edges)); neu.setdefault(kind, []).append((edges, t_, term))
            if not still or swims: moving_ += t_; live = True
            elif timed: loads = t_ if loads is None else loads + t_
            else: fixed += t_
        least, most = Parameter(-1e30), Parameter(1e30); feels = any(uses(self.dom[d]["mat"].get(q_), "T") for d in self.dom for q_ in ("k", "mu", "cp", "sigma")) if on["heat"] else False
        Tm = IfPos(Tt - most, most, IfPos(least - Tt, least, Tt)) if feels else Tt      # what the materials feel. The limits are only there to find a start: the first guesses can be far off, and a law made for some hundred degrees knows no bounds
        # electric
        if on["electric"]:
            C = self.mats(self.conductors); sig = self.prop("sigma", Tm)
            add(I(sig * grad(U["V"]) * grad(W["V"]) * w, C, 4), not hot(self.conductors, "sigma"))
            for b in self.bcs("current"): addb("V", b["edges"], -self.expr(b["I"]) / self.edge_len(b["edges"]) * W["V"] * we, True, late(b["I"]))
        # heat
        if on["heat"]:
            k = self.prop("k", Tm); Tv, s = U["T"], W["T"]
            add(I(k * grad(Tv) * grad(s) * w, self.part.get("definedon"), 4), not hot(self.dom, "k"))
            for q in self.job.get("sources", []):
                if q.get("Q") is not None: add(-self.expr(q["Q"], Tv) * s * w * dx(definedon=self.mats([q["region"]])), not uses(q["Q"], "T"), late(q["Q"]))
                if q.get("P") is not None:
                    vol_ = Integrate(w * dx(definedon=self.mats([q["region"]])), mesh)
                    add(-self.expr(q["P"]) / vol_ * s * w * dx(definedon=self.mats([q["region"]])), True, late(q["P"]))
            if on["electric"]: add(I(-lam * sig * InnerProduct(grad(U["V"]), grad(U["V"])) * s * w, self.mats(self.conductors), 4), False)
            for b in self.faces():      # air along the front and back of a flat part
                Q, h_, inf = dx(definedon=self.mats(b["regions"])), self.expr(b["h"]) * b["sides"], self.expr(b["Tinf"])
                if late(b["Tinf"]) and not late(b["h"]): add(h_ * Tv * s * Q, True); add(-h_ * inf * s * Q, True, True)
                else: add(h_ * (Tv - inf) * s * Q, not late(b["h"]))
            for b in self.bcs("heatflux"): addb("T", b["edges"], -self.expr(b["q"]) * s * we, True, late(b["q"]))
            for b in self.bcs("heatpower"): addb("T", b["edges"], -self.expr(b["P"]) / self.edge_len(b["edges"]) * s * we, True, late(b["P"]))
            for b in self.bcs("convection"):
                if late(b["Tinf"]) and not late(b["h"]): addb("T", b["edges"], self.expr(b["h"]) * Tv * s * we); addb("T", b["edges"], -self.expr(b["h"]) * self.expr(b["Tinf"]) * s * we, True, True)
                else: addb("T", b["edges"], self.expr(b["h"]) * (Tv - self.expr(b["Tinf"])) * s * we, not late(b["h"]))
            for b in self.bcs("radiation"):
                a4, b4 = (Tv + 273.15), (self.expr(b["Tamb"]) + 273.15)
                addb("T", b["edges"], self.expr(b["eps"]) * SB * (a4 * a4 * a4 * a4 - b4 * b4 * b4 * b4) * s * we, False)
        # flow
        if on["flow"]:
            u, v, p, q = U["u"], W["u"], U["p"], W["p"]
            rho, mu = self.prop("rho"), self.prop("mu", Tm)
            varmu = self.varmu = any(uses(self.dom[d]["mat"].get("mu"), "T") for d in self.planar)
            visc = 2 * mu * InnerProduct(Sym(Grad(u)), Sym(Grad(v))) if varmu else mu * InnerProduct(Grad(u), Grad(v))
            hoop = lambda a: a[0] / x if self.axi else 0
            past = u - went if swims else u
            add(I(lam * rho * (InnerProduct(Grad(u) * past, v) + 0.5 * (div(u) + hoop(u)) * InnerProduct(u, v)) * w, F), False, keep=False)
            add(I(visc * w, F), not hot(self.planar, "mu")); add(I((-p * (div(v) + hoop(v)) - q * (div(u) + hoop(u))) * w, F), True)
            # grad-div term: zero for the true solution, but it keeps the discrete flow from leaking mass, which
            # otherwise shows up as a false heat source once the flow carries heat
            self.gd = {g[0]: Parameter(0.0) for g in self.streams}; gd = mesh.MaterialCF({d: self.gd[g[0]] for g in self.streams for d in g}, default=0); add(I(gd * (div(u) + hoop(u)) * (div(v) + hoop(v)) * w, F, 4), True)
            if self.axi: add(I((2 if varmu else 1) * mu * u[0] * v[0] / (x * x) * w, F), not hot(self.planar, "mu"))
            gvec = CF(tuple(float(c) for c in self.job.get("gravity", (0, 0))))
            if on["heat"]:
                cp = self.prop("cp", Tm); beta = self.prop("beta"); Tref = float(self.job.get("Tref", 20)); uo = G["u"]
                if self.driven(): add(I(-lam * self.sheared(u, mu) * s * w, self.mats(self.driven()), 4), False, keep=(lambda: I(-self.sheared(uo, mu) * s * w, self.mats(self.driven()), 4), True))      # shearing a fluid warms it
                conv = rho * cp * (past * grad(Tv)); conv0 = rho * cp * (uo * grad(Tv)); div0 = Grad(uo)[0, 0] + Grad(uo)[1, 1] + hoop(uo)
                T0 = self.expr(self.bcs("inlet")[0]["T"]) if self.bcs("inlet") and self.bcs("inlet")[0].get("T") is not None else CF(Tref)
                add(I((conv + 0.5 * rho * cp * (div(u) + hoop(u)) * (Tv - T0)) * s * w, F), False, keep=(lambda: I((conv0 + 0.5 * rho * cp * div0 * (Tv - T0)) * s * w, F), not hot(self.planar, "cp")))      # energy-preserving form
                if any(self.job.get("gravity", (0, 0))): add(I(lam * rho * beta * (Tv - Tref) * (gvec * v) * w, F, 4), True)
                # Streamline stabilisation for heat, switched on only where the mesh under-resolves the
                # thermal layer (cell Peclet > 1), so it never blurs a resolved solution.
                by = uo - went if swims else uo; h = specialcf.mesh_size; sp_ = sqrt(InnerProduct(by, by) + 1e-30)
                al = self.prop("k", G["T"]) / (rho * self.prop("cp", G["T"]) + 1e-300); Pe = sp_ * h / (4 * al); on_ = IfPos(Pe - 1, (1 - 1 / Pe) ** 2, 0)
                add(I(on_ * h / (4 * sp_) * conv * (past * grad(s)) * w, F, 4), False, keep=(lambda: I(on_ * h / (4 * sp_) * conv0 * (uo * grad(s)) * w, F, 4), not hot(self.planar, "k", "cp")))
            for b in self.bcs("inlet") * bool(on["heat"]):
                # Heat enters with the fluid, not by itself. Holding the edge at the temperature of the fluid would let heat leak out backwards where
                # a hot wall begins right there, and the finer the mesh, the more.
                uw = uo if kept else u
                for e_ in b["edges"]:
                    m_ = self.dom[next(iter(self.edge_sides(e_)))]["mat"]; Ti = self.expr(b["T"]); un = uw * specialcf.normal(2); hot_ = uses(m_["cp"], "T") or uses(m_["rho"], "T"); r_ = self.expr(m_["rho"], Tv); c_ = sum(q * self.expr(m_["cp"], Ti + g_ * (Tv - Ti)) for g_, q in THREE) if hot_ else self.expr(m_["cp"]); into = r_ * c_ * IfPos(un, 0, -un) * we
                    if kept and not hot_ and late(b["T"]): addb("T", [e_], into * Tv * s); addb("T", [e_], -into * Ti * s, True, True)
                    else: addb("T", [e_], into * (Tv - Ti) * s, kept and not hot_, False)
            for b in self.bcs("outlet"):
                off = self.p0[next(g[0] for g in self.streams if self.touching(g, "outlet") and self.edge_sides(b["edges"][0]) & set(g))][0]
                addb("u", b["edges"], (self.expr(b.get("p", 0)) - off) * (v * specialcf.normal(2)) * we, True, late(b.get("p")))
                if clock and not kept and any(self.touching(g_, "inlet") for g_ in self.streams if any(self.edge_sides(e) & set(g_) for e in b["edges"])):      # swirls that leave can pull fluid back in for a moment; without this they would feed on themselves
                    back = IfPos(u * specialcf.normal(2), 0, u * specialcf.normal(2))
                    for e_ in b["edges"]:
                        m_ = self.dom[next(iter(self.edge_sides(e_)))]["mat"]; r_ = self.expr(m_["rho"], Tv if on["heat"] else None); addb("u", [e_], -0.5 * r_ * back * (u * v) * we, False)
                        if on["heat"]: addb("T", [e_], -r_ * self.expr(m_["cp"], Tv) * back * (Tv - T0) * s * we, False)
        # flow through the page
        if on["axial"]:
            sp, z, drop, g_ = U["W"], W["W"], U["G"], W["G"]; rho, mu = self.prop("rho"), self.prop("mu", Tm); wild = self.mats(self.wild); mt = self.eddy(sp, drop, mu) if self.wild else None
            add(I((mu * grad(sp) * grad(z) - drop * z) * w, R_, 4), not hot(self.axial, "mu"))
            add(I((self.per(lambda d: d["c"]["drive"] != "drop") * (sp - self.per("U")) + self.per(lambda d: d["c"]["drive"] == "drop") * (drop - self.per("G0"))) * g_ * w, R_, 3), True)
            if self.wild: add(I(mt * grad(sp) * grad(z) * w, wild, 7), False, keep=False); mt0 = self.eddy(G["W"], G["G"], mu) if kept else None
            both = [r for r in self.axial if r in self.planar]      # carried round by the flow in the page as well
            if both: add(I(rho * ((U["u"] - went if swims else U["u"]) * grad(sp) + 0.5 * div(U["u"]) * sp) * z * w, self.mats(both)), False, keep=False)
            if on["heat"]:
                cp, warm, r_ = self.prop("cp", Tm), U["S"], W["S"]; rc = rho * cp * sp      # the fluid's average temperature is known here: what it had on entry plus the warming on the way
                add(I(-mu * InnerProduct(grad(sp), grad(sp)) * W["T"] * w, R_, 4), False, keep=(lambda: I(-mu * InnerProduct(grad(G["W"]), grad(G["W"])) * W["T"] * w, R_, 4), True))
                if self.wild: add(I(-mt * InnerProduct(grad(sp), grad(sp)) * W["T"] * w, wild, 7), False, keep=(lambda: I(-mt0 * InnerProduct(grad(G["W"]), grad(G["W"])) * W["T"] * w, wild, 7), True))
                rc0 = rho * cp * G["W"]; lead = Tt - self.per(lambda d: d["c"]["T"]) - warm * self.per(lambda d: d["c"].get("at", 0)); calm_ = not hot(self.axial, "cp")
                add(I(rc * warm * W["T"] * w, R_, 6), False, keep=(lambda: I(rc0 * warm * W["T"] * w, R_, 6), calm_)); add(I(rc * lead * r_ * w, R_, 6), False, keep=(lambda: I(rc0 * lead * r_ * w, R_, 6), calm_))
                if self.wild: add(I(self.eddy_heat(mt, self.prop("k", Tm), cp) * grad(Tt) * grad(W["T"]) * w, wild, 7), False, keep=(lambda: self.lasting(self.eddy_heat(mt0, self.prop("k"), cp), self.wild) * grad(Tt) * grad(W["T"]) * w * dx(definedon=wild, intrules=self.kq[2]) if not hot(self.axial, "k", "cp") else I(self.eddy_heat(mt0, self.prop("k", Tm), cp) * grad(Tt) * grad(W["T"]) * w, wild, 7), not hot(self.axial, "k", "cp")))
        self.vol, self.neu, self.X, self.rng, self.names = vol, neu, X, rng, names; self.rest = rest_ if kept else None; self.__dict__.pop("_vf", None)
        a, fix = BilinearForm(X), BilinearForm(X); a += moving_; fix += fixed
        # Dirichlet values and starting point
        free = np.array(list(X.FreeDofs()), dtype=bool); vec = gf.vec.FV().NumPy(); vec[:] = 0
        gb = GridFunction(X); Gb = dict(zip(names, gb.components if len(spaces) > 1 else (gb,))); bv = gb.vec.FV().NumPy()      # held values are worked out apart
        def setb(g, items, zero=0):
            ed = [e for es, _ in items for e in es]
            if ed: g.Set(mesh.BoundaryCF({e: c for es, c in items for e in es}, default=zero), definedon=self.bnd(ed))
        if on["electric"]: free[rng["V"].start:rng["V"].stop] &= np.array(list(spaces[names.index("V")].FreeDofs()), bool)
        if on["heat"]:
            fT = np.array(list(spaces[names.index("T")].FreeDofs()), bool); nv = mesh.nv
        def edges():
            bv[:] = 0
            if on["electric"]: setb(Gb["V"], [(b["edges"], self.expr(b["V"])) for b in self.bcs("voltage")])
            if on["heat"]: setb(Gb["T"], [(b["edges"], self.expr(b["T"])) for b in self.bcs("temperature")])
            if on["flow"] and (inl or moving):
                items = []
                for b in self.bcs("inlet"):
                    U0 = self.expr(b["U"]); prof = CF(1)
                    if b.get("profile") == "developed" and len(b["edges"]) == 1 and len(self.seg[b["edges"][0]]) == 1 and len(self.seg[b["edges"][0]][0]["pts"]) == 2:
                        went = self.shape.g if self.shape and self.shape.depth else CF((0, 0)); x0, y0 = x - went[0], y - went[1]; (ax, ay), (bx, by) = self.seg[b["edges"][0]][0]["pts"]; L2 = (bx - ax) ** 2 + (by - ay) ** 2
                        s_ = ((x0 / MM - ax) * (bx - ax) + (y0 / MM - ay) * (by - ay)) / L2; prof = 6 * s_ * (1 - s_)
                        ends = [{(round(px, 6), round(py, 6)) for e in slip for g in self.seg[e] for px, py in (g["pts"][0], g["pts"][-1])} & {(round(px, 6), round(py, 6))} for px, py in ((ax, ay), (bx, by))]
                        if ends[0] and ends[1]: prof = CF(1)                       # free on both sides
                        elif ends[0]: prof = 1.5 * (1 - s_ * s_)                   # symmetry line at the start: half a channel
                        elif ends[1]: prof = 1.5 * s_ * (2 - s_)
                        if self.axi and abs(ay - by) < 1e-9 and min(abs(ax), abs(bx)) < 1e-9: rr = x0 / MM / max(ax, bx); prof = 2 * (1 - rr * rr)
                    items.append((b["edges"], -U0 * prof * specialcf.normal(2)))
                for b in self.bcs("movingwall"): items += [([e], self.expr(b["U"]) * self.along(e) * specialcf.tangential(2)) for e in b["edges"]]
                setb(Gb["u"], items, CF((0, 0))); uv = Gb["u"].vec.FV().NumPy(); fu = spaces[names.index("u")]
                wd = np.array(list(fu.GetDofs(self.bnd(walls))), bool) if walls else np.zeros(len(uv), bool)
                if inl:   # walls win at shared corners; rescale so the requested flow rate is kept
                    uv[wd] = 0
                    for b in self.bcs("inlet"):
                        B = self.bnd(b["edges"])
                        with self.drawn(): want = Integrate(-self.expr(b["U"]) * we * ds(definedon=B), mesh)      # an inlet that parts pull wider still lets the same amount in
                        got = Integrate(Gb["u"] * specialcf.normal(2) * we * ds(definedon=B), mesh)
                        if abs(got) > 0: uv[np.array(list(fu.GetDofs(B)), bool)] *= want / got
                else: uv[wd] = 0
            return bv.copy()
        if on["flow"]:
            self.pdofs = {g[0]: np.flatnonzero(np.abs(LinearForm(spaces[names.index("p")].TestFunction() * dx(definedon=self.mats(g))).Assemble().vec.FV().NumPy()) > 0) for g in self.streams}
            for g in self.streams:        # a sealed space has no pressure level of its own, so one point sets it
                if not self.touching(g, "outlet"): free[rng["p"].start + self.pdofs[g[0]][0]] = False; self.meta["pressurePinned"] = True
                self.p0[g[0]][0].Set(self.p0[g[0]][1])
        vec[~free] = edges()[~free]
        if on["heat"]:
            ref = [float(Integrate(self.expr(b.get("Tinf", b.get("Tamb", b.get("T")))) * ds(definedon=self.bnd(b["edges"])), mesh) / Integrate(CF(1) * ds(definedon=self.bnd(b["edges"])), mesh)) for b in self.bcs("convection") + self.bcs("radiation") + self.bcs("inlet") * bool(on["flow"])] + [float(d["c"]["T"]) for d in self.ducts]
            tv = G["T"].vec.FV().NumPy(); d = tv[:nv][~fT[:nv] & np.array(list(spaces[names.index("T")].GetDofs(self.mats(list(self.dom)))), bool)[:nv]]; T0 = float(np.mean(np.r_[d, ref])) if len(d) + len(ref) else 20.0
            tv[:nv][fT[:nv]] = T0
        if on["axial"]:
            G["W"].vec.data = self.W0.vec
            for d in self.ducts: d["dof"] = np.flatnonzero(np.abs(LinearForm(spaces[names.index("G")].TestFunction() * dx(definedon=self.mats(d["ids"]))).Assemble().vec.FV().NumPy()) > 0); G["G"].vec.FV().NumPy()[d["dof"]] = d["G0"]
        # positions must come from spaces with the same definedon: partial regions have fewer dofs than the mesh
        own = {"V": {"definedon": self.mats(self.conductors)}, "T": self.part, "u": {"definedon": self.mats(self.planar)}, "p": {"definedon": self.mats(self.planar)}}
        xy = np.vstack([dof_xy(spaces[i]) if n in ("W", "G", "S") else np.vstack([dof_xy(H1(mesh, order=1 if n == "p" else 2, **own[n]))] * (2 if n == "u" else 1)) for i, n in enumerate(names)]); assert len(xy) == X.ndof
        S = DirectSolver(np.flatnonzero(free), xy); res = gf.vec.CreateVector(); self.tick("setup", t)
        hard = on["flow"] or on["electric"] and on["heat"] or bool(self.bcs("radiation")) or any(uses(v_, "T") for d in self.job["domains"] for v_ in d["mat"].values()); nonlinear = hard or on["axial"] and (on["heat"] or bool(self.wild))
        ext = max(np.ptp([p.point[0] for p in mesh.vertices]), np.ptp([p.point[1] for p in mesh.vertices]))
        ufloor = 1e-6 * float(Integrate(self.prop("mu", CF(20.0)) / self.prop("rho") * dx(definedon=F), mesh) / Integrate(CF(1) * dx(definedon=F), mesh)) / ext if on["flow"] else 0
        floor = {"T": 1.0, "V": 1e-9, "u": ufloor, "p": 1, "W": 1e-12, "G": 1, "S": 1}          # below these, changes are noise, not physics
        still = gf.vec.CreateVector(); rest = gf.vec.CreateVector(); nil = gf.vec.CreateVector(); nil[:] = 0
        def newton(maxit, tol, leap=False):
            hist = []; t = time.time(); fix.AssembleLinearization(nil); fix.Apply(nil, still); self.tick("assemble", t)      # strengths only change between calls
            for it in range(maxit):
                t = time.time(); a.Apply(gf.vec, res); a.AssembleLinearization(gf.vec)
                rest.data = fix.mat * gf.vec; res.data += rest + still; a.mat.AsVector().data += fix.mat.AsVector(); self.tick("assemble", t)
                t = time.time(); d = S.solve(a.mat, res.FV().NumPy()); self.tick("linear solve", t)
                old = vec.copy(); full = np.zeros_like(vec); full[S.idx] = d
                e = 0.0
                for n in names:
                    r = rng[n]; m = max(np.abs(vec[r] - full[r]).max(), floor[n]); e = max(e, np.abs(full[r]).max() / m) if n not in ("p", "G", "S") else e
                step = 1.0; self.steps += 1
                if hist and e > 2 * hist[-1] and len(hist) > 2: step = 0.5
                vec[:] = old - step * full; hist.append(e); self.log(f"iteration {it+1}: change {e:.1e}")
                if not np.isfinite(e) or np.abs(vec).max() > 1e14 or (it > 7 and min(hist[-3:]) > 0.3): raise FloatingPointError
                if leap and len(hist) == 2 and e > LEAP * hist[0]: raise FloatingPointError      # on its way to somewhere else: the same set-up can have more than one steady flow, and the one that grows out of rest is wanted
                if e < tol or not nonlinear or (len(hist) > 1 and e < 1e-3 and 10 * e * e / hist[-2] < tol): return hist    # next step would be below tolerance
            raise FloatingPointError
        maxit = int(self.job.get("solver", {}).get("maxit", 20)); tol = float(self.job.get("solver", {}).get("tol", 1e-8)); self.meta["continuation"] = 1
        def steady():
            begun = False
            if hard and self.seed is None and not self.coarse and mesh.ne > 700:
                t = time.time(); self.log("solving on a coarse mesh first")
                try: self.seed = self.rough()
                except EngineError: self.log("coarse start did not help")
                self.tick("coarse start", t)
            if nonlinear and self.seed:
                t = time.time(); hold = vec.copy(); self.meta["coarse"] = {"dofs": self.seed.meta["dofs"], "steps": self.seed.steps}
                for n in names:
                    if n in own: G[n].Set(self.seed.G[n], definedon=own[n].get("definedon"))
                for d, q in zip(self.ducts, self.seed.ducts):
                    if "S" in G: G["S"].vec.FV().NumPy()[d["dof"]] = self.seed.G["S"].vec.FV().NumPy()[q["dof"][0]]
                vec[~free] = hold[~free]; self.tick("setup", t)
                try: self.set_gd(); lam.Set(1.0); hist = newton(12, tol); begun = True
                except FloatingPointError: self.log("coarse start did not help"); vec[:] = hold
            try:
                if begun: raise StopIteration
                if nonlinear:
                    lam.Set(0.0); fresh_ = vec.copy()
                    try: newton(maxit, 1e-2)          # only a starting point
                    except FloatingPointError:
                        if not feels: raise
                        given_ = np.r_[fresh_[rng["T"]][:nv][~fT[:nv] & np.array(list(spaces[names.index("T")].GetDofs(self.mats(list(self.dom)))), bool)[:nv]], ref, T0]; wide = np.ptp(given_) / 2 + 10; vec[:] = fresh_; self.log("looking for a start")
                        least.Set(float(given_.min()) - wide); most.Set(float(given_.max()) + wide)
                        try: newton(2 * maxit, 1e-2)
                        finally: least.Set(-1e30); most.Set(1e30)
                        newton(maxit, 1e-2)
                start = vec.copy(); first = self.first_strength(); self.meta["firstStrength"] = first
                if first < 0.5: raise FloatingPointError                  # strongly nonlinear: ramp up rather than waste iterations
                self.set_gd(); lam.Set(1.0); hist = newton(maxit, tol, on["flow"])
            except StopIteration: pass
            except FloatingPointError:                       # ramp the nonlinearity in, geometrically
                if "first" not in locals() and not hard: raise EngineError("diverged", "The flow through the page could not be solved at these conditions.")
                if "first" not in locals(): raise EngineError("diverged", "The temperature-dependent properties have no steady solution at these conditions. Check for thermal runaway.")
                # a stronger hold on the volume changes nothing in the answer but helps to get there; and where the flow that grows out of rest comes to an end, any other will do
                ways = [(True, 1), (True, 100), (False, 100)] if on["flow"] else [(False, 1)]
                for w_, (near, firm) in enumerate(ways):
                    self.set_gd(firm); vec[:] = start; lv, nx, n, fac = 0.0, first if first < 1 else 0.1, 0, 5.0; good = vec.copy()
                    while lv < 1:
                        lam.Set(nx)
                        try: hist = newton(12, tol if nx >= 1 else 1e-2, near and nx - lv > 0.1 * max(lv, 0.02)); lv = nx; good = vec.copy(); nx = min(1, lv * fac); n += 1; self.log(f"ramping up: {100*lv:.0f}%")
                        except FloatingPointError:
                            vec[:] = good; nx = lv + (nx - lv) * 0.35; fac = max(1.5, fac * 0.6)
                            if nx - lv < 0.02 * max(lv, 0.002): break
                    if lv >= 1: break
                    if w_ == len(ways) - 1: raise EngineError("diverged", f"The flow could not be solved beyond {100*lv:.0f}% of full strength. It may be unsteady or turbulent at these conditions; this solver covers steady laminar flow.")
                    self.log("trying another way there")
                good = vec.copy(); held_ = {k: q.Get() for k, q in self.gd.items()}; self.set_gd()      # and at the end as strong as this flow asks for, so that the way here leaves no trace
                try: hist = newton(maxit, tol)
                except FloatingPointError: vec[:] = good; [self.gd[k].Set(q) for k, q in held_.items()]      # what this flow was found with, it needs for good
                self.meta["continuation"] = n
            return hist
        def level():      # the pressures as they are, not measured from the outlet
            for k, (par, lvl) in (self.p0.items() if on["flow"] else ()): vec[rng["p"].start + self.pdofs[k]] += lvl
            for g in self.streams if on["flow"] else ():        # sealed: the average pressure is the one it was filled at, taken as zero
                if not self.touching(g, "outlet"): D = self.mats(g); vec[rng["p"].start + self.pdofs[g[0]]] -= Integrate(G["p"] * w * dx(definedon=D), mesh) / Integrate(w * dx(definedon=D), mesh)
        def joined(steady=steady):      # heat and an alternating field act on each other through the materials: in turns, until neither moves
            hist = steady(); sw = self.partners if on["heat"] and not self.coarse else []
            for _ in range(40):
                if not any([q.follow() for q in sw]): return hist
                self.log("field and temperature in turns"); hist = newton(maxit, tol)
            raise EngineError("diverged", "The field and the temperature don't settle on a steady state. Follow the warm-up over time instead.")
        self.meta["dofs"] = int(free.sum()); done = lambda: self.meta.update(residual=S.worst, compiled=not S.slow, fill=S.fill)
        if clock:
            import march; warm = clock.settled.get("heat"); lam.Set(1.0)
            if kept and warm: self.already(gf)
            elif warm: joined()
            else:
                if on["heat"]: tv = G["T"].vec.FV().NumPy(); tv[:] = 0; tv[:nv][np.array(list(spaces[names.index("T")].GetDofs(self.mats(list(self.dom)))), bool)[:nv]] = float(self.job.get("Tref", 20))
                if on["flow"]: uv = G["u"].vec.FV().NumPy(); uv[:] = 0
                if kept or on["flow"] and clock.settled.get("flow"):
                    try: self.already()
                    except EngineError as e:      # flow and parts that settle together may still find each other
                        if not (swims and e.code == "unsettled" and (clock.settled.get("structure") or not clock.inertia)): raise
                        self.sought = e
            if swims: import swim; swim.begin(self, gf, level)
            if kept:
                for k_, (_, lvl) in (self.p0.items() if on["flow"] else ()): vec[rng["p"].start + self.pdofs[k_]] -= lvl
                for n in ("u", "p", "W", "G"):
                    if n in names: free[rng[n]] = False
                S = DirectSolver(np.flatnonzero(free), xy); self.meta["dofs"] = int(free.sum())
                if self.kq: self.kq[0].Interpolate(self.kq[1], definedon=self.kq[3])
                given = vec.copy(); flow_ = [rng[n] for n in ("u", "p", "W", "G") if n in names]
                def bounds():
                    b = edges()
                    for q in flow_: b[q] = given[q]
                    return b
            else: bounds = edges
            if on["flow"]: self.brisk = max([0.0] + [clock.top(b["U"]) for b in self.bcs("inlet") + self.bcs("movingwall")])
            self.set_gd(); ih = Parameter(1.0); old = GridFunction(X); O = dict(zip(names, old.components if len(spaces) > 1 else (old,))); mh = BilinearForm(X); mh += none; ml = BilinearForm(X); ml += none; warmcp = on["heat"] and any(uses(self.dom[d]["mat"].get("cp"), "T") for d in self.dom); part = self.part.get("definedon")
            if on["heat"]:
                whole = self.shape.whole() if swims else 1      # a part that is stretched still weighs the same
                store = lambda T_: self.prop("rho") * whole * self.prop("cp", T_); mh += I(store(G["T"]) * Tt * W["T"] * w, part)
                if warmcp or swims: a += I(ih * store(Tt) * (Tt - O["T"]) * W["T"] * w, part)
                else: ml += I(store(None) * Tt * W["T"] * w, part)
                if on["flow"]: cpn = self.prop("cp", G["T"]); up = on_ * h / (4 * sp_) * rho * cpn * ((uo if kept else past) * grad(W["T"])) * w; mh += I(on_ * h / (4 * sp_) * rho * cpn * Tt * (by * grad(W["T"])) * w, F, 4)
                if on["flow"] and kept and not warmcp: ml += I(Tt * up, F, 4)
                elif on["flow"]: a += I(ih * (Tt - O["T"]) * up, F, 4)
            if on["flow"]:
                q_ = rho * InnerProduct(u, v) * w; mh += I(q_, F)
                if swims: a += I(ih * rho * InnerProduct(u - O["u"], v) * w, F)
                else: ml += I(q_, F)
            ld = None
            if loads is not None: ld = BilinearForm(X); ld += none; ld += loads
            run = march.Fields(self, gf=gf, rng=rng, names=names, free=free, S=S, a=a if live or warmcp else None, fix=fix, loads=ld, ml=ml, mh=mh, hotmass=warmcp or bool(on["flow"] and on["heat"] and (not kept or hot(self.planar, "k"))), old=old, ih=ih, bounds=bounds, timed=any(uses(b.get(k), "t") for b in self.job["bcs"] if b["kind"] in ("temperature", "voltage", "inlet", "movingwall") for k in b), floor=floor)
            if swims: self.march = dict(run=run, mass=mh, hot=True, level=level, vec=vec, names=names, done=done); return
            t_, X_, dX_ = run.run(vec.copy()); done(); self.march = dict(t=t_, X=X_, rate=dX_, mass=mh, hot=run.hotmass, level=level, vec=vec, names=names, first=clock.first); return
        def reflow():      # once more, with the parts where they are by now
            was_ = vec.copy()
            for k, (par, lvl) in self.p0.items(): vec[rng["p"].start + self.pdofs[k]] -= lvl; par.Set(lvl)
            try: vec[~free] = edges()[~free]; joined(lambda: newton(maxit, tol)); level()
            except FloatingPointError: vec[:] = was_; raise      # the next try starts from a flow that was one
            finally: [par.Set(0.0) for par, _ in self.p0.values()]
        self.reflow = reflow; hist = joined(); level()
        for par, _ in (self.p0.values() if on["flow"] else ()): par.Set(0.0)
        self.meta["newton"] = [float(h) for h in hist]; done()

    def rough(self):
        """The same problem on a much coarser mesh. The slow approach to a strongly nonlinear solution
        happens there, and the real mesh only needs the last few steps. False if that fails: then it starts from nothing."""
        try:
            flat = [q if not q.get("eddy") else dict(region=q["region"], P=float(Integrate(self.expr(q["Q"], CF(float(self.job.get("Tref", 20)))) * self.w * dx(definedon=self.mats([q["region"]])), self.mesh))) for q in self.job.get("sources", [])]      # a heat that is known point by point only fits its own mesh
            r = Run({**self.job, "sources": flat, "physics": {**self.job["physics"], "magnetic": False, "static": False}, "solver": {**self.job.get("solver", {}), "tol": 1e-4}, "mesh": {**self.job["mesh"], "scale": COARSER * self.job["mesh"].get("scale", 1.0)}}); r.coarse = True; r.clock = self.clock; r.mesh = build_mesh(r.job, r.job["mesh"]["scale"])
            r.w, r.we = self.w, self.we; r.G = {}; r.tolp = self.tolp; r.solve_fields(); return r
        except Exception: return False      # whatever is wrong shows up again, with its proper message, on the real mesh

    def already(self, everything=None):
        """The flow as it is once it has settled at the starting temperature, for a part that warms up while the fluid already runs."""
        self.log("settling the flow"); ph = self.job["physics"]; r = Run({**self.job, "physics": {**ph, "structure": False, "magnetic": False, "static": False} if everything is not None else {**ph, "heat": False, "electric": False, "structure": False, "magnetic": False}, "time": None}, self.log); r.mesh = self.mesh; r.w, r.we = self.w, self.we; r.G = {}; r.tolp = self.tolp; r.clock = self.clock; r.frozen = True; r.still = None if everything is not None else float(self.job.get("Tref", 20))
        try: r.solve_fields()
        except EngineError as e: raise EngineError("unsettled", "The flow has no settled state at the start, so there is nothing to begin from. Let the fluid start at rest instead.") if e.code == "diverged" else e
        if everything is not None: everything.vec.data = r._gX.vec; return
        for n, D in (("u", r.planar), ("p", r.planar), ("W", r.axial)):
            if n in r.G and n in self.G: self.G[n].Set(r.G[n], definedon=self.mats(D))
        for d, q in zip(self.ducts, r.ducts): self.G["G"].vec.FV().NumPy()[d["dof"]] = r.G["G"].vec.FV().NumPy()[q["dof"][0]]

    def obstacle(self, g):
        """The size of the largest thing an open stream flows round, in mm, or None when walls lead the flow from where it enters."""
        sg = [s for s in self.job["segs"] if len(self.edge_sides(s["id"]) & set(g)) == 1]; core = lambda s: self.axi and max(abs(p[0]) for p in s["pts"]) < self.tolp * 30; wall = [s for s in sg if s["id"] in self.walls and not core(s)]; way = [s for s in sg if s["id"] not in self.walls and not core(s)]
        at = lambda p: tuple(np.round(np.asarray(p, float) / (self.tolp * 30)).astype(np.int64)); ends = lambda s: {at(s["pts"][0]), at(s["pts"][-1])}
        if not wall or not any(s["id"] in self.edges_of("inlet") for s in way): return None
        out = set().union(*(ends(s) for s in way)); groups = []
        for s in wall:
            e = ends(s); hit = [q for q in groups if q[0] & e]; groups = [q for q in groups if not q[0] & e] + [(e.union(*(q[0] for q in hit)), {s["id"]}.union(*(q[1] for q in hit)))]
        if any(q[0] & out for q in groups): return None
        return max(float(Integrate(CF(1) * ds(definedon=self.bnd(sorted(q[1]))), self.mesh)) / MM / math.pi * (2 if self.axi and any(p[0] == 0 for p in q[0]) else 1) for q in groups)      # as if it were round

    def scales(self, g):
        """Typical density, viscosity, speed, size and warmth of one connected body of fluid."""
        mesh = self.mesh; D = self.mats(g); one = CF(1) * dx(definedon=D); A = Integrate(one, mesh); av = lambda c: float(Integrate(c * dx(definedon=D), mesh) / A); T = self.G.get("T")
        P = Integrate(CF(1) * ds(definedon=self.bnd([e for e in self.seg if len(self.edge_sides(e) & set(g)) == 1])), mesh); grav = math.hypot(*self.job.get("gravity", (0, 0))); o = dict(rho=av(self.prop("rho")), mu=av(self.prop("mu", T)), um=av(Norm(self.G["u"])), L=math.sqrt(A), D=2 * A / P, lift=0.0, Ra=0.0)
        if T is not None and grav:
            tv = T.vec.FV().NumPy()[:mesh.nv][np.array(list(H1(mesh, order=1).GetDofs(D)), bool)]; dT = float(np.ptp(tv)); o["lift"] = grav * abs(av(self.prop("beta"))) * dT
            o["Ra"] = o["rho"] ** 2 * av(self.prop("cp")) * o["lift"] * o["L"] ** 3 / (o["mu"] * av(self.prop("k", T)))
        return o

    def within(self):
        """How large the forces inside the parts are, node by node: a thousandth of that is no load to speak of. Nor is what rounding leaves in the strain."""
        if not hasattr(self, "_firm"): E = self.prop("E", self.G.get("T")); D = dx(definedon=self.mats(self.solids)); self._firm = 1e-9 * float(Integrate(E * self.w * D, self.mesh)) / math.sqrt(max(float(Integrate(CF(1) * D, self.mesh)), 1e-30))
        s = getattr(self, "sig", None); return max(self._firm, 1e-30) if s is None else max(self._firm, 1e-30, 1e-3 * math.sqrt(max(0.0, float(Integrate((s[0] ** 2 + s[1] ** 2 + 2 * s[2] ** 2) * self.w ** 2 * dx(definedon=self.mats(self.solids)), self.mesh)))))
    def driven(self):
        """Fluid that something pushes along. Where only warmth moves it, the heat from shear is as small as the cooling of what rises, and the two belong together: both are left out."""
        return [d for g in self.streams if self.touching(g, "inlet", "movingwall") for d in g]
    def sheared(self, u, mu):
        """Heat that a fluid makes by being sheared, per volume."""
        e = Sym(Grad(u)); return 2 * mu * (InnerProduct(e, e) + (u[0] * u[0] / (x * x) if self.axi else 0))
    def first_strength(self):
        """Estimate how strongly nonlinear the flow is, to start the ramp where Newton will converge."""
        if not self.on["flow"]: return 1.0
        o = 1.0
        for g in self.streams:
            q = self.scales(g); o = min(o, 400 / max(q["rho"] * q["um"] * q["L"] / q["mu"], 1e-9))
            if q["Ra"]: self.meta["Ra"] = max(self.meta.get("Ra", 0.0), float(q["Ra"])); o = min(o, 1e4 / max(q["Ra"], 1e-9))
        return float(o)

    def set_gd(self, firm=1.0):
        """Scale of the grad-div term: density x typical speed x channel size, from the flow or from buoyancy."""
        if not self.on["flow"]: return
        for g in self.streams: q = self.scales(g); self.gd[g[0]].Set(firm * GD * q["rho"] * max(q["um"], self.brisk, 0.1 * math.sqrt(q["lift"] * q["D"])) * q["D"])

    def along(self, e):
        """+1 or -1, so that a positive wall speed means right (up if vertical), or anticlockwise on a round wall."""
        q = self.seg[e][0]["pts"]; dx, dy = q[-1][0] - q[0][0], q[-1][1] - q[0][1]
        if len(q) == 3: return 1.0 if (q[1][0] - q[0][0]) * dy - (q[1][1] - q[0][1]) * dx > 0 else -1.0
        return math.copysign(1.0, dx if abs(dx) > 1e-9 * abs(dy) else dy)

    def on_axis(self, e): return all(abs(p[0]) < 1e-9 for s in self.seg[e] for p in s["pts"])

    # -------------------------------------------------------------- structure
    def given(self, k): return {e: self.expr(b[k]) * MM for b in self.bcs("displacement") if b.get(k) is not None for e in b["edges"]}
    def put(self, H, q):
        """A movement that is set, one direction at a time: a corner takes it only from the edges that give this direction."""
        if not q: return np.zeros(H.ndof)
        g = GridFunction(H); g.Set(self.mesh.BoundaryCF(q, default=0), definedon=self.bnd(list(q))); return g.vec.FV().NumPy().copy()
    def number(self, a, p):      # a formula in x and y (mm), worked out at one point
        v = ev(a, {"x": float(p[0]), "y": float(p[1])}); return v if isinstance(v, float) else float(CF(v)(self.mesh(*self._mid())))
    def expr_at(self, a, p): return a if not isinstance(a, list) else {"x": float(p[0]), "y": float(p[1]), "r": float(p[0]), "z": float(p[1])}.get(a[1], a) if a[0] == "var" else [a[0]] + [self.expr_at(q, p) for q in a[1:]]
    def at_point(self, p, V):
        """The solid triangle around a point (a corner, a spot on an edge or inside), as (numbers, values) of its shape functions there."""
        if not hasattr(self, "_tri") or self._tri[0] is not self.mesh or self._tri[3] != self.mesh.ne:
            E = [e for e in self.mesh.Elements(VOL) if e.mat in self.solids]; P = np.array([v.point for v in self.mesh.vertices])
            self._tri = (self.mesh, [e.nr for e in E], P[np.array([[v.nr for v in e.vertices] for e in E])], self.mesh.ne)
        X = np.array(p, float) * MM; _, nr, C, _ = self._tri; d1, d2, r = C[:, 0] - C[:, 2], C[:, 1] - C[:, 2], X - C[:, 2]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        a, b = (r[:, 0] * d2[:, 1] - r[:, 1] * d2[:, 0]) / det, (d1[:, 0] * r[:, 1] - d1[:, 1] * r[:, 0]) / det; low = np.minimum(np.minimum(a, b), 1 - a - b); i = int(np.argmax(low))
        if low[i] < -0.3: raise EngineError("point", "The point isn't on a solid part.", at=[float(p[0]), float(p[1])])
        ei = ElementId(VOL, nr[i]); t = self.mesh.GetTrafo(ei); q = np.array([a[i], b[i]])
        for _ in range(4):      # curved triangles
            m = t(float(q[0]), float(q[1])); q = q + np.linalg.solve(np.array(m.jacobi).reshape(2, 2), X - np.array(m.point).reshape(-1)[:2])
        q = np.clip(q, 0, 1); q = q / max(1.0, q.sum()); W = V if V.type == "h1ho" else V.components[0]; return np.array(W.GetDofNrs(ei)), np.array(W.GetFE(ei).CalcShape(float(q[0]), float(q[1])))

    def corners(self):
        """The corners of the triangles of solid parts: their numbers and where they are."""
        if getattr(self, "_corn", (None,))[0] is not self.mesh or self._corn[1] != self.mesh.nv: k = np.unique(np.array([[v.nr for v in e.vertices] for e in self.mesh.Elements(VOL) if e.mat in self.solids])); self._corn = (self.mesh, self.mesh.nv, k, np.array([self.mesh.vertices[int(i)].point[:2] for i in k]))
        return self._corn[2:]

    def solve_structure(self):
        self.ties = None
        if not self.on["structure"]: return
        if self.job.get("refs") and (self.beam or self.plate): raise EngineError("ref", "Reference points work in the page: for plates pulled in their plane, long parts and round parts.")
        if self.beam: return self.solve_beam()
        if self.plate: import plates; return plates.Plate(self).solve()
        self._own = self.contact = None
        if self.job.get("contacts"): import contact; contact.prepare(self)
        with self.apart(): self.solve_parts()

    def solve_parts(self):
        if self.shape and not self.clock:      # asked for once more: from the shape as drawn
            again = self.flowed; self.shape = self.pair = None; self.flowed = False; self.__dict__.pop("_vr", None)
            for q in (self.mag, self.est): q and (q.reshape(), q.solve())
            if again: self.reflow()
        t = time.time(); mesh, w, we = self.mesh, self.w, self.we; ids = self.solids; D = self.mats(ids); T = self.warmth(); num = self.clock.value if self.clock else float
        fx, fy, pen = [], [], []
        for b in self.bcs("fixed"): fx += b["edges"]; fy += b["edges"]
        moved = [(k, b) for b in self.bcs("displacement") for k in (0, 1) if b.get(("ux", "uy")[k]) is not None]
        for e in self.edges_of("roller"):
            ax = self.edge_normal_axis(e); (fx if ax == "x" else fy if ax == "y" else pen).append(e)
        if self.axi: fx += [e for e in self.seg if self.on_axis(e)]
        sol = lambda es: [e for e in es if self.edge_sides(e) & set(ids)]
        still = [set(sol(fx)), set(sol(fy))]; moved = [(k, sol(b["edges"])) for k, b in moved]
        fx, fy, pen = (sorted(still[i].union(*(es for k, es in moved if k == i))) for i in (0, 1)), None, sol(pen); (fx, fy) = fx
        V = VectorH1(mesh, order=2, definedon=D, dirichletx="|".join(fx) or "__none__", dirichlety="|".join(fy) or "__none__"); self.grasp = set(fx), set(fy)
        self.V = V; free = np.array(list(V.FreeDofs()), bool); gf = GridFunction(V); self.G["d"] = gf; h_ = V.ndof // 2; self.held = []      # held points: a spring far stiffer than the part
        for b in self.points_of("fixed", "displacement"):
            for p in b["points"]:
                n_, s_ = self.at_point(p, V); K = 1e5 * self.maxprop("E") * (2 * math.pi * max(abs(p[0]) * MM, self.tolp * MM * 1e3) if self.axi else self.job["thickness"] * MM)
                for k, g_ in enumerate((0.0, 0.0) if b["kind"] == "fixed" else (b.get("ux"), b.get("uy"))):
                    if g_ is not None: self.held.append((b["id"], p, k, n_ + k * h_, s_, K, (["*", self.expr_at(g_, p), MM] if uses(g_, "t") else self.number(g_, p) * MM) if b["kind"] == "displacement" else 0.0))
        if self.job.get("refs"): import ties; self.ties = ties.Ties(self, V, free)
        adrift = self.adrift(V, free, pen); touch = bool(self.job.get("contacts")); loose = next((q[1] for q in adrift), None)
        import yielding; flows = yielding.wanted(self); metal = self.metal = yielding.Metal(self, V, gf, flows, T) if flows else None
        if metal and T is not None: T = metal.T      # everything warms up at the same pace
        E, nu = self.prop("E", T), self.prop("nu", T); Tref = float(self.job.get("Tref", 20))
        self.dT = (T - Tref) if T is not None else CF(0); al = self.prop("alpha", T)
        lamb, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu)); stress = self.job["mode"] == "stress"
        if stress: lamb = E * nu / (1 - nu * nu)
        beta = E * al / (1 - nu) if stress else E * al / (1 - 2 * nu)
        big = bool(self.job["physics"].get("largeDeflection")); I2 = Id(2)
        def eps(g, gr):
            e = 0.5 * (gr + gr.trans + (gr.trans * gr if big else 0 * I2)); h = g[0] / x if self.axi else CF(0)
            return e, (h + 0.5 * h * h if big and self.axi else h)
        def sigma(g, gr):   # second Piola-Kirchhoff when large deflection is on
            e, h = eps(g, gr); tr = Trace(e) + h
            s2 = lamb * tr * I2 + 2 * mu * e - beta * self.dT * I2
            hz = lamb * tr + 2 * mu * h - beta * self.dT if self.axi else (CF(0) if stress else nu * (s2[0, 0] + s2[1, 1]) - E * al * self.dT)
            return s2, hz
        u, v = V.TnT(); s2, hz = sigma(u, Grad(u)); self.press.Set(1.0); done = None
        a = BilinearForm(V); Fd = Id(2) + Grad(u)
        inner = InnerProduct((Fd * s2) if big else s2, Grad(v)) + (hz * (v[0] / x) * ((1 + u[0] / x) if big else 1) if self.axi else 0)
        a += (inner * w * dx(definedon=D if not metal else self.mats([d for d in ids if d not in flows]))).Compile()
        if metal: a += 0 * InnerProduct(Grad(u), Grad(v)) * dx(definedon=D)
        self.yields = {}      # supports that are part of the stiffness, rollers on slanted edges and springs: how hard they push back
        for e in pen: k_ = 1e4 * self.maxprop("E") / specialcf.mesh_size; m, at = self.rolls(e); a += k_ * (u * m) * (v * m) * we * at; self.yields[e] = ("roller", lambda d, k_=k_, m=m: k_ * (d * m) * m)
        for b in self.bcs("spring"):
            k_ = self.expr(b["k"]); a += k_ * InnerProduct(u, v) * we * ds(definedon=self.bnd(b["edges"])); self.yields.update({e: ("spring", lambda d, k_=k_: k_ * d) for e in b["edges"]})
        f = LinearForm(V); f += 0 * v[0] * dx(definedon=D); n = specialcf.normal(2); self.applied = np.zeros(2); self.turn = None
        if big and self.bcs("pressure"):      # large movement: a pressure stays at right angles to its edge and acts on the length the edge has by then. This is the difference to the edge as drawn, for the share of the load that is on
            G_ = Grad(u).Trace(); wide = 1 + u[0] / x if self.axi else 1; m = CF((wide * ((1 + G_[1, 1]) * n[0] - G_[1, 0] * n[1]) - n[0], wide * ((1 + G_[0, 0]) * n[1] - G_[0, 1] * n[0]) - n[1])); self.turn = BilinearForm(V); self.turn += 0 * InnerProduct(Grad(u), Grad(v)) * dx(definedon=D)
            for b in self.bcs("pressure"): term = (self.press * self.expr(b["p"]) * (m * v) * we * ds(definedon=self.bnd(b["edges"]))).Compile(); a += term; self.turn += term
        for b in self.bcs("pressure"): f += -self.expr(b["p"]) * (v * n) * we * ds(definedon=self.bnd(b["edges"]))
        for b in self.bcs("traction"): f += (self.expr(b["tx"]) * v[0] + self.expr(b["ty"]) * v[1]) * we * ds(definedon=self.bnd(b["edges"]))
        for b in self.bcs("force"):
            A = self.edge_len(b["edges"]); f += (self.expr(b["Fx"]) * v[0] + self.expr(b["Fy"]) * v[1]) / A * we * ds(definedon=self.bnd(b["edges"]))
        def pushes():      # forces on points: the total, shared equally
            push = np.zeros(V.ndof)
            for b in self.points_of("force"):
                for p in b["points"]:
                    n_, s_ = self.at_point(p, V)
                    for k, F_ in enumerate((b["Fx"], b["Fy"])): push[n_ + k * h_] += num(F_) / len(b["points"]) * s_
            return push
        g = self.job.get("gravity", (0, 0)); rho = self.prop("rho"); om = self.job.get("omega"); own = LinearForm(V); own += 0 * v[0] * dx(definedon=D)      # own: what was there before the clock started
        for q in (f, own):
            if self.job["physics"].get("weight") and any(g): q += rho * (g[0] * v[0] + g[1] * v[1]) * w * dx(definedon=D)
        if om and self.axi: f += rho * self.expr(om) * self.expr(om) * x * v[0] * w * dx(definedon=D)
        def loads(more=True, fields=True):
            f.Assemble(); fv = f.vec.FV().NumPy().copy() + pushes() + (self.ties.loads() if self.ties else 0)
            if not more: return fv
            if self.on["flow"]: fv += self.fluid_load()
            with self.bent():
                for q in (self.mag, self.est) if fields else (): fv += q.load(V) if q else 0
            return fv
        vec = gf.vec.FV().NumPy(); one = H1(mesh, order=2, definedon=D); xy1 = dof_xy(one); given = [self.given(k) for k in ("ux", "uy")]; S = DirectSolver(np.flatnonzero(free), np.vstack([xy1, xy1]), self.ties)
        def held():      # movements that are set
            return np.concatenate([self.put(one, q) for q in given]) * (metal.share if metal else 1.0)
        warmE = self.warm_stiff()
        if metal: metal.a = a; a = metal
        grips, finish, settle = self.driver(a, gf, free, S, held, big, warmE)
        if metal: settle = metal.wire(metal.a, free, S, held, grips, warmE).settle
        if touch: import contact; self.contact = c_ = contact.Contact(self, V, gf, free, S, a, grips, finish, held, big, warmE, [q[0] for q in adrift]); loose = c_.unheld(adrift); finish_ = finish; settle, finish = c_.settle, c_.finish
        if self.clock:
            self.supports = dict(still=still, moved=moved, pen=pen, grow=lambda f2, S2, loose: contact.Contact(self, V, gf, f2, S2, a, grips, finish_, held, big, warmE, loose))
            if loose and (not self.clock.inertia or self.clock.settled.get("structure")): raise loose      # with mass of its own a part may move off freely
            self.loaded = True; self.meta["dofsS"] = int(free.sum()); self.tick("setup", t); self.solid = dict(a=a, V=V, free=free, vec=vec, gf=gf, S=S, loads=loads, settle=settle, finish=finish, held=held, grips=grips, own=own, adrift=bool(loose), warmE=warmE, big=big, D=D, w=w)
        else:
            import moving; follows = moving.wanted(self); fv = loads(); self.loaded = bool(np.abs(fv).any() or self.bcs("displacement") or T is not None or self.ties and any(g is not None for q in self.ties.refs for g in q.set))
            if loose:      # a part that floats freely can still vibrate
                if self.loaded or not (self.job.get("modes") or {}).get("freq"): raise loose
                self.floating = True
            self.tick("setup", t)
            self.stream = moving.Stream(self) if follows and moving.washed(self) else None
            if follows and not self.floating: first = sum(q.load(V) for q in (self.mag, self.est, self.stream) if q); self.shape = moving.Shape(self); fv = moving.settle(self, S, a, V, gf, fv - first, first, settle, big, free, grips, held)
            else: settle(fv)
            self.loadvec = fv.copy(); self.meta["residualS"] = max(S.worst, self.pair.K.worst if self.pair else 0.0); self.meta["dofsS"] = int(free.sum()); self.Kmat = a.mat; done = fv
        Fg = Id(2) + Grad(gf); s2, hz = sigma(gf, Grad(gf))
        if big: J = Det(Fg) * (1 if not self.axi else (1 + gf[0] / x)); s2 = 1 / J * Fg * s2 * Fg.trans; hz = hz * ((1 + gf[0] / x) ** 2 / J if self.axi else 1 / J)
        self.sig = CF((s2[0, 0], s2[1, 1], s2[0, 1], hz)); self.Emod = E; self.numod = nu
        if metal: metal.show(); self.sig = CF(tuple(mesh.MaterialCF({d: metal.shown[i] for d in flows}, default=self.sig[i]) for i in range(4)))
        s2 = CF((self.sig[0], self.sig[2], self.sig[2], self.sig[1]), dims=(2, 2)); self.pull = J * s2 * Inv(Fg).trans if big else s2      # per area as drawn
        if done is not None: finish(done)

    def carried(self):
        """The loads as they act on the shape by now: a pressure has turned with its edge."""
        lead = self.ties.turned(self.G["d"].vec.FV().NumPy()) if self.ties and self.ties.big else 0      # and so has the lever arm of a load on a reference point
        if self.plate or not self.turn: return self.loadvec + lead
        gf = self.G["d"]; q = gf.vec.CreateVector(); self.turn.Apply(gf.vec, q); return self.loadvec - q.FV().NumPy() + lead
    def finer(self, mark):
        self.log(f"refining {int(mark.sum())} of {len(mark)} triangles")
        for e, m in zip(self.mesh.Elements(VOL), mark): self.mesh.SetRefinementFlag(ElementId(e), bool(m))
        self.mesh.Refine(); self.mesh.Curve(2)
    def warm_stiff(self): return "T" in self.G and any(uses(self.dom[d]["mat"].get(k), "T") for d in self.solids for k in ("E", "nu"))

    def driver(self, a, gf, free, S, held, big, warmE, dims=2, line=False):
        """Finds the shape in which a structure carries its loads, in steps where movements are large. S holds the unknowns that take part."""
        vec = gf.vec.FV().NumPy(); res = gf.vec.CreateVector(); num = self.clock.value if self.clock else float; self.big, self.floating, self.stiff, self.sfree = big, False, None, free
        if big and dims == 2: J = Det(Id(2) + Grad(gf)); at = self.mesh.MapToAllElements(IntegrationRule([(1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)], [1 / 6] * 3), VOL)
        self.folds = (lambda: bool((np.array(J(at)) <= 0).any())) if big and dims == 2 else lambda: False      # is any of it turned inside out? The equations have such answers too, but nothing real looks like that
        def grips(m, r, tgt=1.0):
            for (_, _, _, n_, s_, K, g_), want in zip(self.held, self.metal.hold if self.metal else [None] * len(self.held)):
                r[n_] += K * (s_ @ vec[n_] - (num(g_) * tgt if want is None else want)) * s_
                if m is not None:
                    for i_, a_ in zip(n_, s_):
                        for j_, b_ in zip(n_, s_): m[int(i_), int(j_)] = m[int(i_), int(j_)] + K * a_ * b_
            if pins: pins.grips(m, r, tgt, vec, now())
        pins = self.ties if dims == 2 else None; now = lambda: self.metal.hold[len(self.held):] if self.metal else None
        def finish(fv):
            a.Apply(gf.vec, res); self.reaction = res.FV().NumPy() - fv; self.grip = {}
            if pins: self.pinned = pins.note(vec, self.reaction, now())
            if not self.floating and not getattr(self, "between", False): q = self.reaction - (pins.hands(now()) if pins and self.metal else 0); grips(None, q); self.odds.append((float(np.linalg.norm(S.felt(q))), float(max(np.linalg.norm(self.reaction), np.linalg.norm(fv), self.within())))); most = 1e-3 * max(b for _, b in self.odds); self.meta["left"] = max(a / max(b, most) for a, b in self.odds)      # forces that nothing answers: none, if the shape is right
            self.raw = self.reaction
            if pins: self.reaction = self.reaction - pins.through(vec, self.reaction)
            for (id_, p, k, n_, s_, K, g_), want in zip(self.held, self.metal.hold if self.metal else [None] * len(self.held)): self.grip.setdefault(id_, [0.0] * dims)[k] -= K * float(s_ @ vec[n_] - (num(g_) if want is None else want))
        def brake(r, d, load, tgt):
            """How much of a step to take. A thin sheet is soft until it stretches, so the first guess can be millions of times too far. What is left
            of the push along the step is a cubic in its length, and its slope at the start is known."""
            base = vec[S.idx].copy()
            def left(s): vec[S.idx] = base - s * d; a.Apply(gf.vec, res); q = res.FV().NumPy() - load; grips(None, q, tgt); return float(d @ q[S.idx])
            c = float(d @ r[S.idx]); one = left(1.0)
            if abs(one) <= .5 * abs(c) or not c > 0: vec[S.idx] = base; return 1.0
            back = left(-1.0); vec[S.idx] = base; z = np.roots([(one - back) / 2 + c, (one + back) / 2 - c, -c, c]); z = z.real[(abs(z.imag) < 1e-9 * abs(z)) & (z.real > 0)]; return float(min(z.min(), 4.0)) if len(z) else 1.0
        def settle(fv, start=0.0):
            """The shape that carries these loads. start: how much of them the present shape already carries."""
            if pins and not start: pins.rest()
            hist = []; lv = 0.0; fold = False; st = 1.0 if not big or start or line else 0.5; good = vec.copy(); bcv = held(); keep = self.clock and not big and not warmE and self.stiff is not None and DirectSolver.last is S
            while lv < 1:
                tgt = min(1, lv + st); self.press.Set(1.0 if start else tgt); vec[~free] = bcv[~free] * (tgt if big and not start else 1)
                try:
                    for it in range(60 if line else 25):
                        t = time.time(); a.Apply(gf.vec, res)
                        if not keep: a.AssembleLinearization(gf.vec)
                        self.tick("assemble", t); r = res.FV().NumPy() - fv * (1 if start else tgt)
                        if self.floating: break
                        grips(None if keep else a.mat, r, 1 if start else tgt); t = time.time(); d = S.again(r, True) if keep else S.solve(a.mat, r); self.tick("linear solve", t); k = brake(r, d, fv * (1 if start else tgt), 1 if start else tgt) if line and big and not (pins and pins.far(vec)) else 1.0; vec[S.idx] -= k * d; self.stiff = True
                        e = np.abs(d).max() / max(np.abs(vec).max(), 1e-30); hist.append(float(e))
                        if not np.isfinite(e): raise FloatingPointError
                        if not big or e < (1e-6 if line and k == 1 else 1e-9): break
                    else: raise FloatingPointError
                    if fold := self.folds(): raise FloatingPointError
                    lv = tgt; good = vec.copy(); st *= 1.5; pins and pins.keep(vec)
                except (FloatingPointError, EngineError):
                    if not big: raise
                    vec[:] = good
                    if start: return settle(fv)      # too far from the last moment: from nothing again
                    st *= 0.4
                    if st < 0.01 and fold: raise EngineError("buckled", f"At {100*lv:.0f}% of the load some of the material gets squeezed to nothing. The load is far too large for it, or it all passes through one point.")
                    if st < 0.01: raise EngineError("buckled", f"The structure became unstable at {100*lv:.0f}% of the load. It has probably buckled.")
        return grips, finish, settle

    def solve_beam(self):
        """The drawing is a cross-section: stresses from the push and the bending along the beam."""
        import modes; t = time.time(); b = self.B = modes.Beam(self); b.info = b.section(); b.stress(); self.V, self.G["d"], self.sig, self.Emod, self.numod, self.loaded = b.V, b.d, b.sig, b.E, b.nu, b.loaded; self.meta["dofsS"] = 3 * int(b.used.sum()); self.tick("section", t)

    def maxprop(self, k): return max(self.maxprop_of(k, d) for d in self.solids)
    def maxprop_of(self, k, d): m = self.dom[d]["mat"][k]; return float(m) if isinstance(m, (int, float)) else max(float(ev(m, {"T": 20.0, "x": 0, "y": 0, "r": 0, "z": 0})), 0.0)

    def rolls(self, e):
        """The normal of an edge that something rolls along, and where it is asked for: only at the ends and in the middle of every piece. A round
        edge is made of slightly flattened pieces. Asked for everywhere, they would grip a part that can turn about the middle of the round."""
        p = self.seg[e][0]["pts"]; at = ds(definedon=self.bnd([e]), intrules={SEGM: IntegrationRule(points=[(0,), (.5,), (1,)], weights=[1 / 6, 2 / 3, 1 / 6])})
        if len(p) < 3: return specialcf.normal(2), at
        c = arc_center(*p) * MM; d = CF((x - float(c[0]), y - float(c[1]))); return d / sqrt(InnerProduct(d, d)), at
    def across(self, e, q):
        """The same normal at one point (m)."""
        p = self.seg[e][0]["pts"]; d = np.array([p[-1][1] - p[0][1], p[0][0] - p[-1][0]], float) if len(p) < 3 else np.array(q[:2], float) / MM - arc_center(*p); return d / np.hypot(*d)
    def pushback(self, edges):
        """The force with which slanted rollers and springs along these edges hold the parts."""
        o = np.zeros(2)
        with self.apart():
            for e in edges:
                if e in self.yields: t = self.yields[e][1](self.G["d"]); at = self.rolls(e)[1] if self.yields[e][0] == "roller" else ds(definedon=self.bnd([e])); o -= [float(Integrate(t[k] * self.we * at, self.mesh)) for k in (0, 1)]
        return o
    def check_supports(self, V, free, pen): return next((q[1] for q in self.adrift(V, free, pen)), None)
    def adrift(self, V, free, pen):
        """Rigid motions the supports leave free, per connected solid body: (its corners, what to say)."""
        out = []
        n1 = V.ndof // 2; nv = self.mesh.nv; pts = np.array([p.point for p in self.mesh.vertices])
        els = np.array([[v.nr for v in e.vertices] for e in self.mesh.Elements(VOL) if e.mat in self.solids])
        lab = np.arange(nv)      # connected pieces: spread the smallest vertex number over every triangle until nothing changes
        while True:
            old = lab.copy(); np.minimum.at(lab, els, np.repeat(lab[els].min(1)[:, None], 3, 1)); lab = lab[lab]
            if np.array_equal(lab, old): break
        used = np.unique(els)
        springs = self.edges_of("spring")
        if self.ties: return self.ties.adrift(V, free, pen, lab, used)
        for c in np.unique(lab[used]):
            I = used[lab[used] == c]; P = pts[I]; o = P.mean(0); L = np.ptp(P, 0).max(); rows = []
            for d in (0, 1):
                k = I[~free[d * n1 + I]]; q = pts[k]
                rows.append(np.c_[np.full(len(k), d == 0), np.full(len(k), d == 1), (-(q[:, 1] - o[1]) if d == 0 else (q[:, 0] - o[0])) / L])
            for _, p, d, n_, _, _, _ in self.held:
                if d < 2 and set((n_ - d * n1).tolist()) & set(I.tolist()): q = np.array(p) * MM; rows.append(np.array([[d == 0, d == 1, (-(q[1] - o[1]) if d == 0 else (q[0] - o[0])) / L]], float))
            for e in pen + springs:
                vs = {v.nr for el in self.mesh.Elements(BND) if el.mat == e for v in el.vertices} & set(I.tolist())
                for v_ in vs: rows.append(np.array([[1, 0, -(pts[v_][1] - o[1]) / L], [0, 1, (pts[v_][0] - o[0]) / L]]) if e in springs else np.zeros((0, 3)))
                if e in pen and vs:
                    for v_ in vs: q = pts[v_]; nn = self.across(e, q); rows.append(np.array([[nn[0], nn[1], (-(q[1] - o[1]) * nn[0] + (q[0] - o[0]) * nn[1]) / L]]))
            R = np.vstack(rows).astype(float); R = R[:, 1:2] if self.axi else R
            _, s, Vt = np.linalg.svd(np.vstack([R, np.zeros((R.shape[1], R.shape[1]))])); null = Vt[s < 1e-8]
            if len(null):
                names = ["slide sideways", "slide up and down", "spin"] if not self.axi else ["slide along the axis"]
                loose = [names[i] for i in range(R.shape[1]) if np.abs(null[:, i]).max() > 0.3]
                if self.on["flow"] or len(np.unique(lab[used])) > 1: who = "One of the solid parts"
                else: who = "The part"
                out.append((I, EngineError("unsupported", f"{who} is free to {' and '.join(loose)}. Add a fixed or roller support.", at=[float(o[0] / MM), float(o[1] / MM)])))
        return out

    def vertex(self, p):      # the corner of a triangle at a drawn point
        if not hasattr(self, "_at") or self._at[0] is not self.mesh or len(self._at[1]) != self.mesh.nv: self._at = self.mesh, np.array([q.point[:2] for q in self.mesh.vertices])
        return int(np.argmin(((self._at[1] - np.array(p[:2], float) * MM) ** 2).sum(1)))
    def straight(self, e):
        """The direction across an edge, if it is straight."""
        a, b = (np.array(p, float) for p in (self.seg[e][0]["pts"][0], self.seg[e][0]["pts"][-1])); n = np.array([-(b - a)[1], (b - a)[0]]) / max(np.hypot(*(b - a)), 1e-300); size = max(float(np.hypot(*(np.array(p) - a))) for s in self.seg[e] for p in s["pts"])
        return n if all(abs(float(n @ (np.array(p) - a))) < 1e-6 * size for s in self.seg[e] for p in s["pts"]) else None
    def guides(self):
        """Where a part ends on a straight wall of the fluid, it slides along it: across the wall, neither lets the fluid through nor is pushed by what presses on the wall."""
        if hasattr(self, "_gd") and self._gd[0] is self.mesh and self._gd[1] == self.mesh.nv: return self._gd[2]
        out = []; free = [q for q in self.seg if len(self.edge_sides(q)) == 2 and len(self.edge_sides(q) & set(self.planar)) == 1 and self.edge_sides(q) & set(self.solids)]; ends = {}
        for q in free:
            for s in self.seg[q]:
                for p, z in ((s["pts"][0], s["pts"][1]), (s["pts"][-1], s["pts"][-2])): ends.setdefault(tuple(round(c, 6) for c in p), []).append(np.array(z, float) - np.array(p, float))
        for e in self.seg:
            if len(self.edge_sides(e)) != 1 or not self.edge_sides(e) & set(self.planar) or e in self.edges_of("inlet") + self.edges_of("outlet"): continue
            n = self.straight(e); k = None if n is None else 0 if abs(n[1]) < 1e-9 else 1 if abs(n[0]) < 1e-9 else None
            if k is not None: out += [(self.vertex(p), k) for s in self.seg[e] for p in (s["pts"][0], s["pts"][-1]) for z in ends.get(tuple(round(c, 6) for c in p), []) if abs(z @ n) > .5 * np.hypot(*z)]
        self._gd = self.mesh, self.mesh.nv, sorted(set(out)); return self._gd[2]

    def fluid_load(self):
        """Consistent nodal traction the fluid puts on solids: minus the fluid-side momentum residual."""
        r = self.vol_residual(); f = np.zeros(self.V.ndof); u = r[self.rng["u"]]
        e = [q for q in self.seg if len(self.edge_sides(q)) == 2 and len(self.edge_sides(q) & set(self.planar)) == 1]
        if e:
            # fluid and solid spaces number their dofs differently, but both run through the shared edge's
            # vertices, then its edges, in the same order
            if self._own: self.twin.wall(self, e, f, u)
            else: to, fr = (np.array(list(sp_.GetDofs(self.bnd(e))), bool) for sp_ in (self.V, self.G["u"].space)); assert to.sum() == fr.sum(); f[to] = -u[fr]; f[[v + k * (self.V.ndof // 2) for v, k in self.guides()]] = 0
        return f

    def vol_residual(self):
        if not hasattr(self, "_vr"):
            gf = self.gvec(); r = gf.CreateVector()
            def of(terms):
                b = BilinearForm(self.X); b += terms
                with self.aflow(): b.Apply(gf, r)
                return r.FV().NumPy().copy()
            if self.rest is None: q = of(self.vol)
            else:      # the flow is a given: its own part stays as it was
                if not hasattr(self, "_vf"): self._vf = of(self.vol)
                q = of(self.rest)
                for n in ("u", "p", "W", "G"):
                    if n in self.rng: q[self.rng[n]] = self._vf[self.rng[n]]
            self._vr = q + (self.rate if self.rate is not None else 0)
        return self._vr

    def gvec(self): return self._gX.vec

    # ------------------------------------------------------- post-processing
    def smoothed(self, ids, dim, cf, rules=None, shape=None): self.smooth.append(Smooth(ids, dim, self.mesh, cf, rules, shape)); return self.smooth[-1].g

    def recover(self):
        """Smoothed (Zienkiewicz-Zhu) stresses and heat flux per material, plus error estimates."""
        mesh, w = self.mesh, self.w; self.R, self.err = {}, {}; ne = mesh.ne; self.eta = np.zeros(ne); self.smooth = []
        shape = None
        def project(cf, dim, regions, plain=None):      # plain: the same without what only turbulent channels need
            groups = {}
            for d in regions: groups.setdefault((json.dumps([self.dom[d]["mat"], self.dom[d].get("thickness")], sort_keys=True), plain is not None and d not in self.wild), []).append(d)
            fast = plain is not None and self.kq      # at points where it is known already
            out = [(ids, self.smoothed(ids, dim, plain if easy else -(self.prop("k", self.G["T"]) + self.kq[0]) * grad(self.G["T"]), None if easy else self.kq[2]) if fast else self.smoothed(ids, dim, plain if easy else cf, shape=shape)) for (_, easy), ids in groups.items()]
            return [mesh.MaterialCF({d: gs[i] for ids, gs in out for d in ids}, default=0) for i in range(dim)]
        if self.plate:      # stress runs evenly from one face to the other
            D, P = self.mats(self.solids), self.P2; r = project(CF((P.sm, P.sb)), 6, self.solids); m, b = r[:3], r[3:]; self.R["m"], self.R["b"] = m, b; self.R["s"] = [p + q for p, q in zip(m, b)] + [CF(0)]; E, nu = self.Emod, self.numod
            energy = lambda q, k: k * ((q[0] ** 2 + q[1] ** 2 - 2 * nu * q[0] * q[1]) / E + 2 * (1 + nu) / E * q[2] ** 2) * w * dx(definedon=D); both = lambda a, c: energy(a, 1) + energy(c, 1 / 3)
            et = np.array(Integrate(both([m[i] - P.sm[i] for i in range(3)], [b[i] - P.sb[i] for i in range(3)]), mesh, element_wise=True)); tot = Integrate(both(m, b), mesh); self.err["structure"] = float(math.sqrt(max(et.sum(), 0) / max(tot + et.sum(), 1e-300))); self.eta += et / max(tot, 1e-300)
        if self.on["structure"] and not self.plate:
          with self.apart():
            mesh = self.mesh; D = self.mats(self.solids); nc = 3 if self.job["mode"] == "stress" else 4; r = project(self.sig, nc, self.solids) + [CF(0)] * (4 - nc); self.R["s"] = r
            e = [r[i] - self.sig[i] for i in range(4)]; E, nu = self.Emod, self.numod
            def energy(q): return ((q[0] ** 2 + q[1] ** 2 + q[3] ** 2 - 2 * nu * (q[0] * q[1] + q[1] * q[3] + q[0] * q[3])) / E + 2 * (1 + nu) / E * q[2] ** 2) * w * dx(definedon=D)
            et = np.array(Integrate(energy(e), mesh, element_wise=True)); tot = Integrate(energy(r), mesh); tot += Integrate(E * w * dx(definedon=D), mesh) * 1e-18      # strains below a billionth are noise
            self.err["structure"] = float(math.sqrt(max(et.sum(), 0) / max(tot + et.sum(), 1e-300))); self.eta += et / max(tot, 1e-300)
            if self.metal: self.R["ep"] = project([self.metal.ep], 1, self.metal.ids)[0]
        mesh = self.mesh; shape = self.shape if self.stream else None
        with self.aflow():
            if self.on["heat"]:
                allr = [d["id"] for d in self.job["domains"]]; k = self.conductivity(); q = -k * grad(self.G["T"])
                if self.wild: k, q = k.Compile(), q.Compile()      # turbulence terms share most of their work
                r = project(q, 2, allr, -self.prop("k", self.G["T"]) * grad(self.G["T"]) if self.wild else None); self.R["q"] = r
                form = lambda a, b: (a * a + b * b) / k * w * dx(**self.part)
                et = np.array(Integrate(form(r[0] - q[0], r[1] - q[1]), mesh, element_wise=True)); ext = max(np.ptp([p.point[0] for p in mesh.vertices]), np.ptp([p.point[1] for p in mesh.vertices])); tot = Integrate(form(r[0], r[1]), mesh) + Integrate(k * w * dx(**self.part), mesh) * (1e-4 / ext) ** 2      # differences below a ten-thousandth of a degree are noise
                self.err["heat"] = float(math.sqrt(max(et.sum(), 0) / max(tot + et.sum(), 1e-300))); self.eta += et / max(tot, 1e-300)
            if self.on["flow"]:
                g = Grad(self.G["u"]); F = self.mats(self.planar); c = [g[0, 0], g[0, 1], g[1, 0], g[1, 1]]; r = project(CF(tuple(c)), 4, self.planar)
                f = lambda q: sum(a * a for a in q) * w * dx(definedon=F)
                et = np.array(Integrate(f([r[i] - c[i] for i in range(4)]), mesh, element_wise=True)); tot = Integrate(f(r), mesh)
                self.err["flow"] = float(math.sqrt(max(et.sum(), 0) / max(tot + et.sum(), 1e-300))); self.eta += et / max(tot, 1e-300)
            if self.on["axial"]:
                g = grad(self.G["W"]); r = project(g, 2, self.axial); f = lambda a, b: (a * a + b * b) * w * dx(definedon=self.mats(self.axial)); et = np.array(Integrate(f(r[0] - g[0], r[1] - g[1]), mesh, element_wise=True)); tot = Integrate(f(r[0], r[1]), mesh)
                self.err["flow"] = max(self.err.get("flow", 0.0), float(math.sqrt(max(et.sum(), 0) / max(tot + et.sum(), 1e-300)))); self.eta += et / max(tot, 1e-300)
            if self.on["electric"]:
                C = self.mats(self.conductors); J = -self.prop("sigma", self.G.get("T")) * grad(self.G["V"]); self.R["J"] = project(J, 2, self.conductors)
        if self.mag:
            m = self.mag; groups = {}; parts = m.Bc if m.ac else [m.B]
            for d in self.dom: groups.setdefault(json.dumps([self.dom[d]["mat"], m.magnets.get(d), d in m.J if m.ac else m.J.get(d, 0) != 0, d in m.eddy], sort_keys=True), []).append(d)
            form = lambda a, b: (a * a + b * b) * w * dx(definedon=m.near); et = tot = 0; Rb = []
            for B in parts:
                r = [(q, self.smoothed(q, 2, B, shape=self.shape)) for q in [*groups.values(), ["~air"]]]; r = [mesh.MaterialCF({d: g[i] for ids, g in r for d in ids}, default=0) for i in (0, 1)]; Rb.append(r)
                with self.bent(): et = et + np.array(Integrate(form(r[0] - B[0], r[1] - B[1]), mesh, element_wise=True)); tot = tot + Integrate(form(r[0], r[1]), mesh)
            self.R["B"] = Rb; self.err["magnetic"] = float(math.sqrt(max(et.sum(), 0) / max(tot + et.sum(), 1e-300))); self.eta += et / max(tot, 1e-300)

        if self.est:
            m = self.est; form = lambda a, b: m.eps * (a * a + b * b) * w * dx(definedon=m.near); et = tot = 0; Re = []
            for E in m.E:
                r = [([d], self.smoothed([d], 2, E, shape=self.shape)) for d in [*m.holds, "~air"]]; r = [mesh.MaterialCF({d: g[i] for ids, g in r for d in ids}, default=0) for i in (0, 1)]; Re.append(r); on_ = mesh.MaterialCF({d: 0 for d in m.metal}, default=1)
                with self.bent(): et = et + np.array(Integrate(form(on_ * (r[0] - E[0]), on_ * (r[1] - E[1])), mesh, element_wise=True)); tot = tot + Integrate(form(r[0], r[1]), mesh)
            self.R["E"] = Re; self.err["static"] = float(math.sqrt(max(et.sum(), 0) / max(tot + et.sum(), 1e-300))); self.eta += et / max(tot, 1e-300)

    def made(self):
        """Heat made inside each region, per volume: by a current, by a given source, by changing fields, and in a fluid that is driven past its walls."""
        T, o = self.G["T"], {}; add = lambda d, q: o.__setitem__(d, o[d] + q if d in o else q)
        for q in self.job.get("sources", []): D = dx(definedon=self.mats([q["region"]])); add(q["region"], self.expr(q["Q"], T) if q.get("Q") is not None else self.expr(q["P"]) / float(Integrate(self.w * D, self.mesh)))
        if "V" in self.G:
            for d in self.conductors: add(d, self.prop("sigma", T) * InnerProduct(grad(self.G["V"]), grad(self.G["V"])))
        if "u" in self.G:
            for d in self.driven(): add(d, self.sheared(self.G["u"], self.prop("mu", T)))
        return o

    def fields(self):
        """Display/probe fields: name -> (CoefficientFunction, regions it exists in)."""
        G, F = self.G, {}; allr = [d["id"] for d in self.job["domains"]]
        if "V" in G:
            J = self.R["J"]; F["V"] = (G["V"], self.conductors); F["J"] = (sqrt(J[0] ** 2 + J[1] ** 2 + 1e-300), self.conductors)
        if "T" in G:
            q = self.R["q"]; F["T"] = (G["T"], allr); F["q"] = (sqrt(q[0] ** 2 + q[1] ** 2 + 1e-300), allr); made = self.made()
            if made: F["made"] = (self.mesh.MaterialCF(made, default=0), list(made))
        if "u" in G:
            u = G["u"]; F["speed"] = (sqrt(u[0] ** 2 + u[1] ** 2 + (G["W"] * G["W"] if "W" in G else 0) + 1e-300), self.fluids); F["vx"] = (u[0], self.planar); F["vy"] = (u[1], self.planar); F["p"] = (G["p"], self.planar)
        if "W" in G: F["vz"] = (G["W"], self.axial); F.setdefault("speed", (sqrt(G["W"] * G["W"] + 1e-300), self.axial))
        if self.plate: F.update(self.P2.fields())
        elif "d" in G:
            d = G["d"]; sx, sy, sxy, sz = self.R["s"]; S = self.solids
            m, r = (sx + sy) / 2, sqrt(((sx - sy) / 2) ** 2 + sxy ** 2 + 1e-300)
            vm = sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * sxy ** 2 + 1e-300)
            if self.metal: top = self.own.MaterialCF({d: q for d, q in self.metal.caps.items()}, default=1e30); vm = IfPos(vm - top, top, vm)      # no metal carries more than it has hardened to
            F.update(svm=(vm, S), s1=(IfPos(m + r - sz, m + r, sz), S), s3=(IfPos(sz - m + r, m - r, sz), S), sxx=(sx, S), syy=(sy, S), sxy=(sxy, S), szz=(sz, S),
                     ux=(d[0], S), uy=(d[1], S), umag=(sqrt(d[0] ** 2 + d[1] ** 2 + 1e-300), S))
            if self.metal: e = self.R["ep"]; F["ep"] = (IfPos(e, e, 0), self.metal.ids)
            Y = [i for i in S if self.dom[i]["mat"].get("yield")]
            with self.apart():
                if Y: F["sf"] = (self.prop("yield", self.G["T"] if "T" in self.G else CF(20.0 if self.still is None else float(self.still)), 0) / (vm + 1.0), Y)
        if self.mag and self.mag.ac: F.update(self.mag.views(self.R["B"]))
        elif self.mag:      # None: everywhere, the air around the part included
            m = self.mag; bx, by = self.R["B"][0]; F.update(B=(sqrt(bx * bx + by * by + 1e-24), None), Bx=(bx, None), By=(by, None), H=(Norm(m.H), None), flux=(m.flux, None))
            if m.soft: F["mur"] = (m.mur, m.soft)
            if m.J or m.eddy: F["Jc"] = (IfPos(m.Jall, m.Jall, -m.Jall), [d for d in self.dom if d in m.J or d in m.eddy])
            have, cf = m.demag()
            if have: F["demag"] = (cf, have)
        if self.est: F.update(self.est.views(self.R["E"]))
        if self.shape: g = self.shape.g; F["gx"], F["gy"] = (g[0], None), (g[1], None)      # how far everything moved, the air too
        return F

    def sample(self):
        """Every field at the corners and edge middles of every triangle."""
        mesh = self.mesh; ids = [d["id"] for d in self.job["domains"]]
        if self.mp is None or self.mp[0] is not mesh or self.mp[1] != mesh.ne:
            lat = [(1, 0), (0, 1), (0, 0), (.5, .5), (0, .5), (.5, 0)]; ir = IntegrationRule(points=lat, weights=[1 / 6] * 6); self.mp = (mesh, mesh.ne, mesh.MapToAllElements(ir, VOL)); self.npts = 6
            self.P = CF((x, y))(self.mp[2]).reshape(-1, 2) / MM; num = {**{d: i for i, d in enumerate(ids)}, "~air": -1, "~far": -2}; self.elreg = np.array([num[e.mat] for e in mesh.Elements(VOL)], dtype=np.int32)
        self.F = self.fields(); self.lasting = {k: np.repeat(np.isin(self.elreg, [ids.index(r) if r != "~air" else -1 for r in regs]) if regs is not None else self.elreg > -2, 6) for k, (_, regs) in self.F.items()}
        far = {k for k in self.F if self._own and k in ("svm", "s1", "s3", "sxx", "syy", "sxy", "szz", "sf", "ux", "uy", "umag", "ep")}; self.every = [(q, m, CF(tuple(self.F[k][0] for k in q)).Compile()) for q, m in (([k for k in self.F if k not in far], self.mp[2]), ([k for k in self.F if k in far], self._own and self._own.MapToAllElements(IntegrationRule(points=[(1, 0), (0, 1), (0, 0), (.5, .5), (0, .5), (.5, 0)], weights=[1 / 6] * 6), VOL))) if q]      # together, so what they share is worked out once
        self.there = far; self.resample()

    def resample(self):
        arr = {"x": self.P[:, 0], "y": self.P[:, 1], "region": self.elreg}
        with self.bent(): V = {k: v for q, m, cf in self.every for k, v in zip(q, np.array(cf(m)).reshape(-1, len(q)).T)}
        for k in self.F: v = V[k].copy(); v[~self.lasting[k]] = np.nan; arr[k] = v
        self.arr = arr

    # probes --------------------------------------------------------------
        self.sane()

    def needs(self):      # which material values this model uses
        on = self.on; return {"E": on["structure"], "yield": on["structure"], "k": on["heat"], "cp": on["heat"], "rho": on["heat"] or on["flow"] or on["structure"], "mu": on["flow"] or on["axial"]}
    def sound(self):
        """The same before anything is solved, for formulas that only depend on the place."""
        need = self.needs(); P = None
        for d in self.job["domains"]:
            for k, name in SOUND.items():
                a = d["mat"].get(k)
                if not isinstance(a, list) or not need[k] or not any(uses(a, q) for q in "xyrz") or uses(a, "T") or uses(a, "t"): continue
                if P is None: P = self.mesh.MapToAllElements(IntegrationRule(points=[(1, 0), (0, 1), (0, 0), (1 / 3, 1 / 3)], weights=[1 / 8] * 4), VOL); mine = np.repeat([e.mat for e in self.mesh.Elements(VOL)], 4); at = CF((x, y))(P).reshape(-1, 2) / MM
                v = np.where(mine == d["id"], np.array(self.expr(a)(P)).reshape(-1), np.inf); n = int(np.argmin(v))
                if not v[n] > 0: raise EngineError("material", f"The formula for the {name} of a material comes to {v[n]:.3g} here. It has to stay above zero wherever it is used.", at=at[n].tolist(), regions=[d["id"]])
    def sane(self):
        """A stiffness, a conductivity or a viscosity given by a formula must stay above zero for the temperatures and places it is used at."""
        T = self.arr.get("T"); need = self.needs()
        for i, d in enumerate(self.job["domains"]):
            at = np.repeat(self.elreg == i, 6)
            for k, name in SOUND.items():
                a = d["mat"].get(k)
                if not isinstance(a, list) or not need[k] or not at.any(): continue
                warm = T[at] if T is not None else np.array([20.0 if self.still is None else float(self.still)]); warm = warm[np.isfinite(warm)]; far = any(uses(a, q) for q in "xyrz")
                if not len(warm): continue
                try: v = np.array(self.expr(a, self.G.get("T"))(self.mp[2])).reshape(-1)[at] if far else np.array([ev(a, {"T": float(q), "pi": math.pi}) for q in np.linspace(warm.min(), warm.max(), 17)], float)
                except (TypeError, EngineError): continue
                low = float(np.nanmin(v)); n = int(np.nanargmin(v)); p = self.P[at][n].tolist() if far else self.P[at][int(np.nanargmin(np.abs(T[at] - np.linspace(warm.min(), warm.max(), 17)[n])))].tolist() if T is not None else None
                if not low > 0: raise EngineError("material", f"The formula for the {name} of a material comes to {low:.3g} " + ("here" if far else f"at {np.linspace(warm.min(), warm.max(), 17)[n]:.4g} °C") + ". It has to stay above zero wherever it is used.", at=p, regions=[d["id"]])

    def shares(self, terms):
        """The heat these edge terms bring in."""
        b = BilinearForm(self.X); o = self.gvec().CreateVector()
        for t in terms: b += t
        b.Apply(self.gvec(), o); return 0.0 - float(o.FV().NumPy()[self.rng["T"]][:self.mesh.nv].sum())

    def totals(self, edges, qty, whole=False):
        """Total heat, force, current or flow through edges. Heat, force and current come from the balance of the equations at the nodes."""
        import rim
        if qty == "mflux":
            with self.bent(): return self.mag.edge_flux(edges)
        if qty not in ("Rx", "Ry", "Rz") and self.aflow() is self.shape and self.shape and not self.shape.depth:
            with self.aflow(): return self.totals(edges, qty, whole)
        if qty == "flowrate": return Integrate(self.G["u"] * specialcf.normal(2) * self.we * ds(definedon=self.bnd(edges)), self.mesh)
        if qty in ("Rx", "Ry", "Rz"):
            if self.beam: raise EngineError("probe", "A beam's supports are at its ends, not on this drawing.")
            return rim.hold(self, edges, ("Rx", "Ry", "Rz").index(qty))
        if qty in ("Fx", "Fy"): return rim.drag(self, edges, int(qty == "Fy"))
        return rim.flux(self, {"heat": "T", "current": "V"}[qty], edges, whole)

    def probe(self, p):
        k, q = p["kind"], p["qty"]
        if q in CHANNEL:      # several channels: flow and heat add up, of the rest the highest counts
            v = [c.get(CHANNEL[q], float("nan")) for c in self.channels() if set(c["regions"]) & set(p.get("regions", []))]
            if not v: raise EngineError("probe", "Nothing flows through the page here.")
            v = float(sum(v) if q in ("tflow", "theat") else max(v))
            if not math.isfinite(v): raise EngineError("probe", "This has no value here, because no heat reaches the fluid.")
            return {"value": v}
        if q in MAGNETIC:
            if not self.mag: raise EngineError("probe", "That quantity isn't being solved for.")
            with self.bent(): return {"value": self.mag.probe(p)}
        if q in STATIC:
            if not self.est: raise EngineError("probe", "That quantity isn't being solved for.")
            with self.bent(): return {"value": self.est.probe(p)}
        if k == "contact":
            if not self.contact: raise EngineError("probe", "That quantity isn't being solved for.")
            return self.contact.measure(p["of"], q)
        if k == "whole": return {"value": self.whole(q, int(p.get("n") or 1))}
        if k == "ref":
            o = (getattr(self, "pinned", None) or {}).get(p["of"])
            if not o: raise EngineError("probe", "That quantity isn't being solved for.")
            return {"value": {"rux": o["move"][0], "ruy": o["move"][1], "rturn": o["move"][2], "rFx": o["held"][0] + o["spring"][0], "rFy": o["held"][1] + o["spring"][1], "rM": o["held"][2] + o["spring"][2]}[q]}
        if k == "point":
            if q not in self.F: raise EngineError("probe", "That quantity isn't being solved for.")
            X, Y = p["x"] * MM, p["y"] * MM; cf, regs = self.F[q]
            if self.mag and q in ("B", "Bx", "By", "H") and math.hypot(p["x"] - self.mag.space["c"][0], p["y"] - self.mag.space["c"][1]) > .995 * self.mag.space["R1"]:
                b = self.mag.beyond((p["x"], p["y"])); b, n = b if self.mag.ac else (b, float(np.hypot(*b))); return {"value": {"B": n, "Bx": float(b[0]), "By": float(b[1]), "H": n / (4e-7 * math.pi)}[q], "at": [p["x"], p["y"]]}
            if self.est and q in ("E", "Ex", "Ey", "D", "pot") and math.hypot(p["x"] - self.est.space["c"][0], p["y"] - self.est.space["c"][1]) > .995 * self.est.space["R1"]:
                import charges; b = self.est.beyond((p["x"], p["y"])); return {"value": {"E": b[0], "Ex": b[1], "Ey": b[2], "pot": b[3], "D": b[0] * charges.EPS0}[q], "at": [p["x"], p["y"]]}
            mesh = self.own if q in self.there else self.mesh
            try: mip = mesh(X, Y)
            except Exception: raise EngineError("probe", "This point is outside the model.")
            ids = [d["id"] for d in self.job["domains"]]; name = lambda m: (lambda i: ids[i] if i >= 0 else "~air" if i == -1 else "~far")(self.elreg[m.nr])
            if regs is not None and name(mip) not in regs:      # a point on a surface: take the side where the quantity lives
                near = 1e-6 * float(np.ptp(np.array([q for s in self.job["segs"] for q in s["pts"]]), axis=0).max()) * MM
                for a in range(16):
                    try: m = mesh(X + near * math.cos(a * math.pi / 8), Y + near * math.sin(a * math.pi / 8))
                    except Exception: continue
                    if name(m) in regs: mip = m; break
            if regs is not None and name(mip) not in regs: raise EngineError("probe", "This quantity doesn't exist in the region at this point.")
            with self.bent(): return {"value": float(cf(mip)), "at": [p["x"], p["y"]]}
        if k == "edge":
            if p["agg"] == "total": return {"value": float(self.totals(p["edges"], q))}
            i = self.edge_samples(p["edges"], self.F[q][1])        # (segments, 3): start, middle, end
            if not len(i): raise EngineError("probe", "This quantity doesn't exist on that edge.")
            v = self.arr[q][i]
            if p["agg"] == "avg":
                X = self.P[i]; d = np.stack([-3 * X[:, 0] + 4 * X[:, 1] - X[:, 2], X[:, 2] - X[:, 0], X[:, 0] - 4 * X[:, 1] + 3 * X[:, 2]], 1)
                g = np.hypot(d[..., 0], d[..., 1]) * np.array([1, 4, 1]) / 6 * (X[..., 0] if self.axi else 1); return {"value": float((v * g).sum() / g.sum())}
            j = int(np.argmax(v) if p["agg"] == "max" else np.argmin(v)); return {"value": float(v.ravel()[j]), "at": self.P[i.ravel()[j]].tolist()}
        cf, regs = self.F[q]; ids = [d["id"] for d in self.job["domains"]]; regs = [r for r in p["regions"] if regs is None or r in regs]
        if not regs: raise EngineError("probe", "This quantity doesn't exist in that region.")
        if p["agg"] in ("avg", "total"):
            with self.apart() if q in self.there else self.aflow() if q in CARRIED else contextlib.nullcontext(): D = self.mats(regs); I = Integrate(cf * self.w * dx(definedon=D), self.mesh); return {"value": float(I / (Integrate(self.w * dx(definedon=D), self.mesh) if p["agg"] == "avg" else 1))}
        m = np.repeat(np.isin(self.elreg, [ids.index(r) for r in regs]), 6); i = np.flatnonzero(m); v = self.arr[q][i]
        j = int(np.argmax(v) if p["agg"] == "max" else np.argmin(v)); return {"value": float(v[j]), "at": self.P[i[j]].tolist()}

    def measure(self):
        out = []
        for p in self.job["probes"]:
            try: out.append({"id": p["id"], **self.probe(p)})
            except EngineError as e: out.append({"id": p["id"], "error": e.msg})
            except KeyError: out.append({"id": p["id"], "error": "That quantity isn't being solved for."})
        return out

    def whole(self, q, n):      # of the whole part: a natural frequency, what it can take before it buckles, or a property of a beam's section
        if q in ("closed", "eased", "snapf", "snapU", "snapI"):      # how a gap closes
            f = self.meta.get("follow"); s = (f or {}).get("snap") or {}
            if not f and not self.shape: raise EngineError("probe", "The pull keeps to the shape as drawn here, so no gap closes.")
            v = self.shape.closed()[0] if q == "closed" else f.get("eased") if q == "eased" else s.get("times" if q == "snapf" else q[-1], math.inf if s.get("factor") == math.inf else None)
            if s.get("touch") and q.startswith("snap"): raise EngineError("probe", "The parts meet before the pull runs away from them, so nothing snaps.")
            if v is None: raise EngineError("probe", f"There is no single {'voltage' if q == 'snapU' else 'current'} here. Measure the room before it snaps shut instead." if q in ("snapU", "snapI") and s else "This can't be read over time." if self.clock else "The snap isn't being looked for.")
            return float(v)
        m = getattr(self, "modal", None) or {}; s = m.get("section") or {}
        if q == "freq":
            f = m.get("frequencies")
            if f is None: raise EngineError("probe", "Natural frequencies aren't being solved for.")
            if len(f) < n: raise EngineError("probe", f"Only {len(f)} natural frequencies were found. Ask for more in Set up.")
            return f[n - 1]["value"]
        if q in ("factor", "pcr"):
            f = m.get("factor")
            if f is None: raise EngineError("probe", "Buckling isn't being solved for." if m.get("ends") != "free" and self.on["structure"] and getattr(self, "loaded", True) else "Nothing pushes on the part, so nothing can buckle.")
            if not math.isfinite(f): raise EngineError("probe", "The loads don't squeeze anything enough to buckle it.")
            if q == "factor":
                if m.get("unloaded"): raise EngineError("probe", "The beam carries no load yet. Give it a push or a bending moment, or measure the push at buckling.")
                return f
            if not self.beam: raise EngineError("probe", "The push at buckling is for beams. Use the buckling factor here.")
            if m.get("push") is None: raise EngineError("probe", "Other loads act as well as the push. Use the buckling factor.")
            return f * m["push"]
        if q == "weight" and not self.beam and self.on["structure"]:
            if any(self.dom[d]["mat"].get("rho") in (None, "") for d in self.solids): raise EngineError("probe", "A material has no density, so its weight isn't known.")
            return float(Integrate((self.P2.mass if self.plate else self.prop("rho", self.G.get("T")) * self.w) * dx(definedon=self.mats(self.solids)), self.mesh))
        if q in ("soaked", "first", "gives"):      # of metal that yields
            if not self.metal: raise EngineError("probe", "Nothing here can yield.")
            if q == "soaked": return self.metal.energy()
            v = (self.meta.get("path") or {}).get("reach" if q == "first" else "gives")
            if v is None: raise EngineError("probe", "It carries the whole load without giving way." if q == "gives" and "path" in self.meta else "This can't be read here.")
            return float(v)
        v = {"area": s.get("area"), "I1": s.get("I1"), "I2": s.get("I2"), "Jt": s.get("J"), "weight": s.get("mass") and s["mass"] * m["length"] * MM}.get(q)
        if v is None: raise EngineError("probe", "This belongs to a beam's section.")
        return float(v)

    def edge_samples(self, edges, regions):
        """Sample indices (start, middle, end) for every mesh segment on these edges, read from the side
        where the quantity exists."""
        ids = [d["id"] for d in self.job["domains"]]; ok = {ids.index(r) if r != "~air" else -1 for r in regions} if regions else set(); out = []; loc = {(0, 1): 3, (1, 2): 4, (0, 2): 5}; m = self.mesh
        for be in self.bnd(edges).Elements():
            both = list(m[be.edges[0]].elements)
            if regions is None: both = sorted(both, key=lambda el: self.elreg[el.nr])[:1] if min(self.elreg[el.nr] for el in both) > -2 else []; ok = {self.elreg[el.nr] for el in both}      # a magnetic field is read in the air beside the edge, where there is any
            for el in sorted(both, key=lambda el: self.elreg[el.nr]) if -1 in ok else both:
                if self.elreg[el.nr] in ok:
                    vs = list(m[el].vertices); a, b = vs.index(be.vertices[0]), vs.index(be.vertices[1]); out.append((el.nr * 6 + a, el.nr * 6 + loc[(min(a, b), max(a, b))], el.nr * 6 + b)); break
        return np.array(out, dtype=int).reshape(-1, 3)

    def hotspots(self, n=5):
        """Distinct local stress peaks, with how much smoothing changed them."""
        if "svm" not in self.arr: return []
        v = np.nan_to_num(self.arr["svm"], nan=0); sx, sy, sxy, sz = self.sig[0], self.sig[1], self.sig[2], self.sig[3]
        raw = self.P2.worst() if self.plate else sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * sxy ** 2 + 1e-300)
        tiny = 1e-6; ir = IntegrationRule(points=[(a * (1 - tiny) + tiny / 3, b * (1 - tiny) + tiny / 3) for a, b in ((1, 0), (0, 1), (0, 0), (.5, .5), (0, .5), (.5, 0))], weights=[1 / 6] * 6)   # a hair inside: u/r is 0/0 on the axis
        rv = np.array(raw(self.own.MapToAllElements(ir, VOL))).reshape(-1)
        ids = [d["id"] for d in self.job["domains"]]; at = self.own; D = at.Materials("|".join(self.solids)); mean = Integrate(self.F["svm"][0] * self.w * dx(definedon=D), at) / Integrate(self.w * dx(definedon=D), at)
        own = np.repeat(np.isin(self.elreg, [ids.index(d) for d in self.solids]), 6); out = []; L = max(np.ptp(self.P[own, 0]), np.ptp(self.P[own, 1])) if self.open else max(np.ptp(self.P[:, 0]), np.ptp(self.P[:, 1])); m = v.copy()
        # a point below the highest one of the triangles around it can't be a peak: this spares comparing it with every other point
        T = self.P.reshape(-1, 6, 2); solid_ = np.isin(self.elreg, [ids.index(d) for d in self.solids]); near_ = max(np.hypot(*(T[solid_, a] - T[solid_, b]).T).max() for a, b in ((0, 1), (1, 2), (2, 0))) < 0.04 * L
        if near_:
            _, node = np.unique(np.round(self.P / (self.tolp * 3)).astype(np.int64) @ np.array([1 << 26, 1]), return_inverse=True); node = node.reshape(-1); top = np.zeros(node.max() + 1); np.maximum.at(top, node, np.repeat(v.reshape(-1, 6).max(1), 6)); m[v < 0.9999 * top[node]] = 0
        o = np.flatnonzero(m > 0); o = o[np.argsort(-v[o], kind="stable")]; at = self.P[own]; vo = v[own]; mo = np.flatnonzero(own)      # only where there is stress
        for i in o:
            if m[i] <= 0: continue
            p = self.P[i]; d = np.hypot(*(at - p).T); near = d < 0.04 * L
            if v[i] < vo[near].max() * 0.9999: m[i] = 0; continue
            same = np.zeros(len(v), bool); same[mo[d < self.tolp * 3]] = True; el = i // 6; tri = self.P[el * 6:el * 6 + 3]; size = float(np.max(np.hypot(*(tri - np.roll(tri, 1, 0)).T)))
            spread = float((rv[same & (v > 0)].max() - rv[same & (v > 0)].min()) / max(v[i], 1e-300))
            out.append({"at": p.tolist(), "value": float(v[i]), "ratio": float(v[i] / max(mean, 1e-300)), "jump": spread, "size": size, "region": ids[self.elreg[el]]}); m[mo[near]] = 0
            if len(out) >= n: break
        return out

    def balance(self):
        out = {}
        if self.on["heat"]:
          with self.aflow():
            outer = [e for e in self.seg if len(self.edge_sides(e)) == 1]; r = self.vol_residual()[self.rng["T"]]; fs = self.G["T"].space
            into = {}
            for b in self.job["bcs"]:
                if b["kind"] in ("temperature", "convection", "radiation", "heatflux", "heatpower", "inlet") and b["edges"]:
                    own = [t for es, t, _ in self.neu.get("T", []) if es is b["edges"] or b["kind"] == "inlet" and len(es) == 1 and es[0] in b["edges"]] if b["kind"] != "temperature" else []
                    try: into[b["id"]] = self.shares(own) if own else self.totals(b["edges"], "heat", True)      # two conditions can lie on one edge, so each counts what it brings itself
                    except EngineError: pass
            tot = 0.0; src = self.on["electric"] and Integrate(self.prop("sigma", self.G["T"]) * InnerProduct(grad(self.G["V"]), grad(self.G["V"])) * self.w * dx(definedon=self.mats(self.conductors)), self.mesh) or 0.0
            for q in self.job.get("sources", []):
                D = self.mats([q["region"]]); src += Integrate(self.expr(q["Q"], self.G["T"]) * self.w * dx(definedon=D), self.mesh) if q.get("Q") is not None else float(Integrate(self.expr(q["P"]) * dx(definedon=D), self.mesh) / Integrate(CF(1) * dx(definedon=D), self.mesh))
            for q in self.faces(): into[q["id"]] = -float(Integrate(self.expr(q["h"]) * q["sides"] * (self.G["T"] - self.expr(q["Tinf"])) * dx(definedon=self.mats(q["regions"])), self.mesh))
            if self.on["flow"] and self.driven(): src += Integrate(self.sheared(self.G["u"], self.prop("mu", self.G["T"])) * self.w * dx(definedon=self.mats(self.driven())), self.mesh)      # shearing the fluid makes heat, too
            if self.on["axial"]: src += sum(c["drop"] * c["flow"] for c in self.channels())
            out["heat"] = {"generated": float(src), "into": {k: float(v) for k, v in into.items()}}
            if self.rate is not None: out["heat"]["stored"] = float(self.rate[self.rng["T"]][:self.mesh.nv].sum())      # what warming up takes
            if self.rate is not None and self.swims:      # and what comes of the fluid's corner of the mesh growing or shrinking
                g = self.shape.speed; out["heat"]["stored"] += float(Integrate(self.prop("rho") * self.prop("cp", self.G["T"]) * (self.G["T"] - float(self.job.get("Tref", 20))) * (Trace(Grad(g)) + (g[0] / x if self.axi else 0)) * self.w * dx(definedon=self.mats(self.planar)), self.mesh))
            if self.on["axial"]: out["heat"]["carriedOut"] = float(sum(c["heat"] for c in self.channels()))
            if self.on["flow"]:
                n = specialcf.normal(2); T0 = float(self.job.get("Tref", 20)); c = out["heat"].get("carriedOut", 0.0) - sum(out["heat"]["into"].pop(b["id"], 0.0) for b in self.bcs("inlet"));      # what comes in counts at the temperature it comes with
                gross = 0.0; T, un = self.G["T"], self.G["u"] * n
                for d in self.planar:
                    es = [e for e in outer if d in self.edge_sides(e)]; m = self.dom[d]["mat"]
                    if not es: continue
                    B = ds(definedon=self.bnd(es)); hold = sum(q * self.expr(m["cp"], T0 + g * (T - T0)) for g, q in ((.5 - math.sqrt(.15), 5 / 18), (.5, 8 / 18), (.5 + math.sqrt(.15), 5 / 18)))      # per degree, from T0 to what it is there
                    f = self.expr(m["rho"], T) * hold * un * self.we; c += Integrate(f * (T - T0) * B, self.mesh); size = IfPos(f, f, -f); a, b = Integrate(size * B, self.mesh), Integrate(size * T * B, self.mesh); gross += Integrate(size * IfPos(T - b / a, T - b / a, b / a - T) * B, self.mesh) / 2 if a else 0
                out["heat"]["carriedOut"] = float(c); out["heat"]["moved"] = float(gross)      # moved: what the flow carries from its warm places to its cold ones
        if self.on["structure"] and not self.beam:
            h = self.V.ndof // 2; nv = self.own.nv; at_ = (0, h, self.V.ndof) if self.plate else (0, h); carried = self.carried(); ap = [float(carried[a:a + nv].sum()) for a in at_]; re = [float(self.reaction[a:a + nv][~self.sfree[a:a + nv]].sum()) for a in at_]; soft = self.pushback([e for e, (kind, _) in self.yields.items() if kind == "roller" or not self.plate]); re[0] += float(soft[0]); re[1] += float(soft[1])
            out["force"] = {"applied": ap, "reaction": [r_ + sum(q[k] for q in self.grip.values()) for k, r_ in enumerate(re)], "size": float(sum(np.abs(np.where(self.sfree[a:a + nv], 0, self.reaction[a:a + nv])).sum() for a in at_))}      # size: all that supports push and pull, also where it cancels
            if self.grip: out["points"] = self.grip
            if self.ties:
                out["refs"] = self.pinned
                for q in self.pinned.values():
                    for k in (0, 1): out["force"]["reaction"][k] += q["held"][k] + q["spring"][k]; out["force"]["size"] += abs(q["held"][k] + q["spring"][k])
            if self.plate: out["force"]["bed"] = self.P2.bedding()
        if self.on["axial"]:
            with self.aflow(): out["through"] = self.channels()
        if self.on["flow"]:
          with self.aflow():
            n = specialcf.normal(2); g = lambda k: float(Integrate(self.G["u"] * n * self.we * ds(definedon=self.bnd(self.edges_of(k))), self.mesh)) if self.edges_of(k) else 0.0
            i, o = g("inlet"), g("outlet"); out["flow"] = {"in": -i, "out": o}
            if self.edges_of("inlet") and self.edges_of("outlet"): un = self.G["u"] * n; out["flow"]["back"] = float(Integrate(IfPos(un, 0, -un) * self.we * ds(definedon=self.bnd(self.edges_of("outlet")), bonus_intorder=6), self.mesh)) / max(abs(o), 1e-300)      # what turns round at the outlet, as a share of what leaves
            best = None
            for g in self.streams:
                past = self.obstacle(g)
                if past:      # an open stream round something: judged by the size of that thing and the speed that comes in
                    q = self.scales(g); es = [e for e in self.edges_of("inlet") if self.edge_sides(e) & set(g)]; um = abs(float(Integrate(self.G["u"] * n * self.we * ds(definedon=self.bnd(es)), self.mesh) / Integrate(self.we * ds(definedon=self.bnd(es)), self.mesh))); Re = q["rho"] * um * past * MM / q["mu"]
                    if best is None or Re / 200 > best["Re"] / best.get("most", 2000): best = dict(Re=float(Re), Dh=float(past), umax=um, past=True, most=200)
                    continue
                q = self.scales(g); D = self.mats(g); w_ = [e for e in self.walls if self.edge_sides(e) & set(g)]; A = q["L"] ** 2; per = Integrate(CF(1) * ds(definedon=self.bnd(w_)), self.mesh) if w_ else q["L"]
                Dh = 4 * A / max(per, 1e-30); sp_ = self.arr["speed"].reshape(len(self.elreg), -1)[np.isin(self.elreg, [i for i, d in enumerate(self.job["domains"]) if d["id"] in g])]; um = float(np.nanmax(sp_)); Re = q["rho"] * um * Dh / q["mu"]
                es = [e for e in self.edges_of("inlet") if self.edge_sides(e) & set(g)]
                if es and not self.axi: Re = min(Re, 2 * q["rho"] * abs(float(Integrate(self.G["u"] * n * ds(definedon=self.bnd(es)), self.mesh))) / q["mu"])      # between two walls it is the average speed that counts, and that times the distance is the same all along
                if best is None or Re / 2000 > best["Re"] / best.get("most", 2000): best = dict(Re=float(Re), Dh=float(Dh / MM), umax=um)
            out["flow"].update(best)
        return out

    # CalculiX ------------------------------------------------------------
    def ccx_deck(self, back=None):
        """Same mesh, same loads as a CalculiX input file (structure only)."""
        if not self.on["structure"] or self.beam: return None
        if self.plate: return self.P2.deck()
        with self.apart(): return self.deck(back)
    def deck(self, back=None):      # back: what still holds the part once the load comes off again, (free movements, held points)
        if self.job["physics"].get("largeDeflection"): nl = ", NLGEOM"
        else: nl = ""
        typ = {"stress": "CPS6", "strain": "CPE6", "axi": "CAX6"}[self.job["mode"]]; mesh = self.mesh; nv = mesh.nv; h1 = H1(mesh, order=2, definedon=self.mats(self.solids))      # numbers its unknowns as one direction of the movement does
        keep = [(e.nr, e) for e in mesh.Elements(VOL) if e.mat in self.solids]; P = self.P / 1.0; num, co, els = {}, {}, []
        ends = {}
        for nr, e in keep:
            vs = [v.nr for v in e.vertices]; mid = {}
            for ed in e.edges:
                a, b = [v.nr for v in mesh[ed].vertices]; k = mid[frozenset((a, b))] = h1.GetDofNrs(ed)[0]; ends[k] = (a, b)
            c = vs + [mid[frozenset((vs[0], vs[1]))], mid[frozenset((vs[1], vs[2]))], mid[frozenset((vs[2], vs[0]))]]
            L = P[nr * 6:nr * 6 + 6]
            for d, q in zip(c, (L[0], L[1], L[2], L[3], L[4], L[5])): co[d] = q
            els.append((nr + 1, c, e.mat, L))
        used = sorted(co); num = {d: i + 1 for i, d in enumerate(used)}; o = ["*HEADING", "Exported from Multiplane. Units: mm, N, MPa, deg C"] + (["** CalculiX gives thin-plate elements their real thickness. Where a part is about as thick as it is wide, it comes out a few percent stiffer than a true thin plate."] if self.job["mode"] == "stress" else []) + (["** With small movements, CalculiX lets a long section that yields move a few percent too far. With *STEP, NLGEOM the two agree."] if self.metal and self.job["mode"] == "strain" and not self.job["physics"].get("largeDeflection") else []) + (["** The pressure turns with its edges. This file has the forces as they are in the end, so the end agrees and the way there may not"] if self.turn else []) + ["*NODE, NSET=NALL"]
        o += [f"{num[d]}, {co[d][0]:.9g}, {co[d][1]:.9g}, 0" for d in used]
        for i, r in enumerate(self.solids, 1):
            o.append(f"*ELEMENT, TYPE={typ}, ELSET=R{i}")
            for nr, c, m, L in els:
                if m == r:
                    area = (L[1][0] - L[0][0]) * (L[2][1] - L[0][1]) - (L[2][0] - L[0][0]) * (L[1][1] - L[0][1])
                    if area < 0: c = [c[0], c[2], c[1], c[5], c[4], c[3]]
                    o.append(f"{nr}, " + ", ".join(str(num[d]) for d in c))
        Tref = float(self.job.get("Tref", 20))
        for i, r in enumerate(self.solids, 1):
            m = self.dom[r]["mat"]; val = lambda k, T, d=0.0: float(CF(ev(m.get(k) if m.get(k) is not None else d, {"T": T, "x": 0, "y": 0, "r": 0, "z": 0, "pi": math.pi}))(mesh(*self._mid()))) 
            Ts = [Tref] if not any(uses(m.get(k), "T") for k in ("E", "nu", "alpha")) else list(np.linspace(np.nanmin(self.arr["T"]), np.nanmax(self.arr["T"]), 12))
            o += [f"*MATERIAL, NAME=M{i}", "*ELASTIC"] + [f"{val('E',t)/1e6:.9g}, {val('nu',t):.9g}, {t:.6g}" for t in Ts] + [f"*EXPANSION, ZERO={Tref:.6g}"] + [f"{val('alpha',t):.9g}, {t:.6g}" for t in Ts] + (self.metal.deck(r, val, Tref) if self.metal and r in self.metal.ids else []) + [f"*SOLID SECTION, ELSET=R{i}, MATERIAL=M{i}", f"{self.job['thickness']:.9g}" if typ != "CAX6" else ""]
        o = [l for l in o if l]; h = self.V.ndof // 2; vec = self.G["d"].vec.FV().NumPy()
        # P2 hierarchical dofs -> nodal values: mid-edge value = mean of ends + bubble at the midpoint
        o.append("*BOUNDARY")
        dv = np.array(self.G["d"](mesh.MapToAllElements(IntegrationRule(points=[(1, 0), (0, 1), (0, 0), (.5, .5), (0, .5), (.5, 0)], weights=[1 / 6] * 6), VOL))).reshape(-1, 6, 2)
        done = set()
        for (nr, c, m, L) in els:
            c0 = c; e = nr - 1
            for j, d in enumerate(c0):
                if d in done: continue
                done.add(d)
                for k in (0, 1):
                    if not self.sfree[k * h + d]: o.append(f"{num[d]}, {k+1}, {k+1}, {dv[e, j, k]/MM:.9g}")
        # what acts on the hierarchical functions -> what acts on nodes (vertex_L = vertex_H - half of adjacent mid forces). NGSolve's edge function is c * la * lb; c follows from its value in the middle
        g = GridFunction(H1(mesh, order=2)); gv = g.vec.FV().NumPy(); gv[:] = 0; gv[nv:] = 1; s_mid = {}; mv = np.array(g(mesh.MapToAllElements(IntegrationRule(points=[(.5, .5), (0, .5), (.5, 0)], weights=[1 / 3] * 3), VOL))).reshape(-1, 3)
        for nr, c, m, L in els:
            for j in range(3): s_mid[c[3 + j]] = mv[nr - 1, j]
        def nodal(f):
            F = np.zeros(len(f)); F[:nv] = f[:nv]
            for d in used:
                if d >= nv: q = f[d] / s_mid[d]; F[d] += q; a, b = ends[d]; F[a] -= 0.5 * q; F[b] -= 0.5 * q
            return F
        soft, slant = self.bcs("spring"), {}; at_ = lambda es: [int(d) for d in np.flatnonzero(np.array(list(h1.GetDofs(self.bnd(es))), bool)) if int(d) in num]
        if soft:      # springs, shared out to the nodes of their edges
            z = h1.TestFunction(); f = LinearForm(h1); f += 0 * z * dx(definedon=self.mats(self.solids))
            for b in soft: f += self.expr(b["k"]) * z * self.we * ds(definedon=self.bnd(b["edges"]))
            f.Assemble(); kn = nodal(f.vec.FV().NumPy()) / (1.8e5 if self.axi else 1e3); top = kn.max(); n_ = max(nr for nr, _, _, _ in els)
            for q, d in enumerate(d for d in used if kn[d] > 1e-9 * top):
                for k in (0, 1): i_ = n_ + 1 + 2 * q + k; o += [f"*ELEMENT, TYPE=SPRING1, ELSET=S{i_}", f"{i_}, {num[d]}", f"*SPRING, ELSET=S{i_}", f"{k+1}", f"{kn[d]:.9e}"]
        for q in [q for q, (kind, _) in self.yields.items() if kind == "roller"]:      # rollers on slanted and round edges: no movement along the normal
            for d in at_([q]): slant.setdefault(d, []).append(self.across(q, np.array(co[d], float) * MM))
        for d, ways in slant.items():
            held_ = [k for k in (0, 1) if not self.sfree[k * h + d]]; ways = ways + [np.eye(2)[k] for k in held_]
            if len(held_) == 2: continue
            if any(abs(ways[0][0] * w_[1] - ways[0][1] * w_[0]) > 1e-6 for w_ in ways[1:]): o += ["*BOUNDARY"] + [f"{num[d]}, {k+1}, {k+1}, 0" for k in (0, 1) if k not in held_]; continue      # held in two directions, so it can't move at all
            if held_: continue
            a_, b_ = (0, 1) if abs(ways[0][0]) >= abs(ways[0][1]) else (1, 0); o += ["*EQUATION", "2", f"{num[d]}, {a_+1}, {ways[0][a_]:.12g}, {num[d]}, {b_+1}, {ways[0][b_]:.12g}"]
        if any(p for p in self.held) and (soft or slant): o.append("*BOUNDARY")
        for _, p, k, _, _, _, g_ in self.held:      # the export holds the nearest node
            d = min(used, key=lambda q: (co[q][0] - p[0]) ** 2 + (co[q][1] - p[1]) ** 2); o.append(f"{num[d]}, {k+1}, {k+1}, {g_/MM:.9g}")
        if self.on["heat"]:
            o += [f"*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"NALL, {Tref:.9g}"]
        if self.ties: more, push = self.ties.deck(h1, nodal, num, co, nl); o += more
        if self.contact: o += self.contact.deck({nr: [num[d] for d in c] for nr, c, _, _ in els})
        if self.metal: nl += ", INC=2000"
        o += [f"*STEP{nl}", "*STATIC" + ("" if not self.contact and not self.metal else "\n.02, 1, 1e-6, .025" if self.metal else "\n.05, 1, 1e-6, .05" if self.contact.rubs else "\n.25, 1")]      # rubbing depends on the path, and CalculiX counts what slides before touching as rubbing: small steps
        if self.on["heat"]:
            o.append("*TEMPERATURE"); TT = self.arr["T"].reshape(-1, 6); seen = set()
            for nr, c, m, L in els:
                for j, d in enumerate(c):
                    if d not in seen: seen.add(d); o.append(f"{num[d]}, {TT[nr-1, j]:.9g}")
        F = np.stack([nodal(q) for q in (self.carried() - (self.ties.loads(True) if self.ties else 0)).reshape(2, h)])
        nz = [(d, k) for d in used for k in (0, 1) if abs(F[k, d]) > 1e-12 * max(np.abs(F).max(), 1e-300)]
        if nz: o.append("*CLOAD"); o += [f"{num[d]}, {k+1}, {F[k, d]:.9g}" for d, k in nz]
        if self.ties and push: o += ([] if nz else ["*CLOAD"]) + push
        o += ["*NODE PRINT, NSET=NALL", "U", "*NODE FILE, OUTPUT=2D", "U", "*EL FILE, OUTPUT=2D", "S" + (", PEEQ" if self.metal else ""), "*END STEP", ""]
        if back:      # and the load comes off again
            out = o[o.index("*NODE PRINT, NSET=NALL"):]; o += [f"*STEP{nl}", "*STATIC", ".05, 1, 1e-6, .1", "*BOUNDARY, OP=NEW"] + [f"{num[d]}, {k+1}, {k+1}, 0" for d in used for k in (0, 1) if not back[0][k * h + d]]
            for _, p, k, _, _, K_, _ in back[1]:
                if K_: o.append(f"{num[min(used, key=lambda q: (co[q][0] - p[0]) ** 2 + (co[q][1] - p[1]) ** 2)]}, {k+1}, {k+1}, 0")
            o += [f"{w}, {w.split(', ')[1]}, 0" for (i, j), w in (self.ties.ways if self.ties else {}).items() if back[2][i][0][j]]      # points that were not moved stay held
            o += (["*TEMPERATURE", f"NALL, {Tref:.9g}"] if self.on["heat"] else []) + (["*CLOAD, OP=NEW", f"{num[nz[0][0]]}, {nz[0][1]+1}, 0" if nz else push[0].rsplit(", ", 1)[0] + ", 0"] if nz or self.ties and push else []) + out
        return "\n".join(o)

    def _mid(self): p = self.mesh.vertices[0].point; return p[0], p[1]


def solve(job, log=lambda *a: None):
    job = outward(job); r = Run(job, log); t = time.time(); size = job["mesh"].get("scale", 1.0); r.mesh = build_mesh(job, size); cap = job["mesh"].get("cap")
    for _ in range(4):      # a phone: coarsen until the problem fits its memory
        n = r.unknowns() if cap else 0
        if n <= (cap or 0): break
        size *= max(1.03, (n / cap) ** 0.66); r.mesh = build_mesh(job, size); r.meta["eased"] = size / job["mesh"].get("scale", 1.0)
    r.job = job = {**job, "mesh": {**job["mesh"], "scale": size}}
    r.thick(); r.tick("mesh", t); passes = int(job["mesh"].get("adapt", 0)); hist = []; base = job.get("sources", [])
    L = max(abs(c) for s in job["segs"] for p in s["pts"] for c in p) or 1.0; r.tolp = L * 1e-6
    r.sound(); import life; r.life = life.of(r)
    if job.get("time"):
        import march; most = max(24, int(4e7 / (64 * (r.mesh.nv + r.mesh.nedge)))) if cap else 1e9      # a phone keeps at most about 40 MB of moments
        if job["time"].get("frames", 60) > most: job = r.job = {**job, "time": {**job["time"], "frames": most}}; r.meta["thinned"] = most
        return march.story(r)
    import yielding; path = job.get("path") if yielding.wanted(r) else None
    touch = int(job["mesh"].get("touch", 0)) if job.get("contacts") else 0      # more rounds just where parts touch along a stretch too short for the mesh
    for k in range(max(passes, touch) + 1):
        r.G = {}; r.__dict__.pop("_vr", None); log("solving coupled fields" if any(r.on[a] for a in ("electric", "heat", "flow", "axial")) else "solving")
        r.mag = r.est = r.shape = r.pair = r.stream = None; r.flowed = False; r.partners = []; more = []
        if r.on["magnetic"]:
            import magnetics; r.mag = magnetics.of(r)
            if r.mag.ac: log("solving the alternating field"); r.partners.append(r.mag); r.mag.begin()
            if r.on["heat"]: more += r.mag.heat()
        if r.on["static"]:
            import charges; r.est = charges.Static(r)
            if r.est.heats(): log("solving the electric field"); r.partners.append(r.est); r.est.solve(); more += r.est.heat()      # its heat has to be there before the temperature
        if more: job = r.job = {**job, "sources": [*base, *more]}
        r.solve_fields()
        if r.mag: log("solving the magnetic field") if not r.mag.ac else None; r.mag.solve()
        if r.est: log("solving the electric field"); r.est.solve()
        want = r.on["structure"] and (job.get("modes") or {}); want = want if want and (want.get("freq") or want.get("buckling")) else None
        if path:
            r.hist = hist
            if k >= passes:      # the load goes on a little at a time
                import march; size_ = lambda: sum(r.meta.get(q, 0) for q in ("dofs", "dofsS", "dofsM", "dofsE")); r.judge = k < touch and (lambda: size_() * 1.2 < min(cap or 1e99, job["mesh"].get("maxdofs", 60000)))
                try: return march.story(r)
                except yielding.Rough as e: r.clock = None; r.finer(e.mark); continue      # metal that flows makes parts touch along more than was known before
            r.calm = True      # where to refine is judged as if nothing yielded
        if r.on["structure"]:
            log("solving structure"); r.solve_structure(); r.calm = False
            if r.beam and not want: r.modal = dict(section=r.B.info, length=job["thickness"], ends=r.B.ends)
        t = time.time(); r.recover(); r.tick("recover", t); dofs = r.meta.get("dofs", 0) + r.meta.get("dofsS", 0) + r.meta.get("dofsM", 0) + r.meta.get("dofsE", 0); hist.append({"dofs": dofs, "err": dict(r.err)})
        if k == max(passes, touch) or dofs > job["mesh"].get("maxdofs", 60000): break
        mark = np.zeros(len(r.eta), bool)
        if k < passes and r.eta.sum() > 0: o = np.argsort(-r.eta); c = np.cumsum(r.eta[o]); mark[o[:max(1, int(np.searchsorted(c, 0.6 * c[-1])))]] = True
        if r.contact: mark |= r.contact.rough(len(mark))
        if not mark.any(): break
        if cap and dofs * (1.6 if k < passes else 1.2) > cap: r.meta["held"] = True; break
        r.finer(mark)
    if path: import march; return march.story(r)
    shapes = {}
    if want:
        import modes; log("finding shapes"); r.modal = {}
        if r.beam or not (want.get("buckling") and r.big): r.modal, shapes = modes.run(r)
        else:      # buckling is judged from the small-movement answer, frequencies in the loaded position
            r.job = {**job, "physics": {**job["physics"], "largeDeflection": False}, "modes": {**want, "freq": False}}; r.solve_structure(); a, x_ = modes.run(r); r.job = job; r.solve_structure()
            if want.get("freq"): r.job = {**job, "modes": {**want, "buckling": False}}; b, y_ = modes.run(r); r.job = job
            else: b, y_ = {}, {}
            r.modal, shapes = {**b, **a}, {**x_, **y_}; r.recover()
    t = time.time(); r.sample(); pr = r.measure()
    if r.contact: r.meta["contact"] = r.contact.report()
    with r.bent():
        if r.mag: r.meta["magnetic"] = r.mag.report()
        if r.est: r.meta["static"] = r.est.report()
    near = np.repeat(r.elreg > -2, 6)      # the ring that stands for the rest of space isn't shown
    P = r.P.reshape(-1, 6, 2)[:, :3][r.elreg > -2]; e = np.linalg.norm(P - np.roll(P, 1, 1), axis=2); a = np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])) / 2; ql = 4 * math.sqrt(3) * a / (e ** 2).sum(1)
    ranges = {k: [float(np.nanmin(v)), float(np.nanmax(v))] for k, v in r.arr.items() if k not in ("x", "y", "region") and np.isfinite(v).any()}
    r.meta.update(probes=pr, err=r.err, adapt=hist, elements=int(r.mesh.ne), quality={"min": float(ql.min()), "mean": float(ql.mean())}, hotspots=r.hotspots(), balance=r.balance(), ranges=ranges, warn=r.warn)
    r.tick("post", t); r.meta["time"] = {k: round(v, 3) for k, v in r.time.items()}; r.meta["seconds"] = round(time.time() - r.t0, 3)
    if getattr(r, "modal", None): r.meta["modes"] = r.modal
    if job.get("ccx"): r.meta["ccx"] = r.ccx_deck()
    if r.open: r.arr = {k: v[near] if k != "region" else v[v > -2] for k, v in r.arr.items()}; r.meta["elements"] = int((r.elreg > -2).sum())
    out = {"meta": r.meta, "arrays": {k: (v.astype(np.float32) if k != "region" else v) for k, v in r.arr.items()} | shapes, "run": r}; return life.add(r, out, near if r.open else None) if r.life else out
