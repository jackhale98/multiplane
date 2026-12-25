"""Parts that touch: they push on each other, rub, slide, and come apart.

Along each pair of faces one side carries the unknown pressure. It is spread over that side's nodes, and the distance to the other
side is averaged with the same weights, so the pressure comes out smooth even where the two meshes don't match. Every node is
either apart, sticking or sliding, and Newton's method settles those states together with the movement. Pressure and rubbing
are unknowns of the equations, so parts neither sink into each other nor need a made-up contact stiffness.
"""
import math, os, tempfile, time
import numpy as np
from ngsolve import *
import netgen.meshing as ngm
import engine
from engine import EngineError, MM

APART, STICK, FORTH, BACK, SMOOTH = 0, 1, 2, 3, 4      # what a node on the contact does; two of them slide, and the last touches but doesn't rub yet
NG = 6                                      # points per edge at which the distance is taken
RIM = (lambda e: ((4 / 15 * e ** 2.5) / (2 / 3 * e ** 1.5 - 4 / 15 * e ** 2.5 + (1 + e) * 2 / 3 * ((1 + e) ** 1.5 - e ** 1.5) - .4 * ((1 + e) ** 2.5 - e ** 2.5)), e))(np.linspace(0, 1, 41))      # what a pressure that ends like a root passes to the corner beyond its end, as a part of what the corner before it gets
GS, GW = (lambda p: ((p[0] + 1) / 2, p[1] / 2))(np.polynomial.legendre.leggauss(NG))


# ------------------------------------------------------------------- the mesh of the parts
def split(mesh, edges, solids):
    """A copy of the mesh in which parts that only touch have nodes of their own. None if they share no nodes. Triangles keep their numbers."""
    if not edges: return None
    E = [e for e in mesh.Elements(VOL)]; T = np.array([[v.nr for v in e.vertices] for e in E]); hard = np.array([e.mat in solids for e in E]); touch = {}
    for be in mesh.Boundaries("|".join(edges)).Elements(): a, b = (v.nr for v in be.vertices); touch.setdefault(a, []); touch.setdefault(b, []); touch[(min(a, b), max(a, b))] = True
    at = {}
    for t in np.flatnonzero(hard & np.isin(T, [k for k in touch if not isinstance(k, tuple)]).any(1)):
        for v in T[t]:
            if v in touch: at.setdefault(int(v), []).append(int(t))
    new = {}; own = []; nv = mesh.nv
    for v, ts in at.items():
        left = set(ts); groups = []; ring = {t: {int(w) for w in T[t]} - {v} for t in ts}
        while left:      # triangles around the node that hang together, not counting those that only touch
            g = [min(left)]; left.discard(g[0])
            for t in g:
                for s in [s for s in left if any((min(v, w), max(v, w)) not in touch for w in ring[t] & ring[s])]: left.discard(s); g.append(s)
            groups.append(g)
        for g in groups[1:]:
            for t in g: new[(t, v)] = nv + len(own)
            own.append(v)
    if not own: return None
    f = tempfile.NamedTemporaryFile(suffix=".vol", delete=False); f.close(); mesh.ngmesh.Save(f.name); L = open(f.name).read().split("\n"); moved = {v for _, v in new}
    at_ = lambda k: next(i for i, l in enumerate(L) if l.strip() == k)
    i0 = at_("surfaceelements"); T2 = T.copy()
    for (t, v), n in new.items():
        T2[t][T[t] == v] = n; q = L[i0 + 2 + t].split(); k = int(q[4]); q[5:5 + k] = [str(n + 1) if int(p) == v + 1 else p for p in q[5:5 + k]]; L[i0 + 2 + t] = " ".join(q)
    side = {}
    for t in np.flatnonzero(hard & np.isin(T, list(moved)).any(1)):
        for i, j in ((0, 1), (1, 2), (2, 0)): a, b = int(T[t][i]), int(T[t][j]); side.setdefault((min(a, b), max(a, b)), []).append({a: int(T2[t][i]), b: int(T2[t][j])})
    i1 = at_("edgesegmentsgi3"); n1 = int(L[i1 + 1]); out = []
    for l in L[i1 + 2:i1 + 2 + n1]:
        q = l.split(); a, b = int(q[0]) - 1, int(q[1]) - 1; s = side.get((min(a, b), max(a, b)))
        ends = list(dict.fromkeys((k[a], k[b]) for k in s)) if s else [(a, b)]; out += [" ".join([str(c + 1), str(d + 1)] + q[2:]) for c, d in ends]
    i2 = at_("points"); P = L[i2 + 2:i2 + 2 + nv]; P += [P[v] for v in own]
    try: stop = at_("curvedelements")
    except StopIteration: stop = at_("endmesh")
    text = L[:i1 + 1] + [str(len(out))] + out + L[i1 + 2 + n1:i2 + 1] + [str(len(P))] + P + L[i2 + 2 + nv:stop] + ["endmesh", ""]
    open(f.name, "w").write("\n".join(text)); m = ngm.Mesh(2); m.Load(f.name); os.unlink(f.name); m.SetGeometry(mesh._geo); s = Mesh(m); s.Curve(2); s._geo, s._space = mesh._geo, mesh._space; assert s.ne == mesh.ne
    s._from = np.r_[np.arange(nv), own]; return s


class Twin:
    """Carries fields from the mesh everything else lives on to the one in which parts are separate."""
    def __init__(self, mesh, own):
        self.mesh, self.own = mesh, own; F = self.F = own._from; at = {}; self.maps = {}
        for e in mesh.edges: a, b = (v.nr for v in e.vertices); at[(min(a, b), max(a, b))] = e
        self.edge = [(e, at[(min(a, b), max(a, b))]) for e in own.edges for a, b in [(int(F[v.nr]) for v in e.vertices)]]
    def pairs(self, U, V, edges=None):      # which unknown of V, on the mesh of the parts, is which of U
        i, j = [], []
        for e, o in self.edge:
            if edges is None or e.nr in edges:
                p, q = V.GetDofNrs(e), U.GetDofNrs(o)
                if len(p) and len(p) == len(q): i += p; j += q
        return np.array(i, int), np.array(j, int)
    def bring(self, T):
        if "T" not in self.maps: H = H1(self.own, order=2); i, j = self.pairs(T.space, H); self.maps["T"] = GridFunction(H), np.r_[np.arange(len(self.F)), i], np.r_[self.F, j]
        g, i, j = self.maps["T"]; g.vec.FV().NumPy()[i] = T.vec.FV().NumPy()[j]; return g

    def wall(self, r, edges, f, u):      # the push of a fluid on the parts
        F = self.F; hv, hu = r.V.ndof // 2, r.G["u"].space.ndof // 2
        if "u" not in self.maps:
            U = r.G["u"].space; walls = list(self.own.Boundaries("|".join(edges)).Elements()); on = {e.nr for be in walls for e in be.edges}; i, j = self.pairs(U, r.V, on); v = np.array(sorted({v.nr for be in walls for v in be.vertices}), int); v = v[np.array(list(U.GetDofs(self.mesh.Boundaries("|".join(edges)))), bool)[F[v]]]
            # where parts meet at the edge of the fluid, one point of the fluid pushes on several: how much wall has each there, and which way does it face?
            many = np.flatnonzero(np.bincount(F[v], minlength=self.mesh.nv) > 1); wall = {int(c): np.zeros(3) for c in v if F[c] in many}
            for be in walls if wall else []:
                a, b = (q.nr for q in be.vertices)
                if a not in wall and b not in wall: continue
                T = next(t for t in self.own[be.edges[0]].elements if t.VB() == VOL and self.own[t].mat in r.solids); X = [np.array(self.own.vertices[q].point[:2]) for q in (a, b, next(q.nr for q in self.own[T].vertices if q.nr not in (a, b)))]; d = X[1] - X[0]; n = np.array([-d[1], d[0]]) / 2; n = n if n @ (X[2] - X[0]) > 0 else -n
                for q in (a, b):
                    if q in wall: wall[q] += [*n, np.hypot(*d)]
            c = np.array(sorted(wall), int); W = np.array([wall[q] for q in c]).reshape(-1, 3); g = np.searchsorted(many, F[c]); s = W[:, 2] / np.bincount(g, W[:, 2], len(many))[g] if len(c) else W[:, 2]; self.maps["u"] = np.r_[i, v, v + hv], np.r_[j, F[v], F[v] + hu], (c, g, s, W[:, :2], len(many))
        i, j, (c, g, s, N, n) = self.maps["u"]; f[i] = -u[j]
        if len(c):      # the pressure on its own wall, and of what is left a share by the length of the wall
            p = r.G["p"]; q = p.vec.FV().NumPy()[[p.space.GetDofNrs(NodeId(VERTEX, int(k)))[0] for k in F[c]]] * (2 * math.pi * np.array([self.own.vertices[int(k)].point[0] for k in c]) if r.axi else r.job["thickness"] * MM)
            for k, h in ((0, 0), (1, hv)): t = q * N[:, k]; f[c + h] = t + s * (f[c + h] - np.bincount(g, t, n)[g])


def prepare(r):
    """Gives parts that only touch their own nodes."""
    r._own = split(r.mesh, [e for q in r.job["contacts"] for e in q["edges"] if e in r.seg], r.solids); r.twin = Twin(r.mesh, r._own) if r._own else None
    if r._own and (r.on["magnetic"] or r.on["static"]): raise EngineError("contact", "With a magnetic or electrostatic field, parts that come into contact need a gap between them on the drawing, however small.")
    if r.clock and r.clock.inertia: raise EngineError("contact", "Contact isn't worked out for parts that swing with their own mass. Switch the mass off.")
    if (r.job.get("modes") or {}).get("freq") or (r.job.get("modes") or {}).get("buckling"): raise EngineError("contact", "Natural frequencies and buckling can't be combined with contact.")


class Sum:
    """A stiffness matrix with the equations of the contact added below and beside it."""
    def __init__(self, n): self.n = n; self.key = None; self.extra = np.empty(0, np.int64); self.height = n; self.changed = True
    def add(self, mat, m, i, j, val, soon=None):
        v, c, r = (np.asarray(q) for q in mat.CSR()); N = self.n + m; self.height = N
        if self.key is None or len(self.key) != len(c) or self.m != m: self.m = m; self.key = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(r.astype(np.intp))) * N + c; self.extra = np.empty(0, np.int64); self.all = None
        k = i.astype(np.int64) * N + j; u, back = np.unique(np.r_[k, j.astype(np.int64) * N + i], return_inverse=True); w = np.bincount(back.reshape(-1)[:len(k)], val, len(u))      # the pattern is kept symmetric
        if self.all is None or not (len(self.all) and (self.all[np.minimum(np.searchsorted(self.all, u), len(self.all) - 1)] == u).all()):
            miss = lambda a: u[a[np.minimum(np.searchsorted(a, u), len(a) - 1)] != u] if len(a) else u
            if soon: i, j = soon(); k = i.astype(np.int64) * N + j; w_, u_ = u, w; u = np.unique(np.r_[u, k, j.astype(np.int64) * N + i]); w = np.zeros(len(u)); w[np.searchsorted(u, w_)] = u_      # what is likely to follow, so that the pattern lasts longer
            new = miss(self.key) if self.all is None else miss(self.all); self.extra = np.sort(np.r_[self.extra, new], kind="stable"); self.spot = np.searchsorted(self.key, self.extra) + np.arange(len(self.extra)); n = len(self.key) + len(self.extra)
            self.old = np.ones(n, bool); self.old[self.spot] = False; self.all = np.empty(n, np.int64); self.all[self.old] = self.key; self.all[self.spot] = self.extra; self.ptr = np.searchsorted(self.all, np.arange(N + 1, dtype=np.int64) * N).astype(np.int64); self.col = (self.all % N).astype(np.int32); self.changed = True
        self.val = np.zeros(len(self.all)); self.val[self.old] = v; self.val[np.searchsorted(self.all, u)] += w; return self
    def CSR(self): return self.val, self.col, self.ptr
    def times(self, x): return np.bincount(np.repeat(np.arange(self.height), np.diff(self.ptr).astype(np.intp)), self.val * x[self.col], self.height)


# ------------------------------------------------------------------- the faces
class Faces:
    """The boundary pieces that may touch, each a quadratic curve through the nodes of one triangle's side."""
    def __init__(self, r, mesh, V, conds):
        self.r = r; h = V.ndof // 2; nv = mesh.nv; self.h = h; own = {}; P, D, C, mats, names, eid = [], [], [], [], [], []
        ir = IntegrationRule(points=[(0.,), (.5,), (1.,)], weights=[1 / 3] * 3); X = np.array(CF((x, y))(mesh.MapToAllElements(ir, BND))).reshape(-1, 3, 2); H = H1(mesh, order=2); g = GridFunction(H); g.vec.FV().NumPy()[nv:] = 1; self.c = 4 * float(np.array(g(mesh.MapToAllElements(ir, BND))).reshape(-1, 3)[0, 1])      # the middle shape function is c s (1 - s)
        for k, q in enumerate(conds):
            for be in mesh.Boundaries("|".join(q["edges"])).Elements():
                s = [t for t in mesh[be.edges[0]].elements if t.VB() == VOL and mesh[t].mat in r.solids]
                if len(s) != 1: continue      # nothing solid here, or welded on both ends
                a, b = (v.nr for v in be.vertices); e = V.GetDofNrs(be.edges[0])[0]; x3 = X[be.nr]; c3 = np.mean([mesh[v].point for v in mesh[s[0]].vertices], 0); xa, xm, xb = x3[2], x3[1], x3[0]
                if (xb[0] - xa[0]) * (c3[1] - xa[1]) - (xb[1] - xa[1]) * (c3[0] - xa[0]) < 0: a, b, xa, xb = b, a, xb, xa      # the part lies on the left, so its outside is on the right
                P.append([xa, xb, (4 * xm - 2 * (xa + xb)) / self.c]); D.append([a, b, e]); C.append(k); mats.append(mesh[s[0]].mat); names.append(be.mat); eid.append(be.nr)
        self.X = np.array(P).reshape(-1, 3, 2); self.dof = np.array(D, int).reshape(-1, 3); self.cond = np.array(C, int); self.mat = mats; self.name = names; self.n = len(D); self.nr = eid
        self.len = np.hypot(*(self.X[:, 1] - self.X[:, 0]).T); lab = np.arange(self.n); first = {}
        for i in range(self.n): first[(C[i], int(self.dof[i, 0]))] = i      # chains of pieces that follow each other
        nxt = [(i, first.get((C[i], int(self.dof[i, 1])))) for i in range(self.n)]; way = lambda i, s: self.slope(np.array(s)) @ self.X[i]
        nxt = [(i, j) for i, j in nxt if j is not None and (lambda a, b: a @ b > -.85 * np.hypot(*a) * np.hypot(*b) or a[0] * b[1] > a[1] * b[0])(way(i, 1.), way(j, 0.))]      # but not round the end of a slit, back along its other face. A pointed tip has the part itself between its faces
        while True:
            old = lab.copy()
            for i, j in nxt: lab[i] = lab[j] = min(lab[i], lab[j])
            if (lab == old).all(): break
        self.chain = lab; self.odd = np.zeros(self.n, int); go = dict(nxt); starts = [i for i in range(self.n) if i not in go.values()]; done = set()
        for i in starts + list(range(self.n)):      # every other piece along a chain, so that a corner in a valley can touch both of its sides
            k = 0
            while i is not None and i not in done: done.add(i); self.odd[i] = k % 2; k += 1; i = go.get(i)
        # corners: (piece, its end, unknowns and factors that give the direction along the face on either side)
        self.corners = []; into = {j: i for i, j in nxt}; out = dict(nxt); c = self.c
        for i in range(self.n):
            for e in (0, 1):
                v = int(self.dof[i, e]); o = (out if e else into).get(i); here = (self.dof[i], np.array([1., -1., c] if e else [-1., 1., c]), self.X[i])
                if o is not None:
                    if e == 0: continue      # met from the other piece already
                    there = (self.dof[o], np.array([-1., 1., c]), self.X[o])
                else:
                    w = [(int(z), ed) for ed in mesh[NodeId(VERTEX, v)].edges for z in [next(q.nr for q in mesh[ed].vertices if q.nr != v)] if z != int(self.dof[i, 1 - e]) and sum(t.VB() == VOL and mesh[t].mat in r.solids for t in mesh[ed].elements) == 1]
                    if len(w) != 1: continue
                    there = (np.array([v, w[0][0], v]), np.array([-1., 1., 0.]), np.array([mesh[NodeId(VERTEX, v)].point, mesh[NodeId(VERTEX, w[0][0])].point, [0, 0]]))
                a, b = (k @ X_ for _, k, X_ in (here, there))
                if a @ b > -.99995 * np.hypot(*a) * np.hypot(*b): self.corners.append((i, e, here, there))

    def shape(self, s): return np.stack([1 - s, s, self.c * s * (1 - s)], -1)
    def slope(self, s): return np.stack([-np.ones_like(s), np.ones_like(s), self.c * (1 - 2 * s)], -1)


class Contact:
    def __init__(self, r, V, gf, free, S, a, grips, finish, held, big, warm, loose):
        self.r, self.V, self.gf, self.free, self.S, self.a, self.grips, self.finish_, self.held, self.bulk, self.loose = r, V, gf, free, S, a, grips, finish, held, big, loose; self.vec = gf.vec.FV().NumPy(); self.h = V.ndof // 2; self.res = gf.vec.CreateVector(); num = r.clock.value if r.clock else float; self.num = num
        self.conds = [q for q in r.job["contacts"] if any(e in r.seg for e in q["edges"])]; F = self.F = Faces(r, r.own, V, self.conds); self.ndof = V.ndof
        E = {d: float(r.maxprop_of("E", d)) for d in r.solids}; master = np.zeros(F.n, bool); slave = np.zeros(F.n, bool); self.rank = np.zeros(F.n, int); self.info = []
        for k, q in enumerate(self.conds):
            L = np.unique(F.chain[F.cond == k])
            def order(c): i = F.chain == c; return (F.len[i].mean(), F.len[i].sum(), E[F.mat[int(np.flatnonzero(i)[0])]])
            stat = {c: order(c) for c in L}; far, long = (max(q[i] for q in stat.values()) for i in (0, 1)); ch = sorted(L, key=lambda c: (round(math.log(far / stat[c][0]) / math.log(1.5)), round(1 - stat[c][1] / long, 6), -stat[c][2], c))      # the coarser, longer and stiffer face leads
            for z, c in enumerate(ch): self.rank[F.chain == c] = z; (master if z < len(ch) - 1 else slave)[F.chain == c] = True; z and slave.__setitem__(F.chain == c, True)
            self.info.append(dict(id=q["id"], single=len(ch) < 2))
            for z, c in enumerate(ch[:-1]): i = F.chain == c; slave |= i & (2 * F.len < max(F.len[F.chain == d].max() for d in ch[z + 1:]))      # small pieces, such as a rounding, that may meet a much longer one: there it is the other way round
        if not F.n: raise EngineError("contact", "The edges chosen for contact don't belong to a solid part.")
        self.s, self.m = np.flatnonzero(slave), np.arange(F.n); self.ne = len(self.s); co = [q for q in F.corners if np.unique(F.chain[F.cond == F.cond[q[0]]]).size > 1 for _ in (0, 1)]; self.s = np.r_[self.s, np.array([q[0] for q in co], int)]
        # the nodes that carry the pressure: shared along a smooth face, two at a corner
        node = {}; self.la = np.zeros((len(self.s), 2), int); ends = []; T = F.X[:, 1] - F.X[:, 0]; tan = lambda i, s: (F.slope(np.array(s)) @ F.X[i])
        for j, i in enumerate(self.s[:self.ne]):
            for e in (0, 1):
                v = int(F.dof[i, e]); k = (F.cond[i], v, 0)
                if k in node:
                    o, oe = ends[node[k]][2]; a_, b_ = tan(i, float(e)), tan(o, float(oe))
                    if abs(math.atan2(a_[0] * b_[1] - a_[1] * b_[0], a_ @ b_)) > .35: k = (F.cond[i], v, 1)
                if k not in node: node[k] = len(ends); ends.append((v, F.X[i, e], (i, e)))
                self.la[j, e] = node[k]
        for j, (i, e, *_) in enumerate(co): self.la[self.ne + j] = len(ends); ends.append((int(F.dof[i, e]), F.X[i, e], (i, e)))      # a corner carries a force of its own
        self.n = len(ends); self.nl = self.n - len(co); self.xl = np.array([q[1] for q in ends]).reshape(-1, 2); self.lcond = np.zeros(self.n, int); self.lcond[self.la] = F.cond[self.s][:, None]; self.lchain = np.zeros(self.n, int); self.lchain[self.la] = F.chain[self.s][:, None]
        self.mu = np.array([float(q.get("mu") or 0) for q in self.conds]); self.rubs = bool((self.mu > 0).any()); self.off = [q.get("gap") or 0 for q in self.conds]
        # points along the edges that carry the pressure
        ns = len(self.s); ng = len(GS); rep = lambda q: np.broadcast_to(q, (ns, *q.shape)).copy(); self.Ns = rep(F.shape(GS)); self.Ds = rep(F.slope(GS)); self.ph = rep(np.stack([1 - GS, GS], -1)); ne = self.ne; deep = lambda X: 2 * math.pi * np.maximum(X[..., 0], 0) if r.axi else r.job["thickness"] * MM
        J = np.einsum("igk,ikc->igc", self.Ds, F.X[self.s]); self.J0 = np.hypot(J[..., 0], J[..., 1]); self.J0[ne:] = 0
        for j, (i, e, *_) in enumerate(co): self.Ns[ne + j] = [1 - e, e, 0]; self.ph[ne + j] = [1, 0]
        self.X0 = X = np.einsum("igk,ikc->igc", self.Ns, F.X[self.s]); self.w = self.J0 * GW * deep(X); self.w[ne:, 0] = (F.len[self.s[ne:]] / 2 * deep(X[ne:, 0])); nc = len(co)
        self.cd = np.array([[q[2][0], q[3][0]] for q in co], int).reshape(nc, 2, 3); self.ck = np.array([[q[2][1], q[3][1]] for q in co]).reshape(nc, 2, 3); self.cx = np.array([[F.X[q[0]], q[3][2]] for q in co]).reshape(nc, 2, 3, 2)
        self.side = np.r_[np.full(self.ne, -1), np.arange(nc) % 2]; self.cway = np.array([1. if q[1] else -1. for q in co]); self.sharp = np.zeros(nc, bool); self.tilt = np.zeros(nc); self.frozen = False; self.long = False
        self.M = np.zeros(self.n); np.add.at(self.M, self.la, np.einsum("ig,ige->ie", self.w, self.ph)); size = np.zeros(self.n); np.maximum.at(size, self.la, F.len[self.s][:, None]); soft = np.array([E[F.mat[i]] for i in self.s]); e_ = np.full(self.n, np.inf); np.minimum.at(e_, self.la, soft[:, None])
        self.size_ = size; self.give = size / e_      # how much a node gives way under a pressure, roughly
        self.lam = np.zeros((self.n, 2)); self.state = np.zeros(self.n, int); self.slid = np.zeros(self.n); self.old = np.zeros(V.ndof); self.was = np.zeros(self.n); self.rest = np.zeros(self.n); self.sum = Sum(V.ndof)
        self.idx = np.r_[S.idx, V.ndof + np.arange(2 * self.n if self.rubs else self.n)]; self.K = engine.DirectSolver(self.idx, np.vstack([S.xy, self.xl, self.xl]), r.ties); self.K.last_ones = np.arange(len(self.idx)) >= len(S.idx); self.size = float(np.ptp(F.X[:, :2].reshape(-1, 2), axis=0).max()) if F.n else 1.0
        self.pin = np.zeros(V.ndof)
        deep = r.job["thickness"] * MM if not r.axi else self.size; self.stiff = min(E.values()) * deep; self.grain = 1e-14 * max(E.values()) * deep;      # grain: rounding in the forces for every metre that something moves
        self.peak = 0.0; self.gone = False; self.met = self.away = self.stay = None; self.land = np.full(self.n, np.nan); self.trend = None
        if self.n:      # every corner of the triangles with its share of the area. Parts that only the contact holds are held back by it while they look for their place, and so is everything while something snaps
            T_ = np.array([[v.nr for v in el.vertices] for el in r.own.Elements(VOL) if el.mat in r.solids], int).reshape(-1, 3); X_ = np.array([p.point for p in r.own.vertices])[T_]; D_ = X_[:, 1:] - X_[:, :1]; w_ = np.zeros(r.own.nv); np.add.at(w_, T_, np.abs(D_[:, 0, 0] * D_[:, 1, 1] - D_[:, 0, 1] * D_[:, 1, 0])[:, None])
            for I in loose: self.pin[I] = self.pin[I + self.h] = w_[I] / w_[I].sum()
            self.drag = np.zeros(V.ndof); self.drag[:len(w_)] = self.drag[self.h:self.h + len(w_)] = w_ / w_.sum(); self.drag[~free] = 0
        self.safe = max(2 * float(np.median(F.len)), .04 * self.size); self.near = self.fixed = self.beside = None; self.warm = warm; self.steps = 0; self.rounds = 0

    # ---- where each point meets the other side
    def meet(self, vec):
        if self.met is None or self.stay is not None or not np.array_equal(self.met[0], vec): q = self.meets(vec); self.met = (vec.copy(), q) if self.stay is None else None; return dict(q)
        return dict(self.met[1])
    def meets(self, vec):
        """The nearest place on the other side for every point, with the direction away from it and the distance."""
        F, h = self.F, self.h; U = np.stack([vec[F.dof], vec[F.dof + h]], -1); Y = F.X + U; xs = np.einsum("igk,ikc->igc", self.Ns, Y[self.s]); ts = np.einsum("igk,ikc->igc", self.Ds, Y[self.s]); ns = np.stack([ts[..., 1], -ts[..., 0]], -1); ne = self.ne; al = self.along(vec); al = (al[:, 1] - al[:, 0]) * self.cway[:, None]; ns[ne:] = np.stack([al[:, 1], -al[:, 0]], -1)[:, None]; ns /= np.maximum(np.hypot(ns[..., 0], ns[..., 1]), 1e-300)[..., None]
        up = self.rank[self.m] < self.rank[self.s][:, None]; ls = F.len[self.s][:, None]; lm = F.len[self.m]; ok = (F.cond[self.s][:, None] == F.cond[self.m]) & (np.where(up, ls <= 2 * lm, (self.rank[self.m] > self.rank[self.s][:, None]) & (lm > 2 * ls)) | (np.arange(len(self.s)) >= ne)[:, None]) & (F.chain[self.s][:, None] != F.chain[self.m]); q = np.linspace(0, 1, 5); C = np.einsum("gk,mkc->mgc", F.shape(q), Y[self.m]); mid = C[:, 2]; rad = np.hypot(*(C - mid[:, None]).transpose(2, 0, 1)).max(1)
        ns_, ng = xs.shape[:2]; cs = xs.mean(1); rs = np.hypot(*(xs - cs[:, None]).transpose(2, 0, 1)).max(1); D = np.hypot(*(cs[:, None] - mid).transpose(2, 0, 1)); D[~ok] = np.inf; k = min(12, len(self.m)); cand = np.argpartition(D - rad, k - 1, axis=1)[:, :k]; good = np.isfinite(np.take_along_axis(D, cand, 1)); mine = good & ((self.side[:, None] < 0) | (F.odd[cand] == self.side[:, None]))
        A, B = C[cand][:, :, :-1], C[cand][:, :, 1:]; d = B - A; L2 = np.maximum((d ** 2).sum(-1), 1e-300); v = xs[:, :, None, None] - A[:, None]; t = np.clip((v * d[:, None]).sum(-1) / L2[:, None], 0, 1); e = v - t[..., None] * d[:, None]; dist = np.hypot(e[..., 0], e[..., 1]); every = np.where(good[:, None, :, None], dist, np.inf).reshape(ns_, ng, -1); by = every.argmin(-1); far = np.take_along_axis(every, by[..., None], -1)[..., 0]
        side = (e[..., 0] * d[:, None, ..., 1] - e[..., 1] * d[:, None, ..., 0]).reshape(ns_, ng, -1); out = np.take_along_axis(side, by[..., None], -1)[..., 0] > 0; by = np.take_along_axis(cand, by // 4, 1)      # is it outside the other part, going by the nearest place of all?
        face = (np.stack([d[..., 1], -d[..., 0]], -1)[:, None] * ns[:, :, None, None]).sum(-1) / np.sqrt(L2)[:, None]; dist = np.where(mine[:, None, :, None] & (face < -.17), dist, np.inf)
        if self.stay is not None: dist = dist - np.where(cand[:, None] == self.stay[..., None], 1e-3 * F.len[self.m][cand][:, None], 0)[..., None]      # nearly settled, so a point at the joint of two faces stays with the one it has
        dist = dist.reshape(ns_, ng, -1); j = dist.argmin(-1); on = np.isfinite(np.take_along_axis(dist, j[..., None], -1)[..., 0]); c_, s_ = np.divmod(j, 4)
        m = np.take_along_axis(cand, c_.reshape(ns_, -1), 1).reshape(ns_, ng); eta = (s_ + np.take_along_axis(t.reshape(ns_, ng, -1), j[..., None], -1)[..., 0]) / 4; Ym = Y[self.m][m]
        for _ in range(6):
            Nm, Np = F.shape(eta), F.slope(eta); p = np.einsum("igk,igkc->igc", Nm, Ym); a = np.einsum("igk,igkc->igc", Np, Ym); b = -2 * F.c * Ym[..., 2, :]; g = xs - p; f = (g * a).sum(-1); df = (g * b).sum(-1) - (a * a).sum(-1); step = np.where(df < 0, f / np.where(df < 0, df, 1), 0); eta = np.clip(eta - step, 0, 1)
            if np.abs(step).max(initial=0) < 1e-13: break
        Nm, Np = F.shape(eta), F.slope(eta); p = np.einsum("igk,igkc->igc", Nm, Ym); a = np.einsum("igk,igkc->igc", Np, Ym); l = np.hypot(a[..., 0], a[..., 1]); tau = a / l[..., None]; n = np.stack([tau[..., 1], -tau[..., 0]], -1); g = xs - p; past = np.abs((g * tau).sum(-1)); gap = (g * n).sum(-1)
        fade = np.clip(1 - past / (.02 * l + .05 * np.abs(gap)), 0, 1); on &= (fade > 0) & ((gap > -.02 * l) | ~out & (gap > -2 * self.safe) & (gap > -1.5 * far - .02 * l)); free = (eta > 0) & (eta < 1)
        return dict(on=on, m=m, eta=eta, n=n, tau=tau, gap=gap, l=l, Nm=Nm, Np=Np, b=b, free=free, by=by, far=far, fade=fade)

    def look(self, vec, share):
        """Distances and slips as they are now, averaged for every node that carries pressure."""
        F, h = self.F, self.h
        self.near = q = self.meet(vec); q["w"] = self.w * q["on"] * q["fade"]; m_ = np.zeros(self.n); np.add.at(m_, self.la, np.einsum("ig,ige->ie", q["w"], self.ph)); q["M"] = m_; q["dof"] = np.concatenate([np.broadcast_to(F.dof[self.s][:, None], (*q["m"].shape, 3)), F.dof[self.m][q["m"]]], -1); q["N"] = np.concatenate([self.Ns, -q["Nm"]], -1)
        U = np.stack([vec[q["dof"]], vec[q["dof"] + h]], -1); q["g"] = q["gap"]; q["U"] = U
        x0 = self.X0; shift = np.zeros(self.w.shape)
        for k, o in enumerate(self.off):
            i = F.cond[self.s] == k
            if isinstance(o, list): shift[i] = np.array([[self.r.number(o, p / MM) if not engine.uses(o, "t") else self.num(o) for p in z] for z in x0[i]]) * MM
            elif o: shift[i] = float(o) * MM
        q["g"] = q["g"] + shift * share      # shift: the parts are made with this much more room than drawn, or less than none
        self.point(vec, q)
        W = q["w"][..., None] * self.ph; av = lambda z: np.bincount(self.la.reshape(-1), np.einsum("ige,ig->ie", W, z).reshape(-1), self.n); q["G"] = av(np.where(q["on"], q["g"], 0))
        if self.rubs: V = U - np.stack([self.old[q["dof"]], self.old[q["dof"] + h]], -1); q["D"] = V; q["slip"] = np.einsum("igk,igkc,igc->ig", q["N"], V, q["tau"]); q["S"] = av(np.where(q["on"], q["slip"], 0))
        return q

    def along(self, vec):      # which way the faces run on either side of each corner
        Y = self.cx + np.stack([vec[self.cd], vec[self.cd + self.h]], -1); t = np.einsum("cek,cekd->ced", self.ck, Y); return t / np.maximum(np.hypot(t[..., 0], t[..., 1]), 1e-300)[..., None]
    def point(self, vec, q):
        """A corner counts on its own only while it points at the other side; lying flat, its faces do the work."""
        ne, nl = self.ne, self.nl
        if len(self.sharp):
            a = self.tilt = (self.along(vec) * q["n"][ne:, :1]).sum(-1).min(1); self.sharp = self.sharp | ((a > .01) | (self.deep(q)[1] > 1e-3)) & (not self.frozen); w = self.w[ne:, 0] * q["on"][ne:, 0] * q["fade"][ne:, 0] * (self.sharp & (a > -.25));      # it can't push on what one of its own faces runs into: then it's the other side's corner that touches
            q["w"][ne:, 0] = w; q["M"][nl:] = w

    def deep(self, q):      # how far the faces and the corners have sunk into the other side, and the same against the length of an edge of the mesh
        z = np.where(q["on"], np.maximum(-q["g"], 0), 0); return z[:self.ne], z[self.ne:, 0] / self.F.len[self.s[self.ne:]]

    def states(self, q, at=None):
        M = np.maximum(q["M"], 1e-300); soft = 1e3 * self.give; tn = self.lam[:, 0] - q["G"] / M / soft
        if at is not None: tn = np.where((at[0] > 0) & (self.lam[:, 0] > 0), self.lam[:, 0], tn)      # what carries load goes on touching, even if a step round a curve has opened it for the moment
        s = np.where((tn > 0) & (q["M"] > 1e-3 * self.M), STICK, APART)
        if self.rubs:      # what closes a gap in this step rubs from the place where it lands. If that can't be told yet, it may move along by as much as the gap without rubbing
            told = np.isfinite(self.land); land = np.where(told, self.land, 0); tt = self.lam[:, 1] - (q["S"] / M - land) / soft; free = np.where(told, 0, self.was) / soft; most = self.mu[self.lcond] * np.maximum(tn, 0); much = np.abs(tt) - free; way = np.sign(tt); on = s == STICK
            gone = free > 0; edge = 1e-7 * (most + free); a_ = 0 if at is None else np.where(at[0] == SMOOTH, edge, -edge); b_ = 0 if at is None else np.where((at[0] == FORTH) | (at[0] == BACK), -edge, edge)      # a node on the border stays what it was
            to = np.where(much > most + b_, 2, np.where(gone & (much <= a_), 0, 1)) * way
            if at is not None:      # one state at a time: sliding one way, sticking, not rubbing, sticking, sliding the other way
                st, rest = at; now = np.where(st == FORTH, 2, np.where(st == BACK, -2, np.where(st == STICK, np.where(gone, -np.sign(rest), 0), 0))); held = on & (st > 0); far = held & gone; to = np.where(far, now + np.clip(to - now, -1, 1), to); near = held & ~gone & (now * to == -4); to = np.where(near, 1, to)
            s = np.where(on, np.where(to >= 2, FORTH, np.where(to <= -2, BACK, np.where(gone & (to == 0), SMOOTH, STICK))), s); self.rest = np.where((s == STICK) & gone, -np.sign(to) * self.was, np.where(s == STICK, land, 0.0))
        return s

    def wait(self, q, st, was):
        """While those that touch are still finding their place, they leave a gap or an overlap themselves. What looks like touching next to them then says little, so it waits."""
        M = np.maximum(q["M"], 1e-300); g = q["G"] / M; new = (was == APART) & (st > 0)
        if not new.any(): return st
        off = np.zeros(len(self.conds)); np.maximum.at(off, self.lcond, np.where((was > 0) & (q["M"] > 1e-3 * self.M), np.abs(g + self.sliver(q) * self.lam[:, 0]), 0)); return np.where(new & (-g < 3 * off[self.lcond]), APART, st)
    def calm(self, st, q):
        """Points close together can push and pull with huge forces that cancel. Those that let go hand on their share, so that the total stays and the next step isn't led astray."""
        f = self.lam[:, 0] * q["M"]; bad = (st == APART) & (f < 0)
        if not bad.any(): return
        up = (st > 0) & (f > 0); sum_ = lambda on: np.bincount(self.lcond[on], f[on], len(self.conds)); a = sum_(up); s = np.clip((a + sum_(bad)) / np.where(a > 0, a, 1), 0, 1)[self.lcond]; self.lam *= np.where(up, s, np.where(bad, 0, 1))[:, None]; self.push(q)
    def sliver(self, q): return (1e-6 + 1e-2 * (1 - np.minimum(q["M"] / np.maximum(self.M, 1e-300), 1)) ** 4) * self.give      # a node with only a sliver of the other side in front of it gives way a little
    def first(self, q):
        """Where the parts touch before anything is known: wherever they are drawn touching."""
        real = q["M"] > 1e-3 * self.M; g = np.where(real, q["G"] / np.maximum(q["M"], 1e-300), np.inf); on = g <= 1e-9 * self.size
        return np.where(on, np.where((self.was > 1e-7 * self.size) & ~np.isfinite(self.land), SMOOTH, STICK) if self.rubs else STICK, APART)

    def next_door(self, q, st):
        """Which unknowns the equations will tie together once the parts have slid on to the next faces."""
        F, h, nd = self.F, self.h, self.ndof; busy = np.flatnonzero(((st > 0) | self.lam.any(1))[self.la[:self.ne]].any(1))
        if self.beside is None: at = {int(v): i for i, v in enumerate(F.dof[:, 0])}; go = np.array([at.get(int(v), i) for i, v in enumerate(F.dof[:, 1])], int); back = np.arange(F.n); back[go] = np.arange(F.n); slot = np.full(F.n, -1); slot[self.s[:self.ne]] = np.arange(self.ne); self.beside = go, back, slot
        go, back, slot = self.beside; s = self.s[busy]; m = self.m[q["m"][busy]]; S_, M_ = [], []
        for a in (s, go[s], back[s]):
            for b in (m, go[m], back[m]): S_.append(np.repeat(slot[a], m.shape[1])); M_.append(b.reshape(-1))
        S_, M_ = np.concatenate(S_), np.concatenate(M_); p = np.unique(np.stack([S_, M_])[:, S_ >= 0], axis=1); d = np.concatenate([F.dof[self.s[p[0]]], F.dof[p[1]]], 1); la = nd + self.la[p[0]]; I = np.concatenate([d, d + h, la] + ([la + self.n] if self.rubs else []), 1); k = I.shape[1]; return np.repeat(I, k, 1).reshape(-1), np.tile(I, (1, k)).reshape(-1)
    def push(self, q):
        """What the contact does to the nodes."""
        lam = np.einsum("ige,iec->igc", self.ph, self.lam[self.la]); q["ln"], q["lt"] = lam[..., 0], lam[..., 1]; tr = lam[..., :1] * q["n"] + lam[..., 1:] * q["tau"]; q["tr"] = tr; f = np.einsum("ig,igk,igc->igkc", q["w"], q["N"], tr); out = np.zeros(self.ndof); d = q["dof"]
        np.add.at(out, d, f[..., 0]); np.add.at(out, d + self.h, f[..., 1]); return out

    def rows(self, q, st):
        """The equations of the contact and what they add to the stiffness: (matrix entries, what is left of the pressure equations)."""
        F, h, nd = self.F, self.h, self.ndof; busy = np.flatnonzero(((st > 0) | self.lam.any(1))[self.la].any(1)); m, M = q["M"], self.M; G, S = q["G"], q.get("S")      # faces without any pressure on them add nothing
        q = {k: q[k][busy] for k in ("w", "N", "n", "tau", "dof", "m", "free", "Np", "l", "on", "gap", "b", "tr", "ln", "lt", "D") if k in q}; la = self.la[busy]; w, N, n, tau = q["w"], q["N"], q["n"], q["tau"]; ns, ng = w.shape; I = np.concatenate([q["dof"], q["dof"] + h], -1); two = lambda v: np.concatenate([N * v[..., :1], N * v[..., 1:]], -1)      # along a direction, per unknown of the point
        Bn, Bt = two(n), two(tau); i_, j_, v_ = [], [], []; pair = np.arange(ns)[:, None] * (len(self.m) + 1) + q["m"]; key, at = np.unique(pair.reshape(-1), return_inverse=True); at = at.reshape(ns, ng); np_ = len(key); D = np.zeros((np_, 12), int); D[at.reshape(-1)] = I.reshape(-1, 12); La = np.zeros((np_, 2), int); La[at.reshape(-1)] = np.repeat(la, ng, 0)
        gather = lambda z: (lambda o: (np.add.at(o, at.reshape(-1), z.reshape(ns * ng, *z.shape[2:])), o)[1])(np.zeros((np_, *z.shape[2:])))
        def put(i, j, v): i, j = np.broadcast_arrays(i, j); i_.append(i.reshape(-1)); j_.append(j.reshape(-1)); v_.append(np.broadcast_to(v, i.shape).reshape(-1))
        ph = self.ph[busy]; act = st > 0; W = w[..., None] * ph
        z = q["free"][..., None]; Nd = np.concatenate([np.zeros((ns, ng, 3)), q["Np"]], -1); l = q["l"][..., None]; g = np.where(q["on"], q["gap"], 0)[..., None]; na = np.concatenate([Nd * n[..., :1], Nd * n[..., 1:]], -1); ta = Bt; nb = (n * q["b"]).sum(-1, keepdims=True)
        de = np.where(z, (l * ta + g * na) / (l * l - g * nb), 0.0); da = na + nb * de; dn = -da / l; dt = da / l      # how the place on the other side, and the directions there, change with the movement
        tr = q["tr"]; ln, lt = q["ln"][..., None], q["lt"][..., None]; Nh = -Nd
        turn = ln[..., None] * tau[..., None] * dn[..., None, :] + lt[..., None] * n[..., None] * dt[..., None, :]      # (ig, 2, 12)
        K = -(np.concatenate([N[..., None] * turn[..., None, 0, :], N[..., None] * turn[..., None, 1, :]], -2) + np.concatenate([Nh * tr[..., :1], Nh * tr[..., 1:]], -1)[..., None] * de[..., None, :]) * w[..., None, None]
        K = gather(np.where(q["on"][..., None, None], K, 0)); put(D[:, :, None], D[:, None, :], K)
        Gn = gather(np.einsum("ige,igd->iged", W, Bn)); Gt = gather(np.einsum("ige,igd->iged", W, Bt)); ln_, lt_ = nd + La, nd + self.n + La; put(D[:, None, :], ln_[:, :, None], -Gn)      # the pressure pushes on the nodes
        put(ln_[:, :, None], D[:, None, :], -Gn * act[La][:, :, None]); full = self.give; tiny = self.sliver(dict(M=m))
        a = np.arange(self.n); put(nd + a, nd + a, np.where(act, -tiny * m, -full * M))
        left = np.where(act, -G - tiny * m * self.lam[:, 0], -full * M * self.lam[:, 0])
        if self.rubs:
            put(D[:, None, :], lt_[:, :, None], -Gt); rel = np.einsum("igk,igkc->igc", N, q["D"]); Bs = Bt + (rel * n).sum(-1, keepdims=True) * dt + np.einsum("igk,igkc,igc->ig", Nh, q["D"], tau)[..., None] * de
            Gs = gather(np.einsum("ige,igd->iged", W, np.where(q["on"][..., None], Bs, 0))) ; stick = st == STICK; put(lt_[:, :, None], D[:, None, :], -Gs * stick[La][:, :, None]); put(nd + self.n + a, nd + self.n + a, np.where(stick, -tiny * m, -full * M))
            sg = np.where(st == FORTH, 1.0, np.where(st == BACK, -1.0, 0.0)) * self.mu[self.lcond]; put(nd + self.n + a, nd + a, full * M * sg); left = np.r_[left, np.where(stick, self.rest * m - S - tiny * m * self.lam[:, 1], -full * M * (self.lam[:, 1] - sg * self.lam[:, 0]))]
        return np.concatenate(i_), np.concatenate(j_), np.concatenate(v_), left

    # ---- the balance
    def carry(self, fv, load, room, bcv, guess=None, drag=False):
        """Movement and pressures that carry this share of the loads, with this share of the tightness.
        A part that only the contact holds goes to its place in steps, each held back by a spring to where the last one ended. The springs get softer and end without any force."""
        vec, a, r = self.vec, self.a, self.r; nd = self.ndof; k = len(self.S.idx); fixed = ~self.free; goal = np.zeros(nd); goal[fixed] = bcv[fixed] * load - vec[fixed]; shove = bool(np.abs(goal).max(initial=0) > 1e-15)
        first = None; was = None; e = np.inf; aim = False; next_ = None; seen = set(); single = False; n = 0
        pin = self.drag if drag else self.pin; pinned = np.flatnonzero(pin); lone = bool(len(pinned)); pull = float(np.abs(fv * load).sum()); hold = max(4 * pull / self.safe, 1e-4 * self.stiff); low = min(1e-7 * self.stiff, max(pull / (4 * self.safe), 1e-11 * self.stiff)); base = vec.copy(), self.lam.copy(), self.state.copy(); turns = tries = 0; path = 0.0; before = left_ = 0.0; over = 0; way = None; led = False; self.idle = 0.0; most = 30 if guess is None else 12
        soft = r.metal is not None and not r.metal.law.calm
        if not r.metal: r.press.Set(load)
        for it in range(600 if lone else 100):
            if soft and it > 45: return False      # metal that yields gains more from a smaller step than from a longer search
            t = time.time(); self.stay = np.where(self.near["on"], self.near["m"], -1) if n > 7 and self.near is not None else None; q = self.look(vec, room); self.stay = None; st = self.states(q, None if was is None else (was, rest))
            if was is not None and not single: st = self.wait(q, st, was); self.calm(st, q)
            if it == 0 and not self.lam.any(): st = self.first(q)
            elif it == 0: st = np.where((st == STICK) & ((self.state == FORTH) | (self.state == BACK)), self.state, st)      # what was sliding goes on sliding, for a start
            if it == 0 and guess is not None: st = guess
            if it == 0: aim = not st.any() and not lone
            if next_ is not None: st = next_; next_ = None
            if was is not None and (st == was).all() and (self.rest == rest).all():
                left_ = hold * float(np.abs(pin[pinned] * (vec - base[0])[pinned]).sum()) if lone else 0.0
                scale = max(pull, float(np.abs(self.push(q)).sum()), .01 * self.peak)
                if e < 1e-7 and left_ <= 1e-9 * scale: self.state = st; self.rounds += it; return True
                if lone and not over: go_ = (pin * (vec - base[0]))[pinned]; led = way is not None and float(go_ @ way) > .7 * float(np.linalg.norm(go_) * np.linalg.norm(way)); way = go_      # does something still push it on the same way as before?
                over = over + 1 if lone and turns and (over or .1 * before < left_) and left_ <= (1e-3 if (single or turns > 12) and not led else 1e-5) * scale else 0      # what may roll or turn freely doesn't settle any better
                if over and (np.abs(step).max(initial=0) <= 1e-3 * max(np.abs(vec - base[0]).max(), 1e-30) or over > 9): self.idle = left_ / max(scale, 1e-300); self.state = st; self.rounds += it; return True
                if lone and not over:      # at rest against its springs, so on from here with softer ones
                    path += float(np.abs(vec - base[0])[pinned].max()); turns += 1
                    if turns > 80 or path > 3 * self.size: self.gone = True; self.away = st > 0; return False
                    if left_ > max(.05 * before, 1e-5 * scale): hold = max(hold / 16, low)      # only while it still helps: what may roll freely needs a little hold
                    before = left_; base = vec.copy(), self.lam.copy(), st.copy(); seen = set(); single = False; n = 0
            if was is not None:
                if single:      # going round in circles, so change one node at a time, always the last of those that want to (Murty's rule, which cannot circle)
                    odd = np.flatnonzero((st != was) | (self.rest != rest))
                    if len(odd): i = odd[-1]; s_, z_ = st[i], self.rest[i]; st = was.copy(); self.rest = rest.copy(); st[i] = s_; self.rest[i] = z_
                elif (st != was).any(): key = st.tobytes(); single = key in seen; seen.add(key)
            late = n > most + 40 * single
            if late and not lone: return False
            st_ = st; was_ = st if was is not None and (st == was).all() and (self.rest == rest).all() else None; was = st; rest = self.rest; a.Apply(self.gf.vec, self.res)
            if self.fixed is None or r.metal or (self.bulk or self.warm) and np.abs(vec - self.fixed).max() > (1e-9 if lone else 1e-3) * self.size: a.AssembleLinearization(self.gf.vec); self.grips(a.mat, np.zeros(nd)); self.fixed = vec.copy()      # a little further on, the stiffness is still good enough
            noise = self.grain * float(np.abs(vec).max()); res = self.res.FV().NumPy() - fv * load; self.grips(None, res, load); res -= self.push(q)
            if lone and it == 0 and not shove and not st.any() and not self.lam.any() and np.abs(self.S.felt(res)).sum() <= 1e-14 * self.stiff * self.size: self.state = st; return True      # nothing pulls at anything yet, so what is loose stays where it is
            i, j, v, left = self.rows(q, st)
            if lone and was_ is st_ and left_ <= 1e-9 * (scale := max(pull, float(np.abs(self.push(q)).sum()), .01 * self.peak)) and np.abs(self.S.felt(res)).max() <= max(1e-9 * scale, noise) and (np.abs(left[:self.n]) <= 1e-7 * self.M * self.give * max(self.lam[:, 0].max(), 0)).all(): self.state = st; self.rounds += it; return True      # in balance: what is left is rounding
            if lone: i, j, v = np.r_[i, pinned], np.r_[j, pinned], np.r_[v, hold * pin[pinned]]; res[pinned] += hold * pin[pinned] * (vec - base[0])[pinned]
            A = self.sum.add(a.mat, 2 * self.n if self.rubs else self.n, i, j, v, lambda: self.next_door(q, st))
            if A.changed: self.K.also = ~A.old; self.K.pos = self.K.used = None; self.K.perm = None; A.changed = False
            rhs = np.r_[res, left]
            if shove: rhs += A.times(np.r_[goal, np.zeros(len(left))]) + (np.r_[r.ties.shoved(goal), np.zeros(len(left))] if r.ties else 0)      # what is pushed along by hand takes the rest with it
            nil = max(1e-10 * max(pull, float(np.abs(self.push(q)).sum())), noise); self.K.still = lambda x: np.r_[np.full(k, nil + self.grain * float(np.abs(x[:k]).max())), np.tile(1e-12 * self.size * self.M, 2 if self.rubs else 1)]; r.tick("contact", t); t = time.time(); d = self.K.solve(A, rhs); r.tick("linear solve", t)
            step = goal.copy() if shove else np.zeros(nd); step[self.S.idx] -= d[:k]; dl = d[k:]
            if lone and (late or not np.isfinite(d).all() or np.abs(vec + step - base[0]).max(initial=0) > .25 * self.size or self.stride(q, vec + step - base[0]) > 1 or self.folds(step)):      # too far in one go, or no rest: back to where it was, with stiffer springs
                tries += 1
                if tries > 12: return False
                if shove and it == 0 and np.isfinite(d).all() and self.stride(q, goal) > 1: self.long = True; raise FloatingPointError
                hold *= 32; vec[:], self.lam[:], self.state[:] = base; was = None; next_ = base[2].copy(); goal[fixed] = bcv[fixed] * load - vec[fixed]; shove = bool(np.abs(goal).max(initial=0) > 1e-15); seen = set(); single = False; n = 0; continue
            if not np.isfinite(d).all(): raise FloatingPointError
            if it == 0 and not lone:
                go = 1.0
                if aim:      # which way do the loads carry it, and what does it meet first?
                    G0 = q["G"]; G1 = self.drift(q, step); when = np.where((q["M"] > 1e-3 * self.M) & (G0 > G1), G0 / np.maximum(G0 - G1, 1e-300), np.inf); soon = when.min(initial=np.inf); hit = soon < 1; go = min(soon, 1.0)
                if self.stride(q, step * go) > 1: self.long = True; raise FloatingPointError      # so far that something might be jumped over
                if aim and hit: next_ = np.where(when <= 1.05 * soon, SMOOTH if self.rubs else STICK, APART); vec += step * go; goal -= goal * go; shove = bool(np.abs(goal).max(initial=0) > 1e-15); was = None; continue
            if it and np.abs(step).max(initial=0) > .5 * self.size: raise FloatingPointError
            if first is None: first = np.abs(step).max(initial=0)
            elif self.near_by and not lone and np.abs(step).max(initial=0) > first + .01 * self.safe: self.long = True; raise FloatingPointError      # swinging about, it could end up on the other side of something
            if single and n > (10 if lone else 25) or over > 2: step *= .5; dl = .5 * dl      # still no rest: go only half the way
            self.lam[:, 0] -= dl[:self.n]
            if self.rubs: self.lam[:, 1] -= dl[self.n:]
            else: self.lam[:, 1] = 0
            if soft and not shove and not (r.ties and r.ties.far(vec)): step *= self.brake(step, fv * load, load, self.push(q), (pinned, hold * pin[pinned], base[0][pinned]) if lone else None)
            vec += step; goal[:] = 0; shove = False; n += 1
            e = np.abs(step).max(initial=0) / max(np.abs(vec).max(), 1e-30)
        return False

    def brake(self, step, f, load, push, spring):
        """How much of a step to take where metal yields. With the pressures it leads to, the energy along the way has one lowest point; a step that goes past it swings back and forth for ever."""
        vec, I, base = self.vec, self.S.idx, self.vec.copy()
        def slope(k):
            vec[:] = base + k * step
            try: self.a.Apply(self.gf.vec, self.res)
            except (FloatingPointError, EngineError): return np.inf
            res = self.res.FV().NumPy() - f; self.grips(None, res, load); res -= push
            if spring: at, c, x = spring; res[at] += c * (vec[at] - x)
            g = float(step[I] @ res[I]); return g if np.isfinite(g) else np.inf
        try:
            g0 = slope(0.0); k = 1.0; g = slope(1.0)
            if not g0 < 0: return 1.0
            a, ga, b, gb = 0.0, g0, None, np.inf
            for _ in range(8):
                if g <= .7 * -g0 and (g >= .7 * g0 or k >= 1): break
                if g > 0: b, gb = k, g
                else: a, ga = k, g
                k = .5 * (a + b) if not np.isfinite(gb) else min(max(a - ga * (b - a) / (gb - ga), a + .1 * (b - a)), b - .1 * (b - a)); g = slope(k)
            return k
        finally: vec[:] = base
    def folds(self, step):      # would this step turn any of it inside out?
        self.vec += step; out = self.r.folds(); self.vec -= step; return out
    def flatten(self, *a):
        """Corners that turn out to lie flat hand their load to the faces beside them, unless they would sink in without a force of their own."""
        lie = self.sharp & (self.tilt < .004)
        if not lie.any(): return
        kept = [z.copy() for z in (self.vec, self.lam, self.state, self.rest, self.sharp)]; q = self.near; deep = self.deep(q)[1].max(initial=0); st = self.state.copy(); st[self.nl:][lie] = APART; load = lie & (self.lam[self.nl:, 0] > 0); self.lam[self.nl:][lie] = 0; self.sharp = self.sharp & ~lie; self.frozen = True
        for p in self.xl[self.nl:][load]: d = np.hypot(*(self.xl[:self.nl] - p).T); st[:self.nl][(st[:self.nl] == APART) & (q["M"][:self.nl] > 0) & (d <= min(d.min() + 1e-12, 1.01 * self.size_.max()))] = SMOOTH if self.rubs else STICK
        try: ok = self.carry(*a, guess=st) and self.deep(self.look(self.vec, a[2]))[1].max(initial=0) <= max(1.01 * deep, 1e-3)
        except (FloatingPointError, EngineError): ok = False
        if not ok: self.vec[:], self.lam[:], self.state, self.rest, self.sharp = kept; self.look(self.vec, a[2])
        self.frozen = False

    def drift(self, q, step):      # the distances after a small movement
        d = np.stack([step[q["dof"]], step[q["dof"] + self.h]], -1); rel = np.einsum("igk,igkc,igc->ig", q["N"], d, q["n"]); return q["G"] + np.bincount(self.la.reshape(-1), np.einsum("ig,ige,ig->ie", q["w"], self.ph, np.where(q["on"], rel, 0)).reshape(-1), self.n)
    def stride(self, q, step):      # how far the faces pass along each other, against what is safe
        F = self.F; d = np.stack([step[F.dof], step[F.dof + self.h]], -1); rel = np.einsum("igk,ikc->igc", self.Ns, d[self.s]) - d[self.m][q["by"]][..., :2, :].mean(-2); far = np.where(np.isfinite(q["far"]), np.hypot(rel[..., 0], rel[..., 1]) / np.maximum(q["far"], self.safe), 0); return far.max(initial=0)

    def settle(self, fv, start=0.0):
        """The movement that carries these loads. start: the present one is the answer for the moment before."""
        bcv = self.held(); self.peak = max(self.peak if start else 0.0, float(np.abs(fv).sum())); vec = self.vec; path = [(1.0, 1.0)]; M = self.r.metal      # metal that yields goes along with every step
        if M and not start: M.forget()
        if M: M.aim()
        if not start:
            if self.r.ties: self.r.ties.rest()
            vec[:] = 0; self.lam[:] = 0; self.state[:] = 0; self.old[:] = 0; self.slid[:] = 0; self.near = None; self.was = self.room(0.0); n = max(int(self.r.job.get("steps") or 0), 4 if self.rubs else 2 if self.bulk else 1); tight = self.rubs and any(o if not isinstance(o, list) else True for o in self.off)
            path = ([(0.0, (i + 1) / n) for i in range(n)] if tight else []) + [((i + 1) / n, 1.0 if tight else (i + 1) / n) for i in range(n)]; self.trend = None
            if self.rubs and not self.pin.any() and (self.was > 1e-6 * self.size).any(): path = [(path[0][0] * .08, path[0][1] * .08)] + path      # a short first step shows which way everything goes
        at = (0.0, 0.0); todo = path[::-1]; cuts = 0; whole = max(np.abs(np.diff(np.array([at] + path), axis=0)).max(1).min(), 1e-9)
        if self.warm: self.fixed = None      # another temperature, another stiffness
        while todo:
            go = todo[-1]; keep = vec.copy(), self.lam.copy(), self.state.copy(); self.steps += 1
            if M: M.part(go[0])
            what = (self.fv0 + go[0] * (fv - self.fv0), 1.0, 1.0, self.bc0 + go[0] * (bcv - self.bc0)) if start else (fv, go[0], go[1], bcv)
            way = np.array(go) - at; self.landing(way, start); self.near_by = bool(start or at != (0.0, 0.0))
            try:
                if M and self.pin.any() and not self.lam.any() and what[0].any(): self.place(*what)
                ok = self.carry(*what)
            except (FloatingPointError, EngineError): ok = False
            if not ok and not self.pin.any() and np.abs(way).max() < .13 * whole:      # it doesn't get any easier with smaller steps, so something snaps, like a hook that goes in. Follow it on its way, held back by a drag that fades
                vec[:], self.lam[:], self.state[:] = keep; self.fixed = None; self.long = False
                try: ok = self.carry(*what, drag=True)
                except (FloatingPointError, EngineError): ok = False
            if ok and self.r.folds(): ok = False
            if ok and start and M and M.fuss and np.abs(way).max() > .04 and M.strayed() > M.fuss:      # the flow turns too much for one step
                vec[:], self.lam[:], self.state[:] = keep; self.fixed = None; self.long = False; todo.append(((at[0] + go[0]) / 2, (at[1] + go[1]) / 2)); continue
            if ok and len(todo) == 1: self.flatten(*what)
            if ok:
                if M: M.commit(); M.along and M.along(go[0])
                if self.rubs:
                    told = np.isfinite(self.land); s = self.near["S"] / np.maximum(self.near["M"], 1e-300); self.slid += np.where((self.state == FORTH) | (self.state == BACK), np.where(told, np.abs(s - np.where(told, self.land, 0)), np.maximum(np.abs(s) - self.was, 0)), 0); before = self.was
                self.old[:] = vec; self.r.ties and self.r.ties.keep(vec); self.was = self.room(1.0 if start else go[1]); at = go; todo.pop()
                if self.rubs: self.trend = way, np.where((self.state == APART) & (before > 0) & (self.was > 0), s, 0), before - self.was
                continue
            vec[:], self.lam[:], self.state[:] = keep; self.fixed = None; cuts += 0 if self.long else 1; self.long = False
            if M and cuts > 6 and M.flowing: import yielding; M.part(at[0]); M.there(); self.fv0, self.bc0 = self.fv0 + at[0] * (fv - self.fv0) if start else at[0] * fv, bcv.copy(); raise yielding.Gives(at[0], "contact")
            if cuts > (4 if self.gone else 16) or self.steps > 2000: self.failed()
            todo.append(((at[0] + go[0]) / 2, (at[1] + go[1]) / 2))
        self.fv0, self.bc0 = fv.copy(), bcv.copy(); M and M.there()

    def place(self, *what):
        """Loose parts find their place before any metal yields: on the way there they press on single points, far harder than in the end."""
        M = self.r.metal; kept = self.vec.copy(), self.lam.copy(), self.state.copy(); M.calm(True); self.fixed = None
        try: ok = self.carry(*what)
        except (FloatingPointError, EngineError): ok = False
        finally: M.calm(False); self.fixed = None; self.long = False
        if not ok: self.vec[:], self.lam[:], self.state[:] = kept

    def room(self, share): q = self.look(self.vec, share); return np.where(q["M"] > 1e-3 * self.M, np.maximum(q["G"], 0) / np.maximum(q["M"], 1e-300), 0)      # what is left between the parts
    def unheld(self, adrift):
        """The message for the first part that nothing holds: neither a support, nor contact with a part that is held, directly or through others."""
        self.adrift = adrift; at = {int(i): k for k, (I, _) in enumerate(adrift) for i in I.tolist()}; who = np.array([at.get(int(i), -1) for i in self.F.dof[:, 0]]); held = {-1}      # which loose part every face belongs to
        while more := {int(w) for c in range(len(self.conds)) if held & (g := set(who[self.F.cond == c].tolist())) for w in g} - held: held |= more
        return next((e for k, (_, e) in enumerate(adrift) if k not in held), None)
    def landing(self, way, start):
        """Where along the face every open point will land, if it goes on closing and sliding as in the last step. Unknown for those that weren't closing."""
        self.land = np.full(self.n, np.nan)
        if not self.rubs or self.trend is None: return
        last, s, closed = self.trend; big = np.abs(last).max()
        if not start and np.abs(way * big - last * np.abs(way).max()).max() > 1e-6 * big * np.abs(way).max(): return      # another kind of step
        n = self.was / np.maximum(closed, 1e-300); s = s * np.minimum(n, np.abs(way).max() / big if not start else np.inf); s = np.clip(s, -self.was, self.was) if start else s; self.land = np.where((self.was > 0) & (closed > 1e-3 * self.was), s, np.nan)
    def failed(self):
        if self.gone and self.away is not None:
            j = self.away[self.la].any(1); touch = set(self.F.dof[np.r_[self.s[j], self.near["by"][j].reshape(-1)], :2].reshape(-1).tolist())
            if any(not touch & set(I.tolist()) for I, _ in self.adrift): raise EngineError("contact", "A part comes loose: it no longer touches the others, and nothing else holds it.")
        if self.sharp.any() and self.near_by: raise EngineError("contact", "The parts find no rest where they touch. Two sharp corners may have caught on each other: a small rounding on one of them helps. Or a load is too large for the way a part is held.")
        raise EngineError("contact", "The parts find no rest where they touch. A part may slide away, or a load is too large for the way it is held.")
    def finish(self, fv): self.lam[self.state == APART] = 0; self.q = q = self.look(self.vec, 1.0); self.force = self.push(q); self.finish_(fv + self.force)

    # ---- one moment after another
    def keep(self): return [q.copy() for q in (self.vec, self.lam, self.state, self.old, self.slid, self.was, self.sharp)]
    def recall(self, kept): self.vec[:], self.lam[:], self.state[:], self.old[:], self.slid[:], self.was[:], self.sharp[:] = kept; self.fixed = None

    # ---- what comes out
    def report(self):
        """For every contact: the force passed on, the pressure, how much of it touches, and the pressure along the edge."""
        q = self.q; F = self.F; la = self.la; ne, nl = self.ne, self.nl; out = []; U = q["U"][..., :3, :]; g = q["w"][..., None] * q["tr"] * np.where(self.rank[self.s][:, None] > self.rank[self.m[q["m"]]], 1, -1)[..., None]; M = np.maximum(q["M"], 1e-300); gap = np.where(q["M"] > 1e-3 * self.M, q["G"] / M, np.nan); tight = self.J0 * GW
        e = slice(0, ne); J = np.einsum("igk,ikc->igc", self.Ds[e], F.X[self.s[e]] + U[e, 0]); st = np.hypot(J[..., 0], J[..., 1]) / self.J0[e]; wide = np.zeros(self.n); np.add.at(wide, la[e], np.einsum("ig,ig,ige->ie", self.w[e], st, self.ph[e])); wide = np.where(np.arange(self.n) < nl, wide / np.maximum(self.M, 1e-300), 1)      # how much the surface has stretched, which thins the pressure out
        p, t = self.lam[:, 0] / wide, self.lam[:, 1] / wide; ends = np.stack([F.dof[self.s, e] for e in (0, 1)], 1); u = np.stack([self.vec[ends], self.vec[ends + self.h]], -1); n = np.stack([q["n"][:, 0], q["n"][:, -1]], 1); r_ = lambda a, d=6: [float(f"{v:.{d}g}") for v in np.asarray(a).reshape(-1)]
        spots = self.patches(); part = self.rims(gap)
        for k, c in enumerate(self.conds):
            i = np.flatnonzero(F.cond[self.s] == k); l = np.unique(la[i]); f = g[i].sum((0, 1)) if len(i) else np.zeros(2); o = dict(id=c["id"]); out.append(o)
            if not len(i): o["alone"] = True; continue
            if self.idle > 1e-6: o["idle"] = self.idle      # what is left over because nothing stops a part from rolling or turning
            z = i[i < ne]; z = z[(self.rank[self.s[z]] > 0) | (self.lam[la[z], 0] > 0).any(1)]; main = z[self.rank[self.s[z]] > 0]; co = i[i >= ne]; ln = l[l < nl]; j = ln[int(p[ln].argmax())]; share = np.maximum(q["ln"][z], 0) > 0; st = self.state[ln]; C = g[co].sum(1); on = np.hypot(*C.T) > 1e-6 * max(np.hypot(*f), 1e-300) if len(co) else []
            o.update(F=[float(v) for v in f], force=float(np.hypot(*f)), squeeze=float((q["w"][i] * q["ln"][i]).sum()), rub=float((q["w"][i] * np.abs(q["lt"][i])).sum()), pmax=float(max(p[j], 0)), at=(self.xl[j] / MM).tolist(), length=float((tight[z] * share).sum(1) @ part[z] / MM), full=float(tight[main].sum() / MM), stick=int(((st == STICK) | (st == SMOOTH)).sum()), slide=int(((st == FORTH) | (st == BACK)).sum()), slip=float(self.slid[l].max()) / MM, gap=float(np.nanmax(gap[ln]) / MM) if np.isfinite(gap[ln]).any() else None, rubs=bool(self.mu[k] > 0),
                     corners=self.gather([((self.xl[la[y, 0]] / MM).tolist(), C[x]) for x, y in enumerate(co) if on[x]]))
            few = [len(j) for k_, j, w, open_ in spots if k_ == k and open_ and w > .02 * o["squeeze"]]; o["across"] = min(few) if few else None      # elements across the narrowest patch that matters
            o["sunk"] = float(max(self.deep(q)[0][z].max(initial=0), (self.deep(q)[1] * F.len[self.s[ne:]])[co - ne].max(initial=0)) / MM); o["line"] = dict(x=r_(F.X[self.s[z], :2] / MM, 8), u=r_(u[z] / MM), n=r_(n[z], 4), p=r_(p[la[z]]), t=r_(t[la[z]]), g=r_(np.nan_to_num(gap[la[z]], nan=1e9) / MM))
        return out
    def rims(self, gap):
        """How much of every face touches. Where the contact ends inside a face, the pressure falls towards that point like a root, and the gap opens from it like the power 3/2."""
        ne = self.ne; la = self.la[:ne]; L = self.J0[:ne] @ GW; p = self.lam[:, 0]; on = p > 0; out = np.ones(ne); at = {}
        for j, (a, b) in enumerate(la): at.setdefault(int(a), []).append(j); at.setdefault(int(b), []).append(j)
        for j in np.flatnonzero(on[la[:, 0]] != on[la[:, 1]]):
            a, b = la[j] if on[la[j, 0]] else la[j, ::-1]; t = []; next_ = lambda n: next(((i, int(la[i][la[i] != n][0])) for i in at[int(n)] if i != j), None)
            if q := next_(a): s = L[q[0]] / L[j]; t.append(float(np.interp(p[a] / 6 / max(s * (p[a] / 3 + p[q[1]] / 6) + p[a] / 3, 1e-300), *RIM)))
            if (q := next_(b)) and np.isfinite(gap[[b, q[1]]]).all(): g, h = np.maximum(gap[[b, q[1]]], 0) ** (2 / 3); t.append(max(0.0, 1 - g * L[q[0]] / ((h - g) * L[j])) if h > g else 0.0)
            if t: out[j] = sum(t) / len(t)
        return out
    def patches(self):
        """Every stretch that touches: which condition, which faces, the force it passes on, and whether it ends somewhere along the faces and not where they end."""
        q = self.q; ne, la = self.ne, self.la[:self.ne]; on = (q["ln"][:ne] > 0).any(1) & (self.lam[la, 0] > 0).any(1); up = np.arange(self.n); at = {}
        def top(i):
            while up[i] != i: up[i] = up[up[i]]; i = up[i]
            return i
        for a, b in la[on]: up[top(a)] = top(b)
        for j in np.flatnonzero(on): at.setdefault(top(la[j, 0]), []).append(int(j))
        off = set(la[~on].reshape(-1).tolist()); w = (q["w"][:ne] * np.maximum(q["ln"][:ne], 0)).sum(1); return [(int(self.F.cond[self.s[j[0]]]), np.array(j), float(w[j].sum()), bool(off & set(la[j].reshape(-1).tolist()))) for j in at.values()]
    def rough(self, count):
        """Triangles to refine so that the pressure has a few elements to rise and fall in."""
        mark = np.zeros(count, bool); P = [p for p in self.patches() if p[3] and len(p[1]) < 8]; mesh = self.r.own; F = self.F; q = self.q; L = {}
        for _, j, f, _ in P:
            near = np.isin(self.la[:self.ne], self.la[j]).any(1); i = np.r_[self.s[:self.ne][near], self.q["by"][:self.ne][near].reshape(-1)]; L.update(dict.fromkeys(i.tolist()))
        f = np.maximum((q["w"] * q["ln"]).sum(1), 0)
        for j in np.flatnonzero(f[self.ne:] > .02 * f.sum()) + self.ne: L.update(dict.fromkeys(np.r_[self.s[j], np.flatnonzero(np.isin(F.dof[:, :2], F.dof[self.s[j], :2]).any(1)), q["by"][j].reshape(-1)].tolist()))      # a single point that carries it all: a rounded end whose elements are far too large, or a corner
        for i in L: mark[next(t.nr for t in mesh[mesh[ElementId(BND, F.nr[i])].edges[0]].elements if t.VB() == VOL and mesh[t].mat in self.r.solids)] = True
        return mark
    def gather(self, L):
        out = {}
        for p, f in L: out[tuple(p)] = out.get(tuple(p), 0) + f
        return [dict(at=list(p), F=[float(v) for v in f]) for p, f in out.items()]
    def deck(self, els):
        """The same contact for CalculiX. els: the node numbers of each triangle, corners first."""
        F, o, mesh = self.F, [], self.r.own; nr = {}
        for i in range(F.n):
            t = next(t for t in mesh[mesh[ElementId(BND, F.nr[i])].edges[0]].elements if t.VB() == VOL and mesh[t].mat in self.r.solids); v = [w.nr for w in mesh[t].vertices]; a, b = (v.index(int(q)) for q in F.dof[i, :2])
            P = [mesh[w].point for w in mesh[t].vertices]; turned = (P[1][0] - P[0][0]) * (P[2][1] - P[0][1]) - (P[2][0] - P[0][0]) * (P[1][1] - P[0][1]) < 0; k = [0, 2, 1] if turned else [0, 1, 2]; nr[i] = (t.nr + 1, {(0, 1): 1, (1, 2): 2, (0, 2): 3}[tuple(sorted((k.index(a), k.index(b))))])
        for k, c in enumerate(self.conds):
            on = F.cond == k; E = min(float(self.r.maxprop_of("E", F.mat[i])) for i in np.flatnonzero(on)) / 1e6; top = int(self.rank[on].max(initial=0)); off = self.off[k]
            if top < 1: continue
            for g in range(top + 1): o += [f"*SURFACE, NAME=C{k + 1}F{g + 1}, TYPE=ELEMENT"] + [f"{nr[i][0]}, S{nr[i][1]}" for i in np.flatnonzero(on & (self.rank == g))]
            o += [f"*SURFACE INTERACTION, NAME=C{k + 1}", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", f"{100 * E:.6g}, {1e-6 * E:.6g}"]
            if self.mu[k] > 0: o += ["*FRICTION", f"{self.mu[k]:.6g}, {10 * E:.6g}"]
            for g in range(1, top + 1):
                for h in range(g): o += [f"*CONTACT PAIR, INTERACTION=C{k + 1}, TYPE=SURFACE TO SURFACE", f"C{k + 1}F{g + 1}, C{k + 1}F{h + 1}"] + ([f"*CLEARANCE, MASTER=C{k + 1}F{h + 1}, SLAVE=C{k + 1}F{g + 1}, VALUE={self.num(off):.6g}"] if off and not (isinstance(off, list) and any(engine.uses(off, q) for q in "xyr")) and self.r._own else ["** The extra room between these parts isn't part of this file"] if off else [])
        return o
    def measure(self, id, qty):
        o = next((q for q in self.report() if q["id"] == id), None)
        if not o or o.get("alone"): raise EngineError("probe", "Nothing lies opposite this contact.")
        if o[qty] is None: raise EngineError("probe", "Nothing lies opposite this contact.")
        return {"value": o[qty], **({"at": o["at"]} if qty == "pmax" else {})}


def slowly(r, times, ready):
    """Loads that change slowly: every kept moment follows from the one before, because rubbing depends on what came first."""
    c = r.contact; q = r.solid; out = []
    for i, t in enumerate(times): ready(i); f = q["loads"](); r.log(f"contact at {i + 1} of {len(times)}"); c.settle(f, 1.0 if i else 0.0); out.append((c.keep(), f.copy()))
    return out
