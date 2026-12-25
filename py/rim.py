"""What passes through an edge: heat, current and forces.

Added up over the nodes of an edge, what the equations leave over is far more accurate than a slope read off the mesh. But the node where two
edges meet holds what passes through both. What a given condition brings, such as convection, is known by itself and is taken off. Where two
edges meet that both hold the temperature or the part, the slopes right beside the corner say how the rest is shared out.
"""
import math
import numpy as np
from ngsolve import *
import engine

GAUSS = [(.5 - math.sqrt(.15), 5 / 18), (.5, 8 / 18), (.5 + math.sqrt(.15), 5 / 18)]; REF = np.array([[1.0, 0], [0, 1], [0, 0]])


class Rim:
    """The pieces of all edges of a mesh: which edge each belongs to, its two end nodes and the triangles beside it."""
    def __init__(self, mesh):
        E = list(mesh.Elements(BND)); self.mesh = mesh; self.key = (mesh.ne, mesh.nv); self.name = np.array([e.mat for e in E], object); self.v = np.array([[q.nr for q in e.vertices] for e in E]).reshape(-1, 2); self.edge = [e.edges[0] for e in E]
    def pieces(self, edges): return np.flatnonzero(np.isin(self.name.astype(str), [str(e) for e in edges])) if len(edges) else np.zeros(0, int)
    def nodes(self, edges): return np.unique(self.v[self.pieces(edges)])
    def along(self, i, cf, ids):
        """A quantity at three points of one piece, from the triangle beside it that lies in one of these regions: (how near the first node, 0 to 1; normal out of the triangle times length; unit way along it; value)."""
        mesh = self.mesh
        for q in mesh[self.edge[i]].elements:
            el = mesh[q]
            if el.mat in ids: break
        else: return []
        V = [n.nr for n in el.vertices]; a, b = V.index(self.v[i][0]), V.index(self.v[i][1]); c = 3 - a - b; t = mesh.GetTrafo(q); out = []
        for s, g in GAUSS:
            m = t(*map(float, (1 - s) * REF[a] + s * REF[b])); J = np.array(m.jacobi).reshape(2, 2); d = J @ (REF[b] - REF[a]); n = np.array([d[1], -d[0]])
            if n @ (J @ (REF[c] - REF[a])) > 0: n = -n
            v = cf(m); out.append((1 - s, g * n, d / np.hypot(*d), np.array(v, float).reshape(-1)))
        return out
    def share(self, R, edges, held, direct):
        """What passes through these edges. R: at every node, all that no given condition accounts for. held: the edges it can come through. direct(normal, value) with (cf, regions): what the slopes say."""
        edges, held = set(edges), set(held); N = self.nodes(edges); both = np.intersect1d(N, self.nodes(held - edges)); total = float(R[np.setdiff1d(N, both)].sum()); f, cf, ids = direct
        for v in both:
            at = [i for i in np.flatnonzero((self.v == v).any(1)) if self.name[i] in held]; names = {self.name[i] for i in at}; mine = names & edges
            if not mine: continue
            d = {n: 0.0 for n in names}
            for i in at:
                for near, n, _, q in self.along(i, cf, ids): d[self.name[i]] += (near if self.v[i][0] == v else 1 - near) * f(n, q)
            total += sum(d[n] for n in mine) + (R[v] - sum(d.values())) * len(mine) / len(names)
        return total


def of(r):
    if getattr(r, "_rim", None) is None or r._rim.mesh is not r.mesh or r._rim.key != (r.mesh.ne, r.mesh.nv): r._rim = Rim(r.mesh)
    return r._rim


def known(r, key, edges=None):
    """What the given conditions take at every node, all of them or only those on these edges."""
    b = BilinearForm(r.X); some = False
    for es, _, term in r.neu.get(key, []):
        on = [e for e in es if edges is None or e in edges]
        if on: b += term * ds(definedon=r.bnd(on)); some = True
    if not some: return np.zeros(r.rng[key].stop - r.rng[key].start)
    o = r.gvec().CreateVector(); b.Apply(r.gvec(), o); return o.FV().NumPy()[r.rng[key]].copy()


def holds(r, key):      # the edges with a set temperature or voltage
    return set(r.edges_of("temperature") + (r.edges_of("inlet") if r.on["flow"] else [])) if key == "T" else set(r.edges_of("voltage"))


def slope(r, key):
    T = r.G.get("T"); return lambda n, q: float(n @ q), r.prop("k" if key == "T" else "sigma", T) * grad(r.G[key]) * r.w


def side(r, key, d):
    """What enters one region through its outline, node by node: what it conducts less what is made inside it."""
    g, D = r.G[key], r.mats([d]); fs = g.space; v = fs.TestFunction(); prop, _ = r.prop("k", r.G["T"]) if key == "T" else r.prop("sigma", r.G.get("T")), 0; f = LinearForm(prop * grad(g) * grad(v) * r.w * dx(definedon=D))
    if key == "T":
        for q in r.job.get("sources", []):
            if q["region"] == d: Q = r.expr(q["Q"], g) if q.get("Q") is not None else r.expr(q["P"]) / Integrate(r.w * dx(definedon=D), r.mesh); f += -Q * v * r.w * dx(definedon=D)
        for q in r.faces():
            if d in q["regions"]: f += r.expr(q["h"]) * q["sides"] * (g - r.expr(q["Tinf"])) * v * dx(definedon=D)
        if r.rate is not None: f += r.prop("rho") * r.prop("cp", g) * r.gain * v * r.w * dx(definedon=D)      # what it takes up itself
        if "V" in r.G and d in r.conductors: f += -r.prop("sigma", g) * InnerProduct(grad(r.G["V"]), grad(r.G["V"])) * v * r.w * dx(definedon=D)
    return f.Assemble().vec.FV().NumPy().copy()


def way(r, edges):
    """Which regions what is counted leaves, for edges with a region on both sides, and which one it goes into: from a solid into a fluid, out of the part they all belong to, or from the region that comes first."""
    ids = [d["id"] for d in r.job["domains"]]; S = {e: r.edge_sides(e) for e in edges}; wet = set(r.fluids); outer = [e for e in edges if len(S[e]) == 1]; inner = [e for e in edges if len(S[e]) == 2]
    if any(S[e] <= wet for e in inner): raise engine.EngineError("probe", "This edge lies inside the fluid, where heat also moves with the flow. Measure at a wall instead.")
    if all(S[e] & wet for e in edges): return {next(iter(S[e] - wet)): [q for q in inner if S[q] - wet == S[e] - wet] for e in inner}, None
    if outer: raise engine.EngineError("probe", "Some of these edges are on the outside and some lie between two parts, so there is no single way to count. Measure them apart.")
    one = set.intersection(*(S[e] for e in edges)) - wet
    if not one: raise engine.EngineError("probe", "These edges belong to different parts, so there is no single way to count. Measure them one at a time.")
    a = min(one, key=ids.index); to = {q for e in edges for q in S[e]} - {a}; return {a: list(edges)}, (a, sorted(to, key=ids.index))


def flux(r, key, edges, whole=False):
    """Heat or current through edges. On the outside, plus means into the model. whole: what a condition on these edges puts into the model, also where they lie inside."""
    m, nv = of(r), r.mesh.nv; edges = list(edges); inner = [] if whole else [e for e in edges if len(r.edge_sides(e)) == 2]; o = 0.0; f, cf = slope(r, key); held = holds(r, key)
    if inner:
        out, _ = way(r, edges)
        for d, es in out.items():
            rim = [e for e in r.seg if d in r.edge_sides(e)]; lone = [e for e in rim if len(r.edge_sides(e)) == 1]; o -= m.share(side(r, key, d)[:nv] + known(r, key, lone)[:nv], es, (set(rim) - set(lone)) | (held & set(rim)), (f, cf, [d]))
        edges = [e for e in edges if e not in inner]
        if not edges: return o
    R = r.vol_residual()[r.rng[key]] + known(r, key); return o + m.share(R[:nv], edges, held, (f, cf, list(r.dom))) - float(known(r, key, edges)[:nv].sum())


def drag(r, edges, k):
    """The force of the fluid on its walls, sideways (k = 0) or up."""
    m, nv = of(r), r.mesh.nv; u, p = r.G["u"], r.G["p"]; h = u.space.ndof // 2; a = slice(k * h, k * h + nv); g = Grad(u); mu = r.prop("mu", r.G.get("T")); sym = r.varmu; w = r.w
    cf = CF((w * (mu * (g[k, 0] + (g[0, k] if sym else 0)) - (p if k == 0 else 0)), w * (mu * (g[k, 1] + (g[1, k] if sym else 0)) - (p if k == 1 else 0)))); R = r.vol_residual()[r.rng["u"]] + known(r, "u")
    o = known(r, "u", edges)[a].sum() - m.share(R[a], edges, r.wet[k], (lambda n, q: float(n @ q), cf, r.planar))
    if not sym:      # with an even viscosity the equations leave out the part of the friction that only shows where a wall turns or slides past
        hoop = u[0] / x if r.axi else CF(0); full = CF((g[0, 0], g[0, 1], g[1, 0], g[1, 1], hoop, w * mu))
        for i in m.pieces([e for e in edges if e in r.wet[2]]):
            for _, n, s, q in m.along(i, full, r.planar): G = q[:4].reshape(2, 2) @ s; o -= q[5] * (s[k] * float(G @ n) - n[k] * (float(G @ s) + q[4]))
    return float(o)


def hold(r, edges, k):
    """The force with which supports hold the part, sideways (k = 0), up, or out of the page."""
    with r.apart():
        m, nv = of(r), r.mesh.nv; f = lambda n, q: float(n @ q)
        if k == 2: P = r.P2; a = P.at["w"].start; return m.share(r.reaction[a:a + nv], edges, r.grasp[2], (f, P.lift(), r.solids)) + P.sprung(edges)
        h = r.V.ndof // 2; a = slice(k * h, k * h + nv); return m.share(r.reaction[a], edges, r.grasp[k], (f, CF((r.pull[k, 0], r.pull[k, 1])) * r.w, r.solids)) + float(r.pushback(edges)[k])
