"""Reference points: a spot anywhere, on the part or beside it, that is tied to edges or points and passes on what acts there.

A stiff tie moves what it is tied to as one rigid piece: every unknown there follows from the movement and the turn of the point, so those
unknowns are taken out of the equations and the point's own take their place (Fold). A spread tie leaves the edge as soft as it is. The point
moves as the edge does on average, weighted by length, and a force or a turning moment on it is shared out over the edge the way stress in a
beam is: evenly for the force, growing with the distance from the middle for the moment. The two are each other's mirror image, so no energy is lost.

Loads on a point are forces on the edge that add up to the same force and moment. Supports, springs and masses act on the average movement,
which for a stiff tie is the movement of the point itself. So everything else goes on working with the movement of the part alone.
A support is exact: for a stiff tie the unknown it holds is left out, for a spread one the force it needs is an unknown of its own."""
import math, numpy as np
from ngsolve import *
import engine; from engine import EngineError, MM

rot = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


class Ref:
    def __init__(self, r, q, V, one, shape):
        self.id, self.stiff, self.axi, self.big = q["id"], q["kind"] == "stiff", r.axi, bool(r.job["physics"].get("largeDeflection")) and not r.axi; h = self.h = V.ndof // 2; mesh = r.mesh; self.P = P = np.array(q["at"], float) * MM; self.last = 0.0; self.q = q
        edges = [e for e in q.get("edges") or [] if r.edge_sides(e) & set(r.solids)] if q.get("edges") else []; pts = [np.array(p, float) for p in q.get("points") or []]; self.edges = edges
        if not edges and not pts: raise EngineError("ref", "A reference point isn't tied to any part.", at=list(q["at"]))
        m, mx, my = (np.zeros(h) for _ in range(3)); sq = 0.0; nodes = np.zeros(h, bool); Xd, Yd = np.zeros(h), np.zeros(h); one_ = np.zeros(h)
        if edges:
            v = one.TestFunction(); B = ds(definedon=r.bnd(edges)); m, mx, my = (LinearForm(0 * v * dx(definedon=r.mats(r.solids)) + f * v * r.we * B).Assemble().vec.FV().NumPy().copy() for f in (CF(1), x, y)); sq = float(Integrate((x * x + y * y) * r.we * B, mesh)); nodes |= np.array(list(one.GetDofs(r.bnd(edges))), bool); Xd, Yd, one_ = (np.where(nodes, s, 0) for s in shape)
        A = r.edge_len(edges) if edges else 0.0; each = A / max(len(pts), 1) if edges else 1.0; tot = np.array([A, *(float(Integrate(f * r.we * B, mesh)) for f in (x, y))]) if edges else np.zeros(3)
        for p in pts:
            if self.stiff:      # the corner of a triangle takes the place of a point inside: the point passes on what it carries from wherever that is
                C = r.corners(); k = int(C[0][np.argmin(((C[1] - p * MM) ** 2).sum(1))]); p_ = np.array(mesh.vertices[k].point[:2]); n_, s_ = np.array([k]), np.ones(1); nodes[k] = True; Xd[k], Yd[k], one_[k] = *p_, 1.0
            else: (n_, s_), p_ = r.at_point(p, V), p * MM; np.logical_or.at(nodes, n_, np.abs(s_) > 1e-12)
            w = each * (2 * math.pi * max(p_[0], 1e-9) if r.axi and not edges else 1.0); np.add.at(m, n_, w * s_); np.add.at(mx, n_, w * p_[0] * s_); np.add.at(my, n_, w * p_[1] * s_); sq += w * float(p_ @ p_); tot += w * np.array([1, *p_])
        A = float(tot[0]); c = self.c = tot[1:] / A; self.I0 = sq / A - float(c @ c); n = self.n = np.flatnonzero(nodes); self.d = np.r_[n, n + h]; k = len(n); self.p = P - c; self.area = A
        self.mu = m[n] / A; self.ax, self.ay = mx[n] / A - c[0] * self.mu, my[n] / A - c[1] * self.mu; z = np.zeros(k); self.L = max(float(np.sqrt(max(self.I0, 0))), float(np.hypot(*self.p)), 1e-9)
        if not self.axi and self.I0 < 1e-12 * max(float((np.ptp(r.corners()[1], 0) ** 2).sum()), 1e-30): raise EngineError("ref", "One point alone can't pass on a turn. Tie the reference point to at least two points, or to an edge.", at=list(q["at"]))
        self.s_row, self.d_row = np.r_[-self.ay, self.ax], np.r_[self.ax, self.ay]; self.m_rows = np.array([np.r_[self.mu, z], np.r_[z, self.mu]])
        self.J0 = np.array([0 * self.s_row, self.m_rows[1], 0 * self.s_row]) if self.axi else np.vstack([self.m_rows + np.outer([-self.p[1], self.p[0]], self.s_row) / self.I0, self.s_row / self.I0])
        self.a0, self.X, self.Y = one_[n], Xd[n] - P[0] * one_[n], Yd[n] - P[1] * one_[n]      # what a rigid movement is on these unknowns
        self.use = np.array([False, True, False]) if self.axi else np.ones(3, bool)
        if self.axi: self.cols, self.coef = np.c_[np.r_[np.full(k, -1), np.full(k, 1)], np.full(2 * k, -1)], np.zeros((2 * k, 2)); self.coef[k:, 0] = self.a0
        else: self.cols = np.r_[np.tile([0, 2], (k, 1)), np.tile([1, 2], (k, 1))]
        # what holds it
        deep = 2 * math.pi * max(abs(float(c[0])), 1e-9) if r.axi else r.job["thickness"] * MM; hold = q.get("hold") or {}; self.hard = r.maxprop("E") * deep * np.array([1, 1, self.L ** 2]); self.set = [hold.get(a) for a in ("x", "y", "turn")]; self.set = [None if not u else g for u, g in zip(self.use, self.set)]; self.on = np.array([g is not None for g in self.set]); self.lam = np.zeros(3); self.more = np.zeros(3); self.miss = np.zeros(3); self.gap = np.zeros(2 * k)
        spring = q.get("spring") or {}; self.k = np.array([float(spring.get(a) or 0) for a in ("x", "y", "turn")]) * self.use * ~self.on; self.mass = np.array([float(q.get("mass") or 0)] * 2 + [float(q.get("inertia") or 0)]) * self.use
        self.F = [q.get(a) or 0 for a in ("Fx", "Fy", "M")]; self.F = [f if u else 0 for f, u in zip(self.F, self.use)]; self.ws, self.wm = 1.0, 0.0; self.bend = np.zeros((2, 2)); self.tilt = 0.0; self.J = self.J0; self.th = 0.0; self.rest = None

    # ---- where it is
    def state(self, vec):
        """Its movement and turn, and how they change with the movement of the part."""
        u = vec[self.d]
        if not self.big: self.th = 0.0; self.J = self.J0; return self.J0 @ u
        S, D = float(self.s_row @ u), self.I0 + float(self.d_row @ u); n2 = max(S * S + D * D, 1e-300); t = math.atan2(S, D); t += 2 * math.pi * round((self.last - t) / 2 / math.pi); self.th = t; R = rot(t); self.S, self.D, self.n2 = S, D, n2
        self.dth = (D * self.s_row - S * self.d_row) / n2; e = np.array([-1.0, 1.0]) * (R @ self.p)[::-1]; self.J = np.vstack([self.m_rows + np.outer(e, self.dth), self.dth]); return np.r_[self.m_rows @ u + (R - np.eye(2)) @ self.p, t]
    def lay(self, q):
        """Where a rigid movement puts what is tied."""
        if self.axi: return np.r_[0 * self.a0, q[1] * self.a0]
        if not self.big: return np.r_[q[0] * self.a0 - q[2] * self.Y, q[1] * self.a0 + q[2] * self.X]
        c, s = math.cos(q[2]), math.sin(q[2]); return np.r_[q[0] * self.a0 + (c - 1) * self.X - s * self.Y, q[1] * self.a0 + s * self.X + (c - 1) * self.Y]
    def follow(self):
        """How the unknowns that are tied follow the point's own: its movement, and its turn times a length so that all are of one kind."""
        if not self.axi: c, s = math.cos(self.th), math.sin(self.th); self.coef = np.c_[np.r_[self.a0, self.a0], np.r_[-s * self.X - c * self.Y, c * self.X - s * self.Y] / self.L]
        return self.coef
    def curve(self, p, left):
        """What a turn does to the force p on the point, and to the forces `left` that the part puts on what is tied: a lever arm that turns with them."""
        if self.stiff: c, s = math.cos(self.th), math.sin(self.th); self.tilt = -float(left @ np.r_[c * self.X - s * self.Y, s * self.X + c * self.Y]) if left is not None else self.tilt; return
        if not self.big: S, D, n2, R, self.dth = 0.0, self.I0, self.I0 ** 2, np.eye(2), self.s_row / self.I0
        else: S, D, n2, R = self.S, self.D, self.n2, rot(self.th)
        a = R @ self.p; g = p[1] * a[0] - p[0] * a[1] + p[2]; k = float(p[:2] @ a); t = np.array([D, -S]) / n2; self.bend = -g * np.array([[-2 * S * D, S * S - D * D], [S * S - D * D, 2 * S * D]]) / n2 ** 2 + k * np.outer(t, t)

    # ---- its share of the equations
    def alive(self): return self.stiff or bool(self.on.any() or self.k.any() or self.mass.any() or self.bend.any()) or self.big
    def leans(self, v):      # what a turn does to the forces, as a force
        if self.stiff: return self.J[2] * (self.tilt * float(self.J[2] @ v))
        Q = np.vstack([self.s_row, self.d_row]); return Q.T @ (self.bend @ (Q @ v))
    def own(self, geo=1.0): return np.r_[1, 1, 1 / self.L ** 2] * (self.ws * self.k + self.wm * self.mass) + np.r_[0, 0, geo * self.tilt / self.L ** 2]
    def block(self, geo=1.0):
        w = self.ws * self.k + self.wm * self.mass + self.hard * self.on; B = (self.J.T * w) @ self.J      # what is held also gets a spring of its own, which has nothing to do in the end: it keeps the equations solvable in any order
        if self.bend.any() and geo: Q = np.vstack([self.s_row, self.d_row]); B += geo * Q.T @ self.bend @ Q
        return B


class Ties:
    """All reference points of a structure."""
    def __init__(self, r, V, free):
        self.r, self.V, self.n = r, V, V.ndof; D = r.mats(r.solids); one = H1(r.mesh, order=2, definedon=D); f = GridFunction(one); shape = []
        for g in (x, y, CF(1)): f.Set(g, definedon=D); shape.append(f.vec.FV().NumPy().copy())
        self.shape = shape; self.refs = [Ref(r, q, V, one, shape) for q in r.job["refs"]]; self.stiff = [q for q in self.refs if q.stiff]; self.big = any(q.big for q in self.refs); taken = np.full(self.n, -1); self.own = np.zeros(0, int); name = lambda q: q.q.get("name") or "A reference point"
        for i, q in enumerate(self.stiff):
            k = q.d[(q.coef != 0).any(1)] if q.axi else q.d; none = [g is not None and not isinstance(g, (list, str)) and g == 0 for g in q.set]; same = np.array([none[a] and (none[2] or q.axi) for a in (0, 1)])
            shift = np.array(sorted({int(d) + a * q.h for b in r.bcs("displacement") for a, c in enumerate(("ux", "uy")) if b.get(c) not in (None, 0) and b["edges"] for d in np.flatnonzero(np.array(list(one.GetDofs(r.bnd(b["edges"]))), bool))}), int); both = k[~free[k] & same[k // q.h] & ~np.isin(k, shift)]; free[both] = True; self.own = np.r_[self.own, both]      # a support that ends on the tie and wants the same, such as a mirror line: there the point holds alone
            if (~free[k]).any(): j = int(k[np.flatnonzero(~free[k])[0]]) % q.h; raise EngineError("clash", f"{name(q)} is tied stiffly to a place that a support already holds. Take the support off there and hold the reference point instead, or use a spread tie.", at=self.spot(j), id=q.id)
            if (taken[q.d] >= 0).any(): j = int(q.d[np.flatnonzero(taken[q.d] >= 0)[0]]); raise EngineError("clash", f"{name(self.stiff[taken[j]])} and {name(q)} are both tied stiffly to the same place, and it can't follow both. Make one of the ties a spread one, or tie everything to one point.", at=self.spot(j % q.h), id=q.id)
            taken[q.d] = i
        ph = r.job["physics"]; g = r.job.get("gravity", (0, 0)) if ph.get("weight") else (0, 0); self.heavy = np.array([[q.mass[0] * g[0] * q.use[0], q.mass[1] * g[1], 0.0] for q in self.refs]); self.num = lambda a: (r.clock.value if r.clock else float)(a)
        self.free = free.copy(); self.log, self.turns, self.i = [], {}, None
        for q in self.refs: self.free[q.d] &= not q.stiff      # where nothing but a spread tie acts
        seen = []      # does every held direction of a spread tie have something of its own to hold?
        for q in self.refs:
            for j in np.flatnonzero(q.on) if not q.stiff else ():
                w = np.zeros(self.n); w[q.d] = q.J0[j]; w = w * (q.L if j == 2 else 1); size = np.linalg.norm(w); more = np.zeros(3 * len(self.stiff))
                for i, s in enumerate(self.stiff): C = s.follow(); more[3 * i:3 * i + 3] = [sum(float(C[k, a] @ w[s.d[k]]) for a in (0, 1) for k in [s.cols[:, a] == m]) * (s.use[m] and not s.on[m]) for m in range(3)]
                w = np.r_[w * self.free, more]
                for _ in (0, 1):
                    for v, _ in seen: w = w - (v @ w) * v
                rest = np.linalg.norm(w)
                if rest < 1e-7 * size: raise EngineError("clash", f"{name(q)} holds what something else already holds there. Set it free in that direction, or take the other support off.", at=[float(a) / MM for a in q.P], id=q.id)
                seen.append((w / rest, q))
    def grasp(self): return [(q.on.copy(), q.more.copy()) for q in self.refs]
    def regrasp(self, k):
        for q, (on, more) in zip(self.refs, k): q.on, q.more = on.copy(), more.copy()
    def through(self, vec, left):
        """The part of what holds the nodes that comes from the points. The rest comes from supports."""
        o = np.zeros(self.n)
        for q in self.refs: u = q.state(vec); o[q.d] += left[q.d] if q.stiff else q.J.T @ (q.lam - q.k * u)
        return o
    def hands(self, now):
        """What still holds back the points that were let go."""
        return self.put(np.reshape(now, (-1, 9))[:, 6:])
    def spot(self, j): k = self.r.mesh.nv; return [float(self.shape[0][j] / MM), float(self.shape[1][j] / MM)] if j < k else None
    def alive(self): return any(q.alive() for q in self.refs)
    def goals(self, share=1.0):
        """For every point: the loads by now, the set movements, and what still holds back a point that was let go."""
        return [share * v for q, w in zip(self.refs, self.heavy) for v in [*(self.num(f) + g for f, g in zip(q.F, w)), *(0.0 if g is None else self.num(g) * s for g, s in zip(q.set, (MM, MM, 1.0))), *q.more]]
    def put(self, F, stiff=False):
        o = np.zeros(self.n)
        for q, f in zip(self.refs, F):
            if q.stiff or not stiff: o[q.d] += q.J0.T @ f
        return o
    def loads(self, stiff=False): return self.put(np.reshape(self.goals(), (-1, 9))[:, :3], stiff)
    def turned(self, vec):
        o = np.zeros(self.n)
        for q, g in zip(self.refs, np.reshape(self.goals(), (-1, 9))):
            if not q.stiff: q.state(vec); o[q.d] += (q.J - q.J0).T @ g[:3]
        return o
    def deck(self, h1, nodal, num, co, nl):
        """The points in the language of CalculiX: a node for the movement and one for the turn. Returns the set-up and the loads."""
        o, push = [], []; rows, ends = [], []; self.ways = {}; n = len(num); h = self.n // 2; f = lambda v: f"{v:.12g}"; G = np.reshape(self.goals(), (-1, 9)); axis = 2 if self.r.axi else 1
        for i, (q, g) in enumerate(zip(self.refs, G)):
            if not (q.stiff or q.on.any() or q.k.any()): continue      # only loads: they are among the forces on the nodes
            a, b = n + 2 * i + 1, n + 2 * i + 2; at = q.P / MM; o += [f"** {q.q.get('name') or 'Reference point'}", "*NODE", f"{a}, {at[0]:.9g}, {at[1]:.9g}, 0", f"{b}, {at[0]:.9g}, {at[1]:.9g}, 0"]; ids = [int(d) for d in q.n if int(d) in num]; way = [(a, 1), (a, 2), (b, 3 if q.stiff and not q.axi else 1)]
            if q.stiff and q.axi: o += [l for d in ids for l in ("*EQUATION", "2", f"{num[d]}, 2, 1, {a}, 2, -1")] + ["*BOUNDARY"] + [f"{num[d]}, 1, 1, 0" for d in ids if co[d][0] > 1e-9]
            elif q.stiff: o += [f"*NSET, NSET=T{i}"] + [f"{num[d]}," for d in ids] + [f"*RIGID BODY, NSET=T{i}, REF NODE={a}, ROT NODE={b}"]
            else:
                for j in range(3):
                    if q.on[j] or q.k[j]: w = np.zeros(self.n); w[q.d] = q.J0[j] * (MM if j == 2 else 1); rows.append(np.r_[nodal(w[:h]), nodal(w[h:])]); ends.append(way[j])
            used = [way[j] for j in range(3) if (not q.axi or j == 1) and (q.stiff or q.on[j] or q.k[j])]; o += ["*BOUNDARY"] * bool(q.k.any()) + [f"{m}, {k}, {k}, 0" for m in (a, b) for k in (1, 2, 3) if q.k.any() and (m, k) not in used]      # a spring wakes up every direction of its node
            for j in range(3):
                self.ways[i, j] = f"{way[j][0]}, {way[j][1]}"
                if q.on[j]: o += ["*BOUNDARY", f"{way[j][0]}, {way[j][1]}, {way[j][1]}, {f(g[3 + j] / (MM if j < 2 else 1))}"]
                elif q.k[j]: e = 900000 + 3 * i + j; o += [f"*ELEMENT, TYPE=SPRING1, ELSET=T{i}{'XYR'[j]}", f"{e}, {way[j][0]}", f"*SPRING, ELSET=T{i}{'XYR'[j]}", str(way[j][1]), f"{q.k[j] * (MM if j < 2 else 1 / MM):.12e}"]
                if q.stiff and g[j]: push.append(f"{way[j][0]}, {way[j][1]}, {f(g[j] / (1 if j < 2 else MM))}")
        if rows:      # CalculiX takes one movement out by every equation, so that one may stand in no other, nor be held elsewhere
            m = len(rows); W = np.c_[np.array(rows), -np.eye(m)]; ok = self.free.copy(); ok[[d for q in self.stiff for d in q.d]] = False; ok = np.flatnonzero(ok)
            for i in range(m): c = ok[np.abs(W[i, ok]).argmax()]; W[i] /= W[i, c]; t = np.arange(m) != i; W[t] -= W[t, c][:, None] * W[i]; W[t, c] = 0; rows[i] = c
            for v, c in zip(W, rows): k = [int(z) for z in np.flatnonzero(np.abs(v) > 1e-12 * np.abs(v).max()) if z != c]; t = [f"{num[z % h]}, {z // h + 1}, {f(v[z])}" if z < 2 * h else "{}, {}, ".format(*ends[z - 2 * h]) + f(v[z]) for z in [c, *k]]; o += ["*EQUATION", str(len(t))] + t
        if nl and self.stiff: o.append("** With large movements, CalculiX often finds no balance around a rigid body.")
        return o, push
    def weight(self): return self.put(self.heavy)
    def grips(self, m, r, tgt, vec, now=None):
        """Adds what holds the points to what is left over. With m: also works out what they add to the stiffness."""
        G = np.reshape(self.goals(tgt) if now is None else now, (-1, 9)); true = bool(r.any())
        for q, g in zip(self.refs, G):
            u = q.state(vec); F = g[:3] + g[6:]; q.miss = np.where(q.on, u - g[3:6], 0.0); p = q.lam * q.on - q.k * u; left = r[q.d] + q.J0.T @ F if q.stiff else None      # all but the forces of the point itself
            if q.stiff: q.gap = vec[q.d] - q.lay(u - q.miss)
            if m is None or true: q.rest = left
            if m is not None: q.curve(F + p, q.rest) if self.big else None; q.ws, q.wm = 1.0, 0.0
            r[q.d] -= q.J.T @ p + ((q.J - q.J0).T @ F if q.big else 0)
        return r
    def far(self, vec):
        """Is a held point, or something tied stiffly, not yet where it belongs? Then a step goes there, whatever that does to the energy."""
        least = 1e-7 * float(np.abs(vec).max(initial=0)); return any((np.abs(q.miss) * np.r_[1, 1, q.L] > least)[q.on].any() or q.stiff and np.abs(q.gap).max(initial=0) > least for q in self.refs)
    def shoved(self, v):
        """The same for a movement that supports elsewhere are about to make."""
        for q in self.refs: q.miss = q.miss + q.on * (q.J @ v[q.d]) * (not q.stiff)
        return self.times(v)
    def weigh(self, stiffness, mass):
        for q in self.refs: q.ws, q.wm = stiffness, mass
    def times(self, v, k=1.0, m=0.0):
        """What springs and masses answer to a movement, for the shape they have now."""
        o = np.zeros(self.n)
        for q in self.refs:
            w = k * q.k + m * q.mass
            if w.any(): o[q.d] += q.J.T @ (w * (q.J @ v[q.d]))
        return o
    def lean(self, vec, left):
        """Forces that are there already gain or lose their grip as things turn: found from what is left of the balance without the points."""
        for q, g in zip(self.refs, np.reshape(self.goals(), (-1, 9))): u = q.state(vec); q.curve(g[:3] - q.k * u + q.lam * q.on, left[q.d] + q.J0.T @ g[:3])
    def leans(self, v):
        o = np.zeros(self.n)
        for q in self.refs: o[q.d] += q.leans(v[q.d])
        return o
    def round(self, vec, v):
        """What it takes to lead a mass around a curve at this speed."""
        o = np.zeros(self.n)
        for q in self.refs:
            if q.mass.any() and v[q.d].any(): e = 1e-5 * q.L / float(np.abs(v[q.d]).max()); q.state(vec + e * v); a = q.J @ v[q.d]; q.state(vec - e * v); a = (a - q.J @ v[q.d]) / 2 / e; q.state(vec); o[q.d] += q.J.T @ (q.mass * a)
            else: q.state(vec)
        return o

    # ---- a point that turns further than half a circle: the same shape again, so what counts is how it got there
    def rest(self):
        for q in self.refs: q.last = 0.0
    def keep(self, vec):
        """This shape is a step on the way."""
        t = self.r.clock.now if self.r.clock else 0.0
        while self.log and self.log[-1][0] >= t: self.log.pop()
        for q in self.refs: q.state(vec); q.last = q.th
        self.log.append((t, [q.th for q in self.refs]))
    def moment(self, i, t):
        """The results of one moment come next, in any order."""
        self.i = i; way = np.array([v for _, v in self.log]).reshape(len(self.log), len(self.refs)); seen = self.turns.get(i)
        for k, q in enumerate(self.refs): q.last = seen[q.id] if seen else float(np.interp(t, [a for a, _ in self.log], way[:, k])) if len(way) > 1 else 0.0 if i == 0 else q.last
    def note(self, vec, left, now=None):
        """Where every point is by now and what holds it there. left: what the part still asks for once its own loads are counted."""
        G = np.reshape(self.goals() if now is None else now, (-1, 9)); out = {}
        for q, g in zip(self.refs, G):
            u = q.state(vec); q.last = q.th; self.turns.setdefault(self.i, {})[q.id] = q.th; p = -q.k * u; own = left[q.d] + q.J0.T @ g[:3]; many = np.r_[1, 1, q.L]
            q.lam = np.where(q.on, 0, g[6:])
            if q.on.any():
                if q.stiff: C = q.follow(); q.lam = np.where(q.on, np.array([sum(float(C[w, a] @ own[w]) for a in (0, 1) for w in [q.cols[:, a] == i]) for i in range(3)]) * many - g[:3] - p, g[6:])
                else:      # the same forces again, from what the edge feels
                    f = self.free[q.d]; A = (q.J[q.on] / many[q.on, None])[:, f].T; b = own[f] - (q.J.T @ (g[:3] + p + g[6:]))[f]; z = np.linalg.lstsq(A, b, rcond=None)[0]
                    if np.linalg.norm(A @ z - b) <= 1e-5 * max(np.linalg.norm(own), 1e-30): q.lam[q.on] = z / many[q.on]
            u = np.where(q.on & (np.abs(u - g[3:6]) < 1e-9 * np.r_[1, 1, 1 / q.L] * max(float(np.abs(vec).max(initial=0)), 1e-300)), g[3:6], u)      # held is held, to the last digit
            out[q.id] = dict(move=[float(u[0] / MM), float(u[1] / MM), float(u[2])], held=q.lam.tolist(), spring=p.tolist(), load=[float(f) for f in g[:3]], at=(q.P / MM).tolist(), about=(q.c / MM).tolist(), stiff=q.stiff)
        return out

    # ---- are all parts held?
    def adrift(self, V, free, pen, lab, used):
        """The rigid movements that supports and ties leave free, for all parts together: a tie can hold one part by another."""
        r = self.r; h = self.n // 2; nv = r.mesh.nv; ids = np.unique(lab[used]); X, Y, one = self.shape; P = np.array([p.point for p in r.mesh.vertices]); I = used; o = (P[I].max(0) + P[I].min(0)) / 2; L = max(float(np.ptp(P[I], 0).max()), 1e-9); k = 1 if r.axi else 3; out = []
        body = np.full(h, -1); body[:nv][used] = np.searchsorted(ids, lab[used]); H = H1(r.mesh, order=2, definedon=r.mats(r.solids))
        for e in r.mesh.edges:
            n_ = H.GetDofNrs(e)
            if len(n_) and n_[0] >= 0 and body[e.vertices[0].nr] == body[e.vertices[1].nr]: body[n_[0]] = body[e.vertices[0].nr]
        def modes(d):      # what a rigid movement of each part does to these unknowns
            j, up = d % h, d >= h; M = np.zeros((len(d), len(ids) * k)); b = body[j]; ok = b >= 0; i = np.flatnonzero(ok)
            if k == 1: M[i, b[i]] = np.where(up[i], one[j[i]], 0); return M
            M[i, 3 * b[i]] = np.where(up[i], 0, one[j[i]]); M[i, 3 * b[i] + 1] = np.where(up[i], one[j[i]], 0); M[i, 3 * b[i] + 2] = np.where(up[i], X[j[i]] - o[0] * one[j[i]], -(Y[j[i]] - o[1] * one[j[i]])) / L; return M
        two = lambda j: np.r_[j, j + h]; vs = lambda es: np.array(sorted({v.nr for el in r.mesh.Elements(BND) if el.mat in es for v in el.vertices} & set(used.tolist())), int); rows = [modes(np.array([i + d * h for d in (0, 1) for i in used if not free[d * h + i]], int))]
        for _, p, d, n_, s_, K, _ in r.held:
            if d < 2 and K: rows.append(s_[None] @ modes(np.asarray(n_)))
        if r.edges_of("spring"): rows.append(modes(two(vs(set(r.edges_of("spring"))))))
        for e in pen:
            j = vs({e}); M = modes(two(j))
            for i, v_ in enumerate(j): nn = r.across(e, P[v_]); rows.append((nn[0] * M[i] + nn[1] * M[i + len(j)])[None])
        extra = len(self.stiff); R = np.vstack(rows); R = np.c_[R, np.zeros((len(R), 3 * extra))]; more = []
        for q in self.refs:
            M = modes(q.d); held = [i for i in range(3) if q.k[i] or q.on[i]]
            if q.stiff:
                i = self.stiff.index(q); T = np.zeros((len(q.d), 3 * extra)); C = q.follow(); row = np.arange(len(q.d))
                for a in (0, 1): w = q.cols[:, a] >= 0; T[row[w], 3 * i + q.cols[w, a]] = C[w, a]
                z = np.zeros((3, M.shape[1] + 3 * extra)); z[:, M.shape[1] + 3 * i:M.shape[1] + 3 * i + 3] = np.eye(3); more += [np.c_[M, -T], z[held], z[~q.use]]
            elif held: more.append(np.c_[(q.J0 @ M) * np.r_[1, 1, q.L][:, None], np.zeros((3, 3 * extra))][held])
        R = np.vstack([R, *more]); R = np.vstack([R, np.zeros((R.shape[1], R.shape[1]))]); _, s, Vt = np.linalg.svd(R, full_matrices=False); null = Vt[s < 1e-7 * max(s.max(), 1)]
        for b, c in enumerate(ids):
            z = np.abs(null[:, b * k:b * k + k]).max(0) if len(null) else np.zeros(k); J = used[lab[used] == c]
            if z.max(initial=0) > 1e-4: at = P[J].mean(0) / MM; loose = [a for a, w in zip(["slide along the axis"] if k == 1 else ["slide sideways", "slide up and down", "spin"], z) if w > .3 * z.max()]; out.append((J, EngineError("unsupported", f"{'One of the solid parts' if len(ids) > 1 or r.on['flow'] else 'The part'} is free to {' and '.join(loose)}. Add a fixed or roller support, or hold a reference point.", at=[float(at[0]), float(at[1])])))
        return out


class Fold:
    """The equations with the tied unknowns taken out. K on all unknowns turns into T' K T, where T says how they follow the points; what springs
    and masses do to the average movement of a spread tie is added as a small full block."""
    def __init__(self, ties, S): self.t, self.S, self.N, self.nv, self.geo = ties, S, None, None, 1.0
    def lay(self, N):
        S, t = self.S, self.t; self.N = N; self.pins = [(q, j) for q in t.refs if not q.stiff for j in range(3) if q.on[j]]; self.p0 = N + 3 * len(t.stiff); self.m = self.p0 + len(self.pins); sl = self.sl = np.full(self.m, -1, np.intp); self.sd = np.concatenate([q.d for q in t.stiff] or [np.zeros(0, np.intp)]).astype(np.intp); sl[self.sd] = np.arange(len(self.sd))
        self.cols = np.concatenate([np.where(q.cols >= 0, q.cols + N + 3 * i, -1) for i, q in enumerate(t.stiff)] or [np.zeros((0, 2))]).astype(np.intp); own = np.array([N + 3 * i + k for i, q in enumerate(t.stiff) for k in range(3) if q.use[k] and not q.on[k]] + list(range(self.p0, self.m)), np.intp); idx = np.asarray(S.idx); self.stay = np.flatnonzero(sl[idx] < 0)
        S.at = np.r_[idx[self.stay], own].astype(np.intp); where = [np.tile(q.c, (3, 1)) for q in t.stiff] + [q.c[None] for q, _ in self.pins]; S.xy_ = np.vstack([S.xy[:N], *where]) if where else S.xy[:N]; late = np.zeros(len(idx), bool); late[S.last_ones] = True; S.late_ = np.r_[late[self.stay], own >= self.p0]
        self.act = np.zeros(self.m, bool); self.act[idx] = True; self.act[own] = True
    def build(self, c, r):
        N, m, t = self.N, self.m, self.t; self.nv = len(c); row = [np.repeat(np.arange(N, dtype=np.intp), np.diff(np.asarray(r).astype(np.intp)))]; col = [np.asarray(c).astype(np.intp)]; self.spread = [q for q in t.refs if not q.stiff and q.alive()]
        for q in self.spread: k = len(q.d); row.append(np.repeat(q.d, k)); col.append(np.tile(q.d, k))
        for i, (q, _) in enumerate(self.pins): z = np.full(len(q.d), self.p0 + i); row += [z, q.d]; col += [q.d, z]
        u = np.arange(N, m); row, col = np.concatenate([*row, u]), np.concatenate([*col, u]); self.row, self.col_ = row, col; R, C, none = self.sl[row], self.sl[col], 2 * len(self.sd); go = self.act[row] & self.act[col]; parts = []
        for a in (None, 0, 1):
            for b in (None, 0, 1):
                k = np.flatnonzero(go & ((R < 0) if a is None else (R >= 0)) & ((C < 0) if b is None else (C >= 0))); I = row[k] if a is None else self.cols[R[k], a]; J = col[k] if b is None else self.cols[C[k], b]; ok = (I >= 0) & (J >= 0)
                parts.append((k[ok], I[ok], J[ok], (np.full(len(k), none) if a is None else 2 * R[k] + a)[ok], (np.full(len(k), none) if b is None else 2 * C[k] + b)[ok]))
        self.src, I, J, self.fa, self.fb = (np.concatenate(q) for q in zip(*parts)); key, to = np.unique(I.astype(np.int64) * m + J, return_inverse=True); self.to = to.reshape(-1); self.nnz = len(key); self.c = (key % m).astype(np.int32); self.r = np.searchsorted(key, np.arange(m + 1, dtype=np.int64) * m).astype(np.intp)
    def into(self, mat, rhs, step):
        v, c, r = mat.CSR(); v = np.asarray(v); t = self.t
        if self.N != len(r) - 1: self.lay(len(r) - 1); self.nv = None
        if self.S.pos is None or self.nv != len(v): self.build(c, r)
        self.co = np.r_[np.concatenate([q.follow().ravel() for q in t.stiff] or [np.zeros(0)]), 1.0]; e = np.concatenate([v, *(q.block(self.geo).ravel() for q in self.spread), *(-q.J[j] for q, j in self.pins for _ in (0, 1)), *(q.own(self.geo) for q in t.stiff), np.zeros(len(self.pins))]); self.e = e; self.v = np.bincount(self.to, e[self.src] * self.co[self.fa] * self.co[self.fb], self.nnz); self.height = self.m; return self, self.next(rhs, step)
    def next(self, rhs, step):
        """The right-hand side. On the way to a balance, with what is tied or held going to its place."""
        self.gap = None
        if not step: return self.force(rhs)
        g = np.zeros(self.m); rhs = rhs.copy()
        for q in self.t.refs:
            if q.stiff: g[q.d] = q.gap
            elif q.on.any(): rhs[q.d] += q.J.T @ (q.hard * q.miss)
        if g.any(): self.gap = g[:self.N]; rhs -= np.bincount(self.row, self.e * g[self.col_], self.m)[:self.N]
        b = self.force(rhs); b[self.p0:] = [-q.miss[j] for q, j in self.pins]
        if self.gap is not None: b[self.p0:] += [float(q.J[j] @ self.gap[q.d]) for q, j in self.pins]
        return b
    def CSR(self): return self.v, self.c, self.r
    def force(self, rhs):
        if self.N is None or len(rhs) != self.N: self.lay(len(rhs)); self.nv = None
        if not hasattr(self, "co"): self.co = np.r_[np.concatenate([q.follow().ravel() for q in self.t.stiff] or [np.zeros(0)]), 1.0]
        b = np.r_[rhs, np.zeros(self.m - self.N)]
        for a in (0, 1): k = self.cols[:, a] >= 0; np.add.at(b, self.cols[k, a], self.co[:-1].reshape(-1, 2)[k, a] * rhs[self.sd[k]])
        return b
    def felt(self, rhs): return np.r_[self.force(rhs)[self.S.at], *(q.hard * q.miss for q, _ in self.pins), *(q.hard[0] * q.gap for q in self.t.stiff if q.on.any() or q.big)]
    def wide(self, x):
        d = np.zeros(self.m); d[self.S.at] = x; o = np.zeros(len(self.sd))
        for a in (0, 1): k = self.cols[:, a] >= 0; o[k] += self.co[:-1].reshape(-1, 2)[k, a] * d[self.cols[k, a]]
        d[self.sd] = o; return d[:self.N]
    def out(self, x, whole=False):
        d = self.wide(x)
        if whole:
            if self.gap is not None: d = d + self.gap
            for (q, j), v in zip(self.pins, x[len(x) - len(self.pins):]): q.lam[j] -= v
        return d[self.S.idx]
    def still(self, x): e = np.zeros(self.N); e[self.S.idx] = self.S.still(self.out(x)); b = np.r_[e, np.zeros(self.m - self.N)]; [np.add.at(b, self.cols[k, a], np.abs(self.co[:-1].reshape(-1, 2)[k, a]) * e[self.sd[k]]) for a in (0, 1) for k in [self.cols[:, a] >= 0]]; return b[self.S.at]
    def also(self): o = np.zeros(self.nnz, bool); e = np.zeros(len(self.row), bool); e[:self.nv] = self.S.also; o[self.to[e[self.src]]] = True; return o
