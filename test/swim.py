"""Flow and parts that move each other over time: against exact answers, published numbers, and the steady solver.
python test/swim.py [piston|...]"""
import sys, os, math, time; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, fast, engine
from cases import mat, job, poly, arc, P
bad = 0; TESTS = {}
def test(f): TESTS[f.__name__] = f; return f
def say(name, got, want, tol, size=0.0):
    global bad; off = abs(got - want) / max(abs(want), size, 1e-300); ok = off <= tol; bad += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got:.6g}, expected {want:.6g} ({100 * (got - want) / max(abs(want), size, 1e-300):+.3f}%)", flush=True)
def holds(name, ok, more=""):
    global bad; bad += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {name} {more}", flush=True)
def go(j, log=False):
    t0 = time.time(); o = engine.solve(j, (lambda *a: print(f"    {time.time() - t0:.1f}", *a, flush=True)) if log else lambda *a: None); M = o["meta"]; o["t"] = np.array(M["clock"]["times"]); o["s"] = {k: np.array([np.nan if q is None else q for q in s["v"]], float) for k, s in M["series"].items()}
    for k, s in M["series"].items():
        if "error" in s: print("  ", k, s["error"])
    print("   ", "; ".join(f"{k} {q['steps']} steps ({q['rejected']} redone), {q['matrices']} matrices" for k, q in M["clock"]["runs"].items()), f"{M['seconds']:.1f} s, {M['steps'] if 'steps' in M else o['run'].steps} solves", {k: round(v, 1) for k, v in M["time"].items() if v > .5}); return o
def flat(**k): return {**dict(flow=True, structure=True, follow=True), **k}
def clock(end, frames=60, **k): return {**dict(end=end, frames=frames, inertia=True, start={}), **k}
def rk(f, y, t, n=40000):      # one equation, very finely
    out = [np.array(y, float)]; T = np.linspace(0, t[-1], n + 1); h = T[1]; y = out[0]; Y = [y]
    for a in T[:-1]: k1 = f(a, y); k2 = f(a + h / 2, y + h / 2 * k1); k3 = f(a + h / 2, y + h / 2 * k2); k4 = f(a + h, y + h * k3); y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); Y.append(y)
    return np.array([np.interp(t, T, c) for c in np.array(Y).T])
def off(o, k, want): return float(np.abs(o["s"][k] - want).max() / np.abs(want).max())


@test
def piston():
    """A heavy piston on a spring, pushed all at once, drives a plug of water out of a pipe with slippery walls. All of the water moves as the piston does, and there is less of it the further the piston goes:
    (rho_s b + rho (L - d)) d'' + k d = p. The water weighs five times what the piston does."""
    b, L, H, rs, rf = 5.0, 50.0, 10.0, 2000.0, 1000.0; m0 = rs * b * 1e-3; k = 60 * (2 * math.pi * 20) ** 2; p = k * .008
    s = [("back", [[0, H], [0, 0]], 1, 0), ("b0", [[0, 0], [b, 0]], 1, 0), ("face", [[b, 0], [b, H]], 1, 2), ("t0", [[b, H], [0, H]], 1, 0), ("b1", [[b, 0], [b + L, 0]], 2, 0), ("out", [[b + L, 0], [b + L, H]], 2, 0), ("t1", [[b + L, H], [b, H]], 2, 0)]
    f = lambda t, y: np.array([y[1], (p - k * y[0]) / (m0 + rf * (L * 1e-3 - y[0]))])
    for big in (False, True):
        o = go(job(s, [("s", mat(E=2e11, nu=0.0, rho=rs)), ("f", mat("fluid", rho=rf, mu=1e-3))], [dict(kind="spring", edges=["back"], k=k), dict(kind="traction", edges=["back"], tx=p, ty=0), dict(kind="slip", edges=["b1", "t1"]), dict(kind="outlet", edges=["out"], p=0)],
            [P("d", "point", "ux", x=b, y=H / 2), P("p", "point", "p", x=b + 1, y=H / 2), P("Q", "edge", "flowrate", agg="total", edges=["out"])], "strain", 1000.0, 5, flat(largeDeflection=big), time=clock(.12)), "log" in sys.argv)
        y = rk(f, [0, 0], o["t"]); print("   furthest", y[0].max(), "of", L * 1e-3); e = off(o, "d", y[0]); holds(f"piston follows its equation{', large movement' if big else ''}", e < 3e-3, f"(off by {100 * e:.3f}% of the furthest at most)"); e = off(o, "Q", y[1] * H * 1e-3); holds("water leaves as fast as the piston comes", e < 5e-3, f"({100 * e:.3f}%)")
        a = f(0, y); q = a[1] * rf * (L * 1e-3 - y[0] - 1e-3 * 1 + 0 * y[0]); print("   pressure 1 mm in front (as drawn)", o["s"]["p"][::12], q[::12])


def ring(z, g):
    """How the fluid between a round rod that moves sideways as exp(s t) and a still shell around it pushes back: F = -rho pi a^2 H s^2 x. z = s a^2 / nu, g = shell / rod.
    Stream function (A r + B / r + C I1(k r) + D K1(k r)) sin(theta) with k^2 = z; at the rod it is that of the movement, at the shell nothing moves; pressure and shear together leave H = 2 B - 1."""
    from scipy.special import iv, kv; k = np.sqrt(complex(z)); I, K = (lambda r: iv(1, k * r) / iv(1, k * g)), (lambda r: kv(1, k * r) / kv(1, k)); dI = lambda r: k * iv(0, k * r) / iv(1, k * g) - I(r) / r; dK = lambda r: -k * kv(0, k * r) / kv(1, k) - K(r) / r
    return 2 * np.linalg.solve(np.array([[1, 1, I(1), K(1)], [1, -1, dI(1), dK(1)], [g, 1 / g, I(g), K(g)], [1, -1 / g ** 2, dI(g), dK(g)]]), np.array([1, 1, 0, 0], complex))[1] - 1


@test
def rod():
    """A round rod on a spring in a ring of oil, pushed aside all at once. The oil's drag and the weight it adds are known exactly for small movements (Chen, Wambsganss and Jendrzejczyk 1976), and with them how fast the rod swings and how soon it stops."""
    from scipy.optimize import least_squares, root
    a, c, R, rs, rf = 10.0, 5.0, 16.0, 2000.0, 900.0; M = rs * math.pi * (a * a - c * c) * 1e-6; K = M * (2 * math.pi * 30) ** 2; F = K * 2e-6
    for mu, f in ((.01, .5), (.1, 1.0)):      # the thinner the oil, the thinner the layer that is sheared
        w = math.sqrt(K / M); left = lambda v: (lambda s: (lambda z: [z.real, z.imag])(((M + rf * math.pi * a * a * 1e-6 * ring(s * a * a * 1e-6 * rf / mu, R / a)) * s * s + K) / K))(complex(*v) * w)
        q = root(left, [-.1, .6]); assert q.success; s = complex(*q.x) * w
        per = 2 * math.pi / s.imag; end = 5 * per
        segs = [("hole", q, 0, 1, 2) for q in arc((0, 0), c, 0, 2 * math.pi)] + [("rod", q, 1, 2, f) for q in arc((0, 0), a, 0, 2 * math.pi)] + [("shell", q, 2, 0, 1.6 * f) for q in arc((0, 0), R, 0, 2 * math.pi)]
        o = go(job(segs, [("s", mat(E=1e9, nu=.3, rho=rs)), ("f", mat("fluid", rho=rf, mu=mu))], [dict(kind="spring", edges=["hole"], k=K / (2 * math.pi * c * 1e-3)), dict(kind="force", edges=["hole"], Fx=F, Fy=0)], [P("d", "point", "ux", x=c, y=0)], "strain", 1000.0, 2, flat(), time=clock(end, 100)), "log" in sys.argv)
        t, d = o["t"], o["s"]["d"]; use = t > .6 * per; f = lambda v: (v[0] * np.exp(v[1] * t) * np.cos(v[2] * t + v[3]) + v[4])[use] * 1e6 - d[use] * 1e6; v = least_squares(f, [-F / K, s.real, s.imag, 0, F / K], x_scale=[F / K, abs(s.imag), abs(s.imag), 1, F / K]).x
        z = -s.real / abs(s); print(f"   oil of {mu} Pa s: {math.sqrt(K / M) / 2 / math.pi:.1f} Hz in air, damping {z:.3f}"); say("how often it swings, Hz", v[2] / 2 / math.pi, s.imag / 2 / math.pi, .005); say("how fast that dies out, 1/s", -v[1], -s.real, .01)


def rest(j): o = engine.solve({k: v for k, v in j.items() if k != "time"}); return {p["id"]: p.get("value", p.get("error")) for p in o["meta"]["probes"]}


@test
def settles():
    """A rubber flap in a stream that starts from rest swings, calms down and ends where the steady solver puts it. Started there, it stays there."""
    import streams; engine.Run.set_gd = lambda self, firm=1.0: [self.gd[g[0]].Set(firm) for g in self.streams] if self.on["flow"] else None      # the same help for both, or they differ by what the mesh is off
    for big in (True, False):
        s, j = streams.flap(physics=dict(largeDeflection=big)); d = rest(j); o = go({**j, "time": clock(6, 40, damping=.3)}, "log" in sys.argv); print("   large movements" if big else "   small movements")
        for k in ("ux", "uy", "Fx", "p"): say(f"  {k} at the end", o["s"][k][-1], d[k], 1e-3)
        q = go({**j, "time": clock(1, 10, start=dict(flow=True, structure=True))})
        for k in ("ux", "uy", "Fx", "p"): v = q["s"][k]; e = float(np.abs(v[1:] - d[k]).max() / abs(d[k])); holds(f"  {k} from there stays", e < 1e-4, f"(off by {100 * e:.3f}%)")


@test
def light():
    """Parts without a mass of their own follow a stream that slowly comes up: at every moment as the steady solver has it."""
    import streams; s, j = streams.flap(); T = 40.0; up = lambda t: ["*", .1, ["*", .5, ["-", 1.0, ["call", "cos", ["*", math.pi / T, t]]]]]; B = lambda t: [{**b, **({"U": up(t)} if b["kind"] == "inlet" else {})} for b in j["bcs"]]
    o = go({**j, "bcs": B(["var", "t"]), "time": clock(T, 20, inertia=False)}, "log" in sys.argv)
    for i in (8, 13, 20):
        k = int(np.argmin(np.abs(o["t"] - T * i / 20))); d = rest({**j, "bcs": B(float(o["t"][k]))})
        for q in ("ux", "Fx", "p"): say(f"  {q} after {o['t'][k]:.0f} s", o["s"][q][k], d[q], .012)


@test
def sudden():
    """Parts without mass in a stream that is there all at once: from standing still, and from a flow that has settled round the shape as drawn. Both end where the steady solver has them."""
    import streams; engine.Run.set_gd = lambda self, firm=1.0: [self.gd[g[0]].Set(firm) for g in self.streams] if self.on["flow"] else None
    s, j = streams.flap(); d = rest(j)
    for how, start in (("from still", {}), ("from a settled flow", dict(flow=True))):
        o = go({**j, "time": clock(4, 20, inertia=False, damping=.02, start=start)}, "log" in sys.argv); print("  ", how)
        for k in ("ux", "uy", "Fx", "p"): say(f"  {k} at the end", o["s"][k][-1], d[k], 1e-3)


@test
def calms():
    """Where flow and parts come to rest is found in two ways: by a search, and by letting them calm down, for when the search gets nowhere. Both have to end at the same place, and what starts there stays there."""
    import streams, swim; engine.Run.set_gd = lambda self, firm=1.0: [self.gd[g[0]].Set(firm) for g in self.streams] if self.on["flow"] else None; inner = engine.Run.solve_structure; seen = []; calm = swim.Together.calm
    def lost(self):
        if not self.job.get("time"): raise engine.EngineError("washed", "as if there were no way")
        return inner(self)
    def noted(self, start): seen.append(1); return calm(self, start)
    for phys, more in ((dict(), {}), (dict(heat=True), dict(fluid=dict(k=.6, cp=10.0), solid=dict(k=20.0, cp=100.0, rho=1000.0, alpha=1e-3), bcs=[dict(kind="temperature", edges=["fb"], T=60.0)], probes=[P("T", "point", "T", x=30.0, y=12.0)], h=3, Tref=20.0))):
        s, j = streams.flap(physics=phys, **more); d = rest(j); engine.Run.solve_structure, swim.Together.calm = lost, noted; seen.clear()
        try: o = go({**j, "time": clock(1, 10, start=dict(flow=True, structure=True, heat="heat" in phys))}, "log" in sys.argv)
        finally: engine.Run.solve_structure, swim.Together.calm = inner, calm
        holds("the second way was taken", len(seen) == 1)
        for k in ("ux", "uy", "Fx", "p", *(("T",) if phys else ())): v = o["s"][k]; say(f"  {k} at the start", v[1], d[k], 1e-3); say(f"  {k} at the end", v[-1], d[k], 1e-3)


@test
def sealed():
    """A sealed can of liquid with two pistons, one twice as wide. What one pushes in comes out at the other, half as far, and both feel the same pressure."""
    w, a, b, L = 5.0, 10.0, 20.0, 30.0; k = 1e7; X = [0, w, w + L, 2 * w + L]; go_in = ["*", 2.0, ["*", .5, ["-", 1.0, ["call", "cos", ["*", math.pi / .1, ["call", "min", ["var", "t"], .1]]]]]]
    s = [("lb", [[0, a], [0, 0]], 1, 0), ("l0", [[0, 0], [w, 0]], 1, 0), ("lf", [[w, 0], [w, a]], 1, 2), ("l1", [[w, a], [0, a]], 1, 0), ("f0", [[w, 0], [w + L, 0]], 2, 0), ("rf", [[w + L, 0], [w + L, b]], 2, 3), ("f1", [[w + L, b], [w + L / 2, b]], 2, 0), ("f2", [[w + L / 2, b], [w + L / 2, a]], 2, 0), ("f3", [[w + L / 2, a], [w, a]], 2, 0), ("r0", [[w + L, 0], [2 * w + L, 0]], 3, 0), ("rb", [[2 * w + L, 0], [2 * w + L, b]], 3, 0), ("r1", [[2 * w + L, b], [w + L, b]], 3, 0)]
    m = mat(E=1e9, nu=0.0, rho=2000.0); o = go(job(s, [("l", m), ("f", mat("fluid", rho=1000.0, mu=.5)), ("r", m)], [dict(kind="displacement", edges=["lb"], ux=go_in, uy=0.0), dict(kind="spring", edges=["rb"], k=k), dict(kind="slip", edges=["f0", "f3", "f1"])],
        [P("a", "edge", "ux", agg="avg", edges=["lf"]), P("b", "edge", "ux", agg="avg", edges=["rf"]), P("p", "edge", "p", agg="avg", edges=["rf"]), P("q", "edge", "p", agg="avg", edges=["lf"]), P("R", "edge", "Rx", agg="total", edges=["lb"])], "strain", 1000.0, 2.5, flat(largeDeflection=True), time=clock(.4, 40, damping=.2)), "log" in sys.argv)
    A, B_ = o["s"]["a"], o["s"]["b"]; e = float(np.abs(A * a - B_ * b).max() / abs(A * a).max()); holds("no liquid gets lost at any moment", e < 1e-4, f"({100 * e:.4f}%)"); say("the wide piston at the end, mm", B_[-1] * 1e3, 1.0, 1e-3); say("pressure at the end, Pa", o["s"]["p"][-1], k * 1e-3, 5e-3); say("push needed at the narrow one, N", o["s"]["R"][-1], k * 1e-3 * a * 1e-3, 5e-3)


@test
def stirred():
    """A warm paddle stirs an insulated box of liquid. All the heat that goes in has to be there, wherever the liquid has carried it, and without a heater nothing gets warmer."""
    from ngsolve import Integrate, dx
    s = poly([[0, 0], [60, 0], [60, 30], [0, 30]], ["b0", "b1", "b2", "b3"], 1, 0) + [(n, q[::-1], 1, 2, 1.0) for n, q in zip(("p0", "p1", "p2", "p3"), ([[28, 9], [32, 9]], [[32, 9], [32, 21]], [[32, 21], [28, 21]], [[28, 21], [28, 9]]))]; put = lambda a, w: ["*", a, ["call", "sin", ["*", w, ["var", "t"]]]]
    for P_ in ((0.0, 50.0) if "all" not in os.environ.get("ONE", "") else (50.0,)):
        o = go(job(s, [("f", mat("fluid", rho=1000.0, mu=.05, k=.5, cp=100.0, beta=0.0)), ("s", mat(E=1e9, nu=.3, rho=3000.0, k=10.0, cp=200.0, alpha=0.0))], [dict(kind="displacement", edges=["p0", "p1", "p2", "p3"], ux=put(12.0, 2 * math.pi), uy=put(2.0, 4 * math.pi))], [P("T", "region", "T", agg="max", regions=["s"])], "strain", 1000.0, 2.5, flat(heat=True, largeDeflection=True), Tref=20.0, sources=[dict(region="s", P=P_)] if P_ else [], time=clock(.5, 10)), "log" in sys.argv)
        r = o["run"]; T = r.G["T"]; end = P_ * .5
        if not P_: e = float(np.abs(T.vec.FV().NumPy()[:r.mesh.nv] - 20).max()); holds("nothing gets warmer by itself", e < .05, f"({e:.1e} degrees, from shearing)"); continue
        r.solid_.place(len(o["t"]) - 1)
        with r.shape: got = Integrate(1000.0 * 100.0 * (T - 20) * r.w * dx(definedon=r.mats(["f"])), r.mesh) + Integrate(3000.0 * 200.0 * r.shape.whole() * (T - 20) * r.w * dx(definedon=r.mats(["s"])), r.mesh)
        say("heat in the box, J", got, end, 5e-3); b = [q["heat"] for q in o["meta"]["clock"]["balances"]][1:]; e = max(abs(q["stored"] - q["generated"]) for q in b) / P_; holds("and the balance is even at every moment", e < 3e-3, f"(off by {100 * e:.3f}%)")


@test
def tied():
    """A flap whose root is held by a reference point: the same as holding the root itself. And a rod in oil on a spring at a point moves like one with the spring all round its hole."""
    import streams; s, j = streams.flap(); T = clock(1.0, 20, damping=.05); a = go({**j, "time": T}); b = go({**j, "bcs": [q for q in j["bcs"] if q["kind"] != "fixed"], "refs": [dict(id="A", kind="stiff", at=[30.75, -4.0], edges=["fb"], hold=dict(x=0, y=0, turn=0))], "time": T}, "log" in sys.argv)
    for k in ("ux", "Fx"): holds(f"  {k} at every moment", off(b, k, a["s"][k]) < 2e-3, f"(off by {100 * off(b, k, a['s'][k]):.3f}% of the most)")


@test
def pulled():
    """A stream and a voltage push and pull a flap at the same time, and it ends where the steady solver has it."""
    import streams; engine.Run.set_gd = lambda self, firm=1.0: [self.gd[g[0]].Set(firm) for g in self.streams] if self.on["flow"] else None
    s, j = streams.flap(physics=dict(static=True), fluid=dict(epsr=2.2), solid=dict(sigma=1e6), electrostatics=dict(electrodes=[dict(id="flap", regions=["s"], U=0.0), dict(id="wall", edges=["wt"], U=40000.0)]), probes=[P("eF", "region", "eFy", agg="total", regions=["s"])], h=3)
    d = rest(j); o = go({**j, "time": clock(4, 16, damping=.3)}, "log" in sys.argv)
    for k in ("ux", "uy", "Fx", "p", "eF"): say(f"  {k} at the end", o["s"][k][-1], d[k], 3e-3)


@test
def adrift():
    """The same rod with nothing to hold it, pushed on by a steady force. How far it gets follows from the exact push of the oil, turned back into time by Talbot's method."""
    a, R, rs, rf, mu = 10.0, 16.0, 2000.0, 900.0, .05; M = rs * math.pi * a * a * 1e-6; F = 1e-3; end = .4
    segs = [("rod", q, 1, 2, .7) for q in arc((0, 0), a, 0, 2 * math.pi)] + [("shell", q, 2, 0, 1.2) for q in arc((0, 0), R, 0, 2 * math.pi)]; H = lambda s: rf * math.pi * a * a * 1e-6 * ring(s * a * a * 1e-6 * rf / mu, R / a)
    def back(f, t, N=24): th = (np.arange(N) + .5) * 2 * math.pi / N - math.pi; s = N / t * (.5017 * th / np.tan(.6407 * th) - .6122 + .2645j * th); d = N / t * (.5017 / np.tan(.6407 * th) - .5017 * .6407 * th / np.sin(.6407 * th) ** 2 + .2645j); return float((np.sum(np.exp(s * t) * np.array([f(q) for q in s]) * d) / (1j * N)).real)
    o = go(job(segs, [("s", mat(E=1e9, nu=.3, rho=rs)), ("f", mat("fluid", rho=rf, mu=mu))], [dict(kind="force", regions=["s"], edges=["rod"], Fx=F, Fy=0)], [P("d", "point", "ux", x=0, y=0)], "strain", 1000.0, 2, flat(), time=clock(end, 40)), "log" in sys.argv)
    for i in (10, 20, 40): say(f"how far after {o['t'][i]:.2f} s, um", o["s"]["d"][i] * 1e6, 1e6 * back(lambda s: F / s / ((M + H(s)) * s * s), o["t"][i]), .01)


@test
def squeezed():
    """A plate comes down on a film of oil that has to get out at the sides. It pushes back with mu V w^3 / h^3, more and more as the film gets thinner, and before the film is gone the run ends by itself."""
    w, h, mu, V = 20.0, 2.0, .1, 2e-3; s = [("floor", [[0, 0], [w, 0]], 1, 0), ("right", [[w, 0], [w, h]], 1, 0, .5), ("face", [[w, h], [0, h]], 1, 2), ("left", [[0, h], [0, 0]], 1, 0, .5), ("r2", [[w, h], [w, h + 4]], 2, 0), ("top", [[w, h + 4], [0, h + 4]], 2, 0), ("l2", [[0, h + 4], [0, h]], 2, 0)]
    o = go(job(s, [("f", mat("fluid", rho=900.0, mu=mu)), ("s", mat(E=1e10, nu=0.0, rho=1000.0))], [dict(kind="outlet", edges=["left", "right"], p=0.0), dict(kind="displacement", edges=["top"], ux=0.0, uy=["*", -V * 1e3, ["var", "t"]])], [P("F", "edge", "Fy", agg="total", edges=["face"]), P("d", "edge", "uy", agg="avg", edges=["face"])], "strain", 1000.0, 1.0, flat(largeDeflection=True), time=clock(1.0, 50)), "log" in sys.argv)
    for g in (1.5, 1.0, .5):
        i = int(np.argmin(np.abs(h * 1e-3 + o["s"]["d"] - g * 1e-3))); z = h * 1e-3 + o["s"]["d"][i]; say(f"push of a film {z * 1e3:.2f} mm thick, N", o["s"]["F"][i], mu * V * (w * 1e-3) ** 3 / z ** 3, .02 + .6 * z / (w * 1e-3))
    F = o["meta"]["follow"]; holds("the run ends before the film is gone", bool(F.get("shut")) and .85 < F["shut"]["t"] < 1.0, str(F.get("shut")))


@test
def swells():
    """A flap that gets hot at its root swells and leans in a stream. In the end it stands where the steady solver has it, as warm, and the heat balance is even."""
    import streams; engine.Run.set_gd = lambda self, firm=1.0: [self.gd[g[0]].Set(firm) for g in self.streams] if self.on["flow"] else None
    s, j = streams.flap(physics=dict(heat=True), fluid=dict(k=.6, cp=10.0), solid=dict(k=20.0, cp=100.0, rho=1000.0, alpha=1e-3), bcs=[dict(kind="temperature", edges=["fb"], T=120.0)], probes=[P("T", "point", "T", x=30.0, y=12.0), P("Q", "edge", "heat", agg="total", edges=["fb"])], h=3, Tref=20.0); d = rest(j)
    o = go({**j, "time": clock(20, 20, damping=.3)}, "log" in sys.argv); print("   without heat the tip would move", rest({**j, "bcs": j["bcs"][:-1]})["uy"], "up")
    for k in ("ux", "uy", "Fx", "p", "T", "Q"): say(f"  {k} at the end", o["s"][k][-1], d[k], 4e-3)


@test
def flutter():
    """Turek and Hron's third case of a flag behind a round post, which flutters. On this coarse mesh, but fine round the post, the swing is expected within a tenth; with four times the triangles it comes out as published (34.4 mm)."""
    H, L, r, f = 410, 2500, 50, 1.6; w = math.asin(.2); x0 = 200 + r * math.cos(w); wet = ["post", "fb", "tip", "ft"]
    s = [("bot", [[0, 0], [L, 0]], 1, 0), ("out", [[L, 0], [L, H]], 1, 0), ("top", [[L, H], [0, H]], 1, 0), ("in", [[0, H], [0, 0]], 1, 0)] + [("post", q, 0, 1, 7.2) for q in arc((200, 200), r, w, 2 * math.pi - w)] + [("root", q, 0, 2, 7.2) for q in arc((200, 200), r, -w, w)] + [("fb", [[x0, 190], [600, 190]], 2, 1, 16), ("tip", [[600, 190], [600, 210]], 2, 1, 9.6), ("ft", [[600, 210], [x0, 210]], 2, 1, 16)]
    j = job(s, [("f", mat("fluid", rho=1000.0, mu=1.0)), ("flag", mat(E=5.6e6, nu=.4, rho=1000.0))], [dict(kind="inlet", edges=["in"], U=2.0, profile="developed"), dict(kind="outlet", edges=["out"], p=0.0), dict(kind="fixed", edges=["root"]), dict(kind="force", edges=["tip"], Fx=0, Fy=["table", ["var", "t"], [[0, 0], [.05, 20.0], [.1, 0]]])],
        [P("Fx", "edge", "Fx", agg="total", edges=wet), P("Fy", "edge", "Fy", agg="total", edges=wet), P("ux", "point", "ux", x=600, y=200), P("uy", "point", "uy", x=600, y=200)], "strain", 1000.0, 40 * f, flat(largeDeflection=True), time=clock(2.0, 200, tol=3e-3, stops=[.05, .1], start=dict(flow=True, structure=True)))
    o = go(j, "log" in sys.argv); t = o["t"]; q = t > 1.25; y = o["s"]["uy"][q]; up = t[q][1:][(y[1:] > y.mean()) & (y[:-1] <= y.mean())]; half = lambda k: float(np.ptp(o["s"][k][q])) / 2; mid = lambda k: float(o["s"][k][q].max() + o["s"][k][q].min()) / 2
    say("swings per second", (len(up) - 1) / (up[-1] - up[0]), 5.3, .05); say("tip swings by, mm", half("uy") * 1e3, 34.38, .1); say("tip is drawn in by, mm", mid("ux") * 1e3, -2.69, .2); say("drag, N", mid("Fx"), 457.3, .05); say("lift swings by, N", half("Fy"), 149.78, .2)


if __name__ == "__main__":
    pick = [a for a in sys.argv[1:] if a in TESTS] or list(TESTS)
    for k in pick: print(k, "-", TESTS[k].__doc__.split("\n")[0] if TESTS[k].__doc__ else ""); TESTS[k]()
    print("all fine" if not bad else f"{bad} FAILED"); sys.exit(bool(bad))
