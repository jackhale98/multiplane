"""Plates that bend out of the page, against textbook answers. python test/bending.py [group ...]"""
import sys, math, time, os, subprocess
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"), os.path.dirname(os.path.abspath(__file__))]
try: import fast  # noqa: F401  the app's own solver, where it has been built for this machine
except Exception: pass
import numpy as np, engine; from cases import mat, arc, poly, P
bad = 0
def job(segs, doms, bcs, probes, t=1.0, h=10, physics=None, **k):
    j = dict(mode="plate", thickness=t, segs=[dict(id=s[0], pts=s[1], left=s[2], right=s[3], h=s[4] if len(s) > 4 else None) for s in segs], domains=[dict(id=d[0], mat=d[1], **(d[2] if len(d) > 2 else {})) for d in doms], physics={'structure': True, **(physics or {})}, probes=probes, mesh=dict(h=h), bcs=[dict(id=f"b{i}", edges=[], **b) if "edges" not in b else dict(id=f"b{i}", **b) for i, b in enumerate(bcs)]); j.update(k); return j
def solve(j): return engine.solve(j)
def val(o): return {p["id"]: p.get("value", p.get("error")) for p in o["meta"]["probes"]}
def check(name, got, want, tol):
    global bad; ok = isinstance(got, (int, float)) and abs(got - want) <= tol * abs(want) + (1e-12 if want else tol); bad += not ok; print(f"  {'ok ' if ok else 'BAD'} {name:<58} {got if isinstance(got, str) else format(got, '.6g'):>12}  should be {want:<10.6g} {'' if isinstance(got, str) or not want else format(100 * (got / want - 1), '+.2f') + '%'}", flush=True)
def says(name, j, *words):
    global bad
    try: solve(j); got = "(no message)"
    except engine.EngineError as e: got = e.msg
    ok = all(w in got for w in words); bad += not ok; print(f"  {'ok ' if ok else 'BAD'} {name:<58} {got}", flush=True)
E, NU = 200e9, .3; ST = mat(E=E, nu=NU, rho=7850.0, alpha=1.2e-5, **{"yield": 250e6}); N4 = ["s", "e", "n", "w"]
rect = lambda a, b: poly([[0, 0], [a, 0], [a, b], [0, b]], N4)
disc = lambda R, n="rim", l=1, r=0, c=(0, 0): [(n, q, l, r) for q in arc(c, R, 0, 2 * math.pi)]
D = lambda t: E * (t / 1e3) ** 3 / 12 / (1 - NU ** 2)
face = lambda p, *r: dict(face=[dict(regions=list(r or ["r"]), p=p)])


def bending():
    print("Bending under a load on the face")
    q, a, t = 1e3, 1000, 2; C = [P("w", "point", "uz", x=a / 2, y=a / 2), P("m", "point", "mxx", x=a / 2, y=a / 2), P("s", "point", "svm", x=a / 2, y=a / 2), P("R", "edge", "Rz", agg="total", edges=N4), P("me", "edge", "mxx", agg="min", edges=["w"]), P("vol", "whole", "weight")]
    o = val(solve(job(rect(a, a), [("r", ST)], [dict(kind="hinge", edges=N4)], C, t, 125, **face(q)))); check("square, resting on its edges: middle", o["w"], .00406235 * q / D(t), 2e-3); check("  bending moment in the middle", o["m"], .0478864 * q, 4e-3); check("  stress there", o["s"], .0478864 * q * 6 / .002 ** 2, 4e-3); check("  weight, kg", o["vol"], 7850 * .002, 1e-9)
    o = val(solve(job(rect(a, a), [("r", ST)], [dict(kind="fixed", edges=N4)], C, t, 125, **face(q)))); check("square, held firmly: middle", o["w"], .00126532 * q / D(t), 2e-3); check("  bending moment in the middle", o["m"], .0229051 * q, 5e-3); check("  edges push back with the whole load, N", o["R"], -q, 1e-6)
    o = val(solve(job(rect(a, a), [("r", ST)], [dict(kind="fixed", edges=N4)], [P("me", "point", "mxx", x=1e-3, y=a / 2)], t, 60, **face(q)))); check("  bending moment at the edge", o["me"], -.0513338 * q, 1e-2)
    o = val(solve(job(rect(2 * a, a), [("r", ST)], [dict(kind="hinge", edges=N4)], [P("w", "point", "uz", x=a, y=a / 2), P("m", "point", "myy", x=a, y=a / 2)], t, 125, **face(q)))); check("twice as long as wide: middle", o["w"], .0101287 * q / D(t), 2e-3); check("  bending moment across", o["m"], .101683 * q, 4e-3)
    o = val(solve(job(rect(a, a), [("r", ST)], [dict(kind="hinge", edges=["w", "e"])], [P("w", "point", "uz", x=a / 2, y=a / 2), P("f", "point", "uz", x=a / 2, y=0)], t, 125, **face(q)))); check("two edges free: middle", o["w"], .0130937 * q / D(t), 3e-3); check("  middle of a free edge", o["f"], .0150113 * q / D(t), 3e-3)
    R = 500; rim = disc(R); cp = [P("w", "point", "uz", x=0, y=0), P("m", "point", "mxx", x=0, y=0), P("me", "point", "mxx", x=R - 1e-3, y=0)]
    o = val(solve(job(rim, [("r", ST)], [dict(kind="fixed", edges=["rim"])], cp, t, 100, **face(q)))); check("disc, held firmly: middle", o["w"], q * .5 ** 4 / 64 / D(t), 2e-3); check("  moment at the rim", o["me"], -q * .5 ** 2 / 8, 1e-2)
    o = val(solve(job(rim, [("r", ST)], [dict(kind="hinge", edges=["rim"])], cp, t, 100, **face(q)))); check("disc, resting on its rim: middle", o["w"], (5 + NU) / (1 + NU) * q * .5 ** 4 / 64 / D(t), 2e-3); check("  moment in the middle", o["m"], (3 + NU) * q * .5 ** 2 / 16, 3e-3)
    o = val(solve(job(rim, [("r", ST)], [dict(kind="hinge", edges=["rim"]), dict(kind="moment", edges=["rim"], M=100 * math.pi)], cp, t, 100))); check("disc bent by a moment all round: middle", o["w"], -100 * .25 / 2 / D(t) / (1 + NU) * -1, 2e-3); check("  the moment is the same everywhere", o["m"], 100, 2e-3)
    o = val(solve(job(rim, [("r", ST)], [dict(kind="fixed", edges=["rim"]), dict(kind="force", points=[[0, 0]], Fx=0, Fy=0, Fz=-100.0)], cp, t, 100))); check("disc, a force on the middle", o["w"], -100 * .25 / 16 / math.pi / D(t), 3e-3)
    a_, b_ = .5, .1; hub = disc(500) + [("hub", q_, 0, 1) for q_ in arc((0, 0), 100, 0, 2 * math.pi)]; o = val(solve(job(hub, [("r", ST)], [dict(kind="fixed", edges=["rim"]), dict(kind="force", edges=["hub"], Fx=0, Fy=0, Fz=100.0)], [P("w", "edge", "uz", agg="avg", edges=["hub"])], t, 60)))
    # ring held at the outside, with a line load on the free inner edge: solve D (1/r d/dr r d/dr)^2 w = 0 with its four conditions
    nu = NU; r1, r2 = b_, a_; M = lambda f1, f2, r_: f2 + nu / r_ * f1; F = [(lambda r_: (1, 0, 0, 0)), (lambda r_: (r_ ** 2, 2 * r_, 2, 0)), (lambda r_: (math.log(r_), 1 / r_, -1 / r_ ** 2, 2 / r_ ** 3)), (lambda r_: (r_ ** 2 * math.log(r_), 2 * r_ * math.log(r_) + r_, 2 * math.log(r_) + 3, 2 / r_))]
    A = [[f(r2)[0] for f in F], [f(r2)[1] for f in F], [M(f(r1)[1], f(r1)[2], r1) for f in F], [f(r1)[3] + f(r1)[2] / r1 - f(r1)[1] / r1 ** 2 for f in F]]; c = np.linalg.solve(np.array(A, float), [0, 0, 0, 100 / (2 * math.pi * r1) / D(t)]); check("ring held outside, loaded on its inner edge", o["w"], abs(float(sum(k * f(r1)[0] for k, f in zip(c, F)))), 4e-3)
    o = val(solve(job(rect(100, 10), [("r", mat(E=E, nu=0.0))], [dict(kind="fixed", edges=["w"]), dict(kind="force", edges=["e"], Fx=0, Fy=0, Fz=1.0)], [P("w", "edge", "uz", agg="avg", edges=["e"]), P("s", "point", "sxx", x=1e-3, y=5), P("M", "point", "mxx", x=50, y=5)], 1, 10))); I = .01 * 1e-9 / 12; check("strip held at one end: tip", o["w"], .1 ** 3 / 3 / E / I, 1e-3); check("  stress on the front at the root", o["s"], -6 * .1 / .01 / 1e-6, 3e-3); check("  moment half way", o["M"], -.05 / .01, 3e-3)
    for tt in (100, 250):      # shear through the thickness: exact for a disc
        o = val(solve(job(rim, [("r", ST)], [dict(kind="fixed", edges=["rim"])], cp, tt, 60, **face(q)))); check(f"disc {1000 // tt} times as wide as thick: middle", o["w"], q * .5 ** 4 / 64 / D(tt) + q * .25 / 4 / (5 / 6 * E / 2 / (1 + NU) * tt / 1e3), 1e-3)
    check("square 10 times as wide as thick (Haggblad and Bathe)", val(solve(job(rect(a, a), [("r", ST)], [dict(kind="hinge", edges=N4)], C[:1], 100, 60, **face(q))))["w"], 4.6169e-3 * q / D(100), 2e-3)


def heat():
    print("Warm front, cold back"); t = 2; al = 1.2e-5; k = al * 50 / .002; rim = disc(500); C = [P("w", "point", "uz", x=0, y=0), P("m", "point", "mxx", x=0, y=0), P("s", "point", "sxx", x=0, y=0)]
    o = val(solve(job(rim, [("r", ST)], [dict(kind="hinge", edges=["rim"])], C, t, 100, warps=[dict(regions=["r"], dT=50.0)]))); check("disc free to curl: middle", o["w"], k * .25 / 2, 1e-3); check("  without stress", o["s"] / 1e6, 0, 2e-2)
    o = val(solve(job(rim, [("r", ST)], [dict(kind="fixed", edges=["rim"])], C, t, 100, warps=[dict(regions=["r"], dT=50.0)]))); check("disc held firmly: stays flat", o["w"] / 1e-3, 0, 1e-6); check("  front pushed together", o["s"], -E * al * 50 / 2 / (1 - NU), 1e-3)
    o = val(solve(job(rect(100, 100), [("r", ST)], [dict(kind="fixed", edges=N4), dict(kind="temperature", edges=N4, T=70)], [P("s", "point", "sxx", x=50, y=50), P("b", "point", "bxx", x=50, y=50)], t, 25, dict(heat=True)))); check("evenly warm and held: both faces the same", o["s"], -E * al * 50 / (1 - NU), 1e-3); check("  back", o["b"], -E * al * 50 / (1 - NU), 1e-3)
    m = mat(E=E, nu=NU, k=50.0); a, h_ = .05, 10.0; o = solve(job(rect(100, 100), [("r", m)], [dict(kind="temperature", edges=["w"], T=100)], [P("T", "edge", "T", agg="avg", edges=["e"]), P("q", "edge", "heat", agg="total", edges=["w"])], 1.6, 10, dict(structure=False, heat=True), faces=[dict(id="f", regions=["r"], h=h_, Tinf=20, sides=2)])); v = val(o); mm = math.sqrt(2 * h_ / 50 / .0016); check("air along both faces: far edge", v["T"], 20 + 80 / math.cosh(mm * .1), 1e-3); check("  heat that goes in", v["q"], 50 * .0016 * .1 * 80 * mm * math.tanh(mm * .1), 2e-3); check("  all of it leaves by the faces", -o["meta"]["balance"]["heat"]["into"]["f"], v["q"], 1e-6)


def soft():
    print("Soft backing, steps in thickness, supports at points, weight, components"); t = 2; a = 1000; q = 1e3
    o = solve(job(rect(a, a), [("r", ST)], [], [P("w", "point", "uz", x=300, y=700)], t, 200, beds=[dict(regions=["r"], k=1e6)], **face(q))); check("lying on a soft bed, held by nothing else", val(o)["w"], 1e-3, 1e-6); b = o["meta"]["balance"]["force"]; check("  the bed carries it all, N", b["bed"][2], -1000, 1e-6)
    k, F = 1e6, -200.0; l = (D(5) / k) ** .25; check("a force on a wide sheet on a bed (Westergaard)", val(solve(job(rect(3000, 3000), [("r", ST)], [dict(kind="force", points=[[1500, 1500]], Fx=0, Fy=0, Fz=F)], [P("w", "point", "uz", x=1500, y=1500)], 5, 150, beds=[dict(regions=["r"], k=k)])))["w"], F / 8 / math.sqrt(k * D(5)), 3e-3)
    # a strip twice as thick over its first half: from the curvature along it
    m = mat(E=E, nu=0.0); s = poly([[0, 0], [50, 0], [50, 10], [0, 10]], ["s1", "m", "n1", "w"], 1, 0); s[1] = ("m", [[50, 0], [50, 10]], 1, 2); s += [("s2", [[50, 0], [100, 0]], 2, 0), ("e", [[100, 0], [100, 10]], 2, 0), ("n2", [[100, 10], [50, 10]], 2, 0)]
    I2, I1 = .01 * 1e-9 / 12, .01 * 8e-9 / 12; w = sum((3 * .1 * (x1 ** 2 - x0 ** 2) / 2 * 0 + ((.1 - x0) ** 3 - (.1 - x1) ** 3) / 3) / E / I for x0, x1, I in ((0, .05, I1), (.05, .1, I2))); o = solve(job(s, [("a", m, dict(thickness=2.0)), ("b", m)], [dict(kind="fixed", edges=["w"]), dict(kind="force", edges=["e"], Fx=0, Fy=0, Fz=1.0)], [P("w", "edge", "uz", agg="avg", edges=["e"]), P("sa", "point", "sxx", x=49, y=5), P("sb", "point", "sxx", x=51, y=5)], 1, 10)); v = val(o); check("strip twice as thick over its first half: tip", v["w"], w, 2e-3); check("  stress on the thick side of the step", v["sa"], -6 * .051 / .01 / 4e-6, 5e-3); check("  and on the thin side", v["sb"], -6 * .049 / .01 / 1e-6, 5e-3)
    W = 7850 * .002 * 9.81; g = dict(gravity=[0, 0, -9.81]); hold = [dict(kind="hinge", points=[[0, 0], [a, 0], [a, a], [0, a]])]; o = solve(job(rect(a, a), [("r", ST)], hold, [P("w", "point", "uz", x=a / 2, y=a / 2)], t, 100, dict(weight=True), **g)); check("square on four corners under its own weight", val(o)["w"], -.02551 * W / D(t), 1e-2); B = o["meta"]["balance"]["force"]; check("  the corners carry it, N", B["reaction"][2], W, 1e-6)
    o = solve(job(rect(a, a), [("r", ST)], [dict(kind="hinge", edges=N4)], [P("w", "point", "uz", x=a / 2, y=a / 2), P("m", "whole", "weight")], t, 125, dict(weight=True), cargo=[dict(regions=["r"], m=10.0)], **g)); v = val(o); check("components that weigh 10 kg, spread out", v["w"], -.00406235 * (W + 98.1) / D(t), 2e-3); check("  weight with them, kg", v["m"], 25.7, 1e-9)
    o = solve(job(rect(a, a / 2), [("r", ST)], [dict(kind="hinge", edges=["n", "w", "e"]), dict(kind="roller", edges=["s"])], [P("w", "point", "uz", x=a / 2, y=1e-3)], t, 125, **face(q))); check("half a square with a mirror line", val(o)["w"], .00406235 * q / D(t), 2e-3)
    lay = lambda p: (p[0] * .8 - p[1] * .6, p[0] * .6 + p[1] * .8); s = poly([list(lay(p)) for p in ((0, 0), (a, 0), (a, a / 2), (0, a / 2))], N4); at = lay((a / 2, 1)); o = solve(job(s, [("r", ST)], [dict(kind="hinge", edges=["n", "w", "e"]), dict(kind="roller", edges=["s"])], [P("w", "point", "uz", x=at[0], y=at[1])], t, 125, **face(q))); check("  the same, turned by 37 degrees", val(o)["w"], .00406235 * q / D(t), 3e-3)
    o = solve(job(rect(100, 10), [("r", m)], [dict(kind="fixed", edges=["w"]), dict(kind="displacement", edges=["e"], ux=None, uy=None, uz=2.0)], [P("R", "edge", "Rz", agg="total", edges=["e"]), P("L", "edge", "Rz", agg="total", edges=["w"])], 1, 10)); v = val(o); check("strip lifted by 2 mm at its end, N", v["R"], 1.0, 2e-3); check("  the other end holds it down, N", v["L"], -1.0, 2e-3)


def vonkarman(q, R, h):
    """The same disc by a method of its own: Foppl and von Karman's equations along the radius, on a fine grid of Chebyshev points."""
    n = 40; x_ = np.cos(np.pi * np.arange(n + 1) / n); c = np.r_[2, np.ones(n - 1), 2] * (-1.0) ** np.arange(n + 1); X = np.tile(x_, (n + 1, 1)).T; dX = X - X.T; DD = np.outer(c, 1 / c) / (dX + np.eye(n + 1)); DD -= np.diag(DD.sum(1)); r = (x_ + 1) / 2 * R; d = DD * 2 / R; d2 = d @ d; k = E * h ** 3 / 12 / (1 - NU ** 2); C = E * h / (1 - NU ** 2)
    f, u = np.zeros(n + 1), np.zeros(n + 1); i = np.arange(1, n); I = np.eye(n + 1); rr = np.where(r > 0, r, 1)      # f: slope, u: movement in the page
    for step in np.linspace(.02, 1, 60):
        for _ in range(40):
            er, et = d @ u + f * f / 2, u / rr; N = C * (er + NU * et); F1 = k * (r * r * (d2 @ f) + r * (d @ f) - f) - r * r * N * f; F1 -= q * step * r ** 3 / 2; F2 = r * r * (d2 @ u) + r * (d @ u) - u + r * r * (d @ (f * f)) / 2 + (1 - NU) / 2 * r * f * f
            Ju = C * (d + NU * np.diag(1 / rr)); J11 = k * (np.diag(r * r) @ d2 + np.diag(r) @ d - I) - np.diag(r * r * N) - np.diag(r * r * f) @ (C * np.diag(f)); J12 = -np.diag(r * r * f) @ Ju; J21 = np.diag(r * r) @ d @ np.diag(f) + (1 - NU) * np.diag(r * f); J22 = np.diag(r * r) @ d2 + np.diag(r) @ d - I
            for a in (0, n): F1[a], F2[a], J11[a], J12[a], J21[a], J22[a] = f[a], u[a], I[a], 0, 0, I[a]
            s = np.linalg.solve(np.block([[J11, J12], [J21, J22]]), np.r_[F1, F2]); f, u = f - s[:n + 1], u - s[n + 1:]
            if np.abs(s).max() < 1e-13: break
    w = np.linalg.solve(np.vstack([d[1:], I[:1]]), np.r_[f[1:], 0]); fp, up = d @ f, d @ u; return float(w[-1]), float(-E / (1 - NU ** 2) * h / 2 * (1 + NU) * fp[-1]), float(-E / (1 - NU ** 2) * h / 2 * fp[0]), float(E / (1 - NU) * up[-1])


def large():
    print("Large movements"); t, R = 2, 500; rim = disc(R); C = [P("w", "point", "uz", x=0, y=0), P("s", "point", "sxx", x=0, y=0), P("b", "point", "bxx", x=0, y=0)]; big = dict(largeDeflection=True)
    q = 5.0e4; o = solve(job(rim, [("r", ST)], [dict(kind="fixed", edges=["rim"])], C, t, 60, big, **face(q))); v = val(o); w, m0, me, sm = vonkarman(q, .5, .002); check("disc held firmly, bulging by several thicknesses", v["w"], w, 2e-3); check("  stress in the middle, front", v["s"], sm + m0, 3e-3); check("  back", v["b"], sm - m0, 5e-3)
    m = mat(E=E, nu=0.0); F = 5.0; I = .01 * 1e-9 / 12; o = val(solve(job(rect(100, 10), [("r", m)], [dict(kind="fixed", edges=["w"]), dict(kind="force", edges=["e"], Fx=1000.0, Fy=0, Fz=F)], [P("w", "edge", "uz", agg="avg", edges=["e"])], 1, 10, big))); k = math.sqrt(1000.0 / E / I); check("strip pulled along itself while it bends: tip", o["w"], F / 1000 * (.1 - math.tanh(k * .1) / k), 3e-3)
    # a very thin sheet, clamped: only stretch carries the load. Hencky's answer for a disc, nu = 0.3
    q = 1e3; tt = .02; v = val(solve(job(rim, [("r", ST)], [dict(kind="fixed", edges=["rim"])], C, tt, 60, big, **face(q)))); check("thin foil over a round opening (Hencky)", v["w"], .6536 * .5 * (q * .5 / E / (tt / 1e3)) ** (1 / 3), 1e-2); check("  stress in the middle", (v["s"] + v["b"]) / 2, .4310 * (E * (q * .5 / (tt / 1e3)) ** 2) ** (1 / 3), 1e-2)


def shaking():
    print("Natural frequencies"); t, a = 2, 1000; f0 = lambda k, L: k / 2 / math.pi / L ** 2 * math.sqrt(D(t) / 7850 / .002); go = lambda s, b, n=4, **k: solve(job(s, [("r", ST)], b, [], t, k.pop("h", 100), modes=dict(freq=True, count=n), **k))["meta"]["modes"]; F = lambda m: [q["value"] for q in m["frequencies"]]
    m = go(rect(a, a), [dict(kind="hinge", edges=N4)]); [check(f"square resting on its edges, {n}", v, f0(k * math.pi ** 2, 1), 2e-3) for n, v, k in zip(("first", "second", "third", "fourth"), F(m), (2, 5, 5, 8))]; check("  first shape moves this share of the mass", m["frequencies"][0]["share"][2], (8 / math.pi ** 2) ** 2, 5e-3)
    check("square held firmly", F(go(rect(a, a), [dict(kind="fixed", edges=N4)]))[0], f0(35.985, 1), 2e-3); m = go(rect(a, a), [dict(kind="fixed", edges=["w"])]); [check(f"held along one edge, {n}", v, f0(k, 1), 4e-3) for n, v, k in zip(("first", "second", "third"), F(m), (3.4710, 8.5067, 21.285))]
    m = go(rect(a, a), []); [check(f"free all round, {n}", v, f0(k, 1), 4e-3) for n, v, k in zip(("first", "second", "third"), F(m), (13.468, 19.596, 24.270))]; m = go(disc(500), [dict(kind="fixed", edges=["rim"])]); [check(f"disc held firmly, {n}", v, f0(k, .5), 3e-3) for n, v, k in zip(("first", "second"), F(m), (10.2158, 21.26))]
    T = 2000.0; m = go(rect(a, a), [dict(kind="hinge", edges=N4, inplane=False), *[dict(kind="traction", edges=[e], tx=x * T / .002, ty=y * T / .002, tz=None) for e, x, y in (("e", 1, 0), ("w", -1, 0), ("n", 0, 1), ("s", 0, -1))]]); check("pulled tight all round", F(m)[0], math.sqrt((D(t) * 4 * math.pi ** 4 + T * 2 * math.pi ** 2) / 15.7) / 2 / math.pi, 2e-3)
    v = F(go(rect(a, a), [dict(kind="hinge", edges=N4)], cargo=[dict(regions=["r"], m=15.7)]))[0]; check("twice as heavy", v, f0(2 * math.pi ** 2, 1) / math.sqrt(2), 2e-3)
    tt = 100; q = solve(job(rect(a, a), [("r", ST)], [dict(kind="fixed", edges=N4)], [], tt, 80, modes=dict(freq=True, count=1)))["meta"]["modes"]["frequencies"][0]["value"]; check("thick square held firmly (Liew, Xiang and Kitipornchai)", q * 2 * math.pi * math.sqrt(7850 * .1 / D(tt)) / math.pi ** 2, 3.2954, 1e-3)


def buckling():
    print("Buckling"); t, a = 2, 1000; pe = math.pi ** 2 * D(t); push = lambda es, N: [dict(kind="traction", edges=[e], tx=-x * N / .002, ty=-y * N / .002, tz=None) for e, x, y in es]; X, Y = (("e", 1, 0), ("w", -1, 0)), (("n", 0, 1), ("s", 0, -1)); go = lambda s, b, h=100: solve(job(s, [("r", ST)], b, [], t, h, modes=dict(buckling=True, count=2)))["meta"]["modes"]
    rest = [dict(kind="hinge", edges=N4)]; check("square squeezed one way, N/m", go(rect(a, a), rest + push(X, 1.0))["factor"], 4 * pe, 3e-3); check("  both ways", go(rect(a, a), rest + push(X + Y, 1.0))["factor"], 2 * pe, 3e-3); check("  the same with its edges set to stay in line", go(rect(a, a), [dict(kind="displacement", edges=N4, ux=None, uy=None, uz=0.0)] + push(X, 1.0))["factor"], 4 * pe, 3e-3)
    sh = [dict(kind="traction", edges=[e], tx=x / .002, ty=y / .002, tz=None) for e, x, y in (("e", 0, 1), ("w", 0, -1), ("n", 1, 0), ("s", -1, 0))]; check("sheared", go(rect(a, a), rest + sh)["factor"], 9.325 * pe, 5e-3)
    m = solve(job(disc(500), [("r", ST)], [dict(kind="fixed", edges=["rim"]), dict(kind="temperature", edges=["rim"], T=21)], [], t, 80, dict(heat=True), modes=dict(buckling=True, count=1)))["meta"]["modes"]["factor"]; check("disc held firmly and warmed until it bulges, K", m, 14.6820 * D(t) / .25 / (E * 1.2e-5 * .002 / (1 - NU)), 4e-3)


def moving():
    print("Over time"); t, a = 2, 1000; q = 100.0; f1 = 2 * math.pi ** 2 / 2 / math.pi * math.sqrt(D(t) / 15.7); still = .00406235 * q / D(t); clock = dict(end=1.5 / f1, tol=1e-3, frames=60, start={}, inertia=True, damping=0.0, stops=[], jumps=[]); C = [P("w", "point", "uz", x=a / 2, y=a / 2)]
    o = solve(job(rect(a, a), [("r", ST)], [dict(kind="hinge", edges=N4)], C, t, 200, time=clock, **face(q))); s = o["meta"]["series"]["w"]["v"]; T = o["meta"]["clock"]["times"]; k = [m * m + n * n for m in range(1, 40, 2) for n in range(1, 40, 2)]
    full = lambda x: sum(16 * q / math.pi ** 6 / m / n / D(t) / (m * m + n * n) ** 2 * math.sin(m * math.pi / 2) * math.sin(n * math.pi / 2) * (1 - math.cos(2 * math.pi * f1 * (m * m + n * n) / 2 * x)) for m in range(1, 24, 2) for n in range(1, 24, 2)); check("a load put on at once: furthest it swings", max(s), max(full(x) for x in np.linspace(0, clock["end"], 2000)), 1e-2); check("  worst difference from the exact swing, of that", max(abs(v - full(x)) for v, x in zip(s, T)) / max(s), 0, 2e-2)
    j = job(rect(a, a), [("r", mat(E=E, nu=NU, rho=7850.0, cp=460.0, k=50.0, alpha=1.2e-5))], [dict(kind="hinge", edges=N4)], [P("T", "point", "T", x=500, y=500), P("w", "point", "uz", x=500, y=500)], t, 200, dict(heat=True), faces=[dict(id="f", regions=["r"], h=20.0, Tinf=120.0, sides=2)], warps=[dict(regions=["r"], dT=10.0)], time={**clock, "end": 180.0, "inertia": False}); v = val(solve(j)); check("warmed through both faces for 3 minutes", v["T"], 120 - 100 * math.exp(-40 * 180 / (7850 * 460 * .002)), 3e-3); check("  curls by its warm front", v["w"], .0736714 * (1 + NU) * 1.2e-5 * 10 / .002, 5e-3)


def messages():
    print("What it says when something is missing"); push = face(1e3); R = rect(100, 60); q = lambda b, t=2, **k: job(R, [("r", ST)], b, [], t, 15, **{**push, **k})
    says("nothing holds it", q([]), "free to move out of the page"); says("one point", q([dict(kind="hinge", points=[[50, 30]])]), "tip over"); says("one edge that can turn", q([dict(kind="hinge", edges=["w"])]), "tip over"); says("two points", q([dict(kind="hinge", points=[[0, 0], [100, 60]])]), "tip over"); says("mirror lines only", q([dict(kind="roller", edges=["w", "s"])]), "free to move out of the page")
    says("pushed in the page, held only out of it", q([dict(kind="hinge", edges=N4), dict(kind="force", edges=["e"], Fx=10.0, Fy=0)]), "free to slide sideways"); says("three points hold it", q([dict(kind="hinge", points=[[0, 0], [100, 0], [50, 60]])]), "(no message)"); says("pushed equally from both sides", q([dict(kind="hinge", edges=N4), dict(kind="pressure", edges=["e", "w"], p=1e5)]), "(no message)")
def refining():
    print("Refining and mixing"); s = rect(200, 100) + [("hole", q, 0, 1, 12.0) for q in arc((100, 50), 20, 0, 2 * math.pi)]; j = lambda **k: job(s, [("r", ST)], [dict(kind="fixed", edges=["w"]), dict(kind="moment", edges=["e"], M=50.0)], [P("k", "edge", "svf", agg="max", edges=["hole"])], 1, 25, **k)
    a = solve(j(mesh=dict(h=6))); b = solve(j(mesh=dict(h=25, adapt=5))); check("moment past a hole: refined where needed and refined all over", val(b)["k"], val(a)["k"], 1e-2); e = [q["err"]["structure"] for q in b["meta"]["adapt"]]; print("      estimated error as it refines: " + ", ".join(f"{100 * q:.1f}%" for q in e)); check("  the error falls", float(all(y < x for x, y in zip(e, e[1:]))), 1, 0)
    wide = job(rect(400, 400) + [("hole", q, 0, 1, 1.0) for q in arc((200, 200), 10, 0, 2 * math.pi)], [("r", ST)], [dict(kind="hinge", points=[[0, 0], [400, 0], [0, 400]]), dict(kind="moment", edges=["e", "w"], M=80.0)], [P("k", "edge", "sxx", agg="max", edges=["hole"])], .1, 30); check("small hole in a bent sheet: stress over that far away", val(solve(wide))["k"] / (100 * 6 / 1e-8), (5 + 3 * NU) / (3 + NU), 8e-3)
    water = mat("fluid", rho=998.0, mu=1e-3, k=.6, cp=4182.0, beta=0.0); m = mat(E=E, nu=NU, k=50.0, rho=7850.0, cp=460.0, alpha=1.2e-5)
    s = [("b1", [[0, 0], [100, 0]], 1, 0), ("b2", [[100, 0], [100, 40]], 1, 0), ("lo", [[100, 40], [0, 40]], 1, 2), ("b4", [[0, 40], [0, 0]], 1, 0), ("in", [[0, 50], [0, 40]], 2, 0), ("out", [[100, 40], [100, 50]], 2, 0), ("hi", [[100, 50], [0, 50]], 2, 0)]; o = solve(job(s, [("r", m), ("f", water)], [dict(kind="fixed", edges=["b1"]), dict(kind="inlet", edges=["in"], U=.01, T=60, profile="developed"), dict(kind="outlet", edges=["out"], p=0), dict(kind="temperature", edges=["b1"], T=20)], [P("T", "region", "T", agg="avg", regions=["r"]), P("u", "region", "umag", agg="max", regions=["r"])], 3, 6, dict(heat=True, flow=True), **face(1e3, "r"))); v = val(o); check("warm water along its side: still in balance", sum(o["meta"]["balance"]["heat"]["into"].values()) - o["meta"]["balance"]["heat"]["carriedOut"], 0, 5e-2); print(f"      plate at {v['T']:.2f} degrees on average, moves {v['u'] * 1e3:.4f} mm")


def ccx(deck):
    from compare_ccx import frd; import tempfile
    with tempfile.TemporaryDirectory() as d:
        open(d + "/m.inp", "w").write(deck); p = subprocess.run(["ccx", "-i", "m"], cwd=d, capture_output=True, text=True, timeout=100)
        if "*ERROR" in p.stdout or not os.path.exists(d + "/m.frd"): raise RuntimeError(p.stdout[-1500:])
        return frd(d + "/m.frd")
def faces_of(r, N, F, away):
    """Movement and stress at the same spots on the front and back of both models."""
    a = r.arr; key = {tuple(np.round(q, 3)): i for i, q in enumerate(np.stack([a["x"], a["y"]], 1)) if np.isfinite(a["uz"][i])}; o = dict(w=([], []), front=([], []), back=([], []))
    for n, q in N.items():
        i = key.get(tuple(np.round(q[:2], 3)))
        if i is None or n not in F["DISP"] or abs(q[2]) < 1e-6: continue
        o["w"][0].append(a["uz"][i] * 1e3); o["w"][1].append(F["DISP"][n][2])
        if away(q): s = F["STRESS"][n]; k = "front" if q[2] > 0 else "back"; o[k][0].append(a["svf" if q[2] > 0 else "svb"][i] / 1e6); o[k][1].append(math.sqrt(.5 * ((s[0] - s[1]) ** 2 + (s[1] - s[2]) ** 2 + (s[2] - s[0]) ** 2) + 3 * (s[3] ** 2 + s[4] ** 2 + s[5] ** 2)))
    return {k: tuple(map(np.array, v)) for k, v in o.items()}
def agree(name, o, tw=5e-3, ts=2.5e-2):
    a, b = o["w"]; check(f"{name}: {len(a)} spots, largest gap in movement", float(np.abs(a - b).max() / np.abs(b).max()), 0, tw)
    for k in ("front", "back"): a, b = o[k]; check(f"  {k}: typical gap in stress, of the peak", float(np.sqrt(((a - b) ** 2).mean()) / b.max()), 0, ts); print(f"      peak {a.max():.2f} and {b.max():.2f} MPa")


def other_program():
    print("Against CalculiX"); t = 4
    s = [("s", [[0, 0], [200, 0]], 1, 0), ("e", [[200, 0], [200, 60]], 1, 0), ("i1", [[200, 60], [100, 60]], 1, 0), ("i2", [[100, 60], [80, 140]], 1, 0), ("n", [[80, 140], [0, 140]], 1, 0), ("w", [[0, 140], [0, 0]], 1, 0)] + [("hole", q, 0, 1, 4.0) for q in arc((50, 40), 15, 0, 2 * math.pi)]
    b = [dict(kind="fixed", edges=["w"]), dict(kind="force", edges=["e"], Fx=4000.0, Fy=0, Fz=-60.0), dict(kind="moment", edges=["n"], M=3.0), dict(kind="hinge", points=[[200, 0]]), dict(kind="pressure", edges=["hole"], p=2e6)]
    for name, big, k, h in (("cover with a hole", {}, 1.0, 5), ("the same with large movements", dict(largeDeflection=True), 3.0, 8)):
        j = job(s, [("r", ST)], [{**q, **({"Fz": q["Fz"] * k} if q.get("Fz") else {})} for q in b], [], 2 if big else t, h, big, ccx=True, **face(-2e4)); o = solve(j); agree(name, faces_of(o["run"], *ccx(o["meta"]["ccx"]), lambda q: q[0] > 15 and math.hypot(q[0] - 200, q[1]) > 15), 1.2e-2, 4e-2)
    j = job(rect(120, 80), [("r", ST)], [dict(kind="fixed", edges=["w", "e"]), dict(kind="temperature", edges=["w"], T=20), dict(kind="temperature", edges=["e"], T=80)], [], 2, 4, dict(heat=True), warps=[dict(regions=["r"], dT=15.0)], ccx=True); o = solve(j); agree("warm at one end, warmer in front", faces_of(o["run"], *ccx(o["meta"]["ccx"]), lambda q: 12 < q[0] < 108 and 6 < q[1] < 74), 6e-2)      # its shells come closer as its mesh gets finer: 8% off at 8 mm, 4% at 4 mm
def solids():
    """A plate with a step in thickness as a solid block model: no plate theory in it at all."""
    print("Against a 3D model"); a, b, c, t1, t2, p = 100, 60, 50, 6.0, 3.0, .1; nx, ny, nz = 40, 14, 6; X = np.linspace(0, a, 2 * nx + 1); Y = np.linspace(0, b, 2 * ny + 1); zs = np.r_[-t1 / 2, -t1 / 2 * .75 - 0 * t2, -t2 / 2, 0, t2 / 2, t1 / 2 * .75, t1 / 2]; Z = np.sort(np.r_[zs, (zs[1:] + zs[:-1]) / 2]); num, el = {}, []
    nid = lambda i, j, k: num.setdefault((i, j, k), len(num) + 1)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if X[2 * i + 1] > c and not 2 <= k < 4: continue
                f = lambda dx, dy, dz: nid(2 * i + dx, 2 * j + dy, 2 * k + dz); el.append([f(*q) for q in ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1))] + [(i, k)])
    top = [n for n, e in enumerate(el, 1) if e[-1][1] == (5 if X[2 * e[-1][0] + 1] < c else 3)]; d = ["*NODE, NSET=N"] + [f"{n},{X[i]:.9g},{Y[j]:.9g},{Z[k]:.9g}" for (i, j, k), n in num.items()] + ["*ELEMENT, TYPE=C3D20R, ELSET=E"] + [f"{n}," + ",".join(map(str, e[:15])) + ",\n" + ",".join(map(str, e[15:20])) for n, e in enumerate(el, 1)] + ["*MATERIAL,NAME=M", "*ELASTIC", f"{E / 1e6},{NU}", "*SOLID SECTION,ELSET=E,MATERIAL=M", "*BOUNDARY"] + [f"{n},1,3" for (i, j, k), n in num.items() if i == 0] + ["*STEP", "*STATIC", "*DLOAD"] + [f"{n},P2,{p}" for n in top] + ["*NODE FILE", "U", "*EL FILE", "S", "*END STEP"]
    N, F = ccx("\n".join(d)); s = [("s1", [[0, 0], [c, 0]], 1, 0), ("m", [[c, 0], [c, b]], 1, 2), ("n1", [[c, b], [0, b]], 1, 0), ("w", [[0, b], [0, 0]], 1, 0), ("s2", [[c, 0], [a, 0]], 2, 0), ("e", [[a, 0], [a, b]], 2, 0), ("n2", [[a, b], [c, b]], 2, 0)]; at = {(round(q[0], 4), round(q[1], 4), round(q[2], 4)): n for n, q in N.items()}
    sp = [(25, 30), (75, 30), (62.5, 30)]; o = val(solve(job(s, [("a", ST, dict(thickness=t1)), ("b", ST)], [dict(kind="fixed", edges=["w"])], [P("tip", "point", "uz", x=100 - 1e-6, y=30)] + [P(f"s{i}", "point", "sxx", x=q[0], y=q[1]) for i, q in enumerate(sp)] + [P(f"b{i}", "point", "bxx", x=q[0], y=q[1]) for i, q in enumerate(sp)], t2, 5, face=[dict(regions=["a", "b"], p=-p * 1e6)])))
    check("plate with a step: tip, mm", o["tip"] * 1e3, F["DISP"][at[(100.0, 30.0, 0.0)]][2], 1.5e-2)
    for i, (x_, y_) in enumerate(sp): h = (t1 if x_ < c else t2) / 2; [check(f"  stress on the {w} at x = {x_}, MPa", o[f"{k}{i}"] / 1e6, F["STRESS"][at[(round(x_, 4), round(y_, 4), round(z, 4))]][0], 2e-2) for w, k, z in (("front", "s", h), ("back", "b", -h))]


if __name__ == "__main__":
    T = time.time(); G = {k: v for k, v in globals().items() if callable(v) and getattr(v, "__module__", "") == "__main__" and k not in ("job", "solve", "val", "check", "says", "rect", "disc", "D", "face", "ccx", "faces_of", "agree", "vonkarman")}
    for k in sys.argv[1:] or G: G[k]()
    print(f"{bad} problem{'s' * (bad != 1)}, {time.time() - T:.0f} s"); sys.exit(bool(bad))
