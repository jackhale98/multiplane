"""Kinds of physics that act on each other, against published answers and measurements.
python test/published.py [beside|between|flag|holm|rest|flight]"""
import sys, os, math; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, fast, engine, swings
from cases import job, poly, mat, arc, P
from overtime import box
bad = 0; TESTS = {}; G = [0, -9.81]
def test(f): TESTS[f.__name__] = f; return f
def say(name, got, want, tol, size=0.0):      # size: what the tolerance is a share of, where the value itself can be next to nothing
    global bad; ok = abs(got - want) <= tol * (size or abs(want)); bad += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got:.5g}, published {want:.5g}" + (f" ({100 * (got / want - 1):+.2f}%)" if want and not size else ""), flush=True)
def go(j): o = engine.solve(j); return {p["id"]: p.get("value", p.get("error")) for p in o["meta"]["probes"]}

@test
def beside():
    """Kaminski and Prakash 1986, as given by Belazizia and others, Mechanics & Industry 16 (2015) 409, table 1: warm air in a square box beside a thick wall that conducts heat."""
    D, H = 200, 1000
    s = [("wl", [[-D, H], [-D, 0]], 2, 0), ("wb", [[-D, 0], [0, 0]], 2, 0), ("wt", [[0, H], [-D, H]], 2, 0), ("mid", [[0, 0], [0, H]], 2, 1, 20), ("b", [[0, 0], [H, 0]], 1, 0, 20), ("r", [[H, 0], [H, H]], 1, 0, 20), ("t", [[H, H], [0, H]], 1, 0, 20)]
    for Ra, row in ((7e2, ((1, .87), (5, 1.02), (10, 1.04))), (7e4, ((1, 2.08), (5, 3.42), (10, 3.72)))):
        for k, Nu in row: say(f"Ra {Ra:.0e}, the wall conducts {k} times as well as the air", go(job(s, [("air", mat("fluid", mu=.7, beta=Ra * .7 / 9.81)), ("wall", mat(k=float(k)))], [dict(kind="temperature", edges=["wl"], T=1), dict(kind="temperature", edges=["r"], T=0)],
            [P("Nu", "edge", "heat", agg="total", edges=["wl"])], h=60, physics=dict(heat=True, flow=True), gravity=G, Tref=0))["Nu"], Nu, .006)

@test
def between():
    """Kuehn and Goldstein 1976 and, more recent, Yuan and others 2015, table 3: warm air between two level cylinders. Two steady flows exist here from a certain strength on; the one that grows out of rest is published."""
    a, b = 625., 1625.; q0 = math.pi / math.log(b / a); half = lambda r: arc((0, 0), r, -math.pi / 2, math.pi / 2)
    def keq(Ra, h, he):
        s = [("in", q, 0, 1, he) for q in half(a)] + [("out", q, 1, 0, he) for q in half(b)] + [("lo", [[0, -b], [0, -a]], 0, 1, he), ("up", [[0, a], [0, b]], 0, 1, he)]
        return go(job(s, [("air", mat("fluid", mu=.7, beta=Ra * .7 / 9.81))], [dict(kind="temperature", edges=["in"], T=1), dict(kind="temperature", edges=["out"], T=0), dict(kind="slip", edges=["lo", "up"])], [P("q", "edge", "heat", agg="total", edges=["in"])], h=h, physics=dict(heat=True, flow=True), gravity=G, Tref=0))["q"] / q0
    for Ra, k in ((1e2, 1.0), (1e3, 1.081), (3e3, 1.404), (6e3, 1.736), (1e4, 2.010), (2e4, 2.405), (3e4, 2.661), (5e4, 3.024), (7e4, 3.308)): say(f"Ra {Ra:.0e}, 1976", keq(Ra, 80, 30), k, .04)
    for Ra, k in ((1e4, 1.978), (5e4, 2.957), (7e4, 3.191)):
        for h, he in ((80, 30), (55, 18)): say(f"Ra {Ra:.0e}, 2015, mesh {h}/{he}", keq(Ra, h, he), k, .002)

@test
def flag():
    """Turek and Hron 2006, FSI1 and CFD1: a stream past a round post with a soft flag behind it. First with the flow of the drawn shape, whose forces are published for a stiff flag, then with a flow that goes round the flag where it has moved to."""
    H, L, c, r = 410, 2500, (200, 200), 50; w = math.asin(.2); x0 = 200 + 50 * math.cos(w)
    s = [("bot", [[0, 0], [L, 0]], 1, 0), ("out", [[L, 0], [L, H]], 1, 0), ("top", [[L, H], [0, H]], 1, 0), ("in", [[0, H], [0, 0]], 1, 0)] + [("post", q, 0, 1, 5) for q in arc(c, r, w, 2 * math.pi - w)] + [("root", q, 0, 2, 5) for q in arc(c, r, -w, w)] + [("fb", [[x0, 190], [600, 190]], 1 if 0 else 2, 1, 6), ("tip", [[600, 190], [600, 210]], 2, 1, 4), ("ft", [[600, 210], [x0, 210]], 2, 1, 6)]
    run = lambda follow, h=30, f=1: go(job([(n, q, l, r_, *([z[0] * f] if z else [])) for n, q, l, r_, *z in s], [("f", mat("fluid", rho=1000.0, mu=1.0)), ("flag", mat(E=1.4e6, nu=.4, rho=1000.0))], [dict(kind="inlet", edges=["in"], U=.2, profile="developed"), dict(kind="outlet", edges=["out"], p=0), dict(kind="fixed", edges=["root"])],
        [P("Fx", "edge", "Fx", agg="total", edges=["post", "fb", "tip", "ft"]), P("Fy", "edge", "Fy", agg="total", edges=["post", "fb", "tip", "ft"]), P("ux", "point", "ux", x=600, y=200), P("uy", "point", "uy", x=600, y=200)], h=h, physics=dict(flow=True, structure=True, largeDeflection=True, follow=follow)))
    v = run(False); say("push along the stream, stiff flag, N", v["Fx"], 14.29, .005); say("push across, stiff flag, N", v["Fy"], 1.119, .01)
    a = run(True, 12, .4); say("push along, soft flag, N", a["Fx"], 14.295, .003); say("push across, N", a["Fy"], .7638, .005); say("tip moves along, mm", a["ux"] * 1e3, .0227, .005); say("tip moves across, mm", a["uy"] * 1e3, .8209, .005); print("  with the flow of the drawn shape: %.4f mm across" % (v["uy"] * 1e3))

@test
def holm():
    """Kohlrausch 1900, Holm: wherever a current goes in and out of a lump with bare metal ends at one temperature, its hottest spot depends on the voltage alone: V^2 sigma / 8 k."""
    s = poly([[0, 0], [60, 0], [60, 14], [25, 20], [18, 55], [40, 70], [34, 80], [5, 62]], [f"e{i}" for i in range(8)]) + [("hole", q, 0, 1, 1.5) for q in arc((14, 25), 5, 0, 2 * math.pi)]
    for ends in (("e1", "e5"), ("e0", "e6")): v = go(job(s, [("m", mat(k=390.0, sigma=5.8e7))], [dict(kind="temperature", edges=list(ends), T=0), dict(kind="voltage", edges=[ends[0]], V=0), dict(kind="voltage", edges=[ends[1]], V=.1)], [P("T", "region", "T", agg="max", regions=["m"])], h=3, physics=dict(heat=True, electric=True))); say(f"hottest spot, current from {ends[0]} to {ends[1]}", v["T"], .1 ** 2 * 5.8e7 / 8 / 390, .002)

# ---- TEAM problem 28 (Karl, Fetzer, Kurz, Lehner, Rucker): a loose aluminium plate above two coils with 50 Hz in opposite ways, measured
M = .107; W = M * 9.81; REST = 11.3
def plate(z, h=8, hp=1.5, phys={}, bcs=[], probes=[], **k):      # z: from the top of the coils to the plate, mm
    s = box("p", 0, z, 65, z + 3, 1, 0, hp) + box("i", 27, -52, 55, 0, 2, 0, 3) + box("o", 80, -52, 95, 0, 3, 0, 3); CU = mat(sigma=5.8e7, rho=8960.0, E=100e9)
    c = [dict(id=n, parts=[dict(region=n, way=w)], N=N, fill=.6, I=20 / math.sqrt(2)) for n, w, N in (("i", 1, 960), ("o", -1, 576))]
    return swings.go(s, [("p", mat(E=70e9, nu=.33, rho=M / (math.pi * .065 ** 2 * .003), sigma=3.4e7)), ("i", CU), ("o", CU)], bcs, [P("F", "region", "mFy", regions=["p"]), *probes], c, 50.0, "axi", h, mag=dict(eddy=["p"]), physics=phys, **k)
push = lambda z, *a: plate(z, *a)["v"]["F"] / W

@test
def rest():
    """Where the plate comes to rest: the average push is its weight."""
    for h, hp in ((8, 1.5), (5, .8)): a, b = push(10.5, h, hp), push(11.5, h, hp); say(f"rest height, mm, mesh {h}/{hp}", 10.5 + (a - 1) / (a - b), REST, .025)

@test
def flight():
    """The plate let go at 3.8 mm. What drags on it as it moves through the field isn't worked out, so it swings further than measured (18.2 mm) and doesn't calm down. Checked against the same swing worked out from pushes at fixed heights."""
    Z = np.array([3, 4, 5.5, 7.5, 10, 13, 16.5, 20, 24]); F = np.log([push(z) for z in Z]); fit = np.polynomial.Polynomial.fit(Z, F, 6); z, v, t, dt, peak = 3.8, 0.0, 0.0, 1e-5, None
    while v >= 0: v += dt * 9810 * (math.exp(fit(z)) - 1); z += dt * v; t += dt
    o = plate(3.8, phys=dict(structure=True, follow=True, weight=True), bcs=[dict(kind="fixed", edges=["i0", "o0"])], probes=[P("z", "edge", "uy", agg="avg", edges=["p0"])], clock=dict(end=.12, frames=60, inertia=True, damping=0.0, tol=1e-3), gravity=G); s = 3.8 + 1e3 * np.array(o["s"]["z"]); T = np.array(o["t"]); i = int(np.argmax(s)); c = np.polyfit(T[i - 2:i + 3] - T[i], s[i - 2:i + 3], 2); at = -c[1] / 2 / c[0]
    say("top of the first swing, mm", float(np.polyval(c, at)), z, .01); say("when, ms", 1e3 * float(T[i] + at), 1e3 * t, .01)

if __name__ == "__main__":
    for n in sys.argv[1:] or list(TESTS): print(n); TESTS[n]()
    print("all fine" if not bad else f"{bad} wrong"); sys.exit(bool(bad))
