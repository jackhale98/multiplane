"""Magnetic fields against textbook answers: coils, magnets, iron, forces, inductance, mirror lines, and what they do to heat and stress.
python test/magnets.py [part of a name]"""
import sys, os, math; sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "py"), os.path.dirname(__file__)]
import numpy as np, engine, magnetics as mg, cases, fast
from cases import poly, mat, arc, P
MU0 = mg.MU0; bad = 0; TESTS = {}
AIR, COPPER = mat("fluid", rho=1.2), mat(sigma=5.8e7, k=400.0, E=117e9)
CURVE = [[.265, 95], [.393, 119], [.557, 159], [.789, 239], [.942, 318], [1.052, 398], [1.199, 557], [1.323, 796], [1.429, 1194], [1.476, 1592], [1.552, 2387], [1.627, 3979], [1.674, 5570], [1.724, 7958], [1.8, 11937], [1.878, 15915], [1.962, 23873], [2.028, 31831], [2.072, 39788], [2.12, 55704], [2.161, 79577]]

def test(f): TESTS[f.__name__] = f; return f
def ring(n, c, r, l, o, h=None): return [(n, q, l, o, h) for q in arc(c, r, 0, 2 * math.pi)]
def box(n, x0, y0, x1, y1, l=1, o=0): return poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], [f"{n}{i}" for i in range(4)], l, o)
def coil(NI, *parts, id="c", N=1, fill=1.0): return dict(id=id, N=N, I=NI / N, fill=fill, parts=[dict(region=a, way=w) for a, w in parts])
def go(segs, regs, coils=(), magnets={}, outside=(0, 0), probes=(), bcs=(), mode="strain", h=5, depth=1000.0, physics={}, **k):
    o = engine.solve(cases.job(segs, regs, list(bcs), list(probes), mode, depth, h, dict(magnetic=True, **physics), magnetics=dict(coils=list(coils), magnets=magnets, outside=list(outside)), **k)); o["v"] = {q["id"]: q.get("value", q.get("error")) for q in o["meta"]["probes"]}; return o
def pt(id, qty, x, y): return P(id, "point", qty, x=x, y=y)
def show(name, rows):
    global bad; print(name)
    for lab, got, ref, tol in rows:
        if isinstance(got, str): bad += 1; print("   FAIL ", lab, "|", got); continue
        ok = abs(got - ref) <= tol * abs(ref); bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {lab:56s} {got:12.6g}  reference {ref:12.6g}  {100 * (got / ref - 1):+.3f}%")
def M12(r1, z1, r2, z2):      # mutual inductance of two thin rings (Maxwell), with elliptic integrals from the arithmetic-geometric mean
    k2 = 4 * r1 * r2 / ((r1 + r2) ** 2 + (z1 - z2) ** 2); a, b, s, p = np.ones_like(k2), np.sqrt(1 - k2), k2 / 2, 1.0
    for _ in range(40): a, b, c = (a + b) / 2, np.sqrt(a * b), (a - b) / 2; s = s + p * c * c; p *= 2
    K = math.pi / 2 / a; return MU0 * np.sqrt(r1 * r2) / np.sqrt(k2) * ((2 - k2) * K - 2 * K * (1 - s))
def rings(r0, r1, z0, z1, n):
    x, w = np.polynomial.legendre.leggauss(n); R, Z = np.meshgrid(r0 + (r1 - r0) * (x + 1) / 2, z0 + (z1 - z0) * (x + 1) / 2, indexing="ij"); W = np.outer(w, w) / 4; return R.ravel(), Z.ravel(), W.ravel()
def mutual(A, B, n=14, m=15, dz=0.0): (r, z, w), (R, Z, W) = rings(*A, n), rings(*B, m); return float((w[:, None] * W * M12(r[:, None], z[:, None] + dz, R, Z)).sum())

@test
def wires():
    a, d, I = 5.0, 40.0, 1000.0; S = ring("p", (-d / 2, 0), a, 1, 0) + ring("q", (d / 2, 0), a, 2, 0)
    o = go(S, [("r1", COPPER), ("r2", COPPER)], [coil(I, ("r1", 1), ("r2", -1))], probes=[pt("mid", "By", 0, 0), pt("far", "By", 90, 0), P("F", "region", "mFx", regions=["r2"]), P("L", "region", "mind", regions=["r1"]), P("W", "whole", "mstored"), P("R", "region", "mres", regions=["r1"])], h=3)
    v, L = o["v"], MU0 / math.pi * (math.log(d / a) + .25); b = lambda x: MU0 * I / 2 / math.pi * (1 / (x + d / 2) - 1 / (x - d / 2)) * 1e3
    show("two round wires, there and back", [("field midway, T", v["mid"], b(0), 3e-4), ("field far outside, T", v["far"], b(90), 1e-3), ("force on one, N per m", v["F"], MU0 * I * I / 2 / math.pi / (d * 1e-3), 1e-4), ("inductance, H per m", v["L"], L, 1e-4), ("stored energy, J per m", v["W"], .5 * L * I * I, 1e-4), ("resistance, ohm per m", v["R"], 2 / 5.8e7 / (math.pi * a * a * 1e-6), 5e-4)])
    o = go(ring("p", (3, 4), a, 1, 0), [("r1", COPPER)], [coil(I, ("r1", 1))], probes=[pt("b", "By", 28, 4), pt("in", "By", 5.5, 4), P("L", "region", "mind", regions=["r1"])], h=3); show("one wire, its current returning far away", [("field 25 mm away, T", o["v"]["b"], MU0 * I / 2 / math.pi / .025, 1e-4), ("field inside the wire, T", o["v"]["in"], MU0 * I / 2 / math.pi / .005 / 2, 1e-4)]); print("   inductance:", o["v"]["L"])

@test
def rods():
    a, Br = 10.0, 1.2; o = go(ring("p", (0, 0), a, 1, 0), [("r1", mat(Br=Br, mur=1.0, Hcj=9e5))], magnets={"r1": dict(kind="angle", angle=30)}, outside=(0, .05), probes=[pt("in", "Bx", 2, 3), pt("out", "Bx", 25, 0), P("T", "region", "mTq", regions=["r1"])], h=3)
    show("round magnet in a field from outside", [("field inside, T", o["v"]["in"], Br / 2 * math.cos(math.pi / 6), 1e-4), ("field outside, T", o["v"]["out"], Br / 2 * (a / 25) ** 2 * math.cos(math.pi / 6), 2e-3), ("turning moment, N m per m", o["v"]["T"], Br / MU0 * math.pi * a * a * 1e-6 * .05 * math.cos(math.pi / 6), 1e-4), ("field against it / coercivity", o["meta"]["magnetic"]["magnets"][0]["used"], (Br / 2 / MU0 - .05 / MU0 * .5) / 9e5, 1e-2)])
    o = go(box("p", 0, 0, 30, 12), [("r1", mat(Br=Br, mur=1.0))], magnets={"r1": dict(kind="angle", angle=90)}, outside=(.05, 0), probes=[P("T", "region", "mTq", regions=["r1"])], h=3); show("rectangular magnet", [("turning moment, N m per m", o["v"]["T"], -Br / MU0 * 360e-6 * .05, 2e-4)])
    for m in (5.0, 1000.0): o = go(ring("p", (0, 0), a, 1, 0), [("r1", mat(mur=m))], outside=(.1, 0), probes=[pt("in", "B", 3, 3)], h=3); show(f"iron rod in an even field, permeability {m:g}", [("field inside, T", o["v"]["in"], 2 * m / (m + 1) * .1, 1e-4)])
    m, q = 1000.0, (18 / 20) ** 2; o = go(ring("p", (0, 0), 20, 1, 0) + ring("q", (0, 0), 18, 0, 1), [("r1", mat(mur=m))], outside=(.01, 0), probes=[pt("in", "B", 3, 3)], h=2); show("iron tube as a shield", [("field inside, T", o["v"]["in"], .01 * 4 * m / ((m + 1) ** 2 - (m - 1) ** 2 * q), 1e-3)])

@test
def directions():      # a current out of the page turns the field anticlockwise round it, flat or round, and wires feel J x B
    f = go(ring("p", (20, 0), 3, 1, 0), [("w", COPPER)], [coil(100.0, ("w", 1))], probes=[pt("a", "By", 5, 0)])["v"]["a"]; g = go(ring("p", (20, 0), 3, 1, 0), [("w", COPPER)], [coil(100.0, ("w", 1))], probes=[pt("a", "By", 0, 0), pt("b", "By", 5, 0)], mode="axi")["v"]
    show("current out of the page, right of the point: field down", [("flat, T", f, -MU0 * 100 / 2 / math.pi / .015, 1e-4), ("round, on the axis, T", g["a"], -MU0 * 100 / .04, 1e-2)])
    for mode, x0 in (("strain", 0), ("axi", 0)):      # a coil wound right onto iron against one with a hair's gap
        q = [P("w", "region", "mFy", regions=["c"]), P("k", "region", "mFy", regions=["k"]), P("both", "region", "mFy", regions=["c", "k"])]; far = box("s", 8, 30, 20, 36, 3); base = [("k", mat(mur=500.0)), ("c", COPPER), ("s", STEEL)]; w = [coil(3000.0, ("c", 1))]
        near = [("k0", [[0, 0], [8, 0]], 1, 0), ("k1", [[8, 0], [8, 5]], 1, 0), ("kc", [[8, 5], [8, 20]], 1, 2), ("k2", [[8, 20], [8, 25]], 1, 0), ("k3", [[8, 25], [0, 25]], 1, 0), ("k4", [[0, 25], [0, 0]], 1, 0), ("c0", [[8, 5], [16, 5]], 2, 0), ("c1", [[16, 5], [16, 20]], 2, 0), ("c2", [[16, 20], [8, 20]], 2, 0)]
        a = go(near + far, base, w, probes=q, mode=mode, h=2)["v"]; b = go(box("k", 0, 0, 8, 25) + box("c", 8.05, 5, 16.05, 20, 2) + far, base, w, probes=q, mode=mode, h=2)["v"]; show("coil wound onto iron against a hair's gap, " + ("round" if mode == "axi" else "flat"), [("force on the wires, N", a["w"], b["w"], 1e-2), ("force on the iron, N", a["k"], b["k"], 2e-2), ("on both, N", a["both"], b["both"], 1e-2)])

@test
def saturation():
    a, b = 20.0, 30.0; H = lambda r: I / 2 / math.pi / (r * 1e-3); spl, _ = mg.steel(CURVE)
    import ngsolve as ng; from netgen.geom2d import unit_square; m = ng.Mesh(unit_square.GenerateMesh(maxh=1)); q = np.linspace(0, 2.3, 1201); cf = spl(ng.x * 2.3); hh = np.array([cf(m(min(b / 2.3, 1 - 1e-9), 1e-9)) for b in q]); of = lambda h: float(np.interp(h, hh, q))
    for I in (30.0, 400.0, 6000.0): o = go(ring("w", (0, 0), 3, 1, 0) + ring("i", (0, 0), a, 0, 2) + ring("o", (0, 0), b, 2, 0), [("r1", COPPER), ("r2", mat(bh=CURVE))], [coil(I, ("r1", 1))], probes=[pt("p", "B", 21, 0), pt("q", "B", 0, 29)], h=3); show(f"steel ring round a wire with {I:g} A ({len(o['meta']['newtonM'])} steps)", [("field near the inside, T", o["v"]["p"], of(H(21)), 1e-3), ("field near the outside, T", o["v"]["q"], of(H(29)), 1e-3)])

@test
def round_parts():
    R0, R1, Z = .02, .03, .025; NI = 5000.0; o = go(box("c", 20, -25, 30, 25), [("r1", COPPER)], [coil(NI, ("r1", -1), N=100)], probes=[pt("mid", "By", 0, 0), pt("end", "By", 0, 40), P("L", "region", "mind", regions=["r1"]), P("W", "whole", "mstored"), P("R", "region", "mres", regions=["r1"])], mode="axi", h=4)
    J = NI / (.01 * .05); f = lambda h: h * math.log((R1 + math.hypot(R1, h)) / (R0 + math.hypot(R0, h))); B = lambda z: MU0 * J / 2 * (f(z + Z) - f(z - Z)); L = mutual((R0, R1, -Z, Z), (R0, R1, -Z, Z), 40, 41)
    show("thick coil", [("field in the middle, T", o["v"]["mid"], B(0), 1e-4), ("field on the axis outside, T", o["v"]["end"], B(.04), 1e-3), ("inductance, H (by rings)", o["v"]["L"], L * 1e4, 2e-3), ("stored energy, J", o["v"]["W"], .5 * o["v"]["L"] * 50 ** 2, 1e-4), ("resistance, ohm", o["v"]["R"], 1e4 * 2 * math.pi * .025 / 5.8e7 / (.01 * .05), 1e-4)])
    A, C = (.02, .03, 0, .02), (.015, .025, .03, .045); o = go(box("a", 20, 0, 30, 20) + box("b", 15, 30, 25, 45, 2), [("r1", COPPER), ("r2", COPPER)], [coil(2000, ("r1", 1), id="a"), coil(3000, ("r2", 1), id="b")], probes=[P("F", "region", "mFy", regions=["r2"]), P("G", "region", "mFy", regions=["r1"])], mode="axi", h=4); e = 1e-4; F = (mutual(A, C, dz=-e) - mutual(A, C, dz=e)) / 2 / e * 6e6
    show("two coils on one axis", [("force on the upper, N (Maxwell)", o["v"]["F"], F, 5e-4), ("force on the lower, N", o["v"]["G"], -F, 5e-4), ("mutual inductance, H", o["meta"]["magnetic"]["coils"][0]["mutual"]["b"], mutual(A, C), 5e-4)])
    Br, R, T = 1.3, .01, .02; g = lambda z: Br / 2 * ((z + T) / math.hypot(R, z + T) - z / math.hypot(R, z)); o = go(box("m", 0, -20, 10, 0), [("r1", mat(Br=Br, mur=1.0))], magnets={"r1": dict(kind="angle", angle=90)}, probes=[pt("a", "By", 0, 5), pt("b", "By", 0, 30), P("F", "edge", "mflux", agg="total", edges=["m2"])], mode="axi", h=3); show("disc magnet", [("field 5 mm above, T", o["v"]["a"], g(.005), 5e-4), ("field 30 mm above, T", o["v"]["b"], g(.03), 1e-3)])
    s = [("s", q, 1, 0) for q in arc((0, 0), 10, -math.pi / 2, math.pi / 2)] + [("x", [[0, 10], [0, -10]], 1, 0)]; o = go(s, [("r1", mat(Br=Br, mur=1.0))], magnets={"r1": dict(kind="angle", angle=90)}, probes=[pt("a", "By", 3, 2), pt("b", "By", 0, 25)], mode="axi", h=3); show("ball magnet", [("field inside, T", o["v"]["a"], 2 / 3 * Br, 1e-4), ("field on the axis, T", o["v"]["b"], 2 / 3 * Br * (10 / 25) ** 3, 1e-3)])
    o = go(s, [("r1", mat(mur=50.0))], outside=(0, .1), probes=[pt("a", "By", 3, 2), P("F", "edge", "mflux", agg="total", edges=["s"])], mode="axi", h=3); show("iron ball in an even field", [("field inside, T", o["v"]["a"], 150 / 52 * .1, 3e-4)])

# A lifting magnet: a U of steel with a coil on its back, and a bar it pulls across two gaps
STEEL = mat(bh=CURVE, E=205e9, nu=.29, rho=7850.0)
def lifter(gap=1.0, NI=900.0, half=False, h=6, shift=0.0, probes=(), bcs=(), **k):
    core, bar = [[0, 0], [60, 0], [60, 40], [45, 40], [45, 15], [15, 15], [15, 40], [0, 40]], [[shift, 40 + gap], [60 + shift, 40 + gap], [60 + shift, 52 + gap], [shift, 52 + gap]]; x0 = 16
    if half: core, bar, x0 = [[30, 0], [60, 0], [60, 40], [45, 40], [45, 15], [30, 15]], [[30, 40 + gap], [60, 40 + gap], [60, 52 + gap], [30, 52 + gap]], 30
    S = poly(core, [f"c{i}" for i in range(len(core))]) + poly(bar, [f"b{i}" for i in range(4)], 2) + box("i", x0, 16, 44, 34, 3) + box("j", x0, -19, 44, -1, 4); parts = [("in", 1), ("out", -1)]
    return go(S, [("core", STEEL), ("bar", STEEL), ("in", COPPER), ("out", COPPER)], [coil(NI / 2 if half else NI, *parts, N=150 if half else 300, fill=.6)], probes=PULL + list(probes), h=h, depth=40.0, bcs=[*bcs, *([dict(kind="mirror", edges=["c5"], way="across")] if half else [])], **k)
def ecore(gap=1.0, NI=900.0, half=False, h=6):      # the coil sits on the middle leg, so the field runs along the middle line
    core, bar = [[0, 0], [90, 0], [90, 50], [75, 50], [75, 15], [60, 15], [60, 50], [30, 50], [30, 15], [15, 15], [15, 50], [0, 50]], [[0, 50 + gap], [90, 50 + gap], [90, 65 + gap], [0, 65 + gap]]
    if half: core, bar = [[45, 0], [90, 0], [90, 50], [75, 50], [75, 15], [60, 15], [60, 50], [45, 50]], [[45, 50 + gap], [90, 50 + gap], [90, 65 + gap], [45, 65 + gap]]
    S = poly(core, [f"c{i}" for i in range(len(core))]) + poly(bar, [f"b{i}" for i in range(4)], 2) + box("i", 61, 16, 74, 45, 3) + ([] if half else box("j", 16, 16, 29, 45, 4)); R = [("core", STEEL), ("bar", STEEL), ("in", COPPER)] + ([] if half else [("out", COPPER)])
    return go(S, R, [coil(NI, ("in", -1), *([] if half else [("out", 1)]), N=300, fill=.6)], probes=PULL, h=h, depth=40.0, bcs=[dict(kind="mirror", edges=["c7"], way="along")] if half else [])
PULL = [P("F", "region", "mFy", regions=["bar"]), P("G", "region", "mFy", regions=["core", "in", "out"]), P("S", "region", "mFx", regions=["bar"]), P("link", "region", "mlink", regions=["in"]), P("W", "whole", "mstored"), P("loss", "region", "mloss", regions=["in"])]

def co(o): c = o["meta"]["magnetic"]["coils"][0]; return c["linked"] * c["I"] - o["v"]["W"]      # coenergy: its change with a movement is the force
@test
def lifting():
    for name, make, NIs in (("U magnet", lifter, (300.0, 900.0, 4000.0)), ("E magnet", ecore, (900.0, 6000.0))):
        for NI in NIs:
            o = make(1.0, NI); v = o["v"]; e = .02; W = [co(make(1 + d, NI)) for d in (-e, e)]; H = make(1.0, NI, True)["v"]
            show(f"{name}, {NI:g} ampere-turns, steel up to {max(q['top'] for q in o['meta']['magnetic']['iron']):.2f} T, {len(o['meta']['newtonM'])} steps", [("pull on the bar, N (change of coenergy)", v["F"], (W[1] - W[0]) / 2 / e * 1e3, 5e-3), ("pull on the rest, N", v["G"], -v["F"], 2e-3), ("half of it, with a mirror: pull, N", 2 * H["F"], v["F"], 2e-3), ("half of it: flux linked, Wb", 2 * H["link"], v["link"], 1e-3)])

@test
def meshes():
    for name, make in (("U magnet", lifter), ("E magnet", ecore)): a, b = make(1.0, 900.0)["v"], make(1.0, 900.0, h=2)["v"]; show(f"{name} on the normal mesh and a fine one", [("pull, N", a["F"], b["F"], 5e-3), ("flux linked, Wb", a["link"], b["link"], 1e-3)])
    o = lifter(1.0, 900.0, shift=6, h=3); W = [co(lifter(1, 900.0, shift=6 + d, h=3)) for d in (-.5, .5)]; show("bar pushed off centre", [("pull back to the centre, N (change of coenergy)", o["v"]["S"], (W[1] - W[0]) * 1e3, 2e-2)])

@test
def mirrors():
    I = 5000.0; iron = lambda *b: box("k", *b, 1); w = lambda n, x, y, l: ring(n, (x, y), 4, l, 0); q = [P("F", "region", "mFx", regions=["w0"]), P("G", "region", "mFy", regions=["w0"]), P("W", "whole", "mstored"), P("L", "region", "mlink", regions=["w0"]), pt("b", "B", 14, 15), pt("c", "B", 80, 60)]
    names = ["w0", "w1", "w2", "w3"]; full = go(iron(-10, -8, 10, 8) + w("a", 30, 20, 2) + w("b", 30, -20, 3) + w("c", -30, 20, 4) + w("d", -30, -20, 5), [("iron", STEEL)] + [(n, COPPER) for n in names], [coil(I, ("w0", 1), ("w1", 1), ("w2", -1), ("w3", -1))], probes=q, h=4)["v"]
    part = go(iron(0, 0, 10, 8) + w("a", 30, 20, 2), [("iron", STEEL), ("w0", COPPER)], [coil(I, ("w0", 1))], probes=q, bcs=[dict(kind="mirror", edges=["k3"], way="along"), dict(kind="mirror", edges=["k0"], way="across")], h=4)["v"]
    show("four wires and a steel block: a quarter against the whole", [("force on a wire, sideways, N", part["F"], full["F"], 1e-3), ("force on a wire, up, N", part["G"], full["G"], 1e-3), ("field near the block, T", part["b"], full["b"], 1e-3), ("field far away, T", part["c"], full["c"], 2e-3), ("flux linked, Wb", 4 * part["L"], full["L"], 1e-3), ("energy, J", 4 * part["W"], full["W"], 1e-3)])
    q = [P("L", "region", "mlink", regions=["r1"]), pt("b", "By", 6, 0), pt("c", "B", 40, 30)]; full = go(box("c", 20, -25, 30, 25) + box("k", 0, -15, 12, 15, 2), [("r1", COPPER), ("r2", STEEL)], [coil(4000, ("r1", 1))], probes=q, mode="axi", h=4)["v"]; part = go(box("c", 20, 0, 30, 25) + box("k", 0, 0, 12, 15, 2), [("r1", COPPER), ("r2", STEEL)], [coil(2000, ("r1", 1))], probes=q, mode="axi", h=4, bcs=[dict(kind="mirror", edges=["c0"], way="across")])["v"]
    show("round coil with a core: the upper half against the whole", [("flux per turn, Wb", part["L"], full["L"], 1e-3), ("field in the core, T", part["b"], full["b"], 1e-3), ("field outside, T", part["c"], full["c"], 1e-3)])

@test
def flux():
    A = mat("solid"); e = lambda *k: P("f", "edge", "mflux", agg="total", edges=list(k)); o = go(box("k", 0, 0, 20, 5), [("r", A)], outside=(0, .1), probes=[e("k2")], mode="axi")["v"]["f"]; q = go(box("k", 0, 0, 20, 5), [("r", A)], outside=(.03, .1), probes=[e("k2"), P("g", "edge", "mflux", agg="total", edges=["k1"]), P("a", "edge", "mflux", agg="total", edges=["k0", "k1", "k2", "k3"])], depth=500.0)["v"]
    show("flux of an even field through edges", [("round top face, Wb", o, .1 * math.pi * 4e-4, 1e-6), ("flat top face, Wb", q["f"], .1 * .02 * .5, 1e-6), ("flat side face, Wb", q["g"], .03 * .005 * .5, 1e-6), ("all the way round, plus 1", 1 + q["a"], 1.0, 1e-9)])
    I = 1000.0; o = go(ring("p", (0, 0), 3, 1, 0) + poly([[10, -5], [30, -5], [30, 5], [10, 5]], ["a", "b", "c", "d"], 2), [("w", COPPER), ("r", A)], [coil(I, ("w", 1))], probes=[e("a")], h=3)["v"]["f"]; f = MU0 * I / 4 / math.pi * math.log((30 ** 2 + 25) / (10 ** 2 + 25)); show("flux of a wire through an edge", [("Wb", o, -f, 1e-4)])

@test
def heat_and_stress():
    warm = lambda T, *e: dict(kind="temperature", edges=list(e), T=T); held = lambda *e: dict(kind="displacement", edges=list(e), ux=0, uy=0); C = mat(sigma=["/", 5.96e7, ["+", 1, ["*", .00393, ["-", ["var", "T"], 20]]]], k=1.0, E=117e9)
    o = go(box("c", 20, -25, 30, 25), [("r1", C)], [coil(6000.0, ("r1", 1), N=100, fill=.6)], probes=[P("Q", "edge", "heat", agg="total", edges=["c0", "c1", "c2", "c3"]), P("l", "region", "mloss", regions=["r1"]), P("T", "region", "T", agg="avg", regions=["r1"]), P("R", "region", "mres", regions=["r1"])], bcs=[warm(60, "c0", "c1", "c2", "c3")], mode="axi", h=3, physics=dict(heat=True))
    T = o["v"]["T"]; show(f"coil that heats itself, {T:.0f} C on average", [("heat leaving against loss, W", abs(o["v"]["Q"]), o["v"]["l"], 1e-3), ("resistance, ohm", o["v"]["R"], 1e4 * 2 * math.pi * .025 / 5.96e7 * (1 + .00393 * (T - 20)) / .0005 / .6, 5e-3), ("loss against I squared R, W", o["v"]["l"], o["v"]["R"] * 3600, 1e-9)])
    M = mat(Br=["*", 1.3, ["-", 1, ["*", .0012, ["-", ["var", "T"], 20]]]], Hcj=["*", 9.55e5, ["-", 1, ["*", .00618, ["-", ["var", "T"], 20]]]], mur=1.0, k=8.0); o = go(ring("p", (0, 0), 10, 1, 0), [("r1", M)], magnets={"r1": dict(kind="angle", angle=0)}, probes=[pt("a", "Bx", 0, 0)], bcs=[warm(100, "p")], physics=dict(heat=True)); m = o["meta"]["magnetic"]["magnets"][0]
    one = lambda **ph: (lambda o: (o["v"], o["meta"]))(go(box("c", 20, 0, 30, 25) + box("k", 0, 0, 12, 25, 2), [("r1", mat(sigma=5.96e7, k=1.0, E=2e10)), ("r2", mat(bh=CURVE, k=50.0, E=2e11))], [coil(4000, ("r1", 1))], probes=[P("l", "region", "mind", regions=["r1"]), P("s", "region", "sf", agg="min", regions=["r2"])], bcs=[warm(20, "c1", "k1", "c3", "k3"), dict(kind="roller", edges=["c0", "k0"])] if ph else [], mode="axi", h=4, physics=ph)); (a, _), (b, M) = one(), one(heat=True, structure=True)
    show("a coil's inductance with heat and stress solved after it", [("H", b["l"], a["l"], 1e-9)]); global bad; low = M["ranges"].get("sf", [1])[0]; bad += not low > 0; print("   pass" if low > 0 else "   FAIL", " materials without a yield strength have no safety factor")
    show("magnet at 100 C", [("field inside, T", o["v"]["a"], 1.3 * .904 / 2, 1e-4), ("its strength, T", m["Br"], 1.3 * .904, 1e-9), ("field against it / coercivity", m["used"], 1.3 * .904 / 2 / MU0 / (9.55e5 * (1 - .00618 * 80)), 1e-2)])
    P2 = [P(a + b, "edge", "R" + a, agg="total", edges=[b]) for b in ("b1", "b2") for a in "xy"] + [P("T", "region", "mTq", regions=["bar"], about=[66.0, 47.0]), P("s", "region", "svm", agg="max", regions=["bar"])]
    o = lifter(1.0, 900.0, shift=6.0, h=3, probes=P2, bcs=[held("b1"), held("c0"), held("i0"), held("j0")], physics=dict(structure=True)); v = o["v"]; show("the bar of the lifting magnet, held at its right end", [("support, up, N", v["yb1"], -v["F"], 1e-6), ("support, sideways, N", v["xb1"], -v["S"], 1e-6)]); print(f"   stress in the bar {v['s'] / 1e6:.2f} MPa, turning moment about the support {v['T']:.4f} N m; F x arm {v['F'] * -.03:.4f}")
    R0, R1, B0 = .02, .04, 5.0; J = 1e7; o = go(box("c", 20, 0, 40, 1), [("r1", mat(E=117e9, nu=.3))], [coil(J * 20e-6, ("r1", -1))], outside=(0, B0), probes=[pt("a", "szz", 20.0, .5), pt("b", "szz", 39.99, .5), pt("bz", "By", 30, .5)], mode="axi", h=1, bcs=[dict(kind="roller", edges=["c0"])], physics=dict(structure=True))
    n = .3      # like a spinning ring, but with an even pull J x B outwards
    A = np.array([[1 / R0 ** 2, 1.0], [1 / R1 ** 2, 1.0]]); f = J * o["v"]["bz"]; part = lambda q: -(2 + n) / 3 * f * q; hoop = lambda q: -(1 + 2 * n) / 3 * f * q; c = np.linalg.solve(A, -np.array([part(R0), part(R1)])); sh = lambda q: -c[0] / q ** 2 + c[1] + hoop(q)
    show("one turn of a strong magnet, pushed outwards by its field", [("hoop stress inside, Pa", o["v"]["a"], sh(.02), 5e-3), ("hoop stress outside, Pa", o["v"]["b"], sh(.03999), 5e-3)])

@test
def messages():
    global bad; A = mat("solid"); B = [("r", STEEL)]; k = box("k", 0, 0, 20, 5); two = k + box("j", 0, 6, 20, 9, 2)
    touch = [("a0", [[0, 0], [10, 0]], 1, 0), ("a1", [[10, 0], [10, 5]], 1, 2), ("a2", [[10, 5], [0, 5]], 1, 0), ("a3", [[0, 5], [0, 0]], 1, 0), ("b0", [[10, 0], [20, 0]], 2, 0), ("b1", [[20, 0], [20, 5]], 2, 0), ("b2", [[20, 5], [10, 5]], 2, 0)]; mir = lambda e, w: dict(kind="mirror", edges=[e], way=w)
    def said(f, want):
        global bad
        try: r = f(); r = next((q for q in r["v"].values() if isinstance(q, str)), "nothing was said")
        except engine.EngineError as e: r = e.msg
        ok = want in r; bad += not ok; print("   pass " if ok else "   FAIL ", r)
    print("messages"); said(lambda: go(k, B), "Nothing makes a magnetic field"); said(lambda: go(k, B, [coil(0, ("r", 1))]), "no current"); said(lambda: go(k, B, magnets={"r": dict(kind="angle", angle=0)}), "no magnetic strength"); said(lambda: go(touch, [("a", STEEL), ("b", STEEL)], outside=(0, .1), probes=[P("f", "region", "mFx", regions=["a"])]), "touch")
    said(lambda: go(k, B, outside=(.1, .1), bcs=[mir("k0", "across")]), "doesn't fit"); said(lambda: go(two, [("r", STEEL), ("s", STEEL)], outside=(0, .1), bcs=[mir("j0", "across")]), "both sides"); said(lambda: go(ring("p", (0, 0), 5, 1, 0), B, outside=(0, .1), bcs=[mir("p", "across")]), "straight"); said(lambda: go(k, [("r", A)], outside=(0, .1), probes=[P("f", "region", "mFx", regions=["r"])]), "isn't magnetic"); said(lambda: go(box("k", 0, 0, 5, 5), B, outside=(.1, 0), mode="axi"), "only point up or down")
    said(lambda: go(k, [("r", mat(bh=[[1.0, 100], [.5, 200]]))], outside=(0, .1)), "must rise")

# ---------------------------------------------------------------- GetDP: a different program, first-order elements on a much finer mesh
def getdp(j, h, line=None, over=None, finer=0):
    """The same problem in GetDP (apt install getdp). Returns the flux linked by each region per turn, the coenergy, and the pull across a level line, all for the job's own depth.
    over = (end, steps, frequency): followed through time with currents that swing, giving the heat of the induced currents at every step."""
    import subprocess, tempfile, shutil, ngsolve as ng
    if not shutil.which("getdp"): return None
    j = engine.outward(j); axi = j["mode"] == "axi"; j = {**j, "domains": [{**d, "h": None} for d in j["domains"]]}; m = engine.build_mesh({**j, "mesh": dict(h=h)}, 1.0); [m.Refine() for _ in range(finer)]; sp = mg.surround(j); names = [d["id"] for d in j["domains"]] + [mg.AIR, mg.FAR]; tag = {n: i + 1 for i, n in enumerate(names)}
    D = tempfile.mkdtemp(); P = [v.point for v in m.vertices]; el = [(2, tag[e.mat], [v.nr + 1 for v in e.vertices]) for e in m.Elements(ng.VOL)]; fix = 90; along = {s["id"] for s in sp["segs"] if s["id"].startswith("~along")} | {e for b in j["bcs"] if b["kind"] == "mirror" and b["way"] == "along" for e in b["edges"]} | {"~R2"} | ({"~cut0"} | {s["id"] for s in j["segs"] if all(abs(p[0]) < 1e-9 for p in s["pts"])} if axi else set())
    el += [(1, fix, [v.nr + 1 for v in e.vertices]) for e in m.Elements(ng.BND) if e.mat in along]
    with open(D + "/m.msh", "w") as f:
        f.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(P)}\n" + "".join(f"{i + 1} {p[0]:.12g} {p[1]:.12g} 0\n" for i, p in enumerate(P)) + f"$EndNodes\n$Elements\n{len(el)}\n" + "".join(f"{i + 1} {k} 2 {t} {t} {' '.join(map(str, v))}\n" for i, (k, t, v) in enumerate(el)) + "$EndElements\n")
    M = j["magnetics"]; jz = {p["region"]: p["way"] * c["N"] * c["I"] for c in M["coils"] for p in c["parts"]}; grp, fun = [], []; iron = [d["id"] for d in j["domains"] if d["mat"].get("bh")]; pm = [d for d in names if d in M["magnets"]]
    for n in names: grp.append(f"R{tag[n]} = Region[{tag[n]}];")
    lst = lambda q: "Region[{" + ",".join(str(tag[n]) for n in q) + "}]"; grp += [f"Iron = {lst(iron)};", f"Lin = {lst([n for n in names if n not in iron])};", f"Src = {lst(jz)};", f"Mag = {lst(pm)};", f"Far = Region[{{{tag[mg.FAR]}}}];", f"Near = {lst(names[:-1])};", f"Fix = Region[{fix}];", "Dom = Region[{Near, Far}];"]
    for d in j["domains"]:
        t = tag[d["id"]]
        if d["id"] in iron: q = [(0.0, d["mat"]["bh"][0][1] / d["mat"]["bh"][0][0])] + [(b * b, h_ / b) for b, h_ in FINE] + [((b := FINE[-1][0] + k) ** 2, (FINE[-1][1] + mg.NU0 * k) / b) for k in (.05, .1, .2, .4, .8, 1.6, 5.0)]; fun.append(f"cu{t}() = {{{', '.join(f'{a:.10g}, {b:.10g}' for a, b in q)}}}; nu[R{t}] = InterpolationLinear[SquNorm[$1]]{{cu{t}()}}; dn[R{t}] = dInterpolationLinear[SquNorm[$1]]{{cu{t}()}};")
        else: fun.append(f"nu[R{t}] = {1 / (mg.MU0 * (d['mat'].get('mur') or 1.0)):.12g};")
        if d["id"] in jz: fun.append(f"js[R{t}] = Vector[0, 0, {jz[d['id']]:.12g} / SurfaceArea[]];")
        if d["id"] in pm: a = math.radians(M["magnets"][d["id"]]["angle"]); fun.append(f"br[R{t}] = {d['mat']['Br']:.12g} * Vector[{math.cos(a):.12g}, {math.sin(a):.12g}, 0];")
    fun += [] if iron else ["dn[Near] = 0;"]
    fun += [f"nu[R{tag[mg.AIR]}] = {mg.NU0:.14g};", f"nu[Far] = {mg.NU0:.14g};", "dh[] = 2 * dn[$1] * SquDyadicProduct[$1];"] + ([] if pm else ["br[] = Vector[0, 0, 0];"]); ax = "Axi" if axi else ""; c = sp["c"] * 1e-3; shell = f"{{{sp['R1'] * 1e-3:.10g}, {sp['R2'] * 1e-3:.10g}, {c[0]:.10g}, {c[1]:.10g}, 0}}"; vol = "VolAxiSqu" if axi else "Vol"; J0 = f"Jacobian {{ {{ Name JV; Case {{ {{ Region Far; Jacobian {vol}SphShell{shell}; }} {{ Region Dom; Jacobian {vol}; }} }} }} }}"
    pro = "Group { " + " ".join(grp) + " }\nFunction { " + " ".join(fun) + " }\n" + J0 + """
Integration { { Name I1; Case { { Type Gauss; Case { { GeoElement Triangle; NumberOfPoints 6; } { GeoElement Line; NumberOfPoints 3; } } } } } }
Constraint { { Name CA; Case { { Region Fix; Value 0; } } } }
FunctionSpace { { Name HA; Type Form1P; BasisFunction { { Name sn; NameOfCoef an; Function BF_PerpendicularEdge; Support Region[{Dom, Fix}]; Entity NodesOf[All]; } } Constraint { { NameOfCoef an; EntityType NodesOf; NameOfConstraint CA; } } } }
Formulation { { Name F; Type FemEquation; Quantity { { Name a; Type Local; NameOfSpace HA; } } Equation {
  Galerkin { [ nu[{d a}] * Dof{d a}, {d a} ]; In Dom; Jacobian JV; Integration I1; }
  Galerkin { JacNL [ dh[{d a}] * Dof{d a}, {d a} ]; In Iron; Jacobian JV; Integration I1; }
  Galerkin { [ -nu[] * br[], {d a} ]; In Mag; Jacobian JV; Integration I1; }
  Galerkin { [ -js[], {a} ]; In Src; Jacobian JV; Integration I1; } } } }
Resolution { { Name S; System { { Name A; NameOfFormulation F; } } Operation { InitSolution[A]; IterativeLoop[60, 1e-8, 1.0] { GenerateJac[A]; SolveJac[A]; } SaveSolution[A]; } } }
"""
    ids = [d["id"] for d in j["domains"] if d["id"] in jz]; q = "".join(f"{{ Name L{tag[n]}; Value {{ Integral {{ [ CompZ[{{a}}] / SurfaceArea[]{' * 2 * Pi' if axi else ''} ]; In R{tag[n]}; Jacobian JV; Integration I1; }} }} }} " for n in ids)
    pro += f"PostProcessing {{ {{ Name P; NameOfFormulation F; Quantity {{ {{ Name b; Value {{ Term {{ [ {{d a}} ]; In Dom; Jacobian JV; }} }} }} {q} }} }} }}\nPostOperation {{ {{ Name O; NameOfPostProcessing P; Operation {{ " + " ".join(f'Print[ L{tag[n]}[R{tag[n]}], OnGlobal, Format Table, File "L{tag[n]}.txt" ];' for n in ids) + (f' Print[ b, OnLine{{ {{{line[0] * 1e-3},{line[2] * 1e-3},0}} {{{line[1] * 1e-3},{line[2] * 1e-3},0}} }} {{{line[3]}}}, Format Table, File "b.txt" ];' if line else "") + " } } }"
    if over:
        end, steps, fr = over; ed = M["eddy"]; pro = pro.replace("Function { ", f"Function {{ Ed = {lst(ed)}; " + " ".join(f"sg[R{tag[d['id']]}] = {d['mat']['sigma']:.10g};" for d in j["domains"] if d["id"] in ed) + " ", 1).replace("Group { ", f"Group {{ Eddy = {lst(ed)}; ", 1).replace(f"Ed = {lst(ed)}; ", "")
        pro = pro.replace("  Galerkin { [ -js[], {a} ];", f"  Galerkin {{ DtDof[ sg[] * Dof{{a}}, {{a}} ]; In Eddy; Jacobian JV; Integration I1; }}\n  Galerkin {{ [ -js[] * Sin[{2 * math.pi * fr:.12g} * $Time], {{a}} ];").replace("InitSolution[A]; IterativeLoop[60, 1e-8, 1.0] { GenerateJac[A]; SolveJac[A]; } SaveSolution[A];", f"InitSolution[A]; TimeLoopTheta[0, {end}, {end / steps:.12g}, 0.5] {{ IterativeLoop[40, 1e-7, 1.0] {{ GenerateJac[A]; SolveJac[A]; }} SaveSolution[A]; }}")
        i = pro.index("PostProcessing {"); pro = pro[:i] + f"PostProcessing {{ {{ Name P; NameOfFormulation F; Quantity {{ {{ Name q; Value {{ Integral {{ [ sg[] * SquNorm[Dt[{{a}}]]{' * 2 * Pi' if axi else ''} ]; In Eddy; Jacobian JV; Integration I1; }} }} }} }} }} }}\nPostOperation {{ {{ Name O; NameOfPostProcessing P; Operation {{ Print[ q[Eddy], OnGlobal, Format TimeTable, File \"Q.txt\" ]; }} }} }}"
    open(D + "/p.pro", "w").write(pro); r = subprocess.run(["getdp", "p.pro", "-msh", "m.msh", "-solve", "S", "-pos", "O", "-v", "2"], cwd=D, capture_output=True, text=True, timeout=100)
    if over and not r.returncode: q = np.array([[float(v) for v in l.split()] for l in open(D + "/Q.txt")]); shutil.rmtree(D); return dict(nodes=len(P), t=q[:, 0], Q=q[:, -1] * (1.0 if axi else j["thickness"] * 1e-3))
    if r.returncode or not os.path.exists(D + f"/L{tag[ids[0]]}.txt" if ids else D + "/b.txt"): print(r.stdout[-1500:], r.stderr[-1500:]); raise RuntimeError("getdp")
    w = 1.0 if axi else j["thickness"] * 1e-3; o = dict(nodes=len(P), link={n: float(open(D + f"/L{tag[n]}.txt").read().split()[-1]) * w for n in ids})
    if line: b = np.array([[float(v) for v in l.split()] for l in open(D + "/b.txt")]); X, B = b[:, 2], b[:, -3:-1]; g = (B[:, 1] ** 2 - B[:, 0] ** 2) / 2 / MU0 * (2 * math.pi * X if axi else w); o["pull"] = float(((g[1:] + g[:-1]) / 2 * np.diff(X)).sum()); o["b"] = np.c_[X * 1e3, B]
    shutil.rmtree(D); return o
def finer():      # GetDP joins the points of the curve with straight lines, so it gets many points of the same smooth curve
    import ngsolve as ng; from netgen.geom2d import unit_square; m = ng.Mesh(unit_square.GenerateMesh(maxh=1)); spl, top = mg.steel(CURVE); cf = spl(ng.x * top); return [(b, float(cf(m(b / top, 1e-9)))) for b in np.linspace(0, top, 400)[1:-1]]

@test
def other_program():
    global FINE; FINE = finer(); keep = {}; H = float(os.environ.get("H", .4))
    real = cases.job
    def catch(*a, **k): keep["j"] = real(*a, **k); return keep["j"]
    cases.job = catch
    try:
        for name, run, line, h in (("U magnet, 900 ampere-turns", lambda: lifter(1.0, 900.0), (-60, 120, 40.5, 3000), H), ("U magnet, 4000 ampere-turns", lambda: lifter(1.0, 4000.0), (-60, 120, 40.5, 3000), H), ("pot magnet with a coil and a ring magnet", lambda: pot(), (0, 60, 20.75, 2000), H * .6)):
            o = run(); G = [getdp(keep["j"], 2 * h, line, finer=k) for k in (0, 1)]
            if not G[0]: print("   getdp isn't installed: left out"); return
            c = o["meta"]["magnetic"]["coils"][0]; way = {"in": 1, "out": -1}; L = [sum(way.get(n, 1) * q for n, q in g["link"].items()) * c["N"] for g in G]; to = lambda q: 2 * q[1] - q[0]
            show(f"{name}: GetDP with {G[0]['nodes']} and {G[1]['nodes']} points", [("flux linked, Wb (where the two are heading)", c["linked"], to(L), 4e-3), ("pull, N", -o["v"]["F"], to([g["pull"] for g in G]), 1.5e-2)])
    finally: cases.job = real
def pot(gap=1.5, NI=600.0):      # round: a steel cup with a middle pole, a coil round the pole, a magnet disc on the pole, and a steel plate above
    pl = [[0, 20 + gap], [32, 20 + gap], [32, 26 + gap], [0, 26 + gap]]
    S = [("c0", [[0, 0], [30, 0]], 1, 0), ("c1", [[30, 0], [30, 20]], 1, 0), ("c2", [[30, 20], [24, 20]], 1, 0), ("c3", [[24, 20], [24, 5]], 1, 0), ("c4", [[24, 5], [10, 5]], 1, 0), ("c6", [[10, 5], [10, 15]], 1, 0), ("j", [[10, 15], [0, 15]], 1, 2), ("c7", [[0, 15], [0, 0]], 1, 0), ("m1", [[10, 15], [10, 20]], 2, 0), ("m2", [[10, 20], [0, 20]], 2, 0), ("m3", [[0, 20], [0, 15]], 2, 0)] + poly(pl, ["p0", "p1", "p2", "p3"], 3) + box("w", 11.5, 6, 22.5, 17, 4)
    return go(S, [("cup", STEEL), ("mag", mat(Br=1.2, mur=1.05, Hcj=9e5)), ("plate", STEEL), ("in", COPPER)], [coil(NI, ("in", 1), N=200, fill=.6)], magnets={"mag": dict(kind="angle", angle=90)}, probes=[P("F", "region", "mFy", regions=["plate"]), P("W", "whole", "mstored")], mode="axi", h=4)

if __name__ == "__main__":
    for n, f in TESTS.items():
        if len(sys.argv) < 2 or any(a in n for a in sys.argv[1:]): f()
    print("problems:", bad); sys.exit(bool(bad))
