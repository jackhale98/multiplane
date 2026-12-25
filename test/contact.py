"""Parts that touch: press on each other, rub, slide, open and close.
References: Hertz (line and ball), Lame's press fit, Cattaneo's partial slip, beam theory, hand sums, and the same problem in another form, which must give the same answer.
Random problems are in test/lumps.py, the comparison with CalculiX in test/compare_ccx.py touch.   python test/contact.py [part of a name]"""
import sys, os, math, copy; sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "py"), os.path.dirname(__file__)]
import numpy as np, engine, cases, fast, lumps
from cases import job, mat, P, arc
TESTS = {}; bad = 0; PI = math.pi; T = ["var", "t"]

def test(f): TESTS[f.__name__] = f; return f
def show(name, rows):      # rows: what, value, reference, how far off it may be (as a part of the reference, or absolute where that is zero)
    global bad
    for what, v, ref, tol in rows:
        e = abs(v - ref) / (abs(ref) or 1); ok = e <= tol; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {name}: {what} {v:.6g}, expected {ref:.6g}, off by {100 * e:.2g} %")
def holds(name, ok, note=""): global bad; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {name} {note}")
def told(name, code, j):
    global bad
    try: solve(j); bad += 1; print("   FAIL ", name, "| was accepted")
    except engine.EngineError as e: ok = e.code == code; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {name}: {e.msg}")
def solve(j):
    for i, b in enumerate(j["bcs"]): b.setdefault("id", f"b{i}")
    o = engine.solve(j); o["v"] = {p["id"]: p.get("value", p.get("error")) for p in o["meta"]["probes"]}; o["c"] = o["meta"]["contact"]; return o
def box(n, x0, y0, x1, y1, l): return [(n + "b", [[x0, y0], [x1, y0]], l, 0), (n + "r", [[x1, y0], [x1, y1]], l, 0), (n + "t", [[x1, y1], [x0, y1]], l, 0), (n + "l", [[x0, y1], [x0, y0]], l, 0)]
def touch(edges, mu=0, gap=0, id="k"): return dict(id=id, edges=edges, mu=mu, gap=gap)

# ---- parts
def hertz(P1=2e5, R=10.0, E1=200e9, E2=200e9, nu=.3, fine=.08, mu=0, big=False, mode="strain", half=True):
    """A cylinder or ball pressed on a block by its flat top. P1: N per metre of depth, or N for a ball."""
    c, B = 2.0, 25.0; a0 = math.asin(c / R); b = [dict(kind="fixed", edges=["pb"]), dict(kind="force", edges=["top"], Fx=0, Fy=-P1 * (.5 if half and mode != "axi" else 1.0))]
    s = [("ca", q, 1, 0, fine) for q in arc((0, R), R, -PI / 2, -PI / 2 + a0)] + [("ou", q, 1, 0) for q in arc((0, R), R, -PI / 2 + a0, 0)] + [("top", [[R, R], [0, R]], 1, 0), ("pl", [[c, 0], [0, 0]], 2, 0, fine), ("p2", [[B, 0], [c, 0]], 2, 0), ("ps", [[B, -B], [B, 0]], 2, 0)]
    if half: s += [("ax1", [[0, R], [0, 1]], 1, 0), ("ax1", [[0, 1], [0, 0]], 1, 0, 1.5 * fine), ("pb", [[0, -B], [B, -B]], 2, 0), ("ax2", [[0, 0], [0, -1]], 2, 0, 1.5 * fine), ("ax2", [[0, -1], [0, -B]], 2, 0)]; b += [dict(kind="roller", edges=["ax1", "ax2"])] if mode != "axi" else []
    else: s += [("top", [[0, R], [-R, R]], 1, 0)] + [("ou", q, 1, 0) for q in arc((0, R), R, -PI, -PI / 2 - a0)] + [("ca", q, 1, 0, fine) for q in arc((0, R), R, -PI / 2 - a0, -PI / 2)] + [("pl", [[0, 0], [-c, 0]], 2, 0, fine), ("p2", [[-c, 0], [-B, 0]], 2, 0), ("ps", [[-B, 0], [-B, -B]], 2, 0), ("pb", [[-B, -B], [B, -B]], 2, 0)]
    return job(s, [("r1", mat(E=E1, nu=nu)), ("r2", mat(E=E2, nu=nu))], b, [P("pm", "contact", "pmax", of="k")], mode, 1000.0, 2.5, dict(structure=True, largeDeflection=big), contacts=[touch(["ca", "pl"], mu)])
def byhertz(P1, R=10.0, E1=200e9, E2=200e9, nu=.3, ball=False):      # half width in mm and highest pressure in Pa
    Es = 1 / ((1 - nu ** 2) / E1 + (1 - nu ** 2) / E2); R = R * 1e-3; a = (3 * P1 * R / 4 / Es) ** (1 / 3) if ball else math.sqrt(4 * P1 * R / PI / Es); return a * 1e3, (1.5 * P1 / PI / a ** 2 if ball else 2 * P1 / PI / a)
def fit(d=.02, mode="stress", mu=0, big=False, h=3, a=20.0, b=40.0, grow=None, over=False):
    """A quarter of a shaft in a hub, made d mm (radius) too large, or with that much play if it is less than zero. grow: warmed by that much, only the shaft expands."""
    if mode == "axi": s = [("sb", [[0, 0], [a, 0]], 1, 0), ("c", [[a, 0], [a, 30]], 1, 2), ("st", [[a, 30], [0, 30]], 1, 0), ("sx", [[0, 30], [0, 0]], 1, 0), ("hb", [[a, 0], [b, 0]], 2, 0), ("o", [[b, 0], [b, 30]], 2, 0), ("ht", [[b, 30], [a, 30]], 2, 0)]; bc = [dict(kind="roller", edges=["sb", "hb"])]
    else: s = [("x", [[0, 0], [a, 0]], 1, 0)] + [("c", q, 1, 2) for q in arc((0, 0), a, 0, PI / 2)] + [("y", [[0, a], [0, 0]], 1, 0), ("x", [[a, 0], [b, 0]], 2, 0)] + [("o", q, 2, 0) for q in arc((0, 0), b, 0, PI / 2)] + [("y", [[0, b], [0, a]], 2, 0)]; bc = [dict(kind="roller", edges=["x"]), dict(kind="roller", edges=["y"])]
    j = job(s, [("r1", mat(E=200e9, nu=.3)), ("r2", mat(E=70e9, nu=.33))], bc, [], mode, 10.0, h, dict(structure=True, largeDeflection=big), contacts=[touch(["c"], mu, -d)])
    if grow: j["physics"]["heat"] = True; j["domains"][0]["mat"]["alpha"] = 12e-6; j["bcs"].append(dict(kind="temperature", edges=["c", "o"], T=["+", 20, ["*", grow, T]] if over else 20.0 + grow))
    if over: j["time"] = dict(end=1.0, frames=10, stops=[])
    return j
def bylame(d, mode="stress", a=20.0, b=40.0, E1=200e9, E2=70e9, n1=.3, n2=.33):
    k = (b * b + a * a) / (b * b - a * a)
    if mode == "strain": E1, E2, n1, n2 = E1 / (1 - n1 ** 2), E2 / (1 - n2 ** 2), n1 / (1 - n1), n2 / (1 - n2)
    return max(d, 0) / a / ((k + n2) / E2 + (1 - n1) / E1)
def blocks(mu=.3, Fx=0, h=5, big=False):
    """A block of 40 x 20 pressed with 4000 N on a wider one, and pushed sideways."""
    s = [("b0", [[-40, 0], [40, 0]], 1, 0), ("b1", [[40, 0], [40, 20]], 1, 0), ("t1", [[40, 20], [20, 20]], 1, 0), ("c", [[20, 20], [-20, 20]], 1, 2), ("t2", [[-20, 20], [-40, 20]], 1, 0), ("b3", [[-40, 20], [-40, 0]], 1, 0), ("u1", [[20, 20], [20, 40]], 2, 0), ("u2", [[20, 40], [-20, 40]], 2, 0), ("u3", [[-20, 40], [-20, 20]], 2, 0)]
    return job(s, [("r1", mat()), ("r2", mat())], [dict(kind="fixed", edges=["b0"]), dict(kind="pressure", edges=["u2"], p=10e6)] + ([dict(kind="force", edges=["u1"], Fx=Fx, Fy=0)] if Fx else []), [P("ux", "edge", "ux", agg="avg", edges=["u2"])], "stress", 10.0, h, dict(structure=True, largeDeflection=big), contacts=[touch(["c", "t1", "t2"], mu)])
def pin(play=.1, F=5000, mu=0, big=False, h=2):
    """A round pin with play in a lug that is pulled up."""
    R = 10.0; s = [("hole", q, 0, 2, .6) for q in arc((0, 0), R, 0, 2 * PI)] + [("pin", q, 1, 0, .6) for q in arc((0, 0), R - play, 0, 2 * PI)] + [("core", q, 0, 1) for q in arc((0, 0), 3, 0, 2 * PI)] + [("lb", [[-20, -25], [20, -25]], 2, 0), ("lr", [[20, -25], [20, 50]], 2, 0), ("lt", [[20, 50], [-20, 50]], 2, 0), ("ll", [[-20, 50], [-20, -25]], 2, 0)]
    return job(s, [("r1", mat()), ("r2", mat())], [dict(kind="fixed", edges=["core"]), dict(kind="force", edges=["lt"], Fx=0, Fy=F)], [P("Ry", "edge", "Ry", agg="total", edges=["core"])], "stress", 10.0, h, dict(structure=True, largeDeflection=big), contacts=[touch(["hole", "pin"], mu)])
def stop(F=200, gap=.5, big=False, mu=0, h=2):
    """A cantilever bent down on a stop under its tip."""
    return job(box("b", 0, 0, 100, 5, 1) + box("s", 80, -10 - gap, 90, -gap, 2), [("r1", mat()), ("r2", mat())], [dict(kind="fixed", edges=["bl"]), dict(kind="fixed", edges=["sb"]), dict(kind="force", edges=["br"], Fx=0, Fy=-F)], [], "stress", 10.0, h, dict(structure=True, largeDeflection=big), contacts=[touch(["bb", "st"], mu)])
def snap(mu=.2, h=1.0):
    """A springy hook pushed past a nose, 20 mm in 2 s."""
    k = [[0, 0], [30, 0], [36, 0], [32, 4], [30, 4], [30, 2], [0, 2]]; n = [[37, 2.2], [43, 2.2], [43, 9], [37, 9]]
    s = [(f"k{i}", [k[i], k[(i + 1) % 7]], 1, 0) for i in range(7)] + [(f"n{i}", [n[i], n[(i + 1) % 4]], 2, 0) for i in range(4)]
    return job(s, [("r1", mat(E=2e9, nu=.35)), ("r2", mat())], [dict(kind="fixed", edges=["n2"]), dict(kind="displacement", edges=["k6"], ux=["*", 10, T], uy=0)], [P("Rx", "edge", "Rx", agg="total", edges=["k6"])], "strain", 10.0, h, dict(structure=True, largeDeflection=True), contacts=[touch(["k1", "k2", "k3", "k4", "n0", "n1", "n3"], mu)], time=dict(end=2.0, frames=40, stops=[]))

def anyhook(seed, frames):
    """Hooks of all sizes, sharp or rounded, that ride over a nose and snap in behind it. Every length, slope, friction and stiffness is drawn at random."""
    R = np.random.default_rng(seed); u = lambda a, b: float(R.uniform(a, b)); L = u(18, 45); th = L * u(.045, .075); lift = th * u(.5, 1.1); H = lift + u(.4, 1.2) * th; w = math.radians(u(25, 50)); flat = u(.8, 3); rise = H / math.tan(w); air = u(.15, .5) * lift; mu = float(R.choice([0, .1, .2, .3])); E = float(R.choice([5e8, 2e9, 7e10])); round_ = bool(R.random() < .6)
    x0 = L + flat + rise + u(.1, .6); base = th + air; B = u(3, 8); go = x0 + B - L + u(1.5, 3); K = [[0, 0], [L + flat + rise, 0], [L + flat, th + H], [L, th + H], [L, th], [0, th]]; h = th * u(.4, .6)
    nose = th + H - lift; N = [[x0, nose], [x0 + B, nose], [x0 + B, nose + 6], [x0, nose + 6]]; K[1] = [K[1][0] + th / math.tan(w), 0]; s = []; r = dict(k={1: .35 * th, 2: .2 * H, 3: .12 * H, 4: .3 * th}, n={0: .25 * H, 1: .25 * H}) if round_ else dict(k={}, n={})
    for a, P_, left in (("k", K, 1), ("n", N, 2)):
        n = len(P_); at = np.array(P_); cut = [r[a].get(i, 0) for i in range(n)]; far = [float(np.hypot(*(at[(i + 1) % n] - at[i]))) for i in range(n)]; cut = [c * min(1, *(.8 * far[k] / max(cut[k] + cut[(k + 1) % n], 1e-9) for k in (i - 1, i))) for i, c in enumerate(cut)]; on = lambda i, j: (at[i] + cut[i] * (at[j] - at[i]) / np.hypot(*(at[j] - at[i]))).tolist()
        for i in range(n):
            j = (i + 1) % n; s.append((f"{a}{i}", [on(i, j), on(j, i)], left, 0))
            if cut[j]: s.append((f"{a}{i}", [on(j, i), P_[j], on(j, (j + 1) % n)], left, 0, cut[j] / 3))
    v = go; j = job(s, [("r1", mat(E=E, nu=.35)), ("r2", mat())], [dict(kind="fixed", edges=["n2"]), dict(kind="displacement", edges=["k5"], ux=["*", v, T], uy=0)], [P("Rx", "edge", "Rx", agg="total", edges=["k5"])], "strain", 10.0, h, dict(structure=True, largeDeflection=True), contacts=[touch(["k0", "k1", "k2", "k3", "n0", "n1", "n3"], mu)], time=dict(end=1.0, frames=frames, stops=[]))
    I = th ** 3 / 12 * 1e-9 * 10e-3; l = L * 1e-3; k = 3 * E / (1 - .35 ** 2) * I / l ** 3; F = k * lift * 1e-3; return j, dict(side=F, says=f"{'rounded' if round_ else 'sharp'}, arm {L:.0f} by {th:.1f} mm, {math.degrees(w):.0f} degrees, friction {mu}")
def rides(seed, n=24):
    """The same ride looked at n and 2 n times must push equally hard at the moments both have, allowing for one moment more or less, press as hard as the theory of beams says, and not at all once it has snapped in. The picture must agree: no stress left in it then."""
    o = []
    for f in (n, 2 * n): j, e = anyhook(seed, f); q = solve(j); o.append((np.array(q["meta"]["series"]["Rx"]["v"], float), np.array([abs(c[0].get("F", [0, 0])[1]) for c in q["meta"]["contacts"]]))); A = q["arrays"]; drawn = float(max(np.nanmax(A["svm"]), np.nanmax(A["~svm"].reshape(f + 1, -1)[-1])) / np.nanmax(A["~svm"]))
    (a, fa), (b, fb) = o; k = np.arange(len(a)) * 2; near = np.stack([b[np.clip(k + s, 0, len(b) - 1)] for s in (-1, 0, 1)]); top = max(np.abs(a).max(), np.abs(b).max()); off = np.maximum(np.maximum(near.min(0) - a, a - near.max(0)), 0)
    return dict(e, few=a, many=b, apart=float(off.max() / top), press=float(np.median(fb[fb > 0])) / e["side"], end=float(np.abs(b[-2:]).max() / top), drawn=drawn)
# ---- tests
@test
def rolls():
    for name, fine, kw in (("cylinder", .02, {}), ("cylinder, large movements", .02, dict(big=True)), ("cylinder on something ten times stiffer", .03, dict(P1=1e6, E2=2e12)), ("ball", .03, dict(P1=500, mode="axi"))):
        P1 = kw.get("P1", 2e5); a, p0 = byhertz(P1, E2=kw.get("E2", 200e9), ball="mode" in kw); o = solve(hertz(fine=fine, **kw)); c = o["c"][0]; k = o["run"].contact; x = k.xl[:k.nl, 0] * 1e3; e = p0 * np.sqrt(np.maximum(1 - (x / a) ** 2, 0)); e = np.abs(k.lam[:k.nl, 0] - e)[np.abs(np.abs(x) - a) > 1.5 * fine].max() / p0
        show(name, [("highest pressure, MPa", c["pmax"] / 1e6, p0 / 1e6, .015), ("half width, mm", c["length"], a, .35 * fine / a), ("force, N", abs(c["F"][1]), P1 * (1 if "mode" in kw else .5), 1e-6), ("pressure anywhere but at the rim, part of the highest", 1 + e, 1, .025), ("measured", o["v"]["pm"], c["pmax"], 1e-9)])
@test
def shrunk():
    for name, kw in (("thin", {}), ("long", dict(mode="strain")), ("round about an axis", dict(mode="axi")), ("with friction", dict(mu=.2)), ("large movements", dict(big=True)), ("shaft that grows with heat", dict(d=-.02, grow=100.0))):
        o = solve(fit(**kw)); k = o["run"].contact; e = bylame(kw.get("d", .02) + (.024 if "grow" in kw else 0), kw.get("mode", "stress")); show(f"press fit, {name}", [("least pressure, MPa", k.lam[:k.nl, 0].min() / 1e6, e / 1e6, .012), ("highest", k.lam[:k.nl, 0].max() / 1e6, e / 1e6, .012)] if kw.get("mode") != "axi" and "grow" not in kw else [("pressure, MPa", o["c"][0]["pmax"] / 1e6, e / 1e6, .012)])
    o = solve(fit(d=-.02, grow=100.0, over=True)); p = [q[0].get("pmax", 0) / 1e6 for q in o["meta"]["contacts"]]; show("it closes its play and then presses, over time", [(f"at {i / 10} s, MPa", p[i], bylame(.024 * i / 10 - .02) / 1e6, .012) for i in (5, 8, 9, 10)])
@test
def refined():
    j = fit(mu=.2); j["mesh"]["adapt"] = 2; o = solve(j); show("press fit on a mesh that refines itself", [("pressure, MPa", o["c"][0]["pmax"] / 1e6, bylame(.02) / 1e6, .006)]); holds("the mesh was refined", len(o["meta"]["adapt"]) == 3)
@test
def pulled():
    """What a magnet or a voltage pulls with arrives at the place where the parts then touch, across a gap that closes."""
    import magnets as g
    for what in ("magnetic", "static"):
        G = [("r1", g.STEEL), ("r2", g.STEEL)] if what == "static" else [("r1", dict(g.STEEL)), ("r2", dict(g.STEEL)), ("r3", g.COPPER), ("r4", g.COPPER)]
        s = g.box("k", -20, -10, 20, 0) + g.box("p", -19, .3, 21, 8, 2) if what == "static" else cases.poly([[-20, -30], [20, -30], [20, 0], [10, 0], [10, -20], [-10, -20], [-10, 0], [-20, 0]], ["k0", "k1", "k2", "k3", "k4", "k5", "k2", "k7"]) + g.box("p", -20, .3, 20, 10, 2) + g.box("c", -30, -15, -22, -8, 3) + g.box("d", 22, -15, 30, -8, 4)
        j = cases.job(s, G, [dict(kind="fixed", edges=["k0"] + (["c0", "d0"] if what == "magnetic" else [])), dict(kind="roller", edges=["p1"])], [], "strain", 10.0, 3, {what: True, "structure": True}, contacts=[touch(["k2", "p0"], 0)], **(dict(magnetics=dict(coils=[g.coil(3000, ("r3", 1), ("r4", -1))], magnets={}, outside=[0, 0])) if what == "magnetic" else dict(electrostatics=dict(electrodes=[dict(id="a", regions=["r1"], edges=[], U=0), dict(id="b", regions=["r2"], edges=[], U=2000)], charges=[], films=[], outside=[0, 0]))))
        o = solve(j); c = o["c"][0]; b = o["meta"]["balance"]["force"]; F = sum(q["Fy"] for q in o["meta"][what]["bodies"] if q["regions"] == ["r2"]); show(f"{what} pull closes a gap", [("force where they touch, N", c["F"][1], F, .02), ("what the support holds, N", b["reaction"][1], -b["applied"][1], 1e-4)])
@test
def sharpens():
    """A mesh with a single element where the parts touch gets finer there, and only there, until the pressure can be trusted."""
    a, p0 = byhertz(2e5)
    for fine in (.25, .8):
        j = hertz(fine=fine); j["mesh"]["touch"] = 3 if fine < .5 else 5; o = solve(j); n = [q["dofs"] for q in o["meta"]["adapt"]]; show(f"cylinder on a block, elements of {fine} mm where they touch {2 * a:.2f} mm wide", [("highest pressure, MPa", o["c"][0]["pmax"] / 1e6, p0 / 1e6, .015)]); holds("only the touching part got finer", n[-1] < 1.6 * n[0], f"{n[0]} to {n[-1]} unknowns")
@test
def partly():
    """Pressed, then pushed sideways: a rim slips around a middle that sticks. Cattaneo 1938, for two parts of the same material."""
    mu = .3; j = hertz(fine=.02, half=False, mu=mu); j["bcs"] = [dict(kind="fixed", edges=["pb"]), dict(kind="displacement", edges=["top"], ux=["*", .0015, ["call", "max", 0, ["-", T, 1]]], uy=["*", -.006, ["call", "min", 1, T]])]; j["time"] = dict(end=2.0, frames=10, stops=[1.0])
    o = solve(j); c = o["c"][0]; k = o["run"].contact; N, Q = abs(c["F"][1]), abs(c["F"][0]); a, p0 = byhertz(N); s = a * math.sqrt(1 - Q / mu / N); x = k.xl[:k.nl, 0] * 1e3; f = lambda b: np.sqrt(np.maximum(1 - (x / b) ** 2, 0)); e = mu * p0 * (f(a) - s / a * f(s)); far = np.minimum(abs(abs(x) - a), abs(abs(x) - s)) > .06
    holds("partial slip: part of it sticks", .2 < s / a < .9, f"half width that sticks {s:.3g} of {a:.3g} mm"); show("partial slip", [("rubbing away from the two borders, part of the highest", 1 + np.abs(np.abs(k.lam[:k.nl, 1]) - e)[far].max() / mu / p0, 1, .03)])
    st = k.state[:k.nl]; stuck = np.abs(x)[st == 1]; show("partial slip", [("half width that sticks, mm", stuck.max(), s, .06 / s)])
@test
def friction():
    o = solve(blocks(Fx=500)); c = o["c"][0]; show("a block pushed with less than friction holds", [("push passed on, N", abs(c["F"][0]), 500, 1e-6), ("weight passed on", abs(c["F"][1]), 4000, 1e-6)])
    told("pushed with more", "contact", blocks(Fx=1300)); told("nothing opposes it at all", "contact", blocks(mu=0, Fx=5))
    o = solve(blocks(Fx=1150)); show("just below the limit it still holds", [("push passed on, N", abs(o["c"][0]["F"][0]), 1150, 1e-6)])
@test
def bent():
    """A cantilever on a stop. The stop's near edge carries it, so beam theory with shear gives the force."""
    E, I, l, a, F, g = 200e9, 10e-3 * 5e-3 ** 3 / 12, .1, .08, 200.0, .5e-3; GA = 5 / 6 * 10e-3 * 5e-3 * E / 2.6; w = lambda x, f, at: f * (x * x * (3 * at - x) / 6 / E / I + x / GA) if x <= at else f * (at * at * (3 * x - at) / 6 / E / I + at / GA)
    def push(at): return (w(at, F, l) - g) / w(at, 1, at)
    o = solve(stop()); c = o["c"][0]; show("cantilever on a stop", [("force on the stop, N", c["squeeze"], push(.09), .02)]); print("         (carried by the stop's far edge; by its near edge it would be %.4g N)" % push(.08))
FORMS = {"a thousandth of the size": dict(s=1e-3), "a thousand times the size": dict(s=1e3), "turned by 37 degrees": dict(ang=.6458), "upside down": dict(ang=PI), "mirrored": dict(flip=True), "rubber instead of steel": dict(E=1e-5), "drawn in another order": dict(swap=True), "a hundredth as thick": dict(tk=.01)}
def form(j, ang=0.0, s=1.0, flip=False, E=1.0, swap=False, tk=1.0):
    """The same problem: turned, scaled, mirrored, made of something E times as stiff, drawn in another order, or thinner."""
    j = copy.deepcopy(j); c, d = math.cos(ang), math.sin(ang)
    def go(q, k): x, y = q; x = -x if flip else x; return [k * (c * x - d * y), k * (d * x + c * y)]
    for q in j["segs"]:
        q["pts"] = [go(z, s) for z in q["pts"]]; q["h"] = q["h"] and q["h"] * s
        if flip: q["left"], q["right"] = q["right"], q["left"]
    j["mesh"]["h"] *= s; j["thickness"] *= tk
    if swap: j["segs"] = j["segs"][::-1]; j["bcs"] = j["bcs"][::-1]
    for r in j["domains"]: r["mat"]["E"] *= E
    for b in j["bcs"]:
        if b["kind"] == "force": b["Fx"], b["Fy"] = go((b["Fx"], b["Fy"]), s * E * tk)
        if b["kind"] == "pressure": b["p"] *= E
    for k in j["contacts"]: k["gap"] *= s
    return j
@test
def forms():
    """The answer may not depend on how a problem is written down."""
    for name, make, tol in (("stop", stop, 1e-3), ("pin", pin, 1e-3), ("pin with friction, large movements", lambda: pin(mu=.3, big=True), 2e-3), ("blocks", lambda: blocks(Fx=500), 1e-2), ("press fit", lambda: fit(mu=.2), 1e-2)):
        def get(o, kw): c = o["c"][0]; s, e, t = kw.get("s", 1), kw.get("E", 1), kw.get("tk", 1); a = o["run"].arr; return np.array([np.nanmax(np.hypot(a["ux"], a["uy"])) * 1e3 / s, c["squeeze"] / s / e / t, c["force"] / s / e / t])
        base = get(solve(make()), {}); worst = (0, "")
        for n, kw in FORMS.items():
            v = get(solve(form(make(), **kw)), kw); e = np.abs(v - base) / np.array([base[0], base[1], base[1]]); worst = max(worst, (float(e.max()), n))
        holds(f"{name}, in {len(FORMS)} other forms", worst[0] < tol, f"differs by at most {100 * worst[0]:.2g} % ({worst[1]})")
@test
def hook():
    o = solve(snap()); t = np.array(o["meta"]["clock"]["times"]); f = np.array(o["meta"]["series"]["Rx"]["v"]); up = f[(t > .1) & (t < .5)]; back = f[t > 1.6]
    EI = 2e9 / (1 - .35 ** 2) * 10e-3 * 2e-3 ** 3 / 12; l = .032; lift = .0018; side = 3 * EI * lift / l ** 3; w = math.radians(45); e = side * (math.sin(w) + .2 * math.cos(w)) / (math.cos(w) - .2 * math.sin(w))
    show("snap hook, a straight arm with 45 degrees and friction 0.2", [("hardest push, N", np.abs(f).max(), e, .15)]); holds("past the nose it is free again", np.abs(back).max() < .02 * np.abs(f).max(), f"{np.abs(back).max():.2g} N left")
@test
def snaps():
    for s in (0, 1, 4, 8, 13, 14):
        r = rides(s); holds(f"hook {s}, {r['says']}", r["apart"] < .02 and .75 < r["press"] < 1.25 and r["end"] < 1e-6 and r["drawn"] < 1e-5, f"presses {r['press']:.2f} times as hard as the theory of beams says; looked at twice as often it differs by {100 * r['apart']:.2g} %; free once it is in")
@test
def loose():
    """Parts that nothing but contact holds."""
    for name, seeds in (("a disc, a pin, a stack, a ring, a punch, a wedge and a bar over stops", range(1000, 1007)), ("the same kinds, different sizes and loads", range(1021, 1028))):
        for s in seeds: j = lumps.make(s); wrong, d = lumps.check(j); holds(f"{j['kind']} {s}", not wrong, wrong or f"off balance by {d['off']:.1e}, sinks in by {100 * d['sunk']:.2g} % of the movement, {d['seconds']:.1f} s")
    for s in (204, 209, 1006, 1064, 1100, 5021, 5038, 5175): wrong, d = lumps.check(lumps.lump(s)); holds(f"lump {s}", not wrong, wrong or f"off balance by {d['off']:.1e}, sinks in by {100 * d['sunk']:.2g} % of the movement, {d['seconds']:.1f} s")
@test
def wet():
    """A flap in a channel that the flow pushes on a stop: the push of the fluid has to arrive at the supports. At the foot of the flap one point belongs to the channel as well."""
    w = dict(kind="fluid", rho=1000.0, mu=1e-2, k=.6, cp=4180.0, beta=0.0)
    s = [("in", [[0, 20], [0, 0]], 1, 0), ("wa", [[0, 0], [40, 0]], 1, 0), ("fl", [[40, 0], [40, 12]], 1, 2), ("ft", [[40, 12], [41, 12]], 1, 2), ("fr", [[41, 12], [41, 6]], 1, 2), ("to", [[41, 6], [41, 4]], 3, 2), ("fr2", [[41, 4], [41, 0]], 1, 2), ("fb", [[40, 0], [41, 0]], 2, 0), ("wb", [[41, 0], [100, 0]], 1, 0), ("ou", [[100, 0], [100, 20]], 1, 0), ("wt", [[100, 20], [0, 20]], 1, 0), ("st", [[41, 6], [60, 6]], 1, 3), ("se", [[60, 6], [60, 4]], 1, 3), ("sl", [[60, 4], [41, 4]], 1, 3)]
    j = job(s, [("r1", w), ("r2", mat(E=5e6)), ("r3", mat())], [dict(kind="inlet", edges=["in"], U=.05, T=20.0, profile="uniform"), dict(kind="outlet", edges=["ou"], p=0.0), dict(kind="fixed", edges=["fb", "se"])], [P("D", "edge", "Fx", agg="total", edges=["fl", "ft", "fr", "fr2", "st", "se", "sl"]), P("R", "edge", "Rx", agg="total", edges=["fb", "se"])], "strain", 1000.0, 3.0, dict(structure=True, flow=True), contacts=[touch(["to"])])
    o = solve(j); show("the drag of a flap on a stop", [("at the supports, N", -o["v"]["R"], o["v"]["D"], 1e-5)]); holds("the stop takes some of it", -o["c"][0]["F"][0] > .1 * o["v"]["D"], f"{-o['c'][0]['F'][0]:.3g} of {o['v']['D']:.3g} N")
@test
def light():
    """A loose part must find its place under any load, however small, and when the load starts from nothing."""
    for F in (5e-3, 5.0): o = solve(pin(F=F)); show(f"a loose pin pulled with {F:g} N", [("held with, N", -o["v"]["Ry"], F, 1e-5)])
    j = pin(F=["*", 5000.0, T]); j["time"] = dict(end=1.0, frames=5, stops=[]); o = solve(j); t = o["meta"]["clock"]["times"]; R = o["meta"]["series"]["Ry"]["v"]; show("a loose pin, load from nothing up", [(f"held with after {a:g} s, N", -b, 5000 * a, 1e-5) for a, b in zip(t[1:], R[1:])])
@test
def growing():
    """The pull of a coil whose current grows evenly goes with its square, at every moment."""
    import magnets as g
    def pot(I, time=None):
        V = lambda a, b: [list(a), list(b)]; s = [(n, V(a, b), l, r) for n, a, b, l, r in (("b", (0, -5), (30, -5), 1, 0), ("b", (30, -5), (30, 0), 1, 0), ("b", (30, 0), (28, 0), 1, 0), ("j", (28, 0), (24, 0), 1, 3), ("b", (24, 0), (0, 0), 1, 0), ("ax", (0, 0), (0, -5), 1, 0), ("o", (28, 0), (28, 12), 3, 0), ("k", (28, 12), (24, 12), 3, 0), ("o", (24, 12), (24, 0), 3, 0),
            ("p", (30, 12.05), (30, 16), 4, 0), ("p", (30, 16), (0, 16), 4, 0), ("ax", (0, 16), (0, 12.05), 4, 0), ("p", (0, 12.05), (24, 12.05), 4, 0), ("k2", (24, 12.05), (28, 12.05), 4, 0), ("p", (28, 12.05), (30, 12.05), 4, 0))] + g.box("c", 10, 2, 16, 8, 2)
        steel = dict(kind="solid", E=205e9, nu=.29, mur=1000, k=50, rho=7850, cp=460, alpha=0); cu = dict(kind="solid", E=120e9, nu=.34, k=400, rho=8900, cp=385, alpha=0)
        j = job(s, [("r1", steel), ("r2", cu), ("r3", dict(cu, E=70e9)), ("r4", steel)], [dict(kind="fixed", edges=["b", "c0", "c1", "c2", "c3"])], [P("q", "contact", "squeeze", of="k1")], "axi", 1.0, 2, dict(magnetic=True, structure=True), magnetics=dict(coils=[dict(id="k", N=100, I=I, fill=.6, parts=[dict(region="r2", way=1)])], magnets={}, outside=[0, 0]), contacts=[dict(id="k1", edges=["k", "k2"], mu=0.0)])
        if time: j["time"] = time
        return j
    full = solve(pot(20.0))["v"]["q"]; o = solve(pot(["*", 20.0, T], dict(end=1.0, frames=4, stops=[]))); show("a plate pulled on a ring by a growing current", [(f"pressed with after {a:g} s, N", b, full * a * a, 2e-3) for a, b in zip(o["meta"]["clock"]["times"][1:], o["meta"]["series"]["q"]["v"][1:])])
@test
def refuses():
    j = blocks(); j["modes"] = dict(freq=True, buckling=False, count=3); told("natural frequencies", "contact", j)
    j = blocks(); j["time"] = dict(end=1.0, frames=5, stops=[], inertia=True, damping=0.0); j["domains"][0]["mat"]["rho"] = 7800; told("parts that swing", "contact", j)
    j = blocks(); j["bcs"] = [b for b in j["bcs"] if b["kind"] != "fixed"]; told("nothing holds any of it", "unsupported", j)

if __name__ == "__main__":
    want = sys.argv[1:]
    for n, f in TESTS.items():
        if not want or any(w in n for w in want): print(n); f()
    print("problems:", bad); sys.exit(bad > 0)
