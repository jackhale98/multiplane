"""Metal that yields, hardens, and keeps part of its bend and some stress when the load is gone.
References: the pull test itself, bending theory, thick tubes, slip lines, plastic hinges, sums by hand, one mass on one spring, and the Brinell hardness on data sheets.
Random parts against CalculiX are in test/compare_ccx.py yield.   python test/yielding.py [part of a name]"""
import sys, os, math, copy, importlib.util; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H_, "..", "py"), H_]
import numpy as np, engine, cases, fast
from cases import job, mat, P, arc, poly
q = importlib.util.spec_from_file_location("touching", os.path.join(H_, "contact.py")); touching = importlib.util.module_from_spec(q); q.loader.exec_module(touching)
HARD6061 = [[0, 1], [.001, 1.01083], [.004, 1.03703], [.012, 1.0833], [.03, 1.1422], [.0721, 1.21304], [.16, 1.28686], [.37, 1.37236], [1, 1.48307]]      # from a tensile strength of 310 MPa at a stretch of 8 %
TESTS = {}; bad = 0; PI = math.pi; T = ["var", "t"]; E, SY = 200e9, 250e6; FLAT = [[0, 1]]

def test(f): TESTS[f.__name__] = f; return f
def show(name, rows):      # rows: what, value, reference, how far off it may be (as a part of the reference, or absolute where that is zero)
    global bad
    for what, v, ref, tol in rows:
        e = abs(v - ref) / (abs(ref) or 1) if v is not None else math.inf; ok = e <= tol; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {name}: {what} {'nothing' if v is None else format(v, '.6g')}, expected {ref:.6g}, off by {100 * e:.2g} %")
def holds(name, ok, note=""): global bad; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {name} {note}")
def metal(hard=FLAT, shift=0, sy=SY, **k): m = mat(E=E); m.update({"yield": sy, "hard": hard, "shift": shift, **k}); return m
def on(big=False, **k): return dict(structure=True, yields=True, largeDeflection=big, **k)
def solve(j): o = engine.solve(j); m = o["meta"]; o["v"] = {p["id"]: p.get("value", p.get("error")) for p in m["probes"]}; o["s"] = {k: s["v"] for k, s in m["series"].items()} if m.get("series") else {}; o["p"] = m.get("path"); o["t"] = m["clock"]["times"] if m.get("clock") else None; return o

# ---- parts
CURVE = [[0, 1], [.02, 1.2], [.1, 1.6], [.5, 2.4], [2, 3]]
def pulled(mode, big, u, L=100, H=20):
    """A bar pulled longer by u mm."""
    a = mode == "axi"; s = poly([[0, 0], [H, 0], [H, L], [0, L]] if a else [[0, 0], [L, 0], [L, H], [0, H]], ["bot", "right", "top", "left"])
    b = [dict(kind="roller", edges=["bot"]), dict(kind="displacement", edges=["top"], ux=None, uy=u)] if a else [dict(kind="roller", edges=["left", "bot"]), dict(kind="displacement", edges=["right"], ux=u, uy=None)]
    return job(s, [("r1", metal(CURVE))], b, [P("F", "edge", "Ry" if a else "Rx", agg="total", edges=["bot" if a else "left"]), P("ep", "region", "ep", agg="max", regions=["r1"])], mode, 10.0, 10, on(big))
def bypull(mode, big, u, L=100, H=20, nu=.3):      # the force, from the curve alone
    lam = 1 + u / L; e = math.log(lam) if big else u / L; k = 2 / math.sqrt(3) if mode == "strain" else 1; X, Y = np.array(CURVE).T; El = E / (1 - nu ** 2) if mode == "strain" else E; lo, hi = 0.0, 3.0
    for _ in range(80):      # stress by the curve after p, and the stretch that goes with it
        p = (lo + hi) / 2; s = k * SY * np.interp(p, X, Y); lo, hi = (p, hi) if s / El + p / k < e else (lo, p)
    return s * (PI * H * H if mode == "axi" else H * 10) * 1e-6 / (lam if big else 1), p
def bent(k, go="off", steps=16, big=False):
    """A strip bent by a couple to k times the curve at which it starts to yield."""
    L, H = 100, 10; kap = k * 2 * SY / E / (H * 1e-3)
    return job(poly([[0, 0], [L, 0], [L, H], [0, H]], ["bot", "right", "top", "left"]), [("r1", metal())], [dict(kind="roller", edges=["left"]), dict(kind="displacement", edges=[], points=[[0, H / 2]], ux=None, uy=0.0), dict(kind="displacement", edges=["right"], ux=["*", -kap * L * 1e-3, ["-", ["var", "y"], H / 2]], uy=None)],
               [P("sx", "point", "sxx", x=50, y=H), P("uy", "point", "uy", x=L, y=H / 2), P("soaked", "whole", "soaked"), P("first", "whole", "first")], "stress", 10.0, 2.5, on(big), path=dict(go=go, steps=steps))
def tube(mode, p, h, go="up", a=50, b=100):
    if mode == "strain": s = [("bot", [[a, 0], [b, 0]], 1, 0)] + [("out", q, 1, 0) for q in arc((0, 0), b, 0, PI / 2)] + [("top", [[0, b], [0, a]], 1, 0)] + [("in", q, 1, 0) for q in arc((0, 0), a, PI / 2, 0)]
    else: s = poly([[a, 0], [b, 0], [b, 20], [a, 20]], ["bot", "out", "top", "in"])
    return job(s, [("r1", metal())], [dict(kind="roller", edges=["bot", "top"]), dict(kind="pressure", edges=["in"], p=p)], [P("u", "edge", "umag" if mode == "strain" else "ux", agg="avg", edges=["out"])], mode, 1000.0, h, on(), path=dict(go=go, steps=12))
def notched(mode, h, W=20., L=40., a=12.):
    """A strip cut in from both sides, a quarter of it. The load: the yield strength over what is left."""
    return job([("lig", [[0, 0], [W - a, 0]], 1, 0, h / 6), ("crack", [[W - a, 0], [W, 0]], 1, 0, h / 3), ("r", [[W, 0], [W, L]], 1, 0), ("top", [[W, L], [0, L]], 1, 0), ("sym", [[0, L], [0, 0]], 1, 0)], [("r1", metal())],
               [dict(kind="roller", edges=["lig", "sym"]), dict(kind="traction", edges=["top"], tx=0, ty=SY * (W - a) / W)], [], mode, 10.0, h, on(), path=dict(go="limit", steps=12))
def portal(V, F, L=300, H=200, w=6, go="limit", big=False):
    """A frame on two fixed feet. L and H between the middles of its bars. V on the middle of the beam, F from the side."""
    h, n = w / 2, 5; Q = [[-h, 0], [-h, H - h], [-h, H + h], [L / 2 - n, H + h], [L / 2 + n, H + h], [L + h, H + h], [L + h, 0], [L - h, 0], [L - h, H - h], [h, H - h], [h, 0]]; N = ["o", "push", "o1", "down", "o2", "o3", "foot", "i1", "i2", "i3", "foot"]
    return job([(k, p, 0, 1) for k, p, _, _ in poly(Q, N)], [("r1", metal())], [dict(kind="fixed", edges=["foot"]), dict(kind="force", edges=["down"], Fx=0, Fy=-V), dict(kind="force", edges=["push"], Fx=F, Fy=0)], [], "stress", 10.0, 3, on(big), path=dict(go=go, steps=12))
def bar(sig=None, end=4.0, hard=FLAT, shift=0, frames=16, stops=[], **k):
    """A bar of 20 x 10 mm, pulled at its end."""
    m = metal(hard, shift, **k); j = job(poly([[0, 0], [20, 0], [20, 10], [0, 10]], ["b", "r", "t", "l"]), [("r1", m)], [dict(kind="roller", edges=["l", "b"])] + ([dict(kind="traction", edges=["r"], tx=sig, ty=0)] if sig else []),
        [P("e", "edge", "ux", agg="avg", edges=["r"]), P("ep", "region", "ep", agg="max", regions=["r1"]), P("s", "region", "sxx", agg="avg", regions=["r1"]), P("w", "whole", "soaked")], "stress", 10.0, 5, on()); j["time"] = dict(end=end, frames=frames, stops=stops); return j
def pressed(over):
    """A hard ram comes down on a bar and leaves again."""
    s = poly([[0, 0], [20, 0], [20, 10], [0, 10]], ["b", "rr", "t", "l"]) + poly([[0, 10.1], [20, 10.1], [20, 14.1], [0, 14.1]], ["ub", "ur", "ut", "ul"], 2); F = 1.2 * SY * 20e-3 * 10e-3
    j = job(s, [("r1", metal([[0, 1], [1, 5]])), ("r2", mat(E=100 * E, nu=0.0))], [dict(kind="roller", edges=["l", "ul", "b"]), dict(kind="force", edges=["ut"], Fx=0, Fy=["*", -F, ["call", "min", T, ["-", 2.0, T]]] if over else -F)],
            [P("top", "edge", "uy", agg="avg", edges=["t"]), P("q", "contact", "squeeze", of="k"), P("w", "whole", "soaked")], "stress", 10.0, 4, on(), contacts=[dict(id="k", edges=["t", "ub"], mu=0.0, gap=0)])
    if over: j["time"] = dict(end=2.0, frames=8, stops=[1.0])
    else: j["path"] = dict(go="off", steps=8)
    return j, F
def swung(ratio, big, periods=1.0, frames=60, L=100., H=10., B=20.):
    """A heavy block on a light bar, the load put on at once: one mass on one spring that yields."""
    m = metal(); m.update(nu=0.0, rho=1e-3); w = mat(E=50 * E, nu=0.0, rho=1e6); A = H * 10e-6; k = E * A / (L * 1e-3); T0 = 2 * PI * math.sqrt(1e6 * B * H * 1e-8 / k)
    j = job([("l", [[0, 0], [0, H]], 0, 1), ("b", [[0, 0], [L, 0]], 1, 0), ("t", [[0, H], [L, H]], 0, 1), ("m", [[L, 0], [L, H]], 1, 2), ("b", [[L, 0], [L + B, 0]], 2, 0), ("r", [[L + B, 0], [L + B, H]], 2, 0), ("t", [[L, H], [L + B, H]], 0, 2)], [("r1", m), ("r2", w)],
            [dict(kind="roller", edges=["l", "b"]), dict(kind="force", edges=["r"], Fx=ratio * SY * A, Fy=0)], [P("x", "edge", "ux", agg="avg", edges=["m"]), P("w", "whole", "soaked")], "stress", 10.0, 10, on(big)); j["time"] = dict(end=periods * T0, frames=frames, stops=[], inertia=True, damping=0.0); return j, SY / E * L * 1e-3, T0, A

# ---- tests
@test
def pulling():
    for mode in ("stress", "strain", "axi"):
        for big in (False, True):
            for u in ((1.0,) if not big else (1.0, 30.0)): o = solve(pulled(mode, big, u)); F, p = bypull(mode, big, u); show(f"a bar pulled {u:g} %, {mode}, {'large' if big else 'small'} movement", [("force, N", abs(o["v"]["F"]), F, 2e-3), ("stretched for good", o["v"]["ep"], p, 1e-2 if mode == "strain" else 1e-6)])      # held flat, the first bit of flow is not quite pure shear: the sum by hand leaves that out
@test
def bending():
    for k in (.5, 2.0, 5.0):
        o = solve(bent(k)); i = o["p"]["full"]; M = 1 - 1 / (3 * k * k) if k > 1 else 2 * k / 3; ky = 2 * SY / E / .01; full = k * ky * .1 ** 2 / 2; left = (k * ky - 1.5 * M * ky) * .1 ** 2 / 2; face = 1.5 * M * SY - min(k, 1) * SY
        show(f"a strip bent to {k:g} times its elastic limit", [("bend with the load on, m", o["s"]["uy"][i], full, 6e-3), ("bend that stays, m", o["s"]["uy"][-1], left if k > 1 else 0, 6e-3 if k > 1 else 1e-9), ("stress left at the face, Pa", o["s"]["sx"][-1], face if k > 1 else 0, .04 if k > 1 else 1e3)] + ([("starts to yield at, share of the load", o["p"]["reach"], 1 / k, .02)] if k > 1 else []))
@test
def grazing():
    """Only the outermost skin gets to its strength, thinner than any point where the metal is followed. It counts all the same: neither "nothing yields" nor made-up stretch."""
    for k in (.98, 1.04, 1.3):
        for what in ("loads", "over time"):
            j = bent(k, "up")
            if what == "over time": del j["path"]; ux = j["bcs"][2]["ux"]; j["bcs"][2]["ux"] = ["*", ux, ["call", "min", T, 1]]; j["time"] = dict(end=2.0, frames=8, stops=[1.0])
            o = solve(j); p, y = o["p"], (o["p"].get("skim") or [0, 5])[1]; got = "worst" if p["worst"] else "skim" if p.get("skim") else "none"; holds(f"a strip bent to {k:g} times its elastic limit, {what}: {dict(none='nothing yields', skim='only the skin does', worst='it stretches for good')[got]}", got == ("none" if k < 1 else "skim" if k < 1.1 else "worst") and (got != "skim" or abs(y - 5) > 3.3), p.get("skim") or "")
@test
def twoways():
    """A thin plate pulled along and squeezed or pulled across at the same time, by the flow rule. Then a thin ring, once as a thin plate and once as a round part: two ways to the same answer."""
    for a in (-1.0, -.4, .5, 1.0):
        s = poly([[0, 0], [30, 0], [30, 20], [0, 20]], ["b", "r", "t", "l"]); eq = math.sqrt(1 - a + a * a); S = 1.3 * SY / eq; ep = 9 * .3 * SY / E; f = ep / (1.3 * SY); H = [[0, 1], [1, 1 + E / SY / 9]]
        o = solve(job(s, [("r1", metal(H))], [dict(kind="roller", edges=["b", "l"]), dict(kind="traction", edges=["r"], tx=S, ty=0), dict(kind="traction", edges=["t"], tx=0, ty=a * S)], [P("x", "edge", "ux", agg="avg", edges=["r"]), P("y", "edge", "uy", agg="avg", edges=["t"]), P("ep", "region", "ep", agg="max", regions=["r1"])], "stress", 10.0, 6, on(), path=dict(go="up", steps=5)))
        show(f"a thin plate pulled along, {a:g} times as much across", [("gets longer, m", o["v"]["x"], .03 * (S * (1 - .3 * a) / E + f * S * (1 - a / 2)), 1e-6), ("and wider, m", o["v"]["y"] + 1, 1 + .02 * (S * (a - .3) / E + f * S * (a - .5)), 1e-9), ("stretched for good", o["v"]["ep"], ep, 1e-6)])
    for hard, name in ((FLAT, "that keeps its strength"), ([[0, 1], [1, 61]], "that hardens")):
        r, R, h, p = 20, 60, .5, (.75 if len(hard) == 1 else .95) * SY; v = []
        for mode in ("stress", "axi"):
            if mode == "axi": s = poly([[r, 0], [R, 0], [R, h], [r, h]], ["b", "out", "t", "in"]); held = ["b"]
            else: s = [("b", [[r, 0], [R, 0]], 1, 0), *[("out", q, 1, 0) for q in arc((0, 0), R, 0, PI / 2)], ("s", [[0, R], [0, r]], 1, 0), *[("in", q, 1, 0) for q in arc((0, 0), r, PI / 2, 0)]]; held = ["b", "s"]
            v.append(solve(job(s, [("r1", metal(hard))], [dict(kind="roller", edges=held), dict(kind="pressure", edges=["in"], p=p)], [P("i", "edge", "umag", agg="avg", edges=["in"]), P("o", "edge", "umag", agg="avg", edges=["out"])], mode, 10.0, .5 if mode == "axi" else 1.5, on(), path=dict(go="up", steps=10))))
        show(f"a thin ring of metal {name}, blown up", [("inside grows, m", v[0]["v"]["i"], v[1]["v"]["i"], 3e-3), ("outside grows, m", v[0]["v"]["o"], v[1]["v"]["o"], 3e-3), ("yields, share of it", v[0]["p"]["spread"], v[1]["p"]["spread"], .02)])
@test
def tubes():
    a, b = 50, 100; top = 2 / math.sqrt(3) * SY * math.log(b / a); lo, hi = a, b
    for _ in range(60): c = (lo + hi) / 2; lo, hi = (c, hi) if math.log(c / a) + .5 * (1 - c * c / b / b) < .75 * math.log(b / a) else (lo, c)
    for mode in ("strain", "axi"):
        o = solve(tube(mode, .75 * top, 5)); G = E / 2.6; m = o["run"].metal; show(f"a thick tube, partly yielded, {mode}", [("grows by, m", o["v"]["u"], SY / math.sqrt(3) * (c / 1e3) ** 2 / (2 * G * .1) * 1.4, 5e-3), ("yielded out to, mm", np.hypot(*m.P.T)[m.past[1] > 1e-9].max() * 1e3, c, .02)] if mode == "strain" else [("yielded out to, mm", m.P[:, 0][m.past[1] > 1e-9].max() * 1e3, c, .02)])
        o = solve(tube(mode, .5 * top, 10, "limit")); show(f"a thick tube, {mode}", [("gives way at, times the load", o["p"]["gives"], 2.0, 3e-3)])
@test
def limits():
    L, H, t = 100, 10, 10.
    o = solve(job(poly([[0, 0], [L, 0], [L, H], [0, H]], ["b", "r", "t", "l"]), [("r1", metal())], [dict(kind="fixed", edges=["l"]), dict(kind="force", edges=["r"], Fx=0, Fy=-SY * H * H / 4 * t * 1e-6 / L)], [], "stress", t, 2.5, on(), path=dict(go="limit", steps=12)))
    show("a bracket bent by its end", [("gives way at, times the hinge load", o["p"]["gives"], 1.0, .04)])
    for mode, ref in (("strain", 2 / math.sqrt(3) * (1 + math.log(.7 / .4))), ("stress", 2 / math.sqrt(3))): o = solve(notched(mode, 1.5)); show(f"a deeply notched strip, {mode}", [("carries, times strength over what is left", o["p"]["gives"], ref, .02)])      # cut in by .6 of the width: slip lines (Ewing and Hill), and a thin sheet (Ewing and Richards)
@test
def frames():
    M = SY * 6 ** 2 / 4 * 10 * 1e-6;      # what one hinge holds, N mm
    for name, V, F, ref in (("beam", 1.0, .1, 8 * M / 300), ("sway", .2, 1.0, 4 * M / 200), ("both", 1.0, .5, 6 * M / (150 + .5 * 200))):
        o = solve(portal(ref * V, ref * F)); show(f"a frame that folds, {name}", [("gives way at, times the hinge load", o["p"]["gives"], 1.0, .045)])
@test
def cycles():
    saw = ["*", 1.2 * SY, ["call", "sin", ["*", PI / 2, T]]]      # 1.2 times the strength, back and forth, with a hardening of 4 times the strength
    for shift, want in ((0.0, .05), (1.0, .05 + .1 + .1)):
        o = solve(bar(saw, 5.0, [[0, 1], [1, 5]], shift, 20)); i = o["t"].index(1.0); show(f"a bar pulled and pushed, {'the range moves along' if shift else 'the range grows'}", [("stretched for good at first", o["s"]["ep"][i], .05, 2e-3), ("in all, after pull, push and pull", o["s"]["ep"][-1], want, 5e-3)])
@test
def heat():
    al, dT = 12e-6, 300.0; j = bar(None, 2.0, frames=8, stops=[1.0], alpha=al, k=1e9); j["domains"][0]["mat"]["yield"] = ["*", SY, ["-", 1.0, ["*", .001, ["-", ["var", "T"], 20.0]]]]; j["physics"]["heat"] = True; j["Tref"] = 20.0
    j["bcs"] += [dict(id="x", kind="roller", edges=["r"]), dict(id="y", kind="temperature", edges=["l", "r", "t", "b"], T=["+", 20.0, ["*", dT, ["call", "min", T, ["-", 2.0, T]]]])]
    o = solve(j); hot = .7 * SY; ep = al * dT - hot / E; i = o["t"].index(1.0); show("a held bar, heated and cooled again", [("stress when hot, Pa", o["s"]["s"][i], -hot, 2e-3), ("squeezed for good", o["s"]["ep"][i], ep, 2e-3), ("stress when cold again, Pa", o["s"]["s"][-1], min(SY, ep * E), 2e-3)])
@test
def touch():
    for over in (False, True):
        j, F = pressed(over); o = solve(j); i = o["t"].index(1.0); show("a bar under a ram, " + ("over time" if over else "load on and off"), [("shorter with the load on, m", o["s"]["top"][i], -.01 * (1.2 * SY / E + .05), 2e-3), ("shorter for good, m", o["s"]["top"][-1], -.01 * .05, 2e-3), ("pressed with, N", o["s"]["q"][i], F, 1e-3), ("work soaked up, J", o["s"]["w"][-1], 2e-6 * (SY * .05 + 2 * SY * .05 ** 2), 1e-3)])
@test
def hardness():
    """500 kgf on a ball of 10 mm, pressed into 6061-T6: 95 on every data sheet, from its strengths alone."""
    j = touching.hertz(500 * 9.80665, 5.0, 210e9, 69e9, .33, .12, mode="axi", big=True); j["physics"]["yields"] = True; j["domains"][1]["mat"].update({"yield": 276e6, "hard": HARD6061, "shift": 0}); j["path"] = dict(go="up", steps=8)
    j["probes"] = [P("a", "contact", "length", of="k")]; d = 2 * solve(j)["v"]["a"]; show("a ball pressed into aluminium 6061-T6", [("Brinell hardness", 2 * 500 / (PI * 10 * (10 - math.sqrt(100 - d * d))), 95, .05)])
@test
def swings():
    f = .8
    for big in (False, True):
        j, xy, T0, A = swung(f, big); o = solve(j); x = np.array(o["s"]["x"]) / xy; t1 = math.acos(1 - 1 / f); v1 = f * math.sin(t1); t2 = t1 + v1 / (1 - f); xm = 1 + v1 * v1 / 2 / (1 - f); ex = []
        for s in np.array(o["t"]) * 2 * PI / T0: ex.append(f * (1 - math.cos(s)) if s < t1 else 1 + v1 * (s - t1) - (1 - f) / 2 * (s - t1) ** 2 if s < t2 else xm - (1 - f) + (1 - f) * math.cos(s - t2))
        show(f"a mass on a bar that yields, {'large' if big else 'small'} movement", [("farthest, times the elastic limit", x.max(), xm, .02 if big else .003), ("work soaked up, J", o["s"]["w"][-1], SY * A * xy * (xm - 1), .02 if big else .003)])      # a bar that gets longer gets thinner and gives in a little sooner
        holds("follows the exact curve", np.abs(x - np.array(ex)).max() < .03 * xm, f"within {np.abs(x - np.array(ex)).max() / xm:.2g} of the swing")
@test
def steps():
    """The answer must not hang on how many steps the load takes."""
    v = [solve(bent(3.0, steps=n, big=True)) for n in (6, 40)]; show("a strip bent in 6 and in 40 steps", [("bend that stays, m", v[0]["s"]["uy"][-1], v[1]["s"]["uy"][-1], 2e-3), ("work soaked up, J", v[0]["s"]["soaked"][-1], v[1]["s"]["soaked"][-1], 5e-3)])
@test
def tiny():
    """Metal a thousand times weaker moves a thousand times less, and then small and large movements must give the same answer. A lopsided part with a notch, put on and taken off."""
    for mode in ("stress", "strain", "axi"):
        x = 20 if mode == "axi" else 0; s = poly([[x, 0], [x + 30, 0], [x + 34, 8], [x + 40, 9], [x + 41, 0], [x + 80, 3], [x + 76, 25], [x, 25]], ["b", "n1", "n2", "n3", "b2", "en", "top", "root"]); v = []
        for big in (False, True): v.append(solve(job(s, [("r1", metal([[0, 1], [5e-5, 1.3], [5e-4, 1.7]], sy=SY / 1000))], [dict(kind="fixed", edges=["root"]), dict(kind="traction", edges=["en"], tx=.17 * SY / 1000, ty=.085 * SY / 1000)], [P("u", "edge", "umag", agg="max", edges=["en"])], mode, 10.0, 5, on(big), path=dict(go="off", steps=8))))
        a, b = v; i = a["p"]["full"]; holds(f"{mode}: carries the load and yields", a["p"]["gives"] is None and b["p"]["gives"] is None and a["p"]["spread"] > .1, f"in {100 * a['p']['spread']:.2g} % of it"); show(f"{mode}, small against large movement", [("moves with the load on, m", a["s"]["u"][i], b["s"]["u"][b["p"]["full"]], 2e-3), ("stays moved, m", a["s"]["u"][-1], b["s"]["u"][-1], 2e-3), ("yields, share of the part", a["p"]["spread"], b["p"]["spread"], 1e-2)])
@test
def slowly():
    """A load that grows from nothing over time and goes away again leaves the same bend as one that is put on and taken off."""
    for big in (False, True):
        s = poly([[0, 0], [100, 0], [100, 10], [0, 10]], ["b", "r", "t", "l"]); two = []
        for how in ("path", "time"):
            j = job(s, [("r1", metal([[0, 1], [1, 41]]))], [dict(kind="fixed", edges=["l"]), dict(kind="force", edges=["r"], Fx=0, Fy=-550 if how == "path" else ["*", -550, ["call", "min", T, ["-", 2, T]]])], [P("u", "edge", "umag", agg="max", edges=["r"])], "stress", 10.0, 3, on(big), **(dict(path=dict(go="off", steps=16)) if how == "path" else {}))
            if how == "time": j["time"] = dict(end=2.0, frames=32, stops=[1.0])
            two.append(solve(j)["s"]["u"])
        show(f"on and off again over time, {'large' if big else 'small'} movement", [("moves at most, m", max(two[1]), max(two[0]), 3e-3), ("stays moved, m", two[1][-1], two[0][-1], 3e-3)])
@test
def work():
    """What goes in, less what comes back, is soaked up by the metal or stays locked in it."""
    k = 3.0; o = solve(bent(k)); m = 1.5 * (1 - 1 / (3 * k * k)); y = (np.arange(4000) + .5) / 4000; left = np.clip(k * y, 0, 1) - m * y; unit = SY ** 2 / E * .01 * .01 * .1
    show("a strip bent and let go", [("work soaked up, J", o["s"]["soaked"][-1], unit * ((.5 + 1.5 * (k - 1) + .5 * (1 / k - 1) - m * m / 2) / 3 - (left ** 2).mean() / 2), .01)])

if __name__ == "__main__":
    want = sys.argv[1:]
    for n, f in TESTS.items():
        if not want or any(w in n for w in want): print(n); f()
    print("problems:", bad); sys.exit(bad > 0)
