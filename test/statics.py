"""Electric fields of electrodes and charge against textbook answers: capacitance, field, force, insulators, floating metal, alternating voltages, and what they do to heat and stress.
python test/statics.py [part of a name]"""
import sys, os, math; sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "py"), os.path.dirname(__file__)]
import numpy as np, engine, charges as ch, cases, fast
from cases import poly, mat, arc, P
E0 = ch.EPS0; bad = 0; TESTS = {}; PI = math.pi
METAL, PLASTIC = mat(sigma=3.5e7, k=200.0, E=70e9), mat(epsr=2.3, k=.3, E=1e9, nu=.4)

def test(f): TESTS[f.__name__] = f; return f
def ring(n, c, r, l, o, h=None): return [(n, q, l, o, h) for q in arc(c, r, 0, 2 * PI)]
def half(n, y, r, l, o, h=None): return [(n, q, l, o, h) for q in arc((0, y), r, -PI / 2, PI / 2)]
def box(n, x0, y0, x1, y1, l=1, o=0): return poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], [f"{n}{i}" for i in range(4)], l, o)
def tab(id, *regs, **k): return dict(id=id, regions=list(regs), **k)
def go(segs, regs, tabs=(), probes=(), bcs=(), mode="strain", h=5, depth=1000.0, physics={}, more={}, **k):
    o = engine.solve(cases.job(segs, regs, list(bcs), list(probes), mode, depth, h, {"static": True, **physics}, electrostatics=dict(electrodes=list(tabs), **more), **k)); o["v"] = {q["id"]: q.get("value", q.get("error")) for q in o["meta"]["probes"]}; o["s"] = o["meta"].get("static"); return o
def pt(id, qty, x, y): return P(id, "point", qty, x=x, y=y)
def reg(id, qty, *r, **k): return P(id, "region", qty, regions=list(r), agg=k.pop("agg", "total"), **k)
def show(name, rows):
    global bad; print(name)
    for lab, got, ref, tol in rows:
        if got is None or isinstance(got, str): bad += 1; print("   FAIL ", lab, "|", got); continue
        near = tol * abs(ref) if ref else tol; ok = abs(got - ref) <= near; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {lab:56s} {got:12.6g}  reference {ref:12.6g}  {100 * (got / ref - 1) if ref else 0:+.3f}%")
def refuses(name, code, fn):
    global bad
    try: fn(); bad += 1; print("   FAIL ", name, "| was accepted")
    except engine.EngineError as e: ok = e.code == code; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {name}: {e.msg}")

def coax(a=2.0, b=6.0, c=7.0, fill=PLASTIC, h=2, U=1000.0, **k):
    s = ring("in", (0, 0), a, 1, 2) + ring("mid", (0, 0), b, 2, 3) + ring("out", (0, 0), c, 3, 0)
    return go(s, [("core", METAL), ("ins", fill), ("shell", METAL)], [tab("a", "core", U=U), tab("b", "shell", U=0.0)], [reg("C", "eC", "core"), reg("Q", "eQ", "core"), reg("Qs", "eQ", "shell"), P("W", "whole", "estored"), P("E", "edge", "E", agg="max", edges=["in"]), pt("V", "pot", 4, 0), pt("D", "D", 0, 4)], h=h, **k)

@test
def cable():
    a, b, er, U = 2e-3, 6e-3, 2.3, 1000.0; o = coax(); v = o["v"]; C = 2 * PI * E0 * er / math.log(b / a)
    show("coaxial cable, 1 m of it", [("capacitance, F", v["C"], C, 2e-4), ("charge on the core, C", v["Q"], C * U, 2e-4), ("charge on the shell, C", v["Qs"], -v["Q"], 1e-9), ("energy, J", v["W"], .5 * v["C"] * U * U, 1e-6), ("field on the core, V/m", v["E"], U / a / math.log(b / a), 1e-2), ("potential halfway, V", v["V"], U * math.log(6 / 4) / math.log(3), 5e-4), ("D there, C/m2", v["D"], C * U / (2 * PI * 4e-3), 5e-3), ("capacitance between the two", o["s"]["pairs"][0][2], v["C"], 1e-9)])

@test
def wires():
    a, d, U = 5.0, 40.0, 1000.0; s = ring("p", (-d / 2, 0), a, 1, 0) + ring("q", (d / 2, 0), a, 2, 0); C = PI * E0 / math.acosh(d / 2 / a); q = C * U; t = math.sqrt(d * d - 4 * a * a) * 1e-3; w = t / 2
    o = go(s, [("r1", METAL), ("r2", METAL)], [tab("a", "r1", U=U), tab("b", "r2", U=0.0)], [reg("C", "eC", "r1"), reg("F", "eFx", "r1"), reg("F2", "eFx", "r2"), pt("E", "Ex", 0, 0), pt("far", "Ex", 0, 90), P("W", "whole", "estored"), pt("V", "pot", 0, 0), P("top", "edge", "E", agg="max", edges=["p"])], h=3); v = o["v"]
    show("two round wires in open space, per metre", [("capacitance, F", v["C"], C, 2e-4), ("force on one, N", v["F"], q * q / (2 * PI * E0 * t), 3e-4), ("force on the other, N", v["F2"], -q * q / (2 * PI * E0 * t), 3e-4), ("field midway, V/m", v["E"], q / PI / E0 / w, 1e-4), ("field far outside, V/m", v["far"], q / PI / E0 * w / (w * w + .09 ** 2), 1e-3), ("potential midway, V", v["V"], U / 2, 2e-4), ("energy, J", v["W"], .5 * C * U * U, 2e-4), ("strongest field, V/m", v["top"], U * math.sqrt(d * d / 4 - a * a) / (a * (d / 2 - a) * math.acosh(d / 2 / a) * 2) * 1e3, 1e-2)])

@test
def spheres():
    a, U = 10.0, 5000.0; s = half("s", 0, a, 1, 0) + [("ax", [[0, a], [0, -a]], 1, 0, None)]
    o = go(s, [("ball", METAL)], [tab("a", "ball", U=U)], [reg("C", "eC", "ball"), reg("Q", "eQ", "ball"), pt("E", "E", 25, 0), pt("far", "E", 60, 80), pt("pf", "pot", 0, -200), P("W", "whole", "estored")], mode="axi", h=3); v = o["v"]; C = 4 * PI * E0 * .01
    show("a ball on its own", [("capacitance, F", v["C"], C, 2e-4), ("field at 25 mm, V/m", v["E"], U * .01 / .025 ** 2, 1e-3), ("field at 100 mm, V/m", v["far"], U * .01 / .01, 5e-3), ("potential at 200 mm, V", v["pf"], U * .01 / .2, 5e-3), ("energy, J", v["W"], .5 * C * U * U, 2e-4)])
    H = 16.0; al = lambda h: math.acosh(h / a); Cp = lambda h: 4 * PI * E0 * a * 1e-3 * math.sinh(al(h)) * sum(1 / math.sinh(n * al(h)) for n in range(1, 200)); F = .5 * U * U * (Cp(H + .001) - Cp(H - .001)) / 2e-6
    s = half("s", H, a, 1, 0) + [("ax", [[0, H + a], [0, H - a]], 1, 0, None)] + box("g", 0, -4, 30, -2, 2, 0); s = half("s", H, a, 1, 0) + [("ax", [[0, H + a], [0, H - a]], 1, 0, None)] + poly([[0, 0], [30, 0], [30, 2], [0, 2]], ["floor", "g1", "g2", "g3"], 2, 0)
    o = go(s, [("ball", METAL), ("air", mat("fluid", epsr=1.0))], [tab("a", "ball", U=U)], [reg("C", "eC", "ball"), reg("F", "eFy", "ball"), P("E", "edge", "E", agg="max", edges=["s"])], bcs=[dict(kind="mirror", edges=["floor"], way="along", eway="across")], mode="axi", h=3)
    show("a ball above a floor at 0 V, through a mirror line", [("capacitance, F", o["v"]["C"], Cp(H), 3e-4), ("force, N", o["v"]["F"], F, 1e-4)])

@test
def outside():
    a, F, er = 10.0, 1e5, 4.0; s = ring("s", (0, 0), a, 1, 0); th = math.radians(30); O = [F * math.cos(th), F * math.sin(th)]
    v = go(s, [("rod", mat(epsr=er))], [], [pt("E", "E", 2, 3), pt("x", "Ex", -4, 1), pt("o", "Ex", 25, 0), pt("far", "Ey", 0, 120)], h=3, more=dict(outside=O))["v"]; k = (er - 1) / (er + 1)
    show("a rod of insulator in an even field, flat", [("field inside, V/m", v["E"], 2 * F / (er + 1), 1e-4), ("its part along x", v["x"], 2 * O[0] / (er + 1), 1e-4), ("field outside, V/m", v["o"], O[0] * (1 + k * .16), 1e-3), ("field far outside, V/m", v["far"], O[1] * (1 + k * (a / 120) ** 2), 1e-3)])
    v = go(s, [("rod", METAL)], [], [P("E", "edge", "E", agg="max", edges=["s"]), reg("Q", "eQ", "rod")], h=3, more=dict(outside=O))["v"]; show("the same rod in metal, not wired up", [("strongest field, V/m", v["E"], 2 * F, 1e-2), ("charge, C", v["Q"], 0, 1e-15)])
    s = half("s", 0, a, 1, 0) + [("ax", [[0, a], [0, -a]], 1, 0, None)]; v = go(s, [("ball", mat(epsr=er))], [], [pt("E", "Ey", 2, 3), pt("o", "Ey", 25, 0)], mode="axi", h=3, more=dict(outside=[0, F]))["v"]; q = (er - 1) / (er + 2)
    show("a ball of insulator, round", [("field inside, V/m", v["E"], 3 * F / (er + 2), 1e-4), ("field beside it, V/m", v["o"], F * (1 - q * (a / 25) ** 3), 1e-3)])
    v = go(s, [("ball", METAL)], [], [P("E", "edge", "E", agg="max", edges=["s"])], mode="axi", h=3, more=dict(outside=[0, F]))["v"]; show("a metal ball", [("strongest field, V/m", v["E"], 3 * F, 2e-3)])
    A, B = 15.0, 5.0; n = 48; q = [[A * math.cos(t), B * math.sin(t)] for t in np.arange(n) * 2 * PI / n]; m = [[A * math.cos(t) / math.cos(PI / n), B * math.sin(t) / math.cos(PI / n)] for t in (np.arange(n) + .5) * 2 * PI / n]; s = [("e", [q[i], m[i], q[(i + 1) % n]], 1, 0, None) for i in range(n)]
    v = go(s, [("e", METAL)], [], [reg("T", "eTq", "e")], h=3, more=dict(outside=O))["v"]; show("a metal ellipse turns into the field", [("turning moment, N m per m", v["T"], .5 * PI * E0 * (A * A - B * B) * 1e-6 * F * F * math.sin(2 * th), 1e-4)])

@test
def loads():
    a, rho = 10.0, 1e-3; s = half("s", 0, a, 1, 0) + [("ax", [[0, a], [0, -a]], 1, 0, None)]; Q = rho * 4 / 3 * PI * 1e-6
    v = go(s, [("ball", mat(epsr=3.0))], [], [pt("i", "E", 3, 4), pt("o", "E", 0, 25), pt("m", "pot", 0, 0), P("W", "whole", "estored")], mode="axi", h=3, more=dict(charges=[dict(region="ball", rho=rho)]))["v"]; show("a ball with charge all through it", [("field inside, V/m", v["i"], rho * .005 / 3 / E0 / 3, 1e-3), ("field outside, V/m", v["o"], Q / 4 / PI / E0 / .025 ** 2, 1e-3), ("potential in the middle, V", v["m"], Q / 4 / PI / E0 / .01 + rho * 1e-4 / 6 / 3 / E0, 3e-4), ("energy, J", v["W"], Q * Q / 8 / PI / E0 / .01 * (1 + 1 / 15), 3e-4)])
    v = go(s, [("ball", mat(epsr=3.0))], [], [pt("i", "pot", 3, 4), pt("o", "E", 0, 25)], mode="axi", h=3, more=dict(films=[dict(edges=["s"], Q=1e-9)]))["v"]; show("the same charge on its skin", [("potential inside, V", v["i"], 1e-9 / 4 / PI / E0 / .01, 3e-4), ("field outside, V/m", v["o"], 1e-9 / 4 / PI / E0 / .025 ** 2, 1e-3)])
    d = 40.0; s = ring("p", (-d / 2, 0), a, 1, 0) + ring("q", (d / 2, 0), a, 2, 0); o = go(s, [("r1", mat(epsr=1.0)), ("r2", mat(epsr=1.0))], [], [reg("F", "eFx", "r1"), pt("E", "Ex", 0, 0), pt("up", "Ey", 0, 100)], h=3, more=dict(charges=[dict(region="r1", Q=2e-7), dict(region="r2", Q=1e-7)])); v = o["v"]
    show("two charged rods, 3e-7 C in all, nothing at a voltage", [("force on one, N", v["F"], -2e-14 / (2 * PI * E0 * .04), 3e-4), ("field midway, V/m", v["E"], 1e-7 / (2 * PI * E0 * .02), 1e-2), ("field far away, V/m", v["up"], 3e-7 / (2 * PI * E0) * .1 / (.01 + .0004), 1e-3), ("charge left over, C", o["s"]["net"], 3e-7, 1e-9)])

@test
def floating():
    s = ring("in", (0, 0), 2, 1, 2) + ring("m0", (0, 0), 4, 2, 3) + ring("m1", (0, 0), 5, 3, 4) + ring("mid", (0, 0), 9, 4, 5) + ring("out", (0, 0), 10, 5, 0); R = [("core", METAL), ("i1", PLASTIC), ("loose", METAL), ("i2", mat(epsr=5.0)), ("shell", METAL)]
    C1, C2 = 2 * PI * E0 * 2.3 / math.log(2), 2 * PI * E0 * 5 / math.log(9 / 5); C = C1 * C2 / (C1 + C2); pr = [reg("U", "eU", "loose"), reg("Q", "eQ", "loose"), reg("C", "eC", "core"), reg("Qc", "eQ", "core")]
    v = go(s, R, [tab("a", "core", U=900.0), tab("b", "shell", U=0.0)], pr, h=2)["v"]; show("a loose ring of metal inside a cable", [("its voltage, V", v["U"], 900 * C1 / (C1 + C2), 2e-4), ("its charge, C", v["Q"], 0, 1e-15), ("capacitance, F", v["C"], C, 2e-4)])
    v = go(s, R, [tab("a", "core", U=900.0), tab("b", "shell", U=0.0), tab("c", "loose", Q=5e-8)], pr, h=2)["v"]; Um = (900 * C1 + 5e-8) / (C1 + C2); show("the ring charged first", [("its voltage, V", v["U"], Um, 2e-4), ("charge on the core, C", v["Qc"], C1 * (900 - Um), 2e-4)])
    s = ring("a", (0, 0), 3, 1, 0) + ring("b", (30, 0), 3, 2, 0) + ring("c", (0, 60), 3, 3, 0); o = go(s, [(k, METAL) for k in "abc"], [tab("x", "a", "b", U=100.0), tab("y", "c", U=0.0)], [reg("Qa", "eQ", "a"), reg("Qx", "eQ", "a", "b")], h=2); v = o["v"]; e = o["s"]["electrodes"]; show("two wires on one electrode", [("they share one voltage", e[0]["U"], 100, 1e-12), ("one piece in the list", len(e), 2, 1e-12), ("measured on one or both", v["Qa"], v["Qx"], 1e-12)])

@test
def alternating():
    a, b, m, U, f = 2e-3, 8e-3, 4e-3, 7000.0, 50.0; s = ring("in", (0, 0), 2, 1, 2) + ring("m", (0, 0), 4, 2, 3) + ring("mid", (0, 0), 8, 3, 4) + ring("out", (0, 0), 9, 4, 0); w = 2 * PI * f
    for t1, t2 in ((.004, .02), (.5, .1)):
        o = go(s, [("core", METAL), ("i1", mat(epsr=2.3, tand=t1)), ("i2", mat(epsr=5.0, tand=t2)), ("shell", METAL)], [tab("a", "core", U=U), tab("b", "shell", U=0.0)], [reg("I", "eI", "core"), reg("l1", "eloss", "i1"), reg("l2", "eloss", "i2"), pt("V", "pot", 0, 4), P("E", "edge", "E", agg="max", edges=["in"])], h=2, more=dict(f=f)); v = o["v"]
        C1, C2 = 2 * PI * E0 * 2.3 * (1 - 1j * t1) / math.log(2), 2 * PI * E0 * 5 * (1 - 1j * t2) / math.log(2); C = C1 * C2 / (C1 + C2); V1, V2 = U * C2 / (C1 + C2), U * C1 / (C1 + C2)
        show(f"cable with two lossy layers on 50 Hz, loss {t1} and {t2}", [("charging current, A rms", v["I"], abs(w * C * U), 2e-4), ("heat in the inner layer, W", v["l1"], w * abs(V1) ** 2 * -C1.imag, 3e-4), ("heat in the outer layer, W", v["l2"], w * abs(V2) ** 2 * -C2.imag, 3e-4), ("power it draws, W", o["s"]["electrodes"][0]["P"], (1j * w * C * U * U).real, 3e-4), ("highest voltage between the layers, V", v["V"], math.sqrt(2) * abs(V2), 3e-4), ("highest field on the core, V/m", v["E"], math.sqrt(2) * abs(V1) / a / math.log(2), 1e-2)])
    n = [tab(k, r, U=400.0, phase=p) for k, r, p in (("a", "r1", 0), ("b", "r2", -120), ("c", "r3", 120))]; R = 40.0; s = sum((ring(f"p{i}", (R * math.cos(t), R * math.sin(t)), 2, i + 1, 0) for i, t in enumerate((0, 2 * PI / 3, 4 * PI / 3))), []); o = go(s, [(f"r{i}", METAL) for i in (1, 2, 3)], n, [reg("Q", "eQ", "r1"), pt("m", "E", 0, 0), reg("F", "eFx", "r1"), reg("Fp", "eFxp", "r1")], h=2, more=dict(f=50.0)); v = o["v"]; d = R * math.sqrt(3); q = 2 * PI * E0 * 400 / math.log(d / 2)
    show("three wires in a triangle on three phases", [("charge, C rms", v["Q"], q, 2e-3), ("field in the middle, turning, V/m", v["m"], math.sqrt(2) * 1.5 * q / (2 * PI * E0 * R * 1e-3), 3e-3), ("mean force, N per m", v["F"], -q * q * .5 * 2 * math.cos(PI / 6) / (2 * PI * E0 * d * 1e-3), 6e-3)])
    s = ring("p", (-20, 0), 5, 1, 0) + ring("q", (20, 0), 5, 2, 0); C = PI * E0 / math.acosh(4); t = math.sqrt(1500) * 1e-3; F = lambda U: (C * U) ** 2 / (2 * PI * E0 * t); o = go(s, [("r1", METAL), ("r2", METAL)], [tab("a", "r1", U=300.0), tab("b", "r2", U=500.0, steady=True)], [reg("F", "eFx", "r1"), reg("Fp", "eFxp", "r1"), pt("E", "E", 0, 0)], h=3, more=dict(f=50.0)); v = o["v"]; top = 500 + 300 * math.sqrt(2)
    show("an alternating voltage on one wire, a steady one on the other", [("mean force, N", v["F"], F(1) * (300 ** 2 + 500 ** 2), 3e-4), ("highest force, N", v["Fp"], F(top), 3e-4), ("highest field midway, V/m", v["E"], C * top / PI / E0 / (t / 2), 5e-3)])

@test
def heating():
    a, b, U, f, er, k = 2e-3, 6e-3, 20e3, 1e4, 2.3, .3; T_ = ["var", "T"]; w = 2 * PI * f; steady = [dict(kind="temperature", edges=["out"], T=20.0)]; pr = [pt("T", "T", 0, 0), reg("l", "eloss", "ins"), P("H", "edge", "heat", agg="total", edges=["out"])]
    cab = lambda t, **q: go(ring("in", (0, 0), 2, 1, 2) + ring("mid", (0, 0), 6, 2, 3) + ring("out", (0, 0), 7, 3, 0), [("core", mat(sigma=5.8e7, k=4e5)), ("ins", mat(epsr=er, tand=t, k=k, rho=900.0, cp=2000.0)), ("shell", mat(sigma=5.8e7, k=4e5))], [tab("a", "core", U=U), tab("b", "shell", U=0.0)], pr, steady, h=1.5, physics=dict(heat=True), more=dict(f=f), Tref=20, **q)
    v = cab(.005)["v"]; S = w * E0 * er * .005 * U * U / k; show("cable that warms itself, constant loss", [("core above the shell, K", v["T"] - 20, S / 2, 1e-3), ("heat that leaves, W", -v["H"], v["l"], 1e-6), ("   and what there should be", v["l"], w * 2 * PI * E0 * er / math.log(3) * .005 * U * U, 3e-4)])
    beta = 1.6 / S; o = cab(["*", .005, ["+", 1.0, ["*", beta, ["-", T_, 20.0]]]]); v = o["v"]; show("loss that grows as it warms", [("core above the shell, K", v["T"] - 20, (1 / math.cos(math.sqrt(1.6)) - 1) / beta, 3e-3), ("heat that leaves, W", -v["H"], v["l"], 1e-4)])
    for q in (2.6, 9.0): refuses(f"past the point where it runs away, {q}", "runaway", lambda: cab(["*", .005, ["+", 1.0, ["*", q / S, ["-", T_, 20.0]]]]))
    o = cab(.005, time=dict(end=200.0, frames=20)); t = o["meta"]["clock"]["times"]; T = o["meta"]["series"]["T"]["v"]; show("the same over time", [("it settles, K", T[-1] - 20, S / 2, 2e-3), ("starts cold", T[0], 20.0, 1e-9)]); assert all(p <= q + 1e-9 for p, q in zip(T, T[1:]))

@test
def pressing():
    a, b, c, U = 4.0, 5.0, 7.0, 20e3; E, nu = 1e6, .3; q = lambda n, r, l, o: [(n, k, l, o, None) for k in arc((0, 0), r, 0, PI / 2)]; s = q("in", a, 1, 0) + q("mid", b, 0, 2) + q("out", c, 2, 0) + [("x1", [[0, 0], [a, 0]], 1, 0, None), ("y1", [[0, a], [0, 0]], 1, 0, None), ("x2", [[b, 0], [c, 0]], 2, 0, None), ("y2", [[0, c], [0, b]], 2, 0, None)]
    R = [("core", mat(sigma=1.0, E=2e11)), ("shell", mat(sigma=1.0, E=E, nu=nu))]; roll = [dict(kind="roller", edges=["x1", "x2"]), dict(kind="roller", edges=["y1", "y2"]), *(dict(kind="mirror", edges=[e], way="along", eway="along") for e in ("x1", "y1"))]
    o = go(s, R, [tab("a", "core", U=U), tab("b", "shell", U=0.0)], [pt("i", "ux", b, 0), pt("o", "uy", 0, c), reg("C", "eC", "core")], roll, h=1, physics=dict(structure=True)); v = o["v"]; C = 2 * PI * E0 / math.log(b / a); p = .5 * E0 * (U / (b * 1e-3) / math.log(b / a)) ** 2      # it pulls the shell inwards
    u = lambda r: -(1 + nu) / E * p * b * b / (c * c - b * b) * ((1 - 2 * nu) * r + c * c / r) * 1e-3; show("a soft tube around a rod, a quarter of it", [("capacitance of a quarter, F", v["C"], C / 4, 2e-4), ("inner wall moves, mm", 1e3 * v["i"], 1e3 * u(b), 2e-3), ("outer wall moves, mm", 1e3 * v["o"], 1e3 * u(c), 2e-3)])
    L, t, Y, er, U = 40.0, 1.0, 1e6, 3.0, 5000.0; s = poly([[0, 0], [L, 0], [L, t], [0, t]], ["bot", "side", "top", "cut"]); o = go(s, [("film", mat(E=Y, nu=.45, epsr=er))], [dict(id="a", edges=["top"], U=U)], [pt("y", "uy", 0, t), P("C", "edge", "eC", agg="total", edges=["top"]), P("Q", "edge", "eQ", agg="total", edges=["top"])], [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["cut"]), dict(kind="mirror", edges=["bot"], way="along", eway="across"), dict(kind="mirror", edges=["cut"], way="along", eway="along")], "stress", h=1, physics=dict(structure=True)); v = o["v"]; F = U / (t * 1e-3)
    show("a soft film between two thin electrodes gets thinner", [("half its thickness changes by, mm", 1e3 * v["y"], -t * .5 * E0 * er * F * F * 1.45 / Y, 5e-3), ("charge, C (fringes add a little)", v["Q"], E0 * er * L / t * U, 2e-2)])

@test
def carrying():
    L, g, U = 60.0, 1.0, 100.0; s = box("a", 0, 0, L, 2, 1, 0) + box("b", 0, 2 + g, L, 4 + g, 2, 0); o = go(s, [("bar", mat(sigma=1e6)), ("plate", METAL)], [tab("p", "plate", U=0.0)], [pt("m", "pot", L / 2, 1), pt("e", "Ey", L / 4, 2 + g / 2), reg("F", "eFy", "bar"), reg("I", "eU", "bar")], [dict(kind="voltage", edges=["a3"], V=0.0), dict(kind="voltage", edges=["a1"], V=U)], h=2, physics=dict(electric=True)); v = o["v"]
    show("a bar with a current through it, near a plate at 0 V", [("potential in its middle, V", v["m"], 50, 1e-6), ("field in the gap, V/m", v["e"], U / 4 / (g * 1e-3), 1e-3), ("pull, N per m", v["F"], .5 * E0 * U * U / 3 / (g * 1e-3) ** 2 * L * 1e-3, 5e-2)]); print("   its voltage:", v["I"])

@test
def moments():
    t = ["var", "t"]; s = ring("p", (-20, 0), 5, 1, 0) + ring("q", (20, 0), 5, 2, 0); C = PI * E0 / math.acosh(4); d = math.sqrt(1500) * 1e-3; F = lambda U: (C * U) ** 2 / (2 * PI * E0 * d)
    o = go(s, [("r1", METAL), ("r2", METAL)], [tab("a", "r1", U=["*", 1000.0, t]), tab("b", "r2", U=0.0)], [reg("F", "eFx", "r1"), reg("Q", "eQ", "r1")], h=3, time=dict(end=2.0, frames=10)); r = o["meta"]["series"]; T = o["meta"]["clock"]["times"]; i = 5
    show("a voltage that rises", [("charge at the end, C", r["Q"]["v"][-1], 2000 * C, 3e-4), ("force at the end, N", r["F"]["v"][-1], F(2000), 3e-4), ("force half way, N", r["F"]["v"][i], F(1000 * T[i]), 3e-4), ("forces kept for the picture", o["s"]["pulls"][i][0][0], r["F"]["v"][i], 1e-9)])

@test
def folded():
    a = 5.0; pr = lambda n: [reg("C", "eC", "r1"), reg("F", "eFx", "r1")]; full = ring("p", (-20, 0), a, 1, 0) + ring("q", (20, 0), a, 2, 0); v = go(full, [("r1", METAL), ("r2", METAL)], [tab("a", "r1", U=500.0), tab("b", "r2", U=-500.0)], pr(1), h=3)["v"]
    up = lambda x, n, d: [(f"{n}c", q, d, 0, None) for q in arc((x, 0), a, 0, PI)] + [(f"{n}l", [[x - a, 0], [x + a, 0]], d, 0, None)]; m = lambda e, w: dict(kind="mirror", edges=[e], way="along", eway=w)
    o = go(up(-20, "p", 1) + up(20, "q", 2), [("r1", METAL), ("r2", METAL)], [tab("a", "r1", U=500.0), tab("b", "r2", U=-500.0)], pr(1), [m("pl", "along")], h=3); show("two wires cut along the line through both", [("half the capacitance", o["v"]["C"], v["C"] / 2, 2e-4), ("half the force", o["v"]["F"], v["F"] / 2, 2e-4)])
    s = up(-20, "p", 1) + poly([[-3, 0], [0, 0], [0, 6], [-3, 6]], ["w0", "wall", "w2", "w3"], 2, 0); A = mat("fluid", epsr=1.0); o = go(s, [("r1", METAL), ("air", A)], [tab("a", "r1", U=500.0)], pr(1), [m("pl", "along"), m("wall", "across")], h=3); show("a quarter: the other wire has the opposite voltage", [("half the charge at twice the capacitance", o["v"]["C"], v["C"], 2e-4), ("half the force", o["v"]["F"], v["F"] / 2, 2e-4)])

# ---------------------------------------------------------------- GetDP: a different program, first-order elements on a much finer mesh
def getdp(j, h, finer=0, line=None):
    """The same problem in GetDP (apt install getdp). Returns charge and voltage of every electrode and loose piece, and the field along a line."""
    import subprocess, tempfile, shutil, ngsolve as ng, magnetics as mg
    if not shutil.which("getdp"): return None
    j = engine.outward(j); axi = j["mode"] == "axi"; j = {**j, "domains": [{**d, "h": None} for d in j["domains"]]}; m = engine.build_mesh({**j, "mesh": dict(h=h)}, 1.0); [m.Refine() for _ in range(finer)]; sp = mg.surround(j); names = [d["id"] for d in j["domains"]] + [mg.AIR, mg.FAR]; tag = {n: i + 1 for i, n in enumerate(names)}; D = tempfile.mkdtemp(); P_ = [v.point for v in m.vertices]; J = j["electrostatics"]; metal = ch.metals(j); pieces = [(t["id"], t["regions"], t.get("U")) for t in J["electrodes"]] + [(d, [d], None) for d in sorted(metal) if not any(d in t["regions"] for t in J["electrodes"])]
    el = [(2, tag[e.mat], [v.nr + 1 for v in e.vertices]) for e in m.Elements(ng.VOL) if e.mat not in metal]; skin = {}
    for e in m.Elements(ng.VOL):
        if e.mat in metal:
            for v in e.vertices: skin.setdefault(e.mat, set()).add(v.nr + 1)
    for i, (_, rs, _) in enumerate(pieces):
        on = set().union(*(skin[r] for r in rs)); el += [(1, 100 + i, [v.nr + 1 for v in e.vertices]) for e in m.Elements(ng.BND) if all(v.nr + 1 in on for v in e.vertices)]
    el += [(1, 90, [v.nr + 1 for v in e.vertices]) for e in m.Elements(ng.BND) if e.mat == "~R2"]
    with open(D + "/m.msh", "w") as f: f.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(P_)}\n" + "".join(f"{i + 1} {p[0]:.12g} {p[1]:.12g} 0\n" for i, p in enumerate(P_)) + f"$EndNodes\n$Elements\n{len(el)}\n" + "".join(f"{i + 1} {k} 2 {t} {t} {' '.join(map(str, v))}\n" for i, (k, t, v) in enumerate(el)) + "$EndElements\n")
    space = [n for n in names if n not in metal]; c = sp["c"] * 1e-3; shell = f"{{{sp['R1'] * 1e-3:.10g}, {sp['R2'] * 1e-3:.10g}, {c[0]:.10g}, {c[1]:.10g}, 0}}"; vol = "VolAxi" if axi else "Vol"; er = {d["id"]: d["mat"].get("epsr") or 1.0 for d in j["domains"]}; n = len(pieces); lst = lambda q: "Region[{" + ",".join(map(str, q)) + "}]"
    pro = f"Group {{ Far = Region[{tag[mg.FAR]}]; Near = {lst(tag[k] for k in space if k != mg.FAR)}; Dom = Region[{{Near, Far}}]; Inf = Region[90]; El = {lst(100 + i for i in range(n))}; " + " ".join(f"D{tag[k]} = Region[{tag[k]}];" for k in space) + " }\nFunction { " + " ".join(f"eps[D{tag[k]}] = {ch.EPS0 * er.get(k, 1.0):.12g};" for k in space) + " }\n" + f"Jacobian {{ {{ Name JV; Case {{ {{ Region Far; Jacobian {vol}SphShell{shell}; }} {{ Region Dom; Jacobian {vol}; }} }} }} }}" + """
Integration { { Name I1; Case { { Type Gauss; Case { { GeoElement Triangle; NumberOfPoints 6; } { GeoElement Line; NumberOfPoints 3; } } } } } }
Constraint { { Name CI; Case { { Region Inf; Value 0; } } } { Name CV; Case { """ + " ".join(f"{{ Region Region[{100 + i}]; Value {u}; }}" for i, (_, _, u) in enumerate(pieces) if u is not None) + " } } { Name CQ; Case { " + " ".join(f"{{ Region Region[{100 + i}]; Value 0; }}" for i, (_, _, u) in enumerate(pieces) if u is None) + """ } } }
FunctionSpace { { Name H; Type Form0; BasisFunction { { Name sn; NameOfCoef vn; Function BF_Node; Support Region[{Dom, El, Inf}]; Entity NodesOf[All, Not El]; } { Name sf; NameOfCoef vf; Function BF_GroupOfNodes; Support Region[{Dom, El}]; Entity GroupsOfNodesOf[El]; } }
 GlobalQuantity { { Name U; Type AliasOf; NameOfCoef vf; } { Name Q; Type AssociatedWith; NameOfCoef vf; } } Constraint { { NameOfCoef vn; EntityType NodesOf; NameOfConstraint CI; } { NameOfCoef U; EntityType GroupsOfNodesOf; NameOfConstraint CV; } { NameOfCoef Q; EntityType GroupsOfNodesOf; NameOfConstraint CQ; } } } }
Formulation { { Name F; Type FemEquation; Quantity { { Name v; Type Local; NameOfSpace H; } { Name U; Type Global; NameOfSpace H[U]; } { Name Q; Type Global; NameOfSpace H[Q]; } } Equation { Galerkin { [ eps[] * Dof{d v}, {d v} ]; In Dom; Jacobian JV; Integration I1; } GlobalTerm { [ -Dof{Q}, {U} ]; In El; } } } }
Resolution { { Name S; System { { Name A; NameOfFormulation F; } } Operation { Generate[A]; Solve[A]; SaveSolution[A]; } } }
PostProcessing { { Name P; NameOfFormulation F; Quantity { { Name e; Value { Term { [ -{d v} ]; In Dom; Jacobian JV; } } } { Name U; Value { Term { [ {U} ]; In El; } } } { Name Q; Value { Term { [ {Q} ]; In El; } } } } } }
PostOperation { { Name O; NameOfPostProcessing P; Operation { Print[ U, OnRegion El, Format Table, File "U.txt" ]; Print[ Q, OnRegion El, Format Table, File "Q.txt" ];""" + (f' Print[ e, OnLine{{ {{{line[0] * 1e-3},{line[2] * 1e-3},0}} {{{line[1] * 1e-3},{line[2] * 1e-3},0}} }} {{{line[3]}}}, Format Table, File "e.txt" ];' if line else "") + " } } }"
    open(D + "/p.pro", "w").write(pro); r = subprocess.run(["getdp", "p.pro", "-msh", "m.msh", "-solve", "S", "-pos", "O", "-v", "2"], cwd=D, capture_output=True, text=True, timeout=100)
    if r.returncode or not os.path.exists(D + "/Q.txt"): print(r.stdout[-1500:], r.stderr[-1500:]); raise RuntimeError("getdp")
    read = lambda n: [float(k) for k in open(f"{D}/{n}.txt").read().split()][1:]; w = 2 * PI if axi else j["thickness"] * 1e-3; U, Q = read("U"), read("Q"); o = dict(nodes=len(P_), U={k[0]: u for k, u in zip(pieces, U)}, Q={k[0]: q * w for k, q in zip(pieces, Q)})
    if line: e = np.array([[float(v) for v in l.split()] for l in open(D + "/e.txt")]); o["e"] = np.c_[e[:, 2] * 1e3, e[:, -3:-1]]
    shutil.rmtree(D); return o

@test
def other_program():      # a bushing: a rod at high voltage through a wall, porcelain with sheds round it, and a loose ring of metal
    shed = [[12, -40], [30, -40], [30, -30], [22, -28], [22, -12], [34, -6], [34, -3], [22, -1], [22, 12], [34, 18], [34, 21], [22, 23], [22, 40], [12, 40]]; s = poly(shed, [f"p{i}" for i in range(len(shed))], 1, 0); s[-1] = ("rim", s[-1][1], 1, 2)
    s += [("r0", [[0, -60], [12, -60]], 2, 0), ("r1", [[12, -60], [12, -40]], 2, 0), ("r2", [[12, 40], [12, 60]], 2, 0), ("r3", [[12, 60], [0, 60]], 2, 0), ("ax", [[0, 60], [0, -60]], 2, 0)] + box("w", 38, -26, 60, -16, 3, 0) + box("l", 40, 30, 46, 36, 4, 0); real = cases.job; keep = {}
    def catch(*a, **k): keep["j"] = real(*a, **k); return keep["j"]
    cases.job = catch
    try: o = go(s, [("china", mat(epsr=6.0)), ("rod", METAL), ("wall", METAL), ("ring", METAL)], [tab("hv", "rod", U=20e3), tab("gnd", "wall", U=0.0)], [reg("Q", "eQ", "rod"), reg("G", "eQ", "wall"), reg("U", "eU", "ring"), pt("E", "E", 35, 5)], mode="axi", h=6)
    finally: cases.job = real
    G = [getdp(keep["j"], 6.0, k, (35, 36, 5, 1)) for k in (1, 2)]; v = o["v"]
    if not G[0]: print("   getdp isn't installed: left out"); return
    to = lambda f: f(G[1]) + (f(G[1]) - f(G[0])) / (2 ** (4 / 3) - 1)      # at a square corner the error falls this fast
    show(f"a bushing: GetDP with {G[0]['nodes']} and {G[1]['nodes']} points", [("charge on the rod, C (where the two are heading)", v["Q"], to(lambda g: g["Q"]["hv"]), 4e-3), ("charge on the wall, C", v["G"], to(lambda g: g["Q"]["gnd"]), 4e-3), ("voltage of the loose ring, V", v["U"], to(lambda g: g["U"]["ring"]), 3e-3), ("field beside a shed, V/m", v["E"], to(lambda g: float(np.hypot(*g["e"][0, 1:3]))), 1.5e-2)])

@test
def both_fields():      # a coaxial cable that carries current at a voltage, alternating: each field as if the other were not there, and the heat of both together
    a, b, c, U, I, f = 2.0, 6.0, 7.0, 5000.0, 60.0, 5e3; fill = mat(epsr=2.3, tand=.02, k=.3, rho=950.0, cp=2000.0); seg = ring("in", (0, 0), a, 1, 2) + ring("mid", (0, 0), b, 2, 3) + ring("out", (0, 0), c, 3, 0); cool = [dict(kind="convection", edges=["out"], h=10.0, Tinf=20.0)]
    dom = [("core", METAL), ("ins", fill), ("shell", METAL)]; tabs = [tab("a", "core", U=U), tab("b", "shell", U=0.0)]; coil = lambda id, r, way: dict(id=id, parts=[dict(region=r, way=way)], N=1, fill=1.0, I=I, phase=0.0, solid=True)
    mag = dict(coils=[coil("go", "core", 1), coil("back", "shell", -1)], magnets={}, outside=[0.0, 0.0], swing=dict(f=f)); pr = [reg("C", "eC", "core"), reg("e", "eloss", "ins"), P("W", "whole", "estored")]; pm = [reg("m", "mloss", "core", "shell"), reg("m1", "mloss", "core"), P("M", "whole", "mstored")]; T = [reg("T", "T", "core", agg="max")]
    both = go(seg, dom, tabs, pr + pm + T, cool, h=2, physics=dict(magnetic=True, heat=True), more=dict(f=f), magnetics=mag)["v"]; only = go(seg, dom, tabs, pr, h=2, more=dict(f=f))["v"]; amps = go(seg, dom, (), pm, h=2, physics=dict(static=False, magnetic=True), magnetics=mag)["v"]
    L = math.log(b / a); q, e = both["m1"], both["e"]; top = 20 + both["m"] / (10 * 2 * PI * c * 1e-3) + e / (10 * 2 * PI * c * 1e-3) + (q + e / 2) * L / (2 * PI * .3) + (q + e) * math.log(c / b) / (2 * PI * 200)      # the heat of the core crosses all of the insulation, that of the insulation half of it on average
    show("a current and a voltage at once, 5 kHz", [("capacitance, F", both["C"], only["C"], 1e-9), ("electric energy, J", both["W"], only["W"], 1e-9), ("heat in the insulation, W", e, 2 * PI * f * .02 * only["C"] * U * U, 1e-3), ("magnetic energy, J", both["M"], amps["M"], 1e-4), ("heat in the metal, W", both["m"], amps["m"], 1e-4), ("hottest spot, °C", both["T"], top, 1e-3)])

@test
def small_gaps():      # air can't break down below 327 V, however strong the field
    s = box("p", 0, 0, 1, .2) + box("q", 0, .205, 1, .4, 2); o = lambda U, **k: go(s, [("r1", METAL), ("r2", METAL)], [tab("a", "r1", U=U), tab("b", "r2", U=0.0)], [pt("s", "strain", .5, .2025)], h=.1, **k)
    lo, hi, ac = o(100.0), o(1000.0), o(100.0, more=dict(f=50.0)); show("a gap of 5 µm in air", [("100 V: share of what it takes", lo["v"]["s"], 100 / 327, 1e-6), ("1000 V: share of the field it stands", hi["v"]["s"], 1000 / 5e-6 / 3e6, 1e-3), ("100 V rms: its peak counts", ac["v"]["s"], 100 * math.sqrt(2) / 327, 1e-4)])

@test
def messages():
    s = box("a", 0, 0, 10, 10, 1, 0) + box("b", 20, 0, 30, 10, 2, 0); R = [("r1", METAL), ("r2", METAL)]; touch = poly([[0, 0], [10, 0], [10, 10], [0, 10]], ["a0", "j", "a2", "a3"]); touch[1] = ("j", [[10, 0], [10, 10]], 1, 2); touch += [("b0", [[10, 0], [20, 0]], 2, 0), ("b1", [[20, 0], [20, 10]], 2, 0), ("b2", [[20, 10], [10, 10]], 2, 0)]; print("what it says when something is missing")
    refuses("nothing set", "nosource", lambda: go(s, R, [])); refuses("one voltage only", "nosource", lambda: go(s, R, [tab("a", "r1", U=5.0)])); refuses("electrodes that touch", "short", lambda: go(touch, R, [tab("a", "r1", U=5.0), tab("b", "r2", U=0.0)])); refuses("charge in metal", "charge", lambda: go(s, R, [], more=dict(charges=[dict(region="r1", Q=1e-9)])))

if __name__ == "__main__":
    want = sys.argv[1:]
    for n, f in TESTS.items():
        if not want or any(w in n for w in want): f()
    print("problems:", bad); sys.exit(bad > 0)
