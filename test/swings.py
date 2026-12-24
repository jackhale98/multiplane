"""Alternating currents averaged over a swing: against closed-form answers, a different program and runs that follow every swing.
Usage: python test/swings.py [part of a name ...]"""
import math, sys, os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"), os.path.dirname(os.path.abspath(__file__))]
import fast, engine, cases, overtime as ot, numpy as np
from cases import mat, P
from overtime import box, rod, bessel, coilset, furnace, SG, T_
bad = 0; TESTS = {}; MU = 4e-7 * math.pi; RT = math.sqrt(2)
def test(f): TESTS[f.__name__] = f; return f
def go(segs, regs, bcs, probes, coils, f=50.0, mode="strain", h=5, thick=1000.0, physics={}, clock=None, mag={}, **k):
    o = engine.solve(cases.job(segs, regs, bcs, probes, mode, thick, h, dict(magnetic=True, **physics), magnetics={**dict(coils=coils, swing=dict(f=f)), **mag}, **(dict(time=clock) if clock else {}), **k)); M = o["meta"]; o["v"] = {q["id"]: q.get("value", q.get("error")) for q in M["probes"]}
    if clock: o["t"] = np.array(M["clock"]["times"]); o["s"] = {i: np.array([np.nan if q is None else q for q in s["v"]]) for i, s in M["series"].items()}
    return o
def note(o): m = o["meta"]; return f"{m['dofsM']} unknowns, {m['steps'] if 'steps' in m else ''} {m['seconds']:.2f} s"
def show(name, rows, o=None):
    global bad; print(name + (f"  [{note(o)}]" if o else ""))
    for lab, got, ref, tol in rows: ok = isinstance(got, (int, float)) and (abs(got - ref) <= tol * abs(ref) if ref else abs(got) <= tol); bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {lab:62s} {got if isinstance(got, str) else f'{got:12.6g}'}  reference {ref:12.6g}  {100 * (got / ref - 1) if ref and ok else 0:+.3f}%")
def bar(i, regs, **k): return dict(id=i, parts=[dict(region=r, way=w) for r, w in regs], N=1, fill=1.0, solid=True, **k)

@test
def skin():      # a round copper bar: its resistance, inductance and field against Bessel functions, from deep to thin skins
    a = 20.0; R = a * 1e-3; Rdc = 1 / (SG * math.pi * R * R); I = 1000.0
    for f, h in ((50.0, 3), (1000.0, .8)):
        w = 2 * math.pi * f; k = np.sqrt(-1j * w * MU * SG); Z = k / (2 * math.pi * R * SG) * bessel(0, k * R) / bessel(1, k * R); B = lambda r: MU * I * RT / (2 * math.pi * R) * bessel(1, k * r) / bessel(1, k * R); J = lambda r: I / (2 * math.pi * R) * k * bessel(0, k * r) / bessel(1, k * R)
        o = go(rod(a, h), [("r1", mat(sigma=SG))], [], [P("Q", "region", "mloss", regions=["r1"]), P("R", "region", "mres", regions=["r1"]), P("B", "point", "B", x=18.0, y=0.0), P("Bx", "point", "Bx", x=18.0, y=0.0), P("Bo", "point", "B", x=30.0, y=0.0), P("Bf", "point", "B", x=300.0, y=0.0), P("J", "point", "Jc", x=15.0, y=0.0), P("Js", "point", "Jc", x=19.9, y=0.0)], [bar("c", [("r1", 1)], I=I)], f, h=4); v = o["v"]
        show(f"solid bar carrying 1000 A at {f:g} Hz: skin {1e3 * math.sqrt(2 / (w * MU * SG)):.2g} mm deep", [("resistance over direct-current resistance", v["R"] / Rdc, Z.real / Rdc, 2e-3), ("heat, W per m", v["Q"], Z.real * I * I, 2e-3), ("largest field 2 mm below the surface, T", v["B"], abs(B(.018)), 4e-3), ("   sideways there", v["Bx"], 0, 1e-3 * abs(B(.018))), ("field 10 mm outside, T", v["Bo"], MU * I * RT / (2 * math.pi * .03), 1e-3), ("field far outside, T", v["Bf"], MU * I * RT / (2 * math.pi * .3), 1e-3), ("current density 5 mm below the surface, rms", v["J"], abs(J(.015)), 4e-3), ("   right at the surface", v["Js"], abs(J(.0199)), 4e-3)], o)

@test
def outside():      # a bar across a field, and a long round part along one
    a = 20.0; R = a * 1e-3; w = 100 * math.pi; k = np.sqrt(-1j * w * MU * SG); B0 = .1; C = 2 * B0 * R / (k * R * bessel(0, k * R)); r = (np.arange(4000) + .5) / 4000 * R; Pl = SG * w ** 2 * math.pi * float((np.abs(C * bessel(1, k * r)) ** 2 * r).sum() * R / 4000)
    o = go(rod(a, 3), [("r1", mat(sigma=SG))], [], [P("Q", "region", "meddy", regions=["r1"]), P("B", "point", "B", x=0.0, y=0.0), P("Bf", "point", "By", x=0.0, y=900.0)], [], h=4, mag=dict(outside=[0.0, B0], eddy=["r1"])); show("bar in a field of 0.1 T rms at 50 Hz", [("heat, W per m", o["v"]["Q"], Pl, 2e-3), ("largest field in the middle, T", o["v"]["B"], RT * abs(C * k / 2), 2e-3), ("   far away", o["v"]["Bf"], RT * B0, 3e-3)], o)
    R = .01; f = lambda r: B0 * RT * bessel(0, k * r) / bessel(0, k * R); Jx = B0 / MU * k * bessel(1, k * .008) / bessel(0, k * R)
    o = go(box("a", 0, -150, 10, 150, 1, 0, 3), [("r1", mat(sigma=SG))], [], [P("B0", "point", "By", x=.001, y=0.0), P("Bm", "point", "By", x=7.0, y=0.0), P("J", "point", "Jc", x=8.0, y=0.0)], [], mode="axi", h=6, mag=dict(outside=[0.0, B0], eddy=["r1"])); show("long round bar along a field", [("field on the axis, T", o["v"]["B0"], abs(f(0)), 1e-2), ("field at 7 mm, T", o["v"]["Bm"], abs(f(.007)), 1e-2), ("induced current at 8 mm, rms", o["v"]["J"], abs(Jx), 1e-2)], o)

W0 = 100 * math.pi; BH = [[.5, 100], [1.0, 300], [1.4, 1000], [1.6, 4000], [1.8, 12000], [2.0, 40000]]
def wave(a, deg=0.0): return ["*", RT * a, ["call", "cos", ["+", ["*", W0, T_], math.radians(deg)]]]
def last(o, k, swings=1):      # mean, rms and largest over the last swing of a run that follows every one
    t = o["t"]; i = t > t[-1] - .02 * swings - 1e-9; v = o["s"][k][i]; q = t[i]; return np.trapezoid(v, q) / (q[-1] - q[0]), math.sqrt(np.trapezoid(v * v, q) / (q[-1] - q[0])), v[np.abs(v).argmax()]
def both(segs, regs, pr, coils, mode="strain", h=5, thick=1000.0, end=.06, frames=240, mag={}, waves=None, **k):
    """The same thing averaged and swing by swing."""
    phys = k.pop("physics", {}); a = go(segs, regs, k.get("bcs", []), pr, coils, mode=mode, h=h, thick=thick, mag=mag, physics=phys); cs = [{**{q: v for q, v in c.items() if q not in ("phase", "steady")}, **{q: c[q] if c.get("steady") else wave(c[q], c.get("phase", 0)) for q in ("I", "U") if q in c}} for c in coils]
    m = dict(mag); m["outside"] = [wave(q) if q else 0.0 for q in mag["outside"]] if "outside" in mag else [0, 0]; b = ot.go(segs, regs, k.get("bcs", []), [q for q in pr if q["qty"] not in ("mFxp", "mFyp", "mTqp", "mpow", "mpf", "mimp", "mind", "mres")], dict(end=end, frames=frames, tol=1e-3, hmax=5e-4), mode, h, thick, dict(magnetic=True, **phys), magnetics=dict(coils=cs, **m)); return a, b

@test
def steel():      # a bar in a coil: heat, current and force, for even and for saturating steel
    st = mat(sigma=6e6, mur=100.0); cu = mat(sigma=SG); pr = [P("Q", "region", "meddy", regions=["bar"]), P("Fy", "region", "mFy", regions=["bar"]), P("Fp", "region", "mFyp", regions=["bar"]), P("V", "region", "mvolt", regions=["coil"]), P("B", "point", "By", x=3.0, y=2.0), P("lk", "region", "mlink", regions=["coil"]), P("pw", "region", "mpow", regions=["coil"]), P("ql", "region", "mloss", regions=["coil"])]; s = box("a", 0, -15, 10, 15, 1, 0, 1.5) + box("b", 14, -20, 20, 4, 2, 0)
    for name, x_, I, tol in (("even steel", {}, 20.0, 4e-3), ("saturating steel, weak field", dict(bh=BH), 2.0, 1.5e-2), ("saturating steel, strong field", dict(bh=BH), 40.0, 1e-2)):
        a, b = both(s, [("bar", {**st, **x_}), ("coil", cu)], pr, [coilset(I=I)], "axi", 4, mag=dict(eddy=["bar"])); v = a["v"]; sw = a["meta"]["magnetic"]["swing"]
        show(f"{name}, {I:g} A", [("heat in the bar, W", v["Q"], last(b, "Q")[0], tol), ("mean force on the bar, N", v["Fy"], last(b, "Fy")[0], tol), ("largest force on the bar, N", v["Fp"], last(b, "Fy")[2], tol), ("voltage, rms", v["V"], last(b, "V")[1], tol), ("largest flux through the turns, Wb", v["lk"], abs(last(b, "lk")[2]), tol), ("power drawn against heat made, W", v["pw"], v["Q"] + v["ql"], 1e-3), ("   the same from the report", sw["drawn"], sw["lost"], 1e-3)], a); print("   swing by swing:", ot.note(b))

@test
def thin():      # steel no thicker than half a skin, hard in saturation: one even wave gives less than half of the heat
    st = mat(sigma=6e6, bh=BH); cu = mat(sigma=SG); s = box("a", 8, -20, 9.5, 20, 1, 0, 1.5) + box("b", 14, -20, 20, 20, 2, 0); pr = [P("Q", "region", "meddy", regions=["bar"]), P("Fx", "region", "mFy", regions=["coil"]), P("V", "region", "mvolt", regions=["coil"]), P("lk", "region", "mlink", regions=["coil"]), P("pw", "region", "mpow", regions=["coil"]), P("ql", "region", "mloss", regions=["coil"]), P("B", "point", "By", x=8.8, y=0.0)]
    a, b = both(s, [("bar", st), ("coil", cu)], pr, [coilset(I=60.0)], "axi", 6, mag=dict(eddy=["bar"]), end=.03, frames=120); v = a["v"]; sw = a["meta"]["magnetic"]["swing"]; z = go(s, [("bar", st), ("coil", cu)], [], pr[:1], [coilset(I=60.0)], mode="axi", h=6, mag=dict(eddy=["bar"], swing=dict(f=50.0, real=False)))["v"]
    show("thin steel tube in a coil, 60 A", [("heat in the tube, W", v["Q"], last(b, "Q")[0], 2.5e-2), ("   what one even wave makes of it, over that", z["Q"] / v["Q"], sw["real"]["even"], 2e-2), ("voltage, rms", v["V"], last(b, "V")[1], 1e-2), ("largest field in the tube, T", v["B"], abs(last(b, "B")[2]), 1e-2), ("largest flux through the turns, Wb", v["lk"], abs(last(b, "lk")[2]), 1e-2), ("power drawn against heat made, W", v["pw"], v["Q"] + v["ql"], 3e-3)], a); print("   swing by swing:", ot.note(b))

@test
def biased():      # solid steel that a steady coil and a magnet have half filled already, and one whose coil hangs on a voltage
    st = mat(sigma=6e6, bh=BH); cu = mat(sigma=SG); s = box("a", 0, -15, 10, 15, 1, 0, 2) + box("b", 14, -20, 20, -2, 2, 0) + box("d", 14, 2, 20, 20, 3, 0); pr = [P("Q", "region", "meddy", regions=["bar"]), P("F", "region", "mFy", regions=["bar"]), P("Fp", "region", "mFyp", regions=["bar"]), P("V", "region", "mvolt", regions=["w"]), P("I", "region", "mcur", regions=["w"]), P("B", "point", "By", x=3.0, y=2.0)]; w = lambda i, r, **k: dict(id=i, parts=[dict(region=r, way=1)], N=300, fill=.6, **k)
    a, b = both(s, [("bar", st), ("w", cu), ("d", cu)], pr, [w("c", "w", I=10.0), w("d", "d", I=15.0, steady=True)], "axi", 5, mag=dict(eddy=["bar"]), end=.1, frames=200); v = a["v"]; show("steel bar with a steady coil beside the alternating one", [("heat in the bar, W", v["Q"], last(b, "Q")[0], 2e-2), ("mean force on it, N", v["F"], last(b, "F")[0], 2e-2), ("   its largest", v["Fp"], last(b, "F")[2], 2e-2), ("voltage of the alternating coil, rms", v["V"], last(b, "V")[1], 1e-2), ("field deep in the bar, T: a run of 0.6 s ends at", v["B"], 1.0690, 1e-2)], a); print("   swing by swing:", ot.note(b))

@test
def fed():
    st = mat(sigma=6e6, bh=BH); cu = mat(sigma=SG); s = box("a", 0, -15, 10, 15, 1, 0, 2) + box("b", 14, -20, 20, 4, 2, 0); pr = [P("Q", "region", "meddy", regions=["bar"]), P("F", "region", "mFy", regions=["bar"]), P("I", "region", "mcur", regions=["coil"]), P("ql", "region", "mloss", regions=["coil"]), P("pw", "region", "mpow", regions=["coil"])]
    a, b = both(s, [("bar", st), ("coil", cu)], pr, [{q: k for q, k in coilset(I=1.0).items() if q != "I"} | dict(U=30.0)], "axi", 5, mag=dict(eddy=["bar"]), end=.12, frames=240); v = a["v"]; show("steel bar in a coil on 30 V", [("current, A rms", v["I"], last(b, "I")[1], 1e-2), ("heat in the bar, W", v["Q"], last(b, "Q")[0], 2e-2), ("mean force on it, N", v["F"], last(b, "F")[0], 2e-2), ("heat in the coil, W", v["ql"], last(b, "ql")[0], 2e-2), ("power drawn against heat made, W", v["pw"], v["Q"] + v["ql"], 3e-3)], a); print("   swing by swing:", ot.note(b))

@test
def volts():      # solid bars and wound coils on a voltage, a loose plate, two coils out of step
    M = mat(sigma=SG); al = mat(sigma=3.5e7); s = box("a", -30, -5, -20, 5) + box("b", 20, -5, 30, 5, 2, 0) + box("p", -40, -14, 40, -10, 3, 0, 2); pr = [P("I", "region", "mcur", regions=["p"]), P("Q", "region", "mloss", regions=["p"]), P("e", "region", "meddy", regions=["pl"]), P("F", "region", "mFy", regions=["pl"]), P("Fx", "region", "mFx", regions=["q"]), P("Fxp", "region", "mFxp", regions=["q"]), P("pw", "region", "mpow", regions=["p"])]
    a, b = both(s, [("p", M), ("q", M), ("pl", al)], pr, [dict(id="c", parts=[dict(region="p", way=1), dict(region="q", way=-1)], N=1, fill=1.0, solid=True, U=.2)], mag=dict(eddy=["pl"]), h=6, end=.3, frames=900); v = a["v"]; show("two solid bars on 0.2 V over an aluminium plate", [("current, A rms", v["I"], last(b, "I")[1], 5e-3), ("heat in the bars, W", v["Q"], last(b, "Q")[0], 8e-3), ("heat in the plate, W", v["e"], last(b, "e")[0], 8e-3), ("push on the plate, N", v["F"], last(b, "F")[0], 8e-3), ("push on one bar, N", v["Fx"], last(b, "Fx")[0], 8e-3), ("   its largest", v["Fxp"], last(b, "Fx")[2], 8e-3), ("power drawn, W", v["pw"], v["Q"] + v["e"], 1e-6)], a)
    s = box("a", 20, 0, 30, 20) + box("b", 20, 24, 30, 44, 2, 0) + box("d", 0, 10, 14, 34, 3, 0, 2); pr = [P("I1", "region", "mcur", regions=["w1"]), P("V2", "region", "mvolt", regions=["w2"]), P("e", "region", "meddy", regions=["bar"]), P("F", "region", "mFy", regions=["bar"]), P("Fp", "region", "mFyp", regions=["bar"]), P("pw", "region", "mpow", regions=["w1", "w2"]), P("Q", "region", "mloss", regions=["w1", "w2"])]
    a, b = both(s, [("w1", M), ("w2", M), ("bar", al)], pr, [dict(id="c1", parts=[dict(region="w1", way=1)], N=100, fill=.6, U=2.0), dict(id="c2", parts=[dict(region="w2", way=1)], N=100, fill=.6, I=10.0, phase=70.0)], "axi", 4, mag=dict(eddy=["bar"]), end=.12, frames=480); v = a["v"]; show("two coils 70 degrees apart round a bar, one on a voltage", [("current in the first, A rms", v["I1"], last(b, "I1")[1], 4e-3), ("voltage of the second, rms", v["V2"], last(b, "V2")[1], 4e-3), ("heat in the bar, W", v["e"], last(b, "e")[0], 5e-3), ("mean force along the axis, N", v["F"], last(b, "F")[0], 5e-3), ("   its largest", v["Fp"], last(b, "F")[2], 5e-3), ("power drawn, W", v["pw"], v["Q"] + v["e"], 1e-6)], a)

@test
def mixed():      # a steady part as well: a magnet and a steady current next to one that swings, with and without iron
    al = mat(sigma=3.5e7); M = mat(sigma=SG); s = box("a", -30, 0, -10, 12) + box("m", -4, 0, 16, 12, 2, 0) + box("w", 24, 0, 34, 12, 3, 0); pr = [P("F", "region", "mFy", regions=["w"]), P("Fx", "region", "mFx", regions=["mg"]), P("Fxp", "region", "mFxp", regions=["mg"]), P("e", "region", "meddy", regions=["pl"]), P("B", "point", "B", x=20.0, y=6.0)]
    for name, x_, tol in (("magnet, steady current, alternating current and a plate", dict(mur=1.0, sigma=3.5e7), 6e-3), ("the same with a plate of saturating laminated steel", dict(bh=BH), 2e-2)):
        solid = "bh" not in x_; a, b = both(s, [("pl", mat(**x_)), ("mg", mat(mur=1.05, Br=1.2)), ("w", M)], pr[:3] + pr[4:] + pr[3:4] * solid, [dict(id="c", parts=[dict(region="w", way=1)], N=100, fill=.6, I=20.0)], h=4, mag=dict(magnets=dict(mg=dict(kind="angle", angle=0.0)), eddy=["pl"] * solid), end=.06, frames=120); v = a["v"]
        show(name, [("mean push on the coil, over its largest, plus one", 1 + v["F"] / abs(last(b, "F")[2]), 1 + last(b, "F")[0] / abs(last(b, "F")[2]), 2e-3), ("mean force on the magnet, N", v["Fx"], last(b, "Fx")[0], tol), ("   its largest", v["Fxp"], last(b, "Fx")[2], tol), ("largest field between them, T", v["B"], last(b, "B")[2], tol)] + ([("heat in the plate, W", v["e"], last(b, "e")[0], tol)] if solid else []), a)
    c = [dict(id="c", parts=[dict(region="w", way=1)], N=100, fill=.6, I=20.0), dict(id="d", parts=[dict(region="mg", way=1)], N=100, fill=.6, I=50.0, steady=True)]; a, b = both(s, [("pl", al), ("mg", M), ("w", M)], [P("F", "region", "mFx", regions=["w"]), P("Fp", "region", "mFxp", regions=["w"]), P("I", "region", "mcur", regions=["mg"]), P("Q", "region", "mloss", regions=["mg"]), P("e", "region", "meddy", regions=["pl"])], c, h=4, mag=dict(eddy=["pl"]), end=.06, frames=240); v = a["v"]; show("a steady coil beside an alternating one", [("mean push over its largest, plus one", 1 + v["F"] / v["Fp"], 1 + last(b, "F")[0] / last(b, "F")[2], 1e-4), ("   its largest", v["Fp"], last(b, "F")[2], 5e-3), ("steady current, A", v["I"], 50.0, 1e-9), ("heat in the steady coil, W", v["Q"], last(b, "Q")[0], 1e-6), ("heat in the plate, W", v["e"], last(b, "e")[0], 5e-3)], a)

@test
def core():      # a laminated core on mains voltage: the voltage sets the flux, whatever the iron does
    s = box("k", 0, -30, 10, 30) + box("w", 13, -20, 23, 20, 2, 0); R = [("k", mat(bh=BH)), ("w", mat(sigma=SG))]; pr = [P("I", "region", "mcur", regions=["w"]), P("lk", "region", "mlink", regions=["w"]), P("Q", "region", "mloss", regions=["w"]), P("pf", "region", "mpf", regions=["w"]), P("Z", "region", "mimp", regions=["w"]), P("L", "region", "mind", regions=["w"]), P("R", "region", "mres", regions=["w"])]
    for U in (20.0, 60.0):
        a, b = both(s, R, pr, [dict(id="c", parts=[dict(region="w", way=1)], N=500, fill=.6, U=U)], "axi", 8, end=.16, frames=640); v = a["v"]; show(f"coil round laminated iron on {U:g} V", [("current, A rms", v["I"], last(b, "I", 2)[1], 2e-2), ("largest flux through the turns, Wb", v["lk"], np.ptp(b["s"]["lk"][b["t"] > .1399]) / 2, 1e-2), ("heat in the coil, W", v["Q"], last(b, "Q", 2)[0], 4e-2), ("impedance, from its parts", math.hypot(v["R"], W0 * v["L"]), v["Z"], 2e-4), ("power factor", v["R"] / v["Z"], v["pf"], 2e-4), ("voltage over impedance, A", U / v["Z"], v["I"], 1e-6)], a)

SW = ["/", SG, ["+", 1, ["*", .0039, ["-", ["var", "T"], 20]]]]      # copper that carries worse as it warms
def hot(**k): return mat(k=390.0, rho=8960.0, cp=385.0, sigma=SW, **k)
def Rac(T, a=.01, f=50.0): S_ = SG / (1 + .0039 * (T - 20)); k = np.sqrt(-1j * 2 * math.pi * f * MU * S_); return (k / (2 * math.pi * a * S_) * bessel(0, k * a) / bessel(1, k * a)).real
@test
def warming():      # a bar that its own alternating current heats: against every swing, over two hours, and once it has settled
    rc = 8960 * 385 * math.pi * .01 ** 2; s = rod(10.0, 2.5); pr = [P("T", "region", "T", agg="avg", regions=["r1"]), P("Q", "region", "mloss", regions=["r1"])]; c = lambda I: [bar("c", [("r1", 1)], I=I)]; ed = [q[0] for q in s]
    M = mat(k=390.0, rho=8960.0, cp=385.0, sigma=SG); q = dict(h=4, physics=dict(heat=True), Tref=20); a = go(s, [("r1", M)], [], pr, c(70e3), clock=dict(end=.4, frames=80), **q); b = ot.go(s, [("r1", M)], [], pr, dict(end=.4, frames=400, tol=1e-3, hmax=5e-4), "strain", 4, 1000.0, dict(magnetic=True, heat=True), magnetics=dict(coils=[{**c(70e3)[0], "I": wave(70e3)}], magnets={}, outside=[0, 0]), Tref=20)
    show("70 kA for 0.4 s with a fixed conductivity, against every swing", [("warmer by, K", a["s"]["T"][-1] - 20, b["s"]["T"][-1] - 20, 5e-3), ("   half way", np.interp(.2, a["t"], a["s"]["T"]) - 20, np.interp(.2, b["t"], b["s"]["T"]) - 20, 1e-2)], a)      # every swing keeps the conductivity of the start, so only a fixed one compares
    a = go(s, [("r1", hot())], [], pr, c(70e3), clock=dict(end=.4, frames=80), **q); F = ot.follow(lambda t, T: Rac(T) * 70e3 ** 2 / rc, 20.0, .4); show("   with copper that carries worse as it warms, against one equation", [("warmer by, K", a["s"]["T"][-1] - 20, F(.4) - 20, 1e-2), ("   half way", np.interp(.2, a["t"], a["s"]["T"]) - 20, F(.2) - 20, 1e-2)], a)
    h_ = 15.0; G = lambda I: lambda t, T: (Rac(T) * I * I - h_ * 2 * math.pi * .01 * (T - 20)) / rc; air = [dict(kind="convection", edges=ed, h=h_, Tinf=20.0)]
    o = go(s, [("r1", hot())], air, pr, c(900.0), h=4, physics=dict(heat=True), clock=dict(end=7200.0, frames=120), Tref=20); F = ot.follow(G(900.0), 20.0, 7200.0); show("900 A for two hours, cooled by air", [(f"temperature after {m} min", float(np.interp(m * 60, o["t"], o["s"]["T"])), F(m * 60), 3e-3) for m in (5, 20, 60, 120)], o)
    end = F(7200.0)
    for _ in range(60): end -= G(900.0)(0, end) / ((G(900.0)(0, end + .01) - G(900.0)(0, end)) / .01)
    o = go(s, [("r1", hot())], air, pr, c(900.0), h=4, physics=dict(heat=True), Tref=20); show("the same bar once it has settled", [("temperature", o["v"]["T"], end, 3e-3), ("heat, W per m", o["v"]["Q"], Rac(end) * 900 ** 2, 3e-3)], o)

@test
def furnace():      # saturating steel in a coil for minutes, up to where it settles
    st = mat(k=45.0, rho=7850.0, cp=480.0, sigma=["/", 6e6, ["+", 1, ["*", .005, ["-", ["var", "T"], 20]]]], bh=BH); s = ot.furnace(); ed = ["a1", "a2", "b0", "b1", "b2", "b3", "a0"]; air = [dict(kind="convection", edges=ed, h=60.0, Tinf=20.0)]; pr = [P("T", "region", "T", agg="avg", regions=["bar"]), P("Tc", "region", "T", agg="avg", regions=["coil"]), P("e", "region", "meddy", regions=["bar"]), P("c", "region", "mloss", regions=["coil"]), P("pw", "region", "mpow", regions=["coil"])]
    R = [("bar", st), ("coil", hot())]; o = go(s, R, air, pr, [coilset(I=8.0)], mode="axi", h=4, physics=dict(heat=True), clock=dict(end=4000.0, frames=60), mag=dict(eddy=["bar"]), Tref=20); f = go(s, R, air, pr, [coilset(I=8.0)], mode="axi", h=4, physics=dict(heat=True), mag=dict(eddy=["bar"]), Tref=20); g = lambda k: o["s"][k][-1]
    show("steel in a coil for over an hour, against where it settles", [("temperature of the steel", g("T"), f["v"]["T"], 5e-3), ("temperature of the coil", g("Tc"), f["v"]["Tc"], 5e-3), ("heat in the steel, W", g("e"), f["v"]["e"], 1e-2), ("power drawn against heat, W", f["v"]["pw"], f["v"]["e"] + f["v"]["c"], 2e-3)], o)

if __name__ == "__main__":
    for n in [n for n in TESTS if not sys.argv[1:] or any(a in n for a in sys.argv[1:])]: TESTS[n]()
    print("problems:", bad); sys.exit(bad > 0)
