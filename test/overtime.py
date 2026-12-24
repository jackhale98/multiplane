"""Change over time against closed-form answers. Usage: python test/overtime.py [part of a name ...]"""
import math, sys, os, time
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"), os.path.dirname(os.path.abspath(__file__))]
import fast, engine, cases, numpy as np
from cases import mat, poly, arc, P
bad = 0; TESTS = {}
def test(f): TESTS[f.__name__] = f; return f
def box(n, x0, y0, x1, y1, l=1, o=0, h=None): return [(*q, h) for q in poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], [f"{n}{i}" for i in range(4)], l, o)]
T_ = ["var", "t"]
def go(segs, regs, bcs, probes, clock, mode="strain", h=5, thick=1000.0, physics={}, **k):
    o = engine.solve(cases.job(segs, regs, bcs, probes, mode, thick, h, physics, time=clock, **k)); M = o["meta"]; o["t"] = np.array(M["clock"]["times"]); o["s"] = {i: np.array([np.nan if q is None else q for q in s["v"]]) for i, s in M["series"].items()}; o["err"] = {i: s["error"] for i, s in M["series"].items() if "error" in s}; return o
def note(o): c = o["meta"]["clock"]["runs"]; return "; ".join(f"{q['steps']} steps ({q['rejected']} redone)" for q in c.values()) + f", {o['meta']['seconds']:.1f} s"
def show(name, rows, o=None):
    global bad; print(name + (f"  [{note(o)}]" if o else ""))
    for lab, got, ref, tol in rows: ok = abs(got - ref) <= tol * abs(ref) if ref else abs(got) <= tol; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {lab:58s} {got:12.6g}  reference {ref:12.6g}  {100 * (got / ref - 1) if ref else 0:+.3f}%")
def worst(name, o, sid, f, tol, size, since=0.0):      # the largest difference from a curve, in units of its size
    global bad; t = o["t"]; i = t >= since; e = np.abs(o["s"][sid][i] - np.array([f(q) for q in t[i]])) / size; k = int(np.argmax(e)); ok = e[k] <= tol; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {name:58s} off by at most {100 * e[k]:.3f}% at t = {t[i][k]:.4g}   [{note(o)}]")

@test
def lump():      # a small block cooled by air: one temperature, a plain exponential; then heated by a power that switches on and off
    rho, cp, h = 7800.0, 460.0, 20.0; a = .02; tau = rho * cp * a * a / (4 * a * h); M = mat(k=2000.0, rho=rho, cp=cp); b = box("e", 0, 0, 20, 20); air = dict(kind="convection", edges=["e0", "e1", "e2", "e3"], h=h, Tinf=20.0); pr = [P("T", "region", "T", agg="avg", regions=["r1"]), P("q", "edge", "heat", agg="total", edges=["e0", "e1", "e2", "e3"])]
    o = go(b, [("r1", M)], [air], pr, dict(end=3 * tau), h=8, physics=dict(heat=True), Tref=100); show("block that cools in air", [("temperature after three time constants", o["s"]["T"][-1], 20 + 80 * math.exp(-3), 2e-4), ("heat lost at the start, W", o["s"]["q"][0], -80 * h * 4 * a, 5e-3), ("heat lost at the end, W", o["s"]["q"][-1], -80 * math.exp(-3) * h * 4 * a, 2e-3)], o); worst("the whole curve", o, "T", lambda t: 20 + 80 * math.exp(-t / tau), 2e-4, 80)
    on, off = 300.0, 500.0; edges = [q for k in range(4) for q in (k * 800.0 + 300, k * 800.0 + 800)]; Pw = 400.0; pulse = ["*", Pw, ["step", 0]]; pulse = ["*", Pw, ["call", "step", ["-", on, ["call", "mod", T_, on + off]]]]
    o = go(b, [("r1", M)], [air], pr, dict(end=3200.0, stops=edges, jumps=edges), h=8, physics=dict(heat=True), Tref=20, sources=[dict(region="r1", P=pulse)])
    def f(t):
        T, now = 0.0, 0.0; up = Pw / (h * 4 * a)
        while now < t - 1e-9:
            for d, tgt in ((on, up), (off, 0.0)):
                s = min(d, t - now); T = tgt + (T - tgt) * math.exp(-max(s, 0) / tau); now += max(s, 0)
        return 20 + T
    worst("power on for 300 s, off for 500 s", o, "T", f, 3e-4, max(f(t) - 20 for t in (300, 1100, 1900, 2700)))

@test
def slab():      # half of a wall whose face suddenly gets hot, and one whose face temperature swings
    L, k, rho, cp = .05, 50.0, 7800.0, 460.0; al = k / rho / cp; s = box("e", 0, 0, 50, 10); M = mat(k=k, rho=rho, cp=cp)
    pr = [P("mid", "point", "T", x=0.0, y=5.0), P("q", "edge", "heat", agg="total", edges=["e1"]), P("quarter", "point", "T", x=25.0, y=5.0)]; exact = lambda x, t: 100 - 100 * sum(4 / math.pi * (-1) ** n / (2 * n + 1) * math.exp(-((2 * n + 1) * math.pi / 2 / L) ** 2 * al * t) * math.cos((2 * n + 1) * math.pi * x / 2 / L) for n in range(300))
    end = L * L / al; o = go(s, [("r1", M)], [dict(kind="temperature", edges=["e1"], T=100.0)], pr, dict(end=end), h=4, physics=dict(heat=True), Tref=0); worst("face jumps to 100 degrees: the middle", o, "mid", lambda t: exact(0, t), 2e-3, 100, end / 100); worst("half way in", o, "quarter", lambda t: exact(.025, t), 2e-3, 100, end / 100)
    flux = lambda t: 2 * 100 * k / L * sum(math.exp(-((2 * n + 1) * math.pi / 2 / L) ** 2 * al * t) for n in range(300)) * .01; i = len(o["t"]) // 4; show("   heat through the face", [("at a quarter of the time, W", o["s"]["q"][i], flux(o["t"][i]), 5e-3), ("at the end, W", o["s"]["q"][-1], flux(o["t"][-1]), 5e-3)])
    w = 2 * math.pi / 60; d = math.sqrt(2 * al / w); s2 = box("e", 0, 0, 200, 10); o = go(s2, [("r1", M)], [dict(kind="temperature", edges=["e3"], T=["*", 10, ["call", "sin", ["*", w, T_]]])], [P("T", "point", "T", x=1e3 * d, y=5.0)], dict(end=600.0, frames=120, hmax=5), h=5, physics=dict(heat=True), Tref=0)
    worst("a swing of 60 s, one depth in", o, "T", lambda t: 10 * math.exp(-1) * math.sin(w * t - 1), 1e-2, 10 * math.exp(-1), 420)

def bessel(n, z):      # J0 and J1 of a complex number
    s, q = 0, (z / 2) ** n / math.factorial(n)
    for k in range(200): s += q; q *= -(z / 2) ** 2 / ((k + 1) * (k + 1 + n))
    return s
def fourier(t, v, w): A = np.c_[np.cos(w * t), -np.sin(w * t), np.ones(len(t))]; q = np.linalg.lstsq(A, v, rcond=None)[0]; return q[0] + 1j * q[1]      # v = Re(c exp(jwt)) + mean

SG, F0 = 5.8e7, 50.0; W0 = 2 * math.pi * F0; COS = ["call", "cos", ["*", W0, T_]]
def rod(a, h): return [("e", q, 1, 0, h) for q in arc((0, 0), a, 0, 2 * math.pi)]
@test
def skin():      # a thick copper bar: how current crowds to its surface, and what a field from outside does to it
    a, mu0 = 20.0, 4e-7 * math.pi; R = a * 1e-3; k = np.sqrt(-1j * W0 * mu0 * SG); I0 = 1000.0; M = mat(sigma=SG); clock = dict(end=.06, frames=180); pr = [P("loss", "region", "meddy", regions=["r1"]), P("mid", "region", "Jc", agg="min", regions=["r1"]), P("Jx", "point", "Jc", x=15.0, y=0.0), P("Bx", "point", "By", x=18.0, y=0.0), P("V", "region", "mvolt", regions=["r1"]), P("I", "region", "mcur", regions=["r1"])]
    o = go(rod(a, 3), [("r1", M)], [], pr, clock, h=4, physics=dict(magnetic=True), magnetics=dict(coils=[dict(id="c", parts=[dict(region="r1", way=1)], N=1, I=["*", I0, COS], fill=1.0, solid=True)])); late = o["t"] > .0399; t = o["t"][late]
    Rac = lambda r: I0 / (2 * math.pi * R) * k * bessel(0, k * r) / bessel(1, k * R); P_ = .5 * I0 ** 2 * (k / (2 * math.pi * R * SG) * bessel(0, k * R) / bessel(1, k * R)).real; Rdc = 1 / (SG * math.pi * R * R)
    B = fourier(t, o["s"]["Bx"][late], W0); Bt = mu0 * I0 / (2 * math.pi * R) * bessel(1, k * .018) / bessel(1, k * R); J = fourier(t, np.where(np.cos(W0 * t + np.angle(Rac(.015))) > 0, 1, -1) * o["s"]["Jx"][late], W0); V = fourier(t, o["s"]["V"][late], W0)
    show("solid bar carrying 1000 A at 50 Hz", [("heat over direct-current heat", np.trapezoid(o["s"]["loss"][late], t) / (t[-1] - t[0]) / (.5 * I0 ** 2 * Rdc), P_ / (.5 * I0 ** 2 * Rdc), 5e-3), ("field 2 mm below the surface, T", abs(B), abs(Bt), 3e-3), ("   its lag, degrees", math.degrees(np.angle(B)), math.degrees(np.angle(Bt)), 1e-2), ("current density 5 mm below the surface", abs(J), abs(Rac(.015)), 1e-2), ("voltage in step with the current, V per m", V.real, 2 * P_ / I0, 1e-2)], o)
    B0 = .1; o = go(rod(a, 3), [("r1", M)], [], [P("loss", "region", "meddy", regions=["r1"]), P("By", "point", "By", x=0.0, y=0.0)], clock, h=4, physics=dict(magnetic=True), magnetics=dict(coils=[], outside=[0.0, ["*", B0, COS]], eddy=["r1"])); C = 2 * B0 * R / (k * R * bessel(0, k * R)); r = (np.arange(4000) + .5) / 4000 * R; Pl = .5 * SG * W0 ** 2 * math.pi * float((np.abs(C * bessel(1, k * r)) ** 2 * r).sum() * R / 4000); B = fourier(t, o["s"]["By"][late], W0); Bc = C * k / 2
    show("bar in a field that swings at 50 Hz", [("mean heat, W per m", np.trapezoid(o["s"]["loss"][late], t) / (t[-1] - t[0]), Pl, 5e-3), ("field in the middle, T", abs(B), abs(Bc), 5e-3), ("   its lag, degrees", math.degrees(np.angle(B)), math.degrees(np.angle(Bc)), 5e-3)], o)

@test
def billet():      # a long round bar along a field that swings: the round-part version of the same thing
    R, L_ = .01, .3; k = np.sqrt(-1j * W0 * 4e-7 * math.pi * SG); B0 = .1; o = go(box("a", 0, -150, 10, 150, 1, 0, 3), [("r1", mat(sigma=SG))], [], [P("B0", "point", "By", x=.001, y=0.0), P("Bm", "point", "By", x=7.0, y=0.0), P("J", "point", "Jc", x=8.0, y=0.0)], dict(end=.04, frames=160), "axi", 6, physics=dict(magnetic=True), magnetics=dict(coils=[], outside=[0.0, ["*", B0, COS]], eddy=["r1"])); l = o["t"] > .0199; t = o["t"][l]; f = lambda r: B0 * bessel(0, k * r) / bessel(0, k * R); Jx = B0 / (4e-7 * math.pi) * k * bessel(1, k * .008) / bessel(0, k * R)
    a, m = fourier(t, o["s"]["B0"][l], W0), fourier(t, o["s"]["Bm"][l], W0); J = fourier(t, np.where(np.cos(W0 * t + np.angle(Jx)) > 0, 1, -1) * o["s"]["J"][l], W0); show("long round bar along a swinging field", [("field on the axis, T", abs(a), abs(f(0)), 1e-2), ("   its lag, degrees", math.degrees(np.angle(a)), math.degrees(np.angle(f(0))), 1e-2), ("field at 7 mm, T", abs(m), abs(f(.007)), 1e-2), ("induced current at 8 mm", abs(J), abs(Jx), 1e-2)], o)

@test
def coilrise():      # a coil switched on to a battery, then shorted: the current follows L and R
    s = box("a", 10, -10, 20, 10); M = mat(sigma=SG); m = lambda **k: dict(coils=[dict(id="c", parts=[dict(region="r1", way=1)], N=500, fill=.6, **k)]); st = engine.solve(cases.job(s, [("r1", M)], [], [P("L", "region", "mind", regions=["r1"]), P("R", "region", "mres", regions=["r1"])], "axi", 1000.0, 2, dict(magnetic=True), magnetics=m(I=1.0))); L, R = (q["value"] for q in st["meta"]["probes"]); tau = L / R
    off = 4 * tau; o = go(s, [("r1", M)], [], [P("I", "region", "mcur", regions=["r1"]), P("L", "region", "mind", regions=["r1"]), P("link", "region", "mlink", regions=["r1"]), P("Q", "region", "mloss", regions=["r1"])], dict(end=8 * tau, stops=[off], jumps=[off]), "axi", 2, physics=dict(magnetic=True), magnetics=m(U=["*", 12, ["call", "step", ["-", off, T_]]])); f = lambda t: 12 / R * ((1 - math.exp(-t / tau)) if t <= off else (1 - math.exp(-4)) * math.exp(-(t - off) / tau))
    worst("current of a coil on 12 V, then shorted", o, "I", f, 1e-3, 12 / R); worst("flux through its turns", o, "link", lambda t: L * f(t), 1e-3, 12 / R * L); show("   the same coil, steady solve", [("inductance, H", o["s"]["L"][-1], L, 1e-6)])

@test
def beam():      # a slim cantilever: pushed all at once, then with damping, and shaken at its root
    L, b, E, rho = .2, .002, 200e9, 7800.0; I = b ** 3 / 12; F = -10.0; st = F * L ** 3 / (3 * E * I); lam = (1.87510407, 4.69409113, 7.85475744, 10.99554073); wn = [q * q * math.sqrt(E * I / (rho * b * L ** 4)) for q in lam]; s = box("e", 0, 0, 200, 2); M = mat(E=E, nu=0.0, rho=rho); pr = [P("uy", "edge", "uy", agg="avg", edges=["e1"]), P("R", "edge", "Ry", agg="total", edges=["e3"]), P("M", "region", "svm", agg="max", regions=["r1"])]; T1 = 2 * math.pi / wn[0]
    kw = dict(mode="stress", h=2, thick=1000.0, physics=dict(structure=True)); o = go(s, [("r1", M)], [dict(kind="fixed", edges=["e3"]), dict(kind="force", edges=["e1"], Fx=0, Fy=F)], pr, dict(end=3 * T1, frames=120, inertia=True), **kw)
    f = lambda t: st * sum(12 / q ** 4 * (1 - math.cos(w * t)) for q, w in zip(lam, wn)); worst("pushed all at once", o, "uy", f, .02, 2 * abs(st)); show("   the same", [("largest movement over the steady one", np.abs(o["s"]["uy"]).max() / abs(st), max(abs(f(t)) for t in o["t"]) / abs(st), 1.5e-2), ("its slowest swing, Hz", o["meta"]["clock"]["runs"]["movement at"]["f1"], wn[0] / 2 / math.pi, 3e-3)])
    z = .05; wd = wn[0] * math.sqrt(1 - z * z); o = go(s, [("r1", M)], [dict(kind="fixed", edges=["e3"]), dict(kind="force", edges=["e1"], Fx=0, Fy=F)], pr, dict(end=6 * T1, frames=180, inertia=True, damping=z), **kw); worst("with 5% damping, once the quick swings are gone", o, "uy", lambda t: st * (1 - .97069 * math.exp(-z * wn[0] * t) * (math.cos(wd * t) + z * wn[0] / wd * math.sin(wd * t))), .02, 2 * abs(st), 2 * T1); show("   the same", [("push at the root in the end, N", o["s"]["R"][-1], -F * (1 - 1.566 * math.exp(-z * 12 * math.pi) * (math.cos(wd * 6 * T1) + z * math.sin(wd * 6 * T1))), .015)])
    o = go(s, [("r1", M)], [dict(kind="displacement", edges=["e3"], ux=0, uy=["*", 1e-3, ["call", "sin", ["*", 3 * wn[0], T_]]])], pr, dict(end=3 * T1, frames=120, inertia=True, tol=1e-3), **kw)
    def g(t):      # movement relative to the root: each swing is driven by -rho b d2y/dt2 with share 2 sg / lam
        y, w = 1e-6, 3 * wn[0]; tot = y * math.sin(w * t)
        for n_ in range(16): q = lam[n_] if n_ < 4 else (n_ + .5) * math.pi; wk = q * q * math.sqrt(E * I / (rho * b * L ** 4)); sg = (math.cosh(q) + math.cos(q)) / (math.sinh(q) + math.sin(q)); tip = 2 * (-1) ** n_; tot += tip * (2 * sg / q) * y * w * w / (wk * wk - w * w) * (math.sin(w * t) - w / wk * math.sin(wk * t)) - tip * (2 * sg / q) * y * w / wk * math.sin(wk * t)
        return tot
    worst("shaken at its root", o, "uy", g, .04, max(abs(g(q)) for q in np.linspace(0, 3 * T1, 400)))

@test
def shock():      # a hot plate quenched on both faces: stress follows the temperature
    k, rho, cp, E, al = 50.0, 7800.0, 460.0, 200e9, 1.2e-5; L = .02; a = k / rho / cp; h = 4000.0; M = mat(k=k, rho=rho, cp=cp, E=E, nu=0.3, alpha=al); s = box("e", 0, 0, 20, 160)
    o = go(s, [("r1", M)], [dict(kind="roller", edges=["e3", "e0"]), dict(kind="convection", edges=["e1"], h=h, Tinf=20.0)], [P("s", "point", "syy", x=19.9999, y=20.0), P("m", "point", "syy", x=0.0, y=20.0), P("T", "point", "T", x=19.9999, y=20.0)], dict(end=60.0), mode="stress", h=4, physics=dict(heat=True, structure=True), Tref=220)
    from math import tan, sin, cos; Bi = h * L / k; z = []
    for n in range(60):
        lo, hi = n * math.pi + 1e-9, n * math.pi + math.pi / 2 - 1e-9
        for _ in range(80): m = (lo + hi) / 2; lo, hi = (m, hi) if m * tan(m) < Bi else (lo, m)
        z.append(lo)
    C = [4 * sin(q) / (2 * q + sin(2 * q)) for q in z]; T = lambda X, t: 20 + 200 * sum(c * math.exp(-q * q * a * t / L / L) * cos(q * X) for c, q in zip(C, z)); Tm = lambda t: 20 + 200 * sum(c * math.exp(-q * q * a * t / L / L) * sin(q) / q for c, q in zip(C, z)); sg = lambda X: (lambda t: E * al * (Tm(t) - T(X, t)))
    pk = max(sg(1.0)(t) for t in np.linspace(.05, 60, 600)); worst("quenched plate: temperature of the face", o, "T", lambda t: T(1.0, t), 3e-3, 200, .3); worst("   stress in the face", o, "s", sg(1.0), .01, pk, .3); worst("   stress in the middle", o, "m", sg(0.0), .01, pk, .3)

def follow(f, T, end, n=4000):      # one equation, very finely
    h = end / n; out = [T]
    for i in range(n): t = i * h; a = f(t, T); b = f(t + h / 2, T + h / 2 * a); c = f(t + h / 2, T + h / 2 * b); d = f(t + h, T + h * c); T += h / 6 * (a + 2 * b + 2 * c + d); out.append(T)
    return lambda t: float(np.interp(t, np.linspace(0, end, n + 1), out))
TV = ["var", "T"]
@test
def lump2():      # properties and losses that change with temperature: a glowing block, and a wire on a pulsed voltage
    rho, a = 7800.0, .02; M = mat(k=3000.0, rho=rho, cp=["+", 400, ["*", .4, TV]]); b = box("e", 0, 0, 20, 20); ed = ["e0", "e1", "e2", "e3"]
    o = go(b, [("r1", M)], [dict(kind="radiation", edges=ed, eps=.8, Tamb=20.0)], [P("T", "region", "T", agg="avg", regions=["r1"])], dict(end=3000.0), h=8, physics=dict(heat=True), Tref=900); worst("block that glows, heat capacity rising with temperature", o, "T", follow(lambda t, T: -.8 * 5.670374e-8 * 4 / a * ((T + 273.15) ** 4 - 293.15 ** 4) / rho / (400 + .4 * T), 900.0, 3000.0), 1e-3, 880)
    s = box("e", 0, 0, 100, 10); sg = ["/", 5.8e7, ["+", 1, ["*", .0039, ["-", TV, 20]]]]; M = mat(k=400.0, rho=8960.0, cp=385.0, sigma=sg); V = 1.0; on, per = .5, 1.0; cuts = [.5, 1.0, 1.5, 2.0, 2.5]; volt = ["*", V, ["call", "step", ["-", on, ["call", "mod", T_, per]]]]
    o = go(s, [("r1", M)], [dict(kind="voltage", edges=["e3"], V=0), dict(kind="voltage", edges=["e1"], V=volt)], [P("T", "region", "T", agg="avg", regions=["r1"]), P("I", "edge", "current", agg="total", edges=["e1"])], dict(end=3.0, stops=cuts, jumps=cuts), h=5, physics=dict(heat=True, electric=True), Tref=20)
    G = follow(lambda s_, T: 5.8e7 / (1 + .0039 * (T - 20)) * (V / .1) ** 2 / 8960 / 385, 20.0, 1.5); g = lambda t: G(.5 * (t // 1) + min(t % 1, .5)) if t < 3 else G(1.5); worst("wire on a pulsed voltage", o, "T", g, 1e-3, G(1.5) - 20); show("   the same", [("current while on, A", o["s"]["I"][0], 5.8e7 * V / .1 * .01, 1e-3), ("current while off, A", o["s"]["I"][-1], 0, 1e-3)])

@test
def startup():      # fluid between two walls, set moving by a pressure
    H, rho, mu, dp, L = .02, 1000.0, 1.0, 100.0, .1; s = poly([[0, 0], [100, 0], [100, 10], [0, 10]], ["mid", "out", "top", "in"]); h_ = H / 2; nu = mu / rho; G = dp / L / rho
    f = lambda y_: (lambda t: G / (2 * nu) * (h_ * h_ - y_ * y_) - sum(16 * G * h_ * h_ / nu / math.pi ** 3 * (-1) ** n / (2 * n + 1) ** 3 * math.cos((2 * n + 1) * math.pi * y_ / 2 / h_) * math.exp(-((2 * n + 1) * math.pi / 2 / h_) ** 2 * nu * t) for n in range(60)))
    o = go(s, [("f", mat("fluid", rho=rho, mu=mu))], [dict(kind="slip", edges=["mid"]), dict(kind="outlet", edges=["in"], p=dp), dict(kind="outlet", edges=["out"], p=0)], [P("u", "point", "vx", x=50.0, y=.001), P("w", "point", "vx", x=50.0, y=7.0), P("F", "edge", "Fx", agg="total", edges=["top"])], dict(end=.2), h=2.5, physics=dict(flow=True)); pk = f(0)(9)
    worst("fluid between plates starts to move: middle", o, "u", f(0.0), 5e-3, pk); worst("   nearer the wall", o, "w", f(.007), 5e-3, pk); show("   the same", [("drag on the wall in the end, N per m", o["s"]["F"][-1], dp * h_ * (1 - sum(8 / math.pi ** 2 / (2 * n + 1) ** 2 * math.exp(-((2 * n + 1) * math.pi / 2 / h_) ** 2 * nu * .2) for n in range(9))), 2e-3)])

@test
def shedding():      # DFG benchmark 2D-2: swirls behind a cylinder. Reference ranges from Schaefer and Turek (1996). FINER=1.6 takes eight minutes and comes within 3%
    f = float(os.environ.get("FINER", 1)); j = cases.dfg(28 / f, 4.5 / f); s = [(g["id"], g["pts"], g["left"], g["right"], g["h"]) for g in j["segs"]]; bcs = [{k: 1.0 if k == "U" else v for k, v in b.items() if k != "id"} for b in j["bcs"]]
    o = go(s, [("f", mat("fluid", rho=1.0, mu=1e-3))], bcs, [P("Fx", "edge", "Fx", agg="total", edges=["cyl"]), P("Fy", "edge", "Fy", agg="total", edges=["cyl"]), P("pa", "point", "p", x=149.9999, y=200.0), P("pe", "point", "p", x=250.0001, y=200.0)], dict(end=6.0, frames=400), h=28 / f, physics=dict(flow=True)); t = o["t"]; l = t > 4.9; q = .05; cl = o["s"]["Fy"][l] / q; cd = o["s"]["Fx"][l] / q; tl = t[l]; z = [tl[i] - cl[i] * (tl[i + 1] - tl[i]) / (cl[i + 1] - cl[i]) for i in range(len(cl) - 1) if cl[i] < 0 <= cl[i + 1]]; T = (z[-1] - z[0]) / (len(z) - 1)
    show("swirls behind a cylinder, Re 100", [("largest drag coefficient (3.22 to 3.24)", cd.max(), 3.23, 1e-2 if f > 1.5 else 2e-2), ("largest lift coefficient (0.99 to 1.01)", cl.max(), 1.0, 3e-2 if f > 1.5 else .13), ("Strouhal number (0.295 to 0.305)", .1 / T, .3, 1.7e-2)], o)

def coilset(**k): return dict(id="c", parts=[dict(region="coil", way=1)], N=200, fill=.6, **k)
def furnace(h=3): return box("a", 0, -15, 10, 15, 1, 0, 1.5) + box("b", 14, -12, 20, 12, 2, 0)
@test
def induction():      # a coil heats a steel bar through the currents it induces: every joule has to turn up as heat
    st = mat(k=45.0, rho=7850.0, cp=480.0, sigma=6e6, mur=100.0); cu = mat(k=390.0, rho=8960.0, cp=385.0, sigma=SG); I = ["*", 30.0, ["call", "sin", ["*", W0, T_]]]; pr = [P("e", "region", "meddy", regions=["bar"]), P("c", "region", "mloss", regions=["coil"]), P("Tb", "region", "T", agg="avg", regions=["bar"]), P("Tc", "region", "T", agg="avg", regions=["coil"]), P("Fy", "region", "mFy", regions=["bar"])]
    for name, extra in (("a constant permeability", {}), ("iron that saturates", dict(bh=[[.5, 100], [1.0, 300], [1.4, 1000], [1.6, 4000], [1.8, 12000], [2.0, 40000]]))):
        o = go(furnace(), [("bar", {**st, **extra}), ("coil", cu)], [], pr, dict(end=.06, frames=240), "axi", 4, physics=dict(magnetic=True, heat=True), magnetics=dict(coils=[coilset(I=I)], eddy=["bar"]), Tref=20); t = o["t"]; E = {k: np.trapezoid(o["s"][k], t) for k in ("e", "c")}; mb = 7850 * 480 * math.pi * .01 ** 2 * .03; mc = 8960 * 385 * math.pi * (.02 ** 2 - .014 ** 2) * .024; b = o["meta"]["clock"]["balances"][120]["heat"]
        show(f"steel bar in a coil, 50 Hz, {name}", [("energy in the bar, J", mb * (o["s"]["Tb"][-1] - 20), E["e"], 5e-3), ("energy in the coil, J", mc * (o["s"]["Tc"][-1] - 20), E["c"], 5e-3), ("heat stored against heat made, half way, W", b["stored"], b["generated"], 6e-3), ("push along the axis against the largest heat", np.abs(o["s"]["Fy"]).max() / max(o["s"]["e"]), 0, 1e-3)], o)

@test
def getdp():      # the same currents in the same iron with a different program: first-order elements, finer mesh, fixed steps
    import magnets, magnetics as mg, shutil
    if not shutil.which("getdp"): print("getdp isn't installed: left out"); return
    bh = [[.5, 100], [1.0, 300], [1.4, 1000], [1.6, 4000], [1.8, 12000], [2.0, 40000]]; cu = mat(sigma=SG); I = 30.0; wave = ["*", I, ["call", "sin", ["*", W0, T_]]]
    if hasattr(mg, "steel"): B = np.unique(np.r_[np.linspace(.01, 2.0, 60)]); c = mg.steel(bh)[0]; m_ = __import__("ngsolve").Mesh(__import__("netgen.geom2d", fromlist=["unit_square"]).unit_square.GenerateMesh(maxh=1)); magnets.FINE = [(float(b), float(c(__import__("ngsolve").CF(float(b)))(m_(.3, .3)))) for b in B]
    for name, extra in (("a constant permeability", {}), ("iron that saturates", dict(bh=bh))):
        doms = [("bar", mat(sigma=6e6, mur=100.0, **extra)), ("coil", cu)]; end = .02; o = go(furnace(), doms, [], [P("e", "region", "meddy", regions=["bar"])], dict(end=end, frames=200), "axi", 3, physics=dict(magnetic=True), magnetics=dict(coils=[coilset(I=wave)], magnets={}, eddy=["bar"]))
        j = cases.job([(*q[:4], 1.5 if q[0][0] == "a" else 3) for q in furnace()], doms, [], [], "axi", 1000.0, 3.0, dict(magnetic=True), magnetics=dict(coils=[coilset(I=I)], magnets={}, eddy=["bar"])); g = [magnets.getdp(j, 3.0, over=(end, 80, F0), finer=k) for k in (0, 1)]; Q = g[1]["Q"] + (g[1]["Q"] - g[0]["Q"]) / 3; t = g[1]["t"]
        show(f"bar in a coil against GetDP with {g[0]['nodes']} and {g[1]['nodes']} points, {name}", [("heat made in one swing, J", np.trapezoid(o["s"]["e"], o["t"]), np.trapezoid(Q, t), 2.5e-2), ("largest heat, W", o["s"]["e"].max(), Q.max(), 2e-2), ("   at time, ms (it is a flat top)", 1e3 * o["t"][np.argmax(o["s"]["e"])], 1e3 * t[np.argmax(Q)], 7e-2)], o)

@test
def pieces():      # parts of the solver together: each has to end at its steady answer
    b = cases.bracket(); base = dict(regs=[(d["id"], d["mat"]) for d in b["domains"]], segs=[(g["id"], g["pts"], g["left"], g["right"], g["h"]) for g in b["segs"]]); bcs = [{k: v for k, v in q.items() if k != "id"} for q in b["bcs"]]; regs = [(n, {**m, "rho": 7800.0, "cp": 460.0}) for n, m in base["regs"]]; ref = {q["id"]: q["value"] for q in engine.solve({**b, "ccx": False})["meta"]["probes"]}
    for name, ph in (("bracket", {}), ("bracket, large movements", dict(largeDeflection=True))):
        if ph: ref = {q["id"]: q["value"] for q in engine.solve({**b, "ccx": False, "physics": {**b["physics"], **ph}})["meta"]["probes"]}
        o = go(base["segs"], regs, bcs, [{k: v for k, v in q.items()} for q in b["probes"]], dict(end=3000.0, frames=12), "stress", 4, 8.0, dict(structure=True, heat=True, **ph), Tref=20); show(f"{name}: heat and stress settle", [(k, o["s"][k][-1], ref[k], 2e-3) for k in ref], o)
    c = cases.cavity(1e4, 100); s = [(g["id"], g["pts"], 1, 0, 60) for g in c["segs"]]; st = {q["id"]: q["value"] for q in engine.solve({**c, "segs": [{**g, "h": 60} for g in c["segs"]]})["meta"]["probes"]}; o = go(s, [("f", mat("fluid", mu=0.71, beta=1e4 * 0.71 / 9.81))], [{k: v for k, v in q.items() if k != "id"} for q in c["bcs"]], c["probes"], dict(end=1.0, frames=20), h=100, physics=dict(heat=True, flow=True), gravity=[0, -9.81], Tref=0); show("warm fluid in a closed box settles", [(k, o["s"][k][-1], st[k], 3e-3) for k in st], o)
    o = go(s, [("f", mat("fluid", mu=0.71, beta=1e4 * 0.71 / 9.81))], [{k: v for k, v in q.items() if k != "id"} for q in c["bcs"]], c["probes"], dict(end=.2, frames=5, start=dict(heat=True)), h=100, physics=dict(heat=True, flow=True), gravity=[0, -9.81], Tref=0); show("   started from its settled state", [(k, o["s"][k][0], st[k], 1e-3) for k in st] + [(k, o["s"][k][-1], st[k], 1e-3) for k in st], o)

@test
def loose():      # nothing holds the part: a push sets it moving as a whole, and heat stays inside it
    M = mat(E=200e9, nu=.3, rho=7800.0, k=45.0, cp=460.0); b = box("e", 0, 0, 40, 20); m = 7800 * .04 * .02 * .01; F = 100.0; T = 2e-3; pr = [P("ux", "region", "ux", agg="avg", regions=["r1"]), P("uy", "region", "uy", agg="avg", regions=["r1"])]
    for name, ph in (("free block", {}), ("free block, large movements", dict(largeDeflection=True))):
        o = go(b, [("r1", M)], [dict(kind="force", edges=["e1"], Fx=F, Fy=0)], pr, dict(end=T, frames=20, inertia=True, damping=0.0), "stress", 8, 10.0, dict(structure=True, **ph)); show(f"{name}, pushed", [("way it has gone at the end, mm", 1e3 * o["s"]["ux"][-1], 1e3 * F * T * T / 2 / m, 2e-4), ("   half way, mm", 1e3 * o["s"]["ux"][10], 1e3 * F * T * T / 8 / m, 1e-3), ("   sideways, mm", 1e3 * o["s"]["uy"][-1], 0, 1e-6)], o)
    L, h = .2, .004; f1 = 4.73004 ** 2 / (2 * math.pi * L * L) * math.sqrt(200e9 * h * h / 12 / 7800); m2 = 7800 * L * h * .01; hit = 2e-4; J = F * hit; T2 = 5 / f1
    o = go(box("e", 0, 0, 200, 4), [("r1", mat(E=200e9, nu=0.0, rho=7800.0))], [dict(kind="force", edges=["e0"], Fx=0, Fy=["*", F, ["call", "step", ["-", hit, T_]]])], pr, dict(end=T2, frames=60, inertia=True, damping=.05, stops=[hit], jumps=[hit]), "stress", 4, 10.0, dict(structure=True)); show("a slim bar knocked in the air, 5% damping", [("its slowest swing, Hz", o["meta"]["clock"]["runs"]["movement at"]["f1"], f1, 3e-3), ("way it has gone at the end, mm", 1e3 * o["s"]["uy"][-1], 1e3 * J / m2 * (T2 - hit / 2), 2e-3)], o)
    o = go(b, [("r1", M)], [], [P("T", "region", "T", agg="avg", regions=["r1"])], dict(end=100.0, frames=10), "stress", 8, 10.0, dict(heat=True), sources=[dict(region="r1", P=50.0)], Tref=20); show("block that keeps its heat", [("temperature after 50 W for 100 s", o["s"]["T"][-1], 20 + 5000 / (m * 460), 1e-6), ("heat stored, W", o["meta"]["balance"]["heat"]["stored"], 50.0, 1e-6)], o)

@test
def solidbar():      # two solid bars, there and back, on a voltage: the current it draws, fed back in, has to need that voltage
    s = box("a", -30, -5, -20, 5) + box("b", 20, -5, 30, 5, 2, 0); M = mat(sigma=SG); R = [("p", M), ("q", M)]; pr = [P("V", "region", "mvolt", regions=["p", "q"]), P("I", "region", "mcur", regions=["p", "q"]), P("Q", "region", "mloss", regions=["p", "q"])]; coil = lambda **k: dict(coils=[dict(id="c", parts=[dict(region="p", way=1), dict(region="q", way=-1)], N=1, fill=1.0, solid=True, **k)]); kw = dict(h=6, physics=dict(magnetic=True)); clock = dict(end=.03, frames=150, hmax=5e-4)
    a = go(s, R, [], pr, clock, magnetics=coil(I=["*", 800.0, ["call", "sin", ["*", W0, T_]]]), **kw); V = [[float(t), float(v)] for t, v in zip(a["t"], a["s"]["V"])]; b = go(s, R, [], pr, clock, magnetics=coil(U=["table", T_, V]), **kw); i = a["t"] > .004; off = np.abs(b["s"]["I"] - a["s"]["I"])[i].max(); show("two solid bars on the voltage they need for 800 A", [("largest gap in the current, share of 800 A", off / 800, 0, 6e-3), ("heat made in it, J", np.trapezoid(b["s"]["Q"], b["t"]), np.trapezoid(a["s"]["Q"], a["t"]), 6e-3)], b)
    Rdc = 2 / (SG * 1e-4); o = go(s, R, [], pr, dict(end=.4, frames=40), magnetics=coil(U=.05), **kw); show("   on a steady 0.05 V", [("current in the end, A", o["s"]["I"][-1], .05 / Rdc, 1e-3), ("heat, W", o["s"]["Q"][-1], .05 ** 2 / Rdc, 2e-3)], o)
    s = box("a", 10, -10, 20, 10); m = lambda **k: dict(coils=[dict(id="c", parts=[dict(region="r1", way=1)], N=500, fill=.6, **k)]); st = engine.solve(cases.job(s, [("r1", M)], [], [P("L", "region", "mind", regions=["r1"]), P("R", "region", "mres", regions=["r1"])], "axi", 1000.0, 2, dict(magnetic=True), magnetics=m(I=1.0))); L, R_ = (q["value"] for q in st["meta"]["probes"]); Rx = 5 * R_; tau = L / (R_ + Rx)
    o = go(s, [("r1", M)], [], [P("I", "region", "mcur", regions=["r1"])], dict(end=5 * tau), "axi", 2, physics=dict(magnetic=True), magnetics=m(U=12.0, Rx=Rx)); worst("a coil with a resistor in line", o, "I", lambda t: 12 / (R_ + Rx) * (1 - math.exp(-t / tau)), 1e-3, 12 / (R_ + Rx))

@test
def saturated():      # a coil round iron that saturates, there and back: the voltage it needs for a current, fed in, has to give that current
    s = box("k", 0, -30, 10, 30) + box("w", 13, -20, 23, 20, 2, 0); R = [("k", mat(bh=[[.5, 100], [1.0, 300], [1.4, 1000], [1.6, 4000], [1.8, 12000], [2.0, 40000]])), ("w", mat(sigma=SG))]; pr = [P("V", "region", "mvolt", regions=["w"]), P("I", "region", "mcur", regions=["w"]), P("L", "region", "mlink", regions=["w"]), P("H", "region", "mloss", regions=["w"])]; coil = lambda **k: dict(coils=[dict(id="c", parts=[dict(region="w", way=1)], N=500, fill=.6, **k)]); kw = dict(mode="axi", h=8, physics=dict(magnetic=True)); clock = dict(end=.02, frames=320)
    a = go(s, R, [], pr, clock, magnetics=coil(I=["*", 30.0, ["call", "sin", ["*", W0, T_]]]), **kw); t = a["t"]; b = go(s, R, [], pr, clock, magnetics=coil(U=["table", T_, [[float(q), float(v)] for q, v in zip(t, a["s"]["V"])]]), **kw); I, L, V = (a["s"][k] for k in "ILV"); gap = lambda k: b["s"][k] - a["s"][k]; Ru = a["s"]["H"].max() / 900
    show("coil round iron that saturates", [("current as asked for, A", np.abs(I - 30 * np.sin(W0 * t)).max(), 0, 1e-9), ("voltage against resistance and change of flux, share of the top", np.abs(((V - Ru * I)[1:] + (V - Ru * I)[:-1]) / 2 * np.diff(t) - np.diff(L)).sum() / np.abs(np.diff(L)).sum(), 0, 1e-2)], a)
    show("the same coil, fed with that voltage", [("largest gap in the flux, share of the top", np.abs(gap("L")).max() / L.max(), 0, 5e-3), ("average gap in the current, share of the top", math.sqrt((gap("I") ** 2).mean()) / 30, 0, 2e-2), ("steps thrown away", b["meta"]["clock"]["runs"]["magnetic field at"]["rejected"], 0, 5)], b)
    c = go(s, R, [], pr[1:3], dict(end=.02, frames=16), magnetics=coil(I=["*", 30.0, ["call", "sin", ["*", W0, T_]]]), **kw)      # nothing here remembers, so every moment stands on its own
    show("the same coil with nothing that holds the field back", [("current, A", np.abs(c["s"]["I"] - I[::20]).max(), 0, 1e-9), ("flux, share of the top", np.abs(c["s"]["L"] - L[::20]).max() / L.max(), 0, 1e-3)], c)

@test
def mirrored():      # half of a drawing with a mirror line, and a magnet that also carries currents
    M = mat(sigma=SG); al = mat(sigma=3.5e7); I = ["*", 2000.0, ["call", "sin", ["*", W0, T_]]]; c = lambda *q: dict(coils=[dict(id="c", parts=[dict(region=r, way=w) for r, w in q], N=1, I=I, fill=1.0)], eddy=["pl"]); pr = [P("e", "region", "meddy", regions=["pl"]), P("Fy", "region", "mFy", regions=["pl"])]; kw = dict(h=5, physics=dict(magnetic=True)); clock = dict(end=.02, frames=60)
    f = go(box("a", -24, 6, -14, 16) + box("b", 14, 6, 24, 16, 2, 0) + box("p", -40, -4, 40, 0, 3, 0, 1.5), [("w1", M), ("w2", M), ("pl", al)], [], pr, clock, magnetics=c(("w1", -1), ("w2", 1)), **kw); g = go(box("b", 14, 6, 24, 16) + box("p", 0, -4, 40, 0, 2, 0, 1.5), [("w2", M), ("pl", al)], [dict(kind="mirror", edges=["p3"], way="along")], pr, clock, magnetics=c(("w2", 1)), **kw)
    show("plate under a coil, half of it against all of it", [("heat in one swing, J", 2 * np.trapezoid(g["s"]["e"], g["t"]), np.trapezoid(f["s"]["e"], f["t"]), 5e-3), ("largest push down, N", 2 * g["s"]["Fy"].min(), f["s"]["Fy"].min(), 5e-3)], g)
    a, B0 = 20.0, .1; COSB = ["*", B0, COS]; out = {}
    for n, extra, mg in (("plain", {}, {}), ("magnet", dict(Br=1.2), dict(magnets=dict(r1=dict(kind="angle", angle=30.0))))): o = go(rod(a, 3), [("r1", mat(sigma=SG, mur=1.0, **extra))], [], [P("loss", "region", "meddy", regions=["r1"]), P("By", "point", "By", x=0.0, y=0.0)], dict(end=.03, frames=90), h=4, physics=dict(magnetic=True), magnetics=dict(coils=[], outside=[0.0, COSB], eddy=["r1"], **mg)); i = o["t"] > .008; out[n] = (np.trapezoid(o["s"]["loss"][i], o["t"][i]), np.ptp(o["s"]["By"][i]), o)
    show("a magnet in a field that swings", [("heat made in it, against the same bar without its magnetism", out["magnet"][0], out["plain"][0], 3e-3), ("swing of the field in the middle, T", out["magnet"][1], out["plain"][1], 2e-3)], out["magnet"][2])

@test
def swinging():      # parts with mass under loads of every kind come to rest at the steady answer
    b = cases.bracket(); segs = [(g["id"], g["pts"], g["left"], g["right"], g["h"]) for g in b["segs"]]; regs = [(d["id"], mat(E=200e9, nu=.3, rho=7800.0)) for d in b["domains"]]; bcs = [{k: v for k, v in q.items() if k != "id"} for q in b["bcs"]]
    for name, ph in (("bracket with mass", {}), ("bracket with mass, large movements", dict(largeDeflection=True))):
        only = [q for q in bcs if q["kind"] in ("fixed", "force", "pressure", "roller")]; pr = [q for q in b["probes"] if q["qty"] != "T" and q["qty"] != "heat"]; P_ = dict(structure=True, **ph); ref = {q["id"]: q["value"] for q in engine.solve(cases.job(segs, regs, only, pr, "stress", 8.0, 4, P_, Tref=20))["meta"]["probes"]}
        o = go(segs, regs, only, pr, dict(end=.02, frames=12, inertia=True, damping=.5), "stress", 4, 8.0, P_, Tref=20); show(f"{name}, pushed and damped", [(k, o["s"][k][-1], ref[k], 5e-3) for k in ref], o)
    M = mat(E=200e9, nu=.3, rho=7800.0); s = box("e", 5, 0, 60, 10); pr = [P("ur", "edge", "ux", agg="avg", edges=["e1"]), P("s", "region", "svm", agg="max", regions=["r1"])]; hold = [dict(kind="roller", edges=["e0"])]; w1 = 800.0; st = {q["id"]: q["value"] for q in engine.solve(cases.job(s, [("r1", M)], hold, pr, "axi", 1000.0, 5, dict(structure=True), omega=w1))["meta"]["probes"]}
    o = go(s, [("r1", M)], hold, pr, dict(end=10.0, frames=20, stops=[8.0]), "axi", 5, physics=dict(structure=True), omega=["*", w1, ["call", "min", 1, ["/", T_, 8.0]]]); show("disc brought up to speed", [("growth in the end", o["s"]["ur"][-1], st["ur"], 1e-6), ("   at half speed, a quarter of it", o["s"]["ur"][8], st["ur"] / 4, 1e-4), ("stress in the end", o["s"]["s"][-1], st["s"], 1e-6)], o)
    s = box("e", 0, 0, 100, 10); L = [dict(kind="displacement", edges=[], points=[[0, 0]], ux=0, uy=0), dict(kind="displacement", edges=[], points=[[100, 0]], ux=None, uy=0)]; pr = [P("uy", "point", "uy", x=50.0, y=0.0)]; F = lambda v: [*L, dict(kind="force", edges=[], points=[[50, 10]], Fx=0, Fy=v)]; k = dict(gravity=[0, -9.81]); ph = dict(structure=True, weight=True); ref = engine.solve(cases.job(s, [("r1", M)], F(-100.0), pr, "stress", 10.0, 5, ph, **k))["meta"]["probes"][0]["value"]
    o = go(s, [("r1", M)], F(["*", -100.0, ["call", "min", 1, T_]]), pr, dict(end=2.0, frames=8, stops=[1.0]), "stress", 5, 10.0, ph, **k); show("bar held and pushed at points, with its weight", [("sag in the end, um", 1e6 * o["s"]["uy"][-1], 1e6 * ref, 1e-6)], o)
    o = go(s, [("r1", M)], F(-100.0), pr, dict(end=.05, frames=8, inertia=True, damping=.4), "stress", 5, 10.0, ph, **k); show("   the same with mass, let go at once", [("sag in the end, um", 1e6 * o["s"]["uy"][-1], 1e6 * ref, 2e-3)], o)

@test
def settling():      # more parts of the solver together, each against its steady answer
    st = mat(E=200e9, nu=.3, rho=7800.0, k=45.0, cp=460.0, alpha=1.2e-5); wa = mat("fluid", rho=1000.0, mu=1e-3, k=.6, cp=4180.0); s = box("e", 0, 0, 30, 30) + box("w", 10, 10, 20, 20, 2, 1); R = [("m", st), ("f", wa)]; b = box("e", 0, 0, 30, 10); duct = dict(through=[dict(id="t", regions=["f"], drive="speed", value=.05, T=20, at=.5, regime="laminar")]); T = P("T", "region", "T", agg="max", regions=["m"])
    def like(name, segs, regs, bcs, pr, clock, mode, h, thick, ph, **k): ref = {q["id"]: q["value"] for q in engine.solve(cases.job(segs, regs, bcs, pr, mode, thick, h, ph, Tref=20, **k))["meta"]["probes"]}; o = go(segs, regs, bcs, pr, clock, mode, h, thick, ph, Tref=20, **k); show(name, [(i, o["s"][i][-1], ref[i], 2e-3) for i in ref], o)
    like("block cooled by water that flows through the page", s, R, [dict(kind="heatflux", edges=["e0"], q=5e3), dict(kind="roller", edges=["e0"]), dict(kind="roller", edges=["e3"])], [T, P("Q", "region", "theat", regions=["f"]), P("s", "region", "svm", agg="max", regions=["m"])], dict(end=6000.0, frames=10), "strain", 5, 1000.0, dict(heat=True, structure=True, flow=True), **duct)
    like("beam heated on one side", b, [("m", st)], [dict(kind="temperature", edges=["e0"], T=100.0), dict(kind="temperature", edges=["e2"], T=20.0)], [P("s", "region", "szz", agg="max", regions=["m"]), T], dict(end=60.0, frames=10), "beam", 4, 500.0, dict(heat=True, structure=True), beam=dict(ends="pp", N=-1e3))
    like("plate with mass that heats up at once", b, [("m", st)], [dict(kind="temperature", edges=["e0", "e2"], T=100.0), dict(kind="fixed", edges=["e3"])], [P("u", "edge", "ux", agg="avg", edges=["e1"]), T], dict(end=30.0, frames=10, inertia=True, damping=.2), "stress", 5, 10.0, dict(heat=True, structure=True))

if __name__ == "__main__":
    for n, f in TESTS.items():
        if len(sys.argv) < 2 or any(a in n for a in sys.argv[1:]): f()
    print("problems:", bad); sys.exit(bool(bad))
