"""What an independent review of the solver found wrong, kept as tests so it stays right.
   python test/review.py [names]      runs the named ones, or all of them, four at a time"""
import sys, os, math, json, subprocess, tempfile, shutil; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "py"), H]
import numpy as np, engine, fast
from concurrent.futures import ProcessPoolExecutor
from cases import job, poly, arc, mat, P
T = ["var", "T"]; TESTS = {}


def test(f): TESTS[f.__name__] = f; return f
def near(what, got, want, tol, floor=0.0): e = abs(got - want) / max(abs(want), floor, 1e-300); return (e <= tol, f"{what:<58} {got:>13.6g}  should be {want:>12.6g}  {100 * e:.2g} %")
def holds(what, ok, note=""): return (bool(ok), f"{what:<58} {note}")
def rect(x0, y0, x1, y1, names=("bot", "right", "top", "left"), l=1, r=0): return poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], names, l, r)
def go(j):
    m = engine.solve(j)["meta"]; return {p["id"]: p.get("value", p.get("error")) for p in m["probes"]}, m
def refused(j):
    try: engine.solve(j); return None
    except engine.EngineError as e: return e
STEEL = mat(E=200e9, rho=7800.0)


@test
def cooling():
    """A bar with mass that stiffens as it cools, under a steady pull. It used to run away, thousands of times off."""
    E0, L, s, out = 200e9, .1, 1e8, []
    for name, end, k in (("1.5 times stiffer", 25.0, {}), ("1.5 times stiffer, 60 moments", 25.0, dict(frames=60)), ("no damping", 25.0, dict(damping=0.0)), ("1.4 times stiffer", 30.0, {})):
        j = job(rect(0, 0, 100, 5), [("r1", mat(E=["*", E0, ["-", 1, ["/", T, 100.0]]], nu=0.0, rho=7800.0, cp=1e-6, k=50.0))], [dict(kind="fixed", edges=["left"]), dict(kind="traction", edges=["right"], tx=s, ty=0), dict(kind="temperature", edges=["left", "right", "bot", "top"], T=["+", 50.0, ["*", (end - 50) / 2, ["var", "t"]]])],
                [P("ux", "edge", "ux", agg="avg", edges=["right"]), P("R", "edge", "Rx", agg="total", edges=["left"])], "stress", 10.0, 5, dict(structure=True, heat=True), Tref=0, time={"end": 2.0, "frames": 20, "inertia": True, "damping": .05, "tol": 2e-3, "start": dict(structure="settled", heat="settled"), **k})
        m = engine.solve(j)["meta"]; ts = np.array(m["clock"]["times"]); ux, R = (np.array(m["series"][q]["v"] if isinstance(m["series"][q], dict) else m["series"][q], float) for q in ("ux", "R")); right = s * L / (E0 * (1 - (50 + (end - 50) * ts / 2) / 100))
        out += [holds(f"{name}: movement at every moment", np.abs(ux / right - 1).max() < 2e-3, f"at most {100 * np.abs(ux / right - 1).max():.2g} % off"), near(f"{name}: support force, N", -R[-1], 5000, 1e-3)]
    return out


@test
def totals():
    """What passes through an edge, where that edge meets another loaded or held one."""
    out = []; L, t, h, k = .05, .005, 50.0, 200.0; m = math.sqrt(2 * h / (k * t)); r = h / (m * k); want = .1 * t * k * m * 80 * (math.sinh(m * L) + r * math.cosh(m * L)) / (math.cosh(m * L) + r * math.sinh(m * L))
    v, _ = go(job(rect(0, 0, 50, 5), [("r1", mat(k=k))], [dict(kind="temperature", edges=["left"], T=100.0), dict(kind="convection", edges=["bot", "top", "right"], h=h, Tinf=20.0)], [P("in", "edge", "heat", agg="total", edges=["left"]), P("out", "edge", "heat", agg="total", edges=["bot", "top", "right"])], "stress", 100.0, 4, dict(heat=True)))
    out += [near("cooling fin: heat in at its foot, W", v["in"], want, 5e-3), near("cooling fin: heat off its sides, W", -v["out"], want, 5e-3)]
    U, mu, W = .01, .1, .06; v, _ = go(job(rect(0, 0, 60, 10), [("f", mat("fluid", rho=1000.0, mu=mu))], [dict(kind="inlet", edges=["left"], U=U, profile="developed"), dict(kind="outlet", edges=["right"], p=0)], [P("one", "edge", "Fx", agg="total", edges=["bot"]), P("both", "edge", "Fx", agg="total", edges=["bot", "top"])], "strain", 1000.0, 2, dict(flow=True)))
    out += [near("channel: drag on one wall, N", v["one"], 6 * mu * U / .01 * W, 5e-3), near("channel: drag on both walls, N", v["both"], 12 * mu * U / .01 * W, 5e-3)]
    v, _ = go(job(rect(0, 0, 60, 40), [("r1", STEEL)], [dict(kind="roller", edges=["left"]), dict(kind="roller", edges=["bot"]), dict(kind="pressure", edges=["right"], p=1e6), dict(kind="pressure", edges=["top"], p=3e5)], [P("Lx", "edge", "Rx", agg="total", edges=["left"]), P("Ly", "edge", "Ry", agg="total", edges=["left"]), P("Bx", "edge", "Rx", agg="total", edges=["bot"]), P("By", "edge", "Ry", agg="total", edges=["bot"])], "stress", 10.0, 10, dict(structure=True)))
    out += [near("block on two rollers: " + q, v[k], w, 1e-4, 400) for q, k, w in (("left, sideways, N", "Lx", 400), ("left, up, N", "Ly", 0), ("below, sideways, N", "Bx", 0), ("below, up, N", "By", 180))]
    # half a turning wall. Its drag needs the whole rate of shear, not only the slope of the speed
    a, b, U, mu = 10.0, 20.0, .01, .5; A, B = a / 1e3, b / 1e3; q = [(f"o{i}", k, 1, 0) for i, k in enumerate(arc((0, 0), b, 0, 2 * math.pi))] + [(f"i{i}", k, 0, 1) for i, k in enumerate(arc((0, 0), a, 0, 2 * math.pi))]
    v, _ = go(job(q, [("f", mat("fluid", rho=1e-3, mu=mu))], [dict(kind="movingwall", edges=[f"o{i}" for i in range(4)], U=U)], [P("F", "edge", "Fx", agg="total", edges=["o0", "o1"])], "strain", 1000.0, 1.5, dict(flow=True)))
    return out + [near("half a turning wall: drag, N", abs(v["F"]), 2 * B * 2 * mu * U / B * A * A / (B * B - A * A), 5e-3)]


@test
def joints():
    """Heat through edges between two parts: the same size and sign however Python orders its sets, and with anything on the edges beside them."""
    s = [("l", [[-20, 10], [-20, 0]], 2, 0), ("b1", [[-20, 0], [0, 0]], 2, 0), ("t1", [[0, 10], [-20, 10]], 2, 0), ("j1", [[0, 0], [0, 10]], 2, 1), ("b2", [[0, 0], [30, 0]], 1, 0), ("t2", [[30, 10], [0, 10]], 1, 0), ("j2", [[30, 0], [30, 10]], 1, 3), ("b3", [[30, 0], [50, 0]], 3, 0), ("r", [[50, 0], [50, 10]], 3, 0), ("t3", [[50, 10], [30, 10]], 3, 0)]
    v, _ = go(job(s, [("A", mat(k=50.0)), ("B", mat(k=50.0)), ("C", mat(k=10.0))], [dict(kind="temperature", edges=["l", "r"], T=0.0)], [P("both", "edge", "heat", agg="total", edges=["j1", "j2"]), P("j1", "edge", "heat", agg="total", edges=["j1"]), P("j2", "edge", "heat", agg="total", edges=["j2"])], "stress", 1000.0, 3, dict(heat=True), sources=[dict(region="A", P=100.0)]))
    out = [near("a part that makes 100 W: through both its joints", v["both"], 100, 1e-6), near("and through one plus the other", v["j1"] + v["j2"], 100, 1e-6)]
    code = "import sys; sys.path[:0] = %r; import review; print(repr(review.beside()))" % [os.path.join(H, "..", "py"), H]; a = [subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": str(k)}, stdout=subprocess.PIPE, text=True) for k in (0, 1, 2)]; a = [eval(p.communicate()[0].strip().splitlines()[-1]) for p in a]
    return out + [near(f"joint beside cooled edges, start {i + 1}, W", q[0], q[1], 2e-3) for i, q in enumerate(a)]
def beside():
    s = [("b1", [[0, 0], [30, 0]], 1, 0), ("j", [[30, 0], [30, 20]], 1, 2), ("t1", [[30, 20], [0, 20]], 1, 0), ("l", [[0, 20], [0, 0]], 1, 0), ("b2", [[30, 0], [70, 0]], 2, 0), ("r", [[70, 0], [70, 20]], 2, 0), ("t2", [[70, 20], [30, 20]], 2, 0)]
    v, m = go(job(s, [("r1", mat(k=50.0)), ("r2", mat(k=15.0))], [dict(kind="temperature", edges=["l"], T=100.0), dict(kind="convection", edges=["b2", "r", "t2"], h=200.0, Tinf=20.0), dict(kind="convection", edges=["b1", "t1"], h=2000.0, Tinf=20.0)], [P("j", "edge", "heat", agg="total", edges=["j"]), P("far", "edge", "heat", agg="total", edges=["b2", "r", "t2"])], "stress", 1000.0, 3, dict(heat=True)))
    return v["j"], -v["far"]


@test
def corners():
    """Two edges moved by a set amount, each in its own direction: the corner they share takes both. And the largest tension counts the stress out of the page."""
    E, nu, out = 200e9, .3, []; s1 = E / (1 - nu * nu) * (.004 + nu * .003); s2 = E / (1 - nu * nu) * (.003 + nu * .004)
    for mode in ("stress", "plate"):
        v, _ = go(job(rect(0, 0, 20, 10), [("r1", mat(E=E, nu=nu))], [dict(kind="roller", edges=["left"]), dict(kind="roller", edges=["bot"]), dict(kind="displacement", edges=["right"], ux=.08), dict(kind="displacement", edges=["top"], uy=.03), *([dict(kind="hinge", edges=["left", "bot"])] if mode == "plate" else [])], [P("vm", "region", "svm", agg="max", regions=["r1"]), P("Rx", "edge", "Rx", agg="total", edges=["right"])], mode, 10.0, 3, dict(structure=True)))
        out += [near(f"{mode}: highest stress, MPa", v["vm"] / 1e6, math.sqrt(s1 * s1 + s2 * s2 - s1 * s2) / 1e6, 1e-3), near(f"{mode}: force it takes, kN", v["Rx"] / 1e3, s1 * 1e-4 / 1e3, 1e-3)]
    a, b, p = 100.0, 105.0, 1e6
    v, _ = go(job(rect(a, 0, b, 60), [("r1", mat(E=E))], [dict(kind="roller", edges=["bot"]), dict(kind="pressure", edges=["left"], p=p), dict(kind="force", edges=["top"], Fx=0, Fy=p * math.pi * (a / 1e3) ** 2)], [P("s1", "region", "s1", agg="max", regions=["r1"])], "axi", 1000.0, 2, dict(structure=True)))
    out.append(near("round vessel: largest tension is the hoop, MPa", v["s1"] / 1e6, (a * a + b * b) / (b * b - a * a), 1e-3))
    v, _ = go(job(rect(0, 0, 40, 25), [("r1", mat(E=E, alpha=1.2e-5, k=50))], [dict(kind="fixed", points=[[0, 0]], edges=[]), dict(kind="roller", edges=["bot"]), dict(kind="temperature", edges=["left", "right"], T=120)], [P("s3", "region", "s3", agg="min", regions=["r1"])], "strain", 1000.0, 5, dict(structure=True, heat=True), Tref=20))
    return out + [near("long section, warmed and held lengthways, MPa", v["s3"] / 1e6, -240, 1e-3)]


@test
def pressing():
    """Under large movement a pressure turns with its edge. Against the curve of a strip without thickness, worked out separately. This one is a hundredth of its length thick, which makes about half a percent."""
    from scipy.integrate import solve_bvp
    L, D, t, E = .2, .002, .01, 200e9; EI = E * t * D ** 3 / 12; out = []
    for m in (4.0, 10.0):
        q = m * EI / L ** 3; s = np.linspace(0, 1, 101); Y = np.zeros((6, 101)); Y[2] = s * L
        for k in np.linspace(.1, 1, 10):
            f = lambda z, Y, k=k: L * np.array([Y[1] / EI, -(Y[5] * np.cos(Y[0]) - Y[4] * np.sin(Y[0])), np.cos(Y[0]), np.sin(Y[0]), -k * q * np.sin(Y[0]), k * q * np.cos(Y[0])]); r = solve_bvp(f, lambda a, c: np.array([a[0], a[2], a[3], c[1], c[4], c[5]]), s, Y, tol=1e-8, max_nodes=20000); s, Y = r.x, r.y
        v, M = go(job(rect(0, 0, 200, 2), [("r1", mat(E=E, nu=0.0))], [dict(kind="fixed", edges=["left"]), dict(kind="pressure", edges=["top"], p=q / t)], [P("ux", "edge", "ux", agg="avg", edges=["right"]), P("uy", "edge", "uy", agg="avg", edges=["right"])], "stress", 10.0, 2, dict(structure=True, largeDeflection=True)))
        out += [near(f"load {m:g}: tip sideways, mm", v["ux"] * 1e3, (Y[2, -1] - L) * 1e3, 1e-2), near(f"load {m:g}: tip down, mm", v["uy"] * 1e3, Y[3, -1] * 1e3, 5e-3), holds(f"load {m:g}: every force is answered", M["left"] < 1e-4, f"{M['left']:.1g} left over")]
    return out


@test
def fluids():
    """Heat made by shear, properties that change with temperature in a flow, and heat a flow only moves about."""
    U, mu, k, d = 10.0, .1, .15, 1e-4; film = lambda h: job(rect(0, 0, 2, .1), [("f", mat("fluid", rho=900.0, mu=mu, k=k, cp=2000.0))], [dict(kind="movingwall", edges=["top"], U=U), dict(kind="outlet", edges=["left", "right"], p=0), dict(kind="temperature", edges=["bot", "top"], T=40.0)], [P("T", "point", "T", x=1.0, y=.05)], "strain", 1000.0, h, dict(flow=True, heat=True), Tref=40)
    v, m = go(film(.05)); out = [near("oil film: middle, °C", v["T"], 40 + mu * U * U / (8 * k), 1e-3), near("oil film: heat it makes, W", m["balance"]["heat"]["generated"], mu * U * U / d * .002, 2e-2)]
    def duct(c, visc, h=2.0): return job(rect(0, 0, 60, 10), [("f", mat("fluid", rho=1000.0, mu=visc, k=.6, cp=c))], [dict(kind="inlet", edges=["left"], U=.01, profile="developed", T=20.0), dict(kind="outlet", edges=["right"], p=0), dict(kind="temperature", edges=["bot", "top"], T=45.0)], [P("T", "edge", "T", agg="avg", edges=["right"]), P("p", "edge", "p", agg="avg", edges=["left"]), P("q", "edge", "heat", agg="total", edges=["bot", "top"])], "strain", 1000.0, h, dict(flow=True, heat=True), Tref=20)
    law = ["*", .02, ["call", "exp", ["/", ["neg", T], 40.0]]]; kept = ["*", .02, ["call", "exp", ["/", ["neg", ["call", "min", 70.0, ["call", "max", 10.0, T]]], 40.0]]]; a, b = go(duct(4180.0, law))[0], go(duct(4180.0, kept))[0]
    out += [near("viscosity that falls steeply: pressure at the inlet, Pa", a["p"], b["p"], 1e-4), near("and the way out, °C", a["T"], b["T"], 1e-4)]
    v, m = go(duct(["+", 4000.0, ["*", 5.0, T]], .02)); c, w = m["balance"]["heat"], go(duct(4150.0, .02))[0]; out += [near("heat capacity that rises: what the walls give, W", v["q"], c["carriedOut"], 2e-2), near("against its value in between, W", v["q"], w["q"], 1e-2), holds("heat that the flow only moves is told apart", c["moved"] > .5 * v["q"], f"{c['moved']:.4g} W")]
    v, m = go(job(rect(0, 0, 40, 20), [("r1", mat(k=50.0))], [dict(kind="temperature", edges=["left"], T=20.0), dict(kind="convection", edges=["right"], h=50.0, Tinf=20.0)], [P("T", "region", "T", agg="max", regions=["r1"])], "stress", 10.0, 5, dict(heat=True)))
    return out + [holds("evenly warm part: the mesh isn't called coarse", m["err"].get("heat", 0) < .01, f"error {100 * m['err'].get('heat', 0):.2g} %")]


@test
def rolling():
    """Rollers on slanted and round edges, and a formula that falls below zero."""
    out = []; c = math.sqrt(.5)      # a square turned by 45 degrees, held by rollers on two sides, squeezed evenly: each side moves only along itself
    q = [[0, 0], [30 * c, 30 * c], [0, 60 * c], [-30 * c, 30 * c]]; v, _ = go(job(poly(q, ["a", "b", "c", "d"]), [("r1", mat(E=200e9, nu=.3))], [dict(kind="roller", edges=["a"]), dict(kind="roller", edges=["d"]), dict(kind="pressure", edges=["b", "c"], p=1e8)], [P("vm", "region", "svm", agg="max", regions=["r1"]), P("s", "region", "syy", agg="avg", regions=["r1"])], "stress", 10.0, 6, dict(structure=True)))
    out += [near("turned square: stress everywhere, MPa", v["vm"] / 1e6, 100, 1e-3), near("and straight up, MPa", v["s"] / 1e6, -100, 1e-3)]
    a, b, p, E, nu = 20.0, 40.0, 1e8, 200e9, .3      # a sleeve on a pin that can't give: only the way out of the round edge is held
    v, _ = go(job([("bot", [[a, 0], [b, 0]], 1, 0), *[("out", k, 1, 0) for k in arc((0, 0), b, 0, math.pi / 2)], ("left", [[0, b], [0, a]], 1, 0), *[("in", k, 1, 0) for k in arc((0, 0), a, math.pi / 2, 0)]], [("r1", mat(E=E, nu=nu))], [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["left"]), dict(kind="roller", edges=["in"]), dict(kind="pressure", edges=["out"], p=p)], [P("u", "edge", "umag", agg="avg", edges=["out"])], "stress", 10.0, 3, dict(structure=True)))
    B = -p / (1 / (1 - nu) + a * a / (b * b * (1 + nu))) / E * 1; A_ = B; u = abs(A_ * b - A_ * a * a / b) / 1e3; out.append(near("sleeve on a stiff pin: outer edge moves in, µm", v["u"] * 1e6, u * 1e6, 3e-3))
    ring = [("o", k, 1, 0) for k in arc((0, 0), 40, 0, 2 * math.pi)] + [("i", k, 0, 1) for k in arc((0, 0), 20, 0, 2 * math.pi)]; e = refused(job(ring, [("r1", STEEL)], [dict(kind="roller", edges=["i"]), dict(kind="force", edges=["o"], Fx=0, Fy=-1000.0)], [], "stress", 10.0, 6, dict(structure=True))); out.append(holds("a disc on a round roller can spin, so it is refused", e and e.code != "internal", e and e.msg[:60]))
    e = refused(job(rect(0, 0, 100, 10), [("r1", mat(k=["-", 50.0, ["*", 2.0, T]]))], [dict(kind="temperature", edges=["left"], T=20.0), dict(kind="temperature", edges=["right"], T=24.0)], [], "stress", 10.0, 5, dict(heat=True))); out.append(holds("conductivity still above zero is taken", e is None))
    e = refused(job(rect(0, 0, 100, 10), [("r1", mat(k=["-", 50.0, ["*", 2.0, T]]))], [dict(kind="temperature", edges=["left"], T=20.0), dict(kind="temperature", edges=["right"], T=30.0)], [], "stress", 10.0, 5, dict(heat=True))); out.append(holds("conductivity that falls below zero is refused", e and e.code != "internal", e and e.msg[:60]))
    e = refused(job(rect(0, 0, 100, 10), [("r1", mat(E=["-", 200e9, ["*", 4e9, ["var", "x"]]]))], [dict(kind="fixed", edges=["left"]), dict(kind="force", edges=["right"], Fx=0, Fy=-10.0)], [], "stress", 10.0, 5, dict(structure=True))); return out + [holds("stiffness that falls below zero is refused, with the place", e and e.code == "material" and e.where["at"][0] > 49, e and e.msg[:60])]


@test
def deck():
    """The CalculiX file holds what the app solved: springs, slanted and round rollers, a pressure that turns."""
    if not shutil.which("ccx"): return [holds("CalculiX isn't installed here, so this is left out", True)]
    out = []; sl = poly([[0, 0], [100, 0], [80, 20], [0, 20]], ["bot", "right", "top", "left"]); rd = [("bot", [[0, 0], [60, 0]], 1, 0), ("rnd", [[60, 0], [100, 0], [100, 40]], 1, 0), ("top", [[100, 40], [0, 40]], 1, 0), ("left", [[0, 40], [0, 0]], 1, 0)]; press = dict(kind="pressure", edges=["top"], p=1e6); bed = lambda e: dict(kind="spring", edges=[e], k=1e10); held = lambda e: dict(kind="roller", edges=[e])
    for name, s, b, mode, big in [("a bed of springs", rect(0, 0, 100, 20), [held("left"), bed("bot"), press], "strain", 0), ("a bed under a round part", rect(0, 0, 100, 20), [held("left"), bed("bot"), press], "axi", 0), ("a slanted roller", sl, [dict(kind="fixed", edges=["left"]), held("right"), press], "strain", 0), *[(f"a round roller, {m}", rd, [held("rnd"), bed("bot" if m == "axi" else "left"), press], m, 0) for m in ("strain", "stress", "axi")], ("a pressure that turns", rect(0, 0, 200, 4), [dict(kind="fixed", edges=["left"]), {**press, "p": 1.2e6}], "strain", 1)]:
        o = engine.solve(job(s, [("r1", STEEL)], b, [], mode, 1000.0, 8, dict(structure=True, largeDeflection=bool(big)), ccx=True)); d = tempfile.mkdtemp()
        try: open(d + "/a.inp", "w").write(o["meta"]["ccx"]); subprocess.run(["ccx", "a"], cwd=d, capture_output=True, timeout=80); q = [l.split() for l in open(d + "/a.dat")]
        finally: shutil.rmtree(d)
        out.append(near(f"{name}: largest movement, mm", max(max(abs(float(x)) for x in l[1:3]) for l in q if len(l) == 4 and l[0].isdigit()), max(np.nanmax(np.abs(o["arrays"][k])) for k in ("ux", "uy")) * 1e3, 5e-3))
    return out


@test
def turning():
    """Metal that yields while the direction of the load turns: the answer follows the time-step setting, and shorter steps close in on it."""
    E, nu, sy = 200e9, .3, 200e6; now = ["*", 2.0, ["var", "t"]]; A = [rect(0, 0, 20, 10), [("r1", mat(E=E, nu=nu, hard=[[0, 1], [1, 1 + 1e9 / sy]], shift=0, **{"yield": sy}))]]
    def run(tol):
        return go(job(*A, [dict(kind="displacement", edges=["left", "right", "bot", "top"], ux=["*", ["*", .004, ["call", "min", now, 1]], ["var", "x"]], uy=["*", ["*", .004, ["call", "max", 0, ["-", now, 1]]], ["var", "y"]])], [P("sx", "point", "sxx", x=7, y=4), P("sy", "point", "syy", x=7, y=4)], "stress", 10.0, 10, dict(structure=True, yields=True), time=dict(end=1.0, frames=20, stops=[.5], tol=tol)))[0]
    # by hand: tiny steps of the flow rule in plane stress
    C = E / (1 - nu * nu) * np.array([[1, nu], [nu, 1]]); s = np.zeros(2); ep = 0.0; n = 40000
    for i in range(n):
        s = s + C @ (np.array([.004, 0]) if i < n // 2 else np.array([0, .004])) / (n / 2)
        for _ in range(3):
            f = math.sqrt(s[0] ** 2 + s[1] ** 2 - s[0] * s[1]); over = f - sy - 1e9 * ep
            if over <= 0: break
            g = np.array([s[0] - s[1] / 2, s[1] - s[0] / 2]) / f; d = over / (g @ C @ g + 1e9); s = s - d * C @ g; ep += d
    a, b = run(2e-3), run(5e-4); return [near("normal steps: across, MPa", a["sx"] / 1e6, s[0] / 1e6, 2e-2, 200), near("normal steps: up, MPa", a["sy"] / 1e6, s[1] / 1e6, 2e-2, 200), near("precise steps: across, MPa", b["sx"] / 1e6, s[0] / 1e6, 1e-2, 200), holds("shorter steps come closer", abs(b["sx"] * 1 - s[0]) <= abs(a["sx"] - s[0]) + 1e5, f"{a['sx'] / 1e6:.2f}, {b['sx'] / 1e6:.2f}, {s[0] / 1e6:.2f} MPa")]


@test
def inlet():
    """Fluid that comes in brings its heat along. Its temperature used to be held right on the edge, so heat leaked out backwards where a hot wall begins there, without limit on a fine mesh."""
    out = []; L, U, k, Q, Ti = .05, 40.0, 1.0, 8e4, 10.0; q = U / k; a = Q / U; f = lambda x: Ti + a * x + a / q * (1 - math.exp(-q * (L - x)))      # rho = cp = 1: warmed evenly while heat also spreads against the flow
    ph, S = dict(heat=True, flow=True), rect(0, 0, 50, 10); at = [P(f"x{x}", "point", "T", x=float(x), y=5.0) for x in (0.01, 25, 49.99)]
    def tube(T=Ti, cp=1.0, **o): return job(S, [("f", mat("fluid", mu=1.0, cp=cp, k=k))], [dict(kind="inlet", edges=["left"], U=U, T=T), dict(kind="outlet", edges=["right"], p=0), dict(kind="slip", edges=["bot", "top"])], at, "strain", 1000.0, 3, ph, sources=[dict(region="f", Q=Q)], **o)
    v, m = go(tube()); out += [near(f"slow flow, warmed evenly: temperature at {x} mm", v[f"x{x}"], f(x / 1e3), 2e-4) for x in (0.01, 25, 49.99)]; b = m["balance"]["heat"]; out.append(near("  what is made leaves with the flow, W", b["carriedOut"], b["generated"] + sum(b["into"].values()), 1e-6))
    v, m = go(tube(["-", 10.0, ["*", 10.0, ["call", "exp", ["*", -40.0, ["var", "t"]]]]], time=dict(end=.6, frames=20, start=dict(flow="settled", heat="settled")))); out += [near(f"  the same after the inlet has warmed up, {x} mm", v[f"x{x}"], f(x / 1e3), 2e-3) for x in (0.01, 25, 49.99)]
    v, m = go(tube(cp=["+", 1.0, ["*", .004, T]])); b = m["balance"]["heat"]; out.append(near("  takes more heat the warmer it is: leaves with the flow, W", b["carriedOut"], b["generated"] + sum(b["into"].values()), 1e-3))
    W = []; S = poly([[0, 0], [100, 0], [100, 8], [0, 8]], ("bot", "right", "wall", "left")) + [("r2", [[100, 8], [100, 20]], 2, 0), ("t2", [[100, 20], [0, 20]], 2, 0), ("l2", [[0, 20], [0, 8]], 2, 0)]; S[2] = (*S[2][:3], 2)
    for h in (2.5, 1.2, .6): v, _ = go(job(S, [("w", mat("fluid", rho=998.0, cp=4182.0, k=.6, mu=1e-3)), ("c", mat(k=400.0))], [dict(kind="inlet", edges=["left"], U=.015, T=20.0, profile="developed"), dict(kind="outlet", edges=["right"], p=0), dict(kind="temperature", edges=["t2"], T=70.0)], [P("q", "edge", "heat", agg="total", edges=["t2"])], "strain", 1000.0, h, ph)); W.append(v["q"])
    out.append(holds("cold water past hot copper: heat on three meshes, W/m", max(W) / min(W) < 1.02, " ".join(f"{w:.1f}" for w in W)))
    return out


def one(n):
    try: return n, TESTS[n]()
    except Exception as e: import traceback; return n, [(False, traceback.format_exc()[-900:])]
if __name__ == "__main__":
    want = [n for n in TESTS if not sys.argv[1:] or n in sys.argv[1:]]; bad = 0
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 4))) as ex:
        for n, L in ex.map(one, want):
            print(n + ": " + (TESTS[n].__doc__ or "").split("\n")[0])
            for ok, line in L: bad += not ok; print("  ok   " if ok else "  FAIL ", line)
    print("problems:", bad); sys.exit(bad > 0)
