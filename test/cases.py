"""Benchmarks with published or closed-form answers. Used natively and in WebAssembly."""
import math

def mat(kind="solid", **k):
    d = dict(kind=kind, E=200e9, nu=0.3, alpha=0, k=1.0, rho=1.0, cp=1.0, mu=1.0, beta=0.0, sigma=None); d.update(k); return d
def arc(c, r, a0, a1):
    n = max(1, math.ceil(abs(a1 - a0) / (math.pi / 2) - 1e-9)); o = []; da = (a1 - a0) / n
    for i in range(n):
        a, b = a0 + i * da, a0 + (i + 1) * da; m = (a + b) / 2; R = r / math.cos(da / 2)
        P = lambda t, q=r: [c[0] + q * math.cos(t), c[1] + q * math.sin(t)]; o.append([P(a), P(m, R), P(b)])
    return o
def job(segs, domains, bcs, probes, mode="strain", thickness=1000.0, h=10, physics=None, **k):
    S = []
    for s in segs: S.append(dict(id=s[0], pts=s[1], left=s[2], right=s[3], h=s[4] if len(s) > 4 else None))
    j = dict(mode=mode, thickness=thickness, segs=S, domains=[dict(id=a, mat=b) for a, b in domains], physics=physics or {}, probes=probes, mesh=dict(h=h),
             bcs=[dict(id=f"b{i}", **b) for i, b in enumerate(bcs)]); j.update(k); return j
def poly(P, names, left=1, right=0): return [(n, [P[i], P[(i + 1) % len(P)]], left, right) for i, n in enumerate(names)]
def P(id, kind, qty, **k): return dict(id=id, kind=kind, qty=qty, **k)

def plate_hole(h=6):
    W, L, r = 50, 150, 10
    s = [("bot", [[r, 0], [L, 0]], 1, 0), ("right", [[L, 0], [L, W]], 1, 0), ("top", [[L, W], [0, W]], 1, 0), ("left", [[0, W], [0, r]], 1, 0)] + [("hole", a, 1, 0, 1.0) for a in arc((0, 0), r, math.pi / 2, 0)]
    return job(s, [("r1", mat(E=210e9))], [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["left"]), dict(kind="traction", edges=["right"], tx=1e6, ty=0)],
               [P("kt", "edge", "sxx", agg="max", edges=["hole"]), P("R", "edge", "Rx", agg="total", edges=["left"])], "stress", 1.0, h, dict(structure=True))
def lame(mode="strain", h=6):
    a, b = 50, 100
    if mode == "strain":
        s = [("bot", [[a, 0], [b, 0]], 1, 0)] + [("out", q, 1, 0) for q in arc((0, 0), b, 0, math.pi / 2)] + [("left", [[0, b], [0, a]], 1, 0)] + [("in", q, 1, 0) for q in arc((0, 0), a, math.pi / 2, 0)]
        bc = [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["left"])]; pr = [P("hoop", "edge", "s1", agg="avg", edges=["in"]), P("u", "edge", "umag", agg="avg", edges=["in"])]
    else:
        s = poly([[a, 0], [b, 0], [b, 20], [a, 20]], ["bot", "out", "top", "in"]); bc = [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["top"])]; pr = [P("hoop", "edge", "szz", agg="avg", edges=["in"]), P("u", "edge", "ux", agg="avg", edges=["in"])]
    return job(s, [("r1", mat(E=200e9))], bc + [dict(kind="pressure", edges=["in"], p=10e6)], pr, mode, 1000.0, h, dict(structure=True))
def cavity(Ra=1e5, h=60):
    s = [(n, q, 1, 0, 25) for n, q in (("bot", [[0, 0], [1000, 0]]), ("right", [[1000, 0], [1000, 1000]]), ("top", [[1000, 1000], [0, 1000]]), ("left", [[0, 1000], [0, 0]]))]
    return job(s, [("f", mat("fluid", mu=0.71, beta=Ra * 0.71 / 9.81))], [dict(kind="temperature", edges=["left"], T=1), dict(kind="temperature", edges=["right"], T=0)],
               [P("Nu", "edge", "heat", agg="total", edges=["left"]), P("Nu2", "edge", "heat", agg="total", edges=["right"])], h=h, physics=dict(heat=True, flow=True), gravity=[0, -9.81], Tref=0)
def dfg(h=30, hc=4):
    H, L = 410, 2200
    s = poly([[0, 0], [L, 0], [L, H], [0, H]], ["bot", "out", "top", "in"]) + [("cyl", a, 0, 1, hc) for a in arc((200, 200), 50, 0, 2 * math.pi)]
    return job(s, [("f", mat("fluid", rho=1.0, mu=1e-3))], [dict(kind="inlet", edges=["in"], U=0.2, profile="developed"), dict(kind="outlet", edges=["out"], p=0)],
               [P("Fx", "edge", "Fx", agg="total", edges=["cyl"]), P("Fy", "edge", "Fy", agg="total", edges=["cyl"]), P("pa", "point", "p", x=149.9999, y=200.0), P("pe", "point", "p", x=250.0001, y=200.0)], h=h, physics=dict(flow=True))
def joule():
    s = poly([[0, 0], [100, 0], [100, 10], [0, 10]], ["bot", "right", "top", "left"])
    return job(s, [("r1", mat(k=400.0, sigma=["/", 5.8e7, ["+", 1, ["*", 0.0039, ["var", "T"]]]]))], [dict(kind="temperature", edges=["left", "right"], T=0), dict(kind="voltage", edges=["left"], V=0), dict(kind="voltage", edges=["right"], V=0.08)],
               [P("Tm", "region", "T", agg="max", regions=["r1"]), P("I", "edge", "current", agg="total", edges=["right"]), P("Qout", "edge", "heat", agg="total", edges=["left", "right"])], h=5, physics=dict(heat=True, electric=True))
def pipe():
    s = poly([[0, 0], [5, 0], [5, 100], [0, 100]], ["in", "wall", "out", "axis"])
    return job(s, [("f", mat("fluid", rho=1000.0, mu=0.1))], [dict(kind="inlet", edges=["in"], U=0.1, profile="developed"), dict(kind="outlet", edges=["out"], p=0)], [P("dp", "edge", "p", agg="avg", edges=["in"]), P("Q", "edge", "flowrate", agg="total", edges=["out"])], "axi", h=1.2, physics=dict(flow=True))
def elastica():
    s = poly([[0, 0], [200, 0], [200, 2], [0, 2]], ["bot", "tip", "top", "root"]); E = 200e9; I = 0.01 * 0.002 ** 3 / 12; F = E * I / 0.2 ** 2
    return job(s, [("r1", mat(E=E, nu=0.0))], [dict(kind="fixed", edges=["root"]), dict(kind="force", edges=["tip"], Fx=0, Fy=F)], [P("uy", "edge", "uy", agg="avg", edges=["tip"]), P("ux", "edge", "ux", agg="avg", edges=["tip"])], "stress", 10.0, 2, dict(structure=True, largeDeflection=True))
def bracket(mode="stress"):
    """Asymmetric two-material bracket: conduction with k(T), thermal expansion, E(T), pressure and an off-axis force."""
    f = 6
    s = [("base", [[20, 0], [60, 0]], 1, 0), ("br", [[60, 0], [60, 30 - 0]], 1, 0), ("u1", [[60, 30], [40 + f, 30]], 1, 0)] + [("fil", a, 1, 0, 1.2) for a in arc((40 + f, 30 + f), f, -math.pi / 2, -math.pi)] + \
        [("u2", [[40, 30 + f], [40, 80]], 1, 0), ("mid", [[40, 80], [20, 80]], 1, 2), ("lft", [[20, 80], [20, 0]], 1, 0), ("t1", [[40, 80], [48, 110]], 2, 0), ("t2", [[48, 110], [20, 110]], 2, 0), ("t3", [[20, 110], [20, 80]], 2, 0)]
    A = mat(E=["-", 210e9, ["*", 8e7, ["var", "T"]]], alpha=1.2e-5, k=["-", 50, ["*", 0.03, ["var", "T"]]]); B = mat(E=70e9, nu=0.33, alpha=2.3e-5, k=200.0)
    return job(s, [("r1", A), ("r2", B)], [dict(kind="fixed", edges=["base"]), dict(kind="temperature", edges=["base"], T=20), dict(kind="heatflux", edges=["t2"], q=1.5e5), dict(kind="convection", edges=["u2", "t1"], h=200, Tinf=25),
               dict(kind="pressure", edges=["lft"], p=2e6), dict(kind="force", edges=["t2"], Fx=900, Fy=-300)],
               [P("vm", "region", "svm", agg="max", regions=["r1"]), P("tip", "edge", "umag", agg="max", edges=["t2"]), P("T", "region", "T", agg="max", regions=["r2"])], mode, 8.0, 4, dict(structure=True, heat=True), ccx=True, Tref=20)

def disc():       # thin solid disc spinning at 1000 rad/s
    s = poly([[0, 0], [100, 0], [100, 2], [0, 2]], ["bot", "rim", "top", "axis"])
    return job(s, [("r1", mat(E=205e9, rho=7850.0))], [dict(kind="roller", edges=["bot"])], [P("s", "point", "svm", x=0.5, y=1.0), P("u", "edge", "ux", agg="avg", edges=["rim"])], "axi", 1.0, 2, dict(structure=True), omega=1000.0)
def radiator():   # hot on the left, radiating from the right
    s = poly([[0, 0], [50, 0], [50, 10], [0, 10]], ["bot", "right", "top", "left"])
    return job(s, [("r1", mat(k=5.0))], [dict(kind="temperature", edges=["left"], T=500), dict(kind="radiation", edges=["right"], eps=0.8, Tamb=20)], [P("T", "edge", "T", agg="avg", edges=["right"]), P("q", "edge", "heat", agg="total", edges=["left"])], h=4, physics=dict(heat=True))
def _radiator():
    lo, hi = 20.0, 500.0
    for _ in range(80):
        m = (lo + hi) / 2; lo, hi = (m, hi) if 5 * (500 - m) / .05 > .8 * 5.670374419e-8 * ((m + 273.15) ** 4 - 293.15 ** 4) else (lo, m)
    return lo
def lid():        # driven cavity, Re = 100
    s = [(n, q, 1, 0, 28) for n, q in (("bot", [[0, 0], [1000, 0]]), ("right", [[1000, 0], [1000, 1000]]), ("top", [[1000, 1000], [0, 1000]]), ("left", [[0, 1000], [0, 0]]))]
    return job(s, [("f", mat("fluid", rho=1.0, mu=0.01))], [dict(kind="movingwall", edges=["top"], U=1.0)], [P("u", "point", "vx", x=500, y=458.1), P("v", "point", "vy", x=237.0, y=500)], h=50, physics=dict(flow=True))
def halfchannel():
    s = poly([[0, 0], [100, 0], [100, 5], [0, 5]], ["wall", "out", "mid", "in"])
    return job(s, [("f", mat("fluid", rho=1000.0, mu=0.1))], [dict(kind="inlet", edges=["in"], U=0.1, profile="developed"), dict(kind="outlet", edges=["out"], p=0), dict(kind="slip", edges=["mid"])], [P("dp", "edge", "p", agg="avg", edges=["in"]), P("um", "edge", "vx", agg="avg", edges=["mid"])], h=2.5, physics=dict(flow=True))
def bed():
    s = poly([[0, 0], [40, 0], [40, 20], [0, 20]], ["bot", "right", "top", "left"])
    return job(s, [("r1", mat(nu=0.0))], [dict(kind="spring", edges=["bot"], k=1e10), dict(kind="pressure", edges=["top"], p=1e6)], [P("u", "edge", "uy", agg="avg", edges=["bot"])], "stress", 10.0, 5, dict(structure=True))
def adaptive():   # a mesh far too coarse for the hole, left to refine itself
    j = plate_hole(25); j["mesh"].update(adapt=4, maxdofs=60000)
    for s in j["segs"]: s["h"] = None
    return j
def flat(size=1000, t=2.0, **k):      # a square plate that bends out of the page, pushed on its face and resting on its edges
    n = ["s", "e", "n", "w"]; return job(poly([[0, 0], [size, 0], [size, size], [0, size]], n), [("r", mat(E=200e9, nu=.3, rho=7850.0))], [dict(kind="hinge", edges=n)], [P("w", "point", "uz", x=size / 2, y=size / 2), P("m", "point", "mxx", x=size / 2, y=size / 2), P("R", "edge", "Rz", agg="total", edges=n)], "plate", t, size / 8, dict(structure=True), face=[dict(regions=["r"], p=1e3)], **k)
def drum():       # the same held all round and shaken
    j = flat(modes=dict(freq=True, count=4)); j.pop("face"); j["bcs"] = [dict(kind="fixed", edges=["s", "e", "n", "w"])]; j["probes"] = [dict(id=f"f{i}", kind="whole", qty="freq", n=i) for i in (1, 2)]; return j
_D = 200e9 * .002 ** 3 / 12 / (1 - .3 ** 2)

def howland(l):                     # Heywood's fit, gross-section factor
    n = 1 - l; return (2 + .284 * n - .6 * n ** 2 + 1.32 * n ** 3) / n
_L = lambda a, b, p, E, nu: p * a / E * ((1 - nu ** 2) * (a * a + b * b) / (b * b - a * a) + nu * (1 + nu)) * 1e3
def _joule():
    c = .08 ** 2 / 8 * 5.8e7 / 400; a = .0039; return (-1 + math.sqrt(1 + 2 * a * c)) / a
def wedge(on, big=False):      # a load on a wedge with a face at 45 degrees: what the supports hold follows from the balance alone
    return job(poly([[0, 0], [40, 0], [40, 40]], ["bo", "ri", "sl"]), [("r1", mat())], [dict(kind="force", edges=["ri"], Fx=0, Fy=-1000.0)] + on, [P("slant", "edge", "Ry", agg="total", edges=["sl"]), P("side", "edge", "Rx", agg="total", edges=["ri"]), P("base", "edge", "Ry", agg="total", edges=["bo"])], "strain", 10.0, 5, dict(structure=True, largeDeflection=big))
CHECKS = {   # name -> (builder, [(label, fn(probe values), reference, tolerance)])
 "plate with hole (Heywood)": (plate_hole, [("stress concentration", lambda v: v["kt"] / 1e6, howland(.2), .01), ("reaction N", lambda v: v["R"], -50.0, 1e-6)]),
 **{f"what slanted rollers hold{', large movements' if big else ''}": (lambda big=big: wedge([dict(kind="roller", edges=["sl"]), dict(kind="roller", edges=["ri"])], big), [("slanted roller N", lambda v: v["slant"], 1000, 1e-6), ("side roller N", lambda v: v["side"], 1000, 1e-6)]) for big in (False, True)},
 "what a spring holds": (lambda: wedge([dict(kind="spring", edges=["bo"], k=1e9)]), [("spring N", lambda v: v["base"], 1000, 1e-6)]),
 "thick cylinder, plane strain (Lame)": (lame, [("hoop stress MPa", lambda v: v["hoop"] / 1e6, 10 * 12500 / 7500, .005), ("radial growth mm", lambda v: v["u"] * 1e3, _L(.05, .1, 10e6, 200e9, .3), .002)]),
 "thick cylinder, axisymmetric (Lame)": (lambda: lame("axi"), [("hoop stress MPa", lambda v: v["hoop"] / 1e6, 10 * 12500 / 7500, .005), ("radial growth mm", lambda v: v["u"] * 1e3, _L(.05, .1, 10e6, 200e9, .3), .002)]),
 "natural convection Ra=1e5 (de Vahl Davis)": (cavity, [("Nusselt number", lambda v: v["Nu"], 4.519, .01), ("heat balance", lambda v: v["Nu"] / -v["Nu2"], 1.0, .001)]),
 "natural convection Ra=1e6 (de Vahl Davis)": (lambda: cavity(1e6, 50), [("Nusselt number", lambda v: v["Nu"], 8.800, .015)]),
 "flow past cylinder Re=20 (DFG 2D-1)": (dfg, [("drag", lambda v: v["Fx"] * 2 / (.2 ** 2 * .1), 5.57954, .005), ("lift", lambda v: v["Fy"] * 2 / (.2 ** 2 * .1), 0.010619, .05), ("pressure drop", lambda v: v["pa"] - v["pe"], 0.11752, .005)]),
 "Joule heating, conductivity falls with T": (joule, [("peak temperature C", lambda v: v["Tm"], _joule(), .002), ("power in = heat out", lambda v: v["I"] * .08 / -v["Qout"], 1.0, 1e-5)]),
 "pipe flow, axisymmetric (Poiseuille)": (pipe, [("pressure drop Pa", lambda v: v["dp"], 8 * .1 * .1 * .1 / .005 ** 2, .002), ("flow rate", lambda v: v["Q"] * 1e6, math.pi * .005 ** 2 * .1 * 1e6, 1e-4)]),
 "spinning disc": (disc, [("stress at centre MPa", lambda v: v["s"] / 1e6, 3.3 / 8 * 7850 * 1e6 * .01 / 1e6, .005), ("growth of the rim mm", lambda v: v["u"] * 1e3, .7 / 4 * 7850 * 1e6 * 1e-3 / 205e9 * 1e3, .005)]),
 "conduction to a radiating face": (radiator, [("face temperature C", lambda v: v["T"], _radiator(), .001), ("heat W", lambda v: v["q"], 5 * (500 - _radiator()) / .05 * .01, .001)]),
 "lid-driven cavity Re=100 (Marchi)": (lid, [("strongest return flow", lambda v: v["u"], -.214042, .01), ("strongest upward flow", lambda v: v["v"], .179573, .01)]),
 "half channel with a symmetry line": (halfchannel, [("pressure drop Pa", lambda v: v["dp"], 120.0, .002), ("centreline / average", lambda v: v["um"] / .1, 1.5, .002)]),
 "block on an elastic bed": (bed, [("sinks by mm", lambda v: v["u"] * 1e3, -.1, 1e-4)]),
 "plate resting on its edges (Timoshenko)": (flat, [("dent in the middle mm", lambda v: v["w"] * 1e3, 4062.35 / _D, .002), ("bending moment there", lambda v: v["m"], 47.8864, .002), ("edges carry the load, N", lambda v: v["R"], -1000.0, 1e-6)]),
 "frequencies of a plate held all round (Leissa)": (drum, [("first, Hz", lambda v: v["f1"], 35.985 / 2 / math.pi * math.sqrt(_D / 15.7), .002), ("second, Hz", lambda v: v["f2"], 73.394 / 2 / math.pi * math.sqrt(_D / 15.7), .003)]),
 "self-refining mesh, plate with hole": (adaptive, [("stress concentration", lambda v: v["kt"] / 1e6, howland(.2), .012)]),
 "large deflection cantilever (elastica)": (elastica, [("tip rise / L", lambda v: v["uy"] / .2, .3017, .005), ("tip shortening / L", lambda v: -v["ux"] / .2, .0564, .01)]),
}
def not_finite(o, at=""):
    if isinstance(o, dict): return [q for k, v in o.items() for q in not_finite(v, f"{at}.{k}")]
    if isinstance(o, (list, tuple)): return [q for i, v in enumerate(o) for q in not_finite(v, f"{at}[{i}]")]
    return [at] if isinstance(o, float) and not math.isfinite(o) else []
def run_check(name, solve):
    b, checks = CHECKS[name]; o = solve(b()); m = o["meta"]; v = {p["id"]: p.get("value", float("nan")) for p in m["probes"]}; err = [p["error"] for p in m["probes"] if "error" in p] + ["not a number: " + q for q in not_finite(m)]; rows = []
    for lab, f, ref, tol in checks:
        val = f(v); rows.append((lab, val, ref, 100 * (val / ref - 1), abs(val / ref - 1) <= tol))
    return rows, m, err
