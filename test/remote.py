"""Reference points: remote loads, supports, springs and masses, against exact answers, and against CalculiX.
python test/remote.py [hand|turned|swings|mixed|other|messages]"""
import sys, os, math, tempfile; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, fast, engine
from cases import job, poly, mat, arc, P
from compare_ccx import deck, nodes
bad = 0; TESTS = {}; near = lambda a, b, tol: abs(a - b) <= tol * max(abs(b), 1e-300)
def test(f): TESTS[f.__name__] = f; return f
def say(name, got, want, tol, size=0.0):
    global bad; ok = abs(got - want) <= tol * max(abs(want), size, 1e-300); bad += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got:.6g}, expected {want:.6g}" + ("" if size and not want else f" ({100 * (got / want - 1):+.3f}%)" if want else ""))
STEEL = lambda **k: mat(E=200e9, nu=0.3, rho=7850, **k)
R = lambda id="R", kind="stiff", at=(230, 5), **k: dict(id=id, name=k.pop("name", "Point " + id), kind=kind, at=list(at), **k)
FIX = [dict(kind="fixed", edges=["root"])]
def bar(refs, L=200, H=10, t=10, h=5, mode="stress", probes=(), bcs=FIX, phys={}, m=None, **k):
    return job(poly([[0, 0], [L, 0], [L, H], [0, H]], ["bot", "tip", "top", "root"]), [("r1", m or STEEL())], bcs, [P("tip", "point", "uy", x=L, y=H / 2), P("in", "point", "ux", x=L, y=H / 2), *(P(r["id"] + q, "ref", "r" + q, of=r["id"]) for r in refs for q in ("ux", "uy", "turn", "Fx", "Fy", "M")), *probes], mode, t, h, dict(structure=True, **phys), refs=refs, **k)
def go(j):
    o = engine.solve(j); left = o["meta"].get("left", 0)
    if not left < (3e-3 if "time" in j else 1e-6): say("nothing left over", left, 0, 1e-6, 1)
    return {p["id"]: p.get("value", p.get("error")) for p in o["meta"]["probes"]}, o
E, I, A = 200e9, .01 ** 4 / 12, 1e-4

@test
def hand():
    F, d = 100.0, .06; L = .2; M = -F * d; w = -F * L ** 3 / 3 / E / I + M * L ** 2 / 2 / E / I; t = -F * L ** 2 / 2 / E / I + M * L / E / I; shear = -F * L / (5 / 6 * A * E / 2.6)
    for kind in ("stiff", "spread"):
        v, o = go(bar([R(kind=kind, at=(260, 25), edges=["tip"], Fy=-F)])); say(f"{kind}: tip of a beam under a load beside it, mm", v["tip"] * 1e3, (w + shear) * 1e3, .003); say(f"{kind}: turn of the point", v["Rturn"], t, .003); say(f"{kind}: the point itself goes down, mm", v["Ruy"], (w + shear + t * d) * 1e3, .003); say(f"{kind}: and sideways, mm", v["Rux"], -t * 20, .003); say(f"{kind}: what holds the beam", o["meta"]["balance"]["force"]["reaction"][1], F, 1e-8)
    a, _ = go(bar([R(kind="spread", at=(260, 25), edges=["tip"], Fy=-F, Fx=50)])); m = -F * .06 - 50 * .02; b, _ = go(bar([], bcs=FIX + [dict(kind="traction", edges=["tip"], tx=["+", 50 / A, ["*", -m / I * 1e-3, ["-", ["var", "y"], 5.0]]], ty=-F / A)])); say("a spread tie is a load that grows evenly over the edge, mm", a["tip"] * 1e3, b["tip"] * 1e3, 1e-9); say("the same, sideways", a["in"] * 1e3, b["in"] * 1e3, 1e-7)
    v, o = go(bar([R(kind="stiff", at=(200, 5), edges=["tip"], M=5.0)])); say("a turning moment alone, mm", v["tip"] * 1e3, 5 * L ** 2 / 2 / E / I * 1e3, .003)
    # held points: a beam that rests on two of them
    load = [dict(kind="pressure", edges=["top"], p=1e5)]; q = 1e5 * .01
    for kind in ("stiff", "spread"):
        v, _ = go(bar([R(kind=kind, at=(200, 5), edges=["tip"], hold=dict(x=0, y=0, turn=0)), R("Q", kind, (0, 5), edges=["root"], hold=dict(x=0, y=0, turn=0))], bcs=load, probes=[P("mid", "point", "uy", x=100, y=5)])); w = -q * L ** 4 / 384 / E / I - q * L * L / 8 / (5 / 6 * A * E / 2.6); say(f"{kind}: clamped at both ends by points, middle, mm", v["mid"] * 1e3, w * 1e3, .006); say(f"{kind}: moment at the end, N m", v["RM"], -q * L ** 2 / 12, .012); say(f"{kind}: half the load at each end", v["RFy"], q * L / 2, 1e-9); say(f"{kind}: and the point stays put", v["Rturn"], 0, 1e-9, 1)
        v, _ = go(bar([R(kind=kind, at=(200, 5), edges=["tip"], hold=dict(y=0)), R("Q", kind, (0, 5), edges=["root"], hold=dict(x=0, y=0))], bcs=load, probes=[P("mid", "point", "uy", x=100, y=5)])); w = -5 * q * L ** 4 / 384 / E / I - q * L * L / 8 / (5 / 6 * A * E / 2.6); say(f"{kind}: pinned at both ends, middle, mm", v["mid"] * 1e3, w * 1e3, .003); say(f"{kind}: turn at the end", v["Rturn"], q * L ** 3 / 24 / E / I, .006); say(f"{kind}: no moment there", v["RM"], 0, 1e-9, q * L * L)
        v, _ = go(bar([R(kind=kind, at=(200, 5), edges=["tip"], hold=dict(y=-1.0, turn=0))])); say(f"{kind}: end moved by 1 mm without a turn, N", v["RFy"], -12 * E * I * 1e-3 / L ** 3 / (1 + 12 * E * I / (5 / 6 * A * E / 2.6 * L * L)), .004); say(f"{kind}: moment, N m", v["RM"], 6 * E * I * 1e-3 / L ** 2 / (1 + 12 * E * I / (5 / 6 * A * E / 2.6 * L * L)), .004)
        k = 3 * E * I / L ** 3; v, _ = go(bar([R(kind=kind, at=(200, 5), edges=["tip"], Fy=-F, spring=dict(y=k))])); say(f"{kind}: a spring as stiff as the beam takes half, N", v["RFy"], F / 2, .003)
        kt = 4 * E * I / L; v, _ = go(bar([R(kind=kind, at=(200, 5), edges=["tip"], M=5.0, spring=dict(turn=kt))])); say(f"{kind}: a spring against turning, N m", v["RM"], -5 * .8, .003)
    # against a block some thousand times as stiff in place of the tie
    s = poly([[0, 0], [200, 0], [200, 10], [0, 10]], ["bot", "tip", "top", "root"]) + poly([[200, 0], [260, 0], [260, 25], [200, 25], [200, 10]], ["b0", "b1", "b2", "b3", "x"], 2)[:4]; s = [(n, p, 1, 2) if n == "tip" else (n, p, l, r) for n, p, l, r in s]; load = [dict(kind="force", edges=["b1"], Fx=0, Fy=-F)]
    b, _ = go(job(s, [("r1", STEEL()), ("r2", dict(STEEL(), E=2e15))], FIX + load, [P("tip", "point", "uy", x=200, y=5), P("s", "edge", "svm", agg="max", edges=["root"])], "stress", 10, 2, dict(structure=True))); a, _ = go(bar([R(at=(260, 12.5), edges=["tip"], Fy=-F)], h=2, probes=[P("s", "edge", "svm", agg="max", edges=["root"])])); say("a stiff tie and a very stiff block, mm", a["tip"] * 1e3, b["tip"] * 1e3, 1e-4)
    # a wide part held at three bolt holes by one point far away: springs of the ground and a moment about the point
    s = poly([[0, 0], [100, 0], [100, 40], [0, 40]], ["bot", "tip", "top", "root"]) + [(n, p, 0, 1) for i in range(3) for p in arc((20 + 30 * i, 20), 4, 0, 2 * math.pi) for n in [f"h{i}"]]
    for kind in ("stiff", "spread"): v, o = go(job(s, [("r1", STEEL())], [dict(kind="force", edges=["tip"], Fx=0, Fy=-500)], [P("M", "ref", "rM", of="R"), P("F", "ref", "rFy", of="R")], "stress", 5, 6, dict(structure=True), refs=[R(kind=kind, at=(-50, 80), edges=["h0", "h1", "h2"], hold=dict(x=0, y=0, turn=0))])); say(f"{kind}: three holes to one far point, moment there, N m", v["M"], 500 * .15, 1e-8); say(f"{kind}: force", v["F"], 500, 1e-9)
    # round parts: a disc pushed along its axis through a rigid ring at its bore, and points as ties
    s = poly([[10, 0], [50, 0], [50, 2], [10, 2]], ["bot", "out", "top", "in"]); a, b = .01, .05; D = E * .002 ** 3 / 12 / .91; f = 200.0
    for kind in ("stiff", "spread"): v, o = go(job(s, [("r1", STEEL())], [dict(kind="fixed", edges=["out"])], [P("u", "ref", "ruy", of="R")], "axi", 1, 1, dict(structure=True), refs=[R(kind=kind, at=(0, 30), edges=["in"], Fy=-f)])); b_, a_ = .05, .01; C = lambda r: np.array([r ** 2, 1, math.log(r), r ** 2 * math.log(r)]); S = lambda r: np.array([2 * r, 0, 1 / r, 2 * r * math.log(r) + r]); k = f / 8 / math.pi / D; M_ = lambda r: np.array([2 + 2 * .3, 0, (-1 + .3) / r ** 2, 2 * math.log(r) + 3 + .3 * (2 * math.log(r) + 1)]); X = np.linalg.solve(np.array([C(b_)[:3], S(b_)[:3], (S if kind == "stiff" else M_)(a_)[:3]]), -k * np.array([C(b_)[3], S(b_)[3], (S if kind == "stiff" else M_)(a_)[3]])); say(f"{kind}: disc pushed at its bore, mm", v["u"], -(X @ C(a_)[:3] + k * C(a_)[3]) * 1e3 * (1 if X @ C(a_)[:3] + k * C(a_)[3] > 0 else -1), .03)
    v, _ = go(bar([R(kind="spread", at=(200, 5), points=[[200, 0], [200, 10]], M=5.0)])); say("two corners make a couple, mm", v["tip"] * 1e3, 5 * L ** 2 / 2 / E / I * 1e3, .01); v, _ = go(bar([R(kind="stiff", at=(200, 5), points=[[200, 0], [200, 10]], M=5.0)])); say("the same, stiff", v["tip"] * 1e3, 5 * L ** 2 / 2 / E / I * 1e3, .01)

def elastica(EI, L, load, n=4000):
    """A thin rod clamped at one end, with a rigid arm at the other: load(turn) gives the force and the moment at the tip. Returns where the tip goes and how far it turns."""
    from math import cos, sin
    def shoot(t1):      # from the tip back to the clamp
        Fx, Fy, M = load(t1); h = L / n; y = np.array([t1, 0.0, 0.0]); m = M; f = lambda s: np.array([-s[3] / EI, -cos(s[0]), -sin(s[0]), -(-Fy * cos(s[0]) + Fx * sin(s[0]))]); s = np.array([t1, 0.0, 0.0, M])
        for _ in range(n): a = f(s); b = f(s + h / 2 * a); c = f(s + h / 2 * b); d = f(s + h * c); s = s + h / 6 * (a + 2 * b + 2 * c + d)
        return s
    a, b = None, None; lo = 0.0; g0 = shoot(0.0)[0]
    for k in range(1, 400):
        t = math.copysign(k * .05, -g0)
        if shoot(t)[0] * g0 <= 0: a, b = lo, t; break
        lo = t
    for _ in range(60):
        c = (a + b) / 2
        if shoot(c)[0] * g0 > 0: a = c
        else: b = c
    s = shoot(b); return -s[1] - L, -s[2], b

@test
def turned():
    L, H, t = 200, 2, 10; EI = E * t * H ** 3 / 12 * 1e-12; big = dict(largeDeflection=True); thin = lambda r, **k: go(bar(r, L, H, t, 2, phys=big, **k))
    for kind in ("stiff", "spread"):
        turn = 1.5 * math.pi; v, _ = thin([R(kind=kind, at=(200, 1), edges=["tip"], M=EI * turn / .2)]); rho = .2 / turn; say(f"{kind}: bent into three quarters of a circle, turn", v["Rturn"], turn, .002); turn = v["Rturn"]; rho = .2 / turn; say(f"{kind}: where its end is, mm", v["Ruy"], rho * (1 - math.cos(turn)) * 1e3, .004); say(f"{kind}: sideways, mm", v["Rux"], (rho * math.sin(turn) - .2) * 1e3, .003)
        arm = np.array([.05, .03]); f = np.array([-20.0, -30.0]) * .6
        def load(a): c, s = math.cos(a), math.sin(a); r = np.array([c * arm[0] - s * arm[1], s * arm[0] + c * arm[1]]); return f[0], f[1], r[0] * f[1] - r[1] * f[0]
        x, y, a = elastica(EI, .2, load); c, s = math.cos(a), math.sin(a); v, _ = thin([R(kind=kind, at=(250, 31), edges=["tip"], Fx=f[0], Fy=f[1])]); say(f"{kind}: a weight on an arm that turns with the end, turn", v["Rturn"], a, .003); say(f"{kind}: the point goes down, mm", v["Ruy"], (y + s * arm[0] + c * arm[1] - arm[1]) * 1e3, .003); say(f"{kind}: and sideways, mm", v["Rux"], (x + c * arm[0] - s * arm[1] - arm[0]) * 1e3, .001, 30)
        w, _ = thin([R(kind=kind, at=(250, 31), edges=["tip"], hold=dict(x=v["Rux"], y=v["Ruy"]))]); say(f"{kind}: moved to the same place by hand, N", w["RFy"], f[1], .002); say(f"{kind}: sideways, N", w["RFx"], f[0], .003); say(f"{kind}: the same turn", w["Rturn"], v["Rturn"], 1e-3)
    k = dict(x=500.0, y=800.0, turn=.4); v, o = go(bar([R(at=(3, 1), edges=["root"], spring=k, Fy=-3.0, Fx=4.0)], 6, 2, 10, 1, phys=big, bcs=[])); v2, _ = go(bar([R(kind="spread", at=(3, 1), edges=["root"], spring=k, Fy=-3.0, Fx=4.0)], 6, 2, 10, 1, phys=big, bcs=[])); say("a loose block on springs only, mm", v["Ruy"], -3 / .8, 1e-6); say("spread", v2["Rux"], 4 / .5, 1e-4)

@test
def swings():
    L, EIr, m = .2, E * I, 7850 * A * .2; modes = lambda r, **k: go(bar(r, modes=dict(freq=True, buckling=False, count=3), h=4, **k))[1]["meta"]["modes"]["frequencies"]
    def beam(M, J, c, kx=0.0, n=60, P=0.0):      # beam elements with a mass on a rigid arm at the end, c along the beam. P: a weight that pushes along the beam, at the end of that arm
        h = L / n; k = EIr / h ** 3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h], [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]]); k = k - P / 30 / h * np.array([[36, 3 * h, -36, 3 * h], [3 * h, 4 * h * h, -3 * h, -h * h], [-36, -3 * h, 36, -3 * h], [3 * h, -h * h, -3 * h, 4 * h * h]]); q = 7850 * A * h / 420 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h], [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]]); K, Q = np.zeros((2 * n + 2,) * 2), np.zeros((2 * n + 2,) * 2)
        for e in range(n): K[2 * e:2 * e + 4, 2 * e:2 * e + 4] += k; Q[2 * e:2 * e + 4, 2 * e:2 * e + 4] += q
        Q[-2:, -2:] += [[M, M * c], [M * c, M * c * c + J]]; K[-2:, -2:] += [[kx, kx * c], [kx * c, kx * c * c - P * c]]; w = np.linalg.eigvals(np.linalg.solve(K[2:, 2:], Q[2:, 2:])); return np.sort(1 / np.sqrt(w.real[w.real > 0]))[:3] / 2 / math.pi
    for kind in ("stiff", "spread"):
        f = modes([R(kind=kind, at=(230, 5), edges=["tip"], mass=.3, inertia=2e-4)]); want = beam(.3, 2e-4, .03); say(f"{kind}: a mass on an arm, first, Hz", f[0]["value"], want[0], .004); say(f"{kind}: second, Hz", f[1]["value"], want[1], .02)
        f = modes([R(kind=kind, at=(230, 5), edges=["tip"], mass=.3, inertia=2e-4, spring=dict(y=2e5))]); want = beam(.3, 2e-4, .03, 2e5); say(f"{kind}: with a spring under it, Hz", f[0]["value"], want[0], .01)
        f = modes([R(kind=kind, at=(0, 5), edges=["root"], hold=dict(x=0, y=0, turn=0)), R("Q", kind, (230, 5), edges=["tip"], mass=.3)], bcs=[]); say(f"{kind}: held by a point too, Hz", f[0]["value"], beam(.3, 0, .03)[0], .006)
    # columns: a dead weight on a rigid arm above the end, k c tan(k L) = 1, and one pinned at both ends
    def lowest(c):
        a, b = 1e-6, math.pi / 2 / L - 1e-9
        for _ in range(200): z = (a + b) / 2; a, b = (z, b) if z * c * math.tan(z * L) < 1 else (a, z)
        return a * a * EIr
    G = (1 + 1.2 * 2.6 * 0)
    for kind in ("stiff", "spread"):
        for c in (.05, .1):
            _, o = go(bar([R(kind=kind, at=(200 + 1e3 * c, 5), edges=["tip"], Fx=-1000)], modes=dict(freq=True, buckling=True, count=2), h=3)); q = o["meta"]["modes"]; P_ = lowest(c); P_ = P_ / (1 + P_ / (5 / 6 * A * E / 2.6)); say(f"{kind}: column with its weight {1e3 * c:.0f} mm above the end, N", 1000 * q["factor"], P_, .006)
        w0 = go(bar([R(kind=kind, at=(300, 5), edges=["tip"])], modes=dict(freq=True, buckling=False, count=1), h=3))[1]["meta"]["modes"]["frequencies"][0]["value"]; P_ = .5 * lowest(.1); w1 = go(bar([R(kind=kind, at=(300, 5), edges=["tip"], Fx=-P_)], modes=dict(freq=True, buckling=False, count=1), h=3))[1]["meta"]["modes"]["frequencies"][0]["value"]; say(f"{kind}: half that weight slows its swing, to", (w1 / w0) ** 2, (beam(0, 0, .1, P=P_)[0] / beam(0, 0, .1)[0]) ** 2, .002)
        _, o = go(bar([R(kind=kind, at=(200, 5), edges=["tip"], hold=dict(y=0), Fx=-1000), R("Q", kind, (0, 5), edges=["root"], hold=dict(x=0, y=0))], bcs=[], modes=dict(freq=False, buckling=True, count=2), h=3)); P_ = math.pi ** 2 * EIr / L ** 2; say(f"{kind}: column pinned by two points, N", 1000 * o["meta"]["modes"]["factor"], P_ / (1 + P_ / (5 / 6 * A * E / 2.6)), .004)
    # over time: a block on a spring, and a pendulum that swings far
    T = lambda end, **k: dict(end=end, inertia=True, damping=0.0, frames=40, tol=5e-4, **k); k_ = 4e4; w = math.sqrt(k_ / (.5 + 7850 * 2e-6)); end = 4 * math.pi / w
    for kind in ("stiff", "spread"):
        _, o = go(bar([R(kind=kind, at=(10, 5), edges=["root"], hold=dict(x=0, turn=0), spring=dict(y=k_), mass=.5, Fy=-20.0)], 20, 10, 10, 4, bcs=[], time=T(end))); t, u = series(o, "Ruy"); say(f"{kind}: a weight dropped on a spring, off by at most, mm", float(np.abs(u + 20 / k_ * 1e3 * (1 - np.cos(w * t))).max()), 0, .02, 2 * 20 / k_ * 1e3)
    for kind in ("stiff", "spread"):      # a bar hung from a point at one end, let go level: energy gives the speed, an integral the time to the bottom
        g = 9.81; ms = 7850 * .1 * 1e-4; Jo = ms * (.1 ** 2 + .01 ** 2) / 12 + ms * .05 ** 2; w2 = ms * g * .05 / Jo; th = lambda s: math.sin(s); from numpy.polynomial.legendre import leggauss; X, W = leggauss(80); u = (X + 1) / 2 * math.sqrt(math.pi / 2); quarter = float((W / 2 * math.sqrt(math.pi / 2) * 2 * u / np.sqrt(2 * w2 * np.sin(u * u))).sum())
        _, o = go(bar([R(kind=kind, at=(0, 5), edges=["root"], hold=dict(x=0, y=0))], 100, 10, 10, 8, bcs=[], phys=dict(largeDeflection=True, weight=True), gravity=(0, -g), time=dict(T(quarter)))); t, a = series(o, "Rturn"); say(f"{kind}: a pendulum let go level, turn after a quarter", a[-1], -math.pi / 2, .006)
    _, o = go(bar([R(at=(60, 5), edges=["tip"], mass=.4), R("Q", "stiff", (0, 5), edges=["root"], hold=dict(x=0, y=0))], 20, 10, 10, 4, bcs=[], phys=dict(largeDeflection=True, weight=True), gravity=(0, -9.81), time=dict(T(.12)))); t, a = series(o, "Qturn"); ms = 7850 * 2e-6; J = .4 * .06 ** 2 + ms * (.0005 / 12 + .0001); mg = 9.81 * (.4 * .06 + ms * .01); s = np.array([0.0, 0.0]); n = 4000; f = lambda s: np.array([s[1], -mg * math.cos(s[0]) / J])
    for _ in range(n): h = .12 / n; a1 = f(s); a2 = f(s + h / 2 * a1); a3 = f(s + h / 2 * a2); a4 = f(s + h * a3); s = s + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    say("a mass on a rigid arm, swinging far", a[-1], s[0], .01)
def series(o, id): return np.array(o["meta"]["clock"]["times"]), np.array(o["meta"]["series"][id]["v"], float)

@test
def messages():
    def no(name, code, f):
        global bad
        try: f(); bad += 1; print("  FAIL no complaint:", name)
        except engine.EngineError as e: ok = e.code == code; bad += not ok; print("  ok  " if ok else "  FAIL", name + ":", e.msg)
    s = lambda r, **k: lambda: go(bar(r, **k)); push = [dict(kind="pressure", edges=["top"], p=1e5)]
    no("free to turn", "unsupported", s([R(edges=["tip"], hold=dict(x=0))], bcs=push)); no("tied to what is held", "clash", s([R(edges=["bot"], Fy=1)])); no("two on one corner", "clash", s([R(edges=["tip"], Fy=1), R("Q", edges=["top"], Fy=1)], bcs=push)); no("one point", "ref", s([R(kind="spread", points=[[200, 0]], Fy=1)])); no("not tied", "ref", s([R(edges=[], Fy=1)]))
    v, _ = go(bar([R(edges=["tip"], hold=dict(x=0, y=0))], bcs=push + [dict(kind="fixed", edges=[], points=[[0, 0]])])); say("a pin at each end is enough", v["RFy"] * .23 - v["RFx"] * .005, 20, 1e-8); v, _ = go(bar([R(edges=["tip"], Fy=-50), R("Q", "spread", (200, 30), edges=["tip"], Fy=-50)])); say("a stiff and a spread tie can share an edge, mm", v["tip"] * 1e3, go(bar([R(edges=["tip"], Fy=-100, M=1.5)]))[0]["tip"] * 1e3, 1e-6)

@test
def mixed():
    """Together with everything else a structure can do."""
    F, G = 100.0, E / 2.6; box = lambda n, a, b, c, d, l=1: poly([[a, b], [c, b], [c, d], [a, d]], [n + k for k in "1234"], l); two = [("r1", STEEL()), ("r2", STEEL())]
    # two loose bars, joined by one stiff point: the whole is one cantilever with a rigid piece in the middle
    s = box("a", 0, 0, 100, 10) + box("b", 120, 0, 200, 10, 2); w = lambda n: job(s, two, [dict(kind="fixed", edges=["a4"]), dict(kind="force", edges=["b2"], Fx=0, Fy=-F)], [P("tip", "point", "uy", x=200, y=5)], "stress", 10, 4, dict(structure=True), refs=[R(kind=n, at=(110, 5), edges=["a2", "b4"])])
    l1, l2 = .1, .08; m = F * .1; th = (F * l1 ** 2 / 2 + m * l1) / E / I; d = F * l1 ** 3 / 3 / E / I + m * l1 ** 2 / 2 / E / I + th * .1 + F * l2 ** 3 / 3 / E / I + F * (l1 + l2) / (5 / 6 * A * G); v, _ = go(w("stiff")); say("two parts joined by a point, mm", v["tip"] * 1e3, -d * 1e3, .005)
    try: go(w("spread")); say("a spread tie can't carry one part by another", 0, 1, .1)
    except engine.EngineError as e: say("a spread tie can't carry one part by another", float(e.code == "unsupported"), 1, .1)
    # half a part: a stiff tie that ends on the mirror line, against the whole part
    H = lambda x0, F_, h, b: job(poly([[x0, 0], [50, 0], [50, 30], [x0, 30]], ["bot", "side", "top", "left"]), [("r1", STEEL())], [dict(kind="fixed", edges=["bot"])] + b, [P("c", "point", "uy", x=0, y=30), P("sides", "edge", "Rx", agg="total", edges=["bot"] + ["left"] * bool(b)), P("Fx", "ref", "rFx", of="R")], "stress", 10, 3, dict(structure=True), refs=[R(at=(0, 40), edges=["top"], Fy=F_, **h)])
    a, _ = go(H(-50, -20000, {}, [])); b, _ = go(H(0, -10000, dict(hold=dict(x=0, turn=0)), [dict(kind="roller", edges=["left"])])); say("half a part and its mirror line, mm", b["c"] * 1e3, a["c"] * 1e3, 1e-5); say("supports and the point together hold it sideways, N", b["sides"] + b["Fx"], 0, 1e-6, 1e4)
    # heat: a bar that wants to grow against a spring as stiff as itself pushes with half of what a clamped one would
    al, dT, L = 1.2e-5, 100.0, .2
    for k in ("stiff", "spread"): v, _ = go(bar([R(kind=k, at=(200, 5), edges=["tip"], spring=dict(x=E * A / L))], m=STEEL(alpha=al, k=50), bcs=[dict(kind="roller", edges=["root"]), dict(kind="displacement", edges=[], points=[[0, 5]], ux=None, uy=0.0), dict(kind="temperature", edges=["bot", "top"], T=20 + dT)], phys=dict(heat=True), Tref=20)); say(f"{k}: a hot bar against a spring, N", v["RFx"], -E * A * al * dT / 2, .004)
    # weight of a mass on a point
    v, _ = go(bar([R(kind="spread", at=(200, 5), edges=["tip"], mass=5.0)], m=mat(E=E, nu=.3, rho=1e-6), phys=dict(weight=True), gravity=(0, -10.0))); say("a mass weighs on its point, mm", v["tip"] * 1e3, -(50 * L ** 3 / 3 / E / I + 50 * L / (5 / 6 * A * G)) * 1e3, .003)
    # contact: a block pressed on a table by a point above it, off centre. The force meets the table where its line does
    s = box("t", 0, -20, 100, 0) + box("b", 30, 0, 70, 20, 2); got = {}
    for k in ("stiff", "spread"):
        for big in (False, True):
            v, o = go(job(s, two, [dict(kind="fixed", edges=["t1"])], [P("turn", "ref", "rturn", of="R")], "stress", 10, 4, dict(structure=True, largeDeflection=big), refs=[R(kind=k, at=(55, 60), edges=["b3"], Fy=-5000, Fx=300)], contacts=[dict(id="c", a=["t3"], b=["b1"], edges=["t3", "b1"], mu=.3)])); c = o["meta"]["contact"][0]; ln = c["line"]; X = np.reshape(ln["x"], (-1, 2, 2))[:, :, 0]; p = np.reshape(ln["p"], (-1, 2)); w = np.abs(X[:, 1] - X[:, 0]); at = (w * (X * p).mean(1) + w * (X[:, 1] - X[:, 0]) * (p[:, 0] - p[:, 1]) / 6).sum()  / (w * p.mean(1)).sum()
            t = f"{k}{', large movements' if big else ''}"; say(f"{t}: squeezes with, N", c["squeeze"], 5000, 1e-5); say(f"{t}: rubs with, N", abs(c["F"][0]), 300, 1e-4); say(f"{t}: middle of the pressure, mm", at, 55 + 300 / 5000 * 60, 2e-3)
    # metal that yields: a bar bent by a turning moment, and what stays when it is gone
    SY = 250e6; My = SY * 1e-6 / 6; k0 = 2 * SY / E / .01; ME = STEEL(); ME.update({"yield": SY, "hard": [[0, 1]], "shift": 0}); on = dict(yields=True); r = 1.4; kap = k0 / math.sqrt(3 - 2 * r)
    full = lambda o: int(np.argmin(np.abs(np.array(o["meta"]["clock"]["times"]) - 1))); at = lambda o, i: o["meta"]["clock"]["balances"][i]["refs"]["R"]; run = lambda **q: go(bar([R(at=(200, 5), edges=["tip"], **q)], m=ME, h=2, phys=on, path=dict(go="off")))
    v, o = run(M=r * My); i = full(o); say("bent past yield by a moment, turn", at(o, i)["move"][2], kap * L, .01); say("what stays without it", v["Rturn"], (kap - r * k0) * L, .025)
    v, o = run(hold=dict(turn=kap * L)); i = full(o); say("turned past yield, moment, N m", at(o, i)["held"][2], r * My, .01); say("let go again, what stays", v["Rturn"], (kap - r * k0) * L, .025); say("nothing holds it any more", v["RM"], 0, 1e-6, My)
    dy = My * L * L / 3 / E / I; Q = r * My / L; w = dy * (5 - (3 + r) * math.sqrt(3 - 2 * r)) / r ** 2; sh = Q * L / (5 / 6 * A * G)      # an arm that yields at its root
    for k in ("stiff", "spread"):
        v, o = run(kind=k, Fy=-Q); i = full(o); say(f"{k}: an arm loaded past yield, mm", -at(o, i)["move"][1], (w + sh) * 1e3, .012); say(f"{k}: what stays, mm", -v["Ruy"], (w - r * dy) * 1e3, .006, w * 1e3)
        v, o = run(kind=k, hold=dict(y=-(w + sh) * 1e3)); i = full(o); say(f"{k}: moved past yield, N", at(o, i)["held"][1], -Q, .006); say(f"{k}: let go again, mm", -v["Ruy"], (w - r * dy) * 1e3, .035); say(f"{k}: half way back it still takes half, N", at(o, i + (len(o["meta"]["clock"]["times"]) - i) // 2)["held"][1] / at(o, i)["held"][1] - 2 + o["meta"]["clock"]["times"][i + (len(o["meta"]["clock"]["times"]) - i) // 2], 0, 1e-6, 1)
    # a gap closed by a voltage, with a spring on the point in place of a bed of springs
    from gaps import plates; a = plates(15000.0); k = 1.5e7 * .01; ref = [R("Q", "stiff", (5, 9), edges=["q2"], spring=dict(y=k), hold=dict(x=0, turn=0))]; b = plates(15000.0, k=1e-3, refs=ref); say("a plate on a spring, pulled by a voltage, mm", b["v"]["d"] * 1e3, a["v"]["d"] * 1e3, 1e-3)
    # round parts: a rod on its axis
    ring = lambda q, **k: job(poly([[0, 0], [10, 0], [10, 100], [0, 100]], ["bot", "side", "top", "axis"]), [("r1", mat(E=E, nu=0.0, rho=7850))], [dict(kind="fixed", edges=["bot"])], [P("u", "point", "uy", x=0, y=100), P("F", "ref", "rFy", of="R")], "axi", 0, 4, dict(structure=True), refs=[R(at=(0, 130), edges=["top"], **q)], **k); S_ = math.pi * 1e-4
    for k in ("stiff", "spread"):
        v, _ = go(ring(dict(kind=k, Fy=1000.0))); say(f"{k}: a round rod pulled by a point, mm", v["u"] * 1e3, 1000 * .1 / E / S_ * 1e3, 1e-4); v, _ = go(ring(dict(kind=k, Fy=1000.0, spring=dict(y=E * S_ / .1)))); say(f"{k}: with a spring as stiff as the rod", v["F"], -500, 1e-4); v, _ = go(ring(dict(kind=k, hold=dict(y=.01)))); say(f"{k}: moved by a set amount, N", v["F"], E * S_ * 1e-4, 1e-4)

@test
def fatigue():
    """Loads and set movements of a point that come and go."""
    import importlib.util as u; q = u.spec_from_file_location("worn", os.path.join(os.path.dirname(os.path.abspath(__file__)), "life.py")); worn = u.module_from_spec(q); q.loader.exec_module(worn); M = worn.metal(600e6, E); lf = lambda mv: dict(levels=[-1, 1], moves=mv, metals={"r1": M}); w = lambda o: o["meta"]["life"]["worst"][0]["life"]; fine = lambda refs, b, mv: w(engine.solve(bar(refs, bcs=FIX + b, h=3, life=lf(mv))))
    m = 60.0; t = m / I * 1e-3; a = fine([], [dict(kind="traction", edges=["tip"], tx=["*", -t, ["-", ["var", "y"], 5.0]], ty=0.0)], {"bcs": {"1": ["tx"]}}); b = fine([R(kind="spread", at=(200, 5), edges=["tip"], M=m)], [], {"refs": {"0": ["M"]}}); say("a moment that comes and goes, life as a power of ten", b, a, 1e-4)
    th = m * .2 / E / I; c = fine([R(kind="spread", at=(200, 5), edges=["tip"], hold=dict(turn=th))], [], {"refs": {"0": ["hold.turn"]}}); say("a set turn that comes and goes", c, a, 5e-3)

@test
def other():
    """The exported file, solved by CalculiX."""
    def both(name, j, tol, stiff=True):
        j["thickness"] = .25 if j["mode"] == "stress" else j["thickness"]; j["ccx"] = True; o = engine.solve(j)
        try:
            with tempfile.TemporaryDirectory() as d: N, F = deck(o["meta"], d)
        except RuntimeError as x: say(f"{name}: CalculiX finds no answer", 1, 0, .1, 1); print("      ", [l for l in str(x).split("\n") if "ERROR" in l][:2]); return
        n, e, a, b, rms = nodes(o["run"], N, F, lambda q: 20 < q[0] < 180)
        say(f"{name}: largest difference of any movement, over the largest", e, 0, tol, 1); say(f"{name}: peak stress, MPa", a, b, .02)
    k = .25 / 10; big = dict(largeDeflection=True)      # a thin slice, so everything on it is scaled down
    for ph, t in ((None, ""), (big, ", large movements")):
        q = 5 if ph else 1; f = dict(phys=ph or {}, h=4)
        if not ph: both("stiff tie, force beside it" + t, bar([R(at=(240, 25), edges=["tip"], Fx=30 * k * q, Fy=-100 * k * q, M=2 * k * q)], **f), 3e-3)
        if not ph: both("stiff tie on springs" + t, bar([R(at=(240, 25), edges=["tip"], Fy=-200 * k * q, spring=dict(y=2e4 * k, turn=50 * k))], **f), 3e-3)
        if not ph: both("stiff tie, moved and turned" + t, bar([R(at=(200, 25), edges=["tip"], hold=dict(y=-.5 * q, turn=.004 * q))], **f), 3e-3)
        both("spread load" + t, bar([R(kind="spread", at=(240, 25), edges=["tip", "top"], Fx=30 * k, Fy=-100 * k, M=2 * k)], **f), 3e-3)
    both("spread tie, held", bar([R(kind="spread", at=(200, 5), edges=["tip"], hold=dict(y=-.5, turn=0))], h=4), 3e-3); both("spread tie on springs", bar([R(kind="spread", at=(240, 25), edges=["tip"], Fy=-200 * k, spring=dict(y=2e4 * k, turn=50 * k))], h=4), 3e-3)
    both("half a part", job(poly([[0, 0], [200, 0], [200, 30], [0, 30]], ["bot", "side", "top", "left"]), [("r1", STEEL())], [dict(kind="fixed", edges=["bot"]), dict(kind="roller", edges=["left"])], [], "stress", .25, 5, dict(structure=True), refs=[R(at=(0, 40), edges=["top"], Fy=-100, hold=dict(x=0, turn=0))]), 3e-3)
    both("three spread ties that share edges, on springs and held", bar([R("R", "spread", (240, 25), edges=["tip"], Fy=-200 * k, spring=dict(y=2e4 * k, turn=50 * k)), R("Q", "spread", (100, 40), edges=["top", "tip"], hold=dict(y=.1), Fx=50 * k), R("S", "spread", (100, 40), edges=["top"], spring=dict(x=1e4 * k, y=1e4 * k))], h=4), 3e-3)
    both("a stiff and a spread tie on one edge", bar([R("R", "stiff", (200, 5), edges=["tip"], Fy=-200 * k), R("Q", "spread", (100, 40), edges=["top", "tip"], hold=dict(y=.1), Fx=50 * k)], h=4), 3e-3)

if __name__ == "__main__":
    for n in sys.argv[1:] or list(TESTS): print(n); TESTS[n]()
    print("all fine" if not bad else f"{bad} wrong"); sys.exit(bool(bad))
