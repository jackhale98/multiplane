"""Parts that move in the field that pulls on them: the balance of pull and stiffness, and the moment a gap snaps shut.
References: the same parts drawn in their moved place (which uses none of this), and beam theory solved on its own.
python test/gaps.py [part of a name]"""
import sys, os, math; sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "py"), os.path.dirname(__file__)]
import numpy as np, engine, charges as ch, cases, fast, statics, magnets
from cases import poly, mat, P
from statics import box, tab, go, reg, pt, half, E0, PI
TESTS = {}; bad = 0

def test(f): TESTS[f.__name__] = f; return f
def show(name, rows):
    global bad; n = statics.bad; statics.show(name, rows); bad += statics.bad - n
def told(name, code, fn, **want):
    global bad
    try: fn(); bad += 1; print("   FAIL ", name, "| was accepted")
    except engine.EngineError as e:
        ok = e.code == code and all(abs(e.where.get(k, 0) - v) < t for k, (v, t) in want.items()); bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {name}: {e.msg}", {k: e.where.get(k) for k in want})

class Drawn:
    """Pull at any distance, from the same parts drawn at a few distances, and where a spring balances it."""
    def __init__(self, pull, most, n=9):
        a = most / 2 * (1 - np.cos(PI * (np.arange(n) + .5) / n)); f = np.array([pull(q) for q in a]); self.s = np.sign(f[0]); self.P = np.polynomial.chebyshev.Chebyshev.fit(a, np.log(np.abs(f)), n - 1, domain=[0, most]); self.most = most
    def __call__(self, z): return np.exp(self.P(z))
    def rate(self, z): return self.P.deriv()(z)
    def limit(self, K): z = np.linspace(1e-6, 1, 40001) * self.most; m = K * z / self(z); i = int(m.argmax()); return float(m[i]), float(z[i])
    def rest(self, K, share):      # where the part comes to rest under this share of the pull
        z = np.linspace(1e-9, self.limit(K)[1], 40001); return float(np.interp(share, K * z / self(z), z))

STIFF = mat(sigma=1e7, E=1e10, nu=.3, rho=2000.0)

def plates(U, move=0.0, k=1.5e7, follow=True, big=False, more={}, w=10.0, **a):      # a plate on springs above a fixed one, 1 mm away
    s = box("p", 0, 0, w, 2) + box("q", 0, 3 - move, w, 5 - move, 2); return go(s, [("r1", STIFF), ("r2", STIFF)], [tab("a", "r1", U=U), tab("b", "r2", U=0.0)], [reg("F", "eFy", "r2"), reg("C", "eC", "r1"), P("d", "edge", "uy", agg="avg", edges=["q0"])], bcs=[dict(kind="fixed", edges=["p0"]), dict(kind="spring", edges=["q2"], k=k)], h=.5, physics=dict(structure=True, follow=follow, largeDeflection=big), more=more, **a)

@test
def springs():
    U0 = 30000.0; D = Drawn(lambda a: plates(U0, a, follow=False)["v"]["F"], .6); K = 1.5e7 * .01 * 1e-3; top, z = D.limit(K); Up = U0 * math.sqrt(top); rows = []
    for share in (.3, .9, .98):
        o = plates(share * Up, snap=share == .3); f = o["meta"]["follow"]; at = D.rest(K, share ** 2 * top); rows += [(f"{100 * share:.0f}% of the snap voltage: moves, mm", -1e3 * o["v"]["d"], at, 1e-3), ("   share of the stiffness the pull takes", f["eased"], at * D.rate(at), .012)]
        if share == .3: rows += [("   snaps at this many times the pull", f["snap"]["factor"], 1 / share ** 2, 4e-4), ("   after moving, mm", 1e3 * f["snap"]["move"], z, .03)]
    show("a plate on springs, pulled by a voltage", rows); told("just above it", "snap", lambda: plates(1.03 * Up), factor=(1 / 1.03, 1e-3))
    o = plates(.9 * Up, more=dict(f=50.0)); show("the same with alternating voltage", [("rms voltage pulls as a steady one, mm", -1e3 * o["v"]["d"], D.rest(K, .81 * top), 3e-4)])

@test
def slower():      # a pulled part swings more slowly
    U0 = 30000.0; D = Drawn(lambda a: plates(U0, a, follow=False)["v"]["F"], .6); K = 1.5e7 * .01 * 1e-3; top, z = D.limit(K); at = D.rest(K, .81 * top); f0 = math.sqrt(1.5e7 / 2000 / .002) / 2 / PI
    U = .9 * U0 * math.sqrt(top); o = plates(U, modes=dict(freq=True, count=2)); f = sorted(o["meta"]["modes"]["frequencies"], key=lambda q: -q["share"][1]); w, t, m, k = .01, .002, 2000 * .01 * .002, 1.5e7
    def drawn(dx, a):      # sideways force and turning force on the upper plate, shifted by dx (mm) and turned by a
        c, y = np.array([5.0, 4 - at]), math.cos(a); R = np.array([[y, -math.sin(a)], [math.sin(a), y]]); q = box("q", -5, -1, 5, 1, 2); q = [(n, [(c + [dx, 0] + R @ np.array(p)).tolist() for p in e], l, r) for n, e, l, r in q]
        v = go(box("p", 0, 0, 10, 2) + q, [("r1", STIFF), ("r2", STIFF)], [tab("a", "r1", U=U), tab("b", "r2", U=0.0)], [reg("x", "eFx", "r2"), reg("t", "eTq", "r2")], h=.5)["v"]; return np.array([v["x"], v["t"]])
    G = np.column_stack([(drawn(.05, 0) - drawn(-.05, 0)) / 1e-4, (drawn(0, .005) - drawn(0, -.005)) / .01]); K2 = np.array([[k * w, -k * w * t / 2], [-k * w * t / 2, k * w ** 3 / 12 + k * w * t * t / 4 + k * w * at * 1e-3 * t / 2]]) - G; M = np.diag([m, m * (w * w + t * t) / 12]); rock = math.sqrt(np.linalg.eigvals(np.linalg.solve(M, K2)).real.min()) / 2 / PI
    show("a plate on springs that swings while it is pulled", [("up and down, Hz", f[0]["value"], f0 * math.sqrt(1 - at * D.rate(at)), 3e-3), ("rocking, Hz", f[1]["value"], rock, .01)]); print(f"         (without the voltage {f0:.1f} Hz)")

def bent(L, t, g, E, both, stretch=False, n=400):
    """Beam theory: a thin beam over a wide electrode, the pull of the gap at every place. Pulls at which it snaps, as volts, and how far it had come."""
    h = L / n; I = t ** 3 / 12; A = np.zeros((n + 1, n + 1)); N2 = np.zeros((n + 1, n + 1)); row = {-2: 1, -1: -4, 0: 6, 1: -4, 2: 1}
    ghost = lambda j: [(-j, 1)] if j < 0 else [(j, 1)] if j <= n else [(2 * n - j, 1)] if both else [(n, 2), (n - 1, -1)] if j == n + 1 else [(n, 4), (n - 1, -4), (n - 2, 1)]      # clamped: mirrored. Free: no moment, no shear
    for i in range(n + 1):
        for k, c in row.items():
            for j, q in ghost(i + k): A[i, j] += c * q / h ** 4
        for k, c in ((-1, 1), (0, -2), (1, 1)):
            for j, q in ghost(i + k): N2[i, j] += c * q / h ** 2
    keep = np.arange(1, n if both else n + 1); A, N2 = A[np.ix_(keep, keep)] * E * I, N2[np.ix_(keep, keep)]; m = (len(keep) - 1) // 2 if both else -1; best = (0, 0)
    for z in np.linspace(.02, .7, 69) * g:
        w = np.linalg.solve(A, np.ones(len(keep))); w *= z / w[m]
        for _ in range(200):
            K = A - (E * t / 2 / L * float(np.sum(np.diff(np.r_[0, w, 0] if both else np.r_[0, w]) ** 2) / h)) * N2 if stretch else A; u = np.linalg.solve(K, 1 / (g - w) ** 2); u2 = u * z / u[m]; done = np.abs(u2 - w).max() < 1e-10 * g; w = .5 * (w + u2) if stretch else u2
            if done: break
        V2 = 2 * z / u[m] / E0
        if V2 > best[0]: best = (V2, z)
    return math.sqrt(best[0]), best[1] / g

def beam(L, U, both, big=False, snap=True, follow=True, E=169e9, t=3.0, g=1.0, h=2.0):      # micrometres
    um = 1e-3; M = mat(sigma=1e4, E=E, nu=.06, rho=2330.0); s = box("g", -5, -3, L + 5, 0) + box("b", 0, g, L, g + t, 2); s = [(n, [[p[0] * um, p[1] * um] for p in q], l, r) for n, q, l, r in s]
    return go(s, [("r1", M), ("r2", M)], [tab("a", "r1", U=U), tab("c", "r2", U=0.0)], [pt("d", "uy", (L / 2 if both else L) * um, (g + t / 2) * um)], bcs=[dict(kind="fixed", edges=["g0"]), dict(kind="fixed", edges=["b3"] + ["b1"] * both)], mode="stress", depth=.05, h=h * um, physics=dict(structure=True, follow=follow, largeDeflection=big), snap=snap)

@test
def beams():
    for name, L, both, U, a in (("a silicon beam held at one end, 100 µm over a gap of 1 µm", 100, False, 20.0, {}), ("held at both ends, 200 µm", 200, True, 30.0, {})):
        q = beam(L, U, both, **a)["meta"]["follow"]["snap"]; V, z = bent(L * 1e-6, 3e-6, 1e-6, 169e9, both); show(name, [("snaps at, V", U * math.sqrt(q["factor"]), V, .015), ("having closed this share of the gap", q["move"] / 1e-6, z, .03)])

@test
def stretching():      # a thin beam held at both ends gets stiffer as it stretches
    a = dict(t=1.0, g=2.0, h=1.0); q = beam(150, 20.0, True, big=True, **a)["meta"]["follow"]["snap"]; V, z = bent(150e-6, 1e-6, 2e-6, 169e9, True, True); V0, _ = bent(150e-6, 1e-6, 2e-6, 169e9, True)
    show("a thin beam that also stretches", [("snaps at, V", 20 * math.sqrt(q["factor"]), V, .015), ("having closed this share of the gap", q["move"] / 2e-6, z, .03)]); print(f"         (without stretching it would be {V0:.1f} V)")

def disc(U, move=0.0, k=1.5e7, follow=True, **a):      # a round plate above another, the axis on the left
    R, y = 6.0, 3 - move; s = [("a0", [[0, 0], [R, 0]], 1, 0), ("a1", [[R, 0], [R, 2]], 1, 0), ("a2", [[R, 2], [0, 2]], 1, 0), ("a3", [[0, 2], [0, 0]], 1, 0), ("b0", [[0, y], [R, y]], 2, 0), ("b1", [[R, y], [R, y + 2]], 2, 0), ("b2", [[R, y + 2], [0, y + 2]], 2, 0), ("b3", [[0, y + 2], [0, y]], 2, 0)]
    return go(s, [("r1", STIFF), ("r2", STIFF)], [tab("a", "r1", U=U), tab("b", "r2", U=0.0)], [reg("F", "eFy", "r2"), P("d", "edge", "uy", agg="avg", edges=["b0"])], bcs=[dict(kind="fixed", edges=["a0"]), dict(kind="spring", edges=["b2"], k=k)], mode="axi", h=.5, physics=dict(structure=True, follow=follow), **a)

@test
def discs():
    U0 = 30000.0; D = Drawn(lambda a: disc(U0, a, follow=False)["v"]["F"], .6); K = 1.5e7 * PI * .006 ** 2 * 1e-3; top, z = D.limit(K); Up = U0 * math.sqrt(top); o = disc(.9 * Up, snap=True); f = o["meta"]["follow"]; at = D.rest(K, .81 * top)
    show("round plates", [("moves, mm", -1e3 * o["v"]["d"], at, 1e-3), ("share of the stiffness the pull takes", f["eased"], at * D.rate(at), .012), ("snaps at this many times the pull", f["snap"]["factor"], 1 / .81, 1e-3)])

HARD = {**magnets.STEEL, "E": 2e10}; WIRE = mat(sigma=5.8e7, k=400.0, E=2e10)
def relay(NI, move=0.0, k=4e7, follow=True, plate=HARD, **a):      # an iron bar in a coil, and a steel plate above it on springs
    y = 1 - move; s = box("i", -5, -16, 5, 0) + box("l", -11, -14, -6, -2, 2) + box("r", 6, -14, 11, -2, 3) + box("p", -12, y, 12, y + 4, 4); return magnets.go(s, [("r1", HARD), ("r2", WIRE), ("r3", WIRE), ("r4", plate)], [magnets.coil(NI, ("r2", -1), ("r3", 1))], probes=[P("F", "region", "mFy", regions=["r4"]), P("L", "region", "mind", regions=["r2"]), P("d", "edge", "uy", agg="avg", edges=["p0"])], bcs=[dict(kind="fixed", edges=["i0", "l0", "r0"]), dict(kind="spring", edges=["p2"], k=k)], h=1.0, physics=dict(structure=True, follow=follow), **a)

@test
def relays():
    N0 = 3000.0; D = Drawn(lambda a: relay(N0, a, follow=False)["v"]["F"], .6, 7); K = 4e7 * .024 * 1e-3; top, z = D.limit(K); k = 4e7 * 1.25 / top; K *= 1.25 / top; at = D.rest(K, 1.0); o = relay(N0, k=k); f = o["meta"]["follow"]
    show("a relay whose steel saturates", [("moves, mm", -1e3 * o["v"]["d"], at, 2e-3), ("share of the stiffness the pull takes", f["eased"], at * D.rate(at), .02), ("inductance as drawn there, H", o["v"]["L"], relay(N0, at, follow=False)["v"]["L"], 1e-3)])

@test
def apart():      # like poles push apart: the push fades as they move, so nothing can snap
    M = mat(Br=1.2, mur=1.05, Hcj=9e5, E=1e10); f = lambda move=0.0, follow=True, **a: magnets.go(box("a", 0, 0, 10, 5) + box("b", 0, 6 + move, 10, 11 + move, 2), [("r1", M), ("r2", M)], magnets={"r1": dict(kind="angle", angle=90), "r2": dict(kind="angle", angle=-90)}, probes=[P("F", "region", "mFy", regions=["r2"]), P("d", "edge", "uy", agg="avg", edges=["b0"])], bcs=[dict(kind="fixed", edges=["a0"]), dict(kind="spring", edges=["b2"], k=4e8)], h=.8, physics=dict(structure=True, follow=follow), **a)
    D = Drawn(lambda a: f(a, False)["v"]["F"], 6.0, 7); K = 4e8 * .01 * 1e-3; z = np.linspace(0, 6, 60001); at = float(z[np.argmin(np.abs(K * z - D(z)))]); o = f(snap=True); q = o["meta"]["follow"]; show("two magnets that push each other away", [("moves, mm", 1e3 * o["v"]["d"], at, 1e-3), ("stiffness added by the push", q["eased"], at * D.rate(at), .02), ("can never snap", float(math.isinf(q["snap"]["factor"])), 1, 1e-9)])

def core(NI, move=0.0, k=4e7, follow=True, iron=HARD, by=magnets, **a):      # a flat bar on springs above an E of the same iron: the field runs all the way round through steel
    y = 1 - move; C = [(-15, -20), (15, -20), (15, 0), (11, 0), (11, -15), (4, -15), (4, 0), (-4, 0), (-4, -15), (-11, -15), (-11, 0), (-15, 0)]; s = poly(C, [f"e{i}" for i in range(12)]) + box("l", -10, -14, -5, -2, 2) + box("r", 5, -14, 10, -2, 3) + box("p", -15, y, 15, y + 3, 4)
    more = dict(probes=[P("F", "region", "mFy", regions=["r4"]), P("d", "edge", "uy", agg="avg", edges=["p0"])], bcs=[dict(kind="fixed", edges=["e0", "l0", "r0"]), dict(kind="spring", edges=["p2"], k=k)], h=1.0, physics=dict(structure=True, follow=follow), **a); return by.go(s, [("r1", iron), ("r2", WIRE), ("r3", WIRE), ("r4", iron)], coils=[magnets.coil(NI, ("r2", -1), ("r3", 1))], **more)

@test
def cores():      # the current that snaps it shut, although the steel saturates on the way there
    k = 3.5e8; K = k * .03 * 1e-3; o = core(500.0, k=k, snap=True); f = o["meta"]["follow"]; q = f["snap"]; D, E = (Drawn(lambda a, I=I: core(I, a, follow=False)["v"]["F"], .7, 6) for I in (500.0, q["I"])); top, z = E.limit(K)
    show("an electromagnet that pulls a bar", [("moves, mm", -1e3 * o["v"]["d"], D.rest(K, 1.0), 2e-3), ("at the snap current, times the pull it can take", top, 1, 2e-3), ("really snaps, not just touches", float(not q["touch"]), 1, 1e-9), ("movement there, mm", 1e3 * q["move"], z, .04)]); print(f"         {q['I']:.0f} A. If the steel didn't saturate it would be {500 * math.sqrt(D.limit(K)[0]):.0f} A")

@test
def alternating():      # an alternating current pulls on average as a steady one with the same rms, as long as the steel doesn't saturate
    import swings; soft = mat(mur=2000.0, E=2e10); one, two = (core(1200.0, k=2.4e9, iron=soft, by=by, snap=True) for by in (magnets, swings)); f, g = one["meta"]["follow"], two["meta"]["follow"]
    show("an electromagnet on alternating current", [("moves, mm", 1e3 * two["v"]["d"], 1e3 * one["v"]["d"], 1e-3), ("share of the stiffness the pull takes", g["eased"], f["eased"], 5e-3), ("snaps shut at this current, A", g["snap"].get("I", 0.0), f["snap"]["I"], 1e-3)])

@test
def loaded():      # a pressure pushes the plates together as well
    U0 = 30000.0; p = 1.5e3; D = Drawn(lambda a: plates(U0, a, follow=False)["v"]["F"], .75); K = 1.5e7 * .01 * 1e-3; push = p * .01; z = np.linspace(push / K, .7, 40001); top = (K * z - push) / D(z); i = int(top.argmax()); U = .8 * U0 * math.sqrt(top[i]); j = i - int(np.argmax(top[i::-1] <= (U / U0) ** 2))
    s = box("p", 0, 0, 10, 2) + box("q", 0, 3, 10, 5, 2); f = go(s, [("r1", STIFF), ("r2", STIFF)], [tab("a", "r1", U=U), tab("b", "r2", U=0.0)], [P("d", "edge", "uy", agg="avg", edges=["q0"]), dict(id="U", kind="whole", qty="snapU"), dict(id="g", kind="whole", qty="closed")], bcs=[dict(kind="fixed", edges=["p0"]), dict(kind="spring", edges=["q2"], k=1.5e7), dict(kind="pressure", edges=["q2"], p=p)], h=.5, physics=dict(structure=True, follow=True), snap=True)
    show("pulled by a voltage and pushed by a pressure", [("moves, mm", -1e3 * f["v"]["d"], float(z[j]), 3e-3), ("snaps shut at, V", f["v"]["U"], U0 * math.sqrt(top[i]), 2e-3), ("gap closed", f["v"]["g"], float(z[j]), .02)])

@test
def charged():      # a fixed charge pulls equally hard at any distance: nothing runs away, the plates just come closer until they touch
    q = 8e-6; f = lambda move=0.0, follow=True, **a: go(box("p", 0, 0, 20, 2) + box("q", 0, 3 - move, 20, 5 - move, 2), [("r1", STIFF), ("r2", STIFF)], [tab("a", "r1", Q=q), tab("b", "r2", U=0.0)], [reg("F", "eFy", "r2"), P("d", "edge", "uy", agg="avg", edges=["q0"])], bcs=[dict(kind="fixed", edges=["p0"]), dict(kind="spring", edges=["q2"], k=1e8)], h=.5, physics=dict(structure=True, follow=follow), **a)
    D = Drawn(lambda a: f(a, False)["v"]["F"], .8, 7); K = 1e8 * .02 * 1e-3; z = np.linspace(0, .8, 40001); at = float(z[np.argmin(np.abs(K * z - D(z)))]); o = f(snap=True); m = o["meta"]["follow"]; show("a plate with a fixed charge", [("moves, mm", -1e3 * o["v"]["d"], at, 2e-3), ("they touch instead of snapping", float(m["snap"]["touch"]), 1, 1e-9)])

T_ = ["var", "t"]
@test
def ramp():      # the voltage rises evenly over a second. Every moment is a balance of its own, and the run ends where the gap snaps shut
    U0 = 30000.0; D = Drawn(lambda a: plates(U0, a, follow=False)["v"]["F"], .6); K = 1.5e7 * .01 * 1e-3; top, z = D.limit(K); Up = U0 * math.sqrt(top); o = plates(["*", 1.25 * Up, T_], time=dict(end=1.0, frames=20)); m = o["meta"]; f = m["follow"]; c = m["clock"]["times"]; d = m["series"]["d"]["v"]; k = [i for i, t in enumerate(c) if t > .3]
    show("a voltage that rises slowly", [("snaps shut after, s", f["shut"]["t"], .8, 2e-3), ("kept moments up to, s", c[-1], .75, 1e-6)] + [(f"moved at {c[i]:.2f} s, mm", -1e3 * d[i], D.rest(K, (1.25 * c[i]) ** 2 * top), 1.5e-3) for i in k[::4] + [k[-1]]])

@test
def swing():      # switched on at once, a plate with mass swings past its place of rest and snaps shut at a lower voltage. Reference: one mass on one spring
    U0 = 30000.0; D = Drawn(lambda a: plates(U0, a, follow=False)["v"]["F"], .86, 11); K = 1.5e7 * .01 * 1e-3; top, _ = D.limit(K); m = 2000 * .01 * .002; z = np.linspace(0, .85, 8001); W = np.r_[0, np.cumsum((D(z[1:]) + D(z[:-1])) / 2 * np.diff(z))]; mu = .5 * K * z[1:] ** 2 / W[1:]; j = int(mu.argmax()); fast_ = float(mu[j]); print(f"         (switched on at once it snaps at {100 * math.sqrt(fast_ / top):.2f}% of the slow voltage; for an ideal gap 91.86%)")
    def path(share, end):      # small even steps
        n = 40000; h = end / n; x = v = 0.0; X = [0.0]; a = lambda x: (share * float(np.interp(x, z, F_)) - K * x) / m * 1e3
        for i in range(n):
            v += h / 2 * a(x); x += h * v; v += h / 2 * a(x); X.append(x)
            if x >= .8: break
        return np.arange(len(X)) * h, np.array(X)
    F_ = D(z); T = 2 * PI / math.sqrt(K * 1e3 / m); U = lambda s: U0 * math.sqrt(s * fast_); t = dict(end=1.2 * T, frames=40, inertia=True, damping=0.0, tol=1e-3)
    o = plates(U(.94), time=t); q = o["meta"]; a, X = path(.94 * fast_, 1.2 * T); d = -1e3 * np.array(q["series"]["d"]["v"]); c = np.array(q["clock"]["times"]); show("just below that: it swings and comes back", [("furthest, mm", d.max(), X.max(), 4e-3), ("at the end, mm", d[-1], np.interp(c[-1], a, X), .02), ("stays open", float("shut" not in q["follow"]), 1, 1e-9)]); print("         ", q["clock"]["runs"]["movement at"], "rounds", q["follow"]["rounds"], q["seconds"], "s")
    o = plates(U(1.1), time=t); q = o["meta"]; a, X = path(1.1 * fast_, 1.2 * T); d = -1e3 * np.array(q["series"]["d"]["v"]); c = np.array(q["clock"]["times"]); show("just above it: the gap closes", [("closed after, ms", 1e3 * q["follow"].get("shut", {}).get("t", 0), 1e3 * a[-1], .01), ("moved by the last kept moment, mm", d[-1], np.interp(c[-1], a, X), .01)]); print("         ", q["clock"]["runs"]["movement at"], "rounds", q["follow"]["rounds"], q["seconds"], "s")

if __name__ == "__main__":
    want = sys.argv[1:]
    for n, f in TESTS.items():
        if not want or any(w in n for w in want): f()
    print("problems:", bad); sys.exit(bad > 0)
