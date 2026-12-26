"""How long parts last under loads that come and go: against hand calculations, the example in ASTM E1049 and lives that were measured.

  python test/life.py            everything
  python test/life.py rain hand  some of it: rain, hand, holes, notches, ways
"""
import sys, os, re, math, json, time, warnings, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(here, "..", "py"), here, os.path.join(here, "data")]; warnings.filterwarnings("ignore")
import fast, engine, life, naca
from cases import job, arc, mat, P, poly
bad = []
def check(name, got, want, tol, how="rel"):
    err = abs(got - want) / max(abs(want), 1e-300) if how == "rel" else abs(got - want); ok = err <= tol; bad.append(name) if not ok else None
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.6g}, should be {want:.6g} (off by {err:.2g})", flush=True)
def say(name, ok, more=""): bad.append(name) if not ok else None; print(f"{'ok ' if ok else 'BAD'} {name} {more}", flush=True)

# strength curves the way the app makes them from tensile strength: medians of 724 steels and 81 aluminium alloys (Meggiolaro and Castro, 2004)
FAMILY = {"steel": (1.5, -.09, .45, -.59), "aluminium": (1.9, -.11, .28, -.66)}; SUPPORT = {"steel": (.5, 2700), "aluminium": (.05, 850)}
def metal(Rm, E, kind="steel", **k):
    s, b, e, c = FAMILY[kind]; s *= Rm; n = b / c; x = np.linspace(0, math.log10(2e6) if kind == "steel" else 10, 60); N2 = 2 * 10 ** x; sa = s * N2 ** b; ea = sa / E + e * N2 ** c
    return dict(curve=[[float(q), float(v)] for q, v in zip(x, np.sqrt(sa * ea * E))], E=E, K=s / e ** n, n=n, g=max(.4, .883 - 2e-4 * Rm / 1e6) if kind == "steel" else .5, limit=kind == "steel", notch=SUPPORT[kind], Rm=Rm / 1e6, **k)
def measured(points, m, kind):      # a strength curve through tests on plain strips: (life, amplitude in Pa)
    E, Rm = m["E"] * 1e6, m["Rm"] * 1e6; o = metal(Rm, E, kind); K, n = o["K"], o["n"]; q = sorted(points); x = np.log10([a for a, _ in q]); y = np.log10([b for _, b in q]); g = np.linspace(2, x[-1], 60); la = np.where(g < x[0], y[0] + (g - x[0]) * (y[1] - y[0]) / (x[1] - x[0]), np.interp(g, x, y)); sa = np.minimum(10 ** la, 1.05 * Rm); ea = sa / E + (sa / K) ** (1 / n); return {**o, "curve": [[float(a), float(b)] for a, b in zip(g, np.sqrt(sa * ea * E))]}
def bar(F=1e4, **k):      # 10 x 100 mm, 1 mm thick, pulled along its length
    return job(poly([[0, 0], [100, 0], [100, 10], [0, 10]], ["bot", "right", "top", "left"]), [("r1", mat(E=205e9))], [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["left"]), dict(kind="traction", edges=["right"], tx=F, ty=0)], [], "stress", 1.0, 5, dict(structure=True), **k)
ALL = {"bcs": {"2": ["tx", "ty"]}}

def rain():
    e = np.array([-2., 1, -3, 5, -1, 3, -4, 4, -2])[:-1, None]      # the example in ASTM E1049, repeating
    got = sorted(round(float(abs(b[0] - a[0])), 9) for _, a, b, *_ in life.cycles(e)); say("rainflow of the ASTM E1049 history when it repeats", got == [3, 4, 7, 9], got)
    rng = np.random.default_rng(1); e = rng.normal(size=(60, 200)); n = np.zeros(200); D = np.zeros(200)
    for w, a, b, *_ in life.cycles(e): np.add.at(n, w, 1); np.add.at(D, w, np.abs(b - a) ** 3)
    def slow(v):      # the same by hand: turns only, from the largest one on, four points at a time
        o = int(np.argmax(np.abs(v))); v = [*v[o:], *v[:o], v[o]]; t = [v[0]]
        for i in range(1, len(v)):
            if len(t) > 1 and (v[i] - t[-1]) * (t[-1] - t[-2]) > 0: t[-1] = v[i]
            else: t.append(v[i])
        out, st = [], []
        for x in t:
            st.append(x)
            while len(st) >= 4 and abs(st[-2] - st[-3]) <= abs(st[-1] - st[-2]) and abs(st[-2] - st[-3]) <= abs(st[-3] - st[-4]): out.append(abs(st[-2] - st[-3])); del st[-3:-1]
        return out + [abs(st[1] - st[0])]
    want = [slow(list(e[:, k])) for k in range(200)]; say("rainflow of 200 random histories, one by one", all(len(q) == n[k] and abs(sum(z ** 3 for z in q) - D[k]) < 1e-9 * D[k] for k, q in enumerate(want)))

def hand():
    """One pull that comes and goes, worked out here in another way: Neuber's rule by bisection, then the life by bisection."""
    def solve(f, lo, hi):
        for _ in range(200): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) < 0 else (lo, m)
        return (lo + hi) / 2
    def expect(M, smax, lo, by="steel"):
        s, b, ef, c = FAMILY[by]; s *= M["Rm"] * 1e6; E, K, n = M["E"], M["K"], M["n"]; real = lambda q: solve(lambda v: v * (v / E + (v / K) ** (1 / n)) - q * q / E, 0, q)
        a, m = smax * (1 - lo) / 2, smax * (1 + lo) / 2; top = real(abs(smax)); sa = real(a); sm = top - sa if smax * (1 - lo) > 0 else -top + sa; star = a * (sa / max(sa + sm, sa / 3)) ** (M["g"] - 1); return solve(lambda q: math.sqrt(s * star ** 0 * (2 * 10 ** q) ** b * (s / E * (2 * 10 ** q) ** b + ef * (2 * 10 ** q) ** c) * E) * -1 + star, 0, 12)
    for kind, Rm, E, smax, lo in (("steel", 600e6, 205e9, 300e6, -1), ("steel", 600e6, 205e9, 480e6, 0), ("steel", 600e6, 205e9, 520e6, .1), ("aluminium", 310e6, 70e9, 180e6, 0), ("aluminium", 310e6, 70e9, 100e6, -1), ("aluminium", 310e6, 70e9, 250e6, .5)):
        M = metal(Rm, E, kind); j = bar(smax, life=dict(levels=[lo, 1], moves=ALL, metals={"r1": M}, want=1e5, probes=[P("L", "region", "life", agg="min", regions=["r1"]), P("f", "point", "fres", x=50, y=5)])); j["domains"][0]["mat"]["E"] = E; o = engine.solve(j); L = {p["id"]: p for p in o["meta"]["life"]["probes"]}
        check(f"{kind}, {smax / 1e6:.0f} MPa and back to {lo * smax / 1e6:.0f}", math.log10(L["L"]["value"]), expect(M, smax, lo, kind), .004); k = L["f"]["value"]; check("   loaded that many times more it lasts just as long as it has to", expect(M, smax * k, lo, kind), 5, .01)
    # never: below what steel takes for ever; and a pattern of a large and many small swings
    M = metal(600e6, 205e9); end = M["curve"][-1][1]; o = engine.solve(bar(end * .99, life=dict(levels=[-1, 1], moves=ALL, metals={"r1": M}))); say("just under its limit it lasts for ever", o["meta"]["life"]["worst"][0]["life"] == life.FULL)
    o = engine.solve(bar(end * 1.01, life=dict(levels=[-1, 1], moves=ALL, metals={"r1": M}))); check("just over it, about two million", o["meta"]["life"]["worst"][0]["life"], 6.3 - math.log10(1.01) * 1 / .09, .06, "abs")
    lv = [1, -1] + [.4, -.4] * 50; o = engine.solve(bar(400e6, life=dict(levels=lv, moves=ALL, metals={"r1": M}))); w = o["meta"]["life"]["worst"][0]; one = expect(M, 400e6, -1); s = 160e6; e = (math.log10(M["curve"][-1][1]) - math.log10(M["curve"][-2][1])) / (M["curve"][-1][0] - M["curve"][-2][0]); N = M["curve"][-1][0] + (2 * -1 / e - 1) * math.log10(end / s); check("one large swing and fifty small ones in every round (Miner, small ones after Haibach)", w["life"], -math.log10(10 ** -one + 50 * 10 ** -N), .004); say("   51 swings counted", w["count"] == 51, w["count"])
    # welds: the class is what 98 of 100 joints take, as a range, whatever the steady stress
    W = dict(curve=[[4, 225e6 * 1.36 / 2 * (2e6 / 1e4) ** (1 / 3)], [7, 225e6 * 1.36 / 2 * (2e6 / 1e7) ** (1 / 3)]], E=205e9, by="weld"); o = [engine.solve(bar(225e6 * (1 if lo == 0 else 2), life=dict(levels=[lo, 1], moves=ALL, metals={"r1": W})))["meta"]["life"]["worst"][0] for lo in (0, .5)]; check("welded joint, class 225 at 225 MPa, on average", 10 ** o[0]["life"], 2e6 * 1.36 ** 3, .01); check("   the same swing on top of a steady pull", o[1]["life"], o[0]["life"], 1e-6)
    # pure twist: a steady twist does no harm, and von Mises scales it
    M = metal(600e6, 205e9); t = 150e6; j = job(poly([[0, 0], [40, 0], [40, 40], [0, 40]], ["bot", "right", "top", "left"]), [("r1", mat(E=205e9))], [dict(kind="fixed", edges=[], points=[[0, 0]]), dict(kind="displacement", edges=[], points=[[40, 0]], ux=None, uy=0.0), dict(kind="traction", edges=["bot"], tx=-t, ty=0), dict(kind="traction", edges=["right"], tx=0, ty=t), dict(kind="traction", edges=["top"], tx=t, ty=0), dict(kind="traction", edges=["left"], tx=0, ty=-t)], [], "stress", 1.0, 10, dict(structure=True)); mv = {"bcs": {str(i): ["tx", "ty"] for i in range(2, 6)}}
    r = [engine.solve({**j, "life": dict(levels=[lo, 1], moves=mv, metals={"r1": M}, probes=[P("L", "point", "life", x=20, y=20)])})["meta"]["life"]["probes"][0]["value"] for lo in (-1, 0)]; check("pure twist, back and forth", math.log10(r[0]), expect(M, math.sqrt(3) * t, -1), .004)
    a = math.sqrt(3) * t / 2; o = engine.solve({**j, "life": dict(levels=[0, 1], moves=mv, metals={"r1": M}, probes=[P("L", "point", "swing", x=20, y=20)])}); check("pure twist, on and off: the steady part does no harm", o["meta"]["life"]["probes"][0]["value"], a, .02)

def one(j, M, pulls, geo):      # pulls: (highest stress on the narrowest section in Pa, share at the lowest). One mesh and one stiffness serve them all
    o = []; r = geo
    for top, lo in pulls: r.life = L = life.Life(r); L.q = {}; L.round = geo.kept; L.metals = {"r1": life.Metal(M)}; S = geo.unit; L.round.S = [S * top / 1e6 * lo, S * top / 1e6]; L.round.P = [None, None]; L.judge(); o.append(float(np.nanmin(L.life)))
    return o
def shape(j):      # the stress for 1 MPa on the narrowest section
    r = engine.solve({**j, "life": dict(levels=[0, 1], moves={"bcs": {"2": ["tx", "ty"]}}, metals={"r1": metal(500e6, 70e9)})})["run"]; r.kept = r.life.round; r.unit = r.kept.S[1]; return r
def strip(W, r, neck=None, k=14):
    """A quarter of a strip that is pulled along x: with a hole of radius r, or with a notch of radius r in each edge that leaves neck between them. mm"""
    H = W / 2; L = max(2 * W, 8 * r)
    if neck is None: s = [("bot", [[r, 0], [L, 0]], 1, 0), ("right", [[L, 0], [L, H]], 1, 0), ("top", [[L, H], [0, H]], 1, 0), ("left", [[0, H], [0, r]], 1, 0)] + [("n", a, 1, 0, r / k) for a in arc((0, 0), r, math.pi / 2, 0)]; left = H - r
    else:
        b = neck / 2; c = b + r; s = [("bot", [[0, 0], [L, 0]], 1, 0), ("right", [[L, 0], [L, H]], 1, 0)]
        if H - b > r * 1.0001: s += [("top", [[L, H], [r, H]], 1, 0), ("side", [[r, H], [r, c]], 1, 0)]; a1 = 0
        else: s += [("top", [[L, H], [math.sqrt(r * r - (H - c) ** 2), H]], 1, 0)]; a1 = -math.asin((c - H) / r)
        s += [("n", a, 1, 0, r / k) for a in arc((0, c), r, a1, -math.pi / 2)] + [("left", [[0, b], [0, 0]], 1, 0)]; left = b
    return job(s, [("r1", mat(E=72e9, nu=.33))], [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["left"]), dict(kind="traction", edges=["right"], tx=1e6 * left / H, ty=0)], [], "stress", 1.0, W / 12, dict(structure=True))
def judged(name, rows, mid, within):      # rows: log10 of the solver's life and of the measured one
    d = np.array([a - b for a, b in rows]); m, three, ten = 10 ** float(np.median(d)), float(np.mean(np.abs(d) < math.log10(3))), float(np.mean(np.abs(d) < 1)); ok = mid[0] <= m <= mid[1] and ten >= within; say(name, ok, f"{len(d)} tests: typically {m:.2f} times the measured life, {100 * three:.0f}% within 3 times, {100 * ten:.0f}% within 10 times"); return d
def shares(guess):      # as the app sets them
    t = re.search(r"SPREAD = \{([^}]*)\}", open(os.path.join(here, "..", "js", "lives.js")).read()).group(1); s = float(dict(re.findall(r"(\w+): ([\d.]+)", t))["guess" if guess else "sn"]); return [math.exp(z * s) for z in (-2.3263, -1.6449, 1.6449)]
def holes():
    geo = {}; stood = {k: [] for k in ("from tests on plain strips", "guessed from its strength")}
    for src in ("from tests on plain strips", "guessed from its strength"):
        for m in ("2024", "7075"):
            q = naca.MATERIAL[m]; M = metal(q["Rm"] * 1e6, q["E"] * 1e6, "aluminium") if src[0] == "g" else measured([(N, S * naca.KSI * 1e6) for N, S in naca.PLAIN[m][-1]], q, "aluminium")
            for R in (-1, 0):
                rows = []
                for (mm, W, d), t in naca.HOLES.items():
                    if mm != m: continue
                    if (W, d) not in geo: geo[W, d] = shape(strip(W * 25.4, d * 12.7))
                    l = [(S, N) for S, N, broke in t[R] if broke and 1e3 <= N <= 2e6]; pulls = [(S * naca.KSI * 1e6, R) for S, _ in l]; got = [math.log10(N) for _, N in l]; rows += [*zip(one(None, M, pulls, geo[W, d]), got)]
                    stood[src] += [(g >= p, a <= g <= b) for g, p, a, b in zip(got, *(one(None, {**M, "share": f}, pulls, geo[W, d]) for f in shares(src[0] == "g")))]
                judged(f"{m} strips with holes, {'back and forth' if R else 'on and off'}, curve {src}", rows, (.5, 1.5) if src[0] == "f" else (.25, 3.5), .97 if src[0] == "f" else .85)
    for k, l in stood.items(): a, b = (float(np.mean([q[i] for q in l])) for i in (0, 1)); say(f"what the app promises, curve {k}", a >= .985 and b >= .93, f"{len(l)} strips: {100 * a:.1f}% last as long as 99 of 100 should, {100 * b:.1f}% break within the range shown for 9 in 10")
def notches():
    q = naca.MATERIAL["4130"]; plain = [(4e3, 80), (1.7e4, 70), (6e4, 62), (2.5e5, 55), (1.5e6, 50), (3e7, 47)]      # through the middle of its plain strips
    for src in ("from tests on plain strips", "guessed from its strength"):
        M = metal(q["Rm"] * 1e6, q["E"] * 1e6) if src[0] == "g" else measured([(N, S * naca.KSI * 1e6) for N, S in plain], q, "steel")
        for r, t in naca.NOTCHES.items():
            g = shape(strip(2.25 * 25.4, r * 25.4, 1.5 * 25.4))
            for mean, l in t.items(): l = [(S, N) for S, N, broke in l if broke and 1e3 <= N <= 2e6]; judged(f"4130 steel, notch {r * 25.4:.1f} mm, {'back and forth' if not mean else 'on top of a steady pull'}, curve {src}", [*zip(one(None, M, [(S * naca.KSI * 1e6, (2 * mean - S) / S) for S, _ in l], g), [math.log10(N) for _, N in l])], (.25, 1.2) if r > .1 else (.04, .5), .95 if r > .1 else .28)      # a sharp notch cracks early, and the crack then takes its time to cross the strip, which the solver leaves out

def ways():
    """The same question asked in other ways, and with everything else that can go on."""
    M = metal(600e6, 205e9); first = lambda o: o["meta"]["life"]["worst"][0]; hole = lambda s, **k: {**(lambda j: {**j, "domains": [dict(id="r1", mat=mat(E=205e9, **{q: k.pop(q) for q in ("hard", "yield") if q in k}))]})(strip(60, 6, k=6)), **k, "bcs": [dict(id=f"b{i}", **b) for i, b in enumerate([dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["left"]), dict(kind="traction", edges=["right"], tx=s, ty=0)])]}
    lf = lambda **k: dict(moves=ALL, metals={"r1": M}, **k); base = first(engine.solve(hole(130e6, life=lf(levels=[-.5, 1]))))
    j = hole(["*", 130e6, ["+", .25, ["*", .75, ["call", "sin", ["*", 2 * math.pi, ["var", "t"]]]]]], time=dict(end=2.0, frames=32, stops=[.25, .75, 1.25, 1.75]), life=lf(since=1.0)); o = first(engine.solve(j)); check("a run over time and a steady load that comes and goes agree", o["life"], base["life"], .002)
    o = first(engine.solve(hole(130e6, life=lf(levels=[1, -.5, .8, .1, .8, -.5])))); r = np.random.default_rng(3); check("a record in between its ends", o["life"], first(engine.solve({**hole(130e6, life=lf(levels=[1, -.5, .8, .1, .8, -.5])), "physics": dict(structure=True, largeDeflection=True)}))["life"], .01)
    a = first(engine.solve(hole(100e6, life=lf(levels=[-1, 1])))); y = first(engine.solve(hole(100e6, **{"yield": 380e6}, hard=[[0, 1], [.05, 1.2]], physics=dict(structure=True, yields=True), path=dict(go="up", steps=6), life=lf(levels=[-1, 1])))); check("metal that could yield but doesn't", y["life"], a["life"], .01)
    a = engine.solve(hole(170e6, life=lf(levels=[-1, 1]))); cyc = [[p, (M["K"] * max(p, 2e-5) ** M["n"]) / (M["K"] * 2e-5 ** M["n"])] for p in (0, *np.geomspace(5e-5, .08, 24))]; y = engine.solve(hole(170e6, **{"yield": M["K"] * 2e-5 ** M["n"]}, hard=cyc, physics=dict(structure=True, yields=True), path=dict(go="up", steps=8), life=lf(levels=[-1, 1], rounds=3, want=1e4))); w = first(y); L = w["life"]; say("   the share of its strength it needs: less than all of it when it outlasts what is asked, more when it doesn't", (w["reserve"] > 1) == (L > 4) and .5 < w["reserve"] < 2, f'life {L:.2f}, asked 4, reserve {w["reserve"]:.3f}'); say("a peak that yields, back and forth: followed as it is, or by Neuber's rule", abs(first(a)["life"] - first(y)["life"]) < .45, f'{first(a)["life"]:.2f} by the rule, {first(y)["life"]:.2f} followed; {y["meta"]["life"].get("flows"):.2g} of stretch in every round')
    # a plate that bends: the same on both faces, back and forth
    pl = job(poly([[0, 0], [100, 0], [100, 40], [0, 40]], ["bot", "right", "top", "left"]), [("r1", mat(E=205e9, nu=0.0))], [dict(kind="fixed", edges=["left"]), dict(kind="moment", edges=["right"], M=20.0)], [], "plate", 4.0, 8, dict(structure=True)); s = 6 * 20.0 / .04 / .004 ** 2; o = [first(engine.solve({**pl, "life": dict(levels=l, moves={"bcs": {"1": ["M"]}}, metals={"r1": M})})) for l in ([-1, 1], [0, 1])]; check("a plate that bends back and forth, amplitude", o[0]["amp"], s, .03); say("   on and off, the face that is pulled goes first", abs(o[1]["amp"] / (.5 * s * 2 ** (1 - M["g"])) - 1) < .01, f'{o[1]["amp"] / 1e6:.0f} MPa')
    # warmth alone: a bar held at both ends
    hot = job(poly([[0, 0], [100, 0], [100, 10], [0, 10]], ["bot", "right", "top", "left"]), [("r1", mat(E=205e9, alpha=1.2e-5, k=50.0))], [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["left", "right"]), dict(kind="temperature", edges=["left", "right"], T=140)], [], "stress", 1.0, 5, dict(structure=True, heat=True), Tref=20); o = first(engine.solve({**hot, "life": dict(levels=[0, 1], moves={}, warm=True, metals={"r1": M})})); check("warm and cold again, held at both ends (squeezed, so it does less harm)", o["amp"], 205e9 * 1.2e-5 * 120 / 2 * 3 ** (M["g"] - 1), .01); o = engine.solve({**hot, "life": dict(levels=[0, 1], moves={}, metals={"r1": M})}); say("   and if the warmth stays, nothing swings", first(o)["life"] == life.FULL if o["meta"]["life"]["worst"] else True)
    # a round part under pressure
    ring = job(poly([[50, 0], [100, 0], [100, 20], [50, 20]], ["bot", "out", "top", "in"]), [("r1", mat(E=205e9))], [dict(kind="roller", edges=["bot"]), dict(kind="roller", edges=["top"]), dict(kind="pressure", edges=["in"], p=40e6)], [], "axi", 1000.0, 2, dict(structure=True)); o = first(engine.solve({**ring, "life": dict(levels=[0, 1], moves={"bcs": {"2": ["p"]}}, metals={"r1": M})})); hoop, rad, ax = 40e6 * 5 / 3, -40e6, .3 * 40e6 * 2 / 3; vm = math.sqrt(((hoop - rad) ** 2 + (rad - ax) ** 2 + (ax - hoop) ** 2) / 2); check("a thick ring under pressure, on and off", o["amp"] * o["support"] / 1e6, vm / 2 / 1e6 * (vm / 2 / max(vm / 2 + (hoop + rad + ax) / 2, vm / 6)) ** (M["g"] - 1), .02)
    # two parts that rub, and one held by friction alone
    G = [("b1", [[0, 0], [60, 0]], 1, 0), ("b2", [[60, 0], [60, 10]], 1, 0), ("b3", [[60, 10], [40, 10]], 1, 0), ("on", [[40, 10], [20, 10]], 1, 2), ("b4", [[20, 10], [0, 10]], 1, 0), ("b5", [[0, 10], [0, 0]], 1, 0), ("t1", [[40, 10], [40, 20]], 2, 0), ("t2", [[40, 20], [20, 20]], 2, 0), ("t3", [[20, 20], [20, 10]], 2, 0)]
    c = job(G, [("r1", mat(E=205e9)), ("r2", mat(E=205e9))], [dict(kind="fixed", edges=["b1"]), dict(kind="pressure", edges=["t2"], p=150e6), dict(kind="traction", edges=["t3"], tx=110e6, ty=0)], [], "stress", 1.0, 3, dict(structure=True), contacts=[dict(id="c", edges=["on"], mu=.4, gap=0)]); o = engine.solve({**c, "life": dict(levels=[-1, 1], moves={"bcs": {"2": ["tx", "ty"]}}, metals={"r1": metal(250e6, 205e9), "r2": metal(250e6, 205e9)})}); L = o["meta"]["life"]; say("two parts that rub: every round ends where the last one did", L["drift"] < .02 and L["rounds"] == 3, f'{L["drift"]:.2g} of the stress, life {first(o)["life"]:.2f}')
    # a coil that is switched on and off: its pull goes with the square of the current, and over time it does the same
    import gaps; keep = engine.solve; got = []; engine.solve = lambda j, *a: got.append(j) or keep(j, *a); T = ["var", "t"]
    for f in (False, True):
        gaps.relay(1200.0, follow=f); j = got[-1]; solids = [d["id"] for d in j["domains"] if d["mat"]["kind"] == "solid"]; Ms = {d: metal(50e6, 205e9) for d in solids}; coils = j["magnetics"]["coils"]; a = engine.solve({**j, "life": dict(levels=[0, 1], field=True, moves={"magnetics.coils": {str(i): ["I"] for i in range(len(coils))}}, metals=Ms, probes=[P("w", "region", "swing", agg="max", regions=solids)])})
        up = ["call", "sin", ["*", math.pi, T]]; k = {**j, "magnetics": {**j["magnetics"], "coils": [{**c, "I": ["*", c["I"], up]} for c in coils]}, "time": dict(end=1.0, frames=12, stops=[.5], eddy=False), "life": dict(metals=Ms, probes=[P("w", "region", "swing", agg="max", regions=solids)])}; b = engine.solve(k); v = [o["meta"]["life"]["probes"][0]["value"] for o in (a, b)]; check(f"a relay switched on and off, {'its gap following' if f else 'as drawn'}: as rounds and over time (kPa)", v[0] / 1e3, v[1] / 1e3, .01)

if __name__ == "__main__":
    ask = sys.argv[1:] or ["rain", "hand", "holes", "notches", "ways"]
    for a in ask: t = time.time(); globals()[a](); print(f"   ({a}: {time.time() - t:.0f} s)")
    print(f"\n{'All as it should be.' if not bad else f'{len(bad)} not as it should be: ' + '; '.join(bad)}"); sys.exit(bool(bad))
