"""Solve the systems from test/systems.mjs and check the physics: known answers where there are any, conservation everywhere."""
import sys, os, json, math, subprocess; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "py"), H]
import engine, fast
from concurrent.futures import ProcessPoolExecutor

def bimetal():
    m, n, h, L = 1.0, 200 / 70, 4.0, 200.0; k = 6 * 12e-6 * 100 * (1 + m) ** 2 / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m * m + 1 / (m * n)))); return -k * L * L / 2 * 1e-3
WALL = 30 / (1 / 8 + .1 / 1 + .05 / .05 + .01 / 20 + 1 / 25) * .04
LAME = 10e6 * 1300 / 500, 10e6 * .02 / 200e9 * ((1 - .09) * 1300 / 500 + .3 * 1.3)
def beam(x=.1, a=.06, L=.2, P=1000, EI=200e9 * .01 * .01 ** 3 / 12, GA=5 / 6 * 200e9 / 2.6 * 1e-4):      # right of the load, bending plus shear
    c = L - x; return -(P * a * c * (L * L - a * a - c * c) / (6 * L * EI) + P * a * c / (L * GA))
PLATE = -100 * .1 ** 2 * 3.3 / (16 * math.pi * 200e9 * .005 ** 3 / (12 * (1 - .09)) * 1.3)
def smooth(v, A, D=.01): U = v["rate"] / A; return v["drop"] * D / (998 * U * U / 2) * v["Re"], v["h"] * D / .6      # friction factor times Reynolds number, and Nusselt number
def handbook(v, D=.01, Pr=1e-3 * 4182 / .6): f = (.79 * math.log(v["Re"]) - 1.64) ** -2; return f, f / 8 * (v["Re"] - 1000) * Pr / (1 + 12.7 * math.sqrt(f / 8) * (Pr ** (2 / 3) - 1))      # Petukhov, Gnielinski
TUBES = 40 / (1 / (4.364 * .6 * math.pi) + math.log(5 / 4) / (2 * math.pi * 398) + 1 / (6.181 * .6 * math.pi))
SCREW = 1e6 * .005 ** 2 / 1200 * (1 - 192 / math.pi ** 5 / 8 * sum(math.tanh(n * math.pi * 4) / n ** 5 for n in (1, 3, 5, 7))) * .04 * .005
EI2, EI1, KGM = (200e9 * (.02 ** 3 - .01 ** 3) + 70e9 * .01 ** 3) * .04 / 12, (200e9 * .01 + 70e9 * .01) * .04 ** 3 / 12, (7800 * .01 + 2700 * .01) * .04      # a sandwich of two metals: weakest and strongest way, kg per metre
# a pushed cantilever: its frequency squared falls by .9277 r + .0723 r^2, r the share of the buckling load
FIT = 200e9 / (1 - .09) * .01 / 20 * (30 ** 2 - 20 ** 2) * (20 ** 2 - 10 ** 2) / (2 * 20 ** 2 * (30 ** 2 - 10 ** 2))      # a tube pressed into a sleeve of the same metal, neither free to grow lengthwise
COL = math.pi ** 2 * 200e9 * .02 * .005 ** 3 / 12 / 4 / .2 ** 2 / 1000
KNOWN = {   # name -> [(label, value, reference, tolerance)]
    "bimetal strip": lambda v: [("tip bends (Timoshenko)", v["tip"], bimetal(), .01)],
    "three-layer wall": lambda v: [("heat through", v["q"], WALL, 1e-4), ("inside face", v["Tin"], 20 - WALL / .04 / 8, 1e-4)],
    "pressurised pipe, load from the fluid": lambda v: [("hoop stress (Lame)", v["hoop"], LAME[0], .01), ("bore grows", v["grow"], LAME[1], .01)],
    "beam held and pushed at points": lambda v: [("sag (beam theory)", v["sag"], beam(), .005)],
    "round plate pushed at its middle": lambda v: [("sag (plate theory)", v["sag"], PLATE, .02)],
    "smooth flow through a round pipe": lambda v: [("friction", smooth(v, math.pi * 25e-6)[0], 64, .002), ("heat transfer", smooth(v, math.pi * 25e-6)[1], 48 / 11, .003), ("warmed after 2 m", v["bulk"], 30 + 2 * 1000 * math.pi * .01 / (998 * 4182 * v["rate"]), 1e-4)],
    "smooth flow through a square hole": lambda v: [("friction", smooth(v, 1e-4)[0], 56.91, .002), ("heat transfer", smooth(v, 1e-4)[1], 3.608, .003)],
    "turbulent flow through a round pipe": lambda v: [("friction (Petukhov)", v["drop"] * .01 / (998 * (v["rate"] / (math.pi * 25e-6)) ** 2 / 2), handbook(v)[0], .04), ("heat transfer (Gnielinski)", v["h"] * .01 / .6, handbook(v)[1], .08)],
    "pipe inside a pipe": lambda v: [("heat gained by the cold stream", v["cold"], TUBES, .003), ("same heat lost by the hot one", -v["hot"], v["cold"], 1e-5)],
    "screw channel, sideways and through": lambda v: [("flow rate (series solution)", v["rate"], SCREW, .003), ("wall speed", v["across"], .1, 1e-3)],
    "beam made of two metals": lambda v: [("buckles, kN (Euler)", v["push"] / 1e3, math.pi ** 2 * EI2 / 1.5 ** 2 / 1e3, .003), ("first frequency", v["hz"], math.pi / 2 / 1.5 ** 2 * math.sqrt(EI2 / KGM), .003), ("second frequency, the other way", v["second"], math.pi / 2 / 1.5 ** 2 * math.sqrt(EI1 / KGM), .003), ("weight", v["kg"], 1.5 * KGM, 1e-6)],
    "column in the page": lambda v: [("buckling factor (Euler)", v["factor"], COL, .003), ("first frequency, eased by the push", v["hz"], 1.875104 ** 2 / 2 / math.pi * math.sqrt(200e9 * .005 ** 2 / 12 / 7800 / .2 ** 4 * (1 - .9277 / COL - .0723 / COL ** 2)), .004), ("weight", v["kg"], 7800 * .2 * .005 * .02, 1e-6)],
    "roundings a thousandth of a millimetre apart": lambda v: [("stress is the same all over, most", v["most"], 1e6, 2e-3), ("least", v["least"], 1e6, 2e-3)],
    "sleeve pressed on a tube": lambda v: [("pressure, MPa (Lame)", v["p"] / 1e6, FIT / 1e6, .003), ("all of it, kN", v["all"] / 1e3, FIT * 2 * math.pi * .02 * .01 / 1e3, .002)],
    "block held by friction alone": lambda v: [("passed on", v["net"], math.hypot(150, 1000), 1e-6), ("pressed together", v["press"], 1000, 1e-6)],
    "warm bars that close a gap": lambda v: [("push (bar theory)", v["push"], 200e9 * (.24 - .05) / 200 * 2e-4, 1e-3), ("pressure over the warm, wider end, MPa", v["p"] / 1e6, 200e3 * (.24 - .05) / 200 / (1 + 12e-6 * 100), 1e-4)],
    "tie of two metals, pulled and let go": lambda v: [("squeeze left in the weak one, MPa", v["sa"] / 1e6, -50, 2e-3), ("pull left in the strong one, MPa", v["sb"] / 1e6, 50, 2e-3), ("stretched for good", v["ep"], 5e-4, 2e-3)],
    "tie of two metals, pulled until it gives way": lambda v: [("gives way at, times the load", v["gives"], 40 / 30, 5e-3), ("starts to yield at", v["first"], 100 / 150, .3)],
    "cold bars that stay apart": lambda v: [("gap left, mm", v["gap"], .05 - 200 * 12e-6 * 10, 1e-3), ("no push", 1 + v["push"], 1, 1e-9)],
    "two separate bodies": lambda v: [("heat A", v["qa"], 2, 1e-5), ("heat B", v["qb"], 8, 1e-5), ("twice the pull, twice the stretch", v["ub"] / v["ua"], 2, 1e-5)],
}
def gaps(b, axi=False):
    out = []
    if b.get("heat"):
        h = b["heat"]; into = list(h["into"].values()); out.append(("heat balance", abs(h["generated"] + sum(into) - h.get("carriedOut", 0)) / max([abs(h["generated"])] + [abs(q) for q in into] + [1e-6]), .03))
    if b.get("force"):
        f = b["force"]; all_ = f.get("size", 0); f = {k: [0, v[1]] if axi else v for k, v in f.items() if k != "size"}      # in a round part, sideways forces cancel around the ring
        s = max(math.hypot(*f["applied"]), math.hypot(*f["reaction"]), 1e-9); g = math.hypot(f["applied"][0] + f["reaction"][0], f["applied"][1] + f["reaction"][1]); out.append(("force balance", g / s if s > max(1e-6, 1e-6 * all_) else 0, 1e-3))
    return out
def one(a):
    n, q = a
    if q["bad"] or not q["job"]: return n, "refused", "; ".join(q["bad"]) or "nothing to solve", 0
    try: return n, "solved", engine.solve(q["job"])["meta"], 0
    except engine.EngineError as e: return n, "refused", e.msg, 0
    except Exception as e: return n, "crash", f"{type(e).__name__}: {str(e)[:200]}", 0
if __name__ == "__main__":
    J = json.loads(subprocess.run(["node", os.path.join(H, "systems.mjs")], capture_output=True, text=True, check=True).stdout); pick = [a.lower() for a in sys.argv[1:]]; bad = 0
    with ProcessPoolExecutor(3) as ex:
        for n, how, m, _ in ex.map(one, [(n, q) for n, q in J.items() if not pick or any(p in n.lower() for p in pick)]):
            want = J[n]["expect"]
            if how != "solved": ok = how == "refused" and want == "error"; bad += not ok; print(f"{'pass' if ok else 'FAIL'}  {n}: {how}: {m}"); continue
            if want == "error": bad += 1; print(f"FAIL  {n}: gave an answer to a problem that has none", {p["id"]: p.get("value") for p in m["probes"]}); continue
            v = {p["id"]: p.get("value", float("nan")) for p in m["probes"]}; rows = [(l, x, r, abs(x / r - 1) <= t) for l, x, r, t in KNOWN.get(n, lambda v: [])(v)] + [(l, g, 0, g <= t) for l, g, t in gaps(m["balance"], J[n]["job"]["mode"] == "axi")]
            fin = all(math.isfinite(x) for x in v.values()); ok = fin and all(r[3] for r in rows); bad += not ok; print(f"{'pass' if ok else 'FAIL'}  {n}   [{m.get('dofs', 0) + m.get('dofsS', 0)} unknowns, {m['seconds']}s]  " + ", ".join(f"{k} {x:.4g}" for k, x in v.items()))
            for l, x, r, k in rows: print(f"      {'ok  ' if k else 'BAD '} {l}: {x:.5g}" + (f"  expected {r:.5g}" if r else ""))
    print("problems:", bad); sys.exit(bad > 0)
