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
KNOWN = {   # name -> [(label, value, reference, tolerance)]
    "bimetal strip": lambda v: [("tip bends (Timoshenko)", v["tip"], bimetal(), .01)],
    "three-layer wall": lambda v: [("heat through", v["q"], WALL, 1e-4), ("inside face", v["Tin"], 20 - WALL / .04 / 8, 1e-4)],
    "pressurised pipe, load from the fluid": lambda v: [("hoop stress (Lame)", v["hoop"], LAME[0], .01), ("bore grows", v["grow"], LAME[1], .01)],
    "beam held and pushed at points": lambda v: [("sag (beam theory)", v["sag"], beam(), .005)],
    "round plate pushed at its middle": lambda v: [("sag (plate theory)", v["sag"], PLATE, .02)],
    "two separate bodies": lambda v: [("heat A", v["qa"], 2, 1e-5), ("heat B", v["qb"], 8, 1e-5), ("twice the pull, twice the stretch", v["ub"] / v["ua"], 2, 1e-5)],
}
def gaps(b, axi=False):
    out = []
    if b.get("heat"):
        h = b["heat"]; into = list(h["into"].values()); out.append(("heat balance", abs(h["generated"] + sum(into) - h.get("carriedOut", 0)) / max([abs(h["generated"])] + [abs(q) for q in into] + [1e-6]), .03))
    if b.get("force"):
        f = b["force"]; f = {k: [0, v[1]] if axi else v for k, v in f.items()}      # in a round part, sideways forces cancel around the ring
        s = max(math.hypot(*f["applied"]), math.hypot(*f["reaction"]), 1e-9); g = math.hypot(f["applied"][0] + f["reaction"][0], f["applied"][1] + f["reaction"][1]); out.append(("force balance", g / s if s > 1e-6 else 0, 1e-3))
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
