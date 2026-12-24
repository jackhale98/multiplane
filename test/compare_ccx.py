"""Solve the same model with NGSolve and native CalculiX (ccx) and compare every node."""
import sys, os, subprocess, tempfile; sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "py"), os.path.dirname(__file__)]
import numpy as np, engine, cases, fast
def frd(path):
    out, cur, nodes = {}, None, {}
    for l in open(path):
        k = l[:5]
        if l.startswith("    2C"): cur = "N"; continue
        if k == " -4  ": cur = l.split()[1]; out[cur] = {}; continue
        if k.startswith(" -3"): cur = None; continue
        if k.startswith(" -1") and cur:
            n = int(l[3:13]); v = [float(l[13 + 12 * i:25 + 12 * i]) for i in range((len(l.rstrip()) - 13) // 12)]
            (nodes if cur == "N" else out[cur])[n] = v
    return nodes, out
def compare(mode, fine, thick):
    """fine scales every element size; thick (mm) keeps the load per mm of depth the same."""
    j = cases.bracket(mode); j["mesh"]["h"] *= fine
    for q in j["segs"]: q["h"] = q["h"] and q["h"] * fine
    if mode == "stress":
        for b in j["bcs"]:
            if b["kind"] == "force": b["Fx"] *= thick / j["thickness"]; b["Fy"] *= thick / j["thickness"]
        j["thickness"] = thick
    o = engine.solve(j); r, m = o["run"], o["meta"]
    with tempfile.TemporaryDirectory() as d:
        open(d + "/m.inp", "w").write(m["ccx"]); p = subprocess.run(["ccx", "-i", "m"], cwd=d, capture_output=True, text=True, timeout=90)
        if "*ERROR" in p.stdout or not os.path.exists(d + "/m.frd"): raise RuntimeError(p.stdout[-1500:])
        N, F = frd(d + "/m.frd")
    key = {tuple(np.round(q, 4)): i for i, q in enumerate(r.P)}; a, b, sa, sb = [], [], [], []
    for n, q in N.items():
        i = key.get(tuple(np.round(q[:2], 4)))
        if i is None or n not in F["DISP"]: continue
        a.append([r.arr["ux"][i] * 1e3, r.arr["uy"][i] * 1e3]); b.append(F["DISP"][n][:2])
        # stress jumps at the material joint and is singular at the clamp, so leave both out
        if abs(q[1] - 80) > 6 and q[1] > 12: sa.append(r.arr["svm"][i] / 1e6); s = F["STRESS"][n]; sb.append(np.sqrt(.5 * ((s[0]-s[1])**2 + (s[1]-s[2])**2 + (s[2]-s[0])**2) + 3 * (s[3]**2 + s[4]**2 + s[5]**2)))
    a, b, sa, sb = map(np.array, (a, b, sa, sb))
    return len(a), np.abs(a - b).max() / np.abs(b).max(), sa.max(), sb.max(), np.sqrt(((sa - sb) ** 2).mean()) / sb.max()
# CalculiX turns plane-stress triangles into 3D wedges. A thick wedge is held through its depth at clamps and
# joints, which is not plane stress, so the like-for-like comparison uses a 0.25 mm slice. Its nodal stresses are also
# coarser, so the peak is judged on the refined mesh, where two correct codes have to meet.
CASES = [("stress", 1, .25), ("stress", .5, .25), ("strain", 1, 0), ("strain", .5, 0), ("axi", 1, 0), ("axi", .5, 0), ("stress", 1, 8.0)]
def one(c):
    try: return compare(*c)
    except Exception as e: return repr(e)[:1500]
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    bad = 0
    with ProcessPoolExecutor(2) as ex:
        for (mode, fine, thick), r in zip(CASES, ex.map(one, CASES)):
            if isinstance(r, str): print("CRASH", mode, fine, r); bad += 1; continue
            n, e, pa, pb, rms = r; gap = abs(pa / pb - 1); info = thick == 8.0; ok = n > 500 and e < 2e-3 and rms < .02 and (fine == 1 or gap < .01); bad += not ok and not info
            print(f"{'info' if info else 'pass' if ok else 'FAIL'}  {mode:6s} {'fine mesh' if fine < 1 else 'base mesh'} {n:5d} nodes   displacement differs by at most {100*e:.4f}%   peak stress {pa:.2f} vs {pb:.2f} MPa ({100*gap:.2f}%)" + ("   real 8 mm depth: what an exported deck shows" if info else ""))
    print("problems:", bad); sys.exit(bad > 0)
