"""Solve the same model with NGSolve and native CalculiX (ccx) and compare every node.
python test/compare_ccx.py [touch|yield|dent [first] [last]]      touch: random parts pressed on each other, from test/lumps.py. yield: random parts of metal loaded far past yield, half of them let go again. dent: parts that touch and yield"""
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
def deck(m, d):
    open(d + "/m.inp", "w").write(m["ccx"]); p = subprocess.run(["ccx", "-i", "m"], cwd=d, capture_output=True, text=True, timeout=400)
    if "*ERROR" in p.stdout or not os.path.exists(d + "/m.frd"): raise RuntimeError(p.stdout[-1500:])
    return frd(d + "/m.frd")
def compare(mode, fine, thick):
    """fine scales every element size; thick (mm) keeps the load per mm of depth the same."""
    if mode in ("magnet", "wet"): return (pulled if mode == "magnet" else wet)(fine)
    j = cases.bracket(mode); j["mesh"]["h"] *= fine
    for q in j["segs"]: q["h"] = q["h"] and q["h"] * fine
    if mode == "stress":
        for b in j["bcs"]:
            if b["kind"] == "force": b["Fx"] *= thick / j["thickness"]; b["Fy"] *= thick / j["thickness"]
        j["thickness"] = thick
    o = engine.solve(j); r, m = o["run"], o["meta"]
    with tempfile.TemporaryDirectory() as d:
        N, F = deck(m, d)
    return nodes(r, N, F, lambda q: abs(q[1] - 80) > 6 and q[1] > 12)
def wet(fine):
    """A channel of fluid through a clamped block: only the solid goes into the deck."""
    import magnets as g
    j = cases.job(g.box("p", 0, 0, 60, 30) + [(n, q, 2, 1, h) for n, q, _, _, h in g.ring("w", (20, 14), 6, 1, 1)], [("r1", g.STEEL), ("r2", dict(kind="fluid", k=.6, rho=1000, cp=4180, mu=1e-3, beta=0))], [dict(kind="fixed", edges=["p3"]), dict(kind="force", edges=["p1"], Fx=3000.0, Fy=-2000.0)], [], "strain", 10.0, 4 * fine, dict(structure=True)); j["ccx"] = True
    o = engine.solve(j)
    with tempfile.TemporaryDirectory() as d: return nodes(o["run"], *deck(o["meta"], d), lambda q: q[0] > 8)
def pulled(fine):
    """A round steel plate over a pot magnet: the magnetic pull has to reach the exported deck as forces on its nodes."""
    import magnets as g
    j = cases.job(g.box("c", 16, 2, 30, 20) + g.box("k", 0, 1, 15, 30, 2) + g.box("p", 0, -4, 45, 0, 3), [("r1", g.COPPER), ("r2", g.STEEL), ("r3", g.STEEL)], [dict(kind="fixed", edges=["p1"]), dict(kind="fixed", edges=["k2"]), dict(kind="fixed", edges=["c1"])], [], "axi", 1.0, 3 * fine, dict(magnetic=True, structure=True), magnetics=dict(coils=[g.coil(3000, ("r1", 1))], magnets={}, outside=[0, 0])); j["ccx"] = True
    o = engine.solve(j); r, m = o["run"], o["meta"]
    with tempfile.TemporaryDirectory() as d: return nodes(r, *deck(m, d), lambda q: q[1] < 0 and q[0] < 35)
def nodes(r, N, F, away):
    key = {tuple(np.round(q, 4)): i for i, q in enumerate(np.stack([r.arr["x"], r.arr["y"]], 1)) if np.isfinite(r.arr["ux"][i])}; a, b, sa, sb = [], [], [], []
    for n, q in N.items():
        i = key.get(tuple(np.round(q[:2], 4)))
        if i is None or n not in F["DISP"]: continue
        a.append([r.arr["ux"][i] * 1e3, r.arr["uy"][i] * 1e3]); b.append(F["DISP"][n][:2])
        # stress jumps at the material joint and is singular at the clamp, so leave both out
        if away(q): sa.append(r.arr["svm"][i] / 1e6); s = F["STRESS"][n]; sb.append(np.sqrt(.5 * ((s[0]-s[1])**2 + (s[1]-s[2])**2 + (s[2]-s[0])**2) + 3 * (s[3]**2 + s[4]**2 + s[5]**2)))
    a, b, sa, sb = map(np.array, (a, b, sa, sb))
    return len(a), np.abs(a - b).max() / np.abs(b).max(), sa.max(), sb.max(), np.sqrt(((sa - sb) ** 2).mean()) / sb.max()
# CalculiX turns plane-stress triangles into 3D wedges. A thick wedge is held through its depth at clamps and
# joints, which is not plane stress, so the like-for-like comparison uses a 0.25 mm slice. Its nodal stresses are also
# coarser, so the peak is judged on the refined mesh, where two correct codes have to meet.
def touch(seed, dent=False):
    """Parts that touch share a place on both sides, so nodes are matched triangle by triangle through the exported deck."""
    import lumps
    j = lumps.rounded(seed); j["ccx"] = True
    if dent:      # one or both of the parts yield, somewhere between a little and a lot
        import random; R = random.Random(seed); o = None
        while not o or not o["meta"]["contact"][0]["squeeze"]:      # some pairs never meet: take another one then
            if o: seed += 1000; j = lumps.rounded(seed); j["ccx"] = True
            o = engine.solve({**j, "ccx": False, "probes": [cases.P(d["id"], "region", "svm", agg="avg", regions=[d["id"]]) for d in j["domains"]]})
        mean = {p["id"]: p["value"] for p in o["meta"]["probes"]}; j["physics"]["yields"] = True; j["path"] = dict(go="up", steps=10); j["contacts"][0]["mu"] = 0.0      # with friction and yielding at once CalculiX finds no answer for most of these
        for d in R.sample(j["domains"], R.choice([1, 2])): d["mat"].update({"yield": mean[d["id"]] * R.uniform(.9, 2), "hard": R.choice([[[0, 1], [.02, 1.2], [.2, 1.9]], [[0, 1], [1, 60]]]), "shift": 0})
    o = engine.solve(j); m, A = o["meta"], o["run"].arr; el = {}; on = False
    with tempfile.TemporaryDirectory() as d: N, F = deck(m, d)
    for l in m["ccx"].split("\n"):
        if l.startswith("*"): on = l.startswith("*ELEMENT")
        elif on: q = [int(v) for v in l.split(",")]; el[q[0]] = q[1:]
    a, b, sa, sb = [], [], [], []
    for e, ns in el.items():
        P = np.stack([A["x"][(e - 1) * 6:e * 6], A["y"][(e - 1) * 6:e * 6]], 1)
        for n in ns: k = (e - 1) * 6 + int(((P - N[n][:2]) ** 2).sum(1).argmin()); s = F["STRESS"][n]; a.append([A["ux"][k] * 1e3, A["uy"][k] * 1e3]); b.append(F["DISP"][n][:2]); sa.append(A["svm"][k] / 1e6); sb.append(np.sqrt(.5 * ((s[0] - s[1]) ** 2 + (s[1] - s[2]) ** 2 + (s[2] - s[0]) ** 2) + 3 * (s[3] ** 2 + s[4] ** 2 + s[5] ** 2)))
    # a part that hangs free without touching has no stress at all: below a thousandth of an MPa there is nothing to compare
    a, b, sa, sb = map(np.array, (a, b, sa, sb)); e = np.abs(a - b).max(1) / np.abs(b).max(); return len(N), float(np.sqrt((e ** 2).mean())), float(e.max()), float(np.sqrt(((sa - sb) ** 2).mean()) / max(sb.max(), 1e-3)), j["contacts"][0]["mu"], j["physics"]["largeDeflection"], float(o["run"].metal.past[1].max()) if dent else None
def dented(seed): return pressed(seed, True)
def pressed(seed, dent=False):
    try: return seed, touch(seed, dent)
    except subprocess.TimeoutExpired: return seed, "CalculiX took too long"
    except Exception as e: return seed, ("CalculiX: " if isinstance(e, RuntimeError) else "") + repr(e)[-300:]
def metal(seed):
    """A random plate, block or turned part with a notch and maybe a hole, of random metal, held at one side and loaded far past yield at the other.
    Every other one is let go again. One that gives way gets nine tenths of what it can take. Both follow large movements: for small ones CalculiX's
    plasticity is off by a few percent in long sections, also where nothing moves enough for the two to differ (test/yielding.py checks that ours agree)."""
    import random, math; R = random.Random(seed); u = R.uniform; mode = ["stress", "strain", "axi"][seed % 3]; L, H = u(40, 120), u(15, 40); x = u(5, 40) if mode == "axi" else 0; n = u(.25, .45) * H; m = x + u(.3, .7) * L
    q = [(x, 0), (m - n / 2, 0), (m - n / 2 + u(0, .3) * n, n), (m + n / 2, n * u(.6, 1)), (m + n / 2 + u(.1, 3), 0), (x + L, u(-5, 5)), (x + L * u(.9, 1), H), (x + u(0, .1) * L, H * u(.9, 1.2))]
    s = cases.poly([list(p) for p in q], ["bo", "n1", "n2", "n3", "bo", "en", "top", "root"]) + ([("ho", p, 0, 1) for p in cases.arc((x + .75 * L, .55 * H), u(.1, .2) * H, 0, 2 * math.pi)] if R.random() < .5 else [])
    E = 10 ** u(10.5, 11.4); sy = E * u(.0008, .004); hard = R.choice([[[0, 1]], [[0, 1], [u(.01, .05), u(1.05, 1.4)], [u(.2, .4), u(1.5, 2)]], [[0, 1], [1, 1 + u(20, 300)]]]); a = u(0, 2 * math.pi); off = seed % 2 == 1
    j = cases.job(s, [("r1", cases.mat(E=E, nu=u(.2, .4), **{"yield": sy, "hard": hard, "shift": R.choice([0, 1]) if len(hard) > 1 else 0}))], [dict(kind="fixed", edges=["root"]), dict(kind="traction", edges=["en"], tx=math.cos(a) * sy * .01, ty=math.sin(a) * sy * .01)], [],
        mode, .25 if mode == "stress" else 10.0, max(H / u(4, 7) / (2.5 if mode == "stress" else 1), math.sqrt(L * H / 700)), dict(structure=True, yields=True, largeDeflection=True), ccx=False, path=dict(go="up", steps=12))
    def scale(k): j["bcs"][1]["tx"] *= k; j["bcs"][1]["ty"] *= k
    scale(u(1.3, 2.6) * engine.solve({**j, "path": dict(go="up", steps=1)})["run"].metal.reach); p = engine.solve(j)["meta"]["path"]
    while p["gives"] is None and p["spread"] < .01: scale(1.25); p = engine.solve(j)["meta"]["path"]
    if p["gives"] is not None: scale(.9 * p["gives"])
    j["ccx"] = True; j["path"]["go"] = "off" if off else "up"; o = engine.solve(j); r = o["run"]
    with tempfile.TemporaryDirectory() as d: n, e, _, _, rms = nodes(r, *deck(o["meta"], d), lambda q: True)
    return n, e * (p["left"] / p["went"] if (p := o["meta"]["path"]) and off else 1), e, rms, mode, off, float(r.metal.past[1].max()), len(hard) == 1
def bent(seed):
    try: return seed, metal(seed)
    except subprocess.TimeoutExpired: return seed, "CalculiX took too long"
    except Exception as e: return seed, ("CalculiX: " if isinstance(e, RuntimeError) else "") + repr(e)[-300:]
CASES = [("stress", 1, .25), ("stress", .5, .25), ("strain", 1, 0), ("strain", .5, 0), ("axi", 1, 0), ("axi", .5, 0), ("magnet", 1, 0), ("magnet", .5, 0), ("wet", 1, 0), ("stress", 1, 8.0)]
def one(c):
    try: return compare(*c)
    except Exception as e: return repr(e)[:1500]
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    bad = 0
    if sys.argv[1:2] in (["touch"], ["dent"]):      # the corners are rounded: at a sharp one CalculiX pushes sideways even without friction, and the pressure has no limit
        with ProcessPoolExecutor(3) as ex:
            for s, r in ex.map(dented if sys.argv[1] == "dent" else pressed, range(int((sys.argv[2:] or [100])[0]), int((sys.argv[3:] or [112])[0]))):
                if isinstance(r, str): its = r.startswith("CalculiX"); bad += not its; print("info " if its else "CRASH", s, r); continue
                n, e, w, rms, mu, big, ep = r; ok = e < .01 and rms < .05; bad += not ok; print(f"{'pass' if ok else 'FAIL'}  shape {s}, {n} nodes, friction {mu}{', large movements' if big else ''}{f', stretched for good by {100 * ep:.2g} %' if ep is not None else ''}: movement differs by {100 * e:.2g} % (at worst {100 * w:.2g} %), stress by {100 * rms:.2g} % of the peak", flush=True)
        print("problems:", bad); sys.exit(bad > 0)
    if sys.argv[1:2] == ["yield"]:      # what stays when the load is gone is a small rest of two large numbers, so it is judged against those
        with ProcessPoolExecutor(3) as ex:
            for s, r in ex.map(bent, range(int((sys.argv[2:] or [0])[0]), int((sys.argv[3:] or [24])[0]))):
                if isinstance(r, str): its = r.startswith("CalculiX"); bad += not its; print("info " if its else "CRASH", s, r, flush=True); continue
                # a thin plate is a slab of solid elements to CalculiX, and its thickness can't change abruptly from one element to the next. Metal that keeps its strength yields in narrow
                # bands where it does just that, so CalculiX is a little too stiff there. With metal that hardens the gap mostly goes. twoways in test/yielding.py checks ours by hand
                n, e, l, rms, mode, off, ep, flat = r; ok = e < (.005 if mode != "stress" else .02 if flat else .01) and rms < .04; bad += not ok; print(f"{'pass' if ok else 'FAIL'}  part {s}, {mode}, {n} nodes, stretched for good by {100 * ep:.2g} %{', let go' if off else ''}: movement differs by at most {100 * e:.2g} %{f' of what it was under load ({100 * l:.2g} % of what stays)' if off else ''}, stress by {100 * rms:.2g} % of the peak", flush=True)
        print("problems:", bad); sys.exit(bad > 0)
    with ProcessPoolExecutor(2) as ex:
        for (mode, fine, thick), r in zip(CASES, ex.map(one, CASES)):
            if isinstance(r, str): print("CRASH", mode, fine, r); bad += 1; continue
            n, e, pa, pb, rms = r; gap = abs(pa / pb - 1); info = thick == 8.0; ok = n > 500 and e < 2e-3 and rms < .02 and (fine == 1 or gap < .01); bad += not ok and not info
            print(f"{'info' if info else 'pass' if ok else 'FAIL'}  {mode:6s} {'fine mesh' if fine < 1 else 'base mesh'} {n:5d} nodes   displacement differs by at most {100*e:.4f}%   peak stress {pa:.2f} vs {pb:.2f} MPa ({100*gap:.2f}%)" + ("   real 8 mm depth: what an exported deck shows" if info else ""))
    print("problems:", bad); sys.exit(bad > 0)
