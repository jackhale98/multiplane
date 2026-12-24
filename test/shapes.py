"""Natural frequencies and buckling against textbook answers, and against CalculiX: flat parts on the same mesh, beams as full 3D models.
python test/shapes.py [known|flat|beams]"""
import sys, os, math, re, subprocess, tempfile; sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "py"), os.path.dirname(__file__)]
import numpy as np, engine, cases, fast
from cases import poly, mat, arc, P
E, RHO, G = 200e9, 7800.0, 200e9 / 2.6; STEEL = mat(E=E, rho=RHO); bad = 0

def outline(q): return poly(q, [f"e{i}" for i in range(len(q))])
def channel(W=50, H=100, l=15, t=2): return [[0, 0], [W, 0], [W, l], [W - t, l], [W - t, t], [t, t], [t, H - t], [W - t, H - t], [W - t, H - l], [W, H - l], [W, H], [0, H]]
def ibeam(b=50, h=100, f=5, w=4): return [[-b/2, -h/2], [b/2, -h/2], [b/2, -h/2+f], [w/2, -h/2+f], [w/2, h/2-f], [b/2, h/2-f], [b/2, h/2], [-b/2, h/2], [-b/2, h/2-f], [-w/2, h/2-f], [-w/2, -h/2+f], [-b/2, -h/2+f]]
def ring(R, t): return [("o", q, 1, 0) for q in arc((0, 0), R + t / 2, 0, 2 * math.pi)] + [("i", q, 0, 1) for q in arc((0, 0), R - t / 2, 0, 2 * math.pi)]
# load may hold loose=True: the free end of a cantilever then isn't kept in shape by whatever pushes on it, as in the 3D model
def beam(segs, L, ends="pp", h=5, load={}, count=6): return cases.job(segs, [("r1", STEEL)], [], [], "beam", L, h, dict(structure=True), beam=dict(ends=ends, **load), modes=dict(freq=True, buckling=ends != "free", count=count))
def flat(segs, bcs, mode="stress", depth=10.0, h=5, count=6, material=STEEL): return cases.job(segs, [("r1", material)], bcs, [], mode, depth, h, dict(structure=True), modes=dict(freq=True, buckling=True, count=count))
def solve(j): o = engine.solve(j); return o["meta"]["modes"], o
def values(m, k, *kind): return [q["value"] for q in m[k] if not kind or q["kind"] in kind]
def show(name, rows):
    global bad; print(name)
    for lab, got, ref, tol in rows: ok = abs(got / ref - 1) <= tol; bad += not ok; print(f"   {'pass' if ok else 'FAIL'}  {lab:52s} {got:12.6g}  reference {ref:12.6g}  {100 * (got / ref - 1):+.2f}%")

def known():
    # A slender bar held in every way: Euler's loads and the frequencies of a slender beam. A fixed end also stops the bar from
    # getting thinner there, which beam theory leaves out, so those come out up to half a percent higher
    L, b, h = 1.0, .01, .02; I1, I2, m = b ** 3 * h / 12, h ** 3 * b / 12, RHO * b * h; hz = lambda x, I: x * x / 2 / math.pi * math.sqrt(E * I / m / L ** 4)
    for ends, K, x in (("pp", 1, math.pi), ("ff", .5, 4.73004), ("fp", .699156, 3.926602), ("fc", 2, 1.875104), ("free", 0, 4.73004)):
        tol = .001 if ends in ("pp", "free") else .005; M, _ = solve(beam(outline([[0, 0], [10, 0], [10, 20], [0, 20]]), 1000, ends)); rows = [("first frequency (beam theory)", values(M, "frequencies")[0], hz(x, I1), tol)]
        if K: rows.insert(0, ("buckling load, N (Euler)", M["factor"], math.pi ** 2 * E * I1 / (K * L) ** 2, tol))
        show(f"slender bar, {ends}", rows)
    M, _ = solve(beam(outline([[0, 0], [10, 0], [10, 20], [0, 20]]), 1000, "pp", load=dict(N=-20000))); show("the same bar pulled", [("first frequency (a string and a beam)", values(M, "frequencies")[0], hz(math.pi, I1) * math.sqrt(1 + 20000 / (math.pi ** 2 * E * I1)), .002)])
    # Bending tips an I-beam sideways: pi/L sqrt(E Iy (G J + E Cw pi^2/L^2)), with the section's own values
    M, _ = solve(beam(outline(ibeam()), 2000, "pp", 8, dict(Mx=1000))); s = M["section"]; tip = math.pi / 2 * math.sqrt(E * s["I2"] * (G * s["J"] + E * s["Cw"] * (math.pi / 2) ** 2)) / 1000; fl = 5e-3 * .05 ** 3 / 12; show("I-beam bent until it tips", [("tips at, times 1 kN m", M["factor"], tip, .005), ("warping constant (two flanges)", s["Cw"], fl * .095 ** 2 / 2, .01)])
    # A push far from the shear centre bends and twists a channel at once: the cubic of Timoshenko and Vlasov, one axis of symmetry
    M, _ = solve(beam(outline(channel()), 1800)); s = M["section"]; A, k = s["area"], math.pi / 1.8; d = (s["cx"] - s["sx"]) * 1e-3; r2 = (s["I1"] + s["I2"]) / A + d * d; Px, Py, Pt = E * s["I1"] * k * k, E * s["I2"] * k * k, (G * s["J"] + E * s["Cw"] * k * k) / r2; g = 1 - d * d / r2
    show("lipped channel", [("bends and twists, N (Vlasov)", M["factor"], (Px + Pt - math.sqrt((Px + Pt) ** 2 - 4 * g * Px * Pt)) / 2 / g, .01), ("bends sideways, N (Euler, a little stiff)", values(M, "buckling", "bend")[0], Py, .02)])
    # Walls of a square box ripple like long plates held at both edges: k = 4
    t, B = 1.0, 60.0; j = beam([(f"o{i}", q, 1, 0) for i, q in enumerate([[[0, 0], [B + t, 0]], [[B + t, 0], [B + t, B + t]], [[B + t, B + t], [0, B + t]], [[0, B + t], [0, 0]]])] + [(f"i{i}", q, 0, 1) for i, q in enumerate([[[t, t], [B, t]], [[B, t], [B, B]], [[B, B], [t, B]], [[t, B], [t, t]]])], 600, "pp", 3); M, _ = solve(j)
    show("thin square box", [("walls ripple at, MPa", M["factor"] / M["section"]["area"] / 1e6, 4 * math.pi ** 2 * E / 12 / .91 * (t / B) ** 2 / 1e6, .02), ("twisting constant (Bredt)", M["section"]["J"], B ** 3 * t * 1e-12, .02)])
    # In the page
    bar = outline([[0, 0], [200, 0], [200, 5], [0, 5]]); hz = lambda x, L, h: x * x / 2 / math.pi * math.sqrt(E * h * h / 12 / RHO / L ** 4); held = dict(kind="fixed", edges=["e3"])
    M, _ = solve(flat(bar, [held, dict(kind="pressure", edges=["e1"], p=1e6)], h=2.5)); show("flat strip pushed on its end", [("buckling (Euler)", M["factor"] * 1e6, math.pi ** 2 * E * .005 ** 2 / 12 / 4 / .2 ** 2, .003), ("first frequency, eased by the push", values(M, "frequencies")[0], hz(1.875104, .2, .005) * math.sqrt(1 - .9277 / M["factor"]), .002)])
    M, _ = solve(flat(bar, [], h=2.5)); show("the same strip, held by nothing", [(f"frequency {i + 1} (beam theory)", values(M, "frequencies")[i], hz(x, .2, .005), .004 * (i + 1)) for i, x in enumerate((4.73004, 7.853205))])
    R, t = .1, .002; D = E * t ** 3 / 12 / .91; M, _ = solve(flat(ring(100, 2), [dict(kind="pressure", edges=["o"], p=1e5), dict(kind="spring", edges=["i"], k=1e4)], "strain", 1000, 6)); show("long pipe under outside pressure", [("collapses at, bar (3 D / R^3)", M["factor"], 3 * D / R ** 3 / 1e5, .03), ("goes oval, eased by the pressure, Hz", [v for v in values(M, "frequencies") if v > 20][0], 6 / math.sqrt(5) / 2 / math.pi * math.sqrt(D / RHO / t / R ** 4 * (1 - 1 / M["factor"])), .01)])

def ccx(deck, freq, factor):
    """Runs CalculiX and reads the frequencies (Hz) or buckling factors from its table."""
    with tempfile.TemporaryDirectory() as d:
        open(d + "/m.inp", "w").write(deck); p = subprocess.run(["ccx", "-i", "m"], cwd=d, capture_output=True, text=True, timeout=100, env={**os.environ, "OMP_NUM_THREADS": "1"}); out = open(d + "/m.dat").read() if os.path.exists(d + "/m.dat") else ""
    f, b = [], []; mode = None
    for l in out.splitlines():
        if "E I G E N V A L U E" in l: mode = f
        elif "B U C K L I N G" in l: mode = b
        elif "P A R T I C I P A T I O N" in l or "E F F E C T I V E" in l: mode = None
        q = l.split()
        if mode is not None and q and q[0].isdigit() and len(q) in (2, 5): mode.append(float(q[1] if mode is b else q[3]))
    if len(f) < freq or len(b) < factor: raise RuntimeError(p.stdout[-1500:])
    return f, b

def solid(section, L, ends, nz, count=6, push=1.0, quarter=None):
    """The same beam as a 3D CalculiX model of 20-node bricks. section: list of (x lines, y lines, cells kept)."""
    X, Y, keep = section; Z = np.linspace(0, L, nz + 1); node, xyz, elem = {}, [], []
    def n(*p):
        k = tuple(np.round(p, 5));
        if k not in node: node[k] = len(xyz) + 1; xyz.append(k)
        return node[k]
    for i, j in keep:
        x0, x1, y0, y1 = X[i], X[i + 1], Y[j], Y[j + 1]; xm, ym = (x0 + x1) / 2, (y0 + y1) / 2; C = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]; M = [(xm, y0), (x1, ym), (xm, y1), (x0, ym)]
        for a, c in zip(Z, Z[1:]): elem.append([n(*q, a) for q in C] + [n(*q, c) for q in C] + [n(*q, a) for q in M] + [n(*q, c) for q in M] + [n(*q, (a + c) / 2) for q in C])
    A = sum((X[i + 1] - X[i]) * (Y[j + 1] - Y[j]) for i, j in keep); end = [k for q, k in node.items() if q[2] == 0], [k for q, k in node.items() if abs(q[2] - L) < 1e-6]; first = {nz * i + 1 for i in range(len(keep))}; last = {nz * (i + 1) for i in range(len(keep))}
    o = ["*NODE, NSET=ALL"] + [f"{i + 1},{a:.6f},{b:.6f},{c:.6f}" for i, (a, b, c) in enumerate(xyz)] + ["*ELEMENT, TYPE=C3D20R, ELSET=BAR"]
    for i, e in enumerate(elem): s = [str(i + 1)] + [str(q) for q in e]; o += [",".join(s[:12]) + ",", ",".join(s[12:])]
    o += ["*MATERIAL, NAME=S", "*ELASTIC", f"{E / 1e6},0.3", "*DENSITY", f"{RHO * 1e-12}", "*SOLID SECTION, ELSET=BAR, MATERIAL=S", "*BOUNDARY"] + [f"{k},1,{3 if ends == 'fc' else 2}" for k in end[0]] + ([f"{k},1,2" for k in end[1]] + [f"{node[tuple(np.round((X[keep[0][0]], Y[keep[0][1]], L / 2), 5))]},3,3"] if ends == "pp" else [])
    load = ["*DLOAD"] + ([f"{e},P1,{push / A}" for e in first] if ends == "pp" else []) + [f"{e},P2,{push / A}" for e in last]
    return "\n".join(o + ["*STEP", "*FREQUENCY", str(count), "*END STEP", "*STEP", "*BUCKLE", f"{count},1e-7"] + load + ["*END STEP", ""]), len(xyz)

def cells(x, y, inside): return x, y, [(i, j) for i in range(len(x) - 1) for j in range(len(y) - 1) if inside((x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2)]
def beams(only=None):
    # In the short pinned channel the ends also stop the squeezed walls from widening, which brings the ripples on about 1.5% early.
    # The app leaves that out: with a material that does not widen (nu = 0) the two agree to 0.5%. The app also lists one ripple per kind, CalculiX all of them.
    lin = lambda a, b, n: list(np.linspace(a, b, n + 1)); W, H, l, t = 50, 100, 15, 2
    ch = cells([0, t] + lin(t, W - t, 5)[1:] + [W], [0, t] + lin(t, l, 2)[1:] + lin(l, H - l, 8)[1:] + lin(H - l, H - t, 2)[1:] + [H], lambda x, y: x < t or y < t or y > H - t or x > W - t and (y < l or y > H - l)); ell = cells([0, 6, 16, 28, 40], [0, 6, 20, 40, 60, 80], lambda x, y: x < 6 or y < 6)
    for name, sec, pts, L, ends, nz, h in (("lipped channel, 500 mm, pinned", ch, channel(), 500, "pp", 40, 3), ("lipped channel, 900 mm, fixed and free", ch, channel(), 900, "fc", 45, 3), ("unequal angle, 700 mm, fixed and free", ell, [[0, 0], [40, 0], [40, 6], [6, 6], [6, 80], [0, 80]], 700, "fc", 45, 8)):
        if only and only not in name: continue
        deck, n = solid(sec, L, ends, nz); f, b = ccx(deck, 4, 3); M, _ = solve(beam(outline(pts), L, ends, h, dict(loose=True))); nb = 1 if ends == "pp" else 3; b = [v for v in b if v > 0]
        show(f"{name}   [CalculiX: {n} nodes in 3D]", [(f"buckling {i + 1}, N", values(M, "buckling")[i], b[i], .01 if ends == "fc" else .02) for i in range(nb)] + [(f"frequency {i + 1}, Hz", values(M, "frequencies")[i], f[i], .01) for i in range(4)])

def same_mesh():
    """Flat parts: CalculiX gets the very mesh the app made, so only the method differs."""
    for name, mode, pts, bcs, h in (("bracket pushed at its tip, long section", "strain", [[0, 0], [22, 0], [22, 58], [100, 58], [100, 80], [0, 80]], [dict(kind="fixed", edges=["e5"]), dict(kind="pressure", edges=["e3"], p=1e6)], 5), ("round cup squeezed from its end", "axi", [[40, 0], [42, 0], [42, 80], [40, 80]], [dict(kind="roller", edges=["e0"]), dict(kind="traction", edges=["e2"], tx=0, ty=-1e6)], 1.2)):
        M, o = solve({**flat(outline(pts), bcs, mode, 1000.0, h), "ccx": True}); deck = o["meta"]["ccx"]; deck = re.sub(r"(\*ELASTIC)", f"*DENSITY\n{RHO * 1e-12}\n\\1", deck, count=1); head, step = deck.split("*STEP", 1); body = re.sub(r"\*STATIC.*\n(?:[^*].*\n)?", "", step.split("\n", 1)[1]); body = re.sub(r"\*(NODE|EL) (FILE|PRINT).*\n(?:[^*].*\n)?", "", body)
        free = values(solve(flat(outline(pts), [b for b in bcs if b["kind"] in ("fixed", "roller")], mode, 1000.0, h))[0], "frequencies"); f, b = ccx(head + "*STEP\n*FREQUENCY\n6\n*END STEP\n*STEP\n*BUCKLE\n6,1e-7\n" + body, 3, 1); b = [v for v in b if v > 0]
        show(name, [(f"frequency {i + 1}, Hz", free[i], f[i], .01) for i in range(3)] + [("buckling factor", M["factor"], b[0], .02)])

if __name__ == "__main__":
    for a in sys.argv[1:] or ["known", "flat", "beams"]: {"known": known, "flat": same_mesh, "beams": beams}.get(a, lambda: beams(a))()
    print("problems:", bad); sys.exit(bad > 0)
