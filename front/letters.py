"""The headline of the front page, as steel plates. Takes the letters out of the app's own typeface, stands each one on its foot, and solves it for a
sideways and an upward pull of 1 kN at every place where it can be grabbed. In linear elasticity any other pull is a sum of those two, so the page
can show the solver's answer for whatever a visitor does without solving anything.

  python front/letters.py      needs ngsolve, scipy, fonttools, brotli and shapely; writes assets/front/letters.bin
"""
import os, sys, math, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [os.path.join(R, "py"), os.path.join(R, "test"), os.path.dirname(os.path.abspath(__file__))]
import engine
try: import fast
except Exception: pass
from cases import job, mat, P
from pack import pack, weld, share
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.recordingPen import DecomposingRecordingPen
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
WORD, HIGH, THICK, WEIGHT, SUNK = "MULTIPLANE", 100.0, 10.0, 750, 5.0      # mm; the weight of the typeface; how deep the letters stand in the ground, so that their round ends don't weaken the foot
# where a letter can be grabbed: across its width and up its height, from 0 to 1. The nearest stretch of outline takes the force.
GRAB = {"M": [(0, 1), (1, 1)], "U": [(0, 1), (1, 1)], "L": [(0, 1)], "T": [(0, .95), (1, .95)], "I": [(.5, 1)], "P": [(1, .75)], "A": [(.5, 1)], "N": [(0, 1), (1, 1)], "E": [(1, .95), (1, .5)]}

def outline(gs, name, k):
    pen = DecomposingRecordingPen(gs); gs[name].draw(pen); rings, ring, last = [], [], None
    for op, a in pen.value:
        if op == "moveTo": ring = [a[0]]; last = a[0]
        elif op == "lineTo": ring.append(a[0]); last = a[0]
        elif op == "qCurveTo":
            pts = list(a); on = [((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for p, q in zip(pts[:-2], pts[1:-1])] + [pts[-1]]
            for c, e in zip(pts[:-1], on):
                n = max(2, int(math.ceil(math.sqrt(math.hypot(last[0] - 2 * c[0] + e[0], last[1] - 2 * c[1] + e[1]) * k / 4 / .12)))); ring += [((1 - t) ** 2 * last[0] + 2 * t * (1 - t) * c[0] + t * t * e[0], (1 - t) ** 2 * last[1] + 2 * t * (1 - t) * c[1] + t * t * e[1]) for t in np.linspace(0, 1, n + 1)[1:]]; last = e
        elif op in ("closePath", "endPath"): rings.append([(x * k, y * k) for x, y in ring])
    area = lambda r: sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(r, r[1:] + r[:1])) / 2; sign = area(max(rings, key=lambda r: abs(area(r)))) > 0
    solid = unary_union([Polygon(r).buffer(0) for r in rings if (area(r) > 0) == sign]); holes = [Polygon(r).buffer(0) for r in rings if (area(r) > 0) != sign]
    return solid.difference(unary_union(holes)) if holes else solid

def tidy(ring, tol=.5):      # drops points that make edges too short to be worth a triangle
    q = [ring[0]]
    for p in ring[1:-1]:
        if math.hypot(p[0] - q[-1][0], p[1] - q[-1][1]) > tol: q.append(p)
    return q
font = instantiateVariableFont(TTFont(os.path.join(R, "assets", "national-park-latin-wght-normal.woff2")), {"wght": WEIGHT}); gs, cm = font.getGlyphSet(), font.getBestCmap(); k = HIGH / font["OS/2"].sCapHeight
letters, A, done = [], {}, {}
for ch in WORD:
    if ch in done: letters.append(done[ch]); continue
    shape = outline(gs, cm[ord(ch)], k); y0 = shape.bounds[1]; shape = shape.intersection(box(-1e3, max(y0, 0) + SUNK, 1e3, 1e3)); shape = max(shape.geoms, key=lambda g: g.area) if hasattr(shape, "geoms") else shape
    shape = shape.simplify(.12); x0, y0, x1, y1 = shape.bounds; segs, rings = [], []; no = 0
    for ring, inner in [(shape.exterior, False)] + [(r, True) for r in shape.interiors]:
        q = tidy(list(ring.coords)); ccw = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(q, q[1:] + q[:1])) > 0; q = q[::-1] if ccw == inner else q; rings.append(q)
        for a, b in zip(q, q[1:] + q[:1]): segs.append((f"e{no}", [list(a), list(b)], 1, 0, 6)); no += 1
    mid = {s[0]: ((s[1][0][0] + s[1][1][0]) / 2, (s[1][0][1] + s[1][1][1]) / 2) for s in segs}; foot = [n for n, m in mid.items() if m[1] < y0 + .3]; grabs, cases = [], []
    for gx, gy in GRAB[ch]:
        want = (x0 + gx * (x1 - x0), y0 + gy * (y1 - y0)); near = min(mid, key=lambda n: math.hypot(mid[n][0] - want[0], mid[n][1] - want[1])); c = mid[near]; on = [s for s in segs if math.hypot(mid[s[0]][0] - c[0], mid[s[0]][1] - c[1]) < 6 and s[0] not in foot]; w = [math.hypot(s[1][0][0] - s[1][1][0], s[1][0][1] - s[1][1][1]) for s in on]
        at = [sum(mid[s[0]][i] * v for s, v in zip(on, w)) / sum(w) for i in (0, 1)]; grabs.append(at)
        for F in ((1000, 0), (0, 1000)): cases.append(([s[0] for s in on], F))
    out = {}
    for i, (edges, F) in enumerate(cases):
        r = engine.solve(job(segs, [("r1", mat(E=205e9, nu=.3))], [dict(kind="fixed", edges=foot), dict(kind="force", edges=edges, Fx=F[0], Fy=F[1])], [P("s", "region", "svm", agg="max", regions=["r1"])], "stress", THICK, 14, dict(structure=True)))["arrays"]
        if i == 0: back, X, Y = weld(r["x"], r["y"]); n = len(X)
        for c, u in (("ux", 1e3), ("uy", 1e3), ("sxx", 1e-6), ("syy", 1e-6), ("sxy", 1e-6)): out[f"{c}{i}"] = share(back, n, np.asarray(r[c]) * u)
    key = f"{len(done)}"; A[key + "t"] = back.astype(np.uint16); A[key + "x"], A[key + "y"] = X - x0, Y - y0
    for c, v in out.items(): A[key + c] = v
    done[ch] = dict(c=ch, i=len(done), n=n, w=x1 - x0, h=y1 - y0, left=x0, right=gs[cm[ord(ch)]].width * k - x1, grab=[[g[0] - x0, g[1] - y0] for g in grabs], rings=[[round(float(v), 2) for p in q for v in (p[0] - x0, p[1] - y0)] for q in rings]); letters.append(done[ch])
    svm = lambda j: np.sqrt(out[f"sxx{j}"] ** 2 + out[f"syy{j}"] ** 2 - out[f"sxx{j}"] * out[f"syy{j}"] + 3 * out[f"sxy{j}"] ** 2); print(ch, n, "nodes", len(back) // 6, "triangles; 1 kN sideways:", *(f"{svm(2 * j).max():.0f} MPa, {np.hypot(out[f'ux{2 * j}'], out[f'uy{2 * j}']).max():.3f} mm;" for j in range(len(grabs))))
os.makedirs(os.path.join(R, "assets", "front"), exist_ok=True); print("bytes", pack(os.path.join(R, "assets", "front", "letters.bin"), dict(word=WORD, high=HIGH, thick=THICK, letters=[dict(l) if WORD.index(l["c"]) == i else dict(c=l["c"], i=l["i"]) for i, l in enumerate(letters)]), A, {q: 8 for q in A if q[1] in "us"}))
