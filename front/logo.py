"""The logo: one plate with a hole, once for each of four kinds of physics. Needs shapely.
python3 front/logo.py      writes assets/icon.svg and prints the paths used in index.html, app.html and js/wait.js; then node front/logo.mjs for the pictures"""
import math, os
from shapely.geometry import Polygon
from shapely.ops import unary_union

A, U, V, DZ, GAP, R = (38, 3), (58, 13), (-34, 37), 13, 3.4, .27      # corner, the two sides, from plate to plate, the light between them, size of the hole
LIGHT, DARK = ["#ffe03d", "#1b9e8a", "#d4482f", "#6d4bc4"], ["#ffe03d", "#2fb8a2", "#ea6248", "#8d70e0"]
at = lambda u, v, z: (A[0] + U[0] * u + V[0] * v, A[1] + U[1] * u + V[1] * v + z)
hole = lambda z: [at(.5 + R * math.cos(t * math.pi / 24), .5 + R * math.sin(t * math.pi / 24), z) for t in range(48)]
plate = lambda z: Polygon([at(0, 0, z), at(1, 0, z), at(1, 1, z), at(0, 1, z)], [hole(z)])


def seen():
    """What can be seen of each plate past the ones above it."""
    out, above = [], []
    for i in range(4):
        q = plate(i * DZ)
        if above: q = q.difference(unary_union(above))
        out.append(q); above += [plate(i * DZ + s * GAP / 8) for s in range(9)]
    return out


def path(q, dx=0.0, dy=0.0, k=1.0, n=1):
    num = lambda v: f"{round(v, n):g}"; o = ""
    for p in getattr(q, "geoms", [q]):
        if p.area < .05: continue
        for r in (p.exterior, *p.interiors): r = r.simplify(.02); o += "M" + "L".join(f"{num((x + dx) * k)} {num((y + dy) * k)}" for x, y in list(r.coords)[:-1]) + "Z"
    return o


if __name__ == "__main__":
    P = seen(); a = [min(q.bounds[i] for q in P) for i in (0, 1)]; b = [max(q.bounds[i] for q in P) for i in (2, 3)]; w, h = b[0] - a[0], b[1] - a[1]; s = max(w, h); dx, dy = -a[0] + (s - w) / 2, -a[1] + (s - h) / 2; K = 100 / s
    paths = [path(q, dx, dy, K) for q in P]
    css = "".join(f".p{i}{{fill:{c}}}" for i, c in enumerate(LIGHT)) + "@media(prefers-color-scheme:dark){" + "".join(f".p{i}{{fill:{c}}}" for i, c in enumerate(DARK)) + "}"
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    open(os.path.join(here, "assets", "icon.svg"), "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><style>{css}</style>' + "".join(f'<path class="p{i}" d="{p}"/>' for i, p in enumerate(paths)) + "</svg>\n")
    inline = '<svg class="mark" viewBox="0 0 100 100" width="{0}" height="{0}" aria-hidden="true">' + "".join(f'<path class="p{i}" d="{p}"/>' for i, p in enumerate(paths)) + "</svg>"; print(inline)
    print("one plate:", path(plate(0), dx, dy, K), "step", round(DZ * K, 2), "gap", round(GAP * K, 2))
