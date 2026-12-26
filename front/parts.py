"""The heating element, the warm post, the bracket and the flag on the front page, from jobs written by front/jobs.mjs.

  node front/jobs.mjs folder; python front/parts.py folder [bar|post|corner|flag]      writes assets/front/bar.bin, post.bin, corner.bin and flag.bin
"""
import os, sys, json, glob, re, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [os.path.join(R, "py"), os.path.join(R, "test"), os.path.dirname(os.path.abspath(__file__))]
import engine, march
try: import fast
except Exception: pass
from pack import pack, weld, share
D, only = sys.argv[1], sys.argv[2:]; out = lambda n: os.path.join(R, "assets", "front", n); solve = lambda n: engine.solve(json.load(open(os.path.join(D, n + ".json"))))
def loops(job):      # the drawing itself: every edge as points, and what lies on either side
    o = {}
    for s in job["segs"]:
        p = np.asarray(s["pts"], float); q = p if len(p) == 2 else np.array([(lambda w: ((1 - t) ** 2 * p[0] + 2 * w * t * (1 - t) * p[1] + t * t * p[2]) / ((1 - t) ** 2 + 2 * w * t * (1 - t) + t * t))(bend(p)) for t in np.linspace(0, 1, 13)]); o.setdefault(s["id"], []).append([round(float(v), 2) for v in q.reshape(-1)])
    return o
def bend(p):      # weight of the middle point that makes the curve a circle
    a, c = p[0] - p[1], p[2] - p[1]; return float(np.sin(np.arccos(np.clip(a @ c / np.linalg.norm(a) / np.linalg.norm(c), -1, 1)) / 2))

def bar():
    """Solved at every 20 A. The bar bends as it warms, so the answers don't simply scale; but they change so evenly that a few shapes per
    quantity, mixed by the current, give all of them back. The largest error of that is printed, and checked against runs left out of the mix."""
    I = sorted(int(re.search(r"bar(\d+)", f).group(1)) for f in glob.glob(os.path.join(D, "bar*.json"))); runs = {i: solve(f"bar{i}") for i in I}; r = runs[I[0]]["arrays"]; n_ = len(r["region"]); reg = np.repeat(np.asarray(r["region"]), 6); A, mix, err = {}, {}, {}
    back, X, Y = weld(r["x"], r["y"]); n = len(X); use, test = I[::2] + ([I[-1]] if I[-1] not in I[::2] else []), I[1::2]
    A["t"], A["x"], A["y"], A["r"] = back, X, Y, np.asarray(r["region"])
    for k, u, rank in (("T", 1, 3), ("ux", 1e3, 3), ("uy", 1e3, 3), ("svm", 1e-6, 4), ("J", 1e-6, 2), ("speed", 1e3, 1)):
        F = {i: np.asarray(runs[i]["arrays"][k], float) * u for i in I}; G = {i: share(back, n, F[i]) for i in I}; M = np.array([G[i] for i in I]); U, S, V = np.linalg.svd(M, full_matrices=False); C, B = U[:, :rank] * S[:rank], V[:rank]
        for j in range(rank): top = np.abs(B[j]).max(); B[j] = B[j] / top; A[f"{k}{j}"] = B[j]; C[:, j] *= top
        mix[k] = [[float(f"{v:.6g}") for v in c] for c in C.T]; err[k] = float(np.abs(C @ B - M).max() / np.abs(M).max())
        # between two currents: a smooth curve through the four nearest ones, as js/front.js does it. Tried on every other run, from the ones between
        half = lambda q: (-q[0] + 9 * q[1] + 9 * q[2] - q[3]) / 16; mid = max(float(np.abs(half(C[[m - 3, m - 1, m + 1, m + 3]]) @ B - M[m]).max() / np.abs(M[m]).max()) for m in range(3, len(I) - 3)); print(k, "few shapes:", f"{err[k]:.1e}", "between runs twice as far apart:", f"{mid:.1e}")
    meta = [runs[i]["meta"] for i in I]; probes = [{p["id"]: p.get("value") for p in m["probes"]} if isinstance(m["probes"], list) else {k: v.get("value") for k, v in m["probes"].items()} for m in meta]
    print("bytes", pack(out("bar.bin"), dict(I=I, mix=mix, probes=probes, edges=loops(json.load(open(os.path.join(D, "bar20.json")))), n=n), A, {q: 8 for q in A if q not in "txyr"}), n, "nodes", n_, "triangles")

def post(frames=30):
    """One round of the swirls, cut out where the flow has settled into its rhythm, so that it can be shown over and over."""
    q = solve("post"); m, a = q["meta"], q["arrays"]; t = np.array(m["clock"]["times"]); grab = lambda k: np.asarray(a["~" + k], float).reshape(len(t), -1); T, v = grab("T"), grab("vy"); k = int(np.argmax(v[t > t[-1] * .6].std(0))); tt = np.linspace(0, t[-1], 20000); s = np.interp(tt, t, v[:, k]); on = tt > t[-1] * .5
    up = [tt[i] for i in range(1, len(tt)) if on[i] and s[i - 1] < s[on].mean() <= s[i]]; P = (up[-1] - up[0]) / (len(up) - 1); print("rounds of", np.round(np.diff(up), 4), "s"); at = up[-1] - P + P * np.arange(frames + 1) / frames
    F = np.stack([(lambda j, r: T[j] * (1 - r) + T[j + 1] * r)(int(np.searchsorted(t, x) - 1), (x - t[np.searchsorted(t, x) - 1]) / (t[np.searchsorted(t, x)] - t[np.searchsorted(t, x) - 1])) for x in at]); print("first and last picture differ by", f"{np.abs(F[0] - F[-1]).max():.2g} of {np.ptp(F):.3g} degrees")
    back = np.asarray(a["~map"]).reshape(-1); n = F.shape[1]; X, Y = np.zeros(n), np.zeros(n); X[back], Y[back] = a["x"], a["y"]; job = json.load(open(os.path.join(D, "post.json"))); heat = [p["value"] for p in m["probes"] if p["id"] == "q3"][0]
    print("bytes", pack(out("post.bin"), dict(round=float(P), frames=frames, n=n, heat=heat, push=[float(f"{v:.4g}") for v in np.interp(at[:-1], t, np.array(m["series"]["q1"]["v"], float))], edges=loops(job)), {"t": back, "x": X, "y": Y, "T": F[:-1]}, {"T": 8}), n, "nodes", len(back) // 6, "triangles")
def corner():
    """A bracket with twelve sizes of the radius in its corner: the stress in each, how much load it takes a million times, and between which lives most brackets crack at this load."""
    rows, A = [], {}
    for i, R_ in enumerate(sorted((re.search(r"corner([\d.]+)\.json", f).group(1) for f in glob.glob(os.path.join(D, "corner*.json"))), key=float)):
        q = solve(f"corner{R_}"); a, m = q["arrays"], q["meta"]; back, X, Y = weld(a["x"], a["y"]); n = len(X); w = min(m["life"]["worst"], key=lambda v: v["life"]); life = 10 ** w["life"]; takes = 2000 * min(v["bears"][m["life"]["repeats"].index(1e6)] for v in m["life"]["worst"])
        A[f"{i}t"], A[f"{i}x"], A[f"{i}y"] = back, X, Y
        for k, u in (("ux", 1e3), ("uy", 1e3), ("svm", 1e-6)): A[f"{i}{k}"] = share(back, n, np.asarray(a[k], float) * u)
        top = {p["id"]: p["value"] for p in m["probes"]}; rows.append(dict(r=float(R_) if "." in R_ else int(R_), n=n, life=round(life), takes=round(takes, 1), low=round(10 ** w["low"]), high=round(10 ** w["high"]), at=[round(float(v), 2) for v in w["at"]], peak=round(top["q1"] / 1e6, 2), edges=loops(json.load(open(os.path.join(D, f"corner{R_}.json")))))); print(R_, "mm:", f"{takes:.0f} N a million times, {life:,.0f} times at 2,000 N, most from {10 ** w['low']:,.0f} to {10 ** w['high']:,.0f}", f"{top['q1'] / 1e6:.0f} MPa")
    print("bytes", pack(out("corner.bin"), dict(sizes=rows), A, {q: 8 for q in A if q[-1] not in "txy" or q.endswith(("ux", "uy"))}))
def rounds(t, s, on):      # the moments at which a swinging value passes its middle on the way up
    mid = (s[on].max() + s[on].min()) / 2; return np.array([t[i - 1] + (mid - s[i - 1]) / (s[i] - s[i - 1]) * (t[i] - t[i - 1]) for i in range(1, len(t)) if on[i - 1] and s[i - 1] < mid <= s[i]])
def flag(frames=32):
    """One swing of the flag at each of a few speeds of the oil. A few shapes per quantity, mixed by the moment, give every picture back; the largest error of that is printed."""
    U = sorted(int(re.search(r"flag(\d+)", f).group(1)) for f in glob.glob(os.path.join(D, "flag*.json"))); A, runs = {}, []
    for i, u in enumerate(U):
        q = solve(f"flag{u}"); m, a = q["meta"], q["arrays"]; t = np.array(m["clock"]["times"]); s = {k: np.array(v["v"], float) for k, v in m["series"].items()}; back = np.asarray(a["~map"]).reshape(-1); n = int(back.max()) + 1; X, Y = np.zeros(n), np.zeros(n); X[back], Y[back] = a["x"], a["y"]; reg = np.asarray(a["region"])
        if i == 0: A["t"], A["x"], A["y"], A["r"] = back, X, Y, reg; first = X, Y
        else: assert np.allclose(first, (X, Y)), "every speed needs the same mesh"
        on = t > t[-1] * .5; up = rounds(t, s["q1"], on); wide = np.ptp(s["q1"][on]) * 1e3; still = t[-1] < 1; assert not still or wide < .02
        if not still: g = np.diff(up); assert np.ptp(g) < .03 * g.mean(), f"not in its rhythm yet: {g}"
        P = 0 if still else float((up[-1] - up[0]) / (len(up) - 1)); at = np.array([t[-1]]) if still else up[-1] - P + P * np.arange(frames) / frames; soft = int(reg[np.argmin(abs(a["x"].reshape(-1, 6).mean(1) - 40) + abs(a["y"].reshape(-1, 6).mean(1) - 20))]); cloth = np.unique(back.reshape(-1, 6)[reg == soft]); mix = {}
        for k, to, rank in (("ux", 1e3, 5), ("uy", 1e3, 5), ("speed", 1e3, 8), ("svm", 1e-3, 6)):
            v = np.asarray(a["~" + k], float).reshape(len(t), -1); v = np.where(np.isnan(v), np.asarray(a["~g" + k[1]], float).reshape(v.shape), v) if k[0] == "u" else v; v = np.nan_to_num(v) * to; F = np.stack([(lambda j, r: v[j] * (1 - r) + v[j + 1] * r)(*(lambda j: (j, (x - t[j]) / (t[j + 1] - t[j])))(min(len(t) - 2, int(np.searchsorted(t, x, "right") - 1)))) for x in at]); F = F[:, cloth] if k == "svm" else F
            W, S_, V = np.linalg.svd(F, full_matrices=False); r = min(rank, len(at)); C, B = W[:, :r] * S_[:r], V[:r]
            for j in range(r): top = np.abs(B[j]).max() or 1; A[f"{i}{k}{j}"] = B[j] = B[j] / top; C[:, j] *= top
            mix[k] = [[float(f"{v:.4g}") for v in c] for c in C.T]; err = float(np.abs(C @ B - F).max() / np.abs(F).max()); print(u, k, f"few shapes: {err:.1e}", end="; ")
        over = lambda v: v[on & (t > up[-1] - P * (len(up) - 1)) & (t <= up[-1])] if not still else v[-1:]
        runs.append(dict(U=u / 100, round=P, swing=[round(float(f(over(s["q1"]))) * 1e3, 3) for f in (np.min, np.max)], drag=float(f"{np.mean(over(s['q3'])):.4g}"), mix=mix)); print("\n", u, "cm/s:", "at rest" if still else f"{1 / P:.2f} swings a second", runs[-1]["swing"], "mm, drag", runs[-1]["drag"], "N", len(back) // 6, "triangles", n, "nodes")
    A["c"] = cloth; print("bytes", pack(out("flag.bin"), dict(runs=runs, n=n, frames=frames, soft=soft, edges=loops(json.load(open(os.path.join(D, f"flag{U[0]}.json"))))), A, {q: 8 for q in A if q not in "txyrc"}))
for f in (bar, post, corner, flag):
    if not only or f.__name__ in only: f()
