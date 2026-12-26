"""A steady flow that goes round the parts where they are by now: against a formula, and against the same parts drawn in their moved place.
python test/streams.py [soft|redrawn|tube|warm|heated|pulled|small|both|shut|shapes|finer]"""
import sys, os, math; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, fast, engine
from cases import mat, job, poly, arc, P
bad = 0; TESTS = {}
def test(f): TESTS[f.__name__] = f; return f
def say(name, got, want, tol, size=0.0):
    global bad; off = abs(got - want) / max(abs(want), size, 1e-300); ok = off <= tol; bad += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got:.6g}, expected {want:.6g} ({100 * (got - want) / max(abs(want), size, 1e-300):+.3f}%)")
def holds(name, ok, more=""):
    global bad; bad += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {name} {more}")
def go(j): o = engine.solve(j); return {p["id"]: p.get("value", p.get("error")) for p in o["meta"]["probes"]}, o
def flat(on=True, **k): return dict(flow=True, structure=True, follow=on, **k)
FL = lambda **k: mat("fluid", **{**dict(rho=1.0, mu=.1), **k})


@test
def soft():
    """A thin channel over a soft layer. The layer gives way with the pressure right above it, d = p t / E when it doesn't bulge sideways, and in a thin channel the pressure falls as 12 mu q / h^3. Together: k (h^4 - h0^4) = 48 mu q (L - x)."""
    L, h0, t, mu = 80.0, .5, 1.0, .1
    for name, give in (("a tenth", .1), ("a third", .33)):      # how much wider the channel gets at the inlet
        U = .01; q = U * h0 * 1e-3; k = 48 * mu * q * L * 1e-3 / ((h0 * 1e-3) ** 4 * ((1 + give) ** 4 - 1)); E = k * t * 1e-3; p0 = give * h0 * 1e-3 * k
        s = [("in", [[0, t + h0], [0, t]], 1, 0), ("w", [[0, t], [L, t]], 1, 2), ("out", [[L, t], [L, t + h0]], 1, 0), ("top", [[L, t + h0], [0, t + h0]], 1, 0), ("a", [[0, t], [0, 0]], 2, 0), ("b", [[0, 0], [L, 0]], 2, 0), ("c", [[L, 0], [L, t]], 2, 0)]
        j = lambda on: job(s, [("f", FL(mu=mu)), ("s", mat(E=E, nu=0.0))], [dict(kind="inlet", edges=["in"], U=U, profile="developed"), dict(kind="outlet", edges=["out"], p=0), dict(kind="fixed", edges=["b"]), dict(kind="roller", edges=["a", "c"])], [P("p", "edge", "p", agg="avg", edges=["in"]), P("d", "point", "uy", x=1.0, y=t), P("Q", "edge", "flowrate", agg="total", edges=["out"])], "strain", 1000.0, .25, flat(on))
        v, o = go(j(True)); a, _ = go(j(False)); at = lambda x: ((h0 * 1e-3) ** 4 + 48 * mu * q * (L - x) * 1e-3 / k) ** .25 - h0 * 1e-3
        say(f"opens by {name}: pressure at the inlet, Pa", v["p"], p0, .012); say("  how far the wall gives way 1 mm in, m", -v["d"], at(1.0), .012); print(f"       with the flow of the drawn shape: {a['p']:.4g} Pa. Rounds: {o['meta']['follow']['flow']['rounds']}")


def outline(o, segs, only):
    """The same drawing with these edges where the parts have moved to."""
    r = o["run"]; d = r.G["d"]; mm = 1e3; out = []
    def to(p):
        for a in range(25):      # a point on the rim can fall just outside the mesh
            e = [0, 1e-10, 1e-8, 1e-7][(a + 7) // 8]; q = (p[0] / mm + e * math.cos(a), p[1] / mm + e * math.sin(a))
            try:
                m = r.mesh(*q)
                if r.elreg[m.nr] in only: u = d(m); return [p[0] + u[0] * mm, p[1] + u[1] * mm] if math.hypot(*u) > 1e-7 else list(p)      # what is held stays exactly where it is, or the outline has a gap
            except Exception: pass
        return list(p)
    for name, pts, l, rr, *h in segs:
        n = max(3, round(2 * math.dist(*pts) / (h[0] if h else 2)))
        if name not in o["moved"]: out.append((name, [to(p) for p in pts] if name in o["ends"] else pts, l, rr, *h)); continue
        P_ = [to([pts[0][0] + (pts[-1][0] - pts[0][0]) * i / 2 / n, pts[0][1] + (pts[-1][1] - pts[0][1]) * i / 2 / n]) for i in range(2 * n + 1)]
        for i in range(n): a, m, b = P_[2 * i:2 * i + 3]; out.append((name, [a, [2 * m[0] - (a[0] + b[0]) / 2, 2 * m[1] - (a[1] + b[1]) / 2], b], l, rr, *h))
    return out


def flap(on=True, E=5e5, U=.1, h=2.5, **k):
    s = [("in", [[0, 20], [0, 0]], 1, 0), ("wa", [[0, 0], [30, 0]], 1, 0), ("fl", [[30, 0], [30, 12]], 1, 2, 1), ("ft", [[30, 12], [31.5, 12]], 1, 2, .5), ("fr", [[31.5, 12], [31.5, 0]], 1, 2, 1), ("fb", [[30, 0], [31.5, 0]], 2, 0, .5), ("wb", [[31.5, 0], [90, 0]], 1, 0), ("ou", [[90, 0], [90, 20]], 1, 0), ("wt", [[90, 20], [0, 20]], 1, 0)]
    W = ["fl", "ft", "fr"]; f = {**dict(rho=1000.0, mu=.2), **k.pop("fluid", {})}; ph = {**flat(on, largeDeflection=True), **k.pop("physics", {})}
    return s, job(s, [("f", mat("fluid", **f)), ("s", mat(E=E, nu=.3, **k.pop("solid", {})))], [dict(kind="inlet", edges=["in"], U=U, profile="developed", T=20.0), dict(kind="outlet", edges=["ou"], p=0.0), dict(kind="fixed", edges=["fb"]), *k.pop("bcs", [])], [P("Fx", "edge", "Fx", agg="total", edges=W), P("Fy", "edge", "Fy", agg="total", edges=W), P("p", "edge", "p", agg="avg", edges=["in"]), P("ux", "point", "ux", x=30.0, y=12.0), P("uy", "point", "uy", x=30.0, y=12.0), P("R", "edge", "Rx", agg="total", edges=["fb"]), *k.pop("probes", [])], "strain", 1000.0, h, ph, **k)


@test
def redrawn():
    """A flap that a flow bends a long way. Drawn bent like that, with the flow alone, it has to feel the same forces."""
    s, j = flap(); v, o = go(j); w, _ = go(flap(False)[1]); o["moved"], o["ends"] = ("fl", "ft", "fr"), (); z = outline(o, s, {1})
    f = job(z, [("f", mat("fluid", rho=1000.0, mu=.2)), ("s", mat())], [{k_: w_ for k_, w_ in b.items() if k_ != "id"} for b in j["bcs"] if b["kind"] != "fixed"], [p for p in j["probes"] if p["id"] in ("Fx", "Fy", "p")], "strain", 1000.0, 2.5, dict(flow=True)); d, _ = go(f)
    for k in ("Fx", "Fy", "p"): say({"Fx": "push along, N", "Fy": "push up, N", "p": "pressure at the inlet, Pa"}[k], v[k], d[k], 6e-3, abs(d["Fx"]) if k == "Fy" else 0)
    say("the support takes up the push, N", -v["R"], v["Fx"], 1e-4); print(f"       tip moves {v['ux'] * 1e3:.3f} mm; with the flow of the drawn shape {w['ux'] * 1e3:.3f} mm")


@test
def tube():
    """A soft round tube that a flow blows up, held at both ends' faces, drawn blown up and solved again."""
    R, t, L = 5.0, 1.0, 40.0; s = [("ax", [[0, 0], [0, L]], 0, 1), ("in", [[0, 0], [R, 0]], 1, 0), ("w", [[R, 0], [R, L]], 1, 2), ("ou", [[R, L], [0, L]], 1, 0), ("b", [[R, 0], [R + t, 0]], 2, 0), ("o", [[R + t, 0], [R + t, L]], 2, 0), ("c", [[R + t, L], [R, L]], 2, 0)]
    B = [dict(kind="inlet", edges=["in"], U=.05, profile="developed"), dict(kind="outlet", edges=["ou"], p=200.0)]; M = mat("fluid", rho=1000.0, mu=.5); Q = [P("p", "edge", "p", agg="avg", edges=["in"]), P("q", "edge", "flowrate", agg="total", edges=["ou"])]
    J = lambda on: job(s, [("f", M), ("s", mat(E=2e4, nu=.45))], [*B, dict(kind="roller", edges=["b", "c"])], [*Q, P("u", "point", "ux", x=R, y=L / 2)], "axi", 1.0, 1.0, flat(on, largeDeflection=True))
    v, o = go(J(True)); a, _ = go(J(False)); o["moved"], o["ends"] = ("w",), ("in", "ou", "b", "c"); z = [q for q in outline(o, s, {1}) if q[0] not in ("b", "o", "c")]; z = [(n, p, l, 0 if n == "w" else r, *h) for n, p, l, r, *h in z]; scale = v["q"]
    wide = max(q[0] for n, p, *_ in z if n == "in" for q in p) / R; d, _ = go(job(z, [("f", M)], [{**B[0], "U": .05 / wide ** 2}, B[1]], Q, "axi", 1.0, 1.0, dict(flow=True)))      # as much as goes into the drawn one
    say("flow through it, m^3/s", v["q"], d["q"], 2e-3); say("pressure at the inlet, Pa", v["p"], d["p"], 4e-3); print(f"       the wall moves out {v['u'] * 1e3:.3f} of {R} mm; pressure with the flow of the drawn shape {a['p']:.4g} Pa")


@test
def warm():
    """Heat that the flow carries past the bent flap, against the flap drawn bent."""
    k = dict(physics=dict(heat=True), fluid=dict(k=.6, cp=20.0, beta=0.0), solid=dict(k=5.0, rho=1000.0, cp=1000.0, alpha=0.0)); T = dict(kind="temperature", edges=["fb"], T=60.0); q = [P("q", "edge", "heat", agg="total", edges=["fb"]), P("T", "point", "T", x=30.0, y=12.0), P("a", "region", "T", agg="avg", regions=["s"])]
    s, j = flap(bcs=[T], probes=q, **{a: dict(b) for a, b in k.items()}); v, o = go(j); w, _ = go(flap(False, bcs=[T], probes=q, **{a: dict(b) for a, b in k.items()})[1]); o["moved"], o["ends"] = ("fl", "ft", "fr"), (); z = outline(o, s, {1}); b = o["meta"]["balance"]["heat"]
    f = {**j, "segs": job(z, [("f", mat())], [], [], "strain", 1000.0, 2.5, {})["segs"], "physics": dict(flow=True, heat=True), "bcs": [q_ for q_ in j["bcs"] if q_["kind"] != "fixed"], "probes": [q_ for q_ in j["probes"] if q_["id"] in ("q", "a")]}; d, _ = go(f)
    say("heat into the fluid, W", v["q"], d["q"], 6e-3); say("flap on average, degrees", v["a"], d["a"], 2e-3); say("what comes in goes out, W", sum(b["into"].values()) + b["generated"], b["carriedOut"], 3e-3); print(f"       with the flow of the drawn shape {w['q']:.4g} W")



@test
def heated():
    """Heat bends the flap as well, and changes with the flow: at the end every force has to be in balance with the last temperatures and the last flow."""
    for big in (True, False):
        v, o = go(flap(bcs=[dict(kind="temperature", edges=["fb"], T=60.0), dict(kind="heatflux", edges=["fr"], q=400.0)], physics=dict(heat=True, largeDeflection=big), fluid=dict(k=.6, cp=20.0, beta=0.0), solid=dict(k=.5, rho=1000.0, cp=1000.0, alpha=2e-3))[1]); r = o["run"]; q = np.abs(r.reaction); holds(f"nothing is left over ({'large' if big else 'small'} movements)", q[r.sfree].max() < 1e-9 * q[~r.sfree].max(), f"{q[r.sfree].max():.1e} N"); say("  the support takes up the push, N", -v["R"], v["Fx"], 1e-5)



@test
def pulled():
    """The flow pushes the flap over while a voltage between it and the wall above pulls it up. Drawn where it ends up, it has to feel the same flow and the same pull. In a long part and in a flat one."""
    for mode in ("strain", "stress"):
        q = [P("eF", "region", "eFy", agg="total", regions=["s"]), P("eX", "region", "eFx", agg="total", regions=["s"])]; es = dict(electrodes=[dict(id="flap", regions=["s"], U=0.0), dict(id="wall", edges=["wt"], U=40000.0)]); k = dict(physics=dict(static=True), fluid=dict(epsr=2.2), solid=dict(sigma=1e6), electrostatics=es)
        s, j = flap(probes=q, **{a: dict(b) for a, b in k.items()}); j["mode"] = mode; v, o = go(j); a = go({**j, "physics": {**j["physics"], "follow": False}})[0]; o["moved"], o["ends"] = ("fl", "ft", "fr"), (); z = outline(o, s, {1})
        d, _ = go({**j, "segs": job(z, [("f", mat())], [], [], mode, 1000.0, 2.5, {})["segs"], "physics": {**j["physics"], "follow": False}}); w = abs(d["Fx"]); print(f" {mode}: tip moves {v['ux'] * 1e3:.2f} mm along and {v['uy'] * 1e3:.2f} mm up; as drawn {a['ux'] * 1e3:.2f} and {a['uy'] * 1e3:.2f}")
        for n in ("Fx", "Fy", "p", "eF", "eX"): say({"Fx": "push along, N", "Fy": "push up, N", "p": "pressure at the inlet, Pa", "eF": "pull up, N", "eX": "pull along, N"}[n], v[n], d[n], .025 if n[0] == "e" else 8e-3, {"Fy": w, "eX": abs(d["eF"])}.get(n, 0))
        say("the support takes up both, N", -v["R"], v["Fx"] + v["eX"], 1e-4, w)


@test
def small():
    """Parts that hardly move: nothing is solved again, and the answer is that of the drawn shape."""
    v, o = go(flap(E=2e9)[1]); w, _ = go(flap(False, E=2e9)[1]); holds("a stiff flap is left alone", o["meta"]["follow"] == dict(flow="still"), str(o["meta"]["follow"])); say("  and moves the same, m", v["ux"], w["ux"], 1e-9)


@test
def both():
    """Pushed by the flow and pulled by a load, small movements."""
    a, _ = go(flap(E=1e6, physics=dict(largeDeflection=False))[1]); b, _ = go(flap(E=1e6, physics=dict(largeDeflection=False), bcs=[dict(kind="force", edges=["ft"], Fx=-a["Fx"] * .5, Fy=0)])[1]); holds("a force against the flow keeps it straighter", abs(b["ux"]) < .5 * abs(a["ux"]), f"{b['ux'] * 1e3:.3f} mm against {a['ux'] * 1e3:.3f} mm"); say("and the support takes both, N", -b["R"], b["Fx"] - a["Fx"] * .5, 1e-4)


@test
def shut():
    """What it says when nothing settles, and that a soft flap still gets there a little at a time."""
    v, o = go(flap(E=1e5)[1]); say("a very soft flap: the support takes up the push, N", -v["R"], v["Fx"], 1e-3); print(f"       tip moves {v['ux'] * 1e3:.2f} mm, {o['meta']['follow']['flow']['rounds']} rounds")
    for E in (1e4,):
        try: v, o = go(flap(E=E)[1]); print(f"       E = {E:g}: tip moves {v['ux'] * 1e3:.2f} mm, {o['meta']['follow']['flow']['rounds']} rounds"); say("  the support takes up the push, N", -v["R"], v["Fx"], 1e-3)
        except engine.EngineError as e: holds(f"E = {E:g}: it says so", e.code == "washed" if hasattr(e, "code") else True, e.msg)


@test
def shapes():
    """Frequencies of a part in a flow are worked out at the shape it has taken, without the flow answering to the vibration."""
    v, o = go(flap(solid=dict(rho=1000.0), modes=dict(freq=2))[1]); w, q = go(flap(False, solid=dict(rho=1000.0), modes=dict(freq=2))[1]); f = [k["value"] for k in o["meta"]["modes"]["frequencies"]]; g = [k["value"] for k in q["meta"]["modes"]["frequencies"]]; say("lowest frequency beside that with the flow as drawn, Hz", f[0], g[0], .05)


@test
def finer():
    """Refined where the error is largest, the answer stays the one of a fine mesh."""
    a, o = go(flap(h=5, mesh=dict(h=5, adapt=3))[1]); b, _ = go(flap(h=1.2)[1]); say("push along, N", a["Fx"], b["Fx"], .01); say("tip, m", a["ux"], b["ux"], .02)


if __name__ == "__main__":
    pick = sys.argv[1:] or list(TESTS)
    for k in pick: print(k); TESTS[k]()
    print(f"{bad} wrong" if bad else "all fine"); sys.exit(bool(bad))
