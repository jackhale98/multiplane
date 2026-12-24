import sys, os; sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "py"), os.path.dirname(__file__)]
import engine, cases, fast
from concurrent.futures import ProcessPoolExecutor
def one(n):
    try: return n, cases.run_check(n, lambda j: {k: v for k, v in engine.solve(j).items() if k != "run"}), None
    except Exception as e:
        import traceback; return n, None, traceback.format_exc()[-900:]
if __name__ == "__main__":
    names = [n for n in cases.CHECKS if not sys.argv[1:] or any(a.lower() in n.lower() for a in sys.argv[1:])]; bad = 0
    with ProcessPoolExecutor(3) as ex:
        for n, r, e in ex.map(one, names):
            if e: print("CRASH", n, "\n", e); bad += 1; continue
            rows, m, err = r; print(f"{n}   [{m.get('dofs',0)+m.get('dofsS',0)} unknowns, {m['seconds']}s, residual {max(m.get('residual',0),m.get('residualS',0)):.0e}]")
            for lab, val, ref, pct, ok in rows: print(f"   {'pass' if ok else 'FAIL'}  {lab:24s} {val:12.6g}  reference {ref:12.6g}  {pct:+.2f}%"); bad += not ok
            if err: print("   probe errors", err); bad += 1
    print("problems:", bad); sys.exit(bad > 0)
