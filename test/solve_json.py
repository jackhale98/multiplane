"""Solves jobs that come in as lines of JSON and answers with the readings. For test/review.mjs."""
import sys, os, json, math, traceback; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "py"), H]
import numpy as np, engine, fast
def clean(v):
    if isinstance(v, dict): return {k: clean(q) for k, q in v.items()}
    if isinstance(v, (list, tuple)): return [clean(q) for q in v]
    if isinstance(v, (np.floating, np.integer)): v = float(v)
    return None if isinstance(v, float) and not math.isfinite(v) else v
for line in sys.stdin:
    if not line.strip(): continue
    try: out = clean(engine.solve(json.loads(line))["meta"])
    except engine.EngineError as e: out = dict(error=e.msg, code=e.code, where=e.where)
    except Exception as e: out = dict(error="CRASH " + str(e)[:300], code="internal", where={}, trace=traceback.format_exc()[-800:])
    print("@@" + json.dumps(out, default=str), flush=True)
