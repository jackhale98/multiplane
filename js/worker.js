// One solver instance. Python only sets problems up; meshing, assembly and factorisation are compiled C/C++.
import { loadPyodide } from '../vendor/py/pyodide.mjs';
import { linear } from './linear.js';
const say = (m, t) => postMessage(m, t || []);
const base = new URL('../vendor/py/', import.meta.url).href;
let lin = null, slow = null, size = () => 0;      // slow: fetch SciPy, which only the fallback solver needs
const ready = (async () => {
  const own = linear().catch(() => null);
  const py = await loadPyodide({ indexURL: base, packageBaseUrl: base, stdout() {}, stderr() {} });
  say({ type: 'boot', text: 'Loading the solver' });
  const failed = [];
  const quiet = { messageCallback() {}, errorCallback: m => failed.push(m) }; slow = () => py.loadPackage(['scipy'], quiet); size = () => Math.round((py._module.HEAP8.length + (lin?.size() || 0)) / 1048576);
  await py.loadPackage(await own ? ['ngsolve'] : ['scipy', 'ngsolve'], quiet);
  await Promise.all(['engine', 'modes', 'magnetics', 'march', 'plates', 'swing', 'charges', 'moving', 'contact', 'yielding', 'rim', 'life', 'ties', 'swim'].map(async n => py.FS.writeFile(`/home/pyodide/${n}.py`, await (await fetch(new URL(`../py/${n}.py`, import.meta.url))).text())));
  py.runPython(`
import json, math, engine, traceback
def _clean(v):   # JSON has no NaN or infinity
    if isinstance(v, dict): return {k: _clean(q) for k, q in v.items()}
    if isinstance(v, (list, tuple)): return [_clean(q) for q in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v
def _go(text, log):
    try:
        o = engine.solve(json.loads(text), log)
        return json.dumps(_clean(o["meta"])), o["arrays"]
    except engine.EngineError as e:
        return json.dumps({"error": e.msg, "code": e.code, "where": e.where}), {}
    except Exception as e:
        if "out of memory" in str(e).lower() or isinstance(e, MemoryError):
            return json.dumps({"error": "This model is too large for the browser's memory. Use a coarser mesh.", "code": "memory", "where": {}}), {}
        return json.dumps({"error": "The solver stopped unexpectedly: " + (str(e).strip().splitlines() or [type(e).__name__])[-1][:300], "code": "internal", "where": {}, "trace": traceback.format_exc()[-1500:]}), {}
`);
  lin = await own; if (lin) { const e = py.pyimport('engine'); e.FAST = lin; e.destroy(); }
  say({ type: 'ready', shared: !!lin?.shared });
  return py.globals.get('_go');
})();
ready.catch(e => say({ type: 'dead', text: String(e.message || e) }));
onmessage = async ({ data }) => {
  try {
    const go = await ready, cores = await lin?.threads(data.cores || 1) || 1, run = () => { const o = go(JSON.stringify(data.job), t => say({ type: 'log', id: data.id, text: String(t) })); return [o, { ...JSON.parse(o.get(0)), cores }]; };
    let [out, meta] = run(); if (meta.code === 'scipy') { try { await slow(); out.destroy(); [out, meta] = run(); } catch { /* offline */ } if (meta.code === 'scipy') meta = { ...meta, error: 'The equations have no unique solution. Something is not held or not connected.', code: 'singular' }; }
    const arrays = {}, xfer = [], d = out.get(1);
    for (const k of d.keys()) { const a = d.get(k), b = a.getBuffer(); arrays[k] = b.data.slice(); xfer.push(arrays[k].buffer); b.release(); a.destroy(); }
    d.destroy(); out.destroy(); say({ type: 'done', id: data.id, meta: { ...meta, memory: size() }, arrays }, xfer);
  } catch (e) { say({ type: 'done', id: data.id, meta: { error: 'The solver ran out of memory or crashed. It will restart.', code: 'crash', where: {}, trace: String(e) }, arrays: {}, fatal: true }); }
};
