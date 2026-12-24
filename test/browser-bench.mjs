// Runs the published benchmarks inside Chromium workers, i.e. exactly what users run.
import { createRequire } from 'module'; import { execFileSync } from 'child_process'; import { serve } from './serve.mjs';
const { chromium } = createRequire('/')('playwright'); const py = process.env.PY || 'python3';
const jobs = JSON.parse(execFileSync(py, ['-c', 'import sys,json;sys.path.insert(0,"test");import cases;print(json.dumps({k:v[0]() for k,v in cases.CHECKS.items()}))'], { cwd: new URL('..', import.meta.url).pathname }));
const s = await serve(), b = await chromium.launch(), pg = await b.newPage(); pg.on('pageerror', e => console.log('page error', e.message)); pg.on('console', m => m.type() === 'error' && console.log('console', m.text()));
await pg.goto(`http://127.0.0.1:${s.address().port}/test/blank.html`);
const out = await pg.evaluate(async jobs => {
  const q = Object.entries(jobs), res = {}, t0 = performance.now(); let boot;
  await Promise.all([0, 1, 2].map(() => new Promise((ok, no) => {
    const w = new Worker('/js/worker.js', { type: 'module' }); let cur;
    const next = () => { cur = q.shift(); if (!cur) { w.terminate(); return ok(); } w.postMessage({ id: 1, job: cur[1] }); };
    w.onerror = e => no(new Error(e.message)); w.onmessage = ({ data: d }) => { if (d.type === 'ready') { boot ??= performance.now() - t0; next(); } if (d.type === 'dead') no(new Error(d.text)); if (d.type === 'done') { res[cur[0]] = d.meta; next(); } };
  }))); return { boot, res };
}, jobs);
await b.close(); s.close(); console.log(`three solvers ready after ${(out.boot / 1000).toFixed(1)} s`);
const r = execFileSync(py, ['-c', `
import sys,json;sys.path.insert(0,"test");import cases
R=json.load(sys.stdin);bad=0
for n in cases.CHECKS:
    m=R[n]
    if "error" in m: print("CRASH",n,m["error"],m.get("trace","")[-600:]);bad+=1;continue
    rows,_,err=cases.run_check(n,lambda j:{"meta":m});print(f"{n}  [{m.get('dofs',0)+m.get('dofsS',0)} unknowns, {m['seconds']} s]")
    for l,v,ref,p,ok in rows: print(f"   {'pass' if ok else 'FAIL'}  {l:24s}{v:12.6g}  reference {ref:12.6g}  {p:+.2f}%");bad+=not ok
print("problems:",bad)`], { cwd: new URL('..', import.meta.url).pathname, input: JSON.stringify(out.res) }).toString(); console.log(r); process.exit(/problems: 0/.test(r) ? 0 : 1);
