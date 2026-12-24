# Multiplane

Sketch a 2D part, add physics, solve it in the browser. Static files only: no server code, no build step, works offline after the first solve.

Try it: https://jackhale98.github.io/multiplane/

## Run it

Serve this folder with any static web server and open `index.html`:

```bash
python3 -m http.server 8000
```

Opening the file directly does not work, because browsers block workers and WebAssembly from `file://`. The first solve loads about 45 MB of solver files, which are then kept for offline use.

## What is where

| Path | What it does |
| --- | --- |
| `js/sketch.js` | Sketch, constraints (PlaneGCS), region finding |
| `js/model.js`, `js/catalog.js` | Project format, materials, conditions, examples |
| `js/job.js` | Turns a project into a solver job; formulas and measurements |
| `js/checks.js` | Warnings and advice |
| `js/studies.js`, `js/pool.js`, `js/worker.js` | Sweeps, optimisation, mesh check; parallel solver workers |
| `js/view.js`, `js/field.js`, `js/plot.js`, `js/ui.js` | Drawing, result colours, charts, panels |
| `py/engine.py` | The physics, written for NGSolve |
| `vendor/` | Unmodified engines. See `licences.html` |

## Tests

| Command | What it checks |
| --- | --- |
| `node test/sketch.test.mjs` | Constraints, regions, splitting, fillets |
| `python3 test/validate.py` | Published and closed-form answers, native NGSolve |
| `node test/browser-bench.mjs` | The same answers inside Chromium |
| `python3 test/systems.py` | Thirteen systems unlike the examples: several solids, several fluids, separate bodies. Known answers, and heat and force balances |
| `python3 test/compare_ccx.py` | The same model in CalculiX, node by node (needs `ccx`) |

The Python tests need `pip install ngsolve`. The browser test also needs Playwright, found through `NODE_PATH`, and `PY` set to the Python that has NGSolve.

## Limits

- Steady state only. No time stepping.
- Laminar, incompressible flow. No turbulence, compressible flow or free surfaces.
- Elastic materials. No plasticity, contact or fatigue.
- Flow and heat push on the structure, but the moving structure does not change the flow.
- CalculiX is export only. It models a thin plate as a 3D slab, so an exported plate can show peaks a few percent different from the ones here. The gap shrinks with thinner plates and finer meshes.
- Stresses at sharp inside corners have no true value. The app marks them; round the corner or measure away from it.

## Licence

Multiplane's own code is under the [MIT License](LICENSE). Everything in `vendor/`, the typeface in `assets/` and a few icons keep their own licences, listed in [`licences.html`](licences.html).
