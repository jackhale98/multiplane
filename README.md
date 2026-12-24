# Multiplane

Sketch a 2D part, add physics, solve it in the browser. Static files only: no server code, works offline after the first solve.

Try it: https://jackhale98.github.io/multiplane/

## Run it

Serve this folder with any static web server and open `index.html`:

```bash
python3 -m http.server 8000
```

The solver for large systems of equations is our own C code, compiled to WebAssembly. The deploy workflow does that. In a fresh clone, do it once (needs `clang` and `lld`):

```bash
sh native/build.sh
```

Without it the app still works, with SuperLU, only slower.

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
| `py/modes.py`, `js/shapes.js` | Natural frequencies and buckling, and how they are named and drawn |
| `native/mf.c`, `js/linear.js`, `js/thread.js` | Multicore solver for the equations, and the browser side of it |
| `sw.js` | Offline use, and the page headers that allow several cores |
| `vendor/` | Unmodified engines. See `licences.html` |

## Flow

- **In the page**: inlets, outlets, moving walls, and warm fluid rising. Smooth flow only.
- **Through the page**: fluid runs along a channel you see in cross-section, such as coolant in a drilled plate. Give its speed, flow rate or pressure drop. Turbulent flow is covered too, and the app works out which kind it is.
- The two combine in one channel, for example when warm fluid also rises while it runs through.

Through the page, the answer is for flow that has settled. Nearer the entry a real channel transfers more heat and loses more pressure; the app says how far that reaches. Turbulence uses a mixing-length model for smooth walls. In round pipes at Reynolds numbers from 10,000 to 30,000 it comes within about 5% of handbook friction and heat transfer. In a square channel it comes out up to 10% low, because it leaves out the weak swirls in the corners. Below 4,000 it is rougher, and the app warns.

## Natural frequencies and buckling

- **Beam**: the drawing is the cross-section of a beam that runs into the page. Give its length, how the ends are held, and a push, pull or bending moment. The app finds bending, twisting, both at once, and rippling of thin walls, draws them on the whole beam, and shows how the buckling load falls with length. It also lists the section's properties.
- **In the page**: the same for flat, long and round parts, for shapes that move in the page.

The buckling load is that of a perfect part. For a beam under a push the app also estimates what a real one takes, which is never quite straight and can yield. That uses curve c of Eurocode 3 and counts the first ripple of a wall as the limit. It is a guide, not a design check to a standard.

Beams are solved with a small set of section shapes that is checked against the full mesh. Against full 3D models in CalculiX, the frequencies tested come within 0.4% and the buckling loads within 1%. Two end effects are left out or fixed by choice:

- Held ends also stop a squeezed wall from getting wider. In short beams that brings rippling on 1 to 2% earlier.
- Whatever pushes on the free end of a cantilever is taken to keep the section's shape there. A bare end buckles earlier, by about 1% for the first shape of the thin channel tested, and by much more for some of its higher ones.

## Speed

- Equations are solved on up to eight cores. Browsers allow that only on an isolated page, so the first visit reloads once.
- Studies, sweeps and mesh checks run several solves side by side on a computer. A phone runs one at a time, with a limit on mesh size, because its browser closes pages that use much memory.
- Coupled and flow problems are first solved on a coarse mesh. The real mesh starts from that answer and needs only a few steps.

## Tests

| Command | What it checks |
| --- | --- |
| `node test/sketch.test.mjs` | Constraints, regions, splitting, fillets |
| `python3 test/validate.py` | Published and closed-form answers, native NGSolve |
| `node test/browser-bench.mjs` | The same answers inside Chromium |
| `node test/points.mjs` | Placing points, loads and supports on points and corners, and that every arrow points the way the solver pushes |
| `python3 test/systems.py` | Twenty-three systems unlike the examples: several solids, several fluids, separate bodies, flow through the page. Known answers, and heat and force balances |
| `python3 test/shapes.py` | Frequencies and buckling: textbook answers, and CalculiX on the same mesh and as 3D beams (needs `ccx`). Add `known`, `flat` or `beams` to run one part |
| `python3 test/compare_ccx.py` | The same model in CalculiX, node by node (needs `ccx`) |

The Python tests need `pip install ngsolve scipy`. They use SuperLU unless `MF` points to a native build of the compiled solver; `test/fast.py` says how. The two browser tests also need Playwright, found through `NODE_PATH`, and `browser-bench.mjs` needs `PY` set to the Python that has NGSolve.

## Limits

- Steady state only. No time stepping.
- Incompressible flow, and smooth (laminar) when it runs in the page. No rough walls, boiling or free surfaces.
- Flow through the page is settled flow, and isn't available for round parts. In a turbulent channel, rising warm fluid is left out.
- Frequencies and buckling: flat parts that bend out of the page and round parts that go oval are not covered. A beam has the same section and bending moment all along, no twisting load, and doesn't bend under its own weight. Fluid pressure is not passed to it.
- Elastic materials. No plasticity, contact or fatigue.
- Flow and heat push on the structure, but the moving structure does not change the flow.
- CalculiX is export only. It models a thin plate as a 3D slab, so an exported plate can show peaks a few percent different from the ones here. The gap shrinks with thinner plates and finer meshes.
- Stresses at sharp inside corners, and right at a point that is pushed or held, have no true value. The app marks them. Round the corner, use a short edge instead of the point, or measure a little way off.

## Licence

Multiplane's own code is under the [MIT License](LICENSE). Everything in `vendor/`, the typeface in `assets/` and a few icons keep their own licences, listed in [`licences.html`](licences.html).
