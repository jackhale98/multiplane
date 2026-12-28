# <img src="assets/icon.svg" width="44" align="center" alt=""> Multiplane

Sketch a 2D part, add physics, solve it in the browser. Static files only: no server code, works offline after the first solve.

Try it: https://jackhale98.github.io/multiplane/

## Run it

Serve this folder with any static web server and open `app.html` (the app) or `index.html` (the front page):

```bash
python3 -m http.server 8000
```

The solver for large systems of equations is our own C code, compiled to WebAssembly. The deploy workflow does that. In a fresh clone, do it once (needs `clang` and `lld`):

```bash
sh native/build.sh
```

Without it the app still works, with SuperLU, only slower.

Opening the file directly does not work, because browsers block workers and WebAssembly from `file://`. The first solve loads about 45 MB of solver files, which are then kept for offline use.

## Drawing with a pen

Once a pen such as the Apple Pencil touches the screen, it draws, and fingers only move and zoom the view. So the hand can rest on the screen while you draw. *Draw with fingers too*, under Draw, lets fingers draw again. If the pen has a button, holding it moves the view. If it has an eraser end, that takes away the edge it touches.

This was tested with simulated pens and palms in Chromium and WebKit, not yet on real tablets.

## The front page

Every picture on it is an answer from the solver, stored in `assets/front`. After a change to the solver, or to one of the examples it shows, work them out again (needs `pip install fonttools brotli shapely`; the breeze and the flag take a few minutes):

```bash
python3 front/letters.py
```

```bash
node front/jobs.mjs /tmp/front && python3 front/parts.py /tmp/front
```

After adding or changing an example, `node front/examples.mjs` redraws the list, and `node front/card.mjs` makes the picture for shared links. The logo comes from `python3 front/logo.py` (needs `shapely`), and `node front/logo.mjs` turns it into the icons.

## What is where

| Path | What it does |
| --- | --- |
| `index.html`, `js/front.js`, `front/` | The front page, its drawings, and the scripts that solve them |
| `app.html`, `js/main.js` | The app |
| `js/sketch.js` | Sketch, constraints (PlaneGCS), region finding |
| `js/bring.js`, `js/dxf.js`, `js/svg.js` | Bringing in a drawing: the dialog, and the two readers |
| `js/tidy.js`, `js/trace.js` | Cleaning a drawing up: curves into arcs, gaps, doubles, crossings, relations |
| `js/model.js`, `js/catalog.js` | Project format, materials, conditions, examples |
| `js/job.js` | Turns a project into a solver job; formulas and measurements |
| `js/checks.js` | Warnings and advice |
| `js/studies.js`, `js/pool.js`, `js/worker.js` | Sweeps, optimisation, mesh check; parallel solver workers |
| `js/view.js`, `js/field.js`, `js/plot.js`, `js/ui.js`, `js/phone.js`, `js/pen.js` | Drawing, result colours, charts, panels, Set up on small screens, and telling a pen from the hand that holds it |
| `py/engine.py` | The physics, written for NGSolve |
| `py/magnetics.py`, `py/swing.py` | Magnetic fields, the open space around the part, and alternating currents |
| `py/charges.py`, `js/statics.js`, `js/lines.js` | Electric fields of electrodes and charge, their panels, and their field lines |
| `py/moving.py`, `js/gaps.js` | Parts that move in the field that pulls on them, and the point where a gap snaps shut |
| `py/contact.py`, `js/contact.js` | Parts that press on each other, slide and come apart |
| `py/ties.py`, `js/ties.js`, `js/remote.js` | Reference points: how they are tied to a part, which ties can't work together, and their panels |
| `py/yielding.py`, `js/metal.js`, `js/yields.js` | Metal that yields: the rule it follows, the strength curve from a data sheet, and its panels |
| `py/life.py`, `js/lives.js`, `js/fatigue.js` | How often a part takes its load before it cracks: counting the swings, the strength curve of a material, and its panels |
| `py/march.py`, `js/time.js`, `js/clock.js` | Steps through time, how a load varies, and the time bar |
| `py/plates.py`, `js/sheet.js`, `js/tilt.js` | Plates that bend out of the page, and the tilted view of them |
| `py/modes.py`, `js/shapes.js` | Natural frequencies and buckling, and how they are named and drawn |
| `native/mf.c`, `js/linear.js`, `js/thread.js` | Multicore solver for the equations, and the browser side of it |
| `sw.js` | Offline use, and the page headers that allow several cores |
| `vendor/` | Unmodified engines. See `licences.html` |

## How far to trust it

Every result lists the kinds of problem in your model and how well each has been tested. *How accurate is this?* opens a page with the figures, what they were compared with, and where they are less sure. In short: the solver answers the problem you set up closely, most often within 1%, and the way a real part is simplified costs more than that. Nearly all tests compare with theory or with other programs, not with measurements.

Physics that work together are tested less than physics on their own. Published answers were met for warm air beside a wall that conducts heat and between two pipes (within 0.5%; an older set for the pipes is up to 3.5% off), for warm air that moves in a closed box and smooth flow that warms up in a pipe (both within 1.5%), and for a strip of two metals that bends with heat (1%). An aluminium plate that floats over two coils comes to rest at 11.07 mm, where 11.3 mm was measured, so within 2%. Turbulent flow in a heated pipe is within 8% of the usual handbook formula. Other pairs, such as a current that heats its own metal or pressure that stretches a pipe, were checked by hand calculation. Three or more at once were only checked for balance: the heat and the forces that go in come out again. In a well-known test with a soft flag behind a post, a steady stream bends the flag as far as published, within 0.5%, and the forces are as close. When that flag flutters, its swing comes out as published on a fine mesh, and within about 10% on a coarse one.

Never rely on this app alone where a failure could hurt someone.

## Bring in a drawing

Drop a DXF or SVG file on the page, or choose *Open file*. A preview shows the size, the closed areas and anything that needs attention before you take it over, as a new project or added to the drawing you have open.

- **Reads** lines, arcs, circles, ellipses, polylines, splines, filled shapes and blocks, from text and binary DXF. From SVG: every shape and path, with their transforms, in the units of the page.
- **Units, origin, layers**: taken from the file, and yours to change. Frozen layers and centre lines are left out unless you ask for them. So are texts, dimensions and hatching.
- **Cleans up**: closes tiny gaps, drops lines drawn twice, adds corners where lines meet or cross, and turns a circle made of many short lines back into a circle. Larger gaps are marked, with a button that closes them.
- **Keeps it editable**: level, upright, tangent and equal edges are recognised, so you can give the drawing sizes and parameters.

Ellipses, splines and other free curves are followed by arcs, within a 5,000th of the drawing's size unless you say otherwise. Such a curve counts as one edge and is held as drawn until you let it go. Outlines of more than about 150 edges stay held, because they are too large to resize as one. DWG, STEP and STL files need to be saved as DXF first.

Checked against ezdxf on 88 random DXF files, and against the browser's own shapes on 75 random SVG files.

## Flow

- **In the page**: inlets, outlets, moving walls, and warm fluid rising. Smooth flow only. The temperature you give at an inlet is that of the fluid on its way in. Next to a hot wall the edge itself can be a little warmer, because heat also spreads against the flow.
- **Through the page**: fluid runs along a channel you see in cross-section, such as coolant in a drilled plate. Give its speed, flow rate or pressure drop. Turbulent flow is covered too, and the app works out which kind it is.
- The two combine in one channel, for example when warm fluid also rises while it runs through.

Through the page, the answer is for flow that has settled. Nearer the entry a real channel transfers more heat and loses more pressure; the app says how far that reaches. Turbulence uses a mixing-length model for smooth walls. In round pipes at Reynolds numbers from 10,000 to 30,000 it comes within about 5% of handbook friction and heat transfer. In a square channel it comes out up to 10% low, because it leaves out the weak swirls in the corners. Below 4,000 it is rougher, and the app warns.

## Plates that bend out of the page

Choose the shape **Bending plate** for a cover, a panel or a circuit board. The drawing is the plate seen from the front, and it can bend towards you and away.

- **Loads**: pressure on a face, a force or a movement out of the page, a bending moment along an edge, gravity in any direction, and a front that is warmer than the back.
- **Supports**: fixed, resting (stays at its height but may tilt), a mirror line, or a soft backing under a whole region.
- **Regions** can have their own thickness, carry extra mass such as components, and lose heat through their faces.
- **Results** are shown at an angle or flat, with stress on the front and the back, bending moments, frequencies, buckling and change over time. All other physics except magnetics and electrostatics works on it too.

The plate model includes shear through the thickness, so it holds from thin sheets to parts about four times as wide as they are thick. Switch **Large movement** on once it bends by more than about half its thickness; the app says when. Regions of different thickness share the same middle plane, so a thicker one stands out equally on both faces. A stiffener on one side only is stiffer than that.

Movements, moments and frequencies come within 0.2% of the textbook answers tried. Against shell elements in CalculiX the movement differs by about 1%. For a plate that is warmer in front it is 5%, and there CalculiX's own answer still comes closer as its mesh gets finer.

## Natural frequencies and buckling

- **Beam**: the drawing is the cross-section of a beam that runs into the page. Give its length, how the ends are held, and a push, pull or bending moment. The app finds bending, twisting, both at once, and rippling of thin walls, draws them on the whole beam, and shows how the buckling load falls with length. It also lists the section's properties.
- **In the page**: the same for flat, long and round parts, for shapes that move in the page.

The buckling load is that of a perfect part. For a beam under a push the app also estimates what a real one takes, which is never quite straight and can yield. That uses curve c of Eurocode 3 and counts the first ripple of a wall as the limit. It is a guide, not a design check to a standard.

Beams are solved with a small set of section shapes that is checked against the full mesh. Against full 3D models in CalculiX, the frequencies tested come within 0.4% and the buckling loads within 1%. Two end effects are left out or fixed by choice:

- Held ends also stop a squeezed wall from getting wider. In short beams that brings rippling on 1 to 2% earlier.
- Whatever pushes on the free end of a cantilever is taken to keep the section's shape there. A bare end buckles earlier, by about 1% for the first shape of the thin channel tested, and by much more for some of its higher ones.

## Magnetics

For flat parts seen edge-on, long parts and round parts. Draw the iron, the magnets and the coils; the space around them is added for you and has no edge to choose.

- **Coils**: turns, current and how full the slot is. Mark one region as current out of the page and another as current into it. In round parts one region is the whole winding.
- **Magnets**: strength and direction, straight, at an angle, or outwards all round. The app warns when a magnet works close to the point where it would lose strength.
- **Iron**: follows a measured curve, so it saturates. You can paste your own curve, or give a fixed permeability.
- **Mirror lines**: solve half or a quarter of a symmetric layout.
- **Field from outside**: put the part in an even field.

Results are the field with its field lines, the pull and turning force on each separate part, inductance, flux linked, resistance and loss of a coil, and stored energy. Coil loss warms the part, a warm coil loses more, and a warm magnet pulls less. The pull goes into the stress, and into the CalculiX export.

Checked against closed-form answers for wires, rings, thick coils, magnets and iron in a field: fields, forces and inductances come within 0.3%, most of them within 0.1%. The loosest one is the pull on a round iron part that all but touches its coil, 1.1% off. Lifting magnets, one of them deep in saturation, and a pot magnet were also solved in GetDP, an independent program: flux and pull agree within 0.4%. Your own iron data and air gaps will matter more than that. A pull across a small gap changes a lot with a small change in the gap.

The electrical steel curve comes from the [SIWATT M330-50A data sheet](https://cms.sij.si/storage/336/SIWATT-M330-50A.pdf), the mild steel from [1010 steel measured at SLAC](https://www.slac.stanford.edu/pubs/slacpubs/5000/slac-pub-5168.pdf), and the neodymium grades from the [Arnold catalogue](https://www.arnoldmagnetics.com/wp-content/uploads/2017/10/Catalog-151021.pdf). The ferrite values are typical ones, not from a data sheet.

### Alternating currents

Choose *Alternating* under Magnetic field and give a frequency. Heat and forces are then averaged over each swing instead of following every one, so you can go straight to where a part settles, or follow it for hours.

- Currents and voltages are rms. Each coil can run ahead of the others, for three-phase currents, or stay on a steady current next to ones that alternate.
- Current crowds to the surface of solid bars and drives currents through metal nearby. Conductivity follows the temperature as parts warm up.
- Results add the power each coil draws, its power factor and impedance, the average force and the highest in a swing, and field lines at any moment of the swing.

Checked against closed-form answers for solid bars and bars in a field, and against runs that follow every swing: most agree within 0.3%, including magnets, steady coils, voltage-fed coils and laminated cores in saturation. A bar heating itself for two hours stays within 0.1% of the exact answer.

Solid steel that saturates needs more care: its currents come in bursts, and one smooth swing misses them. The heat would come out a tenth low in a thick bar and more than half too low in a thin tube. There, the solver follows a few real swings step by step and takes the heat and forces from those. That agrees with runs that follow every swing within 1% for thick bars and 2% for thin tubes. *Even wave* in Set up switches it off when speed matters more.

## Electrostatics

For anything that sits at a voltage or holds charge: cables, bushings, sensors, capacitors, micro switches. It works for the same shapes as magnetics, together with every other physics, and the space around the part is added for you.

- **Electrodes**: set the voltage of a piece of metal, or its charge. An edge can be an electrode too, for foil, printed tracks and screens too thin to draw. Metal you leave alone floats and takes the voltage the field gives it.
- **Charge**: inside an insulator or on its surface, in all or per volume and area.
- **Insulators**: permittivity, loss factor and breakdown strength come with each material.
- **Alternating voltages**: rms, each with its own phase, next to steady ones if you like. Insulators with a loss factor warm up.
- **Mirror lines** and a **field from outside** work as they do in magnetics.

Results are the field with its field lines and lines of equal voltage, the charge, capacitance and charging current of each electrode, the capacitance between them, stored energy, the force on each separate part, and how much of its breakdown strength each insulator uses. The pull goes into the stress and into the CalculiX export. At a sharp edge of metal the field has no finite value, and the app says so. Below 327 V air can't break down however small the gap, and that is allowed for.

Checked against closed-form answers for cables, parallel wires, spheres, insulators and metal in a field, floating metal and alternating voltages. Charge, capacitance and energy mostly come within 0.1%, the highest field at a surface and small forces within 1.5%. A bushing with sheds and a loose metal ring was also solved in GetDP, an independent program: charges and voltages agree within 0.4%, and the field beside a shed within 1%. A cable that carries a current and a voltage at once gives the exact temperature within 0.01%.

## Gaps that close

When a magnet or a voltage pulls a part closer, the gap shrinks and the pull grows. With Structure on, the pull follows the parts: the field is worked out again for the shape they have moved to, until pull and stiffness balance. This holds for coils, magnets, saturating steel and electrodes, steady or alternating, in long parts, flat parts and round ones.

- **How close it is**: how much of the gap has closed, and how much of the part's stiffness the pull takes away. At 100% the gap snaps shut.
- **Find where it snaps shut** looks for the voltage or current at which nothing holds the parts apart any more. If you go past it, the solver says so and names the limit. Use it as a measurement in sweeps and optimisation.
- **Over time**, loads that change slowly are followed from balance to balance. With mass on, a part swings in the field that pulls it, and can snap at a lower voltage than it would if the voltage rose slowly. The run ends where the gap closes.
- **Natural frequencies** drop as the pull grows, and that is included.

Checked against the same parts drawn in their moved place, which uses none of this: movements agree within 0.1%, and the voltage or current at the snap within 0.1%. That includes round plates, a saturating core, alternating current, and a pressure that helps to close the gap. Thin beams pulled by a voltage come within 0.8% of beam theory. A plate that is switched on at once snaps at 91.80% of the slow voltage, where a single mass on a spring gives 91.86%.

## Flow that bends a part

A stream pushes on the parts in it. Soft ones give way, and that changes the way the stream takes. With Structure on, a steady flow is solved again round the parts where they have moved to, with the heat it carries, until neither changes. Stiff parts hardly move, so for them nothing is solved twice. Switch it off with *The flow follows the parts* in Set up.

**Over time**, fluid and parts are solved as one at every step, on a mesh that moves with the parts. Switch their mass on, and a flag flutters in a stream, a rod rings in oil and slows down, or a loose part drifts along. Without mass, the solver first finds out whether the parts move enough to change the flow, and only then takes the longer way. A settled start is found even where the steady solver finds no way, such as a flag in a fast stream: flow and parts then calm down in long, blunt time steps first. If parts all but shut off the flow, or fold the mesh between them, the run ends there and says when. Try the *Fluttering flag* example.

- An inlet keeps the amount of fluid that comes in, also when the parts beside it move.
- If the parts give way without end, the solver says up to which share of the push it found a shape.
- It works for long parts, flat parts and round ones, with small and large movements, and together with magnets and voltages.

Checked against a published flag behind a post (movement and forces within 0.3%), a formula for a thin channel on a soft layer (0.04%), and the same parts drawn in their moved place (forces 0.1%, pressure 0.1%, heat 0.02%).

Over time it was checked against two published flags that flutter (FSI2 and FSI3 by Turek and Hron, 2006). On a fine mesh the swing of the tip comes out as published: 34.4 mm either way, at 5.45 swings a second where 5.3 is given. In the app it swings 5% less far on the normal mesh and 12% less on the coarse one. A piston on a column of fluid and a rod that rings in oil were compared with exact answers (frequency within 0.2%, damping within 1%), a thin film squeezed out between two plates with its formula (2%), and runs that settle with the steady answer (0.03%). Closed vessels keep their fluid within 0.01%.

Not covered: contact and metal that yields. There the flow stays that of the shape as drawn, and the app says so when the parts move enough to matter. *Frequencies* are those of the parts alone, without the fluid round them.

## Parts that touch

Put a **Contact** on the edges where parts can meet: a pin in a hole, a press fit, a cam on a follower, a hook that snaps in. The app lists the places in your drawing where parts are close, or you pick the edges yourself. Regions that share an edge are glued together until you do.

- **Fit**: as drawn, with some play, or pressed together with an overlap you type. No need to draw either.
- **Friction**: parts stick until they rub as hard as friction allows, and then slide. One spot can stick while the next slides.
- **Any shape, any movement**: flat on flat, round in round, a corner on a face. Parts can start apart, slide past each other and let go again. Movements are followed at true size.
- **With other physics**: heat that makes parts grow, the pressure of a flow, magnetic and electric pull, and loads that change slowly over time.

Results are the pressure drawn along the edge, the forces passed on, how much of it touches, sticks and slides, and the gap that is left. The mesh gets finer by itself where parts touch along a short stretch, and the app says when it is still too coarse for the highest pressure.

Checked against textbook answers: cylinders and a ball pressed on a flat (highest pressure within 1.5%), press fits (0.3%), partial slipping, a beam that meets a stop. To see that it works in general, and not only for shapes we thought of, it was also tried on problems made at random:

- 280 loose discs, pins, wedges, stacks, rings, punches and odd-shaped lumps, from a tenth of a millimetre to a metre. Every answer has to balance its loads, keep the parts out of each other, and rub no harder than friction allows.
- 25 more solved in CalculiX as well, node by node: movements agree within 0.6%, stresses within 5% of the peak and mostly within 1%.
- 48 snap hooks pushed past a ledge, compared with beam theory and with the same run in twice as many moments. 44 agree. Three with perfectly sharp corners stop with a message, because corner on corner has no single answer; rounding one corner a little helps. One did not finish within the time limit of the test.

It does not cover natural frequencies, buckling, parts that swing with their own mass, bending plates or beams. Each part needs a support, or contact and friction that hold it. A gap that closes doesn't let more heat or current through, and with contact the pull of a magnet or a voltage keeps to the shape as drawn.

## Reference points

A reference point stands for something you don't draw: a motor on a bracket, a pin, a long arm, a weight. It can sit anywhere, on the part or in open space. In **Set up**, select an edge, a corner or a point and choose **Reference point**, then drag it to where it belongs or type its place. Then give it what it needs:

- **Loads**: a force and a turning moment, also ones that change over time.
- **Supports**: hold it, move it by a set amount, or put it on a spring, for each direction and for turning.
- **Mass**: its weight pulls with gravity, and it slows down frequencies and movement over time.

There are two ways to tie it to the part:

- **Spread** shares the load over the edge. The edge can still bend, stretch and grow with warmth. This is the usual choice.
- **Stiff** makes everything it is tied to move as one rigid piece, as if welded to a thick block.

Some ties can't work together, or leave the solver without an answer. The app then stops before solving, marks the spot, says why, and offers a way out where there is one:

- two stiff ties that share an edge, or only a corner;
- a stiff tie on something that a support already holds, unless the point is held the same way, as on a mirror line;
- a tie on an edge that is part of a contact;
- two points, or a point and a support, that hold the same edge twice;
- a point that isn't tied to anything, or a spread tie to a single point that would have to pass on a turn.

Points can't be tied to other points, so they never form a loop. Several spread ties on one edge are fine: their loads add up.

They work with large movements, contact, metal that yields, fatigue, frequencies and buckling, change over time, gaps that close, and with stress from heat and flow. In round parts a point sits on the axis and takes loads along it. Plates that bend out of the page and beams don't have them. The CalculiX export includes them.

Checked against textbook answers: beams held, turned and pushed by points, an arm bent into three quarters of a circle, a mass on an arm, a column with its weight above its end, a pendulum that swings far, a weight dropped on a spring. They come within 0.6%. Ten set-ups with both kinds of tie were solved in CalculiX as well, node by node: movements agree within 0.02% and the highest stress within 0.2%. A stiff tie with large movements could not be compared there, because CalculiX doesn't finish; that case is covered by the exact answers.

## Metal that yields

Switch on *Metal can yield* in Set up when a part is loaded past its yield strength. It then stretches for good, hardens as it does, and passes the load on to its neighbours. Choose what the load does:

- **It is put on.** The part at full load, and how it got there.
- **It is put on, then taken off.** What stays: the bend, and the stress locked in.
- **It rises until the part gives way.** The most it can carry, and how it folds.

Each solid says what it does past its yield strength: keep the same strength, harden along a line, harden up to the tensile strength on its data sheet, or follow a tensile test you paste. A material can also be marked as one that cracks, and then stays elastic. The library has typical values; use the ones of your batch where it matters. For loads that go back and forth, set how much of the hardening moves along with the load, so that metal pulled one way yields sooner the other way.

It works together with contact, heat, flow, the pull of magnets and voltage, and loads that change over time, with or without the mass of the part. Strength can fall with temperature. The results are a play bar for the load, the load at which it starts to yield and gives way, the stretch that stays, the stress locked in and the work soaked up.

Checked against answers worked out by hand: a bar in a pull test, a thin plate pulled two ways at once, a strip bent and let go, thick tubes, notched strips, frames that fold, a bar pulled back and forth, a held bar heated and cooled, a bar under a ram, and a mass bouncing on a bar that yields. Bars, tubes, springback and heat come within 0.5%, and the loads at which notched strips and frames give way within 1 to 5% of the simple theory for them. A ball pressed into 6061-T6 aluminium gives a Brinell hardness of 97 to 98; data sheets say 95.

Twenty-four parts of random shape, load and metal were compared with CalculiX, point by point, half of them let go again. The movement differs by at most 0.3% of its largest value in long and round parts, by 0.5% in thin plates of metal that hardens, and by 1.4% in thin plates of metal that keeps its strength. CalculiX treats a thin plate as a solid slab, which is a little too stiff in the narrow bands where such metal yields; plates pulled two ways at once match the sum by hand exactly. The stress locked in after letting go differs by up to 4% of its peak. For random parts that touch and yield, CalculiX finds an answer for about one pair in three; in those the movement differs by at most 0.5% on average, and by 2% at the worst point.

It covers thin plates, long parts and round parts, with metal that yields the same way in every direction. It doesn't cover cracks, wear, creep, or strength that depends on speed; for loads that come and go see [Fatigue life](#fatigue-life). Bending plates and beams stay elastic, and natural frequencies and buckling are for metal that springs back. To find the load where a slender part buckles and yields together, switch on *Large movement* and raise the load until it gives way.

## Fatigue life

A part can carry a load once and still crack after enough repeats. Switch on *Loads come and go* in Set up to find how much load it takes that way.

- **The load** goes on and off, swings back and forth, moves between two levels, or follows a record you paste. Choose which loads, warmth or spin come and go; the rest stays on. With *Change over time* on, one run is one round.
- **The material** is estimated from its tensile strength, or taken from points of a test, strain-life constants, or the class of a weld. The finish of the surface counts too.
- **The result** starts with the share of the load that 99 of 100 parts (or 50, 90 or 99.9) take as often as you ask. Then comes how long most parts last at the load as it is, as a range, how much load the part takes 10,000 times, 100,000 times and so on, where the first crack starts, and a map of the life.

How it works: the stress is followed through one round at every point of the mesh, or through several where friction or yielding metal still settles. The swings are counted by the rainflow method. Each one gets its harm from the strength curve, with the steady part of the stress after Walker, local yielding after Neuber, less harm at small notches after the FKM guideline, and small swings below the limit after Haibach. The harm adds up (Miner). Brittle metals and welds are judged on the plane where the pull swings most. For welds, draw the toe and the root with a radius of 1 mm and use class 225 for steel or 71 for aluminium.

Checked against the example in ASTM E1049, sums by hand, and 419 lives that NACA measured on strips of aluminium and steel with holes and notches. Lives scatter far more than loads. With a curve from tests on plain strips of the same metal, the life of the average part was within three times of the measured one for 9 in 10 strips with a hole. With the curve estimated from tensile strength alone, that was so for about half of them, and 97 in 100 were within ten times. In steel, wide notches come out about half as long as measured, and small sharp ones mostly last 5 to 10 times longer.

The range and the 99 of 100 come from those strips too, so they hold the scatter of the metal and the error of the method together. The strength came out within 26% for 95 in 100 strips when their own curve was used, and within 35% when it was estimated. That is the range the app shows, and at least 99 in 100 strips lasted as long as 99 of 100 should. For welds the scatter is that of the standard, and no weld tests were compared.

Two parts cut from the same bar can differ by a factor of three in life. Use the result to compare designs and find the weak spot, and test a real part before anything depends on it. The life ends when a crack about a millimetre long has formed. It doesn't cover rust or salt water, metal that is hot enough to creep, stress left from making the part unless metal yields in the model, hardened skins, wear where parts rub, or how a crack goes on to grow. Plastics, rubber, glass and ceramics are left out, and so are beams. The hum of an alternating current counts as a steady push.

## Change over time

Choose *Over time* in Set up, say how long to follow it, and choose how each load changes: it ramps, is on for a while, goes on and off, swings back and forth, or follows a table you paste. A formula can also use `t`, the time in seconds; the solver finds the instants where it bends or leaps.

- **Heat**: how fast a part warms up and cools down, with heat capacity, moving fluid and radiation.
- **Flow**: starting, stopping and swirling flow in the page, also round [parts that it moves](#flow-that-bends-a-part).
- **Stress**: follows the temperature, the flow and the magnetic pull at every moment. Switch mass on and the part also swings and rings, with damping you choose.
- **Electrostatics**: voltages and charge that change. The field follows at once, and the pull goes into the movement. See [Gaps that close](#gaps-that-close).
- **Electric and magnetic**: currents that a changing field drives through solid metal, the push and heat they make, and coils fed with a voltage.

Each physics starts from rest or from its settled state. The result is a time bar you can play or drag, a chart of every measurement, and one figure for the whole run, such as the highest value and when it came. The solver chooses its own time steps and lands on every switch. The mesh check also repeats the run with shorter steps.

Checked against textbook answers: warming and cooling, a plate whose face jumps in temperature, thermal shock, a bar loaded all at once, fluid starting to move, and the crowding of current in solid bars. Most come within 0.1%. A bar shaken hard at its root is up to 3% off at single moments. The induced heat in a saturating iron bar was compared with GetDP, an independent program, and differs by 2%. Swirls behind a cylinder (a published benchmark) come at the right rate within 0.4%. The sideways force they make is within 5% on the normal mesh, 1% on the fine one, and about 20% low on the coarse one. Behind a square post it is 11% low on the normal mesh and a quarter to a third low on the coarse one, compared with a much finer mesh. The mesh is kept fine all round anything that stands in a stream, because that is where swirls get their strength.

Each swing of a load takes its own steps, so a run is limited to 400 swings. For longer runs, average over the swings with *Alternating*. Followed swing by swing, solid metal keeps the conductivity of its starting temperature.

## Speed

- Equations are solved on up to eight cores. Browsers allow that only on an isolated page, so the first visit reloads once.
- Studies, sweeps and mesh checks run several solves side by side on a computer. A phone runs one at a time, with a limit on mesh size, because its browser closes pages that use much memory.
- Coupled and flow problems are first solved on a coarse mesh. The real mesh starts from that answer and needs only a few steps.

## Tests

| Command | What it checks |
| --- | --- |
| `node test/sketch.test.mjs` | Constraints, regions, splitting, fillets, shapes that touch |
| `node test/import.mjs` | DXF and SVG files with known shapes, cleaning them up, and the dialog with mouse and touch. Add `dxf`, `clean`, `svg` or `app` to run only that |
| `python3 test/validate.py` | Published and closed-form answers, native NGSolve |
| `node test/browser-bench.mjs` | The same answers inside Chromium |
| `node test/accuracy.mjs` | The accuracy page: every kind of model finds its figures, they match this file, and nothing is cut off on any screen |
| `node test/points.mjs` | Placing points, loads and supports on points and corners, and that every arrow points the way the solver pushes |
| `python3 test/systems.py` | Thirty-six systems unlike the examples: several solids, several fluids, separate bodies, parts that touch, metal that yields, flow through the page. Known answers, and heat and force balances |
| `python3 test/shapes.py` | Frequencies and buckling: textbook answers, and CalculiX on the same mesh and as 3D beams (needs `ccx`). Add `known`, `flat` or `beams` to run one part |
| `python3 test/bending.py` | Plates: textbook answers, and CalculiX with shells and with a 3D model (needs `ccx`). Add part of a group's name to run only that |
| `python3 test/magnets.py` | Magnetics: textbook answers, mirror lines, heat and stress from a coil, and the same magnet in GetDP (needs `getdp`). Add part of a group's name to run only that |
| `python3 test/overtime.py` | Change over time: textbook answers, runs that must settle to the steady answer, and induced currents in GetDP (needs `getdp`). The swirl test takes two minutes. Add part of a test's name to run only that |
| `python3 test/swings.py` | Alternating currents: closed-form answers, and runs that follow every swing. Add part of a test's name to run only that |
| `python3 test/statics.py` | Electrostatics: textbook answers, a current and a voltage at once, and a bushing in GetDP (needs `getdp`). Add part of a test's name to run only that |
| `python3 test/gaps.py` | Gaps that close: the same parts drawn in their moved place, beam theory, and a mass on a spring. Add part of a test's name to run only that |
| `python3 test/contact.py` | Parts that touch: textbook answers, the same problem set up in other forms, snap hooks made at random. Add part of a test's name to run only that |
| `python3 test/lumps.py 0 60` | Random parts that touch. Give the first and last number, and `kinds`, `lumps` or `rounded` to run only those |
| `python3 test/yielding.py` | Metal that yields: pull tests, bending and springback, limit loads, cycles, heat, contact, swinging, hardness. Add part of a test's name to run only that |
| `python3 test/remote.py` | Reference points: textbook answers, large movements, frequencies and buckling, over time, with contact, yielding and fatigue, and CalculiX node by node (needs `ccx`). Add `hand`, `turned`, `swings`, `messages`, `mixed`, `fatigue` or `other` to run only that |
| `node test/remote.mjs` | Reference points in the app: ties that can't work together, and the way from a click to a result with mouse and touch. Add `rules`, `mouse` or `touch` to run only that |
| `node test/metal.mjs` | Strength curves from data sheets, formulas in time, and yielding in the app with mouse and touch. Add `curves`, `time` or `app` to run only that |
| `python3 test/life.py` | Fatigue: counting swings, lives worked out by hand, and 419 lives measured on strips with holes and notches. Add `rain`, `hand`, `holes`, `notches` or `ways` to run only that |
| `node test/front.mjs` | The front page with mouse and touch, on other screens and without a graphics card, its links into the app, and use without a connection. Add `mouse`, `touch`, `plain`, `links` or `offline` to run only that |
| `node test/streams.mjs` | The same in the app: the switch, the picture, the results and the warnings |
| `node test/wait.mjs` | What shows while a solve runs, on other screens and for people who prefer less movement |
| `xvfb-run -a node test/webkit.mjs` | The site in WebKit, the engine inside Safari: the front page, opening examples from it, cut-off text (needs `webkit2gtk-driver` and `xvfb`). Add `all` or names of examples to open and solve those, or `pen` for the palm |
| `node test/pen.mjs` | Drawing with a pen while the hand rests on the screen: palms before, during and after a stroke, on the drawing and on the panel, fingers that move the view, both ends of the pen. Add `draw`, `rest` or `plain` to run only that |
| `node test/phone.mjs` | Set up on phones and tablets by touch: the list and its pages, every example at five sizes, the keyboard, held sideways. Add `walk`, `320`, `390`, `768` or `844` to run only that |
| `node test/fatigue.mjs` | Strength curves from what a material gives, every example that bears a load with fatigue switched on (needs `PY`), and the app with mouse and touch. Add `rules`, `parts` or `app` to run only that |
| `python3 test/review.py` | What an independent review of the solver found wrong, kept as tests: cooling parts with mass, totals at edges that meet, joints, turning pressure, heat from shear, the CalculiX file (needs `ccx`). Add names to run only those |
| `python3 test/streams.py` | A steady flow that goes round the parts where they have moved to: a formula, and the same parts drawn in their moved place. Add names to run only those |
| `python3 test/swim.py` | Fluid and parts solved as one over time: exact answers, runs that must settle to the steady one, and a published flag that flutters. Takes about ten minutes; add names to run only those |
| `python3 test/published.py` | Kinds of physics that act on each other, against published answers and a measurement. Add names to run only those |
| `node test/review.mjs` | The same for the app: when the mesh check may say it passed, impossible inputs, and the warnings that were missing |
| `python3 test/compare_ccx.py` | The same model in CalculiX, node by node, one of them pulled by a magnet (needs `ccx`). Add `touch` for random parts that touch, `yield` for random parts that yield and are let go, `dent` for both at once |

The app and almost all of its tests were written by an AI. A second AI of the same kind, which hadn't worked on the solver, then checked what is built on top of NGSolve with references of its own. It found 16 problems; each is now fixed or gets a warning in the app, and `test/review.py` and `test/review.mjs` keep it that way. No engineer has reviewed the app yet.

The Python tests need `pip install ngsolve scipy`. They use SuperLU unless `MF` points to a native build of the compiled solver; `test/fast.py` says how. The browser tests also need Playwright, found through `NODE_PATH`, and `browser-bench.mjs`, `review.mjs` and `fatigue.mjs` need `PY` set to the Python that has NGSolve.

## Limits

- Over time: flow through the page is settled from the start and doesn't change; the part around it warms and cools. Beams, frequencies and buckling have no time in them.
- Magnetics: no iron loss from laminations, steel doesn't lose its magnetism when very hot (above about 770 °C for plain steel), and no currents from moving through the field. Iron keeps no magnetism of its own, and magnets are taken as linear. A flat part is treated as a slice of a long one, so the field that spreads at its two faces is left out. Current from the electric physics makes no magnetic field; use a coil.
- Electrostatics: metal is a perfect conductor and insulators don't leak, so charge doesn't creep through or along them over time. Sparks and corona are not modelled.
- Gaps that close: with this the run ends where parts meet. Use a contact to go on from there, but then the pull keeps to the shape as drawn. It also keeps to the shape as drawn when currents build up in solid metal over time, when a coil is fed with a voltage over time, and when solid steel is followed through its real swings. The app says so if the parts then move a good part of the gap. A moving part doesn't induce currents or voltage by moving.
- Incompressible flow, and smooth (laminar) when it runs in the page. No rough walls, boiling or free surfaces.
- Flow through the page is settled flow, and isn't available for round parts. In a turbulent channel, rising warm fluid is left out.
- Plates are flat to begin with: no curved shells, folds or one-sided ribs. Magnetics and electrostatics don't work on them.
- Frequencies and buckling: round parts that go oval are not covered. A beam has the same section and bending moment all along, no twisting load, and doesn't bend under its own weight. Fluid pressure is not passed to it.
- Metal: see [Metal that yields](#metal-that-yields) and [Fatigue life](#fatigue-life) for what they leave out. No wear, and cracks aren't followed once they are there.
- Contact: see [Parts that touch](#parts-that-touch) for what it leaves out.
- A flow goes round the parts where they have moved to, steady or over time. With contact and with metal that yields, it stays that of the shape as drawn. The app says so when the parts move enough to matter.
- CalculiX is export only. It models a thin plate as a 3D slab, so where a part is about as thick as it is wide, an exported plate comes out a few percent stiffer and its peaks differ. The gap shrinks with thinner plates and finer meshes.
- Alternating currents and voltages push with the average force of a swing, and stress, movement and the safety factor belong to that average. At the top of each swing the force can be twice as high. The app says so.
- The flow in the page gives the pressure that comes from movement. The weight of a fluid at rest is left out; the app offers to add it as a pressure on the walls.
- Half a model on a symmetry line only shows shapes that are symmetric, so it can miss the lowest frequency or buckling load.
- Where a joint between two materials comes out at the surface, the stress has no true value either. The app marks that place.
- Stresses at sharp inside corners, and right at a point that is pushed or held, have no true value. The app marks them. Round the corner, use a short edge instead of the point, or measure a little way off.

## Licence

Multiplane's own code is under the [MIT License](LICENSE). Everything in `vendor/`, the typeface in `assets/` and a few icons keep their own licences, listed in [`licences.html`](licences.html).
