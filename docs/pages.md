# The pages

All pages share the bar at the top right: **Run** computes, **Vary** changes one input over a range and draws the result, **Code** gives the last result as Python and MATLAB scripts, and as a script for NASA's GMAT when it is a flight; its last tab has every result of the page in one Python script, **Theory** has the equations and sources, **Checks** compares with published numbers, **Inputs** hides the left panel. The left panel starts with a short background: what the object of the page is and how it is computed. `⌘K` (Ctrl+K) finds a page, a body or an input. `⌘J` (Ctrl+J) opens a Python console on the running application. Less common inputs are under **More options**.

## Start

Choose a body and Halo opens the page that fits it: Interplanetary for planets, asteroids and comets, Moon tours for the moons of the giant planets. The five exercises open the page they need, with hints, the answer and the code for it:

1. An orbit that follows the Sun (Sun-synchronous orbits)
2. When can we leave for Mars? (launch windows)
3. The Gateway orbit (near-rectilinear halo orbits)
4. From L1 to L2 for free (heteroclinic connections)
5. Down to Ganymede by flybys (resonance hopping)

## Solar System atlas

94 bodies in 3D with their size, orbit, structure and discoveries. Planets and moons have maps from spacecraft images, 19 asteroids and comets have measured shape models; the others are drawn as illustrations and say so. **Design a mission to this body** starts the path to a transfer and a rocket; the button below it lists the missions that went there. **Where it is now** shows the planets, the Moon and the chosen asteroid or comet at any date between 1852 and 2147, still or moving, with the distances from the Sun and from the Earth.

## Missions

Missions from Pioneer 10 to Artemis II, in groups by destination, with the trajectory and the spacecraft side by side. 46 trajectories come from JPL Horizons, NAIF and ESA ephemerides, among them that of the asteroid Apophis in 2029. The closest approaches are computed from them. The flybys of the giant planets also have a view of their own, about the planet. Hiten has no published ephemeris: Halo computes its first flyby of the Moon from the published perigee, inclination, time and distance, and says so. Next to the model stands a table with the size, power, propulsion and instruments, with the sources. Two entries show a cubesat alone. The part of a path after the last tracking is marked as predicted, or as planned. Of the 43 spacecraft models, 25 are from NASA 3D Resources and 18 are simplified drawings by Halo. ESA has detailed models of ten of its spacecraft: **Get ESA's detailed model** downloads one from ESA, since ESA does not allow others to pass them on. The bar at the top names the source of the trajectory and of the model. The search field takes a spacecraft, an agency or a body. The first button opens the page that designs a similar trajectory.

## Your own trajectory

A trajectory that another program computed, or your own code. Open the file with the button, with **File → Open Trajectory…**, or drop it on the window. The page opens with an example written by NASA's GMAT.

- **Files.** CCSDS OEM (version 1, 2 or 3, as text), reports of GMAT, and tables with commas, semicolons, tabs or spaces.
- **In any frame.** J2000 and ECLIPJ2000 at the Earth, the Moon or the Sun, and the synodic frames of the page Frames and rotations. **Change of frame** under Theory writes out the conversion of the state chosen with the slider, and **Save in this frame…** writes all states as CSV, or as OEM in axes that do not turn.
- **Which model it follows.** Each state is flown to a later one with two bodies, the circular three-body problem, and the DE440 ephemeris. What the model leaves unexplained is given as a part of the bending of the path. It is near 0 for the right model, and near 1 when the frame, the units or the times are not what was chosen.
- **Where it burns.** The moments at which the velocity changes, with the size and the direction of the change. In the example, GMAT fired 12, −10 and −5 m/s; Halo finds these numbers in the file.
- **How far the models drift from it** when each flies the first state alone.
- **Refine in another model.** The nearest trajectory of Hill's problem, the circular, elliptic or bicircular problem, a four-body problem with elliptic and inclined orbits, or the DE440 ephemeris. Velocity changes keep their dates, and their sizes are computed again. The refined trajectory is drawn next to the file and can be saved. The equations and the numbers of the correction are under Theory. Hill's problem is offered only near the smaller of the two bodies, where it holds.

A table needs a column for the time and one for each of x, y, z, and can have the velocities. Without them they are the slopes of a curve through the points.

| | What Halo understands | Example of a header |
| --- | --- | --- |
| Time | A date (`2028-03-01T12:00:00`, `01 Mar 2028 12:00:00`, `2028-061T12:00`), a Julian date (TDB), a modified Julian date, seconds past J2000 as in SPICE, or seconds, hours, days or units of the three-body problem from a date you give | `date`, `jd`, `mjd`, `et`, `t [s]`, `days`, `t [TU]` |
| Position | km, m, au, or the distance of the two bodies | `x [km]`, `x_m`, `x [au]`, `x [LU]` |
| Velocity | km/s, m/s, au/day, or units of the three-body problem, whichever belongs to the unit of length | `vx [km/s]`, `xdot` |

Without a header the columns are time, x, y, z, vx, vy, vz. Halo proposes the frame, the units and the time scale from the header and from the size of the numbers; they can be changed on the left under **How the file is written**, and the comparison is repeated. A setting that does not fit the others is grey. To look at the trajectory in another frame, use **Show** instead. Lines that start with `#` or `%` are comments. For a table that counts time from zero, **Time zero** is the date of that moment.

## Orbit basics

An orbit about a planet, the Moon or the Sun from its elements, or from a TLE. Ground track, with the Earth turned by precession, nutation and sidereal time, drift from J₂ with a comparison against numerical propagation, eclipses and β angle, manoeuvres from one orbit to another, constants of the motion, and the cycles of the Moon. Rotation matrices have a page of their own, Frames and rotations.

## Interplanetary

Transfers from the Earth to planets, asteroids, comets and the Moon. A global search over launch dates, flight times and deep-space manoeuvres with patched conics, with planetary flybys in the order given. **Find the flybys** finds that order: a search over every encounter on a grid of dates (Landau, Campagnola and Pellegrini, 2022), with resonant returns to the same planet, whose best routes are searched again with free dates. It finds the route of Galileo, with its flybys within twelve days of those flown. The planets that may be used, their number and the longest flight are under More options. The search is repeated from different starts, and the title of the table says how many of them ended at the best solution: a good sign when they agree, and no proof. **Search longer**, next to it, looks for a cheaper one. Launch windows, porkchop plot, Δv budget, return trips, low thrust, and refinement with the DE440 ephemeris. **Choose a rocket for it** hands the launch energy to Rockets. In **Flybys**, the lesson on gravity assists derives the turn, the change of speed and the B-plane in 3D, for flybys that were flown (Voyager 2, Galileo, Solar Orbiter and others) or for an aim point of your own.

## Moon tours

Tours about Jupiter, Saturn, Uranus and Neptune: Tisserand and Tisserand–Poincaré graphs, resonance hopping, cranking, non-resonant transfers, v∞ leveraging and endgame, ballistic transfers on the manifolds of two three-body problems, and refinement on satellite ephemerides.

## Periodic orbits

Families in 14 three-body systems by differential correction and pseudo-arclength continuation: Lyapunov, halo, vertical, axial, distant retrograde and others. The tabs show one orbit in 3D, from above and moving, its family, its stability with the bifurcations, and orbits side by side (**Compare**). **More families** has 20 less common ones in the Earth–Moon system, among them butterfly, dragonfly, crown, cage, knot and quasi-periodic orbits. **Tori** finds the quasi-periodic orbits around the selected orbit by one of three methods and derives it: GMOS, a curve that one revolution turns into itself (Gómez and Mondelo; Olikara and Scheeres); GMOS for a given frequency and from a chosen point of the torus (Henry and Scheeres); or the partial differential equation of the whole surface (Schilder, Osinga and Vogt; Baresi, Olikara and Scheeres). When more than one has run on the same torus, Theory compares them. Four linked views follow one trajectory on the torus: configuration, phase space with axes to choose, the two angles on an ideal torus, and a Poincaré section. **Ephemeris** corrects the selected orbit for a real date and shows it in 3D among the real bodies. **Forbidden region in 3D** adds the surface that a spacecraft with the energy of the orbit cannot cross, cut open at the plane of the two bodies.

**Station-keeping** estimates what it costs to stay on the selected orbit. 100 flights with random errors in the navigation and in the burns are simulated for a year, or for ten revolutions if they take longer. Each burn is the smallest one that brings the spacecraft back through the xz plane at a right angle some revolutions later. The tab gives the mean and the 95 % value in m/s per year, the cost for other distances ahead, and, under Theory, the first burn with its numbers. The model is the circular three-body problem: sunlight pressure and the eccentric orbits of the bodies are not in it.

## Poincaré map

Orbits with the same Jacobi constant, in the plane of the two bodies, each drawn as the points where it passes a section: the closest points to the larger body, or the line through the two bodies. Ordered orbits draw closed curves and chaotic ones fill areas. Halo tells them apart from the growth of the state transition matrix. A click on the map flies the orbit that starts there. Its crossings are coloured from yellow to violet in the order in which they happen, on the map and on the path, so each point of the map can be found on the trajectory.

For a resonance, such as 3:1, the page finds the symmetric resonant orbits at this Jacobi constant, stable and unstable, and draws the manifolds of the unstable one on the map. **Fill the part on the screen** starts new orbits inside the visible part, for smaller islands.

```python
from halo import poincare as P
from halo.models import CR3BP
m = CR3BP.system("earth-moon")
pm = P.compute(m, 3.15, "periapsis")                 # points pm.u, pm.v of each orbit; pm.regular: ordered or not
for o in P.resonant_orbits(m, 3.15, 3, 1):
    print(o.stable, o.orbit.period, o.nu)
```

## Manifolds & connections

Manifolds of two orbits, their Poincaré section, and the connections between them: heteroclinic, homoclinic, at different energies with a manoeuvre, and between two systems. An energy scan shows where connections appear and vanish.


## Reaching an orbit

From a circular parking orbit to a halo, Lyapunov or distant retrograde orbit of the Earth–Moon system, to the near-rectilinear orbit planned for the Gateway, or to a halo or Lyapunov orbit about L1 or L2 of the Sun and the Earth. The orbit selected in Periodic orbits can be the target too. The routes are straight, along the stable manifold, or with a burn near the Moon.

The transfers are found backwards from the orbit. **Cost and time** shows the best ones for each flight time: every transfer in the table is cheaper than all the faster ones. **Path** and **3D** draw the selected one in the rotating frame and in axes that do not turn, and **Theory** derives its burns with its numbers. They are local minima in the circular three-body problem, without a date.

## Cyclers

Resonant (p:q) and (k₁, k₂) cyclers, their lowest passes, their stability in the plane and out of it, and their families. Five examples from the classes studied by Ross and Roberts-Tsoukkas are linearly stable in the plane. Check vertical stability separately. The animation can show stable and unstable manifolds of an unstable cycler. **Real ephemeris** corrects the selected orbit among the real bodies by multiple shooting, for ten start dates in one turn of the two bodies, and says for which of them a continuous path without manoeuvres exists. It works in the 14 systems of the page and shows the result in 3D, in axes that turn with the bodies or in fixed ones. The positions of the moons outside the Earth and Jupiter systems come from JPL Horizons the first time and are kept. It covers a few periods, between the years 1850 and 2149, and does not show that the motion is stable for longer.

## Model fidelity

One initial state propagated with two bodies, the circular and elliptic three-body problems, the bicircular four-body problem, and the DE440 ephemeris with and without J₂ and sunlight pressure. **Sweep** changes the date or a parameter.

## Rockets

Payload of 15 rockets and variants in use against launch energy, from published figures with their sources, and their fairings. The spacecraft mass follows from the dry mass, the onboard Δv and the specific impulse. **Mission card** puts the trajectory, the budget and the rocket on one page.

The tab **Launch to orbit** has the next launch times into a chosen plane from ten sites, computed from the direction of the site in inertial axes, with the azimuth. Its drawing of the climb is an illustration with assumed stage times, not a simulation of the rocket.

## Frames and rotations

A direction cosine matrix built from its turns, one at a time. Every step is written out in symbols and then with the numbers of the page: the turned axes, the dot products, the product element by element, the derivative of the matrix for axes that turn, and the way back. The cases are inertial to orbit axes, equator to ecliptic, inertial to Earth-fixed, Earth-fixed to local axes, the synodic frames below, and any sequence of Euler angles. The angles and the vector are inputs. **Angles from a matrix** goes the other way, and gives the angles, the axis and the quaternion.

Synodic frames turn with two bodies. For circular orbits there are **Inertial → Earth–Moon** and **Earth–Moon → Sun–Earth**. **Synodic frames, on a date** takes the positions, velocities and accelerations of the bodies from the ephemeris (JPL DE440) and converts a state between ECLIPJ2000 and J2000 at the Earth or the Sun and the Earth–Moon, Sun–Earth, Sun–Mars and Sun–Jupiter synodic frames, in any combination and in both directions. The unit of length is the distance of the two bodies at that moment, so both stand still. In Python this is `halo.synodic`:

```python
from halo import spice, synodic
et = spice.utc2et("2028-03-01")
state = [1.12, 0.03, -0.05, 0.01, 0.17, 0.02]                 # Earth–Moon synodic: LU, LU/TU
print(synodic.convert(state, et, "EM", "SE"))                 # Sun–Earth synodic
print(synodic.convert(state, et, "EM", "ECLIPJ2000/EARTH"))   # km, km/s
```

A matrix here turns the axes, not the vector: $\mathbf r_{\text{new}} = C\thinspace\mathbf r_{\text{old}}$, as in SPICE.

## Differential correction

A periodic orbit closed by Newton's method from the guess on the left. Every iteration shows the state, the residual, the Jacobian from the state transition matrix and the step, and the picture shows the arc closing. **Continuation** walks from that orbit to its family; **Multiple shooting** cuts a worse guess into arcs, closes the gaps between them and compares the result with a single arc; **The mathematics** has the derivation with the numbers of the last iteration. **Open in Periodic orbits** takes the orbit along, and **Code** repeats the iterations in Python or MATLAB.

## Building a manifold

The stable or unstable manifold of a periodic orbit in seven steps: the orbit, the monodromy matrix, its eigenvalues and eigenvectors, the direction carried along the orbit, the small step off it, the paths, and the section they cross. Each step has its picture, its plot and its equations, first in symbols and then with the numbers of the orbit chosen on the left. **Play** goes through them. **Look for connections** takes the orbit to Manifolds & connections.

## Numerical integrators

The same orbit computed by nine integrators with the same amount of work: Euler's method, Runge–Kutta 4 and DOP853, and the symplectic ones, from symplectic Euler and leapfrog to Yoshida, Kahan and Li, and Wisdom and Holman. The plots compare the error of the energy, the error of the position and the cost of an accuracy, for two bodies, an asteroid in resonance with Jupiter, a distant retrograde orbit and a halo orbit. The text derives the steps and shows one in numbers.

## Optimising a manoeuvre

One burn raises an orbit to a given semi-major axis, and the question is when to make it, and in which direction, so that it costs least. The first orbit, the target and the fixed direction are those of ESA's GODOT tutorial on burn epoch and Δv. Drag the spacecraft along its orbit, or click in the picture of the cost, to choose a first guess; then follow steepest descent, Newton's method or a population search, one step at a time. With the fixed direction the cost has two valleys, and a search that follows the slope ends in the nearer one. With a free direction the best burn is along the velocity at the closest point, which the text derives.

## Reproduce a paper

Five worked examples from the literature

1. Koon, Lo, Marsden and Ross (2000), heteroclinic connections
2. Ross and Roberts-Tsoukkas (2025), stable Earth–Moon cyclers
3. Campagnola and Russell (2010), the endgame problem
4. Zimovan-Spreen, Howell and Davis (2020), near-rectilinear halo orbits
5. Broucke (1968), periodic orbits with Earth–Moon masses

Each has the question, the background, the equations with the numbers they have in the paper, the symbols, the steps, a figure, and a discussion of the method. Selected examples also include numerical comparisons. **Compute it again** runs it, **Open it in …** sets up the same case on the page that computes it, and **Code** gives the scripts.
