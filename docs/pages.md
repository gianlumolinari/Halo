# The pages

All pages share the bar at the top right: **Run** computes, **Vary** changes one input over a range and draws the result, **Code** gives the last result as Python and MATLAB scripts, and as a script for NASA's GMAT when it is a flight; its last tab has every result of the page in one Python script, **Theory** has the equations and sources, **Checks** compares with published numbers, **Inputs** hides the left panel. The left panel starts with a short background on the object of the page and the method of computation. `⌘K` (Ctrl+K) finds a page, a body or an input. `⌘J` (Ctrl+J) opens a Python console on the running application. Less common inputs are under **More options**.

## Start

Choose a body and Halo opens the page that fits it: Interplanetary for planets, asteroids and comets, Moon tours for the moons of the giant planets. The five exercises open the page they need, with hints, the answer and the code for it:

1. An orbit that follows the Sun (Sun-synchronous orbits)
2. When can we leave for Mars? (launch windows)
3. The Gateway orbit (near-rectilinear halo orbits)
4. From L1 to L2 without a manoeuvre (heteroclinic connections)
5. Down to Ganymede by flybys (resonance hopping)

## Solar System atlas

94 bodies in 3D with their size, orbit, structure and discoveries. Planets and moons have maps from spacecraft images, 19 asteroids and comets have measured shape models; the others are drawn as illustrations and say so. **Design a mission to this body** starts the path to a transfer and a rocket; the button below it lists the missions that went there. **Current position** shows the planets, the Moon and the chosen asteroid or comet at any date between 1852 and 2147, still or moving, with the distances from the Sun and from the Earth.

## Missions

Missions from Pioneer 10 to Artemis II, in groups by destination, with the trajectory and the spacecraft side by side. 46 trajectories come from JPL Horizons, NAIF and ESA ephemerides, among them that of the asteroid Apophis in 2029. The closest approaches are computed from them. The flybys of the giant planets also have a view of their own, about the planet. Hiten has no published ephemeris: Halo computes its first flyby of the Moon from the published perigee, inclination, time and distance, and says so. Next to the model stands a table with the size, power, propulsion and instruments, with the sources. Two entries show a cubesat alone. The part of a path after the last tracking is marked as predicted, or as planned. The spacecraft models are from NASA 3D Resources, and simplified drawings by Halo where NASA has none. ESA has detailed models of ten of its spacecraft: **Get ESA's detailed model** downloads one from ESA, since ESA does not allow others to pass them on. The bar at the top names the source of the trajectory and of the model. The search field takes a spacecraft, an agency or a body. The first button opens the page that designs a similar trajectory.

## Your own trajectory

A trajectory that another program computed, or your own code. Open the file with the button, with **File → Open Trajectory…**, or drop it on the window. The page opens with an example written by NASA's GMAT.

- **Files.** CCSDS OEM (version 1, 2 or 3, as text), reports of GMAT, and tables with commas, semicolons, tabs or spaces.
- **In any frame.** J2000 and ECLIPJ2000 at the Earth, the Moon or the Sun, and the synodic frames of the page Frames and rotations. **Change of frame** under Theory writes out the conversion of the state chosen with the slider, and **Save in this frame…** writes all states as CSV, or as OEM in axes that do not turn.
- **Which model it follows.** Each state is propagated to a later one in the two-body problem, the circular restricted three-body problem and the DE440 ephemeris model. The residual is given relative to the deflection of the trajectory by gravity. It is close to 0 for the correct model, and close to 1 if the frame, the units or the time scale differ from the selected ones.
- **Manoeuvres.** The epochs at which the velocity is discontinuous, with the magnitude and the direction of the change. The example file contains manoeuvres of 12, −10 and −5 m/s computed by GMAT; Halo recovers these values from the file.
- **Divergence of the models**, with the first state propagated in each of them.
- **Refine in another model.** A neighbouring trajectory in Hill's problem, the circular or elliptic restricted three-body problem, the bicircular problem, a restricted four-body problem with elliptic and inclined orbits, or the DE440 ephemeris model. The epochs of the manoeuvres are retained, and their Δv is computed again. The refined trajectory is drawn next to the file and can be saved. The equations and the numbers of the correction are under Theory. Hill's problem is offered only in the vicinity of the smaller primary, where the approximation is valid.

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

Transfers from the Earth to planets, asteroids, comets and the Moon. A global search over launch dates, flight times and deep-space manoeuvres with patched conics, with planetary flybys in the order given. **Find the flybys** finds that order: a search over every encounter on a grid of dates (Landau, Campagnola and Pellegrini, 2022), with resonant returns to the same planet, whose best routes are searched again with free dates. It finds the route of Galileo, with its flybys within twelve days of those flown. The planets that may be used, their number and the longest flight are under More options. The search is repeated from different starts, and the title of the table gives the number of searches that ended at the best solution. Agreement does not prove global optimality. **Search longer**, next to it, continues the search. Launch windows, porkchop plot, Δv budget, return trips, low thrust, and refinement with the DE440 ephemeris. **Choose a rocket for it** hands the launch energy to Rockets. In **Flybys**, the lesson on gravity assists derives the turn angle, the change of the heliocentric speed and the B-plane in 3D, for flybys of past missions (Voyager 2, Galileo, Solar Orbiter and others) or for a selected aim point.

## Moon tours

Tours about Jupiter, Saturn, Uranus and Neptune: Tisserand and Tisserand–Poincaré graphs, resonance hopping, cranking, non-resonant transfers, v∞ leveraging and endgame, ballistic transfers on the manifolds of two three-body problems, and refinement on satellite ephemerides.

## Periodic orbits

Families in 14 three-body systems by differential correction and pseudo-arclength continuation. **Orbits about** selects a libration point or the smaller primary, and **Family** lists the families about it: planar Lyapunov, halo and vertical orbits at L1, L2 and L3, distant retrograde orbits at the smaller primary, and in the Earth–Moon system also the stored families, such as the axial, butterfly, short-period, long-period and prograde ones. Theory gives the origin of the selected family, its equations and the sources. The tabs show one orbit in 3D, from above and moving, its family, its stability with the bifurcations, and orbits side by side (**Compare**). **More families** shows the stored families of the Earth–Moon system orbit by orbit, together with quasi-halo and Lissajous orbits. **Quasi-periodic orbits** computes the invariant torus about the selected orbit by one of three methods and derives it: GMOS, an invariant curve of the stroboscopic map (Gómez and Mondelo; Olikara and Scheeres); GMOS for a given frequency and from a chosen point of the torus (Henry and Scheeres); or the partial differential equation of the whole surface (Schilder, Osinga and Vogt; Baresi, Olikara and Scheeres). When more than one has run on the same torus, Theory compares them. Four linked views follow one trajectory on the torus: configuration, phase space with axes to choose, the two angles on an ideal torus, and a Poincaré section. **Ephemeris** corrects the selected orbit in the ephemeris model for an initial epoch and shows the result in 3D. **Forbidden region in 3D** adds the zero-velocity surface at the Jacobi constant of the orbit, cut open at the orbital plane of the primaries.

**Station-keeping** estimates the annual Δv required to remain close to the selected orbit. A Monte Carlo simulation propagates 100 trajectories with random navigation and execution errors for a year, or for ten revolutions if they take longer. Each manoeuvre is the one of minimum Δv that restores a perpendicular crossing of the xz plane some revolutions later. The tab gives the mean and the 95 % value in m/s per year, the Δv for other target crossings, and, under Theory, the first manoeuvre with its numerical values. The model is the circular restricted three-body problem; solar radiation pressure and the eccentricity of the primaries' orbits are not included.

## Poincaré map

Planar orbits with the same Jacobi constant, each represented by its intersections with a surface of section: the periapses with respect to the larger primary, or the line through the primaries. Quasi-periodic orbits appear as closed curves, and chaotic orbits fill areas. They are distinguished by the growth of the state transition matrix. A click on the map propagates the orbit with this initial condition. Its intersections are coloured from yellow to violet in chronological order, on the map and on the trajectory.

For a resonance, such as 3:1, the page finds the symmetric resonant orbits at this Jacobi constant, stable and unstable, and draws the manifolds of the unstable one on the map. **Refine the visible region** starts new orbits inside the visible part, for smaller islands.

```python
from halo import poincare as P
from halo.models import CR3BP
m = CR3BP.system("earth-moon")
pm = P.compute(m, 3.15, "periapsis")                 # points pm.u, pm.v of each orbit; pm.regular: regular or chaotic
for o in P.resonant_orbits(m, 3.15, 3, 1):
    print(o.stable, o.orbit.period, o.nu)
```

## Manifolds & connections

Manifolds of two orbits, their Poincaré section, and the connections between them: heteroclinic, homoclinic, at different energies with a manoeuvre, and between two systems. An energy scan shows where connections appear and vanish.


## Reaching an orbit

From a circular parking orbit to a halo, Lyapunov or distant retrograde orbit of the Earth–Moon system, to the near-rectilinear orbit planned for the Gateway, or to a halo or Lyapunov orbit about L1 or L2 of the Sun and the Earth. The orbit selected in Periodic orbits can be the target too. The transfers are direct, along the stable manifold, or include a manoeuvre near the Moon.

The transfers are propagated backwards in time from the target orbit. **Δv and time of flight** shows the total Δv as a function of the time of flight: every transfer in the table requires less Δv than all faster ones. **Trajectory** and **3D** show the selected transfer in the rotating and in the inertial frame, and **Theory** derives its manoeuvres with their numerical values. The transfers are local minima in the circular restricted three-body problem, which does not depend on the epoch.

## Cyclers

Resonant (p:q) and (k₁, k₂) cyclers, their minimum altitudes, their in-plane and out-of-plane stability, and their families. Five examples from the classes studied by Ross and Roberts-Tsoukkas are linearly stable in the plane. Check vertical stability separately. The animation can show stable and unstable manifolds of an unstable cycler. **Ephemeris model** corrects the selected orbit in the ephemeris model by multiple shooting, for ten initial epochs within one revolution of the primaries, and lists the epochs for which a continuous ballistic trajectory is found. It is available for the 14 systems of the page and shows the result in 3D, in the rotating or in the inertial frame. The ephemerides of the moons outside the Earth and Jupiter systems are obtained from JPL Horizons at the first use and are stored. The solution covers a few periods, between the years 1850 and 2149, and does not imply stability over longer times.

## Model fidelity

One initial state propagated in the two-body problem, the circular and elliptic restricted three-body problems, the bicircular four-body problem, and the DE440 ephemeris model with and without J₂ and solar radiation pressure. The trajectory can also be corrected in each model by multiple shooting; if this fails in an ephemeris model, a homotopy in the masses of the perturbing bodies is used. **Sweep** varies the initial epoch or a parameter.

## Rockets

Payload of rockets and variants in use as a function of the launch energy, from published figures with their sources, and their fairings. The spacecraft mass follows from the dry mass, the onboard Δv and the specific impulse. **Mission card** puts the trajectory, the budget and the rocket on one page.

The tab **Launch to orbit** has the next launch times into a chosen plane from ten sites, computed from the direction of the site in inertial axes, with the azimuth. Its drawing of the climb is an illustration with assumed stage times, not a simulation of the rocket.

## Frames and rotations

A direction cosine matrix composed of elementary rotations. Every step is written out in symbols and with the numerical values of the page: the rotated axes, the dot products, the matrix product element by element, the time derivative of the matrix for rotating frames, and the inverse transformation. The cases are inertial to orbit axes, equator to ecliptic, inertial to Earth-fixed, Earth-fixed to local axes, the synodic frames below, and any sequence of Euler angles. The angles and the vector are inputs. **Angles from a matrix** solves the inverse problem and gives the angles, the axis and the quaternion.

Synodic frames rotate with two bodies. For circular orbits there are **Inertial → Earth–Moon** and **Earth–Moon → Sun–Earth**. **Synodic frames, on a date** takes the positions, velocities and accelerations of the bodies from the ephemeris (JPL DE440) and converts a state between ECLIPJ2000 and J2000 at the Earth or the Sun and the Earth–Moon, Sun–Earth, Sun–Mars and Sun–Jupiter synodic frames, in any combination and in both directions. The unit of length is the instantaneous distance between the two bodies, so that both have fixed positions. In Python this is `halo.synodic`:

```python
from halo import spice, synodic
et = spice.utc2et("2028-03-01")
state = [1.12, 0.03, -0.05, 0.01, 0.17, 0.02]                 # Earth–Moon synodic: LU, LU/TU
print(synodic.convert(state, et, "EM", "SE"))                 # Sun–Earth synodic
print(synodic.convert(state, et, "EM", "ECLIPJ2000/EARTH"))   # km, km/s
```

The matrices rotate the axes, not the vector: $\mathbf r_{\text{new}} = C\thinspace\mathbf r_{\text{old}}$, as in SPICE.

## Differential correction

A periodic orbit computed by Newton's method from the initial guess on the left. Every iteration shows the state, the constraint violation, the Jacobian matrix from the state transition matrix, the correction and the trajectory. **Continuation** computes the family of the orbit by pseudo-arclength continuation; **Multiple shooting** divides a less accurate initial guess into arcs, corrects the defects between them and compares the result with single shooting; **Theory** has the derivation and the values of each iteration. **Open in Periodic orbits** takes the orbit along, and **Code** repeats the iterations in Python or MATLAB.

## Building a manifold

The stable or unstable manifold of a periodic orbit in seven steps: the orbit, the monodromy matrix, its eigenvalues and eigenvectors, the eigenvector transported along the orbit, the displacement from it, the trajectories of the manifold, and their intersection with a surface of section. Each step has a figure, a plot and its equations, in symbols and with the values of the selected orbit. **Play** goes through them. **Look for connections** takes the orbit to Manifolds & connections.

## Numerical integrators

The same orbit computed by nine integrators with an equal number of evaluations of the vector field: Euler's method, Runge–Kutta 4 and DOP853, and the symplectic ones, from symplectic Euler and leapfrog to Yoshida, Kahan and Li, and Wisdom and Holman. The plots compare the energy error, the position error and the number of evaluations required for a given accuracy, for the two-body problem, an asteroid in resonance with Jupiter, a distant retrograde orbit and a halo orbit. The theory derives the methods and evaluates one step numerically.

## Optimising a manoeuvre

One impulsive manoeuvre raises an orbit to a given semi-major axis, and its epoch and direction are chosen for the minimum Δv. The initial orbit, the target and the fixed direction are those of ESA's GODOT tutorial on burn epoch and Δv. The initial guess is selected by dragging the spacecraft along its orbit or by a click on the cost function; steepest descent, Newton's method or a population search are then shown step by step. For the fixed direction the cost function has two local minima, and a gradient-based search converges to one of them, depending on the initial guess. For a free direction the optimal manoeuvre is tangential at periapsis, which is derived under Theory.

## Reproduce a paper

Five worked examples from the literature

1. Koon, Lo, Marsden and Ross (2000), heteroclinic connections
2. Ross and Roberts-Tsoukkas (2025), stable Earth–Moon cyclers
3. Campagnola and Russell (2010), the endgame problem
4. Zimovan-Spreen, Howell and Davis (2020), near-rectilinear halo orbits
5. Broucke (1968), periodic orbits with Earth–Moon masses

Each has the question, the background, the equations with the numbers they have in the paper, the symbols, the steps, a figure, and a discussion of the method. Selected examples also include numerical comparisons. **Compute it again** runs it, **Open it in …** sets up the same case on the page that computes it, and **Code** gives the scripts.
