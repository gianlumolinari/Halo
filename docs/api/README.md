# Guide to the library

This guide describes the astrodynamics on which the library is based: the equations of motion, the theorems used by the numerical methods, and the methods themselves. Each section introduces a problem, states or derives the equations with their sources, and then names the functions that implement them. Examples in Python accompany the theory and can be run with an installed library.

The [library guide](../library-guide.md) is shorter and shows how to use the library, and the [reference](reference.md) lists all functions with their arguments. All chapters are also available as [one PDF](halo-library-guide.pdf).

## Contents

| Chapter | Subject | Modules |
| --- | --- | --- |
| [1. Models](01-models.md) | equations of motion of the two-body, circular, elliptic, bicircular, Hill, four-body and ephemeris models; Jacobi constant; equilibrium points; zonal harmonics, gravity fields and solar radiation pressure | `models`, `gravity`, `fidelity` |
| [2. Propagation](02-propagation.md) | state transition matrix, closed-form two-body propagation, Runge–Kutta, multistep, Taylor and symplectic methods, event location, propagation of uncertainty | `propagate`, `kepler_stm`, `steppers`, `integrators`, `analysis` |
| [3. Periodic orbits](03-periodic-orbits.md) | symmetry, differential correction, continuation, linear stability, Poincaré maps, multiple shooting, transition from the CR3BP to the ephemeris model with homotopy and a sweep of the initial epoch, station-keeping, refinement in another model | `cr3bp`, `cr3bp_advanced`, `solvers`, `discovery`, `poincare`, `shooting`, `station_keeping`, `model_change` |
| [4. Invariant manifolds](04-manifolds.md) | stable and unstable manifolds, homoclinic and heteroclinic connections | `cr3bp`, `manifold_links`, `manifold_steps`, `oterma` |
| [5. Tori](05-tori.md) | quasi-periodic invariant tori, their computation, stability and connections | `tori` |
| [6. Interplanetary trajectories](06-interplanetary.md) | patched conics, Lambert's problem, gravity assists, multiple-gravity-assist trajectories, optimisation, search for flyby sequences | `mga`, `star`, `flyby_steps`, `optimise` |
| [7. Moon tours](07-moon-tours.md) | pump and crank angles, resonances, V-infinity leveraging, Tisserand graphs, three-body energy changes, ballistic capture | `tours`, `endgame`, `tours3b`, `tours_eph` |
| [8. Low-thrust trajectories](08-low-thrust.md) | Edelbaum's transfer, the Sims–Flanagan leg | `lowthrust` |
| [9. Orbits about a body](09-orbits-about-a-body.md) | orbital elements, secular rates, special orbits, eclipses, visibility, orbital manoeuvres, relative motion, small bodies | `orbit`, `elements`, `coverage`, `proximity` |
| [10. Frames and time](10-frames-and-time.md) | rotations, synodic frames from ephemerides, tabulated ephemerides, rotation of the Earth, time scales | `rotations`, `synodic`, `spice`, `earth`, `time` |
| [11. Transfers](11-transfers.md) | transfers to periodic orbits and to the Moon, lunar flybys, refinement in the ephemeris model, launch | `burn_search`, `orbit_transfer`, `moon_transfer`, `departure`, `refine`, `launch_window`, `launch_vehicles`, `cislunar` |

Chapters 1 and 2 are the basis of the others. Chapters 3 to 5 treat the circular restricted three-body problem, chapters 6 to 8 interplanetary trajectories, tours of the moons of a planet and low thrust, and chapter 9 the motion about a single body. Chapter 10 defines the frames and time scales, and chapter 11 combines the methods in the design of transfers. The chapters can be read separately.

## Conventions

**Numbers.** Equations, theorems and lemmas have the number of their chapter in front: (3.17) is equation 17 of chapter 3. Every theorem and every numbered equation is cited from the literature with the number of the equation, theorem or section in the source, or follows from a cited one by the step named in the text. Statements without a source are not included.

**Units.** Lengths are in km, velocities in km/s, times in s, gravitational parameters in km³/s² and angles in rad, unless the name of an argument says otherwise, such as `days`, `_deg` or `_ms`. The functions of `orbit` for visibility and launch, such as `elevation`, `beta_angle`, `ground_track` and `launch_azimuth`, return degrees; their descriptions say so. Densities are in kg/m³, and the ratio of area to mass in m²/kg. The three-body models use the distance between the primaries $l^\ast$ (`lstar`, in km) and the time $t^\ast$ (`tstar`, in s) in which the primaries rotate by 1 rad. `to_dim` and `from_dim` of a model convert.

**States.** A state is an array with the position and the velocity, `[x, y, z, vx, vy, vz]`. Many states form an array with one state per row.

**Epochs.** An epoch is given in seconds of TDB since 1 January 2000, 12:00 TDB, with the name `et`; see [section 10.6](10-frames-and-time.md#106-time-scales).

**Symbols that keep their meaning**

| Symbol | Meaning |
| --- | --- |
| $\mu$ | the mass ratio $m_2/(m_1 + m_2)$ in the three-body chapters; the gravitational parameter $Gm$ of a body in the chapters on two-body motion |
| $x$, $f(t, x)$ | state and vector field of a model, $\dot x = f(t, x)$ |
| $\varphi(t;\thinspace t_0, x_0)$, $\Phi(t, t_0)$ | the solution with the initial state $x_0$, and the state transition matrix, its derivative with respect to $x_0$ |
| $C$ | the Jacobi constant; in chapter 10 a rotation matrix |
| $r$, $v$, $\lvert \cdot \rvert$ | position, velocity, Euclidean norm |
| $a, e, i, \Omega, \omega, \nu, E, M$ | the orbital elements and anomalies of [chapter 9](09-orbits-about-a-body.md) |
| $v_\infty$ | hyperbolic excess velocity relative to a body |
| $M^{\mathsf T}$, $M^+$ | transpose and pseudoinverse of a matrix |

A dot is a derivative with respect to time. Symbols with a local meaning are defined where they first appear.

**Conventions that differ in the literature.** The larger primary is located at $-\mu$ and the smaller primary at $1 - \mu$ on the first axis. The Jacobi constant is $C = 2\Omega - \lvert v \rvert^2$ without a constant term; the values with the additional term $\mu(1 - \mu)$ of some authors are converted by `CR3BP.klmr_to_halo_jacobi`. The stability index is half the sum of a reciprocal pair of eigenvalues.

## Examples

Every chapter has examples in Python. They need an installed library ([installation guide](../INSTALL_GUIDE.md)) and print their results. `tests/test_api_guide.py` runs all of them and compares important equations of the guide with the code.

## Sources

The [list of references](../references.md) covers the whole project.
