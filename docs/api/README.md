# Guide to the library

This guide explains the mathematics behind the library and connects every equation with the function that uses it. The [library guide](../library-guide.md) shows how to use the library with short examples, and the [reference](reference.md) lists all functions with their arguments. All chapters are also available as [one PDF](halo-library-guide.pdf).

## Contents

| Chapter | Subject | Modules |
| --- | --- | --- |
| [1. Models](01-models.md) | the equations of motion of the two-body, circular, elliptic, bicircular, Hill, four-body and ephemeris models; Jacobi constant; equilibrium points; oblateness, gravity fields and sunlight | `models`, `gravity`, `fidelity` |
| [2. Propagation](02-propagation.md) | sensitivities, two-body motion in closed form, Runge–Kutta, multistep, Taylor and symplectic methods, events, uncertainty | `propagate`, `kepler_stm`, `steppers`, `integrators`, `analysis` |
| [3. Periodic orbits](03-periodic-orbits.md) | symmetry, differential correction, continuation, stability, Poincaré maps, multiple shooting, station keeping, change of the model | `cr3bp`, `cr3bp_advanced`, `solvers`, `discovery`, `poincare`, `shooting`, `station_keeping`, `model_change` |
| [4. Invariant manifolds](04-manifolds.md) | stable and unstable manifolds, connections between orbits | `cr3bp`, `manifold_links`, `manifold_steps`, `oterma` |
| [5. Tori](05-tori.md) | quasi-periodic orbits, their computation, stability and connections | `tori` |
| [6. Interplanetary flight](06-interplanetary.md) | patched conics, Lambert's problem, flybys, sequences of flybys, optimisation, search for sequences | `mga`, `star`, `flyby_steps`, `optimise` |
| [7. Moon tours](07-moon-tours.md) | pump and crank angles, resonances, leveraging, Tisserand graphs, energy kicks, capture | `tours`, `endgame`, `tours3b`, `tours_eph` |
| [8. Low thrust](08-low-thrust.md) | Edelbaum's transfer, the Sims–Flanagan leg | `lowthrust` |
| [9. Orbits about a body](09-orbits-about-a-body.md) | elements, secular rates, special orbits, eclipses, visibility, changes of an orbit, relative motion, small bodies | `orbit`, `elements`, `coverage`, `proximity` |
| [10. Frames and time](10-frames-and-time.md) | rotations, rotating frames of real bodies, tables of positions, the turning Earth, time scales | `rotations`, `synodic`, `spice`, `earth`, `time` |
| [11. Transfers](11-transfers.md) | transfers to periodic orbits and to the Moon, lunar flybys, the ephemeris model, launch | `burn_search`, `orbit_transfer`, `moon_transfer`, `departure`, `refine`, `launch_window`, `launch_vehicles`, `cislunar` |

The chapters can be read separately. Chapters 1 and 2 are the basis of the others.

## Conventions

**Numbers.** Equations, theorems and lemmas have the number of their chapter in front: (3.17) is equation 17 of chapter 3. Every theorem has a proof in the text or a reference to one.

**Units.** Lengths are in km, velocities in km/s, times in s, gravitational parameters in km³/s² and angles in rad, unless the name of an argument says otherwise, such as `days`, `_deg` or `_ms`. The functions of `orbit` that describe what an observer sees or a launch needs, such as `elevation`, `beta_angle`, `ground_track` and `launch_azimuth`, return degrees; their descriptions say so. Densities are in kg/m³, and the ratio of area to mass in m²/kg. The three-body models use the distance between the two bodies $l^\ast$ (`lstar`, in km) and the time $t^\ast$ (`tstar`, in s) in which their connecting line turns by 1 rad. `to_dim` and `from_dim` of a model convert.

**States.** A state is an array with the position and the velocity, `[x, y, z, vx, vy, vz]`. Many states form an array with one state per row.

**Dates.** A date is given by the seconds of TDB since 1 January 2000, 12:00 TDB, with the name `et`; see [section 10.6](10-frames-and-time.md#106-time-scales).

**Symbols that keep their meaning**

| Symbol | Meaning |
| --- | --- |
| $\mu$ | the mass ratio $m_2/(m_1 + m_2)$ in the three-body chapters; the gravitational parameter $Gm$ of a body in the chapters on two-body motion |
| $x$, $f(t, x)$ | state and vector field of a model, $\dot x = f(t, x)$ |
| $\varphi(t;\thinspace t_0, x_0)$, $\Phi(t, t_0)$ | the solution that starts at $x_0$, and its matrix of derivatives with respect to $x_0$ |
| $C$ | the Jacobi constant; in chapter 10 a rotation matrix |
| $r$, $v$, $\lvert \cdot \rvert$ | position, velocity, length of a vector |
| $a, e, i, \Omega, \omega, \nu, E, M$ | the orbital elements and anomalies of [chapter 9](09-orbits-about-a-body.md) |
| $v_\infty$ | velocity relative to a body at a large distance from it |
| $M^{\mathsf T}$, $M^+$ | transpose and pseudoinverse of a matrix |

A dot is a derivative with respect to time. Symbols with a local meaning are defined where they first appear.

**Signs and definitions that differ in the literature.** The larger body lies at $-\mu$ and the smaller one at $1 - \mu$ on the first axis. The Jacobi constant is $C = 2\Omega - \lvert v \rvert^2$ without a constant term; the values with the additional term $\mu(1 - \mu)$ of some authors are converted by `CR3BP.klmr_to_halo_jacobi`. The stability index is half the sum of a reciprocal pair of eigenvalues.

## Examples

Every chapter has examples in Python. They need an installed library ([installation guide](../INSTALL_GUIDE.md)) and print their results. `tests/test_api_guide.py` runs all of them and compares important equations of the guide with the code.

## Sources

An equation is treated in one of three ways:

1. It is derived in the text from the definitions or from an earlier equation.
2. It is cited, with the number of the equation or the section, from a work that was opened for the check.
3. It is a method or a set of constants from a work marked with †. The text of these works was not available when the guide was written. The bibliographic data were confirmed, the work is named for credit, and the formula is derived here, read in another named source, or compared with an independent program or a direct integration, as the text says.

If an equation differs from its source in notation or in a sign convention, the text says so. The [validation page](../validation.md) compares the results of the library with published numbers, and the [list of references](../references.md) covers the whole project.

Errors can be reported on the [issues page](https://github.com/gianlumolinari/Halo/issues).
