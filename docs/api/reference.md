# Reference

Every public class and function of the library with its arguments and the first lines of its description. This page is written from the source code by `tools/make_api_reference.py`. The theory is in the [chapters of the guide](README.md).

**Contents**

- [Models](#models): [`models`](#halomodels), [`gravity`](#halogravity), [`fidelity`](#halofidelity), [`ephemeris_system`](#haloephemeris_system)
- [Propagation](#propagation): [`propagate`](#halopropagate), [`steppers`](#halosteppers), [`integrators`](#halointegrators), [`kepler_stm`](#halokepler_stm), [`analysis`](#haloanalysis)
- [Periodic orbits](#periodic-orbits): [`cr3bp`](#halocr3bp), [`cr3bp_advanced`](#halocr3bp_advanced), [`discovery`](#halodiscovery), [`families`](#halofamilies), [`special_orbits`](#halospecial_orbits), [`poincare`](#halopoincare), [`solvers`](#halosolvers), [`shooting`](#haloshooting), [`station_keeping`](#halostation_keeping), [`cyclers`](#halocyclers), [`cycler_study`](#halocycler_study), [`orbit_metrics`](#haloorbit_metrics), [`own_trajectory`](#haloown_trajectory), [`model_change`](#halomodel_change)
- [Invariant manifolds](#invariant-manifolds): [`manifold_links`](#halomanifold_links), [`manifold_steps`](#halomanifold_steps), [`oterma`](#halooterma)
- [Tori](#tori): [`tori`](#halotori)
- [Interplanetary flight](#interplanetary-flight): [`mga`](#halomga), [`star`](#halostar), [`flyby_steps`](#haloflyby_steps), [`optimise`](#halooptimise), [`smallbody`](#halosmallbody), [`gtop`](#halogtop)
- [Moon tours](#moon-tours): [`tours`](#halotours), [`endgame`](#haloendgame), [`tours3b`](#halotours3b), [`tours_eph`](#halotours_eph)
- [Low thrust](#low-thrust): [`lowthrust`](#halolowthrust)
- [Orbits about a body](#orbits-about-a-body): [`orbit`](#haloorbit), [`elements`](#haloelements), [`coverage`](#halocoverage), [`proximity`](#haloproximity)
- [Frames and time](#frames-and-time): [`rotations`](#halorotations), [`synodic`](#halosynodic), [`spice`](#halospice), [`earth`](#haloearth), [`time`](#halotime), [`jpl`](#halojpl)
- [Transfers](#transfers): [`orbit_transfer`](#haloorbit_transfer), [`moon_transfer`](#halomoon_transfer), [`departure`](#halodeparture), [`burn_search`](#haloburn_search), [`refine`](#halorefine), [`cislunar`](#halocislunar), [`launch_window`](#halolaunch_window), [`launch_vehicles`](#halolaunch_vehicles), [`route`](#haloroute)
- [Data, files and checks](#data-files-and-checks): [`bodies`](#halobodies), [`constants`](#haloconstants), [`trajectory`](#halotrajectory), [`mission`](#halomission), [`missions`](#halomissions), [`mission_kernels`](#halomission_kernels), [`encounters`](#haloencounters), [`atlas_data`](#haloatlas_data), [`esa_models`](#haloesa_models), [`export`](#haloexport), [`gmat`](#halogmat), [`checks`](#halochecks), [`papers`](#halopapers), [`cache`](#halocache), [`safe_io`](#halosafe_io), [`net`](#halonet), [`cli`](#halocli)
- [Whole tasks](#whole-tasks): [`workflows`](#haloworkflows)

## Models

The equations are in [chapter 1](01-models.md).

### `halo.models`

Dynamical models behind one interface. [Source](../../src/halo/models.py)

- class `Model` Fields: `kernel_id`, `name`, `frame`, `epoch_dependent`, `lstar`, `tstar`.
  - `vstar`
  - `params()`
  - `f(t: float, x)`
  - `A(t: float, x)`: Jacobian df/dx (6x6), from the variational equations with Phi = I.
  - `integral(x)`
  - `to_dim(x)`
  - `from_dim(x)`
  - `to_dict()`
  - `key()`
- class `TwoBody`: Keplerian motion about one body. Default units km and s. Fields: `mu`, `lstar`, `tstar`, `center`, `frame`.
  - `params()`
  - `integral(x)`
  - `to_dict()`
- class `CR3BP`: Circular restricted three-body problem, barycentric rotating frame, nondimensional units (L\* = primaries' distance, T\* = 1/mean motion). Fields: `mu`, `lstar`, `tstar`, `primaries`.
  - `system(name: str)`
  - `from_bodies(p1: str, p2: str, distance: float | None=None)`
  - `params()`
  - `jacobi(x)`
  - `primary_positions()`
  - `primary_radii_km()`: Equatorial physical radii (R1\_km, R2\_km) of the two primaries.
  - `primary_radii_lu()`: Physical radii of the two primaries in CR3BP nondimensional length units (LU).
  - `min_altitudes_km(pts_nd)`: Minimum surface altitudes (alt\_primary\_km, alt\_secondary\_km) along a trajectory. Negative values indicate penetration beneath the physical body surface.
  - `klmr_to_halo_jacobi(c_klmr: float)`: Convert Koon–Lo–Marsden–Ross Jacobi constant (which adds mu\*(1-mu)) to Halo's convention.
  - `halo_to_klmr_jacobi(c_halo: float)`: Convert Halo's Jacobi constant to Koon–Lo–Marsden–Ross convention (+ mu\*(1-mu)).
  - `lagrange_points()`
  - `to_dict()`
- class `ER3BP`: Elliptic Restricted Three-Body Problem in Szebehely pulsating–rotating coordinates (xi, eta, zeta, xi', eta', zeta') with primary true anomaly ``nu`` as independent variable (primes denote d/dnu). Fields: `mu`, `e`, `nu0`, `lstar`, `tstar`, `primaries`.
  - `system(name: str, *, e: float | None=None, nu0: float=0.0)`
  - `params()`
  - `scale(nu)`: Instantaneous pulsating scale ``rho(nu) = (1 - e^2) / (1 + e cos nu)``, derivative ``d rho / d nu``, and true-anomaly rate ``d nu / d tau`` \[rad/TU\].
  - `nu_to_mean_anomaly(nu)`: Unwrapped mean anomaly M(nu) for arbitrary real true anomaly ``nu``.
  - `mean_anomaly_to_nu(M)`: Unwrapped true anomaly ``nu(M)`` via Newton–Raphson Kepler solver.
  - `nu_to_time(nu, *, nu0: float | None=None)`: Nondimensional time ``tau`` \[TU\] elapsed from ``nu0`` to ``nu`` (n = 1 rad/TU).
  - `time_to_nu(tau, *, nu0: float | None=None)`: True anomaly ``nu`` reached after nondimensional time ``tau`` \[TU\] from ``nu0``.
  - `pulsating_to_synodic(x_puls, nu)`: Convert pulsating–rotating state ``(xi, xi')`` to standard fixed-scale synodic nondimensional state ``(r_rot / a, dr_rot / dtau)``.
  - `synodic_to_pulsating(x_syn, nu)`: Inverse of ``pulsating_to_synodic``: fixed-scale synodic state to ``(xi, xi')``.
  - `pulsating_to_synodic_dim(x_puls, nu)`: Convert pulsating state ``(xi, xi')`` to dimensional synodic state \[km, km/s\].
  - `synodic_dim_to_pulsating(x_dim, nu)`: Convert dimensional synodic state \[km, km/s\] to pulsating state ``(xi, xi')``.
  - `jacobi(x_puls, nu=None)`: Instantaneous CR3BP-equivalent Jacobi value. If ``nu`` is given, converts to fixed-scale synodic coordinates first; otherwise evaluates in pulsating units.
  - `primary_positions()`
  - `to_dict()`
- class `BCP`: Bicircular Restricted Four-Body Problem (BCR4BP) in the P1–P2 rotating frame: a fourth body (Sun for planet–moon pairs, or Jupiter for Sun–planet pairs) moves on a circle of radius ``a_s`` about the P1–P2 barycentre with phase ``theta_s(t) = theta_s0 + omega_s * t``. ``eps`` scales the 4th-body mass (homotopy from CR3BP at ``eps = 0`` to full BCR4BP at ``eps = 1``). Fields: `mu`, `lstar`, `tstar`, `ms`, `a_s`, `omega_s`, `theta_s0`, `eps`, `primaries`, `fourth_body`.
  - `system(name: str, *, theta_s0: float=0.0, eps: float=1.0, fourth_body: str | None=None)`: Build a BCR4BP model for any supported CR3BP system. Planet–moon pairs use the Sun as the 4th body; Sun–planet pairs use Jupiter (or Saturn for Sun–Jupiter).
  - `params()`
  - `jacobi(x)`
  - `to_dict()`
- class `BCP_SB1`: Bicircular problem in the Sun-B1 rotating frame (B1 = Earth-Moon barycentre). The Sun (1 - mu) sits at (-mu, 0, 0); the Earth and the Moon move on a circle of radius a\_em about B1 = (1 - mu, 0, 0) with phase theta(t) = theta0 + omega\_em t (Moon at angle theta from B1). Units: L\* = Sun-B1 distance, T\* = 1/mean motion of B1. With a\_em -\> 0 it reduces to the Sun-(Earth+Moon) CR3BP. Fields: `mu`, `lstar`, `tstar`, `moon_fraction`, `a_em`, `omega_em`, `theta0`.
  - `params()`
  - `body_positions(t)`
  - `jacobi(x)`
  - `to_dict()`
- class `Hill`: Hill's problem: the motion near the smaller of two bodies, which go round each other on circles. Fields: `mu`, `lstar`, `tstar`, `primaries`.
  - `system(name: str)`
  - `of(m: CR3BP)`
  - `params()`
  - `from_pair(x)`: States of the circular problem (barycentre, unit of length L) -\> states of Hill's problem.
  - `to_pair(x)`
  - `jacobi(x)`: The integral 3 x^2 - z^2 + 2/r - v^2.
  - `lagrange_points()`
  - `to_dict()`
- class `ER4BP`: The elliptic problem with a further body on an ellipse of any inclination, in the same pulsating-rotating axes; the independent variable is the true anomaly nu of the pair. Fields: `e`, `m4`, `a4`, `e4`, `n4`, `M4`, `P4`, `Q4`, `split`, `fourth_body`.
  - `system(name='earth-moon', *, e=None, nu0=0.0, e4=None, inclination=0.0, node=0.0, periapsis=0.0, M4=0.0)`: The bodies and distances of `BCP.system` (Earth and Moon with the Sun, a planet and the Sun with Jupiter), with given eccentricities and angles \[rad\]. The inclination of the further orbit is relative to the orbit of the pair, its node is measured from the periapsis of the pair, and its periapsis from the node.
  - `on_date(primaries, et, fourth=None, split=False)`: The ellipses that the bodies have at the moment et (TDB seconds past J2000), from their positions and velocities in the ephemeris. `primaries` are two SPICE names; `fourth` is the further body, or with `split` the smaller one of the two bodies of which the second primary, a barycentre, consists. nu0 is the true anomaly of the pair at et.
  - `inclination`: Angle between the two orbits \[rad\].
  - `params()`
  - `fourth_position(nu)`: X4 at the true anomalies nu, in the pulsating-rotating axes.
  - `to_dict()`
- class `EphemerisNBody`: Point-mass N-body model from SPICE ephemerides, inertial frame centred on `center`. Time is tau = (et - et\_ref) / T\*. Perturber positions come from Chebyshev tables fitted once per run (see halo.spice.EphemerisTable), never from SPICE inside the integration step. Fields: `center`, `bodies`, `et_ref`, `lstar`, `tstar`, `frame`, `span`, `seg_days`, `ncoef`, `slot`, `eps`, `eps_bodies`, `srp_k`, `j2`, `j2_radius`, `pole`, `figure`, `srp_shadow`, `shadow_radius`, `gravity_field`, `gm`.
  - `build_table()`
  - `table`
  - `ensure()`
  - `params()`
  - `tau(et)`
  - `et(tau)`
  - `body_state(body: str, tau)`: Body state relative to the centre, model units, from the table.
  - `to_dict()`
- `model_from_dict(d: dict)`

### `halo.gravity`

Gravity fields in spherical harmonics, for low orbits. [Source](../../src/halo/gravity.py)

- `read_field(path, degree: int | None=None, order: int | None=None)`: An ICGEM (.gfc) or GMAT (.cof) file up to this degree and order: dict(name, mu \[km^3/s^2\], radius \[km\], C, S).
- `pole_axes(pole)`: Matrix from inertial axes to axes with z along the pole and x along the node of the equator on the inertial xy plane.
- `rotation(body: str, et_ref: float, frame: str='J2000')`: (matrix to the axes of the pole, angle of the prime meridian at et\_ref \[rad\], its rate \[rad/s\]) from `halo.earth.body_fixed`. The body-fixed axes at et\_ref + t are Rz(angle + rate t) after the matrix.
- class `GravityField` Fields: `name`, `mu`, `radius`, `C`, `S`, `rpole`, `w0`, `wdot`, `slot`.
  - `degree`
  - `order`
  - `zonal(mu, radius, j2=0.0, j3=0.0, j4=0.0, pole=(0.0, 0.0, 1.0), slot=1)`: From J2, J3 and J4 as they are usually given (not normalised): C\[n, 0\] = -Jn / sqrt(2 n + 1).
  - `from_file(path, degree=None, order=None, body: str | None=None, et_ref: float=0.0, frame: str='J2000', slot: int=1)`: `body` names the body whose IAU rotation the field follows; without it the field keeps its axes along `frame`.
  - `upload(lstar: float=1.0, tstar: float=1.0)`: Into the Fortran table, in the units of a model.
  - `acceleration(r_km, t: float=0.0)`: (acceleration \[km/s^2\], its gradient \[1/s^2\]) at an inertial position, t seconds after et\_ref, without the point mass.
  - `to_dict()`
  - `from_dict(d: dict)`

### `halo.fidelity`

The same trajectory in models of increasing detail: two bodies, CR3BP, ER3BP, BCR4BP, the DE440 ephemeris, and DE440 with J2 and sunlight pressure. [Source](../../src/halo/fidelity.py)

- class `MissionArchetype` Fields: `name`, `system`, `description`, `duration_days`, `epoch_utc`, `kepler_center`, `default_models`, `seed_kind`, `seed_data`.
- `get_archetype_seed(name: str)`: Return initial state and metadata for a named ``MISSION_ARCHETYPES`` preset.
- `epoch_angles(system: str, et: float)`: Extract instantaneous true anomaly ``nu0_rad`` of the secondary about the primary and instantaneous 4th-body synodic phase ``theta_s0_rad`` from DE440. Falls back cleanly to nominal analytical values if SPICE lacks the satellite.
- `compare_models(system: str, x0_syn, duration_days: float, *, models: tuple[str, ...]=('cr3bp', 'er3bp', 'bcr4bp', 'de440'), epoch_utc: str='2028-10-01T00:00:00', mode: str='open_loop', sync_epoch: bool=True, e: float | None=None, nu0_deg: float=0.0, theta_s0_deg: float=0.0, eps_bcr4bp: float=1.0, srp_am: float=0.02, kepler_center: str='secondary', reference: str='cr3bp', n_samples: int=360, progress: Callable[[str], None] | None=None)`: Compare any subset of dynamical models side-by-side on the same trajectory.
- `sweep_model_parameter(system: str, x0_syn, duration_days: float, *, sweep_kind: str='nu0', n_points: int=19, e: float | None=None, nu0_deg: float=0.0, theta_s0_deg: float=0.0, eps_bcr4bp: float=1.0, progress: Callable[[str], None] | None=None)`: Sweep an ER3BP or BCR4BP phase/homotopy parameter and quantify divergence against the baseline CR3BP trajectory.

### `halo.ephemeris_system`

The motion of the primaries of a three-body system from ephemerides, for the transition of orbits from the CR3BP to an ephemeris model. [Source](../../src/halo/ephemeris_system.py)

- `time_unit(m)`: Seconds per unit of time of a CR3BP when its orbits are placed in an ephemeris: the inverse of the mean motion of the primaries.
- `from_horizons(system, et0=NOE5_SPAN[0], et1=NOE5_SPAN[1])`: True when the positions of the moon have to come from JPL Horizons.
- `prepare(system, et0, et1, progress=print)`: Load the ephemerides of a system for a span of time; fetches the moons from Horizons where no file has them.
- `kernels(system, et0, et1)`: The ephemeris files (SPK) that hold the bodies of a system for a span of time; prepare() has fetched them.
- `planet_centres(system)`: Within it, the name of a planet with moons means the planet, not the barycentre of its system.
- `model(system, cr3bp, et0, days)`: Point masses of DE440 or of the moons' ephemeris, with the J2 of the planet, from et0 for a number of days.
- `rotating(eph, x, t, p1, p2, mu)`: Positions in the frame that turns with the two bodies, divided by their distance at each time; (n, 3).

## Propagation

The equations are in [chapter 2](02-propagation.md).

### `halo.propagate`

Propagation with sensitivities and event detection (Fortran DOP853 core). [Source](../../src/halo/propagate.py)

- class `Event`: g(t, x) = 0 with a crossing direction (+1 rising, -1 falling, 0 both). Fields: `kind`, `direction`, `terminal`, `a`, `b`, `center`, `radius`, `slot`, `body`, `name`.
  - `row()`
- `section(component: int, value: float=0.0, direction: int=0, terminal: int=0, name='')`: Crossing of x\[component\] = value (component 0..5).
- `plane(normal, offset=0.0, direction=0, terminal=0, name='plane')`: Crossing of n . r = offset (normal is 3-vector) or a . x = offset (6-vector).
- `apsis(center=(0, 0, 0), direction=1, terminal=0, slot=0, body=0, name='apsis')`: direction=+1: periapsis (r.v from - to +); -1: apoapsis.
- `range_event(center=(0, 0, 0), radius=1.0, direction=0, terminal=0, slot=0, body=0, name='range')`: \|r - c\| = radius: SOI entry/exit (direction -1/+1) or impact.
- class `EventHit` Fields: `index`, `t`, `x`, `name`.
  - `stm`
- class `Solution` Fields: `t`, `x`, `tf`, `xf`, `stm`, `events`, `status`, `nfev`, `truncated_records`, `truncated_events`, `out_of_bounds`.
  - `truncated`
  - `samples`: N x 7 array: time + state, the Segment.samples layout.
  - `events_named(name)`
- `propagate(model: Model, x0, t0: float, tf: float, *, stm: bool=False, events=None, t_eval=None, rtol: float=1e-12, atol: float=1e-12, hmax: float=0.0, max_records: int=20000, max_events: int=1000, max_steps: int=5000000, stm0=None, strict_bounds: bool=False)`: Integrate model from (t0, x0) to tf (forward or backward).
- class `BatchResult` Fields: `xf`, `tf`, `stm`, `status`, `nev`, `ev_index`, `ev_t`, `ev_x`, `out_of_bounds`.
  - `crossings(event_index: int=0, k: int=1)`: States at the k-th occurrence of an event for every arc (NaN if absent).
- `propagate_batch(model: Model, x0, t0, tf, *, stm=False, events=None, rtol=1e-12, atol=1e-12, hmax=0.0, max_events=8, max_steps=5000000, strict_bounds=False)`: Propagate many independent arcs in one OpenMP call. At most `max_events` events are kept for each arc.
- `lambert(r1, r2, tof, mu, maxrev=0, cw=False)`: All orbits from the position r1 to r2 in the time tof (Izzo 2015): velocities (n, 3) at r1 and at r2.
- `kepler(r0, v0, dt, mu, *, return_err: bool=False)`: Universal-variable Kepler propagation, vectorised over rows. Pass `return_err=True` to receive `(r, v, ierr)`; otherwise emits a warning if any element fails to converge. A step on which the kernel's iteration does not converge is repeated as two half steps (see \_kepler\_split).
- `propagate_taylor(model: Model, x0, t0: float, tf: float, eps: float=1e-16, *, stm: bool=False, stm0=None)`: Taylor-series propagation (order \~ -ln(eps)/2, Jorba-Zou step control) for the two-body problem and the CR3BP. For long arcs where DOP853's accumulated error is too large. Returns (xf, nsteps), or with stm=True (xf, state transition matrix, nsteps).

### `halo.steppers`

Fixed-step integrators, symplectic ones included, and their comparison with DOP853. [Source](../../src/halo/steppers.py)

- class `Method` Fields: `key`, `name`, `order`, `symplectic`, `kernel`, `weights`.
  - `evaluations`: Of the force, per step.
- class `Problem`: x0 = (q, dq/dt) about body 1, in units in which the period of the problem is `period`. Fields: `name`, `gm1`, `gm2`, `w`, `x0`, `period`, `system`.
  - `energy(x)`
  - `model`
  - `shift(x, sign=1.0)`: To the coordinates of `model` (barycentre at the origin); sign = -1: back.
- `kepler(e: float=0.5)`: An orbit with a = 1 and mu = 1, so its period is 2 pi. It starts at the closest point.
- `three_body(system: str, x0, period: float, name: str)`: A state of the CR3BP (barycentric, as everywhere in Halo).
- `hilda(e: float=0.15)`: An asteroid that goes round the Sun three times while Jupiter does so twice, like the Hilda group. It starts at its closest point to the Sun with Jupiter in the same direction, where the resonance keeps it safe from Jupiter.
- `dro()`
- `halo_orbit()`
- class `Run` Fields: `method`, `revolutions`, `x`, `energy_error`, `evaluations`, `step`, `seconds`, `failed`.
- `run(problem: Problem, key: str | Method, revolutions: int=100, evaluations: float=500.0, records: int=400, tol: float=1e-12)`: Integrate over whole revolutions. `evaluations` of the force per revolution set the step, so that methods with several evaluations per step get a longer one. DOP853 ignores it and uses the tolerance `tol`.
- `reference(problem: Problem, revolutions)`: States at these times (in revolutions): from Kepler's equation, or from Taylor series of high order for three bodies.
- `position_error(problem: Problem, r: Run, ref=None)`: Distance from the reference at the stored states, in units of the size of the problem.
- `precision(problem: Problem, key: str, revolutions: int=20, costs=(60, 120, 250, 500, 1000, 2000, 4000))`: \[(evaluations per revolution, largest position error in the last revolution)\] for one method, from coarse to fine steps.
- `one_step(problem: Problem, key: str, x, h: float)`: The state after one step of length h; the function to differentiate for the test of symplecticity.

### `halo.integrators`

Independent integrators: RKF7(8), fixed-step ABM and variable-step, variable-order ABM (abm\_adaptive). [Source](../../src/halo/integrators.py)

- `tableau_exact()`: Exact (Fraction) tableau (c, a, b7, b8), for checks of the order conditions.
- class `RKResult` Fields: `t`, `x`, `nsteps`, `nrejected`, `nfev`.
  - `xf`
- `rkf78(f, t0, x0, tf, *, rtol=1e-12, atol=1e-12, h0=None, fixed_steps=None, max_steps=1000000, order=8)`: Integrate x' = f(t, x) from t0 to tf (either direction). f may be a callable or a model with a method f(t, x). fixed\_steps = n integrates with n equal steps (no error control; order 8 or 7 selects the solution kept). Returns RKResult with the accepted step points.
- `adams_coefficients(order: int)`: Exact weights of the PECE pair of the given order p: Adams-Bashforth (p-1)-step predictor x\_{n+1} = x\_n + h sum\_{j=0}^{p-2} b\_j f\_{n-j} (order p-1) and Adams-Moulton corrector x\_{n+1} = x\_n + h sum\_{j=-1}^{p-2} a\_j f\_{n-j} (order p). Derived from exactness for f = s^m (s = (t - t\_n)/h), so no tabulated values are involved.
- `abm(f, t0, x0, tf, *, h, order=10)`: Fixed-step Adams-Bashforth-Moulton PECE of the given order (2-13), two function evaluations per step; the first order-2 steps come from RKF7(8) with four substeps each. Suited to long smooth arcs (e.g. heliocentric cruise) where the step can stay fixed. abm\_adaptive below has step and order control.
- `adams_weights(nodes)`: Weights w\_i = int\_0^1 l\_i(s) ds of the Lagrange basis on the given nodes (in units of the step, s = (t - t\_n)/h, so t\_n -\> 0 and t\_{n+1} -\> 1). Integrated by Gauss-Legendre quadrature, exact for the degree len(nodes) - 1 and stable for unequal spacing. For nodes 0, -1, ..., -(k-1) these are the Adams-Bashforth weights, for 1, 0, -1, ... the Adams-Moulton ones.
- class `AdamsResult` Fields: `orders`.
- `abm_adaptive(f, t0, x0, tf, *, rtol=1e-12, atol=1e-12, h0=None, max_order=12, max_steps=1000000)`: Variable-step, variable-order Adams-Bashforth-Moulton PECE.

### `halo.kepler_stm`

Analytic universal-variable Kepler state transition matrix (elliptic, parabolic, and hyperbolic) via exact differentiation of the Lagrange f, g functions with Laguerre–Conway universal-anomaly root finding. [Source](../../src/halo/kepler_stm.py)

- `kepler_stm(r0, v0, dt: float, mu: float)`: Propagate ``(r0, v0)`` over ``dt`` and return ``(r, v, Phi)`` (6×6 STM).

### `halo.analysis`

Analysis tools: periapsis Poincare maps, FTLE fields, covariance propagation (linear STM and unscented transform), eclipse timelines, station-keeping cost estimates and launch-vehicle curves. [Source](../../src/halo/analysis.py)

- class `PeriapsisMap` Fields: `seeds`, `t`, `x`, `fate`.
- `periapsis_map(model: CR3BP, C: float, rp, theta, *, n_peri=5, t_max=30.0, around=2, prograde=True, escape_radius=None, impact_radius=None, eps_t=None)`: Planar periapsis map about primary `around` (1 or 2) at Jacobi constant C.
- `ftle(model: Model, X0, t0: float, T: float)`: Finite-time Lyapunov exponent sigma = ln(sqrt(lambda\_max(Phi^T Phi)))/\|T\| for every row of X0 (forward for T \> 0, backward for T \< 0).
- `ftle_grid_planar(model: CR3BP, C: float, x, y, T: float, vdir=+1, t0=0.0)`: Planar FTLE field on an (x, y) grid at Jacobi constant C, velocity direction perpendicular to the x axis (sign vdir) where allowed.
- `covariance_linear(model: Model, x0, P0, t0, tf, times=None)`: Linear covariance mapping P(t) = Phi(t, t0) P0 Phi^T. Chains propagation incrementally across sorted times in O(N) instead of restarting from t0 at every epoch.
- `covariance_unscented(model: Model, x0, P0, t0, tf, alpha=1.0, beta=2.0, kappa=0.0)`: Unscented transform through the full non-linear flow (2n+1 sigma points, one batched propagation). Returns (mean, covariance) at tf. alpha = 1 keeps the weights O(1): small alpha amplifies integration error through weights of order 1/alpha^2.
- `shadow_fraction(r_sc, r_sun, r_body, R_body, R_sun=695700.0)`: Fraction of the solar disc hidden by a spherical body (0 sunlit, 1 umbra), conical model with apparent disc overlap (Montenbruck and Gill, 3.4.2). Positions (n, 3) in any common frame.
- `eclipse_windows(eph, bodies=('EARTH', 'MOON'), et0=None, et1=None, step=30.0, threshold=0.0)`: Eclipse intervals (shadow fraction \> threshold) of an Ephem by any of `bodies`; threshold 0 gives penumbra entry/exit, 1 - 1e-9 umbra.
- `stationkeeping_mc(model: Model, ref_x0, period: float, revs: int=10, nav_sigma_pos=1.0, nav_sigma_vel=1e-05, exec_sigma=0.01, trials=50, seed=0, lead=1)`: Monte Carlo target-point station keeping: once per revolution the spacecraft state (reference + navigation error) receives the minimum-norm impulse that re-targets the reference position `lead` revolutions ahead. Errors: nav position \[km\], nav velocity \[km/s\] (dimensional, 1 sigma), execution error as a fraction of the impulse. Returns dict with the mean and 95th-percentile Delta-v per year \[m/s\].
- class `LaunchVehicle`: Delivered mass versus C3 from a user-supplied performance table (no vehicle data is bundled: use the provider's published curve).
  - `objective(vinf_dep, dv_sc, isp=320.0)`: Delivered mass after the spacecraft Delta-v (rocket equation).
- `osculating_rp_ra(model: CR3BP, X, t=0.0)`: Periapsis and apoapsis radii (LU) of the osculating orbits about the larger primary for rotating-frame states X (n, 6) at time t.
- `tisserand_from_rp_ra(rp, ra, mu, inc=0.0)`: Tisserand parameter w.r.t. the secondary (orbit radius 1) of an orbit about the primary with radii rp, ra (LU): T = (1-mu)/a + 2 sqrt((1-mu) a (1-e^2)) cos i. Far from the secondary, T approximates the Jacobi constant.
- `tisserand_poincare(model: CR3BP, C_levels, rp=None, ra=None, pmap: PeriapsisMap | None=None)`: Tisserand-Poincare graph data (Campagnola and Russell 2010): level sets of T(rp, ra) = C in the (rp, ra) plane of orbits about the primary, plus the osculating (rp, ra) of periapsis-map points when given. Returns dict(RP, RA, T grids, levels, points).

## Periodic orbits

The equations are in [chapter 3](03-periodic-orbits.md).

### `halo.cr3bp`

CR3BP periodic orbits, families, invariant manifolds, Poincare sections and heteroclinic connections. [Source](../../src/halo/cr3bp.py)

- class `PeriodicOrbit` Fields: `model`, `x0`, `period`, `family`, `symmetry`.
  - `jacobi`
  - `monodromy`
  - `eig()`
  - `stability_indices()`: nu = (lambda + 1/lambda)/2 for the two non-trivial reciprocal pairs, sorted by \|nu\| (descending). \|nu\| \> 1 means unstable.
  - `stability`: JPL catalogue convention: (\|lambda\_max\| + 1/\|lambda\_max\|)/2.
  - `periodicity_error()`
  - `states(n=400)`
  - `min_altitudes_km(n: int=200)`: Minimum surface altitude ``(alt_primary_km, alt_secondary_km)`` along this orbit.
  - `impacts_body(min_alt_km: float=0.0, n: int=200)`: True if this orbit dips below ``min_alt_km`` above either primary's physical radius.
  - `to_segment(n=400)`
  - `dimensional()`: Period in days, x-amplitude and z-amplitude in km.
- `correct_symmetric(model: CR3BP, x0, half_period: float, *, sym: str='xz', fix: str='z', jacobi: float | None=None, tol: float=1e-12, maxiter: int=30, family: str='')`: Differential correction of a symmetric periodic orbit.
- `correct_periodic(model: CR3BP, x0, period: float, tol=1e-11, family='')`: General (asymmetric) periodic orbit: x(T) - x0 = 0 with the phase condition y0 = 0, solved with the minimum-norm / least-squares update.
- `correct_at_jacobi(model: CR3BP, x0, period: float, jacobi: float | None=None, *, tol=1e-10, family='')`: Periodic orbit without any symmetry at a given Jacobi constant (that of x0 by default).
- class `OrbitFamily` Fields: `model`, `name`, `orbits`, `bifurcations`.
  - `jacobi`
  - `period`
  - `stability`
  - `indices()`: (n, 2) stability indices per member (real parts).
  - `jacobi_candidates(C)`: One local seed per bracket, merging duplicate samples at a turning point.
  - `at_jacobi(C: float, sym: str | None=None, *, seed_index=None)`: Member at Jacobi constant C, re-corrected at fixed energy.
  - `table()`
  - `filter_non_impacting(min_alt_km: float=0.0, n: int=160)`: Return a copy of the family containing only members clearing both physical body radii.
- `detect_bifurcations(fam: OrbitFamily, refine: bool=True)`: Flag members where a stability index crosses +1 (tangent) or -1 (period-doubling) between consecutive members. With refine=True the crossing is located by the secant method on the start coordinate x0 (re-correcting at fixed x0), and the bifurcating orbit is stored.
- `continue_family(model: CR3BP, seed: PeriodicOrbit, *, n=60, ds=0.001, ds_max=0.02, sym=None, name='', direction=None, stop=None, enforce_clearance: bool=False, min_alt_km: float=0.0, verbose=False)`: Pseudo-arclength continuation of a symmetric family from a corrected member.
- `lyapunov_seed(model: CR3BP, L='L1', ax_km=1000.0)`: Planar Lyapunov orbit from the linearisation, corrected at fixed x0. ax\_km is the x-offset of the start point from L (sign picks the side).
- `vertical_seed(model: CR3BP, L='L1', az_km=1000.0)`
- `dro_seed(model: CR3BP, d_km=None)`: Distant retrograde orbit about the secondary, started on the near side, d\_km from it (default 0.32 Hill radii: 20,000 km in the Earth-Moon system).
- `lyapunov_family(model: CR3BP, L='L1', n=60, ax_km=2000.0, **kw)`
- `mirror_z(o: PeriodicOrbit)`: The mirror image of an orbit in the plane z = 0, also a solution.
- `is_north(o: PeriodicOrbit)`: True when the largest excursion from the plane is towards +z.
- `halo_family(model: CR3BP, L='L1', from_family: OrbitFamily | None=None, branch='N', n=60, z_kick=0.001, **kw)`: Halo family branching from the planar Lyapunov family at the bifurcation where a stability index crosses +1 (out-of-plane tangent bifurcation).
- `from_catalogue(model: CR3BP, sys='earth-moon', family='halo', libr=None, branch=None, every: int=1)`: Load a family from the JPL Three-Body Periodic Orbits catalogue.
- `zero_velocity_grid(model: CR3BP, C: float, xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), n=400)`: 2\*Omega - C on a grid: forbidden where negative (planar, z = 0).
- `zero_velocity_surface(model: CR3BP, C: float, *, reach=1.6, depth=None, n=136, layers=34, both=True)`: The surface 2\*Omega = C, and the part of the plane z = 0 that a spacecraft with this Jacobi constant cannot reach.
- class `Manifold` Fields: `orbit`, `stable`, `branch`, `phases`, `seeds`, `result`, `eps`.
  - `crossings(k=1, event=0)`: (phase, t, state) at the k-th crossing of the section event.
  - `tubes(n_traj=40, n=300, t_max=None)`: Dense samples of a subset of manifold arcs for 3D plotting, up to `t_max` \[TU\] from the orbit if it is given.
- `manifold_directions(po: PeriodicOrbit)`: Largest multiplier with the unstable and stable eigenvectors of the monodromy matrix. ValueError for an orbit that is not unstable, and for one whose largest multipliers are complex: it has no single real direction.
- `manifold(po: PeriodicOrbit, *, stable: bool, branch: int=1, n: int=200, eps_km: float=50.0, t_max: float=10.0, events=None, max_events=8, rtol=1e-12, atol=1e-12)`: Globalise the stable or unstable manifold of po.
- class `Connection` Fields: `orbit_a`, `orbit_b`, `tau_a`, `tau_b`, `t_a`, `t_b`, `x_patch_a`, `x_patch_b`, `dv`, `eps`, `residual`.
  - `arcs(n=400)`
  - `to_trajectory()`
- `heteroclinic(Wu: Manifold, Ws: Manifold, k_u=1, k_s=1, planar=True, tol=1e-10)`: Connections between the unstable manifold Wu of orbit A and the stable manifold Ws of orbit B on their common section (event 0).
- `manifold_toward(po: PeriodicOrbit, *, stable: bool, point, events, **kw)`: The manifold branch whose first event crossings lie closest (median) to `point` (e.g. the secondary for interior L1/L2 branches).
- class `Bridge`: Two-impulse transfer from W^u(A) to W^s(B) across a section gap. Fields: `x_dep`, `v_dep`, `x_arr`, `t_transfer`, `dv1`, `dv2`, `params`.
  - `dv`
- `bridge(Wu: Manifold, Ws: Manifold, k_u=1, k_s=1, T_guess=None, maxiter=400)`: Close a spatial connection whose section traces do not intersect with two impulses: start from the closest (y, z) pair of crossings, then minimise \|dv1\| + \|dv2\| over (tau\_a, t\_a, tau\_b, t\_b, T) with Nelder-Mead; the transfer arc is found by single shooting on the departure velocity. RuntimeError if a manifold does not reach the section or no arc is found.
- `homoclinic(po: PeriodicOrbit, *, branch: int=1, k_u: int=1, k_s: int=1, section_x: float | None=None, planar: bool=True, n: int=160, eps_km: float=50.0, t_max: float=12.0, tol: float=1e-10)`: Homoclinic connections ``po -> po`` returning to the same periodic orbit.
- `connect_orbits(po_a: PeriodicOrbit, po_b: PeriodicOrbit, *, branch_u: int=1, branch_s: int=-1, section_kind: str='x', section_value: float | None=None, k_u: int=1, k_s: int=1, n: int=160, eps_km: float=50.0, t_max: float=12.0, planar: bool=True, tol: float=1e-10)`: Connect arbitrary ``po_a -> po_b`` (homoclinic if ``po_a is po_b``, heteroclinic if same Jacobi energy, or minimum-Δv bridge if energies differ) on an arbitrary Poincaré section (``'x'``, ``'y'``, ``'r'``, ``'apsis'``).

### `halo.cr3bp_advanced`

Differential correction and pseudo-arclength continuation with every step kept. [Source](../../src/halo/cr3bp_advanced.py)

- `jacobi_integral_profile(model: CR3BP, t_tu: np.ndarray, states: np.ndarray)`: Jacobi constant C(t) = 2Ω(r) − ‖v‖² and its change from the start.
- `hill_radius(m: CR3BP)`: Hill radius of the smaller primary in length units: the size of the orbits about L1 and L2.
- `differential_correction_trace(system: str='earth-moon', family: str='L1_halo', *, dx: float=-0.02, dvy: float=0.05, max_iter: int=12, tol: float=1e-11, guess=None)`: Newton's method from a disturbed guess to a symmetric periodic orbit, with every iteration kept.
- `multiple_shooting_steps(system: str='earth-moon', family: str='L2_halo', *, arcs: int=5, error_km: float=1000.0, max_iter: int=15, tol: float=1e-09, seed: int=7)`: Newton's method for a periodic orbit cut into arcs of the same duration, with every iteration kept.
- `pseudo_arclength_continuation_demo(system: str='earth-moon', family: str='L1_halo', *, n_steps: int=14, ds: float=0.25)`: Pseudo-arclength continuation of a family towards larger orbits, with the prediction of every step kept.

### `halo.discovery`

Discovery of planar symmetric periodic orbits and cyclers in any CR3BP. [Source](../../src/halo/discovery.py)

- class `System`: What the search needs to know about a CR3BP. Fields: `model`, `xL`, `C_L`, `r1`, `r2`.
  - `mu`
  - `hill`
- `system_data(model: CR3BP)`
- `energy_ladder(sys: System, n=10, lo=0.03, hi=0.45)`: Jacobi constants below C(L1), at equal fractions of C(L1) - 3: the gap scales with mu^(2/3), so one ladder covers every mass ratio.
- `default_half_period(sys: System)`: Longest half-period searched \[TU\]: the rotating-frame drift of an orbit just inside the secondary's takes about mu^(-1/3) time units.
- class `SymOrbit`: A planar symmetric periodic orbit with what the pages show about it. Fields: `model`, `x0`, `vy0`, `half`, `C`, `k1`, `k2`, `r1`, `r2`, `ext`, `w1`, `w2`, `nu`, `nu_z`, `d1`, `d2`, `impact`, `defect`, `x1`, `tag`.
  - `period`
  - `period_days`
  - `state`
  - `stable`
  - `altitude2_km`
  - `altitude1_km`
  - `prograde`
  - `is_cycler`: Goes round both bodies without leaving through L2.
  - `klass`
  - `kind`: Plain description from the winding numbers and crossings.
  - `orbit()`
  - `path(n=1200, periods=1)`: (t, states) of the whole orbit. The second half is the mirror image of the first, so the curve closes even when the orbit is very unstable.
- `speed2(mu, x, C)`: ydot^2 of a perpendicular crossing at x with Jacobi constant C (planar).
- `inverse_stm(phi)`: Symplectic inverse (canonical momenta of the rotating frame).
- `measure(sys: System, x0, vy0, half)`: Everything about the symmetric orbit (x0, vy0, T/2) from its first half.
- `solve_at_energy(sys: System, x0, C, half, sgn, tol=1e-11, maxiter=14)`: Newton on (x0, T/2) at fixed C for y = vx = 0 at T/2. None if it fails.
- `scan_line(sys: System, C, x_range, sgn, *, n=2000, t_max=10.0, kmax=24, end=(-np.inf, np.inf), bisect=13, log=False)`: Symmetric orbits starting perpendicularly in x\_range at Jacobi constant C with ydot of sign sgn, whose next perpendicular crossing lies in `end`. Returns \[(x0, vy0, T/2), ...\].
- `ross_benchmark(klass: tuple[int, int]=(3, 1))`: A locally continued planar-stable example (nu near zero) in the paper's own constants.
- `find_cyclers(model: CR3BP, *, C=None, n_C=8, klass=None, kmax=(4, 4), n=3000, t_max=None, prograde=True, allow_impact=False, progress=print, cancel=lambda: False)`: Symmetric cyclers between the two bodies through the L1 neck, over a ladder of Jacobi constants below C(L1) (or the values in `C`).
- `resonance_energies(sys: System, p, q, n=10, reach=3.0)`: Jacobi constants of the two-body p:q ellipses (p revolutions of the spacecraft in q of the secondary) that come within `reach` Hill radii of the secondary's orbit and stay above the primary.
- `find_resonant(model: CR3BP, p: int, q: int, *, n_e=14, n=240, reach=3.0, d2_max=None, width=0.06, allow_impact=False, progress=print, cancel=lambda: False)`: Symmetric p:q resonant orbits of the CR3BP: p revolutions about the primary in about q revolutions of the secondary. The two-body ellipses give where each orbit crosses the x-axis perpendicularly (periapsis or apoapsis, towards or away from the secondary); the CR3BP is scanned in a strip around those points at the same Jacobi constant.
- `discover(model: CR3BP, *, C=None, n_C=10, C_range=None, n=1500, t_max=8.0, kmax=8, region='all', allow_impact=False, progress=print, cancel=lambda: False)`: Planar symmetric periodic orbits of any kind: scan of the whole x-axis (both directions) at each Jacobi constant.
- class `SymFamily` Fields: `model`, `members`, `seed`, `ends`, `marks`, `windows`.
  - `arr(name)`
- `follow(seed: SymOrbit, *, n=120, ds=0.0002, ds_max=0.004, ds_min=1e-11, keep_class=True, C_lim=None, d_nu=0.5, progress=lambda *_: None, cancel=lambda: False)`: Pseudo-arclength continuation of a planar symmetric orbit in both directions, up to n members each way. Stops at a body surface, when the cycler class changes (keep\_class), outside C\_lim, or when the step underflows. Stability changes are refined (marks, windows).
- `group(orbits, fams)`: Index of the family (in fams) each found orbit lies on, or -1.
- `vertical_branches(fam: SymFamily, *, n=60, kick=0.001, progress=lambda *_: None)`: Three-dimensional families at the vertical-critical members (nu\_z = +1) of a planar family: one symmetric about the x-z plane (halo-like) and one about the x-axis (axial-like) per member. Returns cr3bp.OrbitFamily list.
- `inertial(T, X, mu, center='primary')`: Rotating states as inertial positions about a body (frames coincide at t = 0).
- `classify_novelty(orb: SymOrbit, sigs: list | None=None, *, c_tol: float=0.002, t_tol: float=0.05)`: Return ``'Known JPL (<family>)'`` if close to the bundled JPL subset, else ``'Novel / unclassified'``.
- `deduplicate_orbits(orbits: list[SymOrbit], *, c_tol: float=0.0001, t_tol: float=0.001, x_tol: float=0.001)`: Remove duplicate periodic orbits up to (C, period, x0) tolerance.
- `score_orbit_suitability(orb: SymOrbit, preset_name: str='')`: Compute a 0–100 plain-English mission suitability scorecard for ``orb``.
- `discover_spatial_xz(model: CR3BP, x_grid, z_val: float, C: float, *, t_max: float=4.0)`: Scan initial ``(x, 0, z, 0, vy, 0)`` states for 3D ``xz``-symmetric periodic orbits (e.g. halo and butterfly seeds) crossing ``y = 0`` with ``vx ≈ 0`` and ``vz ≈ 0``.
- `export_catalog(orbits: list[SymOrbit], path, fmt: str='csv')`: Export discovered orbits to CSV, JSON, or LaTeX table.

### `halo.families`

Search known periodic-orbit families against mission requirements. [Source](../../src/halo/families.py)

- class `OrbitRequirements`: Filter and ranking criteria for ``search``. Fields: `period_days`, `primary_peri_alt_km`, `secondary_peri_alt_km`, `jacobi`, `max_stability`, `kinds`, `points`, `weights`.
- `characterise(po: cr3bp.PeriodicOrbit, *, n_samples: int=2000)`: Period, Jacobi, stability, primary / secondary periapsis altitudes.
- `search(model: CR3BP, req: OrbitRequirements, *, n_local: int=40, every: int=100, limit: int=20, progress=None)`: Scan every family named in ``req.kinds`` (× ``req.points`` for the collinear families) and return the members that pass the filters. Members with any ``nan`` altitude are rejected when the corresponding band is enabled (not None/None).
- `collect(out: list[dict], po: cr3bp.PeriodicOrbit, req: OrbitRequirements, family_name: str, kind_label: str, index: int)`

### `halo.special_orbits`

Families of the Earth-Moon problem that are stored with their initial states. [Source](../../src/halo/special_orbits.py)

- `load()`: {key: entry}, by the point that the families belong to.
- `entry(key: str)`
- `names(point: str | None=None, *, periodic: bool=False)`: Keys of the families, all of them or those about one point.
- `title(key: str)`: Name with the point: “L2 butterfly (P2HO1)”.
- `model()`
- `orbit(key: str, member: int | None=None, *, n: int=1600)`: One member of a family, propagated over its period (or over some turns of a torus).
- `family_curve(key: str)`: Jacobi constant and period \[days\] of the members.
- `family(key: str)`: The stored members of a family as a `cr3bp.OrbitFamily`: manifolds, stability and the ephemeris model work on it.

### `halo.poincare`

Poincaré maps of the planar circular restricted three-body problem, and the resonant orbits on them. [Source](../../src/halo/poincare.py)

- `coordinates(model: CR3BP, kind: str, states)`: (u, v) of states on the section: x and ẋ on the line, or the direction of the periapsis from the smaller body \[°\] and the semi-major axis of the ellipse about the larger body \[LU\].
- `state_at(model: CR3BP, kind: str, u, v, C: float, *, apoapsis=False)`: States (n, 6) at the points (u, v) of the section with Jacobi constant C; NaN where there is none. apoapsis=True gives the farthest point of the ellipse with these numbers instead of the closest one.
- class `Map` Fields: `model`, `C`, `kind`, `seeds`, `u`, `v`, `growth`, `ended`.
  - `regular`
- `limits(model: CR3BP, C: float, kind: str)`: Region of the section where the orbits start: ((u0, u1), (v0, v1)).
- `follow(model: CR3BP, kind: str, x0, crossings: int, *, t_max: float | None=None, tol=1e-11, growth=False)`: Section points of the orbits that start at the states x0: lists u, v, t, and why each one ended (see Map.ended). The start itself is not among the points.
- `compute(model: CR3BP, C: float, kind: str='periapsis', *, orbits: int=90, crossings: int=300, seed: int=1, box=None)`: The map at Jacobi constant C from `orbits` orbits that start all over the section, or inside box ((u0, u1), (v0, v1)), each followed for `crossings` crossings.
- `resonant_axis(model: CR3BP, p: int, q: int)`: Semi-major axis \[LU\] of an ellipse with p revolutions while the smaller body makes q.
- class `ResonantOrbit` Fields: `orbit`, `p`, `q`, `nu`.
  - `stable`
  - `C`
- `resonant_orbits(model: CR3BP, C: float, p: int, q: int, *, width: float=0.06, n: int=61)`: The symmetric p:q orbits of Jacobi constant C, the stable ones first.
- `section_points(orbit: PeriodicOrbit, kind: str)`: (u, v) of the crossings of a periodic orbit with the section, once each.
- `manifold(res: ResonantOrbit, kind: str, *, n: int=300, eps: float=0.0001, extra: int=6)`: The unstable manifold of an unstable resonant orbit on the section: (u, v) of its points.
- `mirror(kind: str, u, v)`: The stable manifold from the unstable one: the motion is the same seen in a mirror, y to −y, with the time reversed.

### `halo.solvers`

Correction and continuation. [Source](../../src/halo/solvers.py)

- class `NewtonResult` Fields: `x`, `converged`, `iterations`, `residuals`, `jac`.
- `newton(fun: Callable, x0, tol: float=1e-10, maxiter: int=30, line_search: bool=True, max_step: float | None=None, verbose: bool=False)`: Solve F(X) = 0 where fun(X) returns (F, DF).
- `null_vector(J)`: Unit null vector of an (n-1) x n Jacobian.
- class `Family` Fields: `members`, `params`, `jacobians`, `steps`.
- `continuation(fun: Callable, x0, *, n: int=100, ds: float=0.001, ds_min: float=1e-07, ds_max: float=0.05, direction=None, mode: str='pseudo-arclength', param_index: int | None=None, tol: float=1e-10, stop: Callable | None=None, record: Callable | None=None, target_iters: int=4, verbose=False)`: Follow the solution curve of F(X) = 0 (dim F = dim X - 1).
- class `ReducedResult` Fields: `x`, `fun`, `multipliers`, `nit`, `success`, `message`.
- `reduced_newton(fun, con, curvature, x0, lo, hi, *, gain=1e-09, maxiter=150, radius=0.01, tol=1e-10)`: Minimise f(x) with c(x) = 0 and lo \<= x \<= hi when the constraints leave few freedoms (a chain of arcs has hundreds of variables and about ten freedoms).

### `halo.shooting`

One multiple-shooting corrector for every model, and the transition of a solution into a higher-fidelity model. [Source](../../src/halo/shooting.py)

- class `ShootingResult` Fields: `states`, `epochs`, `durations`, `converged`, `residuals`, `dv`, `model`, `iterations`, `info`.
  - `total_dv`
  - `to_trajectory(n=200, scenario='multiple-shooting')`
- class `MultipleShooting`
  - `pack(x, T, t)`
  - `unpack(X)`
  - `n_free`
  - `propagate_arcs(X, stm=True)`
  - `prepare(Xs)`: Integrate the arcs of several X in one parallel call, each different arc once, for the next propagate\_arcs(X).
  - `residual(X, want_jac=True)`
  - `continuity_rows()`: First residual row of the continuity block ending at each interior node k.
  - `velocity_jumps(X, b=None)`
  - `trust_box(X0, trust)`: Bounds (lo, hi) around X0 for trust = (d\_state, d\_duration\_fraction, d\_epoch).
  - `solve(mode='feasibility', tol=1e-10, maxiter=40, verbose=False, max_step=None, objective='sumsq', extra_cost=None, ineq=(), nlp='slsqp', trust=None, eq=(), param=None, smooth=0.0, gain=1e-09)`: objective (min-dv): 'sumsq' minimises sum \|dv\|^2 (smooth, reaches zero-Delta-v solutions reliably); 'sum' minimises sum \|dv\|, or sum sqrt(\|dv\|^2 + smooth^2) - smooth, which has no corner at dv = 0. extra\_cost(X, b) -\> (value, gradient) adds terms such as an insertion burn (b: arcs propagated with STMs); ineq is a list of SciPy inequality constraints (dicts with fun, jac). trust = (d\_state, d\_duration\_fraction, d\_epoch) bounds the NLP variables around the start point (trust-constr). param (with nlp='reduced', halo.solvers. reduced\_newton): a reparameterisation with attributes p0, lo, hi (finite box) and methods to\_X(P), jac(P) -\> dX/dP; the minimisation then runs over P, e.g. flyby nodes given by (v\_inf, r\_p, B-plane angle) instead of Cartesian states (halo.refine.FlybyChart), until less than `gain` is to be had.
- `patch_points(model: Model, x0, t0, tf, n: int)`: Evenly spaced patch points along one propagated arc.
- `cr3bp_to_ephemeris(cr3bp: CR3BP, eph: EphemerisNBody, x_syn, tau, et0: float, p1: str | None=None, p2: str | None=None, tstar: float | None=None)`: Map CR3BP synodic states at nondimensional times tau to the ephemeris model: epochs et = et0 + tau T\*, states re-expressed in the inertial frame with the instantaneous primaries' positions (rotating basis) and their instantaneous distance (length unit). T\* is `tstar` \[s\], by default the inverse of the mean motion of the primaries (ephemeris\_system.time\_unit). Returns (states, model times).
- `ephemeris_to_synodic(eph: EphemerisNBody, x, t, p1='EARTH', p2='MOON')`: Inverse map for plotting an ephemeris solution in the rotating frame.
- `transition(cr3bp: CR3BP, x0_syn, period: float, revs: int, et0: float, *, bodies=('MOON', 'SUN'), center=None, patches_per_rev: int=8, eph: EphemerisNBody | None=None, homotopy: list | None=None, verbose=False, tol=1e-09, tstar: float | None=None)`: Move a CR3BP (periodic) solution into the ephemeris model.
- `epoch_scan(cr3bp, x0_syn, period, revs, epochs, **kw)`: Run the transition for each candidate epoch; report convergence and the maximum position departure from the CR3BP baseline (km).
- `transition_path(cr3bp: CR3BP, segments, et0: float, *, bodies=('MOON', 'SUN'), center=None, patch_spacing: float=0.25, dv_times=(), eph: EphemerisNBody | None=None, homotopy: list | None=None, tol=1e-09, verbose=False, tstar: float | None=None)`: Move any CR3BP path (a list of (x0, t0, tf) arcs in synodic units, e.g. the two manifold arcs of a connection, consecutive in time) into the ephemeris model. Patch points every `patch_spacing` TU; impulses allowed at patch points nearest to the CR3BP times in dv\_times. Epochs are et0 + tau T\*; first epoch fixed, everything else free. `homotopy` and `tstar` as in `transition`.

### `halo.station_keeping`

What it costs to stay on a periodic orbit: many simulated flights with navigation and burn errors. [Source](../../src/halo/station_keeping.py)

- `start(orbit)`: State where the orbit crosses the xz plane at a right angle, on the side far from the smaller body.
- `suggested_burns(orbit)`: Burns per revolution: one where errors grow slowly, one at each crossing of the xz plane otherwise.
- `suggested_look_ahead(orbit)`: Revolutions ahead to aim: as long as errors grow less than 1000 times, at least one, at most 6.5.
- `aim(model, x, ahead, direction, T, *, before=(), stepwise=False, tol_ms=0.001, rounds=12)`: The smallest burn from each state that gives no velocity along x at the crossing near the time `ahead`.
- `simulate(orbit, *, look_ahead=None, burns_per_rev=None, position_km=1.0, velocity_cms=1.0, burn_percent=1.0, burn_cms=0.0, smallest_cms=0.0, days=None, trials=100, estimated=True, limit_km=None, seed=0, progress=None, cancel=None)`: Cost of staying on `orbit`, in m/s per year.
- `compare(orbit, looks=LOOK_AHEAD, *, progress=None, cancel=None, **kw)`: `simulate` for several look-ahead times: \[(look\_ahead, mean, 95 % interval of the mean, trials that stayed)\].

### `halo.cyclers`

Earth-Moon cycler trajectories: p:q resonant periodic orbits in the CR3BP, loaded from the JPL Three-Body Periodic Orbits catalogue and characterised for mission design. [Source](../../src/halo/cyclers.py)

- `list_resonances()`: (p, q) pairs expected on the JPL catalogue (one Earth-Moon branch each).
- `cycler_family(model: CR3BP, p: int, q: int, every: int=50)`: JPL catalogue p:q resonant family, subsampled by ``every``.
- `characterise(po: cr3bp.PeriodicOrbit, *, n_samples: int=4000)`: Perigees to Earth and perilunes to the Moon within one period.
- class `CyclerRequirements`: Filter and ranking criteria for ``search``. Fields: `perigee_alt_km`, `perilune_alt_km`, `period_days`, `max_stability`, `weights`.
- `search(model: CR3BP, req: CyclerRequirements, resonances: Iterable[tuple[int, int]] | None=None, every: int=100, limit: int=20, progress=None)`: Scan JPL resonant families and return the members that match the requirements, ranked by ``_score`` (lower is better).
- `taxi_dv_kms(body: str, alt_km: float, vinf_kms: float)`: Hyperbolic escape/capture taxi Δv \[km/s\] from circular parking orbit at ``alt_km``.
- `interplanetary_cycler(kind: str='aldrin', *, dep_utc: str='2028-10-01T00:00:00', h_origin_km: float=200.0, h_dest_km: float=400.0)`: Characterize an interplanetary cycler with Lambert-checked transit geometry, synodic cadence, encounter v∞, and hyperbolic taxi Δv.
- `fleet_and_breakeven(cycler_info: dict, *, habitat_mass_t: float=30.0, taxi_mass_t: float=10.0, isp_s: float=380.0, n_missions: int=8, disposable_dv_kms: float=3.8, sk_dv_kms_per_cycle: float=0.08)`: Compare cumulative IMLEO of a reusable cycler fleet vs disposable transit habitats.

### `halo.cycler_study`

Local experiments from Ross & Roberts-Tsoukkas, Phys. Rev. E 114 L052201 (2026), Table I. https://doi.org/10.1103/6jy8-bls1 [Source](../../src/halo/cycler_study.py)

- `model(mu)`
- `printed(index)`
- `correct(mu, initial, klass)`: Continue at fixed primary-relative x. Solve y = vx = 0 at half period.
- `track(index, target, n, progress, cancel)`
- `islands(index, span, progress, cancel)`: Sample neighbouring starts on the downward y=0 section at fixed C.

### `halo.orbit_metrics`

Numbers that help to choose an orbit for a mission, the same for every periodic orbit. [Source](../../src/halo/orbit_metrics.py)

- `metrics(po, n: int=6000)`: Period, stability, distances and visibility of a `cr3bp.PeriodicOrbit`, sampled at equal times.

### `halo.own_trajectory`

A trajectory from a file: a CCSDS OEM or a table of states, in any frame, against Halo's models. [Source](../../src/halo/own_trajectory.py)

- class `Own`: A trajectory read from a file: states x (n, 6) \[km, km/s\] at et (n,), relative to frame.centre. Fields: `et`, `x`, `frame`, `name`, `source`, `starts`, `notes`.
  - `days`
  - `view(frame)`: The states in another frame: units of the pair for a synodic one, km and km/s otherwise.
  - `thin(n=3000)`: At most about n points, with the ends of the segments.
- `read_oem(path)`: All segments of a CCSDS OEM (text form), relative to the centre of the first one.
- class `Table`: The numbers of a text file and what its header says about them. Fields: `name`, `columns`, `times`, `x`, `time`, `length`, `frame`, `scale`.
  - `velocities`
- `look(path)`: The columns of a table of states (.csv, .txt), and an initial guess of its units from the header.
- `read_table(path, *, frame=None, time=None, length=None, epoch='2028-03-01', scale=None)`: A trajectory from a table of states. What is not given is taken from the header (`look`).
- `read(path, **options)`: An OEM or a table, whichever the file is.
- `is_oem(path)`
- `write(own: Own, path, frame=None)`: The trajectory in another frame: a CCSDS OEM when the name ends in .oem (axes that do not turn), otherwise a table.
- `bodies_near(own: Own, frame, reach=1.5)`: Positions (n, 3) in another frame of the Sun, the Moon and the planets that come close to the trajectory, or belong to the frame. `reach` is in half sizes of the trajectory.
- `length_unit(own: Own, frame)`: Kilometres in one unit of length of a frame, in the middle of the trajectory.
- class `Flight`: The start of the file flown with one of Halo's models, at the times of the file. Fields: `key`, `name`, `x`, `km`, `ms`.
- `models_for(own: Own, j2=None)`: \[(key, name)\] of the models that suit the file; the pair of the circular problem comes from where the trajectory is. The oblateness J2 of the Earth is used when it makes the last model follow the file better (j2=None), always, or never.
- `has_j2(own: Own)`: Whether the file was flown with the oblateness of the Earth: the pieces on which it makes the largest difference decide.
- `pair_for(own: Own)`
- `compare(own: Own, *, start=0, days=None, j2=None, burns=())`: The state number `start` of the file flown with each model of `models_for`, for `days` (None: to the end).
- class `Burn` Fields: `et`, `dv`, `first`, `last`, `gap_km`.
  - `size`
- `intervals(own: Own, *, j2=None)`: From each point of the file to the next with every model: how well the file follows gravity, and its burns.

### `halo.model_change`

A trajectory taken into another dynamical model: the trajectory of that model which is nearest to it. [Source](../../src/halo/model_change.py)

- `choices(own)`: {model: "" or the reason why it does not suit this trajectory}.
- `model_for(own, key, j2=None)`: The model `key` on the dates of the trajectory, with the way in (`enter`), out (`leave`) and its time (`time`).
- `cut(model, X, t, keep=(), growth=GROWTH, most=MOST)`: Which of the states X (n, 6) at the times t begin an arc. Along an arc the largest singular value of the state-transition matrix stays below `growth`; the points `keep` always begin one. With more than `most` arcs the limit is raised.
- `nearest(model, Z0, t0, free=(), *, tol=1e-11, most=60, progress=None, cancel=lambda: False)`: The states Z (K + 1, 6) and times t (K + 1,) which make a trajectory of the model and are nearest to Z0, t0, in units of the model: \|Z - Z0\|^2 + \|t - t0\|^2 is least.
- class `Result`: A trajectory of another model, at the times of the file. Fields: `key`, `name`, `own`, `model`, `x`, `km`, `ms`, `converged`, `starts`, `nodes`, `times`, `gap_km`, `gap_ms`, `before_km`, `before_ms`, `history`, `distance`, `burns`, `old_burns`.
  - `trajectory()`: The new trajectory as one that can be compared, turned into other frames, written, or taken into the next model.
- `refine(own, key, *, burns=None, follows=None, growth=GROWTH, j2=None, progress=None, cancel=lambda: False)`: The trajectory of the model `key` (one of NAMES) that is nearest to a trajectory from a file (own\_trajectory.Own).

## Invariant manifolds

The equations are in [chapter 4](04-manifolds.md).

### `halo.manifold_links`

Connections between libration-point orbits along their invariant manifolds. [Source](../../src/halo/manifold_links.py)

- `lyapunov(model: CR3BP, L: str, *, ax_km: float | None=None, C: float | None=None, n: int=60)`: Planar Lyapunov orbit about ``L`` ("L1" or "L2"): the family member with x-amplitude nearest ``ax_km``, or the one at Jacobi constant ``C`` (re-corrected at that energy).
- `family(model: CR3BP, L: str, kind: str='Lyapunov', n: int=60)`: Orbit family about ``L`` ("L1" or "L2"): "Lyapunov" (planar), "halo (north)", "halo (south)", "vertical" (vertical Lyapunov), "axial", or "far halo (north / south)": the halo family beyond its last turning point of the Jacobi constant, towards the near-rectilinear orbits.
- `member(fam, fraction: float)`: Family member at ``fraction`` (0: smallest, 1: largest kept) of the family.
- `common_jacobi(fam_a, fam_b, fraction: float)`: Jacobi constant at ``fraction`` of the range where both families exist (0: the smallest orbits, highest constant).
- `is_planar(po)`
- `libration_point(po)`: "L1" or "L2": the collinear point the planar orbit surrounds.
- `branch_into(po, stable: bool, realm: str)`: Sign of the manifold branch of ``po`` that lies in ``realm``: "secondary" (between L1 and L2), "primary" (inside L1) or "outside" (beyond L2). The side is read from where short arcs of each branch go.
- `connect(po_a, po_b=None, *, realm: str='secondary', max_crossings: int=2, n: int=240, t_max: float | None=None, eps_km: float | None=None, tol: float=1e-10, max_per_pair: int=8)`: Connections from ``po_a`` to ``po_b`` in one CR3BP; ``po_b=None`` (or the same orbit) asks for homoclinic ones. Planar orbits of one Jacobi constant give natural (zero-manoeuvre) connections; spatial orbits, and planar orbits of different Jacobi constants, give connections continuous in position with a manoeuvre ``dv`` at the section, smallest first.
- `scan_energy(fam_a, fam_b=None, *, realm: str='secondary', steps: int=10, refine: bool=True, exact: bool=True, progress=None, **kw)`: Smallest connection manoeuvre against the Jacobi constant.
- `natural(fam_a, fam_b, start, *, tol: float=1e-09, max_nfev: int=60)`: Manoeuvre-free connection near ``start`` (a connection from ``connect`` between members of ``fam_a`` and ``fam_b`` at one energy, with a manoeuvre), found by also varying the Jacobi constant.
- `tube_arcs(W, n_traj: int=40, samples: int=200, crossing: int=1, cut=None)`: Trajectories of a manifold for drawing: ``n_traj`` arcs from the orbit to their ``crossing``-th section point (to the end of the propagation where there is none). ``cut``: the (t, x) of that crossing from ``connect``'s ``cuts``, where the section keeps only some crossings. List of (samples, 6) arrays.
- `shared_body(m1: CR3BP, m2: CR3BP)`: (name, index in m1, index in m2) of the body the two systems share, or None. Index 0 is the larger primary, 1 the smaller.
- `connect_systems(po_a, po_b, *, n: int=48, samples: int=700, revolutions: float=1.6, eps_km: float | None=None)`: Cheapest patch between the unstable tube of ``po_a`` and the stable tube of ``po_b`` when the two orbits belong to different CR3BP systems that share a body (see the module text for the model).
- `inertial_view(res: dict)`: The result of ``connect_systems`` in one inertial frame centred on the shared body, time zero at the patch, x axis along system A's line of primaries at that time. Returns tube\_a, tube\_b ((n, samples, 3) \[km\]), arc\_a, arc\_b (the transfer: A to the patch, the patch to B) and patch.
- `split_name(name: str)`: "L1 halo (north)" -\> ("L1", "halo (north)").
- `search(system: str='earth-moon', orbit_a: str='L1 Lyapunov', orbit_b: str | None='L2 Lyapunov', size: float=0.15, size_b: float | None=None, realm: str='secondary', scan: bool=False, n: int=160, max_crossings: int=2, progress=None)`: Connections in one system from named orbits (the page's computation).
- `search_systems(system_a: str, system_b: str, orbit_a: str='L2 Lyapunov', orbit_b: str='L2 Lyapunov', size: float=0.15, size_b: float | None=None, n: int=48, revolutions: float=1.6, progress=None)`: Patched connection between named orbits of two systems that share a body. Returns dict(res \[``connect_systems`` result\], po\_a, po\_b, names).

### `halo.manifold_steps`

The invariant manifold of a periodic orbit, one step at a time, with every number on the way. [Source](../../src/halo/manifold_steps.py)

- `build(po, *, stable=False, realm='secondary', eps_km=None, n=72, phase=0.25, samples=240)`: Everything between the orbit and the points of its manifold on a section.

### `halo.oterma`

Comet 39P/Oterma: its passages from outside Jupiter's orbit to the inside (1937) and back (1963), real and in the three-body problem. [Source](../../src/halo/oterma.py)

- `et_of(year)`: TDB seconds past J2000 of a decimal (Julian) year.
- `date_of(year)`: A decimal year as year and month.
- `model()`
- `to_rotating(X, J, mu)`: Heliocentric states X \[km, km/s\] in units of the Sun-Jupiter problem, with the distance and the turning rate of Jupiter's state J at the same date. Then Jupiter is always at (1 - mu, 0, 0), although its real distance changes.
- `real(year)`: States of the comet in the rotating frame, in the units of the three-body problem.
- `fit()`
- `three_body(year, x0=None, epoch=None)`: States of the three-body trajectory at these years.
- `period_ratio(x)`: Period of the orbit about the Sun divided by that of Jupiter, from rotating states: P/P\_J = a^(3/2) with the distance of Jupiter as unit (and the mass of the Sun, 1 - mu, instead of the total). Infinite when the orbit is open.
- `real_period_ratio(year)`: The same for the real comet, from its velocity about the Sun and the mean period of Jupiter.
- `about_the_sun(year, x)`: Rotating states seen from the Sun in axes that do not turn: positions in the ecliptic, in units of the Sun-Jupiter distance.
- `gates()`: The Lyapunov orbits about L1 and L2 with the Jacobi constant of `three_body`, and arcs of their tubes: dict L1, L2 -\> dict(orbit (n, 6), stable \[arcs\], unstable \[arcs\]) on the side away from Jupiter.
- `distance_to_jupiter(x)`: In units of the distance between the Sun and Jupiter.
- `approaches(x, years, below=0.12)`: \[(year, distance)\] of the close passages by Jupiter; distance in units of the Sun-Jupiter distance.
- `summary()`: The numbers of the page: both passages, period ratios before, between and after, Jacobi constants.
- `elements(year)`: Real orbit about the Sun at one date, as the Tisserand parameter needs it: a in units of Jupiter's a, e, and the inclination to Jupiter's orbit \[rad\].

## Tori

The equations are in [chapter 5](05-tori.md).

### `halo.tori`

Quasi-periodic invariant tori (2-D) of the CR3BP by the GMOS method (Gomez and Mondelo 2001; Olikara and Scheeres 2012), and by solving the invariance equation on the whole torus (solve\_surface; Schilder, Osinga and Vogt 2005; Baresi, Olikara and Scheeres 2018), and by the phased form of GMOS, which finds the torus of a given frequency and energy from a given point on it (solve\_phased; Henry and Scheeres 2024). [Source](../../src/halo/tori.py)

- `fourier_ops(N: int, rho: float)`: Rotation Q(rho), dQ/drho and the angular derivative D on N samples.
- class `InvariantCircle` Fields: `model`, `U`, `T`, `rho`, `residual`.
  - `N`
  - `jacobi`
  - `amplitude`: Largest position distance of the circle from its mean \[LU\].
  - `frequencies()`: (omega\_0, omega\_1) = (2 pi / T, rho / T).
  - `evaluate(theta)`: Trigonometric interpolation of the circle at angles theta.
  - `invariance_error(n_test=64)`: Max distance between phi\_T(u(theta)) and u(theta + rho) off the grid.
  - `surface(n_theta=40, n_t=60)`: Torus points (n\_theta, n\_t, 6) for plotting.
- `solve_circle(model: CR3BP, U0, T0, rho0, *, C=None, fix_T=True, Uref=None, tol=1e-10, maxiter=30, verbose=False, condition='jacobi')`: Correct an invariant-circle guess at Jacobi constant C (default: mean of U0), or with condition='amplitude' at the guess's mean squared position distance from its centre (C then follows from the solution), or with 'jacobi+amplitude' at both (use with fix\_T=False: a torus of given energy and size, T follows).
- `center_mode(po: PeriodicOrbit, mode: str='max')`: Rotation angle alpha and complex eigenvector of a centre (unit-modulus, non-trivial) eigenvalue pair of the monodromy. mode 'max': the pair with the largest imaginary part; 'vertical' / 'planar': the pair whose eigenvector lies mostly out of / in the xy plane (planar orbits such as DROs and Lyapunov orbits have one of each).
- `circle_guess(po: PeriodicOrbit, amplitude: float, N: int=25, mode: str='max')`: Linearised invariant circle u(theta) = x0 + K Re(w e^{i theta}) with K such that the position amplitude is `amplitude` (LU).
- `torus_family(po: PeriodicOrbit, amplitudes, N: int=25, fix_T=True, verbose=False, mode: str='max', condition: str='jacobi', max_halvings: int=0, C: float | None=None)`: Natural-parameter family of tori around po at fixed stroboscopic time T = period: for each amplitude (largest position distance from the centre, LU), the guess is scaled from the previous member's shape and corrected.
- `linear_circles(po: PeriodicOrbit, amplitude: float, N: int=25, segments: int=8, mode: str='max')`: (circles (segments, N, 6), rotation angle) from the linear motion about the orbit: at the time t\_j they are x(t\_j) + K Re(Phi(t\_j) w exp(i theta)), with K such that the first is `amplitude` (LU) from its centre.
- `solve_pieces(model, U, T, rho, *, amp2, C, tol=1e-10, maxiter=25)`: Newton's method for circles given at `segments` times of one period, at a given mean squared size and Jacobi constant. Returns (InvariantCircle, circles, history of the largest gap).
- class `TorusSurface`: States u(theta0, theta1) on a grid (N0, N1, 6), with u\_theta0 w0 + u\_theta1 w1 = f(u). Fields: `model`, `U`, `w0`, `w1`, `residual`.
  - `T`
  - `rho`
  - `at(theta0)`: The curves (len(theta0), N1, 6) at given values of the first angle.
  - `circles(segments=8)`: (InvariantCircle, curves at the times j T / segments), as solve\_pieces gives them.
- `solve_surface(model, U, w0, w1, *, amp2, C, tol=1e-10, maxiter=15)`: Newton's method for w0 dU/dtheta0 + w1 dU/dtheta1 = f(U) on all points of the torus together, with Fourier derivatives (Schilder, Osinga and Vogt 2005; Baresi, Olikara and Scheeres 2018). Nothing is integrated. The mean squared size and the mean Jacobi constant of the curve at theta0 = 0 are given. Returns (TorusSurface, history of the largest residual).
- `points_along(po: PeriodicOrbit, tol=1e-09, most=161)`: Points of the first angle that give the periodic orbit as a Fourier series to `tol`.
- `surface_about(po: PeriodicOrbit, amplitude: float, *, N1: int=11, mode: str='max', steps: int=4, tol: float=1e-10, between: float=1e-08, partial: bool=False, most: int=1200)`: torus\_about by solve\_surface: the same torus, found without flying anything. `most` limits the points of the grid. Returns (TorusSurface, history of the last Newton iteration).
- `torus_about(po: PeriodicOrbit, amplitude: float, *, N: int=25, segments: int=8, mode: str='max', steps: int=4, tol: float=1e-10, between: float=1e-08, partial: bool=False)`: The torus about a periodic orbit with its Jacobi constant and with the size `amplitude` (LU, largest distance from the centre in the linear motion). It is reached in steps from the linear motion; a step that fails is halved. More points are taken on the circles while the gap between the points is above `between`, up to 65. Returns (InvariantCircle, circles at the times j T / segments, history of the last Newton iteration); with partial=True the largest torus found when the size asked for is not reached.
- `mean_square(u)`: Mean squared distance of the positions of a curve from their middle: the measure of the size of a torus.
- `linear_spread(po: PeriodicOrbit, mode: str='max', N: int=25)`: Root of mean\_square of the linear curve whose largest distance from the centre is 1: it turns a size asked for into the condition.
- `at_phase(circle: InvariantCircle, U, theta0: float=0.0, theta1: float=0.0)`: The curves of the same torus with both angles advanced by theta0 (along) and theta1 (around): the map Q of Henry and Scheeres (2024), Eq. 22, flown from the last of the curves U (M, N, 6) before the angle. Curve k of the result is met k T/M after the first, and its first point has the angles (theta0 + 2 pi k/M, theta1 + rho k/M).
- `solve_phased(circle: InvariantCircle, U, w1: float, *, C: float | None=None, theta=(0.0, 0.0), start=None, tol: float=1e-10, maxiter: int=25)`: The torus with the frequency w1 around the tube and the Jacobi constant C, on the curves that start at the angles theta (Henry and Scheeres 2024, Eqs. 13 to 26). The angles are those of the torus `circle`, `U` found before, which must be near: the new curve is the closest to the old one that a shift can give. start: (curves, T, rho) for Newton's method. Returns (InvariantCircle, curves, history of the largest gap, (dU, dT, drho)): the last is the derivative of the first curve, of T and of rho with respect to w1 (their Eqs. 38 to 43).
- `phased_about(po: PeriodicOrbit, amplitude: float, *, theta=(0.0, 0.0), N: int=25, segments: int=8, mode: str='max', tol: float=1e-10, between: float=1e-08, partial: bool=False)`: torus\_about by solve\_phased, on the curve that starts at the angles theta. A torus of three quarters of the size (GMOS) is the reference for the angles. The frequency that belongs to the size asked for follows from Newton's method with the derivative of the torus with respect to its frequency. Returns (InvariantCircle, curves, history, info); info has the reference, the frequencies tried, the derivative and the curve at the angles (0, 0).
- `torus_picture(circle: InvariantCircle, U, revolutions: int=40, n_theta: int=48, per_piece: int=9, *, full=False)`: Propagate the mesh and one trajectory piecewise. Optionally keep all six states and ascending section events, with time measured in units of T.
- `circle_stability(circ: InvariantCircle)`: Eigenvalues and eigenvectors of the linearised stroboscopic map on the circle, L = R(-rho) diag(Phi\_j): an invariant bundle v satisfies Phi(theta) v(theta) = lambda v(theta + rho). Each eigenvalue appears as lambda e^{i k rho} (k = Fourier shift); k = 0 gives the smooth bundle.
- `hyperbolic_bundle(circ: InvariantCircle, stable: bool)`: (lambda, V): the real stable or unstable eigenvalue of the circle map and its direction field (N, 6), position part of unit max norm.
- class `TorusManifold`: First crossings of a torus manifold with a section, sampled over the torus (theta, s): with tau = s T, the seed is phi\_tau(U(theta)) + sign eps v / \|v\_r\|, v = Phi(tau) W(theta) the bundle transported by the STM (eps fixed, as for periodic-orbit manifolds; stepping eps by Lambda^s instead leaves the linear regime when Lambda is large). Fields: `circ`, `stable`, `sign`, `eps`, `lam`, `W`, `theta`, `s`, `t`, `x`.
  - `seeds(theta, s)`
  - `crossing(theta, s, events, t_max, t_near=None)`: Section crossing of the trajectories from (theta, s): the first one, or with t\_near (scalar or per point) the one closest in time to t\_near, which keeps the crossing a continuous function of (theta, s) when an earlier grazing crossing appears or disappears.
- `torus_manifold(circ: InvariantCircle, *, stable: bool, sign: float=1.0, eps: float=0.0001, n_theta: int=40, n_s: int=12, events=None, t_max: float=8.0, W_ref=None)`: Globalise the stable or unstable manifold of an invariant circle (and so of its torus) to the first crossing of events\[0\]: seeds over the torus, theta in \[0, 2 pi) and flow time s T, s in \[0, 1), displaced by eps (LU, position) along the transported hyperbolic bundle; the stable manifold is propagated backwards. The eigenvector's sign is arbitrary, so the branch selected by `sign` can switch between neighbouring tori of a family; pass the previous member's bundle as W\_ref (any N; the circles' angles are tied by the phase conditions of the continuation) to keep the branch.
- `patched_connection(ma: TorusManifold, mb: TorusManifold, p0, events, t_max: float=8.0, maxiter: int=200, events_b=None, prematch: bool=True, t_near=None, natural: bool=False)`: Position-continuous connection between the first section crossings of two torus manifolds with the smallest velocity jump: SLSQP over p = (theta\_a, s\_a, theta\_b, s\_b), minimise \|v\_a - v\_b\|^2 subject to equal (y, z) on the section (x is fixed by it). p0: start, e.g. the phases of a periodic-orbit connection (s = tau / T). events\_b: the section for mb if it differs (e.g. a crossing direction for a backward-propagated stable manifold). prematch: first restore position continuity from p0 by least squares (trust region on the 2 position residuals), which keeps SLSQP from stepping off the branch. A local method. Returns a dict with p, the two crossing states, the position gap (LU) and dv (VU). t\_near = (t\_a, t\_b): track the crossings closest in time to these (e.g. from the previous solution of a continuation) instead of the first ones. natural: instead, solve the full match (y, z, vy, vz) by least squares (a natural connection, Delta-v -\> 0 where the two traces intersect).
- `torus_continuation(circ: InvariantCircle, *, n: int=40, ds: float=0.002, ds_max: float=0.02, direction: float=1.0, amplitude_max: float | None=None)`: Pseudo-arclength continuation of a torus family at the Jacobi constant of `circ` (T free): F = invariance, two phase conditions (reference: the first circle) and the Jacobi condition, one redundant row from energy conservation, so the solution set is a curve through the circle. Passes folds of the natural-parameter (amplitude) continuation. direction = +1 follows growing amplitude. Returns the circles along the curve.

## Interplanetary flight

The equations are in [chapter 6](06-interplanetary.md).

### `halo.mga`

Interplanetary MGA and MGA-1DSM transfers, porkchops and the Tisserand graph. [Source](../../src/halo/mga.py)

- class `Body` Fields: `name`, `mu`, `radius`, `safe_radius`.
  - `planet(name: str, safe_factor: float | None=None)`
- `kep2cart(a, e, i, raan, argp, M, mu)`: Elliptic elements (angles in rad) to Cartesian; vectorised.
- `cart2kep(r, v, mu)`: Cartesian to (a, e, i, raan, argp, true anomaly); single state.
- `jpl_lp_state(name: str, mjd2000, mu_sun=C.GM['SUN'])`: Approximate heliocentric state (km, km/s, ECLIPJ2000) from the JPL approximate elements. A documented fast approximation for broad searches.
- `spice_source(frame='ECLIPJ2000')`
- `jpl_lp_source(body, et)`: (n, 6) states: osculating velocities are fitted separately.
- class `MGAProblem`: Patched-conic MGA (powered flybys) or MGA-1DSM (unpowered flybys, one deep-space manoeuvre per leg). Epochs in MJD2000 days, durations in days, speeds in km/s. Fields: `sequence`, `t0`, `tof`, `encoding`, `vinf_free`, `vinf`, `eta`, `rp`, `arrival`, `rp_target`, `e_target`, `flyby_model`, `maxrev`, `add_vinf_dep`, `add_vinf_arr`, `ephemeris`, `mu_sun`, `bodies`, `slot`, `seg_days`, `ncoef`.
  - `table()`
  - `cfg()`
  - `bounds()`
  - `dim`
  - `fitness(X)`
  - `tof_total(X)`
  - `decode(x)`
  - `to_trajectory(x)`
- `resonant_vinf_out(vinf_in, v_planet, mu_sun, ratio, crank)`: Outgoing v\_inf for an N:M resonant return (spacecraft period = ratio \* planet period), parameterised by the crank angle. \|v\_inf\| is conserved; the pump angle follows from the required period. Returns None when the resonance is not reachable with this \|v\_inf\|.
- `body_states(body, et, frame='ECLIPJ2000')`: Heliocentric states (n, 6). body: planet name or callable(et) -\> (n, 6).
- `porkchop(dep, arr, dep_mjd, tof_days, maxrev=0, w=(1.0, 1.0), mu_sun=C.GM['SUN'], r_park=None, mu_dep=C.GM['EARTH'])`: Lambert grid over departure date x time of flight (best branch per cell under w1 \|v\_inf,dep\| + w2 \|v\_inf,arr\|). Returns dict of (n\_dep, n\_tof) arrays: vinf\_dep, vinf\_arr, c3, dv\_total (from a circular parking orbit of radius r\_park if given, else v\_inf,dep + v\_inf,arr), rev (branch index).
- `tisserand_parameter(a, e, i, a_p)`
- `tisserand_curves(planets, vinf_levels, n=181, mu_sun=C.GM['SUN'])`: Constant-v\_inf contours in (r\_p, r\_a) \[AU\] for planets on circular coplanar orbits: the spacecraft orbit after a flyby with v\_inf at pump angle alpha in \[0, pi\]. Returns {planet: \[(vinf, rp, ra, period\_days)\]}.
- `tisserand_intersections(curves, p1, p2)`: Points where contours of planets p1 and p2 cross in (rp, ra): the feasible hops of a sequence. Returns list of (vinf1, vinf2, rp, ra, period).
- `path_to_sequence(path, curves)`: Turn a Tisserand path \[(planet, vinf), ...\] into a sequence and leg TOF bounds: each hop's transfer orbit (from the contour intersection) gives a period P; leg TOF bounds are \[0.25 P, 1.25 P\] (or around k P for same-planet resonant returns).
- `bplane(vinf_in, vinf_out, mu, k_ref=(0.0, 0.0, 1.0))`: B-plane coordinates of a flyby from the incoming and outgoing v\_inf (planet-relative, km/s). S = incoming asymptote, T = S x k\_ref (normalised), R = S x T. Returns dict with \|B\|, B.T, B.R \[km\], rp \[km\] and turn angle. T is not defined for an asymptote along k\_ref: ValueError.
- `pareto_front(prob: MGAProblem, tof_caps, algo='jde', gens=800, restarts=2, seed=0, penalty=10.0)`: Delta-v versus total time of flight by the epsilon-constraint method: for each cap, minimise Delta-v + penalty \* max(0, TOF - cap) / 100 d. Returns (tof, dv, x) arrays of the non-dominated solutions.
- `sequence_search(departure, target, candidates, max_flybys, t0, tof_leg=(40.0, 1500.0), encoding='mga', gens=300, restarts=1, top=10, seed=0, **kw)`: Enumerate flyby sequences departure -\> \[candidates\]^k -\> target with k \<= max\_flybys, optimise each briefly, and return the best `top` as (sequence, dv, tof, x), cheapest first. kw go to MGAProblem.

### `halo.star`

Star search: which flybys to make, and when, without being told the route. [Source](../../src/halo/star.py)

- class `StarSpec` Fields: `departure`, `target`, `launch`, `flybys`, `max_flybys`, `tof_max`, `vinf_max`, `dv_max`, `arrival`, `rp_target`, `e_target`, `c3_price`, `altitude`, `fine`, `keep`.
- `leg_limits(a1, a2)`: Shortest and longest flight \[days\] and largest number of whole turns between two bodies, from their semi-major axes.
- `grid(a, t0, t1, fine=1.0)`: Dates \[MJD2000\] at which a body with semi-major axis a \[km\] can be met.
- class `StarSearch`
  - `lambert_legs(b1, b2, last=False)`: All arcs b1 -\> b2: (first point, second point, v-infinity out, v-infinity in), sorted by the first point.
  - `returns(b, node, vin, cost, launch=False)`: Resonant arcs from the arrivals (node, vin, cost), without a burn, and arcs that come back a little earlier or later with one burn near aphelion. Returns index of the arrival, second point, v-infinity out and in, burn, cost.
  - `run()`
- `decision_vector(row, problem)`: A row of `star_search` written as the variables of an "mga-1dsm" problem (`halo.mga.MGAProblem`), where a search with free dates can start. The burn of each leg goes to aphelion on arcs that have one, and else to where less than two thirds of a turn remain.
- `star_search(spec: StarSpec, progress=print, cancel=lambda: False, states=None, sma=None)`: The routes found and their dates, cheapest first: list of dict(flybys, epochs, cost, burns, days, vinf\_arr).

### `halo.flyby_steps`

A gravity assist: from the velocity of arrival at the planet to the new orbit about the Sun. [Source](../../src/halo/flyby_steps.py)

- `flown()`: Flybys that took place: key -\> dict(name, planet, utc, r\_planet, v\_planet, vinf\_in, altitude, theta\_deg, ...).
- `axes(vinf_in)`: S, T and R of the B-plane.
- `hyperbola(vinf, rp, mu)`: Shape of the path at the planet: a, e, turn \[rad\], b = \|B\|, speed at the closest point.
- `rp_of_b(b, vinf, mu)`: Distance of the closest point from \|B\|: the inverse of b² = rp² + 2 mu rp / v\_inf².
- `outgoing(vinf_in, turn, theta)`: v\_inf after the flyby. theta: angle of B in the B-plane, from T towards R; one row for each theta if it is an array.
- `orbit(r, v, mu=MU_SUN)`: Elements of the orbit about the Sun; one set for each row of v if it is an array.
- `orbit_points(r, v, mu=MU_SUN, n=721, r_max=None)`: Points of the orbit through (r, v); an open one up to the distance r\_max.
- `path(vinf_in, rp, theta, mu, r_max, n=401)`: The hyperbola near the planet, from the distance r\_max to r\_max: (seconds from the closest point, r \[km\], speed \[km/s\]).
- `tisserand(a, e, i_deg, r_planet)`: Tisserand's parameter with respect to a planet on a circle of radius r\_planet.
- `build(planet, r_planet, v_planet, vinf_in, altitude, theta, *, min_altitude=None)`: Everything about one flyby without a burn. theta \[rad\]: direction of B in the B-plane, from T towards R.
- `resonances(b, limit=5)`: \[(revolutions of the planet, revolutions of the spacecraft, theta)\]: with these directions of B, at the same altitude, the spacecraft meets the planet again at the same place.
- `brent(f, a, b)`
- `state_far(b, days)`: The spacecraft `days` after (or before, if negative) the flyby on its orbit about the Sun, planet's gravity left out.

### `halo.optimise`

Population-based global optimisers with vectorised fitness, plus local polish. [Source](../../src/halo/optimise.py)

- class `OptResult` Fields: `x`, `f`, `nfev`, `history`, `population`, `fitness`.
- `de(fun, lb, ub, pop=40, gens=500, F=0.7, CR=0.9, seed=None, x0=None, tol=0.0, callback=None)`: Differential evolution, rand/1/bin.
- `jde(fun, lb, ub, pop=40, gens=500, seed=None, x0=None, tau1=0.1, tau2=0.1, variant='rand/1', tol=0.0, callback=None)`: Self-adaptive DE (Brest et al. 2006): F and CR evolve per individual. variant 'rand/1' or 'best/1' (faster convergence on smooth landscapes).
- `pso(fun, lb, ub, pop=40, gens=500, w=0.7298, c1=1.49618, c2=1.49618, seed=None, callback=None)`: Particle swarm with constriction coefficients.
- `cmaes(fun, lb, ub, x0=None, sigma0=0.3, pop=None, gens=500, seed=None, tol=1e-12)`: (mu/mu\_w, lambda)-CMA-ES in normalised \[0, 1\] coordinates (Hansen's tutorial algorithm), bounds handled by clipping.
- `polish(fun, x, lb, ub, method='L-BFGS-B', maxiter=500, eps=1e-08)`: Local refinement of a single candidate (finite-difference gradients).
- `jde_many(fun, lb, ub, runs, pop=40, gens=500, seed=0, tau=0.1, slices=1, step=None, who=None)`: `runs` independent populations of `jde`, evaluated together so that all cores have work.
- `descend(fun, X, lb, ub, iters=60, h=1e-07, tol=1e-07, who=None)`: Local minimum near each row of X: BFGS in the box, all rows at once. Gradients are finite differences, and ten step lengths are tried together in place of a line search. `who`: see `jde_many`. Returns (points, costs).
- `basin_hopping(fun, X, f, lb, ub, hops=60, tries=4, seed=0, sizes=(0.003, 0.2), step=None, who=None)`: Monotonic basin hopping from each row of X (Wales and Doye 1997): jump away from the best point known, slide down into the nearest minimum with `descend`, and stay there only if it is cheaper. Each hop makes `tries` jumps; a jump changes some of the variables, by Cauchy-distributed amounts, mostly small and now and then large.
- class `SearchResult` Fields: `x`, `f`, `runs`, `points`, `costs`.
  - `agree(within=0.01)`: How many of the independent searches ended within `within` of the best cost.
- `search(fun, lb, ub, runs=4, starts=6, gens=1200, hops=60, pop=None, seed=0, step=None)`: Global search of a cost with many minima, repeated `runs` times independently.
- `search_each(fun, lb, ub, starts=6, gens=1200, hops=60, pop=None, seed=0, step=None, share=False)`: `search` once for each of several problems that have the same variables, all together, so that all cores have work.
- `optimise(problem, algo='jde', pop=None, gens=1000, restarts=1, seed=0, polish_best=True, **kw)`: Run `algo` with restarts on problem.fitness; polish the best locally.

### `halo.smallbody`

Rendezvous (and sample return) with any asteroid or comet in the JPL Small-Body Database. [Source](../../src/halo/smallbody.py)

- class `CoverageError`: A requested epoch lies outside the target ephemeris' coverage.
- class `SmallBody` Fields: `name`, `spkid`, `elements`, `condition_code`, `data_arc`, `kind`, `phys`, `use_spk`, `des`, `raw`, `spk_id`, `kernel`, `ephemeris`.
  - `from_sbdb(sstr: str)`
  - `state(et)`: Heliocentric ECLIPJ2000 states (n, 6), km and km/s.
  - `source_info()`: Identity of the ephemeris used for this target (also the cache identity).
  - `load_spk(start: str, stop: str, directory: Path | None=None)`: Fetch a Horizons SPK over \[start, stop\] and switch to it.
  - `reosculate(et: float)`: Replace the search-level elements by osculating elements at et, taken from the loaded SPK (SBDB epochs can be years old: two-body propagation of Bennu's 2011 elements is off by \~8e6 km in 2025).
  - `card(et_mission: float | None=None)`
- `spk_provenance(path, body: int, source: str)`: Coverage, digest and retrieval date of an SPK for one body.
- `query(constraints: dict | None=None, limit: int=2000, fields=QUERY_FIELDS)`: SBDB Query as a list of dicts, e.g. query({"AND": \["a\|LT\|1.5", "e\|LT\|0.25", "i\|LT\|8"\]}, sb\_kind="a", sb\_group="neo").
- `hohmann_proxy(a, e, i, r1=1.0)`: Analytic rendezvous proxy \[km/s\]: Hohmann transfer between circular orbits of radius r1 \[AU\] and a \[AU\] (the target orbit circularised), with the plane change combined at the far apsis. Returns (dv\_dep, dv\_arr).
- `rank(rows, key='proxy')`
- `departure_dv(vinf, r_park=C.RADIUS['EARTH'] + 200.0, mu=C.GM['EARTH'])`: Impulse from a circular parking orbit for a given v\_inf (km/s).
- `entry_speed(vinf, r_entry=C.RADIUS['EARTH'] + 125.0, mu=C.GM['EARTH'])`
- `rendezvous_porkchop(target: SmallBody, dep_mjd, tof_days, maxrev=2, r_park=None)`: Direct two-impulse rendezvous grid (multi-rev on by default). Reports both conventions: launch C3 + spacecraft Delta-v (dv\_arr), and total Delta-v from a parking orbit (dv\_total, when r\_park is given).
- `mode_m(sstr: str, mjd0: int, span: int, tof_min: int, tof_max: int, step: int)`: SB Mission Design Mode M porkchop (ballistic): grids of v\_inf at departure and arrival over departure date x time of flight.
- `mjd_to_mjd2000(mjd)`
- `compare_with_mode_m(target: SmallBody, jplgrid: dict, maxrev=0)`: Recompute JPL's Mode M grid with our Lambert solver and the target's search-level ephemeris; report the minimum-v\_inf cells of both.
- `mode_a(year: int, lim: int=500, crit: int=3)`: SB Mission Design Mode A (crit 3: sorted by total Delta-v) as {designation: row dict}.
- `proxy_vs_mode_a(rows, year, lim=500)`: Spearman rank correlation between the analytic proxy and Mode A total Delta-v on the objects present in both lists.
- `screen(constraints, year: int, *, limit=300, n_porkchop=15, n_opt=5, maxrev=1, check_mode_a=True, dep_step=10.0, tof=(90.0, 720.0, 15.0))`: Filter -\> rank by proxy -\> (Mode A check) -\> porkchop the survivors over launch year `year` -\> keep the best cells; search-level ephemerides (two-body from SBDB elements; check the element epochs in the cards).
- `sbdb_covariance(sstr: str)`: Orbit covariance from SBDB (cov=mat): nominal (e, q \[AU\], tp \[JD TDB\], node, peri, i \[deg\]) and the 6x6 matrix, at the covariance epoch.
- `position_uncertainty(cov: dict, et, n_samples: int=2000, seed: int=0)`: Monte Carlo map of the SBDB element covariance to the target state at epoch(s) et (two-body; perturbations ignored over the mapping interval). Returns per epoch the 1-sigma position covariance \[km^2\], its largest 1-sigma axis \[km\] and the 1-sigma velocity magnitude spread \[km/s\].

### `halo.gtop`

GTOP Cassini1 (ESA ACT Global Trajectory Optimisation Problems), as coded in the legacy pagmo (pagmo1) C++ sources: src/problem/cassini\_1.cpp, src/AstroToolbox/mga.cpp, Pl\_Eph\_An.cpp, PowSwingByInv.cpp and Astro\_Functions.cpp (github.com/esa/pagmo, branch master). [Source](../../src/halo/gtop.py)

- `planet_state(mjd2000, ip)`: Heliocentric state (km, km/s) of planet ip (1 Mercury ... 8 Neptune) from GTOP's Planet\_Ephemerides\_Analytical; mjd2000 may be an array. Returns (n, 6).
- `pow_swingby_inv(vin, vout, alpha)`: PowSwingByInv: periapsis radius (normalised by the planet's mu) that gives the turn angle alpha for hyperbolae of excess speeds vin and vout, and the periapsis Delta-v \|sqrt(vout^2 + 2/rp) - sqrt(vin^2 + 2/rp)\|. Newton from rp = 1, 30 iterations at most, tolerance 1e-8, halving rp when a step would make it negative (as GTOP). Arrays allowed.
- class `Cassini1`: GTOP Cassini1 (single objective); `fitness(X)` on (npop, 6) arrays, `bounds()` for halo.optimise. `details(x)` returns the Delta-v terms.
  - `bounds()`
  - `fitness(X)`
  - `details(x)`
- `cassini1()`
- class `Cassini2`: GTOP Cassini2: Earth-Venus-Venus-Earth-Jupiter-Saturn with unpowered flybys and one deep-space manoeuvre per leg, 22 variables. Objective (km/s): launch v\_inf + manoeuvres + v\_inf at Saturn. Bounds and solutions from https://www.esa.int/gsp/ACT/projects/gtop/cassini2/. The calculation is `halo.mga.MGAProblem` with the planet positions, gravitational parameters and radii of GTOP; `from_gtop` changes the order and axes of a published vector to Halo's.
  - `bounds()`
  - `fitness(X)`
  - `from_gtop(x)`: \[t0, v\_inf, u, v, T1..T5, eta1..eta5, rp1..rp4, b1..b4\], v\_inf in the axes of the Earth's motion -\> Halo's vector.
- `transfer_angle_edge(t_start, leg, lo, hi, w=0.0, sequence=CASSINI1_SEQUENCE, n=80)`: Times of flight in \[lo, hi\] at which leg `leg`'s prograde transfer angle (ecliptic longitudes of the departure and arrival planets) wraps through 360 deg, per row of t\_start; w in \[0, 1) picks among the wraps in the interval (floor(w \* count)). NaN where there is none. Bracketed on an n-point grid, then bisected to 1e-9 d.
- class `EdgeLeg`: Cassini1 with leg `leg`'s time of flight measured from its 360-deg edge: variables (t0, T1, .., log10 delta in place of T\_leg, .., T5, w), w choosing the wrap. `to_x(z)` maps back to the GTOP variables.
  - `bounds()`
  - `to_x(Z)`
  - `fitness(Z)`
- `edge_search(legs=None, seeds=(0, 1), pop=70, gens=3000, workers=None, progress=print)`: Global search on Cassini1: jDE on the plain variables and on each leg's edge parameterisation (legs: default all), seeds per case; returns the best point in GTOP variables, its value and every run's result.

## Moon tours

The equations are in [chapter 7](07-moon-tours.md).

### `halo.tours`

Moon tours about a planet: classical (patched-conic) design tools. [Source](../../src/halo/tours.py)

- class `Moon` Fields: `name`, `gm`, `radius`, `sma`, `planet`, `planet_gm`.
  - `speed`: Circular speed about the planet, km/s.
  - `period`: Orbital period about the planet, s.
  - `hill_radius()`
  - `cr3bp()`: The planet-moon CR3BP with this module's constants.
- class `MoonSystem` Fields: `planet`, `gm`, `radius`, `moons`.
  - `system(planet: str)`
  - `names()`: Moon names, innermost first.
- `systems()`
- `vinf_to_orbit(moon: Moon, vinf, pump, crank=0.0)`: Planet-centred orbit after (or before) an encounter with ``moon`` at excess speed ``vinf`` and the given pump and crank angles. Inputs broadcast. Returns a, e, inc, rp, ra, period (NaN where unbound; a \< 0 and ra = inf there) and the velocity components vt, vr, vn.
- `orbit_to_vinf(moon: Moon, a: float, e: float, inc: float=0.0, outbound: bool=True)`: Excess speed, pump and crank at ``moon`` of the planet-centred orbit (a, e, inc), met where it crosses the moon's orbit radius (outbound or inbound). ``inc`` is measured from the moon's orbit plane; the encounter is at a node. Raises ValueError when the orbit does not reach the moon.
- `tisserand(moon: Moon, a, e, inc=0.0)`: Tisserand parameter with respect to ``moon``: a\_m/a + 2 sqrt(a (1 - e^2)/a\_m) cos(inc). For a circular moon and a patched flyby, v\_inf = v\_moon sqrt(3 - T).
- `pump_for_period(moon: Moon, vinf: float, period: float)`: Pump angle giving the planet-centred period ``period`` \[s\] at excess speed ``vinf``; None when that period is outside the v\_inf sphere.
- `max_turn(moon: Moon, vinf: float, alt_min: float=0.0)`: Largest turn of v\_inf in one flyby with periapsis altitude \>= alt\_min \[km\]: sin(delta/2) = 1 / (1 + r\_p V^2 / mu\_moon).
- `turn_between(pump0, crank0, pump1, crank1)`: Angle between two points of the v\_inf sphere (spherical law of cosines).
- `flyby(moon: Moon, vinf: float, before: tuple, after: tuple, alt_min: float=0.0)`: The flyby that takes v\_inf from (pump, crank) = ``before`` to ``after``: turn angle, periapsis radius and altitude, and whether the altitude is at least ``alt_min``. A zero turn has an infinite periapsis radius.
- `resonances(moon: Moon, vinf: float, n_max: int=8, m_max: int=8, planet_radius: float=0.0)`: Resonant returns reachable at excess speed ``vinf``: n moon revolutions to m spacecraft revolutions (n and m coprime), spacecraft period (n/m) x moon period. Each entry has n, m, pump, a, e, rp, ra, period and the time to the next encounter (n moon periods). Orbits with periapsis below ``planet_radius`` are left out. Sorted by decreasing period.
- `pump_sequence(moon: Moon, vinf: float, period_start: float, period_target: float, *, alt_min: float=100.0, n_max: int=8, m_max: int=8, planet_radius: float=0.0, time_per_flyby: float=0.0)`: Shortest-time chain of same-moon resonant transfers from an orbit of period ``period_start`` \[s\] to the first resonance at or beyond ``period_target`` (below it when pumping down, above it when pumping up). A resonance within 0.2 % of the target counts as reaching it, so that a rounded target (7.10 days for the 2:1 orbit of 7.104) gives that orbit.
- `first_tour(moon: Moon, *, alt_min: float=100.0, planet_radius: float=0.0)`: A resonance-hopping problem that has a solution, to start from: the highest v\_inf (in steps, as a fraction of the moon's speed) at which three to ten flybys lead from a long orbit to a short one. The first orbit has a period of 200 days, or 95 % of the longest one that this v\_inf reaches when it cannot leave the planet.
- `tisserand_graph(system: MoonSystem, vinf_levels, moons=None, n: int=181)`: Constant-v\_inf contours in (rp, ra) \[km\] for the moons of ``system`` (in-plane, pump angle from 0 to pi). Returns {moon: \[dict(vinf, pump, rp, ra, period)\]}; unbound points are NaN.
- `tisserand_intersections(system: MoonSystem, graph: dict, moon1: str, moon2: str)`: Crossings of the contours of two moons in (rp, ra): planet-centred orbits that meet moon1 at vinf1 and moon2 at vinf2. Each entry has vinf1, vinf2, rp, ra, period and the pump angle at each moon.
- `hohmann_vinf(system: MoonSystem, moon1: str, moon2: str)`: Excess speeds at two moons on the Hohmann transfer between their orbits (the lowest v\_inf pair that links them), and its flight time.
- `max_crank_step(moon: Moon, vinf: float, pump: float, alt_min: float=0.0)`: Largest change of crank angle in one flyby at constant pump angle. From the spherical law of cosines with both points at the same pump: cos(delta) = cos^2(pump) + sin^2(pump) cos(dcrank).
- `crank_sequence(moon: Moon, vinf: float, n: int, m: int, crank_start: float, crank_end: float, *, alt_min: float=100.0)`: Flybys that rotate the crank angle from ``crank_start`` to ``crank_end`` while staying on the n:m resonance (constant pump angle and period), in equal steps no larger than ``max_crank_step``. Each flyby is followed by n moon periods. The inclination to the moon's orbit plane is largest at crank = +-pi/2.
- `pi_transfers(moon: Moon, vinf: float, k_max: int=3, j_max: int=3)`: Non-resonant (pi) transfers at excess speed ``vinf``: inclined orbits that leave the moon at one node and meet it again at the opposite node, after the moon has made k + 1/2 revolutions and the spacecraft j full revolutions plus the arc between the nodes.
- `leveraging(moon: Moon, vinf: float, n: int, m: int, dv: float, *, exterior: bool=True, burn_rev: int=0, depart_outbound: bool | None=None, arrive_outbound: bool | None=None)`: v\_inf leveraging near the n:m resonance (in-plane): leave the moon at excess speed ``vinf``, apply the tangential manoeuvre ``dv`` \[km/s, positive along the velocity\] at apoapsis (``exterior``) or periapsis (interior), and meet the moon again. The departure pump angle is solved so that the moon is at the re-encounter point (phasing).
- `leveraging_to_vinf(moon: Moon, vinf: float, vinf_target: float, n: int, m: int, *, dv_max: float=0.5, **kw)`: The smallest manoeuvre (\|dv\| \<= dv\_max) for which ``leveraging`` near the n:m resonance changes the excess speed from ``vinf`` to ``vinf_target``. Keyword arguments go to ``leveraging``.
- `insertion_dv(moon: Moon, vinf: float, altitude: float, e: float=0.0)`: Manoeuvre at the periapsis of the flyby hyperbola that leaves the spacecraft in an orbit about the moon with that periapsis and eccentricity ``e``: sqrt(V^2 + 2 mu/r) - sqrt(mu (1 + e)/r).
- `capture(moon: Moon, vinf_planet: float, rp_arrival: float, period_target: float, *, alt_min: float=100.0, rp_min: float=0.0, n: int=721)`: Planet orbit insertion with a moon flyby on the way in (in-plane).
- `endgame(moon: Moon, vinf_start: float, steps, *, altitude: float=200.0, e_orbit: float=0.0, alt_min: float=50.0, **kw)`: A chain of leveraging legs at one moon that lowers the excess speed before orbit insertion. ``steps`` is a list of (n, m, vinf\_after): each leg is ``leveraging_to_vinf`` on that resonance (or (n, m, vinf\_after, dv) to give the burn directly). Between legs a flyby turns v\_inf from the arrival pump angle of one leg to the departure pump angle of the next; its altitude is reported and checked against ``alt_min``. The chain is given, not optimised.
- `flybys_from_spk(kernels, spacecraft: int, planet: str, t0: str, t1: str, *, moons=None, alt_max: float=50000.0, step: float=600.0, offset: float=86400.0, frame: str='ECLIPJ2000', details=False)`: Moon flybys of a spacecraft trajectory stored in SPICE kernels, with the patched-conic quantities of each one.
- `nearest_resonance(period: float, moon_period: float, n_max: int=8, m_max: int=8, tol: float=0.02)`: The low-order n:m (moon revolutions : spacecraft revolutions) whose period ratio n/m is within ``tol`` (relative) of period/moon\_period, with the smallest n + m; None when there is none.
- `tisserand_poincare_graph(system: MoonSystem, levels=None, moons=None, n: int=400, a_range: tuple=(0.3, 6.0))`: Constant-Tisserand contours in (rp, ra) \[km\] for the moons of ``system`` (in-plane), including levels above 3 where no patched-conic flyby exists (v\_inf^2 = v\_moon^2 (3 - T) \< 0) and the spacecraft can only reach the moon through the L1/L2 necks.
- `classify_legs(flybys: list[dict], tol: float=0.01)`: Label the leg after each flyby of ``flybys_from_spk`` by what comes next: "n:m" when the next flyby is at the same moon after n moon periods (within ``tol`` of an integer; m from the kernel period), "pi k" when it is after k + 1/2 moon periods (non-resonant, opposite node), "non-resonant" for any other same-moon return, "to \<MOON\>" otherwise, and "end" for the last. Returns copies of the entries with ``leg`` and ``leg_time``.
- `endgame_steps(moon: Moon, vinf_start: float, vinf_end: float | None=None, *, dv_step: float=0.04, k_max: int=9, alt_min: float=50.0, max_legs: int=12)`: A leveraging chain for ``endgame``, chosen greedily: at each excess speed, among the exterior resonances (k + 1):k that exist there, take the one on which a far-apsis burn of ``dv_step`` lowers the excess speed most, provided the flyby that joins it to the previous leg is feasible. Stops at ``vinf_end`` (the last leg is cut to land on it) or when no resonance lowers the excess speed further. Returns \[(n, m, vinf\_after, dv)\]. Greedy, not optimal.
- `crossing_pump(moon: Moon, vinf: float, radius: float)`: Pump angle at ``moon`` whose in-plane orbit just touches the planet distance ``radius`` (periapsis there when radius \< moon.sma, apoapsis when above). None when no orbit at this excess speed reaches it. Orbits reach an inner radius for larger pump angles and an outer one for smaller.
- `multi_moon_tour(system: MoonSystem, moons, vinf_start: float, period_start: float, *, alt_min: float=100.0, n_max: int=8, m_max: int=8)`: In-plane tour through the moons in ``moons`` (names, in visiting order), starting at the first with excess speed ``vinf_start`` on an orbit of period ``period_start`` \[s\].

### `halo.endgame`

Cost limits of v-infinity-leveraging transfers between moons. [Source](../../src/halo/endgame.py)

- `gamma(v, exterior=True)`: Gamma(v\_inf): r\_A - V\_A (exterior) or V\_A - r\_A (interior), the apse radius and speed of the orbit tangent to the moon's (Eqs. A9 and B2-B3).
- `dv_min(v_low, v_high, exterior=True)`: Least cost between two v\_inf: many small manoeuvres, Eq. (12).
- `dv_max(v_low, v_high, exterior=True)`: Cost of one manoeuvre between two v\_inf, Eq. (14).
- class `MoonData` Fields: `mu`, `a`, `v`, `r_orbit`.
- `efficient_vinf(m: MoonData, exterior=True)`: v\_inf above which leveraging is cheaper than a larger burn close to the moon: Gamma(v) equals the speed at the periapsis of the hyperbola.
- `transfer_costs(outer: MoonData, inner: MoonData)`: Least and largest cost \[km/s\] from a circular orbit about the outer moon to one about the inner moon, with the four parts of the least cost (Eq. 16).
- `vilm(v_high, n, m, k=None, *, exterior=True, long=True)`: One phased leveraging manoeuvre from ``v_high`` on the n:m resonance (n moon revolutions, m spacecraft revolutions), solved as in the paper's algorithm: the flight-path angle at the first encounter H is adjusted until the moon is at the tangent point L when the spacecraft gets there.

### `halo.tours3b`

Moon tours in the planet-moon circular restricted three-body problem. [Source](../../src/halo/tours3b.py)

- `planet_centred(model, x, t=0.0)`: Rotating barycentric CR3BP state(s) -\> planet-centred inertial state(s) (nondimensional). ``t`` is the rotation angle of the frame.
- `from_planet_centred(model, y, t=0.0)`: Inverse of ``planet_centred`` for one state.
- `planet_elements(model, x, t=0.0)`: Osculating planet-centred (a, e, energy, h) of rotating-frame state(s), with the planet's GM = 1 - mu. Planar h is signed (positive prograde).
- `ecc_from_tisserand(a, T)`: Eccentricity of the planar prograde orbit with semi-major axis ``a`` (moon units) and Tisserand parameter ``T``: T = 1/a + 2 sqrt(a (1 - e^2)).
- `kick(moon: Moon, a: float, e: float, omega, n: int=20001)`: First-order change of the planet-centred Keplerian energy over one revolution, from the apsis far from the moon's orbit to the next one.
- `kick_direct(moon: Moon, a: float, e: float, omega, rtol=1e-13)`: The same energy change by propagation in the CR3BP (far apsis to far apsis of the unperturbed period), for checking ``kick``. Scalar omega or array.
- `kick_function(moon: Moon, a: float, e: float | None=None, *, tisserand: float | None=None, n: int=361)`: The kick over a full turn of ``omega``. Give ``e`` or the Tisserand parameter. Returns omega, dK, da \[km\], the extreme values of da and where they occur, and the orbit's near-apsis distance from the moon's orbit in Hill radii (the first-order formula needs this to be well above 1).
- `keplerian_map(moon: Moon, a0: float, omega0: float, tisserand: float, n: int=50)`: Iterate the Keplerian map: at each near-apsis passage the semi-major axis receives the kick for the current ``omega``, and ``omega`` then changes by the moon's motion over one period of the new orbit, the time to the next near apsis (Ross and Scheeres 2007, section 4). The eccentricity follows from the Tisserand parameter, which the map keeps.
- `jacobi_levels(moon: Moon)`: Jacobi constants of L1 and L2 of the planet-moon system (the app's convention, 2 Omega - v^2 without the mu (1 - mu) term) and the Hill radius in moon units. The L1 neck is open for C \< C\_L1 and the L2 neck for C \< C\_L2.
- `capture_map(moon: Moon, C: float, *, n_r: int=40, n_theta: int=72, alt_min: float=50.0, r_max_hill: float=0.9, revs: int=3, t_max: float=40.0, exit_hill: float=2.0, prograde: bool=True)`: Ballistic capture set on the periapsis map of the moon at Jacobi constant ``C`` (planar).
- `capture_insertion_dv(moon: Moon, C: float, altitude: float, e_orbit: float=0.0, vinf: float | None=None)`: Insertion burn at a periapsis ``altitude`` \[km\] about the moon for a trajectory at Jacobi constant ``C`` (ballistically captured, prograde), into an orbit of eccentricity ``e_orbit``.
- `lyapunov_at(moon: Moon, L: str, C: float | None=None, n: int=40)`: Planar Lyapunov orbit of the planet-moon system about ``L``: the family member nearest the Jacobi constant ``C`` (default: a small orbit).
- `tube_orbits(moon: Moon, L: str, *, C: float | None=None, stable: bool, n: int=120, apses: int=4, t_max: float=60.0, eps_km: float | None=None)`: Planet-centred orbits carried by a manifold tube of the Lyapunov orbit about ``L`` of the planet-moon system: the branch that leaves the moon's neighbourhood (toward the planet for L1, away from it for L2).
- `tube_paths(moon: Moon, L: str, *, C: float | None=None, stable: bool, branch: int | None=None, n: int=36, samples: int=260, apses: int=2, t_max: float=60.0, eps_km: float | None=None)`: Trajectories of a manifold tube, for drawing: the same tube as ``tube_orbits`` (same Lyapunov orbit, offset and branch), followed from the orbit to the median time of its ``apses``-th far apsis.
- `tube_transfer(system: MoonSystem, moon_from: str, moon_to: str, *, C_from: float | None=None, C_to: float | None=None, n: int=120, apses: int=4, t_max: float=60.0)`: Moon-to-moon transfer that patches two three-body tubes (Koon, Lo, Marsden and Ross, "Constructing a low energy transfer between Jovian moons", Contemp. Math. 292, 2002): leave the first moon on the unstable manifold of a Lyapunov orbit and arrive at the second on the stable manifold of one of its Lyapunov orbits, with manoeuvres between the two planet-centred ellipses.
- `jacobi_change_dv(moon: Moon, a: float, e: float, dC: float)`: Tangential burn at the far apsis of the planet-centred orbit (a \[km\], e) that changes the Jacobi constant by ``dC``.
- `low_energy_endgame(moon: Moon, vinf_start: float, steps, *, altitude: float=200.0, e_orbit: float=0.0, capture_level: float=0.97, **kw)`: Endgame that ends in a ballistic capture instead of a hyperbolic arrival: the leveraging chain of ``tours.endgame`` (``steps`` of (n, m, vinf\_after)), then one more far-apsis burn that raises the Jacobi constant from the last leg's Tisserand value to the capture band just below the L2 energy (3 + ``capture_level`` (C\_L1 - 3), where ``capture_map`` finds the most captures), then insertion from the captured state.

### `halo.tours_eph`

Moon tours refined on an ephemeris (planet-centred, linked arcs). [Source](../../src/halo/tours_eph.py)

- class `Ephemeris`: Moon states relative to the planet, sampled from SPICE kernels and interpolated (cubic Hermite on position and velocity), so that no kernel stays loaded and the right-hand side is cheap. Fields: `kernels`, `planet`, `et0`, `et1`, `step`, `frame`, `system`.
  - `utc(et: float)`: UTC of ``et`` to the second (no leap second inside the span assumed).
  - `moons()`
  - `pos(moon: str, et: float)`
  - `state(moon: str, et: float)`
  - `acceleration(t, r, skip=())`: Planet point mass and J2, the Sun, and the moons not in ``skip``.
  - `propagate(x, t0, t1, model='kepler', skip=(), rtol=1e-10)`: State at t1 from state ``x`` at t0.
- `guess_from_legs(eph: Ephemeris, et0: float, legs: list[dict])`: Initial guess from patched-conic legs. Each leg is a dict with ``moon`` (the moon it leaves), ``moon_to`` (the moon it reaches; default the same), ``a``, ``e`` \[km, -\], ``time`` \[s\] and ``outbound`` (leaving the moon with positive radial speed; default True). Returns dict(moons, times, mid).
- `guess_from_pump_sequence(eph: Ephemeris, moon: tours.Moon, et0: float, seq: dict, outbound: bool=True)`: Initial guess for a single-moon resonance chain from ``tours.pump_sequence``.
- `refine(eph: Ephemeris, guess: dict, *, model: str='kepler', pull: float=0.001, tol: float=1e-09, max_iter: int=60, alt_min: float=0.0)`: Solve the linked-arc tour in the ephemeris model from an initial guess (``guess_from_legs``).
- `refine_pump_sequence(kernels, planet: str, moon: str, vinf: float, period_start: float, period_target: float, utc0: str, *, alt_min: float=100.0, model: str='perturbed', outbound: bool=True)`: Design a single-moon resonance chain (``tours.pump_sequence``) and refine it on the ephemeris, starting with a flyby at ``utc0``. The Kepler solution is found first and used to start the perturbed one. Returns dict(patched, kepler, refined, ephemeris); ``refined`` is the Kepler result when ``model="kepler"``.
- `default_kernels(planet: str)`: Kernel files for ``planet`` from the app's kernel folder (leapseconds, satellite ephemeris and, when present, planetary ephemeris and PCK), or None when the satellite ephemeris is not there.

## Low thrust

The equations are in [chapter 8](08-low-thrust.md).

### `halo.lowthrust`

Low-thrust legs, Sims-Flanagan transcription; the leg is an ordinary segment between two nodes. [Source](../../src/halo/lowthrust.py)

- class `Spacecraft` Fields: `mass`, `thrust`, `isp`.
  - `veff`
- class `SimsFlanaganLeg` Fields: `t0`, `x0`, `m0`, `t1`, `x1`, `sc`, `nseg`, `mu`.
  - `dt`
  - `propagate(throttles, m1, record=False)`: Forward/backward states at the match point (and the impulse points).
  - `mismatch(throttles, m1)`: \[dr (km), dv (km/s), dm (kg)\] at the match point (Fortran kernel).
  - `mismatch_jacobian(throttles, m1, taus=None, want_jac=True)`: Mismatch (7,) and its exact Jacobian (7, 3N + 15) with respect to \[x0 (6), m0, x1 (6), m1, u (3N), dt\] by forward-mode differentiation through the chain of half-arc Kepler propagations (STMs from the variational equations of the two-body problem, one batched call), impulses and mass updates. At a zero throttle the derivative of \|dv\| is taken as 0 (the one-sided value of the kink).
  - `solve(guess=None, m1_guess=None, maxiter=300)`: Maximise the final mass subject to zero mismatch and \|u\_i\| \<= 1.
  - `to_trajectory(throttles, m1, n_per_arc=20)`: Segment-node representation: Kepler half-arcs joined at impulse nodes (events carry the impulse vector and the mass after it).
- class `MGALowThrust`: Multiple gravity assist with Sims-Flanagan low-thrust legs (MGA-LT).
  - `state(body, mjd)`
  - `unpack(z)`
  - `legs(z)`
  - `taus(z)`
  - `eq(z)`
  - `eq_jac(z)`: Exact Jacobian of eq(z): leg mismatches through SimsFlanaganLeg.mismatch\_jacobian, planet states' time derivatives by central differences of the ephemeris (+/- 60 s), flyby rows exact.
  - `ineq_jac(z)`: Jacobian of ineq(z): throttle and launch rows exact, turn-angle rows by central differences in the six flyby v\_inf components.
  - `ineq(z)`
  - `bounds()`
  - `guess(t0, tofs, mass_fraction=0.85)`: Ballistic (Lambert) initial guess with zero throttles.
  - `smooth_from(z)`: Decision vector of this smooth\_mass problem from one of the same problem with Cartesian throttles: tau = \|u\|, d = u / \|u\| (d = x axis where u = 0).
  - `cartesian_from(z)`: Inverse of smooth\_from: u = tau d.
  - `solve_certified(z0, maxiter=3000, history=60)`: Two stages: the Cartesian-throttle problem (exact Jacobians, best feasible iterate, coast phase), then the same problem with polar throttles u = tau d (smooth mass flow) started from it, solved by IPOPT with an L-BFGS history of `history` pairs. When IPOPT reports a locally optimal point the result is a KKT point of the polar problem, which is equivalent to the original one (certified = True; a local optimum). Returns the polar result plus z\_cartesian for this (Cartesian) problem.
  - `guess_from_mga(prob, x)`: Initial guess from a ballistic MGA (direct encoding) solution of the same sequence: its epochs and Lambert v\_inf, zero throttles.
  - `solve(z0, maxiter=1000, coast_phase=True, jac='exact', nlp_options=None)`: IPOPT in normalised coordinates (every variable mapped to \[0, 1\] through its bounds), exact constraint Jacobians (jac='exact', see eq\_jac / ineq\_jac) or forward differences (jac='fd'). When IPOPT stops without convergence, the best feasible point evaluated during the run is returned if it beats the last iterate (best\_feasible\_iterate). coast\_phase: then segments with \|u\| \< 1e-3 are fixed at zero thrust and IPOPT runs again; the mass flow \~ \|u\| has a kink at u = 0 that keeps the first run from converging when the optimum has coasts. A converged second run is a KKT point for that coast structure.

## Orbits about a body

The equations are in [chapter 9](09-orbits-about-a-body.md).

### `halo.orbit`

Orbits about one body: Keplerian elements, secular J2 drift, eclipses and the Moon's nodal and apsidal cycles. [Source](../../src/halo/orbit.py)

- class `Body` Fields: `name`, `mu`, `R`, `J2`, `J3`, `R_ref`, `omega`, `R_eq`.
  - `get(name='EARTH', et=0.0, zonal=True)`
- `ecliptic_frame()`: Rotation, ecliptic J2000 -\> J2000 (EME2000).
- `equator_frame(body, et)`: Rotation, body mean-equator frame at `et` -\> J2000 (IAU node convention).
- `true_to_ecc(nu, e)`
- `ecc_to_true(E, e)`
- `mean_to_ecc(M, e, tol=1e-14)`: Kepler's equation (elliptic), vectorised Newton from a Danby start.
- `mean_to_true(M, e)`
- `true_to_mean(nu, e)`
- `coe2rv(a, e, i, raan, argp, nu, mu)`: Elliptic elements (rad) -\> r, v in the elements' frame; vectorised.
- `rv2coe(r, v, mu)`: State -\> (a, e, i, raan, argp, nu), rad, for one state. Circular or equatorial orbits: raan = 0 (equatorial) and argp = 0 (circular), so nu becomes the argument of latitude or the true longitude.
- class `Elements`: Osculating (or mean) elements; angles in rad, a in km. Fields: `a`, `e`, `i`, `raan`, `argp`, `nu`.
  - `from_rp_ra(rp, ra, i, raan, argp, nu)`
  - `from_period(period_s, e, mu, i, raan, argp, nu)`
  - `rp`
  - `ra`
  - `M`
  - `state(mu)`
  - `from_state(x, mu)`
  - `as_deg()`
- `derived(el: Elements, body: Body)`: Scalar quantities of an elliptic orbit (km, s, km/s, deg).
- `secular_rates(a, e, i, body: Body)`: Secular rates of Ω, ω, M (rad/s) from J2: Curtis, 3rd ed., eqs. (4.52), (4.53); Walter, 3rd ed., eq. (12.3.23), first order, also for M.
- `drift_summary(el: Elements, body: Body)`: Secular J2 rates in deg/day and the derived periods (days).
- `sso_inclination(a, e, body: Body)`: Inclination (rad) whose nodal regression follows the body's mean Sun (the node turns once per body year); nan if none or no J2.
- `frozen_eccentricity(a, i, body: Body)`: J2-J3 frozen orbit: (e, ω) with de/dt = dω/dt = 0 to first order in e : e = -(J3 R / (2 J2 a)) sin i at ω = 90°; a negative value means ω = 270°.
- `repeat_ground_track(k_revs, d_days, e, i, body: Body)`: Semi-major axis (km) for a ground track that repeats after k\_revs nodal revolutions in d\_days node-relative days (secular J2 included): k (ω\_b − Ω̇) = d (Ṁ + ω̇).
- `mean_elements_at(el: Elements, body: Body, t)`: Mean elements at times t (s from epoch) under secular J2 (two-body when body.J2 == 0). Returns arrays a, e, i, raan, argp, nu.
- `states_analytic(el: Elements, body: Body, t, frame='equator')`: (n, 6) states at t under secular J2; frame 'equator' or 'J2000'.
- `propagate_numerical(el: Elements, body: Body, et0, days, n_out=2000, third_bodies=True, zonal=True)`: Osculating states from the ephemeris model: central point mass + J2 (pole of the equator frame) + Sun and Moon/Earth point masses from DE440. Returns t (s), states in the equator frame (n, 6).
- `elements_history(X, mu)`: (n, 6) states -\> (n, 6) osculating elements (a, e, i, Ω, ω, ν).
- `ground_track(el: Elements, body: Body, et0, t)`: Planetocentric longitude and latitude (deg) of the sub-satellite point.
- `occulters(body: Body)`: Bodies that can shadow an orbiter of `body`: itself and its big neighbour.
- `beta_angle(el: Elements, body: Body, et0, t)`: β (deg): angle between the orbit plane and the Sun direction, with the node moving under secular J2.
- class `Eclipse` Fields: `body`, `start`, `end`, `umbra_start`, `umbra_end`, `depth`.
  - `duration`
  - `umbra_duration`
- `shadow_along(el: Elements, body: Body, et0, t, occ=None)`: Shadow fraction per occulting body at times t: {name: (n,) array}.
- `eclipses(el: Elements, body: Body, et0, days, step=None, occ=None, iters=40)`: Eclipse intervals over `days` (penumbra and umbra, each edge located to \~1 ms by bisection on the analytic secular-J2 orbit). `step` defaults to 1/400 of the orbital period (capped at 120 s) so a short eclipse is not missed.
- `eclipse_summary(ecl, days, period)`
- `eclipse_season(el: Elements, body: Body, et0, days, step_days=1.0, n_orbit=720)`: β angle and eclipse duration per orbit, day by day, from the central body's shadow (conical, Sun held fixed over one orbit). Returns dict of arrays: t (days), beta (deg), duration (min, penumbra), umbra (min), beta\_star (deg, circular-orbit limit asin(R/a)).
- `cylindrical_eclipse_minutes(a, beta_deg, body: Body)`: Eclipse duration (min) of a circular orbit in a cylindrical shadow: T/π · acos(sqrt(h² + 2Rh) / (a cos β)).
- `moon_mean_node(et)`: Mean longitude of the Moon's ascending node, deg, referred to the ecliptic and equinox of J2000 (Meeus 47.7 minus the general precession).
- `moon_mean_perigee(et)`: Mean longitude of the Moon's perigee (L' − M'), deg, J2000 ecliptic.
- `lunar_periods()`: Periods from the linear rates of Meeus ch. 47 (deg per Julian century): (value in days, formula).
- `moon_osculating(ets)`: Osculating geocentric elements of the Moon from DE440, J2000 ecliptic: dict of arrays node (deg), perigee longitude ϖ = Ω + ω (deg), i (deg), e, a (km).
- class `EclipseEvent` Fields: `kind`, `type`, `et`, `gamma`, `node_angle`.
  - `tdb`
  - `utc`
- `find_eclipses(et0, et1, kinds=('solar', 'lunar'))`: Solar and lunar eclipses between et0 and et1 from DE440 geometry. Greatest eclipse is the closest approach of the shadow axis to the Earth's centre (solar) or of the Moon's centre to the shadow axis (lunar). Solar types: central if the axis meets the (flattened) Earth, total or annular from the umbra radius at that surface point; partial if the penumbra touches the Earth. Lunar: umbral shadow enlarged by 1/85 (Danjon).
- `union_intervals(iv)`: Merge overlapping (start, end) intervals.
- `station_vectors(lat, lon, alt, body: Body, ets)`: Station position and local vertical in J2000 at each et (planetocentric sphere).
- `elevation(el: Elements, body: Body, et0, t, station)`: Elevation (deg) of the spacecraft seen from `station` = (lat, lon, alt).
- class `Pass` Fields: `aos`, `los`, `max_el`, `t_max`.
  - `duration`
- `passes(el: Elements, body: Body, et0, days, station, min_el=5.0, step=None, iters=40)`: Station passes above `min_el` over `days`: AOS/LOS by bisection on the analytic secular-J2 orbit (edges to \~1 ms), maximum elevation by a parabolic refinement of the sampled peak.
- `ric_frame(x)`: Rows: radial, in-track (along h × r), cross-track unit vectors.
- `covariance_ric(el: Elements, body: Body, sig_pos_km, sig_vel_ms, hours, n_out=200, unscented=True, model='two-body', et0=0.0)`: Propagate a diagonal initial covariance (σ\_r per axis in km, σ\_v per axis in m/s) with the linear map (STM) at each output time, and the unscented transform at the end as a check of the linear assumption. model 'two-body' (equator frame) or 'ephemeris' (the body's J2 and DE440 point masses, J2000, from et0; the STM of that model agrees with finite differences to 2e-8). Returns t (s), 1σ radial/in-track/cross-track position (km), the RSS position σ (km), and the unscented RSS at the end.
- `sweep(el: Elements, body: Body, et0, span_days, var, values, outputs, progress=None)`: Scalar outputs of the orbit as one input varies. Returns {output: array}.
- `hohmann(r1, r2, mu)`: Coplanar Hohmann transfer between circular orbits of radius r1, r2: (Δv1, Δv2, time of flight \[s\]); Δv \> 0 means speed increase.
- `bielliptic(r1, r2, rb, mu)`: Bi-elliptic transfer through the intermediate radius rb: (Δv1, Δv2, Δv3, time of flight \[s\]), magnitudes.
- `plane_change(v, di)`: Δv of a pure plane change by di (rad) at speed v.
- `combined_burn(va, vb, di)`: Δv of one burn that changes speed va -\> vb and the plane by di.
- `hohmann_with_plane_change(r1, r2, di, mu, n=2001)`: Hohmann transfer with the plane change split between the two burns; the split s (fraction done at the first burn) minimises the total. Returns dict(dv1, dv2, total, split, tof, dv\_plane\_only\_at\_end).
- `plane_angle(e1: Elements, e2: Elements)`: Angle between two orbit planes (rad), from their normals.
- `node_drift_wait(e1: Elements, e2: Elements, body: Body)`: Days for the J2 drift difference between orbit 1 (a parking orbit) and orbit 2 to close their RAAN difference (inf if the rates are equal).
- `transfer_summary(e1: Elements, e2: Elements, body: Body, rb=None)`: Manoeuvres from orbit 1 to orbit 2, both treated as circular at their semi-major axes: Hohmann, Hohmann with the optimal plane-change split, bi-elliptic through rb (default 3 × the larger radius), the pure plane change at each radius, and the J2 node-drift wait that replaces an explicit RAAN change.
- `lambert_between(x1, et1, x2, et2, mu, maxrev=1)`: Transfers from state x1 at et1 to the position of x2 at et2 (Izzo's Lambert solver, prograde and retrograde, up to `maxrev` revolutions). Returns a list of dicts sorted by total Δv: departure and arrival Δv (km/s) to leave x1 and to match x2's velocity, transfer velocities.
- `launch_azimuth(lat_deg, inc_deg)`: Inertial launch azimuths (deg from north) into inclination i from latitude φ: sin Az = cos i / cos φ; (ascending-node pass, descending-node pass); nan if \|φ\| \> i (no direct ascent).
- `rotation_assisted_azimuth(lat_deg, inc_deg, v_orbit, omega=7.292115e-05, R=6378.1366)`: Azimuth relative to the rotating Earth (deg) and the speed to add (km/s) for a circular-orbit speed v\_orbit, ascending pass.
- `launch_windows(el: Elements, body: Body, et0, lat_deg, lon_deg, days=1.0, step=60.0)`: Times (s from et0) when the site lies in the orbit plane (node moving with secular J2): list of dicts t, kind ('ascending' when the orbit passes the site going north), azimuth (deg).
- `density(h_km)`: Atmospheric density \[kg/m^3\] at altitude h (exponential model).
- `decay(h0_km, cd, area_to_mass, body: Body | None=None, h_end=120.0, max_years=200.0)`: Orbit-averaged decay of a near-circular orbit under drag: da/dt = -B ρ(a) sqrt(μ a), B = Cd A/m. Integrated in altitude with the time per km dt = -1/(da/dt), on a fine log grid (exact for this ODE: it is a quadrature). Returns dict t\_days (array), h\_km (array), lifetime\_days (to h\_end, inf beyond max\_years).
- `tle_checksum_ok(line)`: Modulo-10 checksum of a TLE line (digits add their value, '-' adds 1).
- `parse_tle(text)`: Two-line element set -\> dict(name, norad, et (TDB s), Elements in TEME≈J2000 equator, n\_rev\_day, bstar). The TLE's Kozai mean motion is converted to the Brouwer mean semi-major axis as SGP4's initialisation does (WGS-72 constants); the mean elements are then used as osculating ones. This is not SGP4: the state differs from SGP4's by a few km to tens of km (short-period terms, drag, TEME vs J2000).
- `visibility_circle(lat_deg, lon_deg, alt_km, min_el_deg, R, n=181)`: Sub-satellite points from which a spacecraft at altitude alt\_km is seen above min\_el from the station: a small circle of Earth central angle λ = acos(R cos ε / (R + h)) − ε (spherical Earth). Returns lon, lat \[deg\] (longitudes wrapped to ±180) and λ \[deg\].
- `lambert_scan(xa, eta, xb, etb, mu, delays, tofs, maxrev=1)`: Porkchop between two two-body states: leave orbit A after `delays` \[s\] from eta, arrive on orbit B after `tofs` \[s\]; both orbits propagated by Kepler (universal variables). Total Δv (km/s) = \|v1 − v\_A\| + \|v\_B − v2\|, best Lambert branch per cell (Izzo, up to `maxrev` revolutions). Returns dict(delays, tofs, dv (n\_delay, n\_tof), best=(i, j, dv1, dv2, v1, et\_dep, et\_arr)).
- `sun_elevation(lat_deg, lon_deg, body: Body, ets)`: Elevation of the Sun's centre (deg) at a station (geometric, no refraction).
- `optical_minutes(el: Elements, body: Body, et0, station, aos, los, sun_max_deg=-12.0, step=10.0)`: Minutes of a pass during which the spacecraft is fully sunlit (outside the central body's penumbra) and the station's Sun is below sun\_max\_deg.
- `relative_ric(xc, xd)`: Deputy relative to chief in the chief's rotating radial/in-track/ cross-track frame: position (km) and velocity (km/s) seen in that frame.
- `cw_propagate(x0, n, t)`: Clohessy–Wiltshire (Hill) solution about a circular chief orbit of mean motion n; x0 = (x radial, y in-track, z cross-track, and their rates). Curtis, 3rd ed., eqs. (7.51a), (7.51b), with x radial. Returns (len(t), 6).
- `relative_motion(xc, etc, xd, etd, mu, hours, n_out=600)`: Two-body propagation of chief and deputy from the later of their epochs and the relative motion in the chief's RIC frame, with the CW prediction from the initial relative state. Returns dict(t \[s\], ric (n,6), cw (n,6), range \[km\], min\_range, t\_min).
- `geo_inclination_drift(et0, days=365.25, n_out=800)`: Yearly growth of a GEO inclination vector from i = 0 under the Sun, the Moon and Earth J2 (ephemeris model). Returns dict(di\_deg\_per\_year, dv\_ms\_per\_year (north–south, v\_GEO · Δi), ivec (n, 2) \[deg\], t \[days\]).
- `geo_ns_budget(years)`: North–south budget for each calendar year (from 1 January).
- `sep_angle(target, ets)`: Sun–Earth–Probe angle (deg) of a body or NAIF id seen from the Earth.
- `solar_conjunctions(target, et0, et1, sep_max_deg=3.0, step_days=0.25)`: Intervals with SEP \< sep\_max (communications degrade near the Sun), each with its minimum SEP and date, and the oppositions (SEP maxima above 170°; superior planets only). Returns dict(t (et), sep, windows, oppositions).
- `geo_east_west(lon_deg, a=42164.17)`: Longitude acceleration from the Earth's triaxiality (J22) at a GEO longitude: λ̈ = 18 ω² J22 (R/a)² sin 2(λ − λ22) (stable points at λ22 ± 90°, i.e. 75.1°E and 104.9°W), and the east–west Δv per year that cancels it: Δv = a \|λ̈\| / 3 per unit time (from dλ̇/dt = −3 f\_t / a). Returns dict(accel\_deg\_day2, dv\_ms\_per\_year).
- `edelbaum(r1, r2, di, mu)`: Edelbaum's low-thrust transfer between circular orbits with a plane change di (rad), constant acceleration with optimal yaw: Δv = sqrt(v1² + v2² − 2 v1 v2 cos(π/2 · di)); T. N. Edelbaum, ARS Journal 31 (1961) 1079. From di = 2 rad (114.6°) on it is cheapest to go through infinity, and Δv stays at v1 + v2.
- `earth_moon_transfer(r_park, rp_moon, ra_moon=None, d_moon=384400.0)`: Patched-conic Hohmann transfer from a circular Earth parking orbit (radius r\_park) to the Moon's mean distance, then insertion at periapsis rp\_moon into a lunar orbit with apoapsis ra\_moon (default circular). Returns dict(tli, v\_inf, loi, total \[km/s\], tof \[s\]).
- `sweep2(el: Elements, body: Body, et0, span_days, var1, values1, var2, values2, output, progress=None)`: Two-input sweep of one output: grid (len(values1), len(values2)).
- `launch_asymptote(vinf_ecl)`: Declination and right ascension (deg) of an outgoing asymptote given in ecliptic J2000 (km/s), in EME2000 (the DLA/RLA convention of launch providers), and C3 (km²/s²).
- `moon_at(et)`: The Moon seen from the Earth's centre at et: distance (km), phase angle (deg, Sun–Moon–Earth), illuminated fraction, elongation from the Sun (deg), declination (deg, EME2000) and whether it is waxing.
- `arrival(vinf, el: Elements, body: Body)`: Arrival on a hyperbola with excess speed vinf (km/s) and periapsis at the orbit's periapsis radius: insertion Δv into the orbit there, the flyby turn angle if no burn is made, and the B-plane impact parameter. Returns dict(dv\_capture, v\_peri\_hyp, turn\_deg, b\_km).
- `body_elevation(target, lat_deg, lon_deg, body: Body, ets)`: Elevation (deg) of a target body's centre seen from a surface site of `body` (sphere of the mean equatorial radius, IAU body-fixed frame).
- `lunar_site(lat_deg, lon_deg, et0, days, step_hours=1.0)`: Sun and Earth seen from a lunar surface site (no terrain): elevations, share of time with the Sun's centre above the horizon, the longest continuous night, and the share of time with the Earth above it.
- `synchronous_radius(body: Body)`: Radius (km) of the circular equatorial orbit whose period equals the body's rotation period (GEO for the Earth, areostationary for Mars).
- `geo_graveyard(cr=1.5, area_to_mass=0.02, r_geo=42164.17)`: IADC re-orbit altitude above GEO, ΔH = 235 km + 1000 · Cr · A/m \[m²/kg\], and the Δv of a two-burn Hohmann raise from GEO to a circular orbit there.

### `halo.elements`

Orbital element representations, conversions, Jacobians, and Brouwer-Lyddane first-order J2 mean \<-\> osculating transformations. [Source](../../src/halo/elements.py)

- `coe_to_rv(coe, mu: float)`
- `rv_to_coe(rv, mu: float)`
- `pqw_to_eci_dcm(raan: float, inc: float, argp: float)`
- `rv_to_mee(rv, mu: float, *, retrograde: bool=False)`: Cartesian -\> Modified Equinoctial ``[p, f, g, h, k, L]`` (Walker 1985).
- `mee_to_rv(mee, mu: float, *, retrograde: bool=False)`: Modified Equinoctial ``[p, f, g, h, k, L]`` -\> Cartesian.
- `rv_to_spherical(rv)`: Cartesian -\> ``[r, ra, dec, v, fpa, az]`` (rad; azimuth clockwise from north).
- `spherical_to_rv(sph)`
- `rv_to_cylindrical(rv)`
- `cylindrical_to_rv(cyl)`
- `rv_to_delaunay(rv, mu: float)`
- `delaunay_to_rv(del_, mu: float)`
- `roe_from_states(x_chief, x_deputy, mu: float)`: D'Amico quasi-nonsingular ROE ``[da, dlambda, dex, dey, dix, diy]`` (dimensionless; multiply by ``a_c`` for meters/km).
- `deputy_state_from_roe(x_chief, roe, mu: float)`
- `convert(state, src: str, dst: str, mu: float=398600.435507)`
- `jacobian(state, src: str, dst: str, mu: float=398600.435507, rel_step: float=1e-07)`: 6x6 Jacobian ``d(dst)/d(src)`` via central differences with angle unwrapping.
- `brouwer_mean_to_osculating(coe_mean_M, j2: float=0.00108262668, r_eq: float=6378.1363)`: First-order J2 Brouwer-Lyddane mean ``[a, e, i, raan, argp, M]`` -\> osculating.
- `osculating_to_brouwer_mean(coe_osc_M, j2: float=0.00108262668, r_eq: float=6378.1363)`: First-order J2 Brouwer-Lyddane osculating ``[a, e, i, raan, argp, M]`` -\> mean.

### `halo.coverage`

Coverage and access for any trajectory against ground targets, bodies or other spacecraft. [Source](../../src/halo/coverage.py)

- class `Ephem`: Cubic Hermite interpolant of states relative to a body centre (J2000).
  - `span`
  - `from_spice(target, et0, et1, step=60.0, center='MOON', frame='J2000')`
  - `from_trajectory(traj, center='MOON', n_per_seg=400)`: Dimensional ephemeris-model (or two-body km/s) trajectory, re-centred.
  - `from_cr3bp(model, samples, et0, center='MOON')`: CR3BP samples (N, 7: tau, state) mapped to inertial J2000 at et = et0 + tau T\*, relative to `center`; T\* is the inverse of the mean motion of the primaries.
- class `GroundTarget` Fields: `name`, `lat`, `lon`, `alt`, `body`, `frame`.
  - `rotation(et)`
  - `position(et)`
- `elevation(target: GroundTarget, eph: Ephem, min_deg=0.0)`
- `sensor_cone(target_pos, eph: Ephem, boresight, half_angle_deg)`: boresight(et) -\> (n, 3) unit vectors; target\_pos(et) -\> (n, 3).
- `line_of_sight(p_from, p_to, radius)`: Clearance of the segment p\_from(et) -\> p\_to(et) from a sphere of `radius` at the origin (the ephemeris centre): \>= 0 when unobstructed.
- `range_limits(eph: Ephem, other, rmin=0.0, rmax=np.inf)`: other(et) -\> (n, 3) positions in the same frame and centre.
- `sun_elevation_at(target: GroundTarget, min_deg=0.0)`
- `sunlit(eph: Ephem, body_radius=None, *, conical: bool=True)`: Spacecraft in sunlight (`>= 0` when sunlit). With `conical=True` (default) uses the conical penumbra boundary (fully sunlit); with `conical=False` uses a point-Sun cylindrical sphere clearance.
- `body_position(name, center='MOON')`
- `access_windows(constraints, et0, et1, step=60.0, xtol=0.001)`: Windows \[(start, stop)\] where every g\_k(t) \>= 0 on \[et0, et1\]. A moment at which a condition only touches zero is not a window.
- `metrics(windows, et0, et1)`
- `union(*window_lists)`
- `nfold(window_lists, n, et0, et1, step=10.0)`: Windows where at least n of the window lists are in view (sampled).
- `grid_coverage(ephs, et0, et1, lats, lons, body='MOON', min_el=10.0, step=300.0)`: Percent coverage and maximum revisit gap on a lat/lon grid for a set of spacecraft (union coverage). Sampled at `step` (no root refinement).

### `halo.proximity`

Gravity of small bodies and forces other than gravity: \* Homogeneous triaxial ellipsoid gravity (Carlson elliptic integrals) \* Mascon gravity (potential, acceleration, gradient) \* Werner–Scheeres (1996) constant-density polyhedron gravity + ``.obj`` loader \* Surface slope & geopotential map \* Comet Marsden non-gravitational acceleration (A1, A2, A3) \* Yarkovsky diurnal semi-major axis drift [Source](../../src/halo/proximity.py)

- `mascon_gravity(r, positions, mus, *, gradient: bool=False)`: Exact N-mascon potential \[km²/s²\], acceleration \[km/s²\], and optional (3×3) gradient.
- `triaxial_ellipsoid_accel(r, mu: float, a: float, b: float, c: float)`: Exact exterior gravitational acceleration \[km/s²\] of a constant-density triaxial ellipsoid with semi-axes ``a, b, c`` \[km\] via Carlson's ``elliprd``.
- `load_obj_mesh(path: str | Path)`: Load triangulated Wavefront ``.obj`` surface mesh -\> ``(verts (V,3), faces (F,3))``.
- `list_shape_models()`: Return names of bundled offline NASA/ESA/JAXA minor-body shape models.
- `load_shape_model(name: str, *, scale_km: float | None=None)`: Load a bundled minor-body shape model from ``halo/data/shapes/<name>.npz``.
- `icosphere_mesh(radius: float=1.0, subdivisions: int=1)`: Generate a closed outward-oriented triangular icosphere mesh (for testing & sizing).
- `polyhedron_gravity(r, verts, faces, rho_kgm3: float)`: Werner & Scheeres (1996) exact constant-density polyhedron gravity.
- `surface_slope_and_geopotential(verts, faces, rho_kgm3: float, omega_vec)`: Compute facet-center gravitational + centrifugal slope \[deg\] and geopotential.
- `marsden_nongrav_accel(r_km, v_kms, A1: float, A2: float, A3: float=0.0, *, r0_au: float=2.808, alpha: float=0.1112620426, m: float=2.15, n: float=5.093, k: float=4.6142)`: Marsden–Sekanina–Yeomans comet non-gravitational acceleration \[km/s²\]. ``A1, A2, A3`` in ``AU/day²`` (radial, transverse, normal).
- `yarkovsky_dadt(a_au: float, e: float, obliquity_deg: float, diameter_km: float, *, density_kgm3: float=1300.0)`: First-order empirical diurnal Yarkovsky drift ``da/dt`` \[AU/Myr\] scaled from Bennu/Golevka (Bennu reference: D ≈ 0.49 km, a ≈ 1.126 AU, obliquity ≈ 178° -\> −1.9×10⁻³ AU/Myr).

## Frames and time

The equations are in [chapter 10](10-frames-and-time.md).

### `halo.rotations`

Direction cosine matrices (DCMs), written out in terms of the angles and in numbers. [Source](../../src/halo/rotations.py)

- `elementary(axis: int, angle: float)`: R1, R2 or R3 of an angle \[rad\].
- `skew(w)`: \[w\]x, with skew(w) @ r = w x r.
- `symbolic_elementary(axis: int, name: str, offset: int=0, sign: int=1)`: The elementary matrix as a 3 x 3 list of expressions. offset = 90: the angle is 90° + name; -90: 90° - name. sign = -1: the angle is -name.
- `multiply(A, B)`
- `terms(p)`: \[(factors, coefficient)\] in the order in which an expression is written.
- `text(p)`: An expression as text: 'cos ω cos Ω − sin ω cos i sin Ω'.
- `tex(p)`: An expression in LaTeX.
- `matrix_tex(rows)`: Rows of LaTeX elements as a matrix.
- `evaluate(p, values)`: An expression in numbers; values = {name: angle in rad}.
- class `Turn` Fields: `axis`, `name`, `offset`, `what`, `sign`.
  - `full(angle)`: The angle through which the axes turn \[rad\].
  - `label()`
  - `angle_tex()`: The angle of the turn in LaTeX: 90^\\circ+\\lambda.
  - `tex()`
  - `symbolic()`
- class `Sequence` Fields: `turns`.
  - `of(axes: str, names)`
  - `product()`: 'R₃(ω) R₁(i) R₃(Ω)': the last rotation on the left.
  - `product_tex()`
  - `steps(angles)`: \[(turn, its matrix, the product up to it)\] in the order of the turns.
  - `matrix(angles)`
  - `expressions()`
  - `symbolic()`: The nine elements of the product as text.
- `euler_angles(C, axes: str)`: (first, second, third angle \[rad\], singular) of a DCM for a sequence in the order of the turns.
- `axis_angle(C)`: (unit axis, angle in \[0, π\]): the single rotation of the axes equal to C. The axis has the same components in both frames.
- `quaternion(C)`: (q0, q1, q2, q3) with the scalar first and q0 \>= 0; q = (cos θ/2, axis sin θ/2) of the rotation of the axes.
- `state_matrix(C, omega)`: 6 x 6 matrix of position and velocity for new axes that turn at omega \[rad/s\], in components of the new axes.
- class `Case` Fields: `key`, `title`, `question`, `turns`, `angles`, `ranges`, `names`, `vector`, `unit`, `velocity`, `rate`, `note`.
- `case(key: str)`

### `halo.synodic`

Synodic frames of two bodies: from and to inertial axes on a date, and from one synodic frame to another. [Source](../../src/halo/synodic.py)

- class `Frame` Fields: `key`, `name`, `axes`, `centre`, `pair`.
  - `synodic`
- `frame(f)`
- class `Axes`: The synodic axes of one moment, from R, V \[km, km/s\] and A \[km/s^2\] of P2 relative to P1. Fields: `R`, `V`, `A`, `mu`.
  - `turn(r, v)`: Inertial position and velocity relative to the barycentre -\> components in the rotating frame \[km, km/s\].
  - `turn_back(q, qdot)`
  - `scale(q, qdot)`: km and km/s in the rotating frame -\> units of the frame.
  - `scale_back(x, xp)`
- `pair_state(f, et, axes='ECLIPJ2000', step=60.0)`: (R, V, A) of P2 relative to P1. SPICE gives R and V; A is the central difference of V over +- step seconds.
- `pair_mu(f)`
- `axes_of(f, et, axes='ECLIPJ2000')`
- class `Conversion`: Every intermediate number of a conversion. Positions in km and velocities in km/s unless a name says units. Fields: `old`, `new`, `et`, `axes`, `centre`, `state`, `a`, `b`, `qa`, `ra`, `first_a`, `x`, `first_b`, `rb`, `qb`, `result`, `C`.
- `conversion(state, et, old, new)`
- `convert(state, et, old, new)`: One state in another frame. Synodic frames: units of the pair; inertial frames: km and km/s.
- class `Turned`: The angle by which a pair has turned since et0, tau(t) = integral of omega\_z dt, and its inverse. In a synodic frame this is the time in units of the frame when the unit 1/omega\_z changes; on a circular orbit it is (t - et0)/T\*.
  - `angle(et)`
  - `time(tau)`: The moment at which the pair has turned by tau \[rad\].
- `convert_many(states, et, old, new)`: `convert` for the states (n, 6) at the times et (n,), all at once.
- class `Circular`: From the synodic frame of a small pair (Earth–Moon) to that of the large pair (Sun–Earth), whose second body is the barycentre of the small pair. All orbits are circular and in one plane. theta: angle of the small pair's x-axis, measured from the large pair's x-axis \[rad\]. Fields: `l1`, `t1`, `mu2`, `l2`, `t2`.
  - `k`
  - `g`
  - `forward(state, theta)`
  - `back(state, theta)`
- `circular(small='earth-moon', large='sun-earth')`

### `halo.spice`

SPICE as the single source of truth for time, frames and ephemerides. [Source](../../src/halo/spice.py)

- `naif(name: str)`
- `kernel_path(name)`: Where a kernel is: in KERNEL\_DIR or, if it is not there, in the installed application.
- `load(*paths)`
- `activate(path, body: int | None=None)`: Load an SPK and give it precedence for `body`: when another kernel with the same body id was loaded later (a different orbit solution), this one is unloaded and loaded again so that SPICE reads it first.
- `ensure_default_kernels(auto_fetch: bool=True)`: Paths of the default kernels; missing ones are downloaded when auto\_fetch is set.
- `load_default()`
- `loaded()`
- `kernel_hash()`: Content SHA-256 hash of loaded kernels (cached by path/size/mtime\_ns).
- `clear()`
- `utc2et(utc)`
- `epoch(text, scale='UTC')`: TDB seconds past J2000 of a date in one of the time scales UTC, TDB (ET), TT (TDT), TAI or GPS.
- `et2utc(et, fmt='ISOC', prec=3)`
- `mjd2000_to_et(mjd)`: MJD2000 (days from 2000-01-01 00:00, read as TDB) to TDB seconds past J2000.
- `et_to_mjd2000(et)`
- `gm(body: str, *, source: str='spice')`: Gravitational parameter \[km^3/s^2\]. Reads the SPICE kernel pool first when `source='spice'` (the default), falling back to `constants.GM`.
- `radius(body: str, *, source: str='spice')`: Equatorial radius \[km\]. Reads the SPICE kernel pool first when `source='spice'` (the default), falling back to `constants.RADIUS`.
- `state(target: str, et, center: str='SUN', frame: str='ECLIPJ2000', abcorr='NONE')`: Geometric state(s) \[km, km/s\]; et scalar -\> (6,), array -\> (n, 6).
- `position(target, et, center='SUN', frame='ECLIPJ2000')`
- `xform(frame_from: str, frame_to: str, et)`: 6x6 state transformation matrix.
- `synodic_basis(p1: str, p2: str, et: float, frame='J2000', dt=None)`: Instantaneous rotating basis of the p1-p2 pair at et.
- `synodic_to_inertial(x, et, p1='EARTH', p2='MOON', frame='J2000', center=None, basis=None)`: Nondimensional synodic state(s) (barycentric, CR3BP units with the instantaneous distance as length unit and 1/theta\_dot as time unit) to a dimensional inertial state relative to `center` (default p1).
- `inertial_to_synodic(X, et, p1='EARTH', p2='MOON', frame='J2000', center=None, basis=None)`: Inverse of synodic\_to\_inertial.
- class `EphemerisTable`: Chebyshev fit of body positions relative to a centre, uploaded to a Fortran table slot. Positions are stored in L\* units with time tau = (et - et\_ref) / T\*. Velocities come from the derivative of the position fit, unless the source returns (n, 6) states and fit\_velocity=True, in which case velocities are fitted separately (for sources whose velocity is not d(position)/dt, such as osculating-element approximations).
  - `upload(*, force: bool=False)`
  - `eval(body, et)`: State(s) of body from the table (dimensional, relative to centre).
  - `fit_error(n=200)`: Max position error \[km\] against the source sampled across all segments.

### `halo.earth`

Which way the Earth is turned at a given time. [Source](../../src/halo/earth.py)

- `earth_fixed(et, eop=None)`: (n, 3, 3) rotations from J2000 (ICRF) to the axes fixed to the Earth, at `et` (TDB seconds past J2000).
- `body_fixed(body: str, et, frame: str='J2000')`: (n, 3, 3) rotations from the inertial `frame` to the axes fixed to `body`: `earth_fixed` for the Earth and the IAU model of SPICE for the others. `body` may also be the name of a frame, such as ITRF93 or MOON\_ME, if its kernel is loaded.

### `halo.time`

Split-precision time systems, epochs, durations, and Earth orientation (EOP). [Source](../../src/halo/time.py)

- `tai_minus_utc(mjd_utc: float)`: TAI - UTC \[s\] from loaded SPICE LSK (falling back to built-in table).
- class `EOPRecord` Fields: `mjd`, `xp_rad`, `yp_rad`, `ut1_utc`, `dx_rad`, `dy_rad`.
- class `EOPTable`: Earth Orientation Parameters table with linear interpolation.
  - `at(mjd_utc: float)`
  - `from_finals2000a(path: str | Path)`: Parse an IERS finals2000A.all / finals2000A.data fixed-width file.
- `set_default_eop(table: Optional[EOPTable])`
- `default_eop()`
- class `Epoch`: Split-precision epoch ``(mjd_day, sec)`` in a declared time scale. Fields: `mjd_day`, `sec`, `scale`.
  - `from_mjd(mjd: float, scale: str='TDB')`
  - `from_mjd2000(mjd2000: float, scale: str='TDB')`
  - `from_jd(jd: float, scale: str='TDB')`
  - `from_et(et: float)`: From SPICE ET (TDB seconds past J2000 = 2000-01-01 12:00:00 TDB).
  - `parse(text: str, default_scale: str='UTC')`: Parse ISO-8601 / CCSDS / SPICE epoch strings, e.g. '2030-01-01T00:00:00 TDB'.
  - `mjd`
  - `mjd2000`
  - `jd`
  - `et`: TDB seconds past J2000.
  - `to_scale(scale: str, eop: Optional[EOPTable]=None)`
  - `era(eop: Optional[EOPTable]=None)`: IAU 2000 Earth Rotation Angle \[rad\] in \[0, 2π).
  - `gmst(eop: Optional[EOPTable]=None)`: IAU 2006 Greenwich Mean Sidereal Time \[rad\] in \[0, 2π).
  - `iso(prec: int=6, with_scale: bool=True)`
  - `to_dict()`
  - `from_dict(d: dict)`
- `offset_series(t_start: Epoch, t_end: Epoch, n: int=400, eop: Optional[EOPTable]=None)`: Time-scale differences relative to TT over ``[t_start, t_end]`` \[s\], for the educational Time-Scale & EOP Explorer.

### `halo.jpl`

Client for the JPL SSD/CNEOS APIs (ssd-api.jpl.nasa.gov). [Source](../../src/halo/jpl.py)

- class `JPLError`
- `get(api: str, params: dict | None=None, *, refresh: bool=False, timeout: float=120.0)`: GET {BASE}/{api}.api with params; returns parsed JSON (cached).
- `periodic_orbits(sys='earth-moon', family='halo', libr=None, branch=None, **kw)`: Three-Body Periodic Orbits catalogue (states in nondimensional units).
- `sbdb(sstr: str, **kw)`: Single small-body record (orbit, physical parameters, close approaches).
- `sbdb_query(fields, sb_cdata=None, limit=None, **kw)`: Catalogue query. fields: list of field names; sb\_cdata: constraint dict in the SBDB filter syntax, e.g. {"AND": \["a\|LT\|1.5", "e\|LT\|0.2"\]}.
- `mdesign(**kw)`: SB Mission Design: mode A (accessible targets), Q (stored options), M (porkchop grid), T (objects near a heliocentric orbit).
- `nhats(**kw)`
- `cad(**kw)`
- `horizons_spk(command: str, start: str, stop: str, out: Path, **kw)`: Download a binary SPK for a small body via Horizons (EPHEM\_TYPE=SPK).
- `horizons_vectors(command: str, start: str, stop: str, step: str='1 d', center: str='500@10', ref_plane: str='ECLIPTIC')`: Horizons state vectors (TDB, km, km/s). Returns (jd\_tdb (n,), states (n, 6)).
- `table(data: dict, fields_key='fields', rows_key='data')`: JPL list-of-lists replies as a list of dicts.

## Transfers

The equations are in [chapter 11](11-transfers.md).

### `halo.orbit_transfer`

Transfers from a circular parking orbit to a periodic orbit of the three-body problem. [Source](../../src/halo/orbit_transfer.py)

- `orbit_size(orbit, kind)`: The size \[km\] that names an orbit of a family: see SIZES.
- `target_orbit(system: str, name: str, size_km: float | None=None)`: An orbit of TARGETS with the wanted size: the first member of the family that has it, corrected to 0.1 km.
- class `Home`: The body the transfer leaves from: the planet of a planet-moon pair, the planet of a Sun-planet pair.
  - `relative(x)`: Position and velocity from the body in axes that do not turn, in the units of the model.
  - `departure(r, v)`: Burn \[km/s\] from the circular orbit of radius r \[km\] to the speed v \[km/s\] at the periapsis.
- class `Transfer`: Burns, arcs and times of one transfer. Times count from departure. Fields: `orbit`, `phase`, `coast_days`, `side`, `burns`, `arcs`, `times`, `days`, `inclination`, `altitude`, `flyby_altitude`, `closest`, `notes`.
  - `dv_departure`
  - `dv_after`: All burns after the departure \[m/s\].
  - `total_ms`
- `scan(orbit, *, h_km=185.0, t_max_days=30.0, phases=60, step_days=None, eps_km=None, cancel=None)`: Transfers with an arrival burn along the velocity, over the phase of the orbit and the time on its manifold.
- `along_velocity(orbit, phase, coast_days, side, *, h_km=185.0, t_max_days=60.0, eps_km=None, n=31)`: The same for given phases, times on the manifold and sides (arrays of one length); cases without a transfer are left out. `n` burns between -0.3 and 1.2 km/s are tried before the root is refined: two roots closer than one step are missed.
- `closest_on_manifold(orbit, side, *, t_max_days=300.0, eps_km=None, n=4000)`: The point of one branch of the stable manifold closest to the home body: distance \[km\], speed \[km/s\] in axes that do not turn, inclination \[deg\], time to the orbit \[days\] and phase. `side` is +1 or -1.
- `front(days, total, gain=5.0)`: Indices of the transfers worth their time, by increasing time: each saves at least `gain` m/s on all the faster ones. The cheapest of all is always the last one.
- `direct(orbit, *, h_km=185.0, t_max_days=30.0, n=6, eps_km=None, grid=None, progress=None, cancel=None)`: Transfers with one burn on arrival, on the orbit itself or on its stable manifold.
- `flyby(orbit, *, h_km=185.0, t_max_days=8.0, h_flyby_km=100.0, inclination=None, count=16, step_days=0.5, seed=1, faster=True, progress=None, cancel=None)`: Transfers with a burn close to the second body and a burn on arrival.
- `search(system='earth-moon', target='NRHO in 9:2 resonance (south)', size_km=None, *, x0=None, period=None, route='direct', h_km=185.0, t_max_days=20.0, h_flyby_km=100.0, inclination=None, progress=None, cancel=None)`: Orbit, scan and transfers in one call, for the page of the app: see `target_orbit`, `scan`, `direct` and `flyby`.

### `halo.moon_transfer`

Direct transfer from a low Earth orbit to a circular orbit about the Moon. [Source](../../src/halo/moon_transfer.py)

- `time_to_radius(c3, rp, r)`: Time \[s\] from perigee rp to radius r on the outbound branch of the conic with energy c3/2.
- `c3_for(rp, r, tof)`: C3 \[km²/s²\] of the transfer that takes `tof` seconds from perigee rp to radius r.
- `transfer(et_arr, tof, h_leo=185.0, inc_deg=28.5, h_moon=100.0, node=1)`: One patched-conic transfer. node = ±1 chooses one of the two planes of inclination `inc_deg` through the Moon; when the declination of the Moon is larger than the inclination, the plane is as inclined as the declination. Vectors are geocentric J2000. Returns None when the flight time is too long.
- `conic_path(s, t)`: Geocentric positions \[km\] on the patched conic at the times t \[s\] after injection.
- `search(et0, et1, tof_days=(2.5, 6.0), h_leo=185.0, inc_deg=28.5, h_moon=100.0, n=5, step=0.25)`: Cheapest transfers leaving between et0 and et1, at least a day apart, and the grid behind them.
- `integrate(s, tol_km=1.0)`: The transfer in the point-mass model of the Earth, the Moon and the Sun (DE440).

### `halo.departure`

Low-energy departure options that feed the interplanetary search. [Source](../../src/halo/departure.py)

- `hyperbola_through_point(r, vinf, mu=MU_E)`: Velocity at position r on the hyperbola whose outgoing asymptotic velocity is `vinf` (vector), as a list with one element; an empty list when r is parallel to vinf, because the plane is not defined then.
- `vinf_of(r, v, mu=MU_E)`: Outgoing asymptotic velocity vector of a hyperbolic state.
- `tli_radial_speed_sq(r, C3, r_leo, mu=MU_E)`: Radial speed squared at radius r on the conic of energy C3 with perigee r\_leo, and a scale-aware roundoff tolerance. vr^2 \< -tol: the radius lies beyond apogee (unreachable); \|vr^2\| \<= tol: tangent at apogee.
- `tli_reachable(r, C3, r_leo, mu=MU_E)`
- `verify_lga(info, vinf_E, *, r_leo, moon_state, mu=MU_E, tol_km=1.0, tol_kms=1e-06)`: Independent reconstruction of a lunar-assist candidate in the declared two-body model: rebuild the trans-lunar state at the encounter, propagate it back to perigee (radius r\_leo, energy C3/2) and forward again to the Moon's position at the encounter epoch, and check the outgoing asymptote. Returns a dict of errors and ok.
- `lga_departure(vinf_E, et_dep, *, window_days=6.0, r_leo=C.RADIUS['EARTH'] + 200.0, h_min=100.0, frame='J2000', n_t=121, n_psi=72, c3_range=(-2.2, -0.5), moon_state=None, before_only=False)`: Search a lunar gravity-assist departure delivering the geocentric asymptotic velocity vinf\_E \[km/s, `frame`\] around epoch et\_dep.
- `manifold_exits(orbit, *, branch=1, n=120, exit_radius_km=1500000.0, t_max=12.0)`: Exit states of the unstable manifold of a Sun-Earth libration orbit at distance exit\_radius\_km from the Earth. Returns (tau\_exit, states) in CR3BP units.
- `manifold_porkchop(orbit, target, dep_mjd, tof_days, *, branch=1, n=120, exit_radius_km=1500000.0, maxrev=0, w_arr=1.0, p2='EARTH_BARYCENTER', frame='ECLIPJ2000')`: Porkchop where the departure is an exit state of the libration-orbit unstable manifold. Cell value = min over manifold members of \|v\_lambert - v\_exit\| + w\_arr \|v\_inf,arr\|. Also returns the direct (Earth v\_inf) porkchop for comparison and the manifold transit time.

### `halo.burn_search`

The cheapest burn that raises an orbit: a small trajectory optimisation with two answers to find, when and how much. [Source](../../src/halo/burn_search.py)

- class `Problem` Fields: `a`, `e`, `i`, `raan`, `argp`, `nu`, `a_target`, `free`, `fixed`, `mu`, `dv_max`.
  - `period`
  - `n_vars`
  - `axes()`: Unit vectors to the closest point of the orbit and 90° ahead of it, in the orbit plane.
  - `anomaly(tau)`: Eccentric anomaly after `tau` periods, from Kepler's equation.
  - `state(tau)`: Position \[km\] and velocity \[km/s\] after `tau` periods, arrays (..., 3).
  - `direction(r, v, alpha=0.0)`: Unit vector of the burn. In the free case alpha \[rad\] is measured from the velocity, positive away from the Earth.
  - `delta_v(tau, alpha=0.0)`: Size of the burn \[km/s\], negative when it points against `direction`: the smaller root of \|v + Δv u\| = v₂.
  - `cost(x)`: \|Δv\| at x = (time in periods, angle in quarter turns); the last axis of x holds the variables.
  - `after(tau, alpha=0.0)`: State after the manoeuvre and the manoeuvre vector.
  - `best()`: The smallest burn of all: a fine grid over the time, then Newton's method; the angle is zero if it is free.
  - `slope(x, h=1e-05)`: Gradient and matrix of second derivatives of the cost, from differences.
  - `search(method='descent', start=(0.35,), *, steps=40, tol=1e-06, seed=1, members=24)`: The steps of a method from an initial guess: a list of dicts with x, cost and slope, for the population also all its members.
  - `inside(x)`: The same burn with the time in \[0, 1) and the angle between -90° and 90°.

### `halo.refine`

Refine a patched-conic MGA / MGA-1DSM solution in the ephemeris N-body model by multiple shooting. [Source](../../src/halo/refine.py)

- class `Terminal`: Terminal encounter condition of a refined leg, declared before the run. Fields: `kind`, `rp`, `beta`, `r_entry`, `gamma_deg`, `tol_rp_km`, `tol_beta_deg`, `tol_alt_km`, `tol_gamma_deg`, `tol_pos_km`, `tol_vel_ms`, `meta`.
- `entry_interface_state(vinf, r_entry, gamma_deg, beta, mu)`: Planet-relative state at the inbound crossing of r\_entry on the hyperbola with incoming asymptote vinf, flight-path angle gamma (\< 0) at r\_entry and B-plane angle beta; also returns the time from that crossing to periapsis \[s\].
- `hyperbolic_lag(V, rp, mu, r)`: Time from radius r to periapsis on the hyperbola (v\_inf V, periapsis rp) minus the straight-line time r / V of the patched conic, which reaches the planet's centre at the node epoch: the periapsis epoch that keeps the approach point at radius r in step with the patched arc is node + lag.
- `crossing_conditions(rel, mu, R_body)`: Altitude, radial-velocity sign, speed and flight-path angle of a planet-relative state (an entry needs the radial velocity \< 0).
- `mga_patch_points(prob, x, *, per_leg=4, dt_fb_days=None, d_dep=1000000.0, return_flybys=False, terminal=None)`: Patch states (n, 6) \[km, km/s\], epochs (n,) \[TDB s\] and the indices of patch points that allow an impulse.
- `periapsis_from_bplane(vinf, rp, beta, mu)`: Planet-relative periapsis state of the hyperbola with incoming asymptote vinf (vector), periapsis radius rp and B-plane angle beta (from T towards R, T = S x k / \|S x k\|, R = S x T, k the ecliptic pole).
- `bplane_from_state(rel, mu)`: Inverse of periapsis\_from\_bplane for the osculating hyperbola of a planet-relative state (exact at periapsis; elsewhere the periapsis of the same conic). Returns (vinf vector, rp, beta).
- class `FlybyChart`: Reparameterisation of a MultipleShooting decision vector X in which the state of every flyby periapsis node k is given by (v\_inf (3), r\_p, B-plane angle) relative to the planet at the node epoch t\_k: x\_k = x\_planet(t\_k) + periapsis\_from\_bplane(v\_inf, r\_p, beta) The periapsis condition then holds by construction and the minimum flyby radius is a simple bound on r\_p. P = \[X without those states, 5 per flyby\]; the box (lo, hi) is the trust box of X for the kept entries, and for each flyby v\_inf +/- (0.25 \|v\_inf\| + 0.5 km/s), r\_p in \[r\_min, 3 max(r\_p, r\_min)\], beta +/- pi. dX/dP: the chart by central differences, planet motion by central differences of the SPICE state (both closed-form, error \~1e-12).
  - `planet(body, tau, h=600.0)`: Planet state in model units at model time tau and its tau-derivative.
  - `to_X(P)`
  - `from_X(X)`
  - `jac(P)`
  - `restore_feasibility(tol=1e-10, maxiter=30)`: Minimum-norm Newton on the continuity residual in the normalised chart variables, so that the NLP starts continuous with every flyby node at periapsis. Updates p0; returns the Newton result.
- `refine_mga(prob, x, *, per_leg=4, bodies=None, tol=1e-09, verbose=False, max_step=None, mode='feasibility', vinf_dep_max=None, maxiter=60, nlp='reduced', terminal: Terminal | None=None)`: Multiple-shooting refinement of an MGA / MGA-1DSM solution in the Sun-centred DE440 point-mass model. Returns (ShootingResult, info).
- `entry_crossing(eph, x0, t0, t_end, body, r_entry, search_s, n=6000)`: First crossing of r\_entry around `body` after t\_end on the trajectory integrated from (x0, t0): epoch, inertial and body-relative states. The crossing is located on dense output and refined by bisection.
- `repropagate(res, eph, rtol=1e-13, atol=1e-14)`: Independent check of a shooting solution: one forward propagation from the first patch state with tighter tolerances, applying at each node the recorded impulse (the velocity jump of the solution); reports the position \[km\] and velocity \[m/s\] departures at every patch point.
- `terminal_report(prob, res, eph, terminal, x_target=None)`: Terminal condition of the refined leg, measured on the integrated trajectory (not on the solver's variables): flyby periapsis radius and B-plane angle, entry-interface crossing, rendezvous miss and matching burn.
- `flyby_altitudes(prob, res, eph, n=300)`: Closest approach altitude \[km\] to every intermediate body of the sequence along the integrated refined trajectory.
- `summarise(prob, res, eph)`: Departure v\_inf, impulses and arrival conditions of a refined solution.
- `soi_switched_propagate(x0, et0: float, et1: float, *, center0: str='SUN', bodies_list: tuple[str, ...]=('SUN', 'MERCURY', 'VENUS', 'EARTH', 'MOON', 'MARS', 'JUPITER', 'SATURN'), frame: str='J2000', rtol: float=1e-13, atol: float=1e-13, soi_scale: float=1.0)`: Propagate an N-body arc while automatically switching the integration center whenever the spacecraft enters/exits a planet's Laplace SOI ``r_SOI = a * (m / M)^(2/5)`` (eliminates catastrophic subtraction during close flybys and Earth entry).

### `halo.cislunar`

NRHO & Cislunar Mission Design Workbench. [Source](../../src/halo/cislunar.py)

- `conical_shadow_factor(r_sc, r_sun, r_occ, R_occ: float, R_sun: float=R_SUN_KM)`: Sunlit fraction nu in \[0, 1\] using Montenbruck & Gill Eq. (3.85) conical model.
- `get_catalog_orbit(name: str, *, refine: bool=True)`: Return an Earth–Moon ``PeriodicOrbit`` from the offline catalog (optionally Newton-refined).
- `orbit_metrics(po: cr3bp.PeriodicOrbit)`: Compute perilune, apolune, period \[d\], Jacobi constant, and stability index.
- `find_synodic_resonance(p: int=9, q: int=2, family: cr3bp.OrbitFamily | None=None)`: The orbit that makes ``p`` revolutions while the Moon passes the direction of the Sun ``q`` times, ``p * period = q * synodic month``.
- `eclipse_phasing_scan(po: cr3bp.PeriodicOrbit, et0: float, *, years: float=0.5, n_phases: int=18, step_hours: float=2.0)`: Sweep initial orbit phase over ``years`` and measure total/max Earth & Moon eclipse duration.
- `stack_ephemeris(po: cr3bp.PeriodicOrbit, et0: float, *, revs: int=4, nodes_per_rev: int=4, max_iter: int=8)`: Stack ``revs`` revolutions of ``po`` into a continuous Earth–Moon–Sun DE440 N-body trajectory using minimum-norm multiple shooting (position continuity; reports residual Δv).
- `station_keeping_nrho(po: cr3bp.PeriodicOrbit, *, revs: int=8, horizon_revs: float=2.5, nav_sigma_km: float=1.0, nav_sigma_mms: float=10.0, gates_fixed_mms: float=1.5, gates_prop: float=0.01, min_burn_mms: float=5.0, n_mc: int=4, seed: int=0)`: Monte Carlo NRHO ``x``-axis-crossing ``v_x`` station-keeping (Gateway-style).
- `elfo_design(a_km: float=9750.7, e: float=0.6, inc_deg: float=56.0, argp_deg: float=90.0, min_el_deg: float=10.0)`: Elliptical Lunar Frozen Orbit (ELFO) geometry and south-pole visibility estimate.

### `halo.launch_window`

When a launch site lies in the plane of an orbit, in which direction to launch, and what the climb looks like. [Source](../../src/halo/launch_window.py)

- class `LaunchSite` Fields: `name`, `lat_deg`, `lon_deg`, `alt_km`, `az_range_deg`, `country`.
- `geocentric_latitude(lat_deg: float)`: Latitude of the position vector of a site \[deg\], from its latitude on the map (WGS-84).
- `launch_azimuth(lat_deg: float, inc_deg: float, *, v_orb_kms: float=7.75, node: str='ascending')`: Azimuth of the orbit over a site of geocentric latitude `lat_deg`: in inertial axes, sin Az = cos i / cos φ, and relative to the turning Earth; the longitude Δλ between the node and the site, sin Δλ = tan φ / tan i; and the change of plane at the speed `v_orb_kms` when the latitude is higher than the inclination.
- `compute_launch_windows(site_lat_deg: float, site_lon_deg: float, target_inc_deg: float, target_raan_deg: float, start_utc: str='2028-10-01T00:00:00', *, n_days: int=5, target_hp_km: float=400.0, target_ha_km: float=400.0, az_range_deg: tuple[float, float] | None=None)`: Launch times into the plane (inclination, right ascension of the node, J2000 axes): one ascending and one descending pass per day. The estimate from spherical trigonometry is corrected with the direction of the site from `halo.earth`, until the site lies in the plane; where it never does, the time of the closest approach is given.
- `illustrate_ascent(vehicle_name: str, site_lat_deg: float, site_lon_deg: float, site_alt_km: float, launch_utc: str, target_hp_km: float, target_ha_km: float, target_inc_deg: float, target_raan_deg: float, *, node: str='ascending', n_samples: int=320, coast_s: float=240.0)`: A climb from the pad into the target plane, for the 3D view: a smooth curve with assumed stage times, not a simulation of the rocket. Returns positions (inertial, Earth-fixed, seen from the pad), the angles from the pad, the direction of the nose and the marks. After the insertion the path is the Kepler orbit.

### `halo.launch_vehicles`

Rockets: published payload against launch energy, fairing size, and which can launch a given spacecraft. [Source](../../src/halo/launch_vehicles.py)

- class `LaunchSite` Fields: `name`, `lat_deg`, `lon_deg`, `country`, `note`.
- `hohmann_c3(a_au)`: Launch energy \[km²/s²\] of the Hohmann transfer from the Earth's orbit to a circular orbit of radius a\_au.
- class `LaunchVehicleSpec` Fields: `name`, `provider`, `status`, `curve`, `leo_kg`, `gto_kg`, `fairing_diam_m`, `fairing_cyl_h_m`, `fairing_total_h_m`, `height_m`, `stages`, `propellants`, `default_site`, `color`, `source`, `url`, `source_short`, `notes`.
  - `c3_km2s2`
  - `mass_kg`
  - `payload(c3: float)`: (payload \[kg\], remark) at `c3` \[km²/s²\]; nan with the reason when nothing is published.
  - `payload_at_c3(c3: float)`
  - `fairing_radius_at_z(z_m: float)`: Usable inner radius \[m\] at height ``z_m`` above payload attach fitting.
  - `fairing_fits(sc_diam_m: float, sc_height_m: float)`: Check whether a stowed cylinder ``(sc_diam_m, sc_height_m)`` fits.
- `rank_vehicles(c3_km2s2: float, wet_mass_kg: float, *, sc_diam_m: float=2.0, sc_height_m: float=3.0, status=None)`: The rockets for a launch energy, a launch mass and a stowed size: first those that can launch it, the tightest fit first; then the others. `status`: only rockets with one of these states.

### `halo.route`

From a body of the atlas to the page that designs a mission to it. [Source](../../src/halo/route.py)

- class `Route` Fields: `body`, `page`, `target`, `name`, `planet`, `preset`, `note`.
- `presets()`
- `preset(key: str)`: Launch window, flybys and arrival to start from; empty when there is none.
- `to_body(key: str)`

## Data, files and checks

### `halo.bodies`

Unified physical body catalog for halo. [Source](../../src/halo/bodies.py)

- class `BodyData` Fields: `name`, `naif_id`, `gm`, `radius`, `flattening`, `j2`, `j3`, `j22`, `lambda22_deg`, `r_ref`, `omega`, `sma`, `parent`, `year_days`, `body_fixed`, `safe_factor`.
  - `radius_eq`
  - `rotation_period_s`
  - `hill_radius()`
  - `r_polar`
  - `r_mean`
  - `ref_radius`
  - `safe_radius`
  - `frame`
  - `ecc2`: First eccentricity squared of the reference ellipsoid.
- `get(name: str)`
- `get_body(name: str)`
- `names()`
- `register(body: BodyData)`

### `halo.constants`

Physical constants (km, s, kg) and three-body system presets. [Source](../../src/halo/constants.py)

- `gm_of_system(body: str)`: GM of what sits at the position Halo uses for `body`: for Mars and the giant planets that is the barycentre of the planet and its moons, so their mass is included.

### `halo.trajectory`

Common trajectory representation: segments (arcs) joined at nodes. [Source](../../src/halo/trajectory.py)

- class `Segment`: One continuous arc in one model. Fields: `model`, `t0`, `tf`, `x0`, `kind`, `frame`, `samples`, `stm`, `provenance`, `id`.
  - `duration`
  - `propagate(stm=False, n=400, **kw)`
  - `xf`
  - `meta()`
- class `Node`: Where segments meet, and the constraints that hold there. Fields: `epoch`, `body`, `incoming`, `outgoing`, `constraints`, `events`, `id`.
  - `dv()`
- class `Trajectory` Fields: `segments`, `nodes`, `scenario`, `objective`, `fidelity`, `created`, `code_version`, `meta`.
  - `add_segment(seg: Segment, start: Node | None=None, end: Node | None=None)`
  - `chain(segments, bodies=None, **kw)`: Linear chain: node\_i -\> seg\_i -\> node\_{i+1}.
  - `segment(sid)`
  - `node(nid)`
  - `is_chain()`
  - `ordered()`: Segments in chain order (for chains).
  - `total_dv()`
  - `to_dict()`
  - `save(path)`
  - `save_group(h)`: Write into an open HDF5 file or group (several trajectories per file).
  - `load(path)`
  - `load_group(h)`

### `halo.mission`

The selected mission candidate as one trajectory: summary, Delta-v budget, export preview, OEM/SPK export and save/reopen all read the same object. [Source](../../src/halo/mission.py)

- `candidate_id(sol)`: Stable identifier of a candidate: sequence and decision vectors.
- `injection_dv(vinf, r_park=R_PARK, mu=C.GM['EARTH'])`: Impulse from a circular parking orbit to a hyperbolic excess speed vinf.
- `build_trajectory(sol, state_fn, *, fidelity='patched', n_stay=150, names=None, sources=None)`: state\_fn(key, et array) -\> (n, 6) heliocentric ECLIPJ2000 states of a body (planet or small body). names: display names by key; sources: ephemeris descriptions by key (recorded on the stay segments and in meta).
- `budget(tr, sol, fidelity)`: Launcher and onboard items from the trajectory's node events; the ephemeris fidelity takes the launch and arrival values of the refinement.
- `export_preview(tr)`
- `write_oem(tr, path, originator='halo', *, version='2.0', time_system='TDB', object_name='HALO-SC', object_id='0000-000A', interpolation='HERMITE', interpolation_degree=7)`: CCSDS OEM 2.0/3.0 (KVN), one segment (META block) per trajectory segment in strictly chronological order, rotated from ECLIPJ2000 to EME2000.
- `write_spk(tr, path, body=BODY_ID, degree=7)`: SPK type 13 with one segment per trajectory segment (ECLIPJ2000; centre Sun or Earth or any SPICE body).
- `save_mission(path, trajectories: dict, meta: dict)`: One HDF5 file: mission metadata (JSON) and one group per fidelity.
- `load_mission(path)`

### `halo.missions`

Trajectories of flown missions for display: catalogue (manifest written by tools/fetch\_mission\_kernels.py), kernel loading, sampling in three frames and automatic detection of planetary encounters. [Source](../../src/halo/missions.py)

- `catalogue()`: Missions with their kernel provenance.
- `entry(name)`
- `load(e)`
- `trajectory(name, n=3000, frame='sun', span=None)`: Sampled trajectory over the kernel coverage (or span = (et0, et1)): times \[MJD2000\], positions \[km\] and speeds \[km/s\] in the frame, encounters, and the planets to draw.
- `to_frame(X, E, frame)`
- `encounters(e, et, X)`: Closest approaches to the planets and the Moon below a body-specific distance, refined on a fine grid around each sampled minimum. A pass bound to the body (negative two-body energy) is an orbit, not a flyby: only the first periapsis of an orbit phase is kept (kind 'orbit').

### `halo.mission_kernels`

Mission trajectories bundled with Halo, read by the Missions tab of the atlas. [Source](../../src/halo/mission_kernels.py)

- `et_to_utc_str(et_s: float, seconds: bool=False)`: SPICE TDB seconds past J2000 -\> ISO UTC string, with the leap seconds of its date (TDB is taken as TT: below 2 ms).
- `cubic(t, r, v, at)`: Cubic Hermite interpolation: positions at the times `at` from times `t` (n,), positions `r` (n, 3) and velocities `v` (n, 3).
- `cubic_rate(t, r, v, at)`: The velocity of the same cubic.
- `fine_times(t, v, max_turn=MAX_TURN, max_points=MAX_POINTS)`: The times `t` and others between them, so that the velocity turns by `max_turn` degrees at most from one to the next.
- class `MissionKernelPhase` Fields: `phase_id`, `title`, `central_body`, `frame_label`, `ets`, `sc_r_km`, `sc_v_km_s`, `bodies_r_km`, `extra_curves_km`, `events`, `summary`, `is_impact_view`, `sc_r_rot_km`, `extra_rot_curves_km`, `rot_frame_label`, `burn_markers`, `states`, `check_km`, `check_dates`, `extent_km`, `source`.
- class `MissionKernelBundle` Fields: `mission_key`, `title`, `source`, `phases`, `visits`.
- `predicted_from(key: str)`: Time (s past J2000) from which the trajectory of the mission is predicted or planned; inf if all of it was measured.
- `list_mission_kernels()`: Return all mission keys that have a bundled ``*_mission_kernel.npz`` file.
- `has_mission_kernel(key: str)`
- `load_mission_kernel(key: str)`
- `missions_visiting(body: str)`: Keys of the bundled missions that went to this body, in alphabetical order of title.

### `halo.encounters`

Reconstruct approximate moon flybys from the bundled mission timelines. [Source](../../src/halo/encounters.py)

- `unit(x)`
- `elements(mu, r, v)`
- `extract(key, hours=24)`
- `reachable(system, row, altitude)`: Fixed incoming crank. Return a tree of feasible one- and two-hop resonances.

### `halo.atlas_data`

Bodies of the Solar System atlas: physical data, orbit about the parent, and text. [Source](../../src/halo/atlas_data.py)

- class `AtlasBody` Fields: `key`, `name`, `category`, `kind`, `parent`, `render_kind`, `radius_km`, `gm_km3s2`, `density_gcm3`, `rot_hr`, `obliquity_deg`, `albedo`, `temp_k`, `a_km`, `e`, `inc_deg`, `raan_deg`, `argp_deg`, `period_days`, `comp_title`, `composition`, `structure`, `missions`, `fun_facts`, `provenance`.

### `halo.esa_models`

3D models of ESA spacecraft, from ESA's SciFleet (https://scifleet.esa.int). [Source](../../src/halo/esa_models.py)

- `path(key: str)`: Where the converted model is, or will be.
- `fetch(key: str, progress=None, dest=None)`: Download the model of one spacecraft from ESA and convert it.
- `read_obj(file)`: \[(object, material, positions, texture coordinates, normals)\], three rows for each triangle.
- `read_fbx(file)`: \[(object, (material, picture or "", its bytes if the file has them, colour), positions, texture coordinates, normals)\], three rows for each triangle.
- `convert(key: str, model, textures=None, out=None, size: int=2048)`: Write the .npz of the spacecraft `key` from the files of ESA: one part for each picture or colour.

### `halo.export`

Export trajectories for checking in other tools: SPK (type 13, Hermite) and CCSDS OEM. halo.gmat writes scripts for GMAT. [Source](../../src/halo/export.py)

- `write_spk(path, body: int, center: int, frame: str, et, states, degree: int=7, segid='halo', comment: str='')`: Write states (n, 6) km, km/s at TDB epochs et (n,) as an SPK type 13.
- `write_oem(path, et, states, object_name='HALO-SC', object_id='0000-000A', center='EARTH', frame='EME2000', originator='halo', *, version='2.0', time_system='TDB', interpolation='HERMITE', interpolation_degree=7)`: CCSDS OEM 2.0/3.0 (KVN). states (n, 6) km, km/s; et TDB seconds.
- `read_oem(path)`: Segments of a CCSDS OEM in its text (KVN) form: a list of dict(center, frame, time\_system, et, x), et in TDB seconds past J2000 and x in km and km/s. Accelerations and covariances are not read.
- `trajectory_to_spk(traj, path, body=-999, frame=None, center_id=None, degree: int=7)`: Write every segment of a dimensional (ephemeris or two-body km/s) trajectory as its own SPK type 13 segment so velocity discontinuities (burns) are preserved.

### `halo.gmat`

Write a trajectory as a script for NASA's General Mission Analysis Tool. [Source](../../src/halo/gmat.py)

- `body_name(body: str)`: GMAT's name of a body: MOON is Luna.
- `epoch(et: float)`: TDB seconds past J2000 as GMAT's TDBModJulian.
- `gravity_file(gm: float, radius: float, j2: float)`: A GMAT `.cof` gravity field with J2 alone (GM in km^3/s^2, radius in km).
- `field_file(gm: float, radius: float, C, S)`: A GMAT `.cof` file with the fully normalised coefficients C\[n, m\] and S\[n, m\] (GM in km^3/s^2, radius in km).
- `force_terms(case: dict)`: The arguments of EphemerisNBody for the sunlight (`srp`) and the gravity field (`field`) of a stored comparison case.
- `script(*, center: str, x0, et0: float, days: float, bodies=(), gm: dict | None=None, burns=(), step: float=600.0, report: str='halo_states.txt', ephemeris: str='DE424', j2: dict | None=None, srp: dict | None=None, accuracy: float=1e-12, title: str='', notes=(), end=None)`: The text of a GMAT script that flies a state (km, km/s; J2000 axes at `center`) for `days`, starting at `et0` (TDB seconds past J2000).
- `last_state(*, center: str, x0, et0: float, days: float, bodies=(), gm: dict | None=None, burns=(), **_)`: Halo's state \[km, km/s\] at the end of the flight that `script` describes (DE440, or two-body without `bodies`).
- `write(path, **kw)`: Write `script(**kw)`; the report goes beside it unless told otherwise.
- `read_report(path)`: (TDB seconds past J2000, states \[km, km/s\]) of a report GMAT wrote.

### `halo.checks`

Halo's results against published numbers. [Source](../../src/halo/checks.py)

- class `Row` Fields: `quantity`, `published`, `halo`, `unit`, `digits`, `tol`, `note`, `known`.
  - `difference`
  - `ok`
- class `Check` Fields: `key`, `page`, `title`, `source`, `what`, `fn`.
- `check(key, page, title, source, what)`
- `run(key)`
- `for_page(page)`
- `broucke_model()`
- `broucke_orbit(m, line)`
- `zimovan_family()`: The L2 halo family from the bifurcation to close to the Moon, with the closest distance to the Moon's centre \[km\] and the two stability indices of each member.
- `gomez_bifurcation(line)`: The halo orbit near a printed one at which one stability parameter lambda + 1/lambda equals 2, and the other parameter.
- `stability_parameters(M)`: lambda + 1/lambda of the two non-trivial pairs, from the traces of the monodromy matrix and of its square.
- `klmr_reference()`: μ, C and the points read from Fig. 22(b) of Koon et al. (2000).
- `de421()`: JPL's DE421 in place of DE440 while the block runs. The file holds only the days the comparison with GMAT needs.
- `rebound_differences()`: Distance between Halo and REBOUND in each stored case, and what the number is measured against.

### `halo.papers`

Papers whose results Halo computes again: background, equations, steps, figure and comparison. [Source](../../src/halo/papers.py)

- class `Eq` Fields: `number`, `what`, `tex`.
- class `Paper` Fields: `key`, `short`, `authors`, `title`, `where`, `url`, `question`, `background`, `equations`, `symbols`, `steps`, `figure`, `further`, `checks`, `page`, `page_note`.
- `compute(key: str, progress=lambda msg: None)`: The figure and the comparison of one paper: dict(key, plots, rows, code). `code` holds what the scripts of the Code button need.

### `halo.cache`

Hash-keyed, reproducible, pickle-free result cache. [Source](../../src/halo/cache.py)

- `validate_key(k: str)`
- `code_digest()`: Version + git HEAD (if editable checkout) + compiled kernel mtime/size.
- `key(inputs: dict, kernels: bool=True)`
- `prune(root: Path | None=None, max_bytes: int | None=None)`: Evict least-recently-used cache entries under `root` until total \<= max\_bytes.
- `memo(kind: str, inputs: dict, compute, refresh: bool=False, kernels: bool=True)`
- `clear(kind: str | None=None)`: Move cached results to the system Trash where possible (timestamped).

### `halo.safe_io`

Safe, pickle-free serialization for cache and GUI result payloads. [Source](../../src/halo/safe_io.py)

- `register_dataclass(qual: str)`: Register an additional ``halo.*`` dataclass for safe serialization.
- `dumps(obj: Any, *, compress: bool=False)`: Serialize `obj` to a safe ZIP-archive byte string (no pickle).
- `loads(data: bytes)`: Deserialize bytes written by `dumps`.
- `save(path: str | Path, obj: Any, *, compress: bool=False)`
- `load(path: str | Path)`

### `halo.net`

Downloads over https with every Python. [Source](../../src/halo/net.py)

- `certificates()`: The certificates of the system together with those of certifi.
- `open_url(request, timeout: float=60)`: urllib.request.urlopen with these certificates.

### `halo.cli`

Command line of Halo. [Source](../../src/halo/cli.py)

- `fetch_kernels(names, dest=None, progress=None)`: Download kernels by name (keys of KERNEL\_URLS) into `dest`, the kernel folder by default.
- `main(argv=None)`

## Whole tasks

### `halo.workflows`

Whole tasks in one call: design a transfer, scan launch dates, compute a family, compare models. [Source](../../src/halo/workflows.py)

- class `Cancelled`
- `mjd2000_to_date(t)`
- `date_to_mjd2000(s: str)`
- `mjd2000_to_unix(t)`: Seconds since 1970 (for date axes).
- class `Target`: A planet or a small body (SBDB), addressed by `key` in sequences. Fields: `key`, `name`, `small`.
  - `is_planet`
- class `BodySet`: Small bodies known to the session, and the ephemeris over all bodies. Fields: `small`.
  - `add(t: Target)`
  - `state(key, et)`
  - `source()`
  - `body(key)`
  - `source_info(key)`: Ephemeris identity of a body (planets: DE440 through SPICE).
  - `require(keys, mjd0, mjd1, what='the design')`: Every small body in keys must be covered over \[mjd0, mjd1\] (with margins for the solver); planets are covered by DE440.
  - `sma_au(key, mjd=None)`
- `neo_catalog()`: Bundled near-Earth objects (tools/make\_neo\_catalog.py): SBDB orbits, close approaches and direct launch windows; no network needed.
- `catalog_target(entry: dict, screening=False)`: Catalogue target on its bundled Horizons ephemeris (SPK), or on the SBDB osculating elements with screening=True (or when no kernel is bundled).
- `find_in_catalog(text: str)`: A small body bundled with Halo, by name or JPL designation.
- `resolve_target(text: str, progress=print)`: Planet name, a catalogue NEO (offline), or anything the JPL Small-Body Database resolves (needs network the first time).
- `orbit_polyline(bodies: BodySet, key, mjd, n=361)`: One revolution of the osculating heliocentric orbit at mjd (km).
- `suggest_tof(bodies: BodySet, seq)`: Per-leg TOF bounds (days) from the Hohmann time between the bodies' semi-major axes; legs that return to the same body get 0.6-2.5 periods.
- `moon_transfer_job(mjd0, mjd1, h_moon=100.0, inc_deg=28.5, progress=print, cancel=_noop)`: Direct transfers to the Moon in a launch window: patched conics over the window, the best five integrated.
- class `MGASpec` Fields: `departure`, `flybys`, `target`, `launch`, `tof`, `encoding`, `arrival`, `vinf_max`, `rp_target`, `e_target`, `gens`, `restarts`, `seed`, `c3_price`, `guess`, `hops`, `rp_max`.
  - `sequence`
- `mga_problem(spec: MGASpec, bodies: BodySet)`
- `mga_cost(prob: MGAProblem, spec: MGASpec)`: The function minimised: onboard Delta-v plus the launch energy at its price.
- `design_mga(spec: MGASpec, bodies: BodySet, progress=print, cancel=_noop, top=5)`: Global search (`optimise.search`: differential evolution in slices of the launch window, then basin hopping). Returns up to `top` solutions with distinct launch dates, cheapest first, and under "agreement" how many of the independent searches (`of`) ended within 10 m/s of the best cost (`agree`).
- `star_search_job(star, bodies: BodySet, *, refine=8, hops=80, progress=print, cancel=_noop)`: Routes from `halo.star`, the best of them searched again with free dates near those of the grid (`design_mga`). Returns rows with the flybys, the refined solution, its MGASpec and its cost, cheapest first.
- `mga_solution(prob: MGAProblem, x)`: Decoded solution: nodes (flyby geometry), legs (polylines), budget.
- `flyby_hyperbola(node, n=200)`: Planet-centred flyby path in its plane (km): incoming and outgoing branches of the hyperbolae through the periapsis (powered flybys change the energy at periapsis).
- `cr3bp_model(system: str)`
- `family_places(system)`: What the periodic orbits of a system are about: the libration points and the smaller primary.
- `family_choices(system, place)`: {kind: name} of the families about one of `family_places`; `kind` is the input of `family`.
- `family_title(system, place, kind)`: Name of a family with its point: “L2 southern halo”, “Distant retrograde (DRO)”.
- `family(system, point='L1', kind='lyapunov', n=60, progress=print)`: Periodic-orbit family: lyapunov, halo-N, halo-S, vertical, dro, or a key of `special_orbits`, which belongs to one point.
- `family_through(po, n=60, progress=print)`: The family of a symmetric orbit, followed to both sides of it: {family, member}.
- `lagrange_points(m)`: {name: (x, y)} in the rotating frame.
- `manifold_tubes(po, *, stable=False, unstable=True, branches=(1, -1), n_traj=60, t_max=4.0, progress=print, cancel=_noop)`: Invariant-manifold tubes of a periodic orbit for plotting: dense arcs (rotating frame, model units) per (stable/unstable, branch).
- `zero_velocity(m, Cj, xlim, ylim, n=300)`
- `export_mga(spec: MGASpec, bodies: BodySet, x, path, fmt='oem', progress=print)`: Write an MGA solution as a CCSDS OEM (heliocentric, ECLIPJ2000 states) or as an SPK file. Returns the path written.
- `export_path(et, states, path, fmt='oem', progress=print)`: Write a geocentric J2000 path (a transfer to the Moon) as a CCSDS OEM or as an SPK file.
- `transfer_animation(sol, bodies: BodySet, n=1500, extra=('EARTH',))`: Time-tagged frames of a transfer: spacecraft (interpolated along the propagated legs) and the bodies on their ephemerides (km, ECLIPJ2000).
- `flyby_path(node, n=900, r_max=None)`: The flyby in 3D (planet-centred, ECLIPJ2000 axes, km) from the solution's v\_inf vectors and periapsis: incoming and outgoing hyperbolic branches joined at periapsis, sampled uniformly in time (seconds from periapsis). Powered flybys change v\_inf (and the hyperbola) at periapsis.
- `lunar_flyby(sol, mode='departure', r_leo=None, progress=print, cancel=_noop)`: Lunar gravity assist at Earth departure (from LEO), or before an Earth capture into LEO (mode "return": the time-reversed departure problem, with the Moon's motion reflected about the arrival epoch). Patched conics, Earth-centred; halo.departure.lga\_departure. Returns the Moon flyby as a flyby node, the Delta-v against the direct burn, and geocentric paths for the animation.
- `design_sample_return(target, bodies: BodySet, launch, tof_out, *, stay=(30.0, 500.0), tof_ret=None, vinf_launch=4.0, vinf_dep_max=3.0, vinf_entry_max=6.0, gens=1200, restarts=4, hops=60, top=3, progress=print, cancel=_noop)`: Earth -\> target (rendezvous), stay, target -\> Earth (direct entry). Outbound: the MGA design with rendezvous; return: departure impulse from the target (v\_inf counted) + DSM, arrival v\_inf limited to vinf\_entry\_max (penalty), for each of the best outbound solutions.
- `combine_sample_return(so, si, spec)`
- `launch_window_scan(spec: MGASpec, bodies: BodySet, *, bin_days=15.0, progress=print, cancel=_noop)`: Best Delta-v for each launch-date bin of the window (the launch period): the window is cut into bins of about bin\_days and the problem is optimised with the launch epoch restricted to each bin.
- `vary_transfer(spec: MGASpec, bodies, x, var, values, progress=print, cancel=_noop)`: The solution x followed as one input moves away from its value: at each value the others are optimised again.
- `vary_moon(et_dep, tof, h_moon, inc_deg, var, values, progress=print)`: Patched-conic transfer to the Moon as the flight time \[days\], the perilune altitude or the inclination changes; the arrival stays.
- `vary_tour(planet, moon, vinf, alt, p0, p1, var, values, progress=print)`: Resonance hopping as one of its inputs changes.
- `vary_rocket(c3, dry, dv, isp, diam, height, status, var, values, progress=print)`: Launch mass, number of rockets that lift it and the margin of the largest, as one input changes.
- `dv_tof_tradeoff(spec: MGASpec, bodies: BodySet, *, n=8, penalty=10.0, progress=print, cancel=_noop)`: Delta-v against total time of flight (epsilon constraint: Delta-v + penalty \* excess over a TOF cap per 100 d, for n caps across the TOF bounds); non-dominated solutions, shortest first.
- `refine_transfer(spec: MGASpec, bodies: BodySet, x, *, mode='feasibility', per_leg=8, sample_return=None, maxiter=60, flyby_altitude=None, flyby_beta_deg=None, entry_gamma_deg=-8.2, progress=print, cancel=_noop)`: Multiple shooting of the selected transfer in the Sun-centred DE440 point-mass model (halo.refine.refine\_mga): patch points along the patched-conic legs, flybys integrated through the planets' gravity, free epochs; 'feasibility' keeps the patched-conic impulses as the guess and restores continuity, 'min-dv' then minimises the impulses (halo.solvers.reduced\_newton). sample\_return = dict(x\_return, t0, tof, vinf\_dep\_max) also refines the return leg (target -\> Earth).
- `ephemeris_orbit(po, system, *, revs=4, epoch_mjd=10000.0, patches_per_rev=8, progress=print, cancel=_noop)`: Multiple shooting of a CR3BP periodic orbit in the ephemeris model (halo.shooting.transition): the orbit is stacked for `revs` revolutions, mapped to the inertial frame at the epoch and corrected with free states, durations and epochs; if the direct correction fails, the perturbers' masses are continued 0 -\> 1. Returns the solution in the rotating frame for comparison with the CR3BP orbit.
- `small_body_elements(designation, label=None, progress=print)`: Osculating elements of an asteroid or comet from the JPL Small-Body Database (asked once, then kept in the cache).
- `cycler_ephemeris_job(model, x0, period, system, *, revs=3, epoch_mjd=10000.0, dates=10, patches_per_rev=30, progress=print, cancel=_noop)`: A cycler or resonant orbit of the CR3BP carried into the DE440 ephemeris for `revs` periods, without manoeuvres.
- `branch_labels(po, t_probe=None)`: Physical description of each (stable/unstable, sign) branch of po: the side of the orbit, relative to the secondary, that the arcs reach after a short propagation (forward for unstable, backward for stable).
- `orbit_at_jacobi(fam, Cj, progress=print, seed_index=None)`: Family member corrected at the exact Jacobi constant (worker job).
- `match_families(families, Cj, seeds, progress=print)`: Correct a particular pair at fixed C. The same primary names alone do not determine units.
- `matched_sections(pair, system, realm='secondary', max_crossings=2, n=160, progress=print)`
- `horizons_target(target: Target, mjd0, mjd1, progress=print, cancel=_noop)`: The same target on a Horizons ephemeris covering \[mjd0, mjd1\]: the bundled kernel for catalogue objects, otherwise a Horizons SPK (or state vectors written to an SPK) fetched once and cached; needs the network for objects outside the catalogue.
- `screening_target(target: Target)`: The same target on its SBDB osculating elements (two-body).
- `compare_target_sources(spec: MGASpec, bodies: BodySet, x, *, progress=print, cancel=_noop)`: The same candidate evaluated on the screening elements and on the Horizons ephemeris of every small body in the sequence: target position at each encounter, arrival speed and Delta-v; then a local re-optimisation on the Horizons ephemeris. Used before a refinement so that the spacecraft problem and the target ephemeris are not confused.
- `orbit_diagnostics(po)`: Inspector values of a periodic orbit: period, amplitudes, Floquet multipliers, stability indices and one-period closure (km, mm/s).
- `catalogue_comparison(po, system='earth-moon')`: The member of the JPL periodic-orbit catalogue nearest to this orbit (bundled Earth-Moon subset: L1 halo N, L2 halo S, L1 Lyapunov, DRO) against the orbit of this family that corresponds to it.
- `system_scales(system)`: Numbers the pages use to set limits that suit a system.
- `cyclers_job(system='earth-moon', kind='resonant', resonances=((3, 1), (2, 1), (3, 2), (1, 2)), kmax=(3, 3), n_C=6, exact_klass=None, C_values=None, alt2_min_km=0.0, alt2_max_km=None, alt1_min_km=0.0, T_max_days=None, max_nu=None, prograde=True, sort='stability', limit=40, every=100, progress=print, cancel=_noop)`: Cyclers of any CR3BP system.
- `ross_benchmarks_job(classes=None, progress=print)`: Load representative planar-stable Earth–Moon (k1, k2)-cyclers instantaneously for interactive exploration and animation.
- `orbit_passes(model, T, X)`: Closest approaches to both bodies in one sampled period (parabolic refinement): lists of dict(days, altitude\_km, speed\_kms) per body.
- `orbit_family_job(orbit=None, po=None, n=70, progress=print, cancel=_noop)`: The family of one orbit, continued in both directions: a planar symmetric orbit (discovery.SymOrbit, or a PeriodicOrbit of that shape) by discovery.follow, a spatial symmetric one by the CR3BP continuation. members are ordered along the family; `seed` is the starting orbit.
- `vertical_branches_job(family=None, n=50, progress=print, cancel=_noop)`: The three-dimensional families that leave a planar one at its vertical-critical orbits (nu\_z = +1), each in the form of orbit\_family\_job.
- `manifold_flow(tubes, n=160)`: Manifold arcs as clouds in time order: the unstable arcs leave the orbit, the stable ones (integrated backwards) are played towards it.
- `colored_flow(tubes)`: manifold\_flow with a colour and a name for each branch.
- `orbit_numerical(body, el, et0, days, zonal=True, progress=None)`: Osculating Ω, ω, a, e, i from the ephemeris model (J2 + Sun + Moon/Earth) next to the secular J2 mean elements.
- `orbit_eclipses(body, el, et0, days, zonal=True, progress=None)`
- `moon_cycles(et0, et1, progress=None)`: Mean and osculating lunar node and perigee, the Sun's angle from the node, and the eclipses between et0 and et1.
- `orbit_sweep(body, el, et0, span_days, var, lo, hi, n, outputs, zonal=True, var2=None, lo2=0.0, hi2=1.0, n2=11, progress=None)`
- `orbit_transfer_job(system='earth-moon', target='NRHO in 9:2 resonance (south)', size_km=None, x0=None, period=None, route='direct', h_km=185.0, t_max_days=20.0, h_flyby_km=100.0, inclination=None, progress=print, cancel=_noop)`: Transfers from a parking orbit to a periodic orbit (halo.orbit\_transfer.search).
- `torus_job(po=None, amplitude_km=1000.0, mode='max', revolutions=40, method='gmos', phase=(0.0, 0.0), progress=print)`: The quasi-periodic orbits about a periodic orbit, for the page Periodic orbits. phase: the angles \[deg\] of the first point, for the method "phased".
- `station_keeping_job(po=None, burns_per_rev=None, look_ahead=None, position_km=1.0, velocity_cms=1.0, burn_percent=1.0, smallest_cms=0.0, days=None, trials=100, sweep=True, progress=print, cancel=_noop)`: Cost of staying on a periodic orbit (halo.station\_keeping), with the cost for other look-ahead times when `sweep`.
- `own_trajectory_job(own=None, progress=print, cancel=_noop)`: A trajectory from a file (halo.own\_trajectory.Own) against Halo's models: from point to point, then the whole flight.
- `refine_trajectory_job(own=None, key='elliptic', burns=None, follows=None, progress=print, cancel=_noop)`: The trajectory of another model that is nearest to the one of a file (halo.model\_change.refine).
- `connections_search(system='earth-moon', orbit_a='L1 Lyapunov', orbit_b='L2 Lyapunov', size=0.15, size_b=None, realm='secondary', scan=False, n=160, max_crossings=2, progress=print)`: Heteroclinic / homoclinic connections in one system (halo.manifold\_links.search).
- `connections_two_systems(system_a='earth-moon', system_b='sun-earth', orbit_a='L2 Lyapunov', orbit_b='L2 Lyapunov', size=0.15, size_b=None, n=48, revolutions=1.6, progress=print)`: Patched connection between two systems that share a body (halo.manifold\_links.search\_systems).
- `connections_klmr_benchmark(max_crossings=2, n=160, progress=print)`: Exact Koon–Lo–Marsden–Ross (2000) Fig. 22(b) / (2022) Fig. 3.5.1(b) Sun–Jupiter benchmark.
- `published_check(key, progress=print)`: One comparison of halo.checks, as plain data.
- `paper_job(key, progress=print)`: Figure and comparison of one paper of halo.papers.
- `fidelity_compare_job(system='earth-moon', x0_syn=None, duration_days=19.7, models=('cr3bp', 'er3bp', 'bcr4bp', 'de440'), epoch_utc='2028-10-01T00:00:00', mode='open_loop', sync_epoch=True, e=None, nu0_deg=0.0, theta_s0_deg=0.0, eps_bcr4bp=1.0, srp_am=0.02, kepler_center='secondary', reference='cr3bp', progress=print)`: Compare trajectories across Kepler / CR3BP / ER3BP / BCR4BP / DE440.
- `fidelity_sweep_job(system='earth-moon', x0_syn=None, duration_days=19.7, sweep_kind='nu0', n_points=19, e=None, nu0_deg=0.0, theta_s0_deg=0.0, eps_bcr4bp=1.0, progress=print)`: Sweep ER3BP (nu0, e) or BCR4BP (theta\_s0, eps) against CR3BP.
- `poincare_map_job(system='earth-moon', C=3.15, section='periapsis', orbits=90, crossings=300, box=None, progress=print)`: The map at one Jacobi constant (halo.poincare.compute), as arrays: `start` holds where each orbit begins in u and v.
- `resonant_orbits_job(system='earth-moon', C=3.15, section='periapsis', p=3, q=1, tubes=True, progress=print)`: The p:q resonant orbits at one Jacobi constant, their points on the section and the manifold of the unstable ones.
- `cycler_experiment(action, index=1, target=0.01215, n=20, span=1e-05, progress=print, cancel=_noop)`: Explore local continuation and section returns.
