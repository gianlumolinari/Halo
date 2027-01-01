# The library

The library is everything in `halo` except `halo.gui`, which is the application. It needs neither Qt nor a screen; installing it alone is in the [installation guide](INSTALL_GUIDE.md#the-python-library-alone). Everything the application computes can be called from Python, and each page of the application has a **Code** button that gives its last result as a script using the library.

The equations behind the functions, with derivations and sources, are in the [guide to the library](api/README.md). All functions with their arguments are in the [reference](api/reference.md).

| Subject | Modules |
| --- | --- |
| Models, propagation, frames | `models`, `gravity`, `propagate`, `steppers`, `spice`, `earth`, `rotations`, `synodic`, `orbit`, `elements` |
| Three-body problem | `cr3bp`, `cr3bp_advanced`, `special_orbits`, `manifold_links`, `manifold_steps`, `orbit_transfer`, `station_keeping`, `cyclers`, `tori`, `shooting`, `ephemeris_system` |
| Interplanetary | `mga`, `star`, `flyby_steps`, `optimise`, `refine`, `lowthrust`, `moon_transfer`, `smallbody` |
| Moon tours | `tours`, `endgame`, `tours3b`, `tours_eph` |
| Launch | `launch_vehicles`, `launch_window` |
| Other programs, checks | `own_trajectory`, `model_change`, `gmat`, `export`, `checks`, `papers` |
| The tasks behind the pages | `workflows` |

The examples below are run by `tests/test_docs.py`.

## A periodic orbit and its family

Positions and times are in the units of the three-body problem: `lstar` is the distance between the two bodies in km, `tstar` the unit of time in seconds.

```python
from halo import cr3bp
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
family = cr3bp.halo_family(m, "L2", branch="S", n=60)    # continuation from the Lyapunov family
orbit = family[30]
print("Jacobi constant", orbit.jacobi)
print("period [d]", orbit.period * m.tstar / 86400)
print("stability index", orbit.stability)
print("lowest passes over the Earth and the Moon [km]", orbit.min_altitudes_km())
path = orbit.states(1000)                                # path.t, path.x
```

Other families: `lyapunov_family`, `from_catalogue` (the JPL catalogue), and `continue_family` from any corrected orbit. `correct_periodic` closes an orbit from a guess.

Further families of the Earth–Moon problem are stored with their initial states, sorted by the libration point they belong to or the Moon:

```python
from halo import special_orbits

for key in special_orbits.names("L2"):
    r = special_orbits.orbit(key)
    print(r["name"], round(r["period_days"], 2), "days")
```

## Differential correction, iteration by iteration

The guess is $(x_0, z_0, \dot y_0, T/2)$. The method changes it until the orbit crosses the plane $y = 0$ at a right angle again, that is until $y = \dot x = \dot z = 0$ after half a period.

```python
from halo.cr3bp_advanced import differential_correction_trace

out = differential_correction_trace("earth-moon", guess=(0.8234, 0.0224, 0.1343, 1.3718))
for step in out["iterations"]:
    print(step["k"], f"{step['residual']:.1e}", step["x0"])
```

## Propagation with events and the state transition matrix

```python
import numpy as np
from halo.models import CR3BP
from halo.propagate import propagate, section

m = CR3BP.system("earth-moon")
x0 = [0.8369, 0.0, 0.0, 0.0, 0.0087, 0.0]
sol = propagate(m, x0, 0.0, 6.0, stm=True, events=[section(1, 0.0)])     # crossings of y = 0
print("state at the end", sol.x[-1])
print("Jacobi constant kept to", abs(m.jacobi(sol.x[-1]) - m.jacobi(np.array(x0))))
```

## The quasi-periodic orbits around an orbit

```python
import numpy as np
from halo import manifold_links, tori
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
orbit = manifold_links.member(manifold_links.family(m, "L2", "halo (south)"), 0.6)
circle, circles, history = tori.torus_about(orbit, 3000 / m.lstar)       # 3,000 km from the orbit
print("one revolution [d]", circle.T * m.tstar / 86400)
print("angle per revolution [rad]", circle.rho)
print("largest gap", history[-1])

surface, residuals = tori.surface_about(orbit, 3000 / m.lstar)          # the same torus from its partial differential equation
print("difference in the revolution [s]", (surface.T - circle.T) * m.tstar)

# the same torus from its frequency, on the curve that starts at the angles 60° along the orbit and 145° around the tube
theta = np.radians([60, 145])
there, curves, history, info = tori.phased_about(orbit, 3000 / m.lstar, theta=theta)
print("state at these angles", there.U[0])
print("change of the revolution with the frequency", info["rates"][1])
```

`phased_about` finds the frequency that belongs to a size. If the frequency is given, use `solve_phased` with a torus found before: it takes the frequency, the Jacobi constant and the two angles, and also returns the derivative of the torus with respect to the frequency.

## Integrators compared

```python
from halo import steppers

asteroid = steppers.hilda()
for key in ("leapfrog", "rk4", "kahan_li8", "dop853"):
    r = steppers.run(asteroid, key, revolutions=100, evaluations=500)
    print(f"{steppers.METHODS[key].name:28s} largest energy error {r.energy_error.max():.1e}")
```

## A connection between two orbits

```python
from halo import manifold_links

out = manifold_links.search("earth-moon", "L1 Lyapunov", "L2 Lyapunov", size=0.15, n=120)
m = out["po_a"].model
for c in out["res"]["connections"]:
    print(f"{c.tof * m.tstar / 86400:.2f} days, manoeuvre {c.dv * 1000:.4f} m/s")
```

`manifold_links.search_systems` joins the manifolds of two systems, for example Sun–Earth and Earth–Moon.

## The manifold of an orbit

`manifold_steps.build` returns everything on the way: the monodromy matrix, its eigenvalues, the direction at each point, the starting points, the paths and where they cross a section.

```python
from halo import manifold_links as ML, manifold_steps as MS
from halo.models import CR3BP

orbit = ML.member(ML.family(CR3BP.system("earth-moon"), "L1", "Lyapunov"), 0.2)
b = MS.build(orbit, stable=False, eps_km=10.0)
print("eigenvalues", b["eigenvalues"].round(4))
print("days to the section x = 1 - mu:", b["crossing_days"].min().round(2), "to", b["crossing_days"].max().round(2))
```

## From a parking orbit to a halo orbit

```python
from halo import orbit_transfer as OT

orbit = OT.target_orbit("earth-moon", "L1 halo (south)", 30_000)       # reaches 30,000 km from the plane
for t in OT.direct(orbit, h_km=185.0, t_max_days=12.0, n=2):
    print(f"{t.days:.1f} days: departure {t.dv_departure:.0f} m/s, arrival {t.dv_after:.0f} m/s")
```

`OT.flyby` adds a burn near the Moon. The model is the circular three-body problem, so there is no date.

## Staying on it

Many flights with random errors in the navigation and in the burns. The errors are standard deviations of each component.

```python
from halo import station_keeping as SK
from halo.cislunar import get_catalog_orbit

r = SK.simulate(get_catalog_orbit("NRHO L2 S 9:2"), look_ahead=2.5, position_km=1.0, velocity_cms=1.0, burn_percent=1.0, days=120, trials=20)
print(f"{r['mean']:.2f} m/s per year on average, {r['kept']} of {r['trials']} flights stayed near the orbit")
```

## A trajectory from another program

`own_trajectory.read` takes a CCSDS OEM, a GMAT report or a table. `intervals` finds the model that the file obeys and the velocity changes in it, `compare` flies the first state with Halo's models.

```python
from pathlib import Path
import halo
from halo import own_trajectory as OWN

own = OWN.read(Path(halo.__file__).parent / "data" / "example_flight.oem")       # written by GMAT
r = OWN.intervals(own)
print("follows", r["best"])
for burn in r["burns"]:
    print("velocity change [m/s]", burn.dv.round(4), "after", round((burn.et - own.et[0]) / 86400, 4), "days")
print("last state, Earth-Moon synodic:", own.view("EM")[-1])
OWN.write(own, "in_the_moon_frame.oem", "J2000/MOON")
```

`model_change.refine` finds the trajectory of another model that is nearest to it. The models are `"hill"`, `"circular"`, `"elliptic"`, `"bicircular"`, `"inclined"` (elliptic orbits and a further body on an inclined ellipse) and `"ephemeris"`.

```python
from pathlib import Path
import halo
from halo import model_change
from halo import own_trajectory as OWN

own = OWN.read(Path(halo.__file__).parent / "data" / "example_flight.oem")
for model in ("circular", "elliptic", "inclined", "ephemeris"):
    q = model_change.refine(own, model)
    print(f"{q.name}: {q.km.mean():.0f} km from the file on average, velocity change {q.burns[0].size:.1f} m/s, largest gap {q.gap_km:.0e} km")
```

A table without a header has the columns time, x, y, z, vx, vy, vz. `OWN.read_table(path, frame="EM", time="TU", length="LU", epoch="2030-01-01")` says what they are when the header does not.

## From the three-body problem to the DE440 ephemeris

Several revolutions of a periodic orbit are corrected together by multiple shooting, with the states, durations and epochs of all arcs as unknowns. The method, the homotopy for cases in which the direct correction fails and the sweep of the initial epoch are explained in [section 3.9 of the guide](api/03-periodic-orbits.md#39-transition-from-the-cr3bp-to-the-ephemeris-model).

```python
from halo import cislunar, spice
from halo.shooting import transition

orbit = cislunar.get_catalog_orbit("NRHO L2 S 9:2")
r = transition(orbit.model, orbit.x0, orbit.period, 5, spice.utc2et("2028-10-01T00:00:00"), bodies=("MOON", "SUN"))
print("converged", r.converged, "in", r.iterations, "iterations")
print("largest velocity jump [m/s]", r.dv.max() * r.model.vstar * 1000)
```

The initial epoch fixes the phases of the Moon and of the Sun. `workflows.cycler_ephemeris_job` repeats the computation for initial epochs in one synodic month, for any periodic orbit, and returns the trajectory that remains closest to it.

```python
from halo import cislunar, workflows

orbit = cislunar.get_catalog_orbit("L2 Halo S (medium)")
r = workflows.cycler_ephemeris_job(orbit.model, orbit.x0, orbit.period, "earth-moon", epoch_mjd=10300.0, dates=6, patches_per_rev=8)
print("largest distance from the periodic orbit [km]", r["max_dev_km"])
```

## A gravity field, sunlight and shadow

A field comes from its zonal terms, or from a coefficient file of GMAT (`GravityField.from_file(path, degree=8, body="EARTH")`), which then turns with the body.

```python
from halo import constants as C
from halo.gravity import GravityField
from halo.models import EphemerisNBody
from halo.propagate import propagate

field = GravityField.zonal(C.GM["EARTH"], 6378.1363, j2=1.0826e-3, j3=-2.53e-6, j4=-1.62e-6)
m = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), lstar=1.0, tstar=1.0, span=(-1.0, 2.0), gravity_field=field,
                   srp_k=1.8 * 0.02 * 4.56e-6 * C.AU**2 / 1e3, srp_shadow="conical")          # C_R = 1.8, 0.02 m^2/kg, 4.56e-6 N/m^2 at 1 au
end = propagate(m, [7000.0, 0.0, 0.0, 0.0, 1.0, 7.4], 0.0, 86400.0).xf
print("after a day [km, km/s]", end)
```

## The same flight in NASA GMAT

`halo.gmat` writes a flight as a script for the General Mission Analysis Tool: a state in J2000 axes, a date, the bodies, and impulses if there are any. `last_state` gives Halo's own end of the same flight, to compare with the last line of the file GMAT writes.

```python
from halo import gmat, spice

flight = dict(center="EARTH", x0=[42164.17, 0, 0, 0, 3.074661, 0], et0=spice.utc2et("2028-10-01T00:00:00"), days=10.0,
              bodies=("MOON", "SUN"), burns=[(5.0, [0, 0, 0.01])])          # after 5 days, 10 m/s to the north
text = gmat.script(**flight, end=gmat.last_state(**flight))
print(text[:400])
```

`gmat.write("name.script", **flight)` saves it. GMAT uses DE424 for the planets, Halo DE440.

## The turning Earth

```python
from halo import spice
from halo.earth import earth_fixed

R = earth_fixed(spice.utc2et("2028-06-01T12:00:00"))[0]      # J2000 -> axes fixed to the Earth
print(R.round(6))
```

Ground tracks, station passes, launch times and gravity fields use it. UT1 is taken as UTC, at most 0.42 km at the equator. For UT1 and the motion of the pole, load a table of the IERS: `halo.time.set_default_eop(EOPTable.from_finals2000a("finals2000A.all"))`.

## An interplanetary transfer

```python
from halo import spice
from halo.mga import MGAProblem
from halo.optimise import search

t = spice.et_to_mjd2000(spice.utc2et(["2028-06-01", "2029-03-01"]))
problem = MGAProblem(["EARTH", "MARS"], t0=(float(t[0]), float(t[1])), tof=[(150, 380)], encoding="mga-1dsm",
                     arrival="orbit", rp_target=3736.0, e_target=0.9, vinf=(0.0, 4.0), add_vinf_dep=False)
best = search(problem.fitness, *problem.bounds(), runs=4, gens=600)          # four independent searches
leg = problem.decode(best.x)
print("launch", spice.et2utc(spice.mjd2000_to_et(leg["epochs"][0]), "C", 0), "onboard", round(best.f, 3), "km/s;", best.agree(), "of", len(best.runs), "searches agree")
```

`search` evolves populations in slices of the launch window and improves the best of them by basin hopping. Any cost that takes an array with one trajectory per row will do.

Add planets between `"EARTH"` and `"MARS"` for gravity assists, with one range of flight times for each leg.

## A tour of flybys of one moon

```python
from halo import tours

jupiter = tours.MoonSystem.system("jupiter")
day = 86400.0
tour = tours.pump_sequence(jupiter["GANYMEDE"], 6.0, 200 * day, 14.4 * day, alt_min=300.0, planet_radius=jupiter.radius)
for leg in tour["legs"]:
    print(f"{leg['n']}:{leg['m']}", round(leg["period"] / day, 2), "d, flyby at", round(leg["flyby_altitude"]), "km")
```

`halo.endgame` has the cost of v∞-leveraging transfers (Campagnola and Russell), `halo.tours3b` the Tisserand–Poincaré graph and transfers on manifolds, `halo.tours_eph` the refinement on satellite ephemerides.

## A rocket for it

```python
from halo import launch_vehicles

for r in launch_vehicles.rank_vehicles(9.1, 1360.0, sc_diam_m=2.6, sc_height_m=4.2, status=("Operational",))[:3]:
    print(r["name"], round(r["capacity_kg"]), "kg at C3 = 9.1 km²/s²")
```

## The numbers printed in papers

```python
from halo import checks

for row in checks.run("campagnola_costs")[:3]:
    print(row.quantity, row.published, row.halo, row.difference)
```

`halo validate` runs all of them; the result is in [validation.md](validation.md).

## The tasks behind the pages

`halo.workflows` has the function each page calls. It returns plain dictionaries and arrays, and takes `progress` to say what it is doing.

```python
from halo import workflows

family = workflows.family("earth-moon", "L2", "halo-S", 40)
print(len(family), "orbits, Jacobi constants", family.jacobi.min().round(4), "to", family.jacobi.max().round(4))
```
