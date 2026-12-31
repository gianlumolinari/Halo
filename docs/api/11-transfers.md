# 11. Transfers

This chapter treats transfers from a parking orbit to the Moon, to a periodic orbit of the three-body problem and to the planets, and their correction in the ephemeris model. The modules are [`orbit_transfer`](../../src/halo/orbit_transfer.py), [`moon_transfer`](../../src/halo/moon_transfer.py), [`departure`](../../src/halo/departure.py), [`burn_search`](../../src/halo/burn_search.py), [`refine`](../../src/halo/refine.py), [`launch_window`](../../src/halo/launch_window.py), [`launch_vehicles`](../../src/halo/launch_vehicles.py) and [`cislunar`](../../src/halo/cislunar.py). Numbers in square brackets refer to the sources at the end.

**Contents**

- [11.1 The best burn at a point](#111-the-best-burn-at-a-point)
- [11.2 From a parking orbit to a periodic orbit](#112-from-a-parking-orbit-to-a-periodic-orbit)
- [11.3 A burn close to the second body](#113-a-burn-close-to-the-second-body)
- [11.4 From the Earth to an orbit about the Moon](#114-from-the-earth-to-an-orbit-about-the-moon)
- [11.5 Leaving the Earth with a flyby of the Moon](#115-leaving-the-earth-with-a-flyby-of-the-moon)
- [11.6 Leaving along an unstable manifold](#116-leaving-along-an-unstable-manifold)
- [11.7 A sequence of flybys in the ephemeris model](#117-a-sequence-of-flybys-in-the-ephemeris-model)
- [11.8 Launch](#118-launch)
- [11.9 Orbits near the Moon](#119-orbits-near-the-moon)
- [11.10 Functions](#1110-functions)
- [Sources](#sources)

## 11.1 The best burn at a point

A burn is treated as a change $\Delta v$ of the velocity at a fixed position.

**Theorem 11.1.** *Of all burns that change the velocity $`v`$ to a velocity of the length $`w`$, the smallest one is parallel to $`v`$ and costs $`\lvert w - \lvert v \rvert \rvert`$. On a Kepler orbit with the semi-major axis $`a_1`$ the smallest single burn that leads to the semi-major axis $`a_2 > a_1`$ is made along the velocity at the closest point.*

*Proof.* The first part is the triangle inequality, $\lvert \Delta v \rvert \ge \lvert \lvert v + \Delta v \rvert - \lvert v \rvert \rvert$. For the second part, $v^2 = \mu(2/r - 1/a)$ before and after the burn gives

```math
w^2 - v^2 = \mu \left( \frac{1}{a_1} - \frac{1}{a_2} \right), \qquad
w - v = \frac{\mu(1/a_1 - 1/a_2)}{w + v} .
\qquad\text{(11.1)}
```

The numerator does not depend on the position. The denominator is largest where the speed is largest, at the closest point. ∎

`burn_search.Problem` shows this as a small optimisation with one or two unknowns. With a prescribed direction $\hat u$ the size of the burn follows from $\lvert v + \Delta v\thinspace \hat u \rvert = w$,

```math
\Delta v = -v \cdot \hat u \pm \sqrt{(v \cdot \hat u)^2 + w^2 - v^2} ,
\qquad\text{(11.2)}
```

where the root of the smaller size is taken. The method `search` returns the steps of steepest descent, of Newton's method, or of a population.

## 11.2 From a parking orbit to a periodic orbit

The model is the circular restricted problem ([section 1.4](01-models.md#14-the-circular-restricted-three-body-problem)). The parking orbit is a circle of radius $r_k$ about the home body, which rests at $c$ in the rotating frame. By Lemma 1.1 with a constant distance the velocity of the spacecraft relative to this body, in axes that do not turn, has the components

```math
w = \dot r + \hat z \times (r - c) .
\qquad\text{(11.3)}
```

At the closest point of the transfer to the home body $w$ is perpendicular to $r - c$. If the distance there is $r_k$, the parking orbit can be chosen such that the burn is along the velocity, and by Theorem 11.1 the departure costs

```math
\Delta v_1 = \lvert w \rvert - \sqrt{\frac{\mu_h}{r_k}} .
\qquad\text{(11.4)}
```

$\mu_h$ is the gravitational parameter of the home body. In the Sun–Earth model the second body has the mass of the Earth and the Moon together, $\mu_m$. Near the Earth only the Earth acts, so $\lvert w \rvert^2$ is replaced by $\lvert w \rvert^2 - 2(\mu_m - \mu_h)/r_k$, which keeps the energy $\frac12\lvert w \rvert^2 - \mu/r$.

**The search.** All transfers are found backwards in time. The state at the end is a point of the periodic orbit, or a point of its stable manifold ([chapter 4](04-manifolds.md)) a time $t_c$ before the orbit. The arrival burn $\Delta v_2$ is subtracted from its velocity, and the path is followed back to the closest point to the home body, at the distance $r_p$. The transfer exists if

```math
r_p(s, t_c, \Delta v_2) = r_k ,
\qquad\text{(11.5)}
```

where $s$ is the position on the orbit.

1. `orbit_transfer.scan` takes the burn along the velocity, as in section 3.3 of [1], for a grid of $s$ and $t_c$. For 31 sizes of the burn the sign of $r_p - r_k$ is recorded, and the smallest change of sign is refined by bisection. Two roots within one step of this grid are missed.
2. `orbit_transfer.direct` starts from the best of these and minimises $\Delta v_1 + \lvert\Delta v_2\rvert$ over $s$, $t_c$ and the three components of $\Delta v_2$ under the condition (11.5).

The transfers are returned by increasing time of flight. Each one is cheaper than all the faster ones.

**The optimiser.** The problem $\min f(z)$ with $e(z) = 0$ and $g(z) \ge 0$ is solved with the method SLSQP of SciPy. Let $J = \partial e/\partial z = U\Sigma V^{\mathsf T}$. In these problems some singular values $\sigma_i$ are about a thousand times larger than others. Every round therefore uses the unknowns $w$ with

```math
z = z_0 + V D^{-1} w, \qquad D = \mathrm{diag}(\max(\sigma_i, 1)) ,
\qquad\text{(11.6)}
```

for which $\partial e/\partial w = U\Sigma D^{-1}$ has no singular value above 1. A few Newton steps with the pseudoinverse, $\Delta z = -J^+e$ (Theorem 3.3), close the conditions at the end. The result is a local minimum; a better one can exist.

## 11.3 A burn close to the second body

`orbit_transfer.flyby` adds a burn near the second body. The unknowns are the state there (6), the burn (3), the time to the orbit and the position on it. The conditions are (11.5) for the path back in time and the equality of the positions at the periodic orbit. The sum of the three burns is minimised. The inequalities are a largest time of flight and a smallest altitude at the second body.

The altitude is taken from the two-body orbit through the state. With $h$ and $ℰ$ of this orbit and the gravitational parameter $\mu_2$ of the body, the lowest distance is

```math
r_{\min} = \frac{h^2}{\mu_2(1 + e)}, \qquad e = \sqrt{1 + \frac{2ℰh^2}{\mu_2^2}} ,
\qquad\text{(11.7)}
```

which is (9.1) at $\nu = 0$ with $p = h^2/\mu_2$ and $ℰ = -\mu_2(1 - e^2)/(2p)$. The final transfer is integrated once more, and one that comes closer to the surface than the limit by more than 20 km is discarded.

The first guesses are random states near the second body, followed back to the home body and forward to the orbit. The function repeats the optimisation from `count` of them. The best result is then followed to shorter times of flight.

## 11.4 From the Earth to an orbit about the Moon

`moon_transfer.transfer` uses patched conics. An ellipse or hyperbola with the closest distance $r_p$ and $C_3 = v^2 - 2\mu/r$ meets the centre of the Moon at the distance $r$ after the time $t$. For $C_3 < 0$, with $a = -\mu/C_3$ and $e = 1 - r_p/a$,

```math
\cos E = \frac{1 - r/a}{e}, \qquad t = \sqrt{\frac{a^3}{\mu}}\, (E - e\sin E) ,
\qquad\text{(11.8)}
```

and for $C_3 > 0$ the same with $\cosh F$ and $t = \sqrt{-a^3/\mu}\thinspace (e\sinh F - F)$. `c3_for` solves this equation for $C_3$ by Brent's method. The slowest transfer has its farthest point at the Moon, $C_3 = -2\mu/(r + r_p)$.

The plane contains the direction $\hat u$ to the Moon. By the argument for (9.24), at the declination $\delta$ of the Moon the motion makes the angle $A$ with the north, $\sin A = \cos i/\cos\delta$, which allows two planes for $\lvert\delta\rvert < i < 180° - \lvert\delta\rvert$. If the inclination is smaller than the declination, a plane with $i = \lvert\delta\rvert$ is used.

With the velocity $v_\infty$ relative to the Moon the burn into a circular orbit of radius $r_m$ is

```math
\Delta v_2 = \sqrt{v_\infty^2 + \frac{2\mu_M}{r_m}} - \sqrt{\frac{\mu_M}{r_m}} .
\qquad\text{(11.9)}
```

`moon_transfer.integrate` corrects this solution in the model with the Earth, the Moon and the Sun as point masses. The two unknowns are the speed after the departure burn and the angle of the departure point in the plane; the two conditions are the altitude at the closest point to the Moon and the time of its passage. Newton's method solves them, for both directions of motion around the Moon.

## 11.5 Leaving the Earth with a flyby of the Moon

A flight to a planet needs a given velocity $v_\infty$ relative to the Earth. `departure.lga_departure` looks for a flyby of the Moon that supplies a part of it.

**Theorem 11.2.** *Let $`\theta \in (0, \pi)`$ be the angle from the position $`r`$ to the direction of $`v_\infty`$, and $`a = \mu/v_\infty^2`$. There is exactly one hyperbola on which the spacecraft leaves $`r`$, turns through $`\theta`$ and has the asymptotic velocity $`v_\infty`$. With $`b = \sqrt{e^2 - 1}`$,*

```math
b = \frac{\lvert r \rvert\sin\theta + \sqrt{\lvert r \rvert^2\sin^2\theta + 4a\lvert r \rvert(1 - \cos\theta)}}{2a} ,
\qquad\text{(11.10)}
```

*and the velocity at $`r`$, with $`\hat t`$ perpendicular to $`\hat r`$ in the direction of motion, is*

```math
v = \frac{1}{b}\sqrt{\frac\mu a} \left[ (b\cos\theta + \sin\theta)\, \hat r + (1 + b\sin\theta - \cos\theta)\, \hat t \right] .
\qquad\text{(11.11)}
```

*Proof.* The conic is $\lvert r \rvert(1 + e\cos\nu) = a(e^2 - 1) = ab^2$, and the asymptote lies at $\cos\nu_\infty = -1/e$, so $e\sin\nu_\infty = b$. At $r$ the anomaly is $\nu = \nu_\infty - \theta$, hence $e\cos\nu = b\sin\theta - \cos\theta$ and $e\sin\nu = b\cos\theta + \sin\theta$. The conic becomes $ab^2 - \lvert r \rvert\sin\theta\thinspace b - \lvert r \rvert(1 - \cos\theta) = 0$. The product of the roots is negative, so exactly one root is positive. It belongs to a point of the hyperbola, because $\nu_\infty > \frac\pi2$ gives $\nu > -\nu_\infty$. The velocity is $\sqrt{\mu/p}\thinspace (e\sin\nu\thinspace \hat r + (1 + e\cos\nu)\thinspace \hat t)$ with $p = ab^2$. ∎

The second hyperbola in the same plane, on which the spacecraft turns through $2\pi - \theta$, is not considered.

For an orbit from the parking orbit of radius $r_p$ to the Moon with a given $C_3$, the conservation of energy and angular momentum gives the components of the velocity at the distance $r$

```math
v_t = \frac{r_p}{r} \sqrt{C_3 + \frac{2\mu}{r_p}}, \qquad
v_r^2 = C_3 + \frac{2\mu}{r} - v_t^2 ,
\qquad\text{(11.12)}
```

and the Moon is out of reach if $v_r^2 < 0$. The incoming and the outgoing velocity relative to the Moon are the differences to the velocity of the Moon. The cost of the flyby, with a burn if the lengths differ or the angle is too large, is that of [chapter 6](06-interplanetary.md). The function searches a grid of the time of the flyby, of $C_3$ and of the angle of the plane, evaluates the six best cells exactly, and improves the best of them with the method of Nelder and Mead. The result is computed again by `verify_lga` with two-body propagation, and a candidate that fails is rejected.

## 11.6 Leaving along an unstable manifold

`departure.manifold_exits` follows the unstable manifold of an orbit about a Sun–Earth point ([chapter 4](04-manifolds.md)) to a distance of 1.5 million km from the Earth. `departure.manifold_porkchop` carries the states there to inertial axes for each date with (10.7) and connects them with the target by Lambert's problem ([section 6.2](06-interplanetary.md)). The value for each date and time of flight is the smallest

```math
\lvert v_{\text{Lambert}} - v_{\text{exit}} \rvert + w\, \lvert v_\infty \rvert_{\text{arrival}}
\qquad\text{(11.13)}
```

over all points of the manifold, where $w$ is a weight. The same table for a direct departure is returned for comparison. The attraction of the Earth after the exit is neglected.

## 11.7 A sequence of flybys in the ephemeris model

`refine.refine_mga` carries a solution of [chapter 6](06-interplanetary.md) into the model with the Sun, the planets of the route, Jupiter and Saturn as point masses, and with the Moon if the Earth is one of the planets ([section 1.11](01-models.md#111-the-ephemeris-model)), by multiple shooting ([section 3.8](03-periodic-orbits.md#38-multiple-shooting)). The nodes are the departure on the asymptote of the hyperbola (for $v_\infty$ below 2 km/s a point on the hyperbola itself, for a small body the body), points on the Kepler arcs, the places of the burns, three points at each flyby, and the arrival.

**The point closest to a planet.** Let $\hat S$ be the direction of the incoming velocity $v_\infty$, $\hat T = \hat S \times \hat k/\lvert \hat S \times \hat k \rvert$ with the pole $\hat k$ of the ecliptic, and $\hat R = \hat S \times \hat T$. With the closest distance $r_p$ and the angle $\beta$ let $\hat B = \hat T\cos\beta + \hat R\sin\beta$ and $e = 1 + r_pv_\infty^2/\mu$. Then

```math
r = r_p \left( \frac1e \hat S + \frac be \hat B \right), \qquad
v = \sqrt{v_\infty^2 + \frac{2\mu}{r_p}} \left( \frac be \hat S - \frac1e \hat B \right), \qquad b = \sqrt{e^2 - 1} .
\qquad\text{(11.14)}
```

*Proof.* The incoming asymptote makes the angle $\pi - \nu_\infty$ with the direction $\hat p$ to the closest point, with $\cos\nu_\infty = -1/e$. So $\hat S = \frac1e\hat p + \frac be\hat q$, where $\hat q$ is the direction of motion at the closest point. The direction $\hat B$ to the point where the asymptote crosses the plane perpendicular to it is $\frac be\hat p - \frac1e\hat q$, which is perpendicular to $\hat S$ and lies on the side of $\hat p$. Solving for $\hat p$ and $\hat q$ gives (11.14), and the speed follows from the energy. ∎

With `mode="feasibility"` the smallest correction that closes all the gaps is taken (Theorem 3.3). With `mode="min-dv"` the sum of the burns is then minimised, together with the burn at the arrival and the launch velocity, or the part of it above the given limit. The five numbers $v_\infty$, $r_p$ and $\beta$ and the time replace the state at every flyby (`refine.FlybyChart`, with the default `nlp="reduced"`), so the point stays the closest one and the lowest altitude is a bound on one variable.

**Arrival in an atmosphere.** For a given radius $r_e$ and flight-path angle $\gamma$ at the entry

```math
h = r_e \cos\gamma\, \sqrt{v_\infty^2 + \frac{2\mu}{r_e}}, \qquad e = \sqrt{1 + \frac{v_\infty^2h^2}{\mu^2}}, \qquad r_p = \frac{h^2}{\mu(1 + e)} ,
\qquad\text{(11.15)}
```

which together with (11.14) and the time from the entry to the closest point gives the state (`refine.entry_interface_state`).

**Change of the centre.** `refine.soi_switched_propagate` integrates about the body in whose sphere of influence the spacecraft is, with the radius $a\thinspace (m/M)^{2/5}$ ([2], equation 8.34) for a body of the mass $m$ at the distance $a$ from the mass $M$. The centre is chosen again after pieces of at most five days. All attractions stay in the equations, so the change affects only the rounding errors.

`refine.repropagate` integrates the whole solution once from its first state with smaller tolerances and reports the differences at the nodes.

## 11.8 Launch

A site at the latitude $\varphi$ and the right ascension $\alpha$ lies in the plane of an orbit with the inclination $i$ and the node $\Omega$ if its direction is perpendicular to the normal $(\sin i\sin\Omega, -\sin i\cos\Omega, \cos i)$ of the plane:

```math
\sin(\alpha - \Omega) = \frac{\tan\varphi}{\tan i} .
\qquad\text{(11.16)}
```

There are two solutions per day for $\lvert\varphi\rvert < i < 180° - \lvert\varphi\rvert$. The azimuth is (9.24). `launch_window.compute_launch_windows` corrects the times with the matrix (10.12) of the turning Earth. If the site never reaches the plane, it returns the moment of closest approach and the cost $2v\sin(\Delta i/2)$ of the change of the plane.

`launch_window.illustrate_ascent` draws a smooth curve with assumed times of the stages. It is an illustration and not a simulation of a rocket.

`launch_vehicles` holds published payloads against $C_3$ with their sources. Between two published values the payload is interpolated linearly, and beyond the last one no value is returned.

## 11.9 Orbits near the Moon

`cislunar.get_catalog_orbit(name)` returns an orbit of a list of known orbits after a differential correction ([section 3.2](03-periodic-orbits.md#32-differential-correction)). `cislunar.find_synodic_resonance(p, q)` computes the southern halo orbit about L2 with $pP = qP_{\text{syn}}$, where $P_{\text{syn}}$ is the time from one new Moon to the next, 29.53 days. With a family as the third argument it returns the member with the nearest period. For $p : q = 9 : 2$ the period is 6.56 days. In the units of [section 1.4](01-models.md#14-the-circular-restricted-three-body-problem) the month has 27.85 days instead of 27.32, so the function compares the ratio of $P$ to the month. `cislunar.eclipse_phasing_scan` moves the starting point along the orbit and adds up the time in the shadows of the Earth and the Moon ([section 1.13](01-models.md#113-sunlight-and-shadow)).

**Theorem 11.3 (frozen orbits under a distant body).** *Let a body with the gravitational parameter $`\mu_3`$ move on a circle of the radius $`a_3`$ in the reference plane. To first order in $`(a/a_3)^3`$ and after averaging over both motions, an orbit with $`\omega = \pm 90°`$ keeps $`e`$, $`i`$ and $`\omega`$ if $`\cos^2 i \le \frac35`$ and*

```math
e^2 = 1 - \tfrac53 \cos^2 i .
\qquad\text{(11.17)}
```

*Proof.* The tidal potential is $\frac{\mu_3}{2a_3^3}\left( 3(r \cdot \hat s)^2 - \lvert r \rvert^2 \right)$ with the direction $\hat s$ to the body ([3], section 6.3, to second order in $\lvert r \rvert/a_3$). The mean over the circle is $\frac{\mu_3}{4a_3^3}(\lvert r \rvert^2 - 3z^2)$. In the plane of the orbit, with $X = a(\cos E - e)$, $Y = a\sqrt{1 - e^2}\sin E$ and the mean over $dM = (1 - e\cos E)\thinspace dE$,

```math
\overline{X^2} = \tfrac12 a^2(1 + 4e^2), \qquad \overline{Y^2} = \tfrac12 a^2(1 - e^2), \qquad \overline{XY} = 0 .
\qquad\text{(11.18)}
```

With $z = \sin i\thinspace (X\sin\omega + Y\cos\omega)$ the averaged potential is

```math
\overline{ℛ} = \frac{\mu_3a^2}{4a_3^3} \left[ 1 + \tfrac32e^2 - \tfrac32\sin^2 i \left( 1 - e^2 + 5e^2\sin^2\omega \right) \right] .
\qquad\text{(11.19)}
```

At $\omega = \pm 90°$ its derivative with respect to $\omega$ is zero, so $e$ and $i$ are constant by (9.9). The rate of $\omega$ in (9.9) is proportional to

```math
(1 - e^2)(1 - 4\sin^2 i) + \cos^2 i\,(1 + 4e^2) = 5\cos^2 i - 3(1 - e^2) ,
\qquad\text{(11.20)}
```

which vanishes for (11.17). ∎

For the Moon the distant body is the Earth. The oblateness of the Moon and the eccentricity of its orbit are neglected here, so (11.17) is a first guess. `cislunar.elfo_design(a_km, e, inc_deg)` returns this value for the inclination as `kozai_frozen_e`. It also returns the share of the time in which a spacecraft with the given $e$ stands more than `min_el_deg`, 10° by default, above the horizon of the south pole.

`cislunar.stack_ephemeris` carries several revolutions into the ephemeris model, and `cislunar.station_keeping_nrho` is a simpler simulation than that of [section 3.10](03-periodic-orbits.md#310-staying-on-an-orbit). Once per revolution one linear step gives the burn after which $y$, $z$ and $\dot x$ have the values of the undisturbed orbit at a fixed later time.

## 11.10 Functions

| Name | Meaning |
| --- | --- |
| `burn_search.Problem` | section 11.1 |
| `orbit_transfer.search(system, target, size_km, route=…)` | orbit, scan and transfers in one call |
| `orbit_transfer.scan`, `orbit_transfer.direct`, `orbit_transfer.flyby`, `orbit_transfer.closest_on_manifold` | sections 11.2 and 11.3; the result `Transfer` has `total_ms`, `days`, `burns`, `arcs` |
| `moon_transfer.transfer`, `moon_transfer.search`, `moon_transfer.integrate` | section 11.4 |
| `departure.lga_departure`, `departure.hyperbola_through_point`, `departure.vinf_of`, `departure.verify_lga` | section 11.5 |
| `departure.manifold_exits`, `departure.manifold_porkchop` | section 11.6 |
| `refine.refine_mga`, `refine.Terminal`, `refine.summarise`, `refine.repropagate`, `refine.flyby_altitudes` | section 11.7 |
| `launch_window.launch_azimuth`, `launch_window.compute_launch_windows`, `launch_vehicles.rank_vehicles`, `launch_vehicles.hohmann_c3` | section 11.8 |
| `cislunar.get_catalog_orbit`, `cislunar.find_synodic_resonance`, `cislunar.eclipse_phasing_scan`, `cislunar.elfo_design`, `cislunar.stack_ephemeris` | section 11.9 |
| `route.to_body(key)` | the page of the application, the launch window and the flybys suggested for a body |

```python
import numpy as np
from halo import burn_search, cislunar, departure, moon_transfer, orbit_transfer, refine, spice

# Theorem 11.1: the best time of the burn is the passage of the closest point
p = burn_search.Problem(free=True)
best = p.best()
r, v = p.state(best["x"][0])
print("distance / closest distance", np.linalg.norm(r) / (p.a * (1 - p.e)), " angle", round(float(best["x"][1]), 6))
v1 = np.sqrt(p.mu * (1 + p.e) / (p.a * (1 - p.e)))
v2 = np.sqrt(v1**2 + p.mu * (1 / p.a - 1 / p.a_target))
print("cost", best["cost"], " (11.1)", v2 - v1)

# Theorem 11.2
r, s = np.array([3e5, 1e5, -4e4]), np.array([0.6, -1.1, 0.3])
v = departure.hyperbola_through_point(r, s)[0]
print("asymptote", departure.vinf_of(r, v))

# (11.14): the closest point has the asked distance, a perpendicular velocity, and the asked asymptote
q = refine.periapsis_from_bplane(s, 8000.0, 0.7, 398600.44)
print("distance", np.linalg.norm(q[:3]), " r.v", q[:3] @ q[3:], " back", refine.bplane_from_state(q, 398600.44))

# from the Earth to the Moon, patched conics and integrated
spice.load_default()
m = moon_transfer.transfer(spice.utc2et("2028-03-10"), 4.0 * 86400.0)
print(f"departure {m['dv_tli']:.3f} km/s, arrival {m['dv_loi']:.3f} km/s, C3 {m['c3']:.3f} km2/s2")

# transfers to a near-rectilinear halo orbit with one burn on arrival
orbit = cislunar.get_catalog_orbit("NRHO L2 S 9:2")
for t in orbit_transfer.direct(orbit, h_km=185.0, t_max_days=10.0, n=3)[:2]:
    print(f"{t.days:.2f} days: departure {t.dv_departure:.1f} m/s, arrival {t.dv_after:.1f} m/s")
```

## Sources

1. J. S. Parker and R. L. Anderson, *Low-Energy Lunar Trajectory Design*, JPL Deep Space Communications and Navigation Series (2013), section 3.3.
2. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014).
3. C. D. Murray and S. F. Dermott, *Solar System Dynamics*, Cambridge University Press (2000).
