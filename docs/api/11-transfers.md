# 11. Transfers

A transfer connects two orbits by arcs of free motion and a small number of manoeuvres, and its design consists in the choice of the arcs that minimise the cost. This chapter applies the methods of the preceding chapters to transfers from a parking orbit to the Moon, to a periodic orbit of the circular restricted three-body problem and to the planets, and to their correction in the ephemeris model. The modules are [`orbit_transfer`](../../src/halo/orbit_transfer.py), [`moon_transfer`](../../src/halo/moon_transfer.py), [`departure`](../../src/halo/departure.py), [`burn_search`](../../src/halo/burn_search.py), [`refine`](../../src/halo/refine.py), [`launch_window`](../../src/halo/launch_window.py), [`launch_vehicles`](../../src/halo/launch_vehicles.py) and [`cislunar`](../../src/halo/cislunar.py). Numbers in square brackets refer to the sources at the end.

**Contents**

- [11.1 Optimal impulsive manoeuvre at a given position](#111-optimal-impulsive-manoeuvre-at-a-given-position)
- [11.2 Transfers from a parking orbit to a periodic orbit](#112-transfers-from-a-parking-orbit-to-a-periodic-orbit)
- [11.3 Manoeuvre near the smaller primary](#113-manoeuvre-near-the-smaller-primary)
- [11.4 Transfers from the Earth to a lunar orbit](#114-transfers-from-the-earth-to-a-lunar-orbit)
- [11.5 Departure from the Earth with a lunar flyby](#115-departure-from-the-earth-with-a-lunar-flyby)
- [11.6 Departure along an unstable manifold](#116-departure-along-an-unstable-manifold)
- [11.7 Refinement of a flyby sequence in the ephemeris model](#117-refinement-of-a-flyby-sequence-in-the-ephemeris-model)
- [11.8 Launch](#118-launch)
- [11.9 Orbits near the Moon](#119-orbits-near-the-moon)
- [11.10 Functions](#1110-functions)
- [Sources](#sources)

## 11.1 Optimal impulsive manoeuvre at a given position

All manoeuvres of this chapter are impulsive: the velocity $v$ changes by the vector $\Delta v$ at a fixed position. The first question is where on an orbit and in which direction a single manoeuvre should be performed in order to change the semi-major axis with the smallest $\Delta v$.

**Theorem 11.1.** *Among all impulsive manoeuvres that change the velocity $`v`$ to a velocity of the magnitude $`w`$, the one with the smallest magnitude is parallel to $`v`$, and its magnitude is $`\lvert w - \lvert v \rvert \rvert`$. For an elliptic Keplerian orbit with the semi-major axis $`a_1`$, the smallest single manoeuvre that yields the semi-major axis $`a_2 > a_1`$ is performed at the periapsis in the direction of the velocity.*

([2], section 6.6, p. 319: equation 6.8 with the remark on parallel velocities, and equation 6.11 with the remark on the periapsis.)

*Proof.* The first statement is the triangle inequality $\lvert \Delta v \rvert \ge \lvert \lvert v + \Delta v \rvert - \lvert v \rvert \rvert$. For the second statement, the energy equation $v^2 = \mu(2/r - 1/a)$ ([2], equation 2.81) is evaluated before and after the manoeuvre at the same distance $r$. The difference of both equations yields

```math
w^2 - v^2 = \mu \left( \frac{1}{a_1} - \frac{1}{a_2} \right), \qquad
w - v = \frac{\mu(1/a_1 - 1/a_2)}{w + v} ,
\qquad\text{(11.1)}
```

where $v$ and $w$ denote magnitudes. The numerator does not depend on the position. The denominator is largest where the velocity has its largest magnitude, that is at the periapsis. ∎

The class `burn_search.Problem` formulates this result as an optimisation problem with one or two unknowns. For a prescribed unit vector $\hat u$ and the magnitude $\Delta v$ along it, the condition $\lvert v + \Delta v\thinspace \hat u \rvert = w$ with $w$ from (11.1) is a quadratic equation with the solutions

```math
\Delta v = -v \cdot \hat u \pm \sqrt{(v \cdot \hat u)^2 + w^2 - v^2} ,
\qquad\text{(11.2)}
```

of which the one with the smaller absolute value is used. The method `search` returns the iterates of the method of steepest descent, of Newton's method, or of a population-based search.

## 11.2 Transfers from a parking orbit to a periodic orbit

The simplest transfer to a periodic orbit has two manoeuvres. It starts from a circular parking orbit and ends on a periodic orbit of the circular restricted three-body problem ([section 1.4](01-models.md#14-the-circular-restricted-three-body-problem)). The first manoeuvre is the departure from the parking orbit, and the second one is the insertion into the periodic orbit or into its stable manifold.

**Departure.** The parking orbit has the radius $r_k$ about one of the primaries, called the departure body, which is at rest at the position $c$ in the rotating frame. By Lemma 1.1 with a constant distance of the primaries, the inertial velocity of the spacecraft relative to the departure body, expressed in components along the axes of the rotating frame, is

```math
w = \dot r + \hat z \times (r - c) .
\qquad\text{(11.3)}
```

At the periapsis of the transfer trajectory with respect to the departure body, $w$ is perpendicular to $r - c$. If the distance at this point is $r_k$, the plane and the phase of the parking orbit can be chosen such that the manoeuvre is tangential. With the circular velocity $\sqrt{\mu_h/r_k}$ ([2], equation 2.63), Theorem 11.1 then yields the departure manoeuvre

```math
\Delta v_1 = \lvert w \rvert - \sqrt{\frac{\mu_h}{r_k}} ,
\qquad\text{(11.4)}
```

where $\mu_h$ is the gravitational parameter of the departure body.

In the Sun–Earth system the smaller primary has the total mass of the Earth and the Moon, with the gravitational parameter $\mu_m$. On the parking orbit only the attraction of the Earth is relevant. Therefore $\lvert w \rvert^2$ in (11.4) is replaced by $\lvert w \rvert^2 - 2(\mu_m - \mu_h)/r_k$, so that the specific energy $\frac12\lvert w \rvert^2 - \mu/r$ is the same with both gravitational parameters.

**Condition for a transfer.** The transfers are computed backwards in time, as in [1], section 3.3.1. The final state is a point of the periodic orbit, or a point of its stable manifold ([chapter 4](04-manifolds.md)) at the time $t_c$ before the arrival on the orbit. The insertion manoeuvre $\Delta v_2$ is subtracted from its velocity, and the state is propagated backwards to the first periapsis with respect to the departure body, at the distance $r_p$. A transfer exists if

```math
r_p(s, t_c, \Delta v_2) = r_k ,
\qquad\text{(11.5)}
```

where $s$ is the phase along the periodic orbit. It corresponds to step 4 of the procedure in [1], p. 125.

**Search.** The condition is solved in two steps.

1. The function `orbit_transfer.scan` assumes an insertion manoeuvre parallel to the inertial velocity (11.3), similar to the tangential manoeuvre in [1], and evaluates a grid of $s$ and $t_c$. For 31 values of the signed magnitude of the manoeuvre between $-0.3$ and 1.2 km/s the sign of $r_p - r_k$ is determined, and the change of sign with the smallest magnitude is refined by bisection. Two roots within one step of this grid are not detected.
2. The function `orbit_transfer.direct` uses the best of these transfers as initial approximations. It minimises the total $\Delta v$, $\Delta v_1 + \lvert\Delta v_2\rvert$, over $s$, $t_c$ and the three components of $\Delta v_2$ subject to the condition (11.5).

The transfers are returned in the order of increasing time of flight. The total $\Delta v$ of each transfer is lower than that of all faster ones.

**Numerical optimisation.** The problem of minimising $f(z)$ subject to $e(z) = 0$ and $g(z) \ge 0$ is solved with the sequential quadratic programming method SLSQP of SciPy. Let $J = \partial e/\partial z = U\Sigma V^{\mathsf T}$ be the singular value decomposition of the Jacobian matrix of the equality constraints ([8], equation 7.208). In these problems some singular values $\sigma_i$ are about a thousand times larger than others. In every round of the optimisation the unknowns are therefore replaced by $w$, defined by

```math
z = z_0 + V D^{-1} w, \qquad D = \mathrm{diag}(\max(\sigma_i, 1)) .
\qquad\text{(11.6)}
```

From this definition $\partial e/\partial w = U\Sigma D^{-1}$, which has no singular value above 1. At the end, a few Newton steps with the pseudoinverse, $\Delta z = -J^+e$ (Theorem 3.3), reduce the residual of the equality constraints. The result is a local minimum, and a transfer with a lower total $\Delta v$ can exist.

## 11.3 Manoeuvre near the smaller primary

A third manoeuvre can be performed during a flyby of the other primary, for example of the Moon for a departure from the Earth. Transfers of this type are computed by the function `orbit_transfer.flyby`.

The unknowns are the state at the flyby (six components), the manoeuvre at this point (three components), the time from the flyby to the arrival, and the phase of the arrival on the periodic orbit. The equality constraints are the condition (11.5) for the arc that is propagated backwards from the flyby, and the continuity of the position at the arrival. The inequality constraints are an upper limit of the time of flight and a lower limit of the altitude at the flyby. The cost function is the sum of the magnitudes of the three manoeuvres.

The altitude is evaluated on the osculating two-body orbit about the primary with the gravitational parameter $\mu_2$. With the magnitude $h$ of the angular momentum and the specific energy $ℰ$ of this orbit, the periapsis distance ([2], equation 2.50) and the eccentricity ([2], equation 2.60 solved for $e$) are

```math
r_{\min} = \frac{h^2}{\mu_2(1 + e)}, \qquad e = \sqrt{1 + \frac{2ℰh^2}{\mu_2^2}} .
\qquad\text{(11.7)}
```

This approximation is used only during the optimisation. The final transfer is integrated numerically in the CR3BP, and it is discarded if its lowest altitude is more than 20 km below the limit.

The initial approximations are obtained from random states near the other primary, which are propagated backwards to the departure body and forwards to the periodic orbit. The optimisation is repeated from `count` of these initial approximations. The best result is then continued to shorter times of flight.

## 11.4 Transfers from the Earth to a lunar orbit

The transfer from a circular parking orbit about the Earth to a circular orbit about the Moon is computed in two stages. The patched-conic approximation of `moon_transfer.transfer` supplies the two manoeuvres and the time of flight, and `moon_transfer.integrate` corrects this result by numerical integration.

**Geocentric arc.** The transfer is a Keplerian arc about the Earth, with the gravitational parameter $\mu$ of the Earth, the periapsis distance $r_p$ and the characteristic energy $C_3 = v^2 - 2\mu/r$. The characteristic energy is twice the specific energy ([1], p. 24). Let $r$ be the geocentric distance of the centre of the Moon at the arrival. For $C_3 < 0$ the orbit is an ellipse with $a = -\mu/C_3$ and $e = 1 - r_p/a$, and the time $t$ from the periapsis to the distance $r$ is ([2], equations 3.25, 3.14 and 3.15 with 2.83)

```math
\cos E = \frac{1 - r/a}{e}, \qquad t = \sqrt{\frac{a^3}{\mu}}\, (E - e\sin E) .
\qquad\text{(11.8)}
```

For $C_3 > 0$ the corresponding relations are $\cosh F = (1 - r/a)/e$ and $t = \sqrt{-a^3/\mu}\thinspace (e\sinh F - F)$ with $a < 0$ ([2], equations 3.34, 3.40 and 3.46, where $a$ is positive). The function `moon_transfer.c3_for` solves the equation for $C_3$ at a given time of flight with Brent's method. The time of flight before the apoapsis is largest if the apoapsis lies at the distance of the Moon, that is for $a = (r + r_p)/2$ and $C_3 = -2\mu/(r + r_p)$.

**Orbital plane.** The plane of the transfer contains the direction $\hat u$ to the Moon at the arrival. Let $\delta$ be the declination of the Moon at this time. By the argument for (9.24), the azimuth $A$ of the velocity at the arrival satisfies $\sin A = \cos i/\cos\delta$. For $\lvert\delta\rvert < i < 180° - \lvert\delta\rvert$ this equation has two solutions, which correspond to two planes. If the prescribed inclination is smaller than the magnitude of the declination, a plane with $i = \lvert\delta\rvert$ is used.

**Insertion.** Let $v_\infty$ be the magnitude of the velocity relative to the Moon at the end of the geocentric arc, and let $\mu_M$ be the gravitational parameter of the Moon. The manoeuvre at the periapsis of the hyperbola that yields a circular orbit of the radius $r_m$ is ([2], equation 8.60 with $e = 0$)

```math
\Delta v_2 = \sqrt{v_\infty^2 + \frac{2\mu_M}{r_m}} - \sqrt{\frac{\mu_M}{r_m}} .
\qquad\text{(11.9)}
```

**Correction.** The function `moon_transfer.integrate` corrects the patched-conic solution in the ephemeris model, with the Earth, the Moon and the Sun as point masses. The two unknowns are the magnitude of the velocity after the departure manoeuvre and the angular position of the departure point in the orbital plane. The two conditions are the altitude at the periapsis with respect to the Moon and the time of this periapsis. They are solved with Newton's method, for both directions of motion about the Moon.

## 11.5 Departure from the Earth with a lunar flyby

An interplanetary transfer requires a prescribed asymptotic velocity $v_\infty$ relative to the Earth. The function `departure.lga_departure` searches for a flyby of the Moon that supplies a part of this velocity. The geocentric arc after the flyby is a hyperbola that passes through the position of the Moon and has the prescribed asymptotic velocity. The velocity on this hyperbola is given in closed form in [3], section 6.8; the following theorem states it in the form that is implemented.

**Theorem 11.2.** *Let $`\theta \in (0, \pi)`$ be the angle between the position vector $`r`$ and the direction of the asymptotic velocity $`v_\infty`$, and let $`a = \mu/v_\infty^2`$. There is exactly one hyperbola on which the spacecraft departs from $`r`$, traverses the angle $`\theta`$ and has the asymptotic velocity $`v_\infty`$. With $`b = \sqrt{e^2 - 1}`$,*

```math
b = \frac{\lvert r \rvert\sin\theta + \sqrt{\lvert r \rvert^2\sin^2\theta + 4a\lvert r \rvert(1 - \cos\theta)}}{2a} ,
\qquad\text{(11.10)}
```

*and the velocity at $`r`$, with the unit vector $`\hat t`$ perpendicular to $`\hat r`$ in the direction of motion, is*

```math
v = \frac{1}{b}\sqrt{\frac\mu a} \left[ (b\cos\theta + \sin\theta)\, \hat r + (1 + b\sin\theta - \cos\theta)\, \hat t \right] .
\qquad\text{(11.11)}
```

([3], equations 6.121 and 6.122, p. 294, in another form: $v = (D + \frac12v_\infty)\thinspace \hat s + (D - \frac12v_\infty)\thinspace \hat r$ with the unit vector $\hat s$ along the asymptotic velocity and $D^2 = \mu/(\lvert r \rvert(1 + \cos\theta)) + \frac14v_\infty^2$. Both forms agree with $D = v_\infty(\frac12 + \tan\frac\theta2/b)$.)

*Proof.* The orbit equation is $\lvert r \rvert(1 + e\cos\nu) = a(e^2 - 1) = ab^2$. The true anomaly of the asymptote satisfies $\cos\nu_\infty = -1/e$ ([2], equation 2.97), and hence $e\sin\nu_\infty = b$. The true anomaly at $r$ is $\nu = \nu_\infty - \theta$, so that $e\cos\nu = b\sin\theta - \cos\theta$ and $e\sin\nu = b\cos\theta + \sin\theta$. Substitution into the orbit equation yields $ab^2 - \lvert r \rvert\sin\theta\thinspace b - \lvert r \rvert(1 - \cos\theta) = 0$. The product of the roots of this quadratic equation is negative, and therefore exactly one root is positive, which is (11.10). It corresponds to a point of the hyperbola, because $\nu_\infty > \frac\pi2$ implies $\nu > -\nu_\infty$. The components of the velocity are $\sqrt{\mu/p}\thinspace e\sin\nu$ along $\hat r$ and $\sqrt{\mu/p}\thinspace (1 + e\cos\nu)$ along $\hat t$, with $p = ab^2$ ([2], equations 2.48 and 2.49), which gives (11.11). ∎

A second hyperbola in the same plane, on which the spacecraft traverses the angle $2\pi - \theta$, is not considered. The function `departure.hyperbola_through_point` evaluates (11.10) and (11.11).

**Arc to the Moon.** Consider the arc from the parking orbit of the radius $r_p$ to the Moon with a given $C_3$ and a tangential departure. By the energy equation $v^2 = C_3 + 2\mu/r$ ([2], equations 2.113 and 2.114) and the conservation of the angular momentum $h = rv_t$ ([2], equation 2.31), the transverse and the radial component of the velocity at the distance $r$ are

```math
v_t = \frac{r_p}{r} \sqrt{C_3 + \frac{2\mu}{r_p}}, \qquad
v_r^2 = C_3 + \frac{2\mu}{r} - v_t^2 .
\qquad\text{(11.12)}
```

The distance of the Moon is not reached if $v_r^2 < 0$.

**Search.** The incoming and the outgoing velocity relative to the Moon are the differences between the geocentric velocities of the two arcs and the velocity of the Moon. The $\Delta v$ at the flyby is that of [chapter 6](06-interplanetary.md). It is zero unless the magnitudes of the two relative velocities differ or the required turn angle exceeds the largest possible one. The function evaluates an approximation of the total $\Delta v$ on a grid of the epoch of the flyby, of $C_3$ and of the angle that defines the orbital plane. The six best grid points are then evaluated with the complete model of the flyby, and the best of them is improved with the simplex method of Nelder and Mead. The function `departure.verify_lga` recomputes the result by two-body propagation, and a candidate that does not satisfy this check is rejected.

## 11.6 Departure along an unstable manifold

A spacecraft on an unstable periodic orbit about a libration point of the Sun–Earth system can leave the vicinity of the Earth along the unstable manifold of the orbit. A departure towards a planet or another target can make use of this motion.

The function `departure.manifold_exits` propagates the unstable manifold of the periodic orbit ([chapter 4](04-manifolds.md)) to a distance of 1.5 million km from the Earth. The function `departure.manifold_porkchop` transforms the states at this distance to the inertial frame for every departure epoch with (10.7). The heliocentric arc from each of these positions to the target is the solution of Lambert's problem ([section 6.2](06-interplanetary.md#62-lamberts-problem)). For every epoch and time of flight the function returns the smallest value of the cost function

```math
\lvert v_{\text{Lambert}} - v_{\text{exit}} \rvert + w\, \lvert v_\infty \rvert_{\text{arrival}}
\qquad\text{(11.13)}
```

over all states of the manifold. Here $v_{\text{exit}}$ is the heliocentric velocity on the manifold, $v_{\text{Lambert}}$ is the initial velocity of the Lambert arc from Theorem 6.2, and $w$ is a weight of the arrival velocity. The corresponding table for a direct departure from the Earth is returned for comparison. The attraction of the Earth after the exit is neglected.

## 11.7 Refinement of a flyby sequence in the ephemeris model

A patched-conic trajectory does not satisfy the full equations of motion, since the attraction of the planets is neglected between the encounters and that of the Sun during them. The function `refine.refine_mga` corrects a patched-conic solution of [chapter 6](06-interplanetary.md) in the ephemeris model ([section 1.11](01-models.md#111-the-ephemeris-model)) by multiple shooting ([section 3.8](03-periodic-orbits.md#38-multiple-shooting)). The model contains, as point masses with positions from the ephemeris DE440, the Sun, the planets of the sequence, Jupiter and Saturn, and in addition the Moon if the Earth is one of the planets.

**Nodes.** The first node lies at the departure on the asymptote of the hyperbola. For $v_\infty$ below 2 km/s it is a point on the hyperbola itself, and for a small body it is the position of the body. Further nodes are points on the Keplerian arcs, the positions of the manoeuvres, three points at each flyby, and the arrival.

**State at the periapsis of a flyby.** The state at the periapsis is computed from the incoming asymptotic velocity $v_\infty$, the periapsis distance $r_p$ and the angle $\beta$ in the B-plane. Let $\hat S$ be the unit vector along $v_\infty$, let $\hat T = \hat S \times \hat k/\lvert \hat S \times \hat k \rvert$ with the pole $\hat k$ of the ecliptic, and let $\hat R = \hat S \times \hat T$ ([5], equation 25, for a general reference direction $\hat k$). The direction from the centre of the planet to the point where the asymptote crosses the B-plane is $\hat B = \hat T\cos\beta + \hat R\sin\beta$. With the eccentricity $e = 1 + r_pv_\infty^2/\mu$ ([2], equation 8.53) the state is

```math
r = r_p \left( \frac1e \hat S + \frac be \hat B \right), \qquad
v = \sqrt{v_\infty^2 + \frac{2\mu}{r_p}} \left( \frac be \hat S - \frac1e \hat B \right), \qquad b = \sqrt{e^2 - 1} .
\qquad\text{(11.14)}
```

*Derivation.* Let $\hat p$ be the unit vector towards the periapsis and $\hat q$ the unit vector along the velocity at the periapsis. The incoming asymptote forms the angle $\pi - \nu_\infty$ with $\hat p$, where $\cos\nu_\infty = -1/e$. In [6], section 3.2, p. 59, the vectors $\hat S = \frac1e\hat p + \frac be\hat q$ and $\hat B = \frac be\hat p - \frac1e\hat q$ are given. Solving these two equations for $\hat p$ and $\hat q$ yields the two brackets of (11.14). The magnitude of the velocity at the periapsis follows from the energy equation ([2], equation 8.58).

**Correction and optimisation.** With `mode="feasibility"` the correction with the smallest norm that removes all defects is computed (Theorem 3.3). With `mode="min-dv"` the total $\Delta v$ of the manoeuvres is then minimised. The cost function also contains the manoeuvre at the arrival and the departure velocity $v_\infty$, or its part above the prescribed limit.

With the default `nlp="reduced"` the state at every flyby is replaced by the three components of $v_\infty$, by $r_p$ and by $\beta$ (`refine.FlybyChart`), in addition to the epoch. By (11.14) the node then remains the periapsis of the osculating hyperbola, and the lower limit of the altitude is a bound on the single variable $r_p$.

**Arrival at the interface of an atmosphere.** Let the radius $r_e$ of the entry interface and the flight-path angle $\gamma$ at this radius be prescribed. With the angular momentum $h = r_ev\cos\gamma$ ([2], equation 2.31), the velocity from the energy equation ([2], equation 2.113), the eccentricity ([2], equation 2.60) and the periapsis distance ([2], equation 2.50), the elements of the approach hyperbola are

```math
h = r_e \cos\gamma\, \sqrt{v_\infty^2 + \frac{2\mu}{r_e}}, \qquad e = \sqrt{1 + \frac{v_\infty^2h^2}{\mu^2}}, \qquad r_p = \frac{h^2}{\mu(1 + e)} .
\qquad\text{(11.15)}
```

Together with (11.14) and the time from the entry interface to the periapsis they determine the state (`refine.entry_interface_state`).

**Change of the central body.** The function `refine.soi_switched_propagate` integrates the equations of motion relative to the body in whose sphere of influence the spacecraft is located. The radius of this sphere is $a\thinspace (m/M)^{2/5}$ for a body of the mass $m$ at the distance $a$ from the body of the mass $M$ ([2], equation 8.34). The central body is selected again after arcs of at most five days. The attraction of all bodies is included in every arc, so that the selection influences only the rounding errors.

**Accuracy.** The function `refine.repropagate` integrates the complete solution once from its first state with smaller tolerances and returns the differences at the nodes.

## 11.8 Launch

A launch into a prescribed orbital plane without a change of the plane is possible when the rotation of the Earth carries the launch site into this plane. This section determines the corresponding times.

Let $\varphi$ be the latitude of the launch site and $\alpha$ its right ascension. The site lies in the plane of an orbit with the inclination $i$ and the right ascension of the ascending node $\Omega$ if its position vector is perpendicular to the normal $(\sin i\sin\Omega, -\sin i\cos\Omega, \cos i)$ of the plane. This condition yields ([4], equation 16.7)

```math
\sin(\alpha - \Omega) = \frac{\tan\varphi}{\tan i} .
\qquad\text{(11.16)}
```

For $\lvert\varphi\rvert < i < 180° - \lvert\varphi\rvert$ the site crosses the plane twice per day ([4], p. 385). The azimuth of the velocity is (9.24).

**Implementation.** The function `launch_window.compute_launch_windows` corrects the times with the matrix (10.12) of the orientation of the Earth. If the site never reaches the plane, the function returns the time of the smallest angular distance from the plane and the $\Delta v$ of the change of the plane, $2v\sin(\Delta i/2)$ from (9.22).

The function `launch_window.illustrate_ascent` draws a smooth curve with assumed times of the stages. The curve is an illustration and not a simulation of the ascent.

The module `launch_vehicles` contains published values of the payload mass as a function of $C_3$ with their sources. The payload between two published values is interpolated linearly. No value is returned beyond the last published one.

## 11.9 Orbits near the Moon

Orbits in the vicinity of the Moon are subject to the attraction of the Earth as well. Reference orbits are therefore periodic orbits of the CR3BP or, close to the Moon, orbits whose mean eccentricity, inclination and argument of periapsis are constant under the attraction of the Earth.

**Reference orbits.** The function `cislunar.get_catalog_orbit(name)` returns an orbit from a list of known periodic orbits after a differential correction ([section 3.2](03-periodic-orbits.md#32-differential-correction)). The function `cislunar.find_synodic_resonance(p, q)` computes the southern halo orbit about L2 whose period $P$ satisfies $pP = qP_{\text{syn}}$, where $P_{\text{syn}} = 29.53$ days is the synodic month, the mean time between two new Moons ([4], p. 257). With a family as the third argument it returns the member of this family with the nearest period. For $p : q = 9 : 2$ the period is 6.56 days.

In the units of [section 1.4](01-models.md#14-the-circular-restricted-three-body-problem) the period of the primaries is 27.85 days, whereas the sidereal month is 27.32 days. The function therefore compares the ratio of $P$ to the period of the primaries and not the period in days.

The function `cislunar.eclipse_phasing_scan` varies the initial phase along the orbit and returns the accumulated time in the shadows of the Earth and the Moon ([section 1.13](01-models.md#113-solar-radiation-pressure-and-shadow)).

**Theorem 11.3 (frozen orbits under a distant body).** *Let a distant point mass with the gravitational parameter $`\mu_3`$ move on a circular orbit of the radius $`a_3`$ in the reference plane, and let it be the only perturbation of an orbit about a central point mass. Let the perturbing potential be truncated at the second order of the expansion in Legendre polynomials and be averaged over both motions. For $`\omega = \pm 90°`$ the elements $`e`$, $`i`$ and $`\omega`$ are constant if $`\cos^2 i \le \frac35`$ and*

```math
e^2 = 1 - \tfrac53 \cos^2 i .
\qquad\text{(11.17)}
```

([7], equation 13 with the assumptions of section 2.2.1, p. 4, and p. 5 for the second value of $\omega$.)

*Proof.* The averaged potential is ([7], equation 4, with $\mu_3/a_3^3$ in place of $(1 - \mu)n_E^2$ and with multiples of $i$ and $\omega$ replaced by squares)

```math
\overline{ℛ} = \frac{\mu_3a^2}{4a_3^3} \left[ 1 + \tfrac32e^2 - \tfrac32\sin^2 i \left( 1 - e^2 + 5e^2\sin^2\omega \right) \right] .
\qquad\text{(11.18)}
```

At $\omega = \pm 90°$ its derivative with respect to $\omega$ is zero, so that $e$ and $i$ are constant by (9.9). Substituting (11.18) into the equation for $\dot\omega$ in (9.9) shows that $\dot\omega$ is proportional to

```math
(1 - e^2)(1 - 4\sin^2 i) + \cos^2 i\,(1 + 4e^2) = 5\cos^2 i - 3(1 - e^2) ,
\qquad\text{(11.19)}
```

which agrees with equation 8 of [7] at $\omega = 90°$. This expression vanishes for (11.17). ∎

For an orbit about the Moon the distant body is the Earth. The oblateness of the Moon and the eccentricity of its orbit are neglected in Theorem 11.3, and (11.17) is an initial approximation for a numerical model. The function `cislunar.elfo_design(a_km, e, inc_deg)` returns the eccentricity (11.17) for the given inclination as `kozai_frozen_e`. It also returns the fraction of the time during which a spacecraft with the given $e$ is more than `min_el_deg`, 10° by default, above the horizon of the lunar south pole.

**Ephemeris model.** The function `cislunar.stack_ephemeris` transfers several revolutions of an orbit to the ephemeris model. The function `cislunar.station_keeping_nrho` simulates the orbit maintenance with a simpler method than that of [section 3.10](03-periodic-orbits.md#310-station-keeping). Once per revolution a single linear correction determines the manoeuvre after which $y$, $z$ and $\dot x$ take the values of the reference orbit at a fixed later time.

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

# Theorem 11.1: the optimal position of the manoeuvre is the periapsis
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

# transfers to a near-rectilinear halo orbit with one insertion manoeuvre
orbit = cislunar.get_catalog_orbit("NRHO L2 S 9:2")
for t in orbit_transfer.direct(orbit, h_km=185.0, t_max_days=10.0, n=3)[:2]:
    print(f"{t.days:.2f} days: departure {t.dv_departure:.1f} m/s, arrival {t.dv_after:.1f} m/s")
```

## Sources

1. J. S. Parker and R. L. Anderson, *Low-Energy Lunar Trajectory Design*, JPL Deep Space Communications and Navigation Series (2013), section 3.3.
2. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014).
3. R. H. Battin, *An Introduction to the Mathematics and Methods of Astrodynamics*, revised ed., AIAA (1999), section 6.8.
4. K. F. Wakker, *Fundamentals of Astrodynamics*, Delft University of Technology (2015), ISBN 978-94-6186-419-2.
5. J. Yang, Z. Zhang, F. Jiang and J. Li, *Low-Energy Transfer Design of Heliocentric Formation Using Lunar Swingby on the Example of LISA*, Aerospace 10(1), 18 (2023).
6. NASA Goddard Space Flight Center, *General Mission Analysis Tool (GMAT): Mathematical Specifications*, draft for release R2026a (2026), section 3.2.
7. B. Park, K. C. Howell and D. Brack, *Elliptical Lunar Frozen Orbit Constellations: Torus-Based Design and Analysis*, [arXiv:2608.10417](https://arxiv.org/abs/2608.10417) (2026).
8. H. Schaub and J. L. Junkins, *Analytical Mechanics of Aerospace Systems* (2002).
