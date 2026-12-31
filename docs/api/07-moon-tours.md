# 7. Tours of moons

A spacecraft in orbit about a planet can use its moons in the same way as an interplanetary flight uses the planets. This chapter derives the equations for flybys that change the size or the plane of the orbit, for returns to the same moon, for small burns with a large effect on the arrival speed, and for the regime in which a flyby can no longer be separated from the orbit about the planet. The modules are [`tours`](../../src/halo/tours.py), [`tours3b`](../../src/halo/tours3b.py) and [`tours_eph`](../../src/halo/tours_eph.py). Numbers in square brackets refer to the sources at the end.

**Contents**

- [7.1 Model and angles](#71-model-and-angles)
- [7.2 What one flyby can do](#72-what-one-flyby-can-do)
- [7.3 Resonant returns](#73-resonant-returns)
- [7.4 Rotation of the plane](#74-rotation-of-the-plane)
- [7.5 Transfers from node to node](#75-transfers-from-node-to-node)
- [7.6 Burns far from the moon](#76-burns-far-from-the-moon)
- [7.7 From moon to moon](#77-from-moon-to-moon)
- [7.8 Arrival at a planet and at a moon](#78-arrival-at-a-planet-and-at-a-moon)
- [7.9 The Tisserand–Poincaré graph](#79-the-tisserandpoincaré-graph)
- [7.10 Encounters far from the moon](#710-encounters-far-from-the-moon)
- [7.11 Ballistic capture](#711-ballistic-capture)
- [7.12 Tubes between two moons](#712-tubes-between-two-moons)
- [7.13 Tours with the real positions of the moons](#713-tours-with-the-real-positions-of-the-moons)
- [7.14 Functions](#714-functions)
- [Sources](#sources)

## 7.1 Model and angles

In sections 7.1 to 7.8 the moons move on circles in one plane. A flyby happens at the position of the moon and only turns the velocity $v_\infty$ relative to it, as in [section 6.4](06-interplanetary.md#64-the-flyby-of-a-planet). Let $\mu$ be the gravitational parameter of the planet, $\mu_M$ that of the moon, $a_M$ the radius of its orbit and $v_M = \sqrt{\mu/a_M}$ its speed.

At the flyby let $\hat r$ point away from the planet, $\hat t$ along the motion of the moon, and $\hat n = \hat r \times \hat t$. With the pump angle $\alpha$ between $v_\infty$ and the velocity of the moon and the crank angle $\kappa$ about it, and with $V = \lvert v_\infty \rvert$,

```math
v_\infty = V \left[ \cos\alpha\, \hat t + \sin\alpha \left( \cos\kappa\, \hat r + \sin\kappa\, \hat n \right) \right].
\qquad\text{(7.1)}
```

The two angles are standard ([1], section II and figure 2, where the crank angle is $\pi - \kappa$). The velocity with respect to the planet has the components

```math
v_t = v_M + V\cos\alpha, \qquad v_r = V\sin\alpha\cos\kappa, \qquad v_n = V\sin\alpha\sin\kappa ,
\qquad\text{(7.2)}
```

and the orbit about the planet follows from its energy and its angular momentum:

```math
\begin{aligned}
\mathcal E &= \tfrac12 (v_M^2 + V^2) + v_M V \cos\alpha - \frac{\mu}{a_M}, & a &= -\frac{\mu}{2\mathcal E}, \\
h &= a_M \sqrt{v_t^2 + v_n^2}, & e &= \sqrt{1 + \frac{2\mathcal E h^2}{\mu^2}}, \qquad \tan i = \frac{\lvert v_n \rvert}{v_t} .
\end{aligned}
\qquad\text{(7.3)}
```

The energy depends on $\alpha$ only. A change of the pump angle changes the period, and a change of the crank angle alone turns the plane and changes the shape at the same period. By Theorem 6.4 all of these orbits have the same Tisserand parameter, $\mathcal T = 3 - V^2/v_M^2$.

## 7.2 What one flyby can do

By (6.17) the largest turn is

```math
\sin\frac{\delta_{\max}}{2} = \frac{1}{1 + (R_M + h_{\min}) V^2/\mu_M} ,
\qquad\text{(7.4)}
```

where $R_M$ is the radius of the moon and $h_{\min}$ the lowest altitude allowed. The turn that leads from $(\alpha_0, \kappa_0)$ to $(\alpha_1, \kappa_1)$ is the angle between two unit vectors of the form (7.1),

```math
\cos\delta = \cos\alpha_0\cos\alpha_1 + \sin\alpha_0\sin\alpha_1\cos(\kappa_1 - \kappa_0) ,
\qquad\text{(7.5)}
```

and it needs the closest distance

```math
r_p = \frac{\mu_M}{V^2} \left( \frac{1}{\sin(\delta/2)} - 1 \right).
\qquad\text{(7.6)}
```

## 7.3 Resonant returns

If the spacecraft makes $m$ revolutions while the moon makes $n$, they meet again at the same place, with the same $V$. The period $P = (n/m) P_M$ fixes $a = [\mu (P/2\pi)^2]^{1/3}$, and by (7.3)

```math
\cos\alpha = \frac{v^2 - v_M^2 - V^2}{2 v_M V}, \qquad v^2 = \mu\left( \frac{2}{a_M} - \frac1a \right) .
\qquad\text{(7.7)}
```

The resonance can be reached if this number is between $-1$ and 1.

`tours.pump_sequence` looks for the fastest chain of resonant returns from one period to another. The crank angle is kept, so one flyby changes $\alpha$ by at most $\delta_{\max}$. Every resonance is a point of a graph, two points are joined if their pump angles differ by at most $\delta_{\max}$, and the cost of a step is $n P_M$. Dijkstra's method gives the shortest path in such a graph.

## 7.4 Rotation of the plane

If $\alpha$ and the period stay the same, (7.5) gives the largest change of the crank angle in one flyby,

```math
\cos\Delta\kappa_{\max} = \frac{\cos\delta_{\max} - \cos^2\alpha}{\sin^2\alpha} ,
\qquad\text{(7.8)}
```

and any change is possible if the right side is below $-1$. As long as $v_M + V\cos\alpha > 0$, the inclination is largest at $\kappa = \pm\pi/2$, where $\tan i = V\sin\alpha/(v_M + V\cos\alpha)$. `tours.crank_sequence` divides a rotation into equal steps not larger than (7.8).

**Theorem 7.1.** *The largest inclination that can be reached with a given $V < v_M$ is $\arcsin(V/v_M)$.*

*Proof.* The velocity is the sum of $v_M \hat t$ and a vector of length $V$, so its end lies on a sphere of radius $V$ about the end of $v_M \hat t$. The angle $\zeta$ between $\hat t$ and a line from the origin to the sphere is largest for a tangent, where $\sin\zeta = V/v_M$. By (7.3) $\cos i = v_t/\sqrt{v_t^2 + v_n^2} \ge v_t/\lvert v \rvert = \cos\zeta$, so $i \le \zeta$, with equality for $v_r = 0$. One of the tangents has $v_r = 0$, so the bound is reached. ∎

## 7.5 Transfers from node to node

An inclined orbit can also meet the moon at both of its nodes. Both are at the distance $a_M$ from the planet and at opposite directions, so the conic $r = p/(1 + e\cos\nu)$ gives $p = a_M$ and $\nu = \pm 90°$. There

```math
v_\perp = \frac{\sqrt{\mu p}}{a_M} = v_M, \qquad v_r = \pm e\, v_M, \qquad
V^2 = v_M^2 \left[ e^2 + 2(1 - \cos i) \right],
\qquad\text{(7.9)}
```

where $v_\perp$ is the component perpendicular to $\hat r$, which is inclined by $i$ to $\hat t$. The moon needs $k + \frac12$ revolutions. The spacecraft needs $j$ revolutions and the arc between the nodes. At $\nu = 90°$ the eccentric anomaly satisfies $\cos E = e$, and with Kepler's equation the condition of the times is

```math
(1 - e^2)^{-3/2} \left( j + \tfrac12 \pm \tfrac12 \mp \frac{M_1}{\pi} \right) = k + \tfrac12, \qquad M_1 = \arccos e - e\sqrt{1 - e^2} ,
\qquad\text{(7.10)}
```

with the upper signs for an arc through the farthest point and the lower ones for an arc through the closest point. This equation gives $e$, and (7.9) gives $i$. `tours.pi_transfers` lists the solutions.

## 7.6 Burns far from the moon

Between two flybys of the same moon a burn at the apsis opposite to the encounter changes $V$ by more than its own size.

**Theorem 7.2.** *Let the orbit lie in the plane of the moon's orbit and have its direction. Let $dv$ be a small burn along the velocity at an apsis at the distance $r_b$, where the speed is $v_b$. Then*

```math
\frac{dV}{dv} = \frac{v_b - n_M r_b}{V}, \qquad n_M = \frac{v_M}{a_M} .
\qquad\text{(7.11)}
```

*Proof.* By Theorem 6.4, $V^2 = v_M^2(3 - \mathcal T)$. For a planar orbit $v_M^2 \mathcal T = -2\mathcal E + 2 n_M h$, because $v_M^2 a_M/a = \mu/a = -2\mathcal E$ and $2v_M^2\sqrt{a(1 - e^2)/a_M} = 2 h v_M/a_M$. The burn changes $\mathcal E$ by $v_b\,dv$ and $h$ by $r_b\,dv$. Hence $2V\,dV = 2 v_b\,dv - 2 n_M r_b\,dv$. ∎

The numerator is the speed in axes that turn with the moon. It is large where the spacecraft is far from the orbit of the moon. Outside of it the numerator is negative, so a burn along the velocity lowers $V$. Campagnola and Russell give the reason in terms of the Jacobi constant [2]; they call the manoeuvre $v_\infty$ leveraging.

**Timing.** The burn changes the second part of the orbit, so the first part has to be chosen such that the moon is met again. Let $\nu_1$ and $\nu_2$ be the true anomalies of the two crossings of the moon's orbit, $\Delta\theta$ the angle that the spacecraft sweeps in the time $t$ between them, and $n{:}m$ the resonance nearby. The condition is

```math
n_M\, t(\alpha) = \Delta\theta(\alpha) + 2\pi (n - m) .
\qquad\text{(7.12)}
```

`tours.leveraging` solves it for the pump angle at the departure, for a burn of any size. `tours.leveraging_to_vinf` finds the burn for a wanted $V$, and `tours.endgame` joins several such legs and the insertion into an orbit about the moon. `tours.endgame_steps` proposes a chain by taking the largest gain at each step; it is not optimal in general.

## 7.7 From moon to moon

Two orbits of constant $V$, one for each moon, cross in the plane of the closest and the farthest distance from the planet if one orbit meets both moons with these values. `tours.tisserand_graph` and `tours.tisserand_intersections` compute them as in [section 6.6](06-interplanetary.md#66-tisserands-parameter) ([3]).

**Theorem 7.3.** *Among the planar orbits that reach the circles of two moons and move in their direction, the half ellipse that touches both circles has the smallest $V$ at each of them.*

*Proof.* Let $a_1 < a_2$ be the radii and $n_k = \sqrt{\mu/a_k^3}$. The orbit crosses both circles, so its apsides satisfy $r_p \le a_1$ and $r_a \ge a_2$. By the proof of Theorem 7.2 a small burn $dv > 0$ along the velocity at an apsis at the distance $r_b$ changes $V_k$ by

```math
V_k\, dV_k = (v_b - n_k r_b)\, dv , \qquad k = 1, 2 .
\qquad\text{(7.13)}
```

At the farthest point the speed is below that of a circular orbit, so $v_b < \sqrt{\mu/r_a} \le \sqrt{\mu/a_k} \le n_k r_a$. A burn there raises $r_p$ and keeps $r_a$. Hence $V_k$ falls when $r_p$ grows. At the closest point $v_b > \sqrt{\mu/r_p} \ge \sqrt{\mu/a_k} \ge n_k r_p$. A burn there raises $r_a$ and keeps $r_p$, and a larger one leads to a parabola or a hyperbola. Hence $V_k$ grows with $r_a$ and is still larger for these. Both $V_1$ and $V_2$ are therefore smallest at $r_p = a_1$, $r_a = a_2$. ∎

`tours.hohmann_vinf` gives these two values. A flyby keeps $V$, so a tour from the first to the second moon cannot arrive with less unless burns or the gravity of other bodies change $V$.

## 7.8 Arrival at a planet and at a moon

`tours.insertion_dv` is (6.3) with the values of the moon. `tours.capture` treats the arrival at the planet with a flyby of a moon on the way in: the turn of the flyby is chosen between the limits of (7.4) such that the burn (6.3) at the new closest point, into an orbit with a given period, is smallest.

## 7.9 The Tisserand–Poincaré graph

At a low $V$ the flyby lasts so long that the two gravitational fields act at the same time. The circular problem of [chapter 1](01-models.md#15-the-jacobi-constant) then replaces the model of 7.1, with $\mu$ now the mass ratio of planet and moon and with the units of that chapter. Its constant $C$ takes over the role of $V$: far from the moon, by (1.17),

```math
C \approx \mathcal T = 3 - \frac{V^2}{v_M^2} .
\qquad\text{(7.14)}
```

$\mathcal T$ may now be larger than 3, where no flyby in the sense of 7.1 exists. The moon can still be reached if $C$ is below the value at L1 or at L2. `tours.tisserand_poincare_graph` draws the curves of constant $\mathcal T$ in the plane of the closest and farthest distances, from

```math
e^2 = 1 - \frac{(\mathcal T - 1/a)^2}{4a} .
\qquad\text{(7.15)}
```

A trajectory without burns stays on its curve, and an encounter with the moon moves it along the curve. Where two curves of two moons cross, a transfer without burns is possible as far as the energy is concerned ([4], equations 10 and 11 and figure 4).

A burn at an apsis changes the constant by $dC = -2 (v_b - r_b)\, dv$, which is (7.11) in these units. `tours3b.jacobi_change_dv` uses it.

## 7.10 Encounters far from the moon

Let the orbit come near the moon's orbit, but not closer than a few Hill radii (1.19). In axes centred on the planet that do not turn, the equation of motion is

```math
\ddot r = -\frac{(1 - \mu)\, r}{\lvert r \rvert^3} + \mu\, f(r, t), \qquad
f = \frac{r_M - r}{\lvert r_M - r \rvert^3} - r_M , \qquad r_M = (\cos t, \sin t, 0) .
\qquad\text{(7.16)}
```

The last term of $f$ is the acceleration of the planet, on which the axes are centred. The energy $K = \frac12\lvert \dot r \rvert^2 - (1 - \mu)/\lvert r \rvert$ obeys $\dot K = \mu\, \dot r \cdot f$. To first order in $\mu$ its change over one revolution, from the apsis far from the moon's orbit to the next one, is the integral along the undisturbed ellipse,

```math
\Delta K(a, e, \omega) = \mu \oint \dot r \cdot f \, dt , \qquad \Delta a = \frac{2a^2}{1 - \mu}\, \Delta K ,
\qquad\text{(7.17)}
```

where $\omega$ is the angle from the moon to the spacecraft at the apsis near the orbit of the moon. The second equation follows from $K = -(1 - \mu)/2a$. `tours3b.kick` integrates over the eccentric anomaly, and `tours3b.kick_direct` computes the same change by integrating the circular problem. This is the approximation of Ross and Scheeres [5]. They integrate the change of the angular momentum over the same revolution, their equation 3.7, and obtain the change of $K$ from the Jacobi constant (3.8 and 3.11).

**Keplerian map.** Let $a_n$ be the size of the orbit before the encounter $n$ and $\omega_n$ the angle there. After it the spacecraft needs one period of the new orbit to the next encounter, $2\pi\sqrt{a_{n+1}^3/(1 - \mu)}$. The moon advances by the same number of radians, so

```math
\frac{1}{a_{n+1}} = \frac{1}{a_n} - \frac{2\Delta K(a_n, e_n, \omega_n)}{1 - \mu}, \qquad
\omega_{n+1} = \omega_n - 2\pi\sqrt{\frac{a_{n+1}^3}{1 - \mu}} ,
\qquad\text{(7.18)}
```

and $e_n$ follows from (7.15) with a constant $\mathcal T$. This is the map of section 4 of [5] with $K = -(1 - \mu)/2a$; the direct change of the direction of the apsis at an encounter is neglected. `tours3b.keplerian_map` iterates it. A test compares the angles of five passages with an integration of the circular problem, for $\mathcal T = 3.02$ and the four starts $(a, \omega) = (1.5874, -0.2)$ at Europa, $(1.6, 0.12)$ at Ganymede and $(1.5, -0.15)$ and $(0.72, 0.15)$ at Callisto. They agree within 0.01 rad. For other starts differences of 0.035 rad were found. The map stops when the orbit comes within 1.5 Hill radii of the moon's orbit, where (7.17) is no longer a good approximation.

## 7.11 Ballistic capture

A trajectory is called captured without a burn if it comes from outside, passes near the moon, then makes a number of revolutions about it and does not leave during the time of the test. `tours3b.capture_map` tests this for a given $C$. The starting points are closest points to the moon, at the distance $\varrho$ and the angle $\vartheta$. There the velocity is perpendicular to the direction from the moon, and its size follows from the Jacobi constant,

```math
\lvert v \rvert^2 = 2\Omega(\varrho, \vartheta) - C .
\qquad\text{(7.19)}
```

This velocity can also belong to a farthest point. The distance has a minimum if $\lvert v \rvert^2 + r \cdot \dot v > 0$, with the position $r$ relative to the moon, and only these points are used. Every point is followed backwards and forwards until it leaves the sphere of `exit_hill` Hill radii, reaches the surface, or the time ends. The result depends on these limits, and on the number of revolutions asked for, so they have to be stated with it.

For the insertion from such a trajectory at the distance $\varrho$, the velocity in axes that do not turn is $\lvert v \rvert + \varrho$ for motion in the direction of the moon's own motion. The burn into an orbit with the eccentricity $e$ is

```math
\Delta v = \sqrt{2\Omega - C} + \varrho - \sqrt{\frac{\mu(1 + e)}{\varrho}} .
\qquad\text{(7.20)}
```

`tours3b.low_energy_endgame` adds up three parts: a chain of burns of section 7.6, one more burn at the apsis far from the moon that changes $\mathcal T$ of the last leg to the value of $C$ of the capture, and (7.20). The final approach is not computed, so the result is an estimate.

## 7.12 Tubes between two moons

The unstable manifold of a Lyapunov orbit about L1 or L2 of one moon leads away from that moon, and the stable manifold of an orbit at the other moon leads to it ([chapter 4](04-manifolds.md)). Far from both moons the motion is nearly a Kepler orbit about the planet. `tours3b.tube_transfer` takes the elements of the orbits in both tubes at the apsides far from the moon. The positions of the two moons at the start are free, so the ellipses may be turned against each other. Two ellipses are joined by two burns at the facing apsides, with half an ellipse between them. If their ranges of $r$ overlap, one burn is possible as well. At the distance $r$

```math
\Delta v = \sqrt{(v_{t1} - v_{t2})^2 + (v_{r1} - v_{r2})^2}, \qquad v_t = \frac hr, \quad v_r = \sqrt{\mu\left(\frac2r - \frac1a\right) - v_t^2} ,
\qquad\text{(7.21)}
```

here with the gravitational parameter $\mu$ of the planet, and the smallest value over $r$ is taken. The function uses the cheaper of the two ways. The method of patching tubes of two three-body problems is that of section 3 of Koon, Lo, Marsden and Ross [6]. The dates at which the moons are at the right places are not solved for.

## 7.13 Tours with the real positions of the moons

`tours_eph.refine` starts from a tour of the sections above and solves it again with the positions of the moons from an ephemeris. A flyby still happens at the centre of the moon. The unknowns are the state in the middle of each leg and the date of every flyby after the first. The conditions are

```math
\begin{aligned}
r_i(t_i) - r_{M,i}(t_i) &= 0, \qquad r_i(t_{i+1}) - r_{M,i+1}(t_{i+1}) = 0, \\
\lvert v_{i-1}(t_i) - v_{M,i}(t_i) \rvert &- \lvert v_i(t_i) - v_{M,i}(t_i) \rvert = 0 ,
\end{aligned}
\qquad\text{(7.22)}
```

for leg $i$ from the flyby $i$ to the flyby $i + 1$. The state in the middle is used because the map from the velocity at a flyby to the position after whole revolutions is singular: a change of the velocity that keeps the period does not change the final position to first order. The conditions leave some freedom. The sum of their squares is therefore minimised together with the squared distance from the first guess, multiplied by `pull`$^2$ $= 10^{-6}$. This selects a solution near the first guess. The conditions are then met up to a small rest, which the result states and which was about 1 km in the example of Ganymede.

With `model="kepler"` the legs are Kepler orbits. With `model="perturbed"` the oblateness of the planet (section 1.12), the Sun and all moons not met on the leg are added. The altitude of each flyby follows from (7.6) and is reported, but it is not a condition.

`tours.flybys_from_spk` goes in the other direction. It reads the trajectory of a real spacecraft, finds its flybys, and gives $V$, the turn, the two angles and the period before and after.

## 7.14 Functions

| Name | Meaning |
| --- | --- |
| `tours.MoonSystem.system("JUPITER")` | planet and moons; `system["EUROPA"]` is one moon with `sma`, `gm`, `radius`, `period`, `speed`, `cr3bp()` |
| `tours.vinf_to_orbit(moon, V, pump, crank)`, `tours.orbit_to_vinf(moon, a, e, inc)` | (7.2), (7.3) and their inverse |
| `tours.flyby(moon, V, before, after, alt_min)`, `tours.max_turn` | (7.4) to (7.6) |
| `tours.resonances`, `tours.pump_sequence`, `tours.crank_sequence`, `tours.pi_transfers` | sections 7.3 to 7.5 |
| `tours.leveraging`, `tours.leveraging_to_vinf`, `tours.endgame`, `tours.endgame_steps` | section 7.6 |
| `tours.tisserand_graph`, `tours.tisserand_intersections`, `tours.hohmann_vinf`, `tours.multi_moon_tour` | section 7.7 |
| `tours.insertion_dv`, `tours.capture` | section 7.8 |
| `tours.tisserand_poincare_graph`, `tours3b.jacobi_change_dv` | section 7.9 |
| `tours3b.kick`, `tours3b.kick_direct`, `tours3b.kick_function`, `tours3b.keplerian_map` | section 7.10 |
| `tours3b.capture_map`, `tours3b.capture_insertion_dv`, `tours3b.low_energy_endgame` | section 7.11 |
| `tours3b.tube_orbits`, `tours3b.tube_transfer` | section 7.12 |
| `tours_eph.Ephemeris`, `tours_eph.refine`, `tours_eph.refine_pump_sequence`, `tours.flybys_from_spk` | section 7.13 |

Lengths are in km, speeds in km/s, times in s and angles in radians. In `tours3b.kick` and `tours3b.keplerian_map`, $a$ is in units of $a_M$.

```python
import numpy as np
from halo import tours, tours3b

J = tours.MoonSystem.system("JUPITER")
g = J["GANYMEDE"]

# a flyby that keeps V, and with it Tisserand's parameter
V = 6.0
for r in tours.resonances(g, V, n_max=4, m_max=2, planet_radius=71492.0)[:3]:
    o = tours.vinf_to_orbit(g, V, r["pump"])
    print(f"{r['n']}:{r['m']}  pump {np.degrees(r['pump']):.2f}°  period {o['period'] / 86400:.3f} days ",
          "3 - V²/v²:", round(3 - (V / g.speed) ** 2, 12), " T:", round(tours.tisserand(g, o["a"], o["e"]), 12))

# Theorem 7.2 against the solution of (7.12) with a small burn
eu = J["EUROPA"]
V, dv = 1.5, 1e-4
q = tours.leveraging(eu, V, 4, 3, dv)
rb = q["orbit1"]["ra"]
vb = np.sqrt(J.gm * (2 / rb - 1 / q["orbit1"]["a"]))
print("gain:", q["gain"], " from (7.11):", (vb - eu.speed / eu.sma * rb) / V)

# the first-order change of the energy against the integration of the circular problem
w = np.array([-0.6, -0.2, 0.2, 0.6])
a, e = 1.35, tours3b.ecc_from_tisserand(1.35, 3.0)
print("(7.17):     ", tours3b.kick(tours.MoonSystem.system("SATURN")["RHEA"], a, e, w))
print("integration:", tours3b.kick_direct(tours.MoonSystem.system("SATURN")["RHEA"], a, e, w))
```

## Sources

1. S. Campagnola, B. B. Buffington, T. Lam, A. E. Petropoulos and E. Pellegrini, *Tour design techniques for the Europa Clipper mission*, Journal of Guidance, Control, and Dynamics 42, 2615–2626 (2019). Section II for the angles and the types of transfer.
2. S. Campagnola and R. P. Russell, *Endgame problem part 1: V-infinity-leveraging technique and the leveraging graph*, Journal of Guidance, Control, and Dynamics 33, 463–475 (2010).
3. N. J. Strange and J. M. Longuski, *Graphical method for gravity-assist trajectory design*, Journal of Spacecraft and Rockets 39, 9–16 (2002).
4. S. Campagnola and R. P. Russell, *Endgame problem part 2: multibody technique and the Tisserand–Poincaré graph*, Journal of Guidance, Control, and Dynamics 33, 476–486 (2010).
5. S. D. Ross and D. J. Scheeres, *Multiple gravity assists, capture, and escape in the restricted three-body problem*, SIAM Journal on Applied Dynamical Systems 6, 576–596 (2007).
6. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Constructing a low energy transfer between Jovian moons*, in Celestial Mechanics, Contemporary Mathematics 292, 129–145 (2002), read in the version of August 2000.
