# 7. Moon tours

A spacecraft in orbit about a planet can use flybys of the moons of the planet in the same way as an interplanetary trajectory uses flybys of the planets. This chapter presents the equations for flybys that change the size or the plane of the orbit, for resonant returns to the same moon, for small impulsive manoeuvres that change the hyperbolic excess speed at the next encounter, and for the regime in which a flyby can no longer be separated from the motion about the planet. The equations are implemented in the modules [`tours`](../../src/halo/tours.py), [`tours3b`](../../src/halo/tours3b.py) and [`tours_eph`](../../src/halo/tours_eph.py). Numbers in square brackets refer to the sources at the end of the chapter, and equation numbers after them are those of the cited work.

**Contents**

- [7.1 Model and angles](#71-model-and-angles)
- [7.2 Effect of a single flyby](#72-effect-of-a-single-flyby)
- [7.3 Resonant returns](#73-resonant-returns)
- [7.4 Rotation of the orbital plane](#74-rotation-of-the-orbital-plane)
- [7.5 Non-resonant transfers between the nodes](#75-non-resonant-transfers-between-the-nodes)
- [7.6 V-infinity leveraging](#76-v-infinity-leveraging)
- [7.7 Transfers between moons](#77-transfers-between-moons)
- [7.8 Capture at a planet and at a moon](#78-capture-at-a-planet-and-at-a-moon)
- [7.9 The Tisserand–Poincaré graph](#79-the-tisserandpoincaré-graph)
- [7.10 Energy change in distant encounters](#710-energy-change-in-distant-encounters)
- [7.11 Ballistic capture](#711-ballistic-capture)
- [7.12 Manifold tubes between two moons](#712-manifold-tubes-between-two-moons)
- [7.13 Tours in the ephemeris model](#713-tours-in-the-ephemeris-model)
- [7.14 Functions](#714-functions)
- [Sources](#sources)

## 7.1 Model and angles

In sections 7.1 to 7.8 the moons move on circular orbits in one plane, and the trajectory of the spacecraft consists of conics about the planet. A flyby takes place at the position of the moon and only rotates the velocity $v_\infty$ relative to it, as in [section 6.4](06-interplanetary.md#64-gravity-assists). Let $\mu$ and $\mu_M$ be the gravitational parameters of the planet and of the moon in km³/s², let $a_M$ be the radius of the orbit of the moon, $v_M = \sqrt{\mu/a_M}$ its speed and $P_M$ its period.

At the flyby, let $\hat r$ be the unit vector from the planet to the moon, $\hat t$ the unit vector along the motion of the moon, and $\hat n = \hat r \times \hat t$. The pump angle $\alpha$ is the angle between $v_\infty$ and the velocity of the moon, and the crank angle $\kappa$ describes the rotation of $v_\infty$ about that velocity ([1], section II and figure 2, where the crank angle is $\pi - \kappa$). With $V = \lvert v_\infty \rvert$, these definitions give

```math
v_\infty = V \left[ \cos\alpha\, \hat t + \sin\alpha \left( \cos\kappa\, \hat r + \sin\kappa\, \hat n \right) \right].
\qquad\text{(7.1)}
```

Adding the velocity $v_M \hat t$ of the moon to (7.1) yields the components of the velocity with respect to the planet,

```math
v_t = v_M + V\cos\alpha, \qquad v_r = V\sin\alpha\cos\kappa, \qquad v_n = V\sin\alpha\sin\kappa ,
\qquad\text{(7.2)}
```

and the semi-major axis $a$, the eccentricity $e$ and the inclination $i$ to the orbital plane of the moon follow from the energy $ℰ$ and the angular momentum $h$ per unit mass ([7], equations 4.3.10 to 4.3.13, for $ℰ$, $a$, $h$ and $e$; the inclination is the angle between $r \times v$ and $\hat n$):

```math
\begin{aligned}
ℰ &= \tfrac12 (v_M^2 + V^2) + v_M V \cos\alpha - \frac{\mu}{a_M}, & a &= -\frac{\mu}{2ℰ}, \\
h &= a_M \sqrt{v_t^2 + v_n^2}, & e &= \sqrt{1 + \frac{2ℰ h^2}{\mu^2}}, \qquad \tan i = \frac{\lvert v_n \rvert}{v_t} .
\end{aligned}
\qquad\text{(7.3)}
```

The energy depends on $\alpha$ only. A change of the pump angle therefore changes the period, whereas a change of the crank angle alone changes the plane and the eccentricity at constant period. By Theorem 6.4 all of these orbits have the same Tisserand parameter, $𝒯 = 3 - V^2/v_M^2$.

## 7.2 Effect of a single flyby

The turn angle of a flyby is limited by the lowest admissible altitude $h_{\min}$. From (6.16) with the radius $R_M$ of the moon, the largest turn angle is ([4], equation 1; [10], equation 5)

```math
\sin\frac{\delta_{\max}}{2} = \frac{1}{1 + (R_M + h_{\min}) V^2/\mu_M} ,
\qquad\text{(7.4)}
```

and the turn angle $\delta$ that is required to change the direction $(\alpha_0, \kappa_0)$ into $(\alpha_1, \kappa_1)$ is the angle between two unit vectors of the form (7.1). Their scalar product is

```math
\cos\delta = \cos\alpha_0\cos\alpha_1 + \sin\alpha_0\sin\alpha_1\cos(\kappa_1 - \kappa_0) ,
\qquad\text{(7.5)}
```

and the periapsis distance that corresponds to this turn angle is ([8], equation 9.10)

```math
r_p = \frac{\mu_M}{V^2} \left( \frac{1}{\sin(\delta/2)} - 1 \right).
\qquad\text{(7.6)}
```

## 7.3 Resonant returns

If the spacecraft completes $m$ revolutions while the moon completes $n$, both return to the position of the flyby, and the next encounter has the same value of $V$. The period $P = (n/m) P_M$ determines the semi-major axis $a = [\mu (P/2\pi)^2]^{1/3}$, and the energy equation (7.3) then determines the pump angle ([10], equations 6 and 8; [11], equations 3, 13 and 17):

```math
\cos\alpha = \frac{v^2 - v_M^2 - V^2}{2 v_M V}, \qquad v^2 = \mu\left( \frac{2}{a_M} - \frac1a \right) .
\qquad\text{(7.7)}
```

Here $v$ is the speed with respect to the planet at the distance $a_M$. The resonance is attainable if the value of $\cos\alpha$ is between $-1$ and 1 ([11], equation 14).

The function `tours.pump_sequence` determines the sequence of resonant returns with the shortest total duration between two given periods. The crank angle is kept constant, so that one flyby changes $\alpha$ by at most $\delta_{\max}$. The attainable resonances are the nodes of a graph. Two nodes are connected if their pump angles differ by at most $\delta_{\max}$, and the length of a connection is the duration $n P_M$ of the return, to which the argument `time_per_flyby` is added. The shortest path in this graph is computed by the algorithm of Dijkstra ([12], problem 2).

## 7.4 Rotation of the orbital plane

The plane of the orbit is rotated at constant period by a change of the crank angle at constant $\alpha$. Setting $\alpha_0 = \alpha_1 = \alpha$ and $\delta = \delta_{\max}$ in (7.5) gives the largest change of the crank angle in one flyby,

```math
\cos\Delta\kappa_{\max} = \frac{\cos\delta_{\max} - \cos^2\alpha}{\sin^2\alpha} ,
\qquad\text{(7.8)}
```

and every change is possible if the right side is smaller than $-1$. For $v_M + V\cos\alpha > 0$, the inclination at a given pump angle is largest at $\kappa = \pm\pi/2$, where (7.2) and (7.3) give $\tan i = V\sin\alpha/(v_M + V\cos\alpha)$ ([7], equation 4.3.60). The function `tours.crank_sequence` divides a rotation into equal steps that do not exceed (7.8).

**Theorem 7.1.** *Let the flybys take place at the distance $`a_M`$ from the planet with the hyperbolic excess speed $`V < v_M`$. The largest inclination to the orbital plane of the moon that can be reached is $`\arcsin(V/v_M)`$.* See [7], equation 4.3.61 and figure 4.3.39.

*Proof.* The velocity with respect to the planet is the sum of $v_M \hat t$ and a vector of magnitude $V$. Its end point therefore lies on a sphere of radius $V$ about the end point of $v_M \hat t$. The angle $\zeta$ between $\hat t$ and a line from the origin to a point of the sphere is largest for a tangent, for which $\sin\zeta = V/v_M$. By (7.3), $\cos i = v_t/\sqrt{v_t^2 + v_n^2} \ge v_t/\lvert v \rvert = \cos\zeta$. Hence $i \le \zeta$, with equality for $v_r = 0$. Since one of the tangents has $v_r = 0$, the bound is attained. ∎

## 7.5 Non-resonant transfers between the nodes

An inclined orbit can also intersect the orbit of the moon at both of its nodes, which permits transfers between encounters at opposite positions of the moon ([1], section II, where they are called nodd−π transfers; [11]). Both nodes are at the distance $a_M$ from the planet and in opposite directions. The equation of the conic, $r = p/(1 + e\cos\nu)$, therefore gives $p = a_M$ for the semi-latus rectum and $\nu = \pm 90°$ for the true anomalies. At the nodes ([11], equations 18 and 19 with both distances equal to $a_M$)

```math
v_\perp = \frac{\sqrt{\mu p}}{a_M} = v_M, \qquad v_r = \pm e\, v_M, \qquad
V^2 = v_M^2 \left[ e^2 + 2(1 - \cos i) \right],
\qquad\text{(7.9)}
```

where $v_\perp$ is the component perpendicular to $\hat r$, which is inclined by $i$ to $\hat t$. The third relation follows from the first two and from $V^2 = \lvert v - v_M \hat t \rvert^2$.

Between the two encounters the moon completes $k + \frac12$ revolutions, and the spacecraft completes $j$ revolutions and the arc between the nodes. At $\nu = 90°$ the eccentric anomaly satisfies $\cos E = e$, and Kepler's equation gives the condition for equal durations ([11], equations 10 and 11):

```math
(1 - e^2)^{-3/2} \left( j + \tfrac12 \pm \tfrac12 \mp \frac{M_1}{\pi} \right) = k + \tfrac12, \qquad M_1 = \arccos e - e\sqrt{1 - e^2} ,
\qquad\text{(7.10)}
```

where the upper signs apply to an arc through the apoapsis, and the lower signs to an arc through the periapsis. This equation determines $e$, and (7.9) then determines $i$ for a given $V$. The solutions are listed by `tours.pi_transfers`.

## 7.6 V-infinity leveraging

An impulsive manoeuvre at the apsis opposite to the encounter can change the hyperbolic excess speed at the next encounter by more than its own magnitude. The technique is called $v_\infty$ leveraging ([2], p. 464).

**Theorem 7.2.** *Let the orbit of the spacecraft lie in the orbital plane of the moon and have the same sense of motion. Let $`dv`$ be a small impulsive change of the speed along the velocity at an apsis at the distance $`r_b`$ from the planet, where the speed is $`v_b`$. Then, to first order,*

```math
\frac{dV}{dv} = \frac{v_b - n_M r_b}{V}, \qquad n_M = \frac{v_M}{a_M} .
\qquad\text{(7.11)}
```

This is equation 6 of [2] with equation 3 of the same work, written with dimensional quantities. It is derived there in (A11) to (A13) for an orbit that is tangent to the orbit of the moon at the first encounter; the following proof does not require the tangency.

*Proof.* By Theorem 6.4, $V^2 = v_M^2(3 - 𝒯)$. For a planar orbit $v_M^2 𝒯 = -2ℰ + 2 n_M h$, because $v_M^2 a_M/a = \mu/a = -2ℰ$ and $2v_M^2\sqrt{a(1 - e^2)/a_M} = 2 h v_M/a_M$. The manoeuvre changes $ℰ$ by $v_b\thinspace dv$ and $h$ by $r_b\thinspace dv$. Hence $2V\thinspace dV = 2 v_b\thinspace dv - 2 n_M r_b\thinspace dv$. ∎

The numerator of (7.11) is the velocity of the spacecraft in the frame that rotates with the moon. For orbits that are tangent to the orbit of the moon, its magnitude increases with the distance of the other apsis from the orbit of the moon. At an apoapsis outside the orbit of the moon the numerator is negative, so that a manoeuvre along the velocity decreases $V$. The manoeuvre is applied at an apsis because the speed in the rotating frame, and with it the change of the Jacobi constant, is greatest there ([2], p. 464).

**Phase condition.** The manoeuvre changes the second part of the orbit, and the first part has to be selected such that the spacecraft encounters the moon again. Let $\nu_1$ and $\nu_2$ be the true anomalies of the two crossings of the orbit of the moon, $\Delta\theta$ the angle that the spacecraft covers in the time $t$ between them, and $n{:}m$ the nearby resonance. The angle covered by the moon in the same time differs from $\Delta\theta$ by complete revolutions, which gives the condition (compare the phase-fixed solutions of [2], p. 466)

```math
n_M\, t(\alpha) = \Delta\theta(\alpha) + 2\pi (n - m) .
\qquad\text{(7.12)}
```

**Implementation.** The function `tours.leveraging` solves this equation for the pump angle at departure, for a manoeuvre of finite magnitude. The function `tours.leveraging_to_vinf` determines the manoeuvre that leads to a prescribed $V$, and `tours.endgame` combines several such legs with the insertion into an orbit about the moon. A sequence of legs is proposed by `tours.endgame_steps`, which selects the largest gain at each step; the sequence is not optimal in general.

## 7.7 Transfers between moons

In the plane of periapsis and apoapsis distance, the orbits with a constant value of $V$ at one moon form a curve. At an intersection of two such curves that belong to different moons, one orbit encounters both moons with the respective values of $V$ ([3], pp. 10–11). The curves and their intersections are computed by `tours.tisserand_graph` and `tours.tisserand_intersections`, as in [section 6.6](06-interplanetary.md#66-tisserands-parameter).

**Theorem 7.3.** *Consider the planar orbits that reach the circular orbits of two moons and have the same sense of motion as the moons. Among them, the ellipse that is tangent to both circles has the smallest $`V`$ at each of the two moons* ([2], p. 470, and [4], p. 480, where the orbit is called the Hohmann transfer and the statement is read from the Tisserand graph).

*Proof.* Let $a_1 < a_2$ be the radii of the two circles and $n_k = \sqrt{\mu/a_k^3}$ the angular velocities of the moons. The orbit crosses both circles, so its apsides satisfy $r_p \le a_1$ and $r_a \ge a_2$. By (7.11), a small manoeuvre $dv > 0$ along the velocity at an apsis at the distance $r_b$ changes the hyperbolic excess speed $V_k$ at the moon $k$ according to

```math
V_k\, dV_k = (v_b - n_k r_b)\, dv , \qquad k = 1, 2 .
\qquad\text{(7.13)}
```

At the apoapsis the speed is smaller than that of a circular orbit, so that $v_b < \sqrt{\mu/r_a} \le \sqrt{\mu/a_k} \le n_k r_a$. A manoeuvre at this point increases $r_p$ at constant $r_a$, and $V_k$ therefore decreases with increasing $r_p$. At the periapsis $v_b > \sqrt{\mu/r_p} \ge \sqrt{\mu/a_k} \ge n_k r_p$. A manoeuvre at this point increases $r_a$ at constant $r_p$, and a larger one leads to a parabola or a hyperbola. Hence $V_k$ increases with $r_a$ and is larger still for parabolic and hyperbolic orbits. Both $V_1$ and $V_2$ are consequently smallest at $r_p = a_1$ and $r_a = a_2$. ∎

The two values are returned by `tours.hohmann_vinf`. Since a flyby conserves $V$, a tour from the first to the second moon in this model cannot arrive with a smaller hyperbolic excess speed unless $V$ is changed by manoeuvres. The model does not include the third-body perturbations treated in sections 7.9 to 7.12.

## 7.8 Capture at a planet and at a moon

The manoeuvre for the insertion into an orbit about a moon is (6.3) with the gravitational parameter and the periapsis distance at the moon, and it is computed by `tours.insertion_dv`. The function `tours.capture` considers an arrival at the planet with a flyby of a moon before the periapsis passage. The turn angle of the flyby is varied within the limit (7.4), and the value is selected for which the manoeuvre at the resulting periapsis, into an orbit with a prescribed period, is smallest.

## 7.9 The Tisserand–Poincaré graph

For small values of $V$ the duration of an encounter is so long that the gravitational attractions of the planet and of the moon act simultaneously, and the model of section 7.1 is replaced by the circular restricted three-body problem of [chapter 1](01-models.md#15-the-jacobi-constant). In sections 7.9 to 7.11, $\mu$ denotes the mass ratio of the planet and the moon, and the units are those of that chapter. The Jacobi constant $C$ takes the place of $V$. Far from the moon, (1.17) gives ([4], equations A18 and A22 and p. 479; [13], equations 4 and 5)

```math
C \approx 𝒯 = 3 - \frac{V^2}{v_M^2} .
\qquad\text{(7.14)}
```

In this model $𝒯$ can exceed 3, for which no hyperbolic excess speed exists. An encounter with the moon is still possible if $C$ is smaller than its value at L1 for orbits inside the orbit of the moon, or at L2 for orbits outside it ([4], p. 479 and figure 4). The curves of constant $𝒯$ in the plane of periapsis and apoapsis distance are computed by `tours.tisserand_poincare_graph`. Solving the planar form of Tisserand's parameter for the eccentricity, with $a$ in units of $a_M$, gives ([10], equation 7; [4], equation 10)

```math
e^2 = 1 - \frac{(𝒯 - 1/a)^2}{4a} .
\qquad\text{(7.15)}
```

A ballistic trajectory remains on its curve, and an encounter with the moon moves it along the curve. At an intersection of the curves of two moons, a ballistic transfer between them is possible with respect to energy ([4], equations 10 and 11 and figure 6). Such a transfer is thereby not shown to exist.

An impulsive manoeuvre $dv$ along the velocity at an apsis changes the velocity in the rotating frame from $w = v_b - r_b$ to $w + dv$ and leaves the position unchanged. The Jacobi constant (1.14) contains only the square of this velocity, so that it changes by $dC = -2w\thinspace dv - dv^2$. To first order this is the relation that follows from (7.11) and (7.14) in the present units. The function `tours3b.jacobi_change_dv` solves the quadratic equation for the manoeuvre $dv = \pm\sqrt{w^2 - dC} - w$ of smaller magnitude, where the sign is that of $w$.

## 7.10 Energy change in distant encounters

Consider an orbit whose apsis approaches the orbit of the moon but remains at a distance of at least a few Hill radii (1.19). In a planet-centred frame with inertial orientation, the equation of motion is ([8], equations 8.55 and 8.56)

```math
\ddot r = -\frac{(1 - \mu)\, r}{\lvert r \rvert^3} + \mu\, f(r, t), \qquad
f = \frac{r_M - r}{\lvert r_M - r \rvert^3} - r_M , \qquad r_M = (\cos t, \sin t, 0) .
\qquad\text{(7.16)}
```

The last term of $f$ is due to the acceleration of the planet, at which the origin of the frame is fixed. Multiplication of (7.16) by $\dot r$ shows that the energy $K = \frac12\lvert \dot r \rvert^2 - (1 - \mu)/\lvert r \rvert$ satisfies $\dot K = \mu\thinspace \dot r \cdot f$. To first order in $\mu$, its change over one revolution, between two successive passages of the apsis far from the orbit of the moon, is the integral along the unperturbed ellipse,

```math
\Delta K(a, e, \omega) = \mu \oint \dot r \cdot f \, dt , \qquad \Delta a = \frac{2a^2}{1 - \mu}\, \Delta K ,
\qquad\text{(7.17)}
```

where $\omega$ is the angle from the moon to the spacecraft at the apsis near the orbit of the moon. The second equation follows from $K = -(1 - \mu)/2a$. The function `tours3b.kick` evaluates the integral over the eccentric anomaly, and `tours3b.kick_direct` computes the same change by numerical integration of the circular restricted three-body problem.

The approximation is that of Ross and Scheeres [5], who evaluate the energy change by Picard's method of successive approximation along the unperturbed orbit ([5], equation 3.4). Their formulation differs in three respects: the frame is barycentric, the change of the angular momentum is integrated over the true anomaly ([5], equation 3.7), and the change of $K$ is obtained from it through the Jacobi constant ([5], equations 3.8 and 3.11).

**Keplerian map.** Let $a_n$ and $e_n$ be the semi-major axis and the eccentricity before the encounter $n$, and let $\omega_n$ be the angle $\omega$ at this encounter. The next encounter follows after one period of the new orbit, $2\pi\sqrt{a_{n+1}^3/(1 - \mu)}$. During this time the moon advances by the same number of radians, which yields ([5], equation 4.1, with the central mass 1 in place of $1 - \mu$)

```math
\frac{1}{a_{n+1}} = \frac{1}{a_n} - \frac{2\Delta K(a_n, e_n, \omega_n)}{1 - \mu}, \qquad
\omega_{n+1} = \omega_n - 2\pi\sqrt{\frac{a_{n+1}^3}{1 - \mu}} ,
\qquad\text{(7.18)}
```

where the eccentricity $e_n$ follows from (7.15) with a constant $𝒯$. The direct change of the direction of the apsis at an encounter is neglected, as in [5], pp. 7–8. The map is iterated by `tours3b.keplerian_map`. The iteration ends when the orbit comes within 1.5 Hill radii of the orbit of the moon, where (7.17) is no longer a good approximation.

The accuracy was assessed numerically. A test compares the angles of five passages with a numerical integration of the circular restricted three-body problem for $𝒯 = 3.02$ and the four initial states $(a, \omega) = (1.5874, -0.2)$ at Europa, $(1.6, 0.12)$ at Ganymede, and $(1.5, -0.15)$ and $(0.72, 0.15)$ at Callisto. The angles agree within 0.01 rad. For other initial states, differences of 0.035 rad were found.

## 7.11 Ballistic capture

A trajectory is regarded here as ballistically captured if it approaches the moon from outside, completes a prescribed number of revolutions about it without a manoeuvre, and does not escape within the time of the test. Definitions of this type combine the escape in backward time with a number of revolutions in forward time ([14], sections 3.1 to 3.3; [15], section III.A). The function `tours3b.capture_map` applies the test for a given $C$. Its initial states are periapses with respect to the moon, at the distance $\varrho$ and the angle $\vartheta$. The velocity in the rotating frame is perpendicular to the direction from the moon, and its magnitude follows from the Jacobi constant ([4], equation 4),

```math
\lvert v \rvert^2 = 2\Omega(\varrho, \vartheta) - C .
\qquad\text{(7.19)}
```

A velocity perpendicular to this direction also occurs at an apoapsis. The distance has a minimum if its second derivative is positive ([16], p. 227), which for the position $r$ relative to the moon is the condition $\lvert v \rvert^2 + r \cdot \dot v > 0$. Only initial states that satisfy it are used.

Every initial state is integrated numerically backward and forward in time until the trajectory leaves the sphere of `exit_hill` Hill radii, reaches the surface of the moon, or the time limit is reached. The revolutions are counted by the periapsis passages. In [14], escape is instead determined from the Kepler energy with respect to the planet together with the distance (equation 6), and in [15] from the Kepler energy. The result depends on the radius of the sphere, on the time limit and on the prescribed number of revolutions, which therefore have to be stated together with it.

Consider the insertion into an orbit about the moon from such a trajectory at the distance $\varrho$. For motion in the same sense as the orbital motion of the moon, the magnitude of the velocity in the inertial frame is $\lvert v \rvert + \varrho$. The manoeuvre into an orbit with the eccentricity $e$ is then ([4], equations 18, 19 and A13, for a circular orbit; the periapsis speed of an eccentric orbit is given by [9], equation 8.59)

```math
\Delta v = \sqrt{2\Omega - C} + \varrho - \sqrt{\frac{\mu(1 + e)}{\varrho}} .
\qquad\text{(7.20)}
```

The function `tours3b.low_energy_endgame` adds three contributions: a sequence of the manoeuvres of section 7.6, one further manoeuvre at the apsis far from the moon that changes $𝒯$ of the last leg to the value of $C$ of the capture, and the insertion (7.20). The final approach to the moon is not computed, and the result is therefore an estimate.

## 7.12 Manifold tubes between two moons

The unstable manifold of a Lyapunov orbit about L1 or L2 of one moon consists of trajectories that depart from the vicinity of that moon, and the stable manifold of an orbit at the other moon consists of trajectories that approach it ([chapter 4](04-manifolds.md)). The construction of transfers from the manifold tubes of two patched three-body problems is that of Koon, Lo, Marsden and Ross ([6], section 3). In their method, the tubes are intersected on a common Poincaré section, and one manoeuvre is applied at the patch point.

The function `tours3b.tube_transfer` gives an estimate based on Kepler orbits. Far from both moons, the motion is approximated by a Kepler orbit about the planet, and the orbital elements of the trajectories in both tubes are evaluated at the apsides far from the respective moon. The initial positions of the two moons are free, so that the relative orientation of the ellipses is arbitrary. Two ellipses are connected by two tangential manoeuvres at the facing apsides, with half an ellipse between them. If their ranges of $r$ overlap, a connection by one manoeuvre is possible as well. At the distance $r$, the vis-viva equation and the angular momentum give

```math
\Delta v = \sqrt{(v_{t1} - v_{t2})^2 + (v_{r1} - v_{r2})^2}, \qquad v_t = \frac hr, \quad v_r = \sqrt{\mu\left(\frac2r - \frac1a\right) - v_t^2} ,
\qquad\text{(7.21)}
```

where $\mu$ is the gravitational parameter of the planet, and the smallest value over $r$ is used. The function returns the connection with the smaller total $\Delta v$. The epochs at which the moons have the required positions are not determined.

## 7.13 Tours in the ephemeris model

A tour that was obtained with the models of the preceding sections is recomputed by `tours_eph.refine` in an ephemeris model, with the positions of the moons from a satellite ephemeris that is read from SPICE kernels. A flyby is still represented by an instantaneous rotation of $v_\infty$ at the centre of the moon. The unknowns are the state at the middle of each leg and the epoch of every flyby after the first. The conditions require that both ends of each leg coincide with the position of the respective moon and that the hyperbolic excess speed is equal before and after each intermediate flyby, since a flyby changes only the direction of $v_\infty$ ([1], section II):

```math
\begin{aligned}
r_i(t_i) - r_{M,i}(t_i) &= 0, \qquad r_i(t_{i+1}) - r_{M,i+1}(t_{i+1}) = 0, \\
\lvert v_{i-1}(t_i) - v_{M,i}(t_i) \rvert &- \lvert v_i(t_i) - v_{M,i}(t_i) \rvert = 0 ,
\end{aligned}
\qquad\text{(7.22)}
```

for the leg $i$ from the flyby $i$ to the flyby $i + 1$, where the subscript $M$ denotes the moon of the respective flyby.

The state at the middle of the leg is used because the map from the velocity at a flyby to the position after complete revolutions is singular. The period of a Kepler orbit depends on the energy only, so that all velocities of the same magnitude lead back to the initial position.

The conditions do not determine the solution uniquely. The sum of the squares of their residuals, expressed in units of $a_M$, $v_M$ and $P_M/2\pi$, is therefore minimised together with the squared distance from the initial approximation, multiplied by `pull`$^2$ $= 10^{-6}$. This term selects a solution near the initial approximation. As a consequence, the conditions are satisfied only up to a residual, which is part of the result. In the example of the tests, a sequence of returns to Ganymede with $V = 6$ km/s from a period of 200 days to one of 14.4 days, the largest component of the position defect is 9.7 km with `model="kepler"` and 6.6 km with `model="perturbed"`.

With `model="kepler"`, the legs are Kepler orbits about the planet. With `model="perturbed"`, the oblateness of the planet (section 1.12) and the third-body perturbations of the Sun and of all moons that are not encountered on the leg are added. The altitude of each flyby follows from (7.6) and is reported, but it is not a condition.

The function `tours.flybys_from_spk` analyses an existing trajectory. It reads the trajectory of a spacecraft from SPICE kernels, determines the close approaches to the moons, and returns $V$, the turn angle, the pump and crank angles and the period before and after each flyby.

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

# Theorem 7.2 against the solution of (7.12) for a small manoeuvre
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

1. S. Campagnola, B. B. Buffington, T. Lam, A. E. Petropoulos and E. Pellegrini, *Tour design techniques for the Europa Clipper mission*, Journal of Guidance, Control, and Dynamics 42, 2615–2626 (2019).
2. S. Campagnola and R. P. Russell, *Endgame problem part 1: V-infinity-leveraging technique and the leveraging graph*, Journal of Guidance, Control, and Dynamics 33, 463–475 (2010).
3. N. J. Strange and J. M. Longuski, *Graphical method for gravity-assist trajectory design*, Journal of Spacecraft and Rockets 39, 9–16 (2002).
4. S. Campagnola and R. P. Russell, *Endgame problem part 2: multibody technique and the Tisserand–Poincaré graph*, Journal of Guidance, Control, and Dynamics 33, 476–486 (2010).
5. S. D. Ross and D. J. Scheeres, *Multiple gravity assists, capture, and escape in the restricted three-body problem*, SIAM Journal on Applied Dynamical Systems 6, 576–596 (2007).
6. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Constructing a low energy transfer between Jovian moons*, in Celestial Mechanics, Contemporary Mathematics 292, 129–145 (2002), read in the version of August 2000.
7. S. Kemble, *Interplanetary Mission Analysis and Design*, Springer–Praxis (2006), section 4.3.
8. R. H. Battin, *An Introduction to the Mathematics and Methods of Astrodynamics*, revised ed., AIAA Education Series (1999), chapters 8 and 9.
9. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014), chapter 8.
10. J. C. García Mateas, R. Lozano Ortega and J. P. Sánchez Cuartielles, *Analysis of ballistic escape opportunities via multiple lunar swingbys for fast and flexible missions*, 73rd International Astronautical Congress, Paris, IAC-22-C1.9.8 (2022).
11. R. P. Russell and C. A. Ocampo, *A geometric analysis of half and full-revolution return trajectories via planetary flybys*, paper AAS 03-508, AAS/AIAA Astrodynamics Specialists Meeting, Big Sky, Montana (2003).
12. E. W. Dijkstra, *A note on two problems in connexion with graphs*, Numerische Mathematik 1, 269–271 (1959).
13. S. Campagnola, A. Boutonnet, J. Schoenmaekers, D. J. Grebow, A. E. Petropoulos and R. P. Russell, *Tisserand-leveraging transfers*, Journal of Guidance, Control, and Dynamics 37, 1202–1210 (2014).
14. Z.-F. Luo and F. Topputo, *Analysis of ballistic capture in Sun–planet models*, Advances in Space Research 56, 1030–1041 (2015).
15. N. Hyeraci and F. Topputo, *Method to design ballistic capture in the elliptic restricted three-body problem*, Journal of Guidance, Control, and Dynamics 33, 1814–1823 (2010).
16. B. F. Villac and D. J. Scheeres, *Escaping trajectories in the Hill three-body problem and applications*, Journal of Guidance, Control, and Dynamics 26, 224–232 (2003).
