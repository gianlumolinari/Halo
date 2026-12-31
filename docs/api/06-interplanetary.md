# 6. Flights between the planets

This chapter derives the equations for flights that lead from planet to planet: the orbit between two points in a given time, the flyby of a planet, the quantity a flyby cannot change, and the cost of a route with several flybys. The modules are [`mga`](../../src/halo/mga.py), [`flyby_steps`](../../src/halo/flyby_steps.py), [`star`](../../src/halo/star.py) and [`optimise`](../../src/halo/optimise.py). Orbits of the Sun's gravity alone are in [section 2.4](02-propagation.md#24-two-bodies-in-closed-form). The numbers in square brackets refer to the sources at the end.

**Contents**

- [6.1 Patched conics](#61-patched-conics)
- [6.2 Lambert's problem](#62-lamberts-problem)
- [6.3 Launch dates and flight times](#63-launch-dates-and-flight-times)
- [6.4 The flyby of a planet](#64-the-flyby-of-a-planet)
- [6.5 The B-plane](#65-the-b-plane)
- [6.6 Tisserand's parameter](#66-tisserands-parameter)
- [6.7 The cost of a route](#67-the-cost-of-a-route)
- [6.8 The search for the best dates](#68-the-search-for-the-best-dates)
- [6.9 The search for the sequence](#69-the-search-for-the-sequence)
- [6.10 Functions](#610-functions)
- [Sources](#sources)

| Symbol | Meaning |
| --- | --- |
| $\mu$ | gravitational parameter of the body in question; in this chapter not the mass ratio of chapter 1 |
| $V$, $V_P$ | velocity of the spacecraft and of the planet with respect to the Sun |
| $v_\infty$ | velocity of the spacecraft with respect to the planet, far from it: $V - V_P$ |
| $r_p$ | distance of the closest point from the centre of the planet |

## 6.1 Patched conics

Far from every planet only the gravity of the Sun is counted, and near a planet only that of the planet. The size of the region near the planet and the time spent there are neglected on the scale of the orbit about the Sun. A flight then consists of conics about the Sun, joined at the planets, where the velocity changes at once.

Near the planet the energy is conserved. Its value far away is $\frac12 v_\infty^2$, so at the distance $r$

```math
v^2 = v_\infty^2 + \frac{2\mu}{r} .
\qquad\text{(6.1)}
```

The number $C_3 = v_\infty^2$ states the energy at a departure. From a circular orbit of radius $r_0$, where the speed is $\sqrt{\mu/r_0}$, a burn along the velocity to a given $v_\infty$ costs

```math
\Delta v = \sqrt{v_\infty^2 + \frac{2\mu}{r_0}} - \sqrt{\frac{\mu}{r_0}} ,
\qquad\text{(6.2)}
```

and a burn at the closest point $r_p$ of an arrival into an orbit with the eccentricity $e$, whose speed there is $\sqrt{\mu(1 + e)/r_p}$, costs

```math
\Delta v = \sqrt{v_\infty^2 + \frac{2\mu}{r_p}} - \sqrt{\frac{\mu(1 + e)}{r_p}} .
\qquad\text{(6.3)}
```

([1], equations 8.42 and 8.60.)

## 6.2 Lambert's problem

Given are two positions $r_1$, $r_2$ and the time $\Delta t$ between them. Wanted are the orbits about the centre that connect them. Let $c = \lvert r_2 - r_1 \rvert$ be the chord, $\theta$ the angle from $r_1$ to $r_2$ in the direction of flight, and

```math
s = \frac{\lvert r_1 \rvert + \lvert r_2 \rvert + c}{2}, \qquad
\lambda = \frac{\sqrt{\lvert r_1 \rvert \lvert r_2 \rvert}}{s} \cos\frac{\theta}{2}, \qquad
T = \sqrt{\frac{2\mu}{s^3}}\, \Delta t .
\qquad\text{(6.4)}
```

By the cosine rule, $c^2 = (\lvert r_1 \rvert + \lvert r_2 \rvert)^2 - 4 \lvert r_1 \rvert\lvert r_2 \rvert \cos^2(\theta/2)$, so $\lambda^2 = (s - c)/s$, and $\lambda$ is negative for $\theta > \pi$.

**Theorem 6.1 (Lambert).** *The time between the two points on an orbit with the semi-major axis $`a`$ depends on $`a`$, on $`\lvert r_1 \rvert + \lvert r_2 \rvert`$ and on $`c`$ only.*

*Proof* for ellipses. Let $E_1$, $E_2$ be the eccentric anomalies, without the whole turns, $E_m$ their mean, $2\psi = E_2 - E_1$, and define $\varphi$ by $\cos\varphi = e \cos E_m$. From $\lvert r \rvert = a(1 - e\cos E)$,

```math
\lvert r_1 \rvert + \lvert r_2 \rvert = 2a \left( 1 - \cos\varphi \cos\psi \right).
\qquad\text{(6.5)}
```

In the axes of the ellipse a point is $(a(\cos E - e),\thinspace b \sin E)$ with $b^2 = a^2(1 - e^2)$. The difference of the two points is $2\sin\psi\thinspace (-a \sin E_m,\thinspace b\cos E_m)$, and

```math
c^2 = 4a^2 \sin^2\psi \left( \sin^2 E_m + (1 - e^2)\cos^2 E_m \right) = 4a^2 \sin^2\psi \sin^2\varphi .
\qquad\text{(6.6)}
```

Kepler's equation at both points, with $M$ whole turns between them, gives

```math
\sqrt\mu\, \Delta t = 2a^{3/2} \left( \psi - \cos\varphi \sin\psi + M\pi \right).
\qquad\text{(6.7)}
```

By (6.5) and (6.6) $\varphi$ and $\psi$ are functions of $a$, $\lvert r_1 \rvert + \lvert r_2 \rvert$ and $c$. ∎ ([2], equations 5 to 7. For hyperbolas the same steps hold with hyperbolic functions.)

**One unknown.** Put $\alpha = \varphi + \psi$ and $\beta = \varphi - \psi$. Then (6.5) and (6.6) become

```math
s = 2a \sin^2\frac\alpha2, \qquad s - c = 2a \sin^2\frac\beta2, \qquad \sin\frac\beta2 = \lambda \sin\frac\alpha2 .
\qquad\text{(6.8)}
```

The unknown is $x = \cos(\alpha/2)$, and $y = \cos(\beta/2) = \sqrt{1 - \lambda^2(1 - x^2)}$. The first equation of (6.8) gives $a = s/(2(1 - x^2))$. With the addition theorems

```math
\cos\psi = xy + \lambda(1 - x^2), \qquad
\cos\varphi \sin\psi = \tfrac12 (\sin\alpha - \sin\beta) = \sqrt{1 - x^2}\, (x - \lambda y) ,
\qquad\text{(6.9)}
```

and inserting both into (6.7) leaves one equation for $x$:

```math
T(x) = \frac{1}{1 - x^2} \left( \frac{\psi + M\pi}{\sqrt{\lvert 1 - x^2 \rvert}} - x + \lambda y \right).
\qquad\text{(6.10)}
```

For $-1 < x < 1$ the orbit is an ellipse, for $x = 1$ a parabola and for $x > 1$ a hyperbola, where $M = 0$ and $\cosh\psi = xy - \lambda(x^2 - 1)$. ([2], equations 13 to 18.)

**Number of solutions.** At $x = 0$ and $x = 1$

```math
T(0) = \arccos\lambda + \lambda\sqrt{1 - \lambda^2} + M\pi, \qquad T(1) = \tfrac23 (1 - \lambda^3) \quad (M = 0) .
\qquad\text{(6.11)}
```

Without whole turns $T(x)$ falls from infinity to zero, and there is one solution. For $M \ge 1$ it is infinite at both ends of $-1 < x < 1$ and has one minimum $T_{\min}(M)$: there are two solutions if $T > T_{\min}(M)$ and none if $T < T_{\min}(M)$. In total there are $2M_{\max} + 1$ orbits in each direction of flight. ([2], equations 19 and 21, and figure 2.)

**Solution.** Halo follows Izzo [2]. The derivatives of $T$ follow from one another,

```math
\begin{aligned}
(1 - x^2)\, T' &= 3Tx - 2 + 2\lambda^3 \frac xy, \\
(1 - x^2)\, T'' &= 3T + 5xT' + 2(1 - \lambda^2) \frac{\lambda^3}{y^3}, \\
(1 - x^2)\, T''' &= 7xT'' + 8T' - 6(1 - \lambda^2)\lambda^5 \frac{x}{y^5} ,
\end{aligned}
\qquad\text{(6.12)}
```

and with $g = T(x) - T$ the iteration is that of Householder,

```math
x_{n+1} = x_n - g\, \frac{g'^2 - g g''/2}{g'\,(g'^2 - g g'') + g''' g^2/6} .
\qquad\text{(6.13)}
```

The first guess is taken from the behaviour of $T(x)$ at the ends of its range, and near $x = 1$, where numerator and denominator of (6.10) vanish together, $T$ is computed from a series ([2], equations 20, 22 and section 4).

**Theorem 6.2 (velocities).** *Let $`\gamma = \sqrt{\mu s/2}`$, $`\rho = (\lvert r_1 \rvert - \lvert r_2 \rvert)/c`$ and $`\sigma = \sqrt{1 - \rho^2}`$. The radial and the transverse velocities at the two points are*

```math
\begin{aligned}
v_{r1} &= \frac{\gamma}{\lvert r_1 \rvert} \left[ (\lambda y - x) - \rho(\lambda y + x) \right], &
v_{t1} &= \frac{\gamma\sigma}{\lvert r_1 \rvert} (y + \lambda x), \\
v_{r2} &= -\frac{\gamma}{\lvert r_2 \rvert} \left[ (\lambda y - x) + \rho(\lambda y + x) \right], &
v_{t2} &= \frac{\gamma\sigma}{\lvert r_2 \rvert} (y + \lambda x) .
\end{aligned}
\qquad\text{(6.14)}
```

*Proof* for ellipses. *Radial.* On an ellipse $\lvert r \rvert v_r = \sqrt{\mu a}\thinspace e \sin E$. With $k = e \sin E_m$, $e \sin E_1 = k\cos\psi - \cos\varphi\sin\psi$ and $e\sin E_2 = k\cos\psi + \cos\varphi\sin\psi$. Because $\lvert r_1 \rvert - \lvert r_2 \rvert = ae(\cos E_2 - \cos E_1) = -2ak\sin\psi$ and $c = 2a \sin\psi\sin\varphi$, $k = -\rho \sin\varphi$. Insert $\sin\varphi\cos\psi = \frac12(\sin\alpha + \sin\beta) = \sqrt{1 - x^2}\thinspace (x + \lambda y)$, the second equation of (6.9), and $\sqrt{a(1 - x^2)} = \sqrt{s/2}$.

*Transverse.* Twice the area of the triangle of the centre and the two points is

```math
\lvert r_1 \rvert \lvert r_2 \rvert \sin\theta = 2ab \sin\psi \left( \cos\psi - \cos\varphi \right) = 4ab\,\lambda(1 - x^2)\sin\psi .
\qquad\text{(6.15)}
```

On the other hand $c\sigma = \sqrt{c^2 - (\lvert r_1 \rvert - \lvert r_2 \rvert)^2} = 2\sqrt{\lvert r_1 \rvert\lvert r_2 \rvert}\sin(\theta/2)$, so the left side is $s\lambda c\sigma$ by (6.4). The angular momentum is $h = \lvert r \rvert v_t = b\sqrt{\mu/a}$. Solving (6.15) for $b$ and using $c = 2a\sin\psi\sin\varphi$, $\sin\varphi = \sqrt{1 - x^2}\thinspace (y + \lambda x)$ and $a = s/(2(1 - x^2))$ gives $h = \gamma\sigma(y + \lambda x)$. ∎ (Algorithm 1 of [2], after Gooding.)

`propagate.lambert(r1, r2, tof, mu, maxrev=0, cw=False)` returns the velocities of all solutions. For $\theta = \pi$ the plane of the orbit is not determined. In this case, and for $\theta = 0$, the function raises a `ValueError`.

## 6.3 Launch dates and flight times

`mga.porkchop(dep, arr, dates, tof_days)` solves Lambert's problem for every pair of a launch date and a flight time. The velocities relative to the planets are $V(t_1) - V_{P1}(t_1)$ and $V(t_2) - V_{P2}(t_2)$. Of the $2M + 1$ solutions the one with the smallest $w_1 v_{\infty,1} + w_2 v_{\infty,2}$ is kept. The result `dv_total` is the sum of the two speeds. If a radius `r_park` for the orbit of departure is given, (6.2) replaces the first speed in this sum, with the gravitational parameter `mu_dep`, by default that of the Earth. The choice among the solutions does not change.

## 6.4 The flyby of a planet

With respect to the planet the path is a hyperbola. From the energy, $\frac12 v_\infty^2 = -\mu/2a$, and from $r_p = a(1 - e)$,

```math
a = -\frac{\mu}{v_\infty^2}, \qquad e = 1 + \frac{r_p v_\infty^2}{\mu} .
\qquad\text{(6.16)}
```

The conic $r = a(1 - e^2)/(1 + e\cos\nu)$ goes to infinity at $\cos\nu_\infty = -1/e$. The velocity turns by $\delta = 2\nu_\infty - \pi$ between the two asymptotes, so

```math
\sin\frac\delta2 = \frac1e .
\qquad\text{(6.17)}
```

The speed far away is the same before and after. ([1], equations 8.53 and 8.54.) The distance $b$ between the incoming asymptote and the centre follows from the angular momentum, $b v_\infty = r_p v_p$, with $v_p$ from (6.1):

```math
b^2 = r_p^2 + \frac{2\mu r_p}{v_\infty^2}, \qquad
r_p = \sqrt{\left(\frac{\mu}{v_\infty^2}\right)^2 + b^2} - \frac{\mu}{v_\infty^2} .
\qquad\text{(6.18)}
```

([1], equation 8.57 for the first.) The velocity with respect to the Sun changes from $V_P + v_\infty^-$ to $V_P + v_\infty^+$, by

```math
\lvert \Delta V \rvert = 2 v_\infty \sin\frac\delta2 = \frac{2v_\infty}{1 + r_p v_\infty^2/\mu} .
\qquad\text{(6.19)}
```

**Theorem 6.3.** *For a given $`r_p`$, (6.19) is largest at $`v_\infty = \sqrt{\mu/r_p}`$, the speed of a circular orbit at $`r_p`$, and its value there is the same number. The turn is then $`60°`$.*

*Proof.* The derivative of $2v/(1 + r_p v^2/\mu)$ vanishes for $r_p v^2/\mu = 1$, where $e = 2$ and $\sin(\delta/2) = \frac12$. ∎

The energy with respect to the Sun changes by

```math
\Delta ℰ = \tfrac12 \lvert V_P + v_\infty^+ \rvert^2 - \tfrac12 \lvert V_P + v_\infty^- \rvert^2 = V_P \cdot \left( v_\infty^+ - v_\infty^- \right) .
\qquad\text{(6.20)}
```

## 6.5 The B-plane

The B-plane contains the centre of the planet and is perpendicular to the incoming asymptote. Halo uses the axes

```math
S = \frac{v_\infty^-}{v_\infty}, \qquad T = \frac{S \times k}{\lvert S \times k \rvert}, \qquad R = S \times T ,
\qquad\text{(6.21)}
```

where $k$ is the pole of the ecliptic. The vector $B$ leads from the centre to the point where the asymptote crosses the plane. Its length is $b$ and its angle is $\vartheta$, measured from $T$ towards $R$. The concept is due to Kizner [3].

The gravity of the planet pulls the path towards the centre, that is against $B$, in the plane of $S$ and $B$. A turn by $\delta$ gives

```math
v_\infty^+ = v_\infty \left( \cos\delta\, S - \sin\delta\, \hat B \right), \qquad \hat B = \cos\vartheta\, T + \sin\vartheta\, R ,
\qquad\text{(6.22)}
```

and with (6.20)

```math
\Delta ℰ = v_\infty \left[ (\cos\delta - 1)\, S \cdot V_P - \sin\delta\, \hat B \cdot V_P \right] .
\qquad\text{(6.23)}
```

At a given height the largest gain is reached when $\hat B$ points against the part of $V_P$ that lies in the B-plane. This is a passage behind the planet, seen in the direction of its motion. An error of the aim $db$ changes the closest distance by $dr_p = b\thinspace db/(r_p + \mu/v_\infty^2)$, the derivative of (6.18). `flyby_steps.build` returns all of these quantities for one flyby, and `mga.bplane(vinf_in, vinf_out, mu)` finds $B$ from the two velocities.

## 6.6 Tisserand's parameter

**Theorem 6.4.** *Let the planet move on a circle of radius $`a_P`$ with the speed $`v_P = \sqrt{\mu/a_P}`$. A spacecraft on the orbit $`(a, e, i)`$, with $`i`$ measured from the orbit of the planet, meets it with*

```math
v_\infty^2 = v_P^2 \left( 3 - 𝒯 \right), \qquad
𝒯 = \frac{a_P}{a} + 2\sqrt{\frac{a}{a_P}(1 - e^2)}\, \cos i .
\qquad\text{(6.24)}
```

*Proof.* $v_\infty^2 = V^2 + v_P^2 - 2\thinspace V \cdot V_P$. At the distance $a_P$, $V^2 = \mu(2/a_P - 1/a)$. $V \cdot V_P$ is $v_P$ times the component of $V$ along the motion of the planet, which is $h\cos i/a_P$ with $h = \sqrt{\mu a(1 - e^2)}$. Collect the terms with the factor $\mu/a_P = v_P^2$. ∎ ([4], equation 1, for the parameter.)

A flyby keeps $v_\infty$ and so it keeps $𝒯$. All orbits that can be reached by flybys of one planet with one $v_\infty$ form a curve in the plane of the closest and the farthest distance from the Sun. Let the pump angle $\alpha$ be the angle between $v_\infty$ and $V_P$. In the plane of the planet

```math
V_t = v_P + v_\infty \cos\alpha, \qquad V_r = v_\infty \sin\alpha, \qquad
a = \left( \frac{2}{a_P} - \frac{V^2}{\mu} \right)^{-1}, \qquad e^2 = 1 - \frac{a_P^2 V_t^2}{\mu a} .
\qquad\text{(6.25)}
```

`mga.tisserand_curves(planets, levels)` computes the curves. Where a curve of one planet crosses a curve of another one, one orbit has the given $v_\infty$ at both, so a flight between the two planets exists as far as the energy is concerned. Whether the planets are at the right places is a separate question. ([4]; [`tisserand_intersections`](../../src/halo/mga.py) finds the crossings.)

**Resonant returns.** If after the flyby the spacecraft makes $m$ revolutions while the planet makes $n$, the two meet again at the same place. Its semi-major axis is $a = a_P (n/m)^{2/3}$, which fixes the speed, and the cosine rule fixes the pump angle:

```math
\cos\alpha = \frac{V^2 - v_P^2 - v_\infty^2}{2 v_P v_\infty}, \qquad V^2 = \mu \left( \frac{2}{a_P} - \frac1a \right).
\qquad\text{(6.26)}
```

The rotation of $v_\infty$ about $V_P$, the crank angle, stays free. `mga.resonant_vinf_out(vinf_in, v_planet, mu_sun, ratio, crank)` gives the velocity after the flyby.

## 6.7 The cost of a route

`mga.MGAProblem(sequence, t0=…, tof=…)` computes the sum of all burns of a route from its dates.

**With burns at the planets** (`encoding="mga"`). The unknowns are the launch date and the duration of each leg. Every leg is an orbit of Lambert's problem. At a planet the incoming and the outgoing velocities $v^-$ and $v^+$, relative to it, differ in general in their size and by an angle $\alpha$ that the flyby must provide. Two estimates of the burn are available.

*A burn at the closest point* (`flyby_model="periapsis"`). Two half hyperbolas with the same $r_p$ are joined there. Each turns the velocity by half of its $\delta$, so $r_p$ follows from

```math
\arcsin\frac{1}{1 + r_p \lvert v^- \rvert^2/\mu} + \arcsin\frac{1}{1 + r_p \lvert v^+ \rvert^2/\mu} = \alpha ,
\qquad\text{(6.27)}
```

which has one solution because the left side falls from $\pi$ to 0. With (6.1),

```math
\Delta v = \left\lvert \sqrt{\lvert v^+ \rvert^2 + \frac{2\mu}{r_p}} - \sqrt{\lvert v^- \rvert^2 + \frac{2\mu}{r_p}} \right\rvert .
\qquad\text{(6.28)}
```

([5], equation 4 and the equation after it.) If this $r_p$ is below the lowest one allowed, the second estimate is used.

*The largest turn* (`flyby_model="max-turn"`). The planet turns $v^-$ by $\alpha$, but at most by $\delta_{\max}$, the turn at the lowest $r_p$. The rest is a burn far from the planet. By the cosine rule

```math
\Delta v =
\begin{cases}
\bigl\lvert \lvert v^+ \rvert - \lvert v^- \rvert \bigr\rvert & \alpha \le \delta_{\max}, \\
\sqrt{\lvert v^- \rvert^2 + \lvert v^+ \rvert^2 - 2\lvert v^- \rvert\lvert v^+ \rvert\cos(\alpha - \delta_{\max})} & \alpha > \delta_{\max} .
\end{cases}
\qquad\text{(6.29)}
```

**With burns between the planets** (`encoding="mga-1dsm"`). The flybys are without a burn, and every leg has one burn at the fraction $\eta$ of its duration. The unknowns are

| Variables | Meaning |
| --- | --- |
| $t_0$, $u$, $w$, $v_\infty$, $\eta_1$, $T_1$ | launch date; direction and size of the velocity at launch; burn and duration of the first leg |
| $\beta_k$, $r_{p,k}/R_k$, $\eta_k$, $T_k$ | for every flyby: the angle of its plane, the closest distance in radii of the planet; burn and duration of the leg after it |

The direction at launch is $(\cos\phi\cos\vartheta, \cos\phi\sin\vartheta, \sin\phi)$ with $\vartheta = 2\pi u$ and $\sin\phi = 1 - 2w$. As the area of a zone of the unit sphere is proportional to its height, equal parts of $0 \le u, w \le 1$ belong to equal parts of the sphere. A leg follows the orbit from the planet to the burn (section 2.4) and then the orbit of Lambert's problem to the next planet; the burn is the difference of the two velocities there. After a flyby

```math
v^+ = \lvert v^- \rvert \left( \cos\delta\, i + \cos\beta\sin\delta\, j + \sin\beta\sin\delta\, k \right), \qquad
i = \frac{v^-}{\lvert v^- \rvert}, \quad j = \frac{i \times V_P}{\lvert i \times V_P \rvert}, \quad k = i \times j .
\qquad\text{(6.30)}
```

The cost is the sum of the burns and of the arrival, which is (6.3) for `arrival="orbit"` and $v_\infty$ for `arrival="rendezvous"`; `add_vinf_arr=False` leaves it out. The launch velocity is added with `add_vinf_dep=True`. In the encoding `"mga"` the launch velocity above `vinf_free` and the arrival are always part of the cost.

## 6.8 The search for the best dates

The cost has many local minima. `optimise.search(fun, lb, ub)` uses the following three steps, all of which evaluate many points in one call. `optimise.optimise(problem)` is simpler: one evolutionary method, by default the differential evolution `jde`, followed by one local search with SciPy.

**Differential evolution** [6]. From a population $x_1, \dots, x_n$ each member gets a rival. With three others $a$, $b$, $c$, chosen at random,

```math
u_i = \begin{cases} x_{a,i} + F (x_{b,i} - x_{c,i}) & \text{with the probability } C_R, \\ x_i & \text{otherwise,} \end{cases}
\qquad\text{(6.31)}
```

for each variable $i$, where at least one variable is changed. The rival replaces the member if its cost is not higher. In `optimise.jde`, after Brest et al. [7], every member has its own $F$ and $C_R$. Before each trial each of them is drawn again with the probability 0.1, $F$ from $(0.1, 1)$ and $C_R$ from $(0, 1)$, and the new values stay if the trial succeeds.

**Local minimum.** `optimise.descend` is the quasi-Newton method of Broyden, Fletcher, Goldfarb and Shanno with derivatives from finite differences.

**Basin hopping** [8]. `optimise.basin_hopping` jumps from the best point known by a random amount, goes to the next local minimum and keeps it if it is lower. The sizes of the jumps have a Cauchy distribution, so most are small and a few are large.

`search` repeats the whole search independently. If the results agree, this is a good sign but no proof that the lowest minimum was found.

## 6.9 The search for the sequence

`star.star_search(spec)` looks for the flybys themselves, after Landau, Campagnola and Pellegrini [9]. Each encounter is a point of a grid: a planet on a date. All orbits between two points are computed once with Lambert's problem. For two encounters with the same planet the resonant returns of (6.26) and returns with one burn near the farthest point from the Sun are added.

Let $c_n(p, k)$ be the lowest cost of reaching the point $p$ by the orbit $k$ with $n$ flybys. An orbit $l$ that leaves $p$ costs

```math
c_{n+1}(q, l) = \min_k \left[ c_n(p, k) + \Delta v(v_k^-, v_l^+) \right],
\qquad\text{(6.32)}
```

with (6.29) for $\Delta v$. The launch costs $c_0 = p\thinspace v_\infty^2$, where $p$ is the argument `c3_price`. Each step only needs the results of the one before, so the work grows with the number of flybys and not with the number of routes. This would be exact on the grid if all arrivals were kept. Halo keeps the cheapest arrival in each cell of 0.4 km/s of $v_\infty$, and of these the `keep` cheapest at each point. Returns to the same planet start from at most 60 arrivals. The grid only allows certain dates, so the best routes are used as starting points of section 6.8, for which `star.decision_vector` writes them in the variables of the table above.

## 6.10 Functions

| Name | Meaning |
| --- | --- |
| `propagate.lambert(r1, r2, tof, mu, maxrev, cw)` | all solutions of section 6.2 |
| `mga.porkchop(dep, arr, dates, tof_days, maxrev=0, w=(1, 1), r_park=None)` | section 6.3 |
| `flyby_steps.build(planet, r, v, vinf_in, altitude, theta)` | sections 6.4 and 6.5 for one flyby |
| `flyby_steps.flown()` | flybys that took place, with their data |
| `mga.bplane`, `mga.tisserand_parameter`, `mga.tisserand_curves`, `mga.tisserand_intersections`, `mga.resonant_vinf_out` | sections 6.5 and 6.6 |
| `mga.MGAProblem` | section 6.7; `fitness(X)` for many points, `decode(x)` and `to_trajectory(x)` for one |
| `optimise.optimise`, `optimise.search`, `optimise.jde`, `optimise.descend`, `optimise.basin_hopping`, `optimise.cmaes`, `optimise.pso` | section 6.8 |
| `mga.pareto_front(problem, tof_caps)` | the lowest cost for each limit of the flight time |
| `star.StarSpec`, `star.star_search` | section 6.9 |

Lengths are in km, speeds in km/s and gravitational parameters in km³/s². Dates are days since 2000-01-01 00:00 (MJD2000), durations in days.

```python
import numpy as np
from halo import constants as C, flyby_steps as F, mga
from halo.propagate import kepler, lambert

# Lambert's problem: all orbits from the Earth to Mars in 900 days with at most one whole turn
mu = C.GM["SUN"]
r1, r2 = np.array([1.0, 0.0, 0.0]) * C.AU, np.array([-1.2, 0.9, 0.03]) * C.AU
v1, v2 = lambert(r1, r2, 900 * C.DAY, mu, maxrev=1)
for a, b in zip(v1, v2):
    end = np.ravel(kepler(r1, a, 900 * C.DAY, mu))
    print("speed at departure [km/s]", round(float(np.linalg.norm(a)), 4), " misses the point by [km]", float(np.linalg.norm(end[:3] - r2)))

# a flyby that took place: speed far away, turn, and Tisserand's parameter before and after
key, q = next(iter(F.flown().items()))
b = F.build(q["planet"], q["r_planet"], q["v_planet"], q["vinf_in"], q["altitude"], np.radians(q["theta_deg"]))
print(q["name"], q["planet"], "| v_inf", round(b["vinf"], 3), "km/s, turn", round(float(np.degrees(b["turn"])), 2), "°, change of the energy", round(b["dE"], 2), "km²/s²")
print("half the difference of V²:", 0.5 * (b["V_out"] @ b["V_out"] - b["V_in"] @ b["V_in"]))

# Theorem 6.4 for an orbit that crosses the orbit of the Earth
aP, a, e = C.SMA["EARTH"], 1.6 * C.SMA["EARTH"], 0.45
vP = np.sqrt(mu / aP)
V2, Vt = mu * (2 / aP - 1 / a), np.sqrt(mu * a * (1 - e**2)) / aP
print("v_inf from the velocities", np.sqrt(V2 + vP**2 - 2 * vP * Vt), " and from T", vP * np.sqrt(3 - mga.tisserand_parameter(a, e, 0.0, aP)))
```

## Sources

1. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014), chapter 8.
2. D. Izzo, *Revisiting Lambert's problem*, Celestial Mechanics and Dynamical Astronomy 121, 1–15 (2015). The equation numbers are those of this paper; the proof in section 6.2 follows its section 2.1, which refers to Lagrange and Battin.
3. W. Kizner, *A method of describing miss distances for lunar and interplanetary trajectories*, Planetary and Space Science 7, 125–131 (1961).†
4. N. J. Strange and J. M. Longuski, *Graphical method for gravity-assist trajectory design*, Journal of Spacecraft and Rockets 39, 9–16 (2002).
5. D. Izzo, V. M. Becerra, D. R. Myatt, S. J. Nasuto and J. M. Bishop, *Search space pruning and global optimisation of multiple gravity assist spacecraft trajectories*, Journal of Global Optimization 38, 283–296 (2007).
6. R. Storn and K. Price, *Differential evolution – a simple and efficient heuristic for global optimization over continuous spaces*, Journal of Global Optimization 11, 341–359 (1997).†
7. J. Brest, S. Greiner, B. Bošković, M. Mernik and V. Žumer, *Self-adapting control parameters in differential evolution: a comparative study on numerical benchmark problems*, IEEE Transactions on Evolutionary Computation 10, 646–657 (2006).†
8. D. J. Wales and J. P. K. Doye, *Global optimization by basin-hopping and the lowest energy structures of Lennard-Jones clusters containing up to 110 atoms*, The Journal of Physical Chemistry A 101, 5111–5116 (1997).†
9. D. Landau, S. Campagnola and E. Pellegrini, *Star searches for patched-conic trajectories*, The Journal of the Astronautical Sciences 69, 1613–1648 (2022).†

Works marked † were not available for the check; see the [introduction](README.md#sources).
