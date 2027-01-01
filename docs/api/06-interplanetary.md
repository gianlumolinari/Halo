# 6. Interplanetary trajectories

On the way from one planet to another, a spacecraft is subject mainly to the attraction of the Sun and only during short encounters to that of a planet. In the method of patched conics the two regimes are separated, and every part of the trajectory becomes a two-body orbit. This chapter presents the equations for such trajectories: the orbit between two positions in a given time, the flyby of a planet, the quantity that a flyby conserves, and the total $\Delta v$ of a trajectory with several flybys. The equations are implemented in the modules [`mga`](../../src/halo/mga.py), [`flyby_steps`](../../src/halo/flyby_steps.py), [`star`](../../src/halo/star.py) and [`optimise`](../../src/halo/optimise.py). Kepler orbits about the Sun are treated in [section 2.4](02-propagation.md#24-two-body-propagation-in-closed-form). Numbers in square brackets refer to the sources at the end of the chapter, and equation numbers after them are those of the cited work.

**Contents**

- [6.1 Patched conics](#61-patched-conics)
- [6.2 Lambert's problem](#62-lamberts-problem)
- [6.3 Launch windows](#63-launch-windows)
- [6.4 Gravity assists](#64-gravity-assists)
- [6.5 The B-plane](#65-the-b-plane)
- [6.6 Tisserand's parameter](#66-tisserands-parameter)
- [6.7 Cost function of a flyby sequence](#67-cost-function-of-a-flyby-sequence)
- [6.8 Optimisation of the epochs](#68-optimisation-of-the-epochs)
- [6.9 Search for the flyby sequence](#69-search-for-the-flyby-sequence)
- [6.10 Functions](#610-functions)
- [Sources](#sources)

| Symbol | Meaning |
| --- | --- |
| $\mu$ | gravitational parameter of the central body of the conic under consideration, in km³/s²; in this chapter it is not the mass ratio of chapter 1 |
| $V$, $V_P$ | heliocentric velocity of the spacecraft and of the planet, in km/s |
| $v_\infty$ | hyperbolic excess velocity, $V - V_P$, in km/s; the same symbol denotes its magnitude where no direction is involved |
| $r_p$ | periapsis distance from the centre of the planet, in km |

## 6.1 Patched conics

In the method of patched conics, only the gravitational attraction of the Sun acts on the spacecraft during the interplanetary legs, and only that of the planet acts during an encounter ([1], section 8.5). The extent of the region about the planet and the time spent in it are neglected on the scale of the heliocentric orbit. A trajectory therefore consists of heliocentric conics that are joined at the positions of the planets, where the velocity changes instantaneously.

The energy with respect to the planet is conserved during an encounter, and its value at infinity is $\frac12 v_\infty^2$. At the distance $r$ from the centre of the planet, the speed $v$ consequently satisfies ([1], equation 2.113)

```math
v^2 = v_\infty^2 + \frac{2\mu}{r} .
\qquad\text{(6.1)}
```

The quantity $C_3 = v_\infty^2$ is the characteristic energy of a departure ([1], equation 2.114). Consider first a departure from a circular orbit of radius $r_0$, where the speed is $\sqrt{\mu/r_0}$. A tangential impulsive manoeuvre that yields the hyperbolic excess speed $v_\infty$ requires ([1], equation 8.42)

```math
\Delta v = \sqrt{v_\infty^2 + \frac{2\mu}{r_0}} - \sqrt{\frac{\mu}{r_0}} ,
\qquad\text{(6.2)}
```

and an impulsive manoeuvre at the periapsis distance $r_p$ of an arrival, which inserts the spacecraft into an orbit of eccentricity $e$ with the periapsis speed $\sqrt{\mu(1 + e)/r_p}$, requires ([1], equation 8.60)

```math
\Delta v = \sqrt{v_\infty^2 + \frac{2\mu}{r_p}} - \sqrt{\frac{\mu(1 + e)}{r_p}} .
\qquad\text{(6.3)}
```

## 6.2 Lambert's problem

Lambert's problem is to determine the orbits about a centre of attraction that connect two given positions $r_1$ and $r_2$ in a given time $\Delta t$. The algorithm implemented in `propagate.lambert` is that of Izzo [2]. Let $c = \lvert r_2 - r_1 \rvert$ be the chord, let $\theta$ be the angle from $r_1$ to $r_2$ in the direction of motion, with $0 < \theta < 2\pi$, and define the semi-perimeter $s$, the parameter $\lambda$ and the non-dimensional time of flight $T$ by ([2], sections 2.1 and 2.2; [4], equations 7.5 and 7.6)

```math
s = \frac{\lvert r_1 \rvert + \lvert r_2 \rvert + c}{2}, \qquad
\lambda = \frac{\sqrt{\lvert r_1 \rvert \lvert r_2 \rvert}}{s} \cos\frac{\theta}{2}, \qquad
T = \sqrt{\frac{2\mu}{s^3}}\, \Delta t .
\qquad\text{(6.4)}
```

The law of cosines gives $c^2 = (\lvert r_1 \rvert + \lvert r_2 \rvert)^2 - 4 \lvert r_1 \rvert\lvert r_2 \rvert \cos^2(\theta/2)$. Hence $\lambda^2 = (s - c)/s$, and $\lambda$ is negative for $\theta > \pi$.

**Theorem 6.1 (Lambert).** *The time between the two points on an orbit with the semi-major axis $`a`$ depends on $`a`$, on $`\lvert r_1 \rvert + \lvert r_2 \rvert`$ and on $`c`$ only* ([4], section 6.6, equation 6.92).

*Proof* for elliptic orbits ([2], equations 4 to 7; [4], equations 6.98 to 6.102). Let $E_1$ and $E_2$ be the eccentric anomalies of the two points, reduced by the complete revolutions between them, let $E_m$ be their mean, let $2\psi = E_2 - E_1$, and define $\varphi$ by $\cos\varphi = e \cos E_m$, where $e$ is the eccentricity. Substituting $\lvert r \rvert = a(1 - e\cos E)$ at both points yields ([2], equation 6; [4], equation 6.100)

```math
\lvert r_1 \rvert + \lvert r_2 \rvert = 2a \left( 1 - \cos\varphi \cos\psi \right).
\qquad\text{(6.5)}
```

In the perifocal frame, the position is $(a(\cos E - e),\thinspace b \sin E)$ with $b^2 = a^2(1 - e^2)$. The difference between the two positions is therefore $2\sin\psi\thinspace (-a \sin E_m,\thinspace b\cos E_m)$, and the chord satisfies ([2], equation 7; [4], equation 6.102)

```math
c^2 = 4a^2 \sin^2\psi \left( \sin^2 E_m + (1 - e^2)\cos^2 E_m \right) = 4a^2 \sin^2\psi \sin^2\varphi .
\qquad\text{(6.6)}
```

Kepler's equation at both points, with $M$ complete revolutions between them, gives ([2], equation 5; [4], equation 6.99, for $M = 0$)

```math
\sqrt\mu\, \Delta t = 2a^{3/2} \left( \psi - \cos\varphi \sin\psi + M\pi \right).
\qquad\text{(6.7)}
```

By (6.5) and (6.6), $\varphi$ and $\psi$ are functions of $a$, $\lvert r_1 \rvert + \lvert r_2 \rvert$ and $c$, up to their quadrants, which distinguish the arcs with the same semi-major axis. With (6.7), the same holds for $\Delta t$. ∎

For hyperbolic orbits, the corresponding relations contain hyperbolic functions ([2], section 2.1).

**One unknown.** With $\alpha = \varphi + \psi$ and $\beta = \varphi - \psi$, equations (6.5) and (6.6) become ([2], equations 10, 11 and 15; [4], equations 7.7 and 7.8)

```math
s = 2a \sin^2\frac\alpha2, \qquad s - c = 2a \sin^2\frac\beta2, \qquad \sin\frac\beta2 = \lambda \sin\frac\alpha2 .
\qquad\text{(6.8)}
```

The unknown of the iteration is $x = \cos(\alpha/2)$, and the associated quantity $y = \cos(\beta/2) = \sqrt{1 - \lambda^2(1 - x^2)}$ follows from the third equation ([4], equation 7.19). The first equation of (6.8) gives $a = s/(2(1 - x^2))$. The addition theorems yield ([2], equation 17 and the line after it)

```math
\cos\psi = xy + \lambda(1 - x^2), \qquad
\cos\varphi \sin\psi = \tfrac12 (\sin\alpha - \sin\beta) = \sqrt{1 - x^2}\, (x - \lambda y) ,
\qquad\text{(6.9)}
```

and substituting both relations into (6.7) leaves a single equation for $x$ ([2], equation 18):

```math
T(x) = \frac{1}{1 - x^2} \left( \frac{\psi + M\pi}{\sqrt{\lvert 1 - x^2 \rvert}} - x + \lambda y \right).
\qquad\text{(6.10)}
```

The orbit is an ellipse for $-1 < x < 1$, a parabola for $x = 1$ and a hyperbola for $x > 1$. In the hyperbolic case $M = 0$ and $\cosh\psi = xy - \lambda(x^2 - 1)$ ([2], section 2.2).

**Number of solutions.** At $x = 0$ and at $x = 1$, equation (6.10) takes the values ([2], equations 19 and 21)

```math
T(0) = \arccos\lambda + \lambda\sqrt{1 - \lambda^2} + M\pi, \qquad T(1) = \tfrac23 (1 - \lambda^3) \quad (M = 0) .
\qquad\text{(6.11)}
```

For $M = 0$, $T(x)$ decreases monotonically from infinity to zero, and exactly one solution exists for each time of flight. For $M \ge 1$, $T(x)$ tends to infinity at both ends of the interval $-1 < x < 1$ and has a single minimum $T_{\min}(M)$. There are two solutions if $T > T_{\min}(M)$, one if $T = T_{\min}(M)$, and none if $T < T_{\min}(M)$ ([3], sections 2, 7.2 and 7.3 and figure 1; [2], figure 2). If $M_{\max}$ is the largest number of complete revolutions for which $T > T_{\min}$, there are $2M_{\max} + 1$ orbits in each direction of motion ([11], p. 285).

**Solution.** The derivatives of $T(x)$ satisfy the recursion ([2], equation 22)

```math
\begin{aligned}
(1 - x^2)\, T' &= 3Tx - 2 + 2\lambda^3 \frac xy, \\
(1 - x^2)\, T'' &= 3T + 5xT' + 2(1 - \lambda^2) \frac{\lambda^3}{y^3}, \\
(1 - x^2)\, T''' &= 7xT'' + 8T' - 6(1 - \lambda^2)\lambda^5 \frac{x}{y^5} ,
\end{aligned}
\qquad\text{(6.12)}
```

which is not applicable at $x = 1$, nor at $x = 0$ if $\lambda^2 = 1$. With $g = T(x) - T$, where $T$ without an argument denotes the prescribed value from (6.4), the root is computed by the Householder iteration ([2], section 4.1)

```math
x_{n+1} = x_n - g\, \frac{g'^2 - g g''/2}{g'\,(g'^2 - g g'') + g''' g^2/6} .
\qquad\text{(6.13)}
```

The initial approximation is obtained from the behaviour of $T(x)$ at the ends of its interval ([2], equations 30 and 31). Near $x = 1$, both the numerator and the denominator of (6.10) vanish, and $T$ is computed from a series instead ([2], equation 20; [4], equations 7.30 and 7.31).

**Theorem 6.2 (velocities).** *Let $`x`$ be a solution of (6.10) and $`y`$ the associated quantity, and let $`\gamma = \sqrt{\mu s/2}`$, $`\rho = (\lvert r_1 \rvert - \lvert r_2 \rvert)/c`$ and $`\sigma = \sqrt{1 - \rho^2}`$. The radial and the transverse velocities at the two points are*

```math
\begin{aligned}
v_{r1} &= \frac{\gamma}{\lvert r_1 \rvert} \left[ (\lambda y - x) - \rho(\lambda y + x) \right], &
v_{t1} &= \frac{\gamma\sigma}{\lvert r_1 \rvert} (y + \lambda x), \\
v_{r2} &= -\frac{\gamma}{\lvert r_2 \rvert} \left[ (\lambda y - x) + \rho(\lambda y + x) \right], &
v_{t2} &= \frac{\gamma\sigma}{\lvert r_2 \rvert} (y + \lambda x) .
\end{aligned}
\qquad\text{(6.14)}
```

These are equations 23 to 26 of Gooding [3], with $q$ and $z$ in place of $\lambda$ and $y$, and they form the last part of Algorithm 1 of Izzo [2]. Neither work contains a proof of the formulas. Battin derives the velocity at the first point in a different form ([4], equations 7.33 to 7.36).

**Implementation.** The function `propagate.lambert(r1, r2, tof, mu, maxrev=0, cw=False)` returns the velocities of all solutions with at most `maxrev` complete revolutions. For $\theta = \pi$ the plane of the orbit is not determined by the two positions ([3], section 2). In this case, and for $\theta = 0$, the function raises a `ValueError`.

## 6.3 Launch windows

The cost of a transfer between two planets depends on the launch date and on the time of flight, because both determine the positions between which the spacecraft travels. Favourable combinations of the two form launch windows. They are found by evaluating the transfer on a grid of launch dates $t_1$ and times of flight $t_2 - t_1$ with the function `mga.porkchop(dep, arr, dates, tof_days)`. Lambert's problem is solved at every grid point with the positions of the two planets at $t_1$ and $t_2$, and the hyperbolic excess velocities are $V(t_1) - V_{P1}(t_1)$ and $V(t_2) - V_{P2}(t_2)$. Of the $2M + 1$ solutions, the one with the smallest value of $w_1 v_{\infty,1} + w_2 v_{\infty,2}$ is retained, where the weights $w_1$ and $w_2$ are the argument `w`.

The result `dv_total` is the sum of the two hyperbolic excess speeds. If the radius `r_park` of a circular departure orbit is specified, the first term is replaced by (6.2) with the gravitational parameter `mu_dep`, whose default value is that of the Earth. The selection among the solutions is not affected by this replacement.

## 6.4 Gravity assists

An encounter with a planet changes the heliocentric velocity of a spacecraft without the use of propellant. In the frame of the planet only the direction of the velocity changes, whereas in the heliocentric frame its magnitude changes in general as well. To quantify this effect, consider the trajectory during an encounter, which is a hyperbola in the frame of the planet. Its semi-major axis is taken as negative, so that the energy is $\frac12 v_\infty^2 = -\mu/2a$, and the periapsis distance is $r_p = a(1 - e)$. These two relations yield ([5], equation 18.66, for $a$; [1], equation 8.38, for $e$)

```math
a = -\frac{\mu}{v_\infty^2}, \qquad e = 1 + \frac{r_p v_\infty^2}{\mu} .
\qquad\text{(6.15)}
```

On the conic $r = a(1 - e^2)/(1 + e\cos\nu)$ the distance tends to infinity as the true anomaly $\nu$ approaches $\nu_\infty$, with $\cos\nu_\infty = -1/e$. The velocity is rotated between the two asymptotes by the turn angle $\delta = 2\nu_\infty - \pi$, which therefore satisfies ([1], equations 2.100 and 8.54; [5], equation 18.67)

```math
\sin\frac\delta2 = \frac1e .
\qquad\text{(6.16)}
```

The magnitude of the hyperbolic excess velocity is the same before and after the flyby. The aiming radius $b$ is the distance between the incoming asymptote and the centre of the planet. It follows from the conservation of angular momentum, $b v_\infty = r_p v_p$, where the periapsis speed $v_p$ is given by (6.1) ([1], equation 8.57, for the first relation; [5], equations 18.63 and 18.64, for the conservation of angular momentum and the second relation):

```math
b^2 = r_p^2 + \frac{2\mu r_p}{v_\infty^2}, \qquad
r_p = \sqrt{\left(\frac{\mu}{v_\infty^2}\right)^2 + b^2} - \frac{\mu}{v_\infty^2} .
\qquad\text{(6.17)}
```

The heliocentric velocity changes from $V_P + v_\infty^-$ to $V_P + v_\infty^+$, where the superscripts denote the values before and after the flyby. The magnitude of the change is ([5], equations 18.78 and 18.85)

```math
\lvert \Delta V \rvert = 2 v_\infty \sin\frac\delta2 = \frac{2v_\infty}{1 + r_p v_\infty^2/\mu} .
\qquad\text{(6.18)}
```

**Theorem 6.3.** *For a given periapsis distance $`r_p`$, the velocity change (6.18) is largest at $`v_\infty = \sqrt{\mu/r_p}`$, the speed of a circular orbit of radius $`r_p`$, and its largest value equals this speed. The turn angle is then $`60°`$.* See [5], equation 18.86 and the list after it, where $r_p$ is the radius of the planet.

*Proof.* The derivative of $2v/(1 + r_p v^2/\mu)$ with respect to $v$ vanishes for $r_p v^2/\mu = 1$ only. At this value (6.15) gives $e = 2$, (6.16) gives $\sin(\delta/2) = \frac12$, and (6.18) gives $\lvert \Delta V \rvert = v_\infty$. ∎

The heliocentric energy per unit mass changes by ([5], p. 481, the unnumbered equation before 18.80)

```math
\Delta ℰ = \tfrac12 \lvert V_P + v_\infty^+ \rvert^2 - \tfrac12 \lvert V_P + v_\infty^- \rvert^2 = V_P \cdot \left( v_\infty^+ - v_\infty^- \right) .
\qquad\text{(6.19)}
```

## 6.5 The B-plane

The B-plane contains the centre of the planet and is perpendicular to the incoming asymptote. It is used to specify the aim point of a flyby. The axes are ([5], p. 472)

```math
S = \frac{v_\infty^-}{v_\infty}, \qquad T = \frac{S \times k}{\lvert S \times k \rvert}, \qquad R = S \times T ,
\qquad\text{(6.20)}
```

where $k$ is the unit vector towards the north pole of the ecliptic. The vector $B$ leads from the centre of the planet to the intersection of the incoming asymptote with the B-plane. Its magnitude is the aiming radius $b$ of (6.17), and its angle $\vartheta$ is measured from $T$ towards $R$.

Battin expresses the vector to the aim point by the unit vectors along the incoming and the outgoing asymptotes ([4], problem 9-4). Solving his expression for the outgoing velocity gives

```math
v_\infty^+ = v_\infty \left( \cos\delta\, S - \sin\delta\, \hat B \right), \qquad \hat B = \cos\vartheta\, T + \sin\vartheta\, R ,
\qquad\text{(6.21)}
```

so that the velocity is deflected towards the centre of the planet, against $B$ and in the plane of $S$ and $B$. Substituting (6.21) into (6.19) yields

```math
\Delta ℰ = v_\infty \left[ (\cos\delta - 1)\, S \cdot V_P - \sin\delta\, \hat B \cdot V_P \right] .
\qquad\text{(6.22)}
```

For a given periapsis distance and excess speed, the first term is fixed, and the increase of the energy is largest when $\hat B$ is opposite to the projection of $V_P$ onto the B-plane. The spacecraft then passes behind the planet with respect to its direction of motion, in agreement with [5], p. 482. The effect of a small aiming error $db$ on the periapsis distance follows from differentiation of (6.17), $dr_p = b\thinspace db/(r_p + \mu/v_\infty^2)$.

**Implementation.** The function `flyby_steps.build` returns all of these quantities for one flyby, and `mga.bplane(vinf_in, vinf_out, mu)` determines $B$ from the two hyperbolic excess velocities.

## 6.6 Tisserand's parameter

Tisserand's parameter relates the heliocentric orbit of the spacecraft to its hyperbolic excess speed at a planet. It determines which orbits can be reached by flybys of that planet.

**Theorem 6.4.** *Let the planet move on a circle of radius $`a_P`$ with the speed $`v_P = \sqrt{\mu/a_P}`$. A spacecraft on the heliocentric orbit $`(a, e, i)`$, with the inclination $`i`$ measured from the orbital plane of the planet, encounters it with the hyperbolic excess speed*

```math
v_\infty^2 = v_P^2 \left( 3 - 𝒯 \right), \qquad
𝒯 = \frac{a_P}{a} + 2\sqrt{\frac{a}{a_P}(1 - e^2)}\, \cos i .
\qquad\text{(6.23)}
```

*Proof* ([7], equations A18 to A22, in units with $a_P = v_P = 1$). By definition, $v_\infty^2 = V^2 + v_P^2 - 2\thinspace V \cdot V_P$. At the distance $a_P$ from the Sun, the vis-viva equation gives $V^2 = \mu(2/a_P - 1/a)$. The scalar product $V \cdot V_P$ is $v_P$ times the component of $V$ along the motion of the planet, which is $h\cos i/a_P$ with the angular momentum $h = \sqrt{\mu a(1 - e^2)}$. Collecting the terms with the factor $\mu/a_P = v_P^2$ yields (6.23). ∎

The parameter $𝒯$ is equation 1 of [6], equation 18.76 of [5] and equation 9.5 of [4]. Since a flyby conserves $v_\infty$, it also conserves $𝒯$, although it changes $a$, $e$ and $i$ individually. For planar orbits, all orbits that are attainable by flybys of one planet with one value of $v_\infty$ form a curve in the plane of perihelion and aphelion distance ([6], pp. 10–11). The curve is parametrised by the pump angle $\alpha$ between $v_\infty$ and $V_P$. With the transverse and radial components $V_t$ and $V_r$ of the heliocentric velocity ([1], equations 8.88 to 8.90; [8], equations 4.3.9 to 4.3.13),

```math
V_t = v_P + v_\infty \cos\alpha, \qquad V_r = v_\infty \sin\alpha, \qquad
a = \left( \frac{2}{a_P} - \frac{V^2}{\mu} \right)^{-1}, \qquad e^2 = 1 - \frac{a_P^2 V_t^2}{\mu a} .
\qquad\text{(6.24)}
```

The curves are computed by `mga.tisserand_curves(planets, levels)`. At an intersection of a curve of one planet with a curve of another planet, a single orbit has the prescribed values of $v_\infty$ at both planets, and a transfer between them is possible with respect to energy. Whether the planets are at the required positions is a separate question ([6], pp. 10–11). The intersections are determined by [`mga.tisserand_intersections`](../../src/halo/mga.py).

**Resonant returns.** If the spacecraft completes $m$ revolutions after the flyby while the planet completes $n$, both return to the position of the encounter. The semi-major axis is $a = a_P (n/m)^{2/3}$ ([10], equation 3), which determines the heliocentric speed. The law of cosines then determines the pump angle ([9], equation 8; [10], equations 13 and 17):

```math
\cos\alpha = \frac{V^2 - v_P^2 - v_\infty^2}{2 v_P v_\infty}, \qquad V^2 = \mu \left( \frac{2}{a_P} - \frac1a \right).
\qquad\text{(6.25)}
```

The crank angle, which describes the rotation of $v_\infty$ about $V_P$, remains free. The function `mga.resonant_vinf_out(vinf_in, v_planet, mu_sun, ratio, crank)` returns the hyperbolic excess velocity after the flyby. The orbit of the planet is approximated there by a circle of radius $a_P = \mu/\lvert V_P \rvert^2$.

## 6.7 Cost function of a flyby sequence

A trajectory with several flybys is described by the sequence of planets and by the epochs of the encounters. For a prescribed sequence its total $\Delta v$ is a function of finitely many variables, which can be minimised numerically. This function is evaluated by the class `mga.MGAProblem(sequence, t0=…, tof=…)`. Two transcriptions are available. They differ in the location of the impulsive manoeuvres.

**Manoeuvres at the planets** (`encoding="mga"`). The variables are the launch date and the duration of each leg, and every leg is a solution of Lambert's problem. At a planet, the incoming and outgoing velocities $v^-$ and $v^+$ relative to it differ in general in magnitude, and they enclose an angle $\alpha$ that the flyby must provide. Two models of the manoeuvre are implemented.

*A manoeuvre at periapsis* (`flyby_model="periapsis"`). Two hyperbolic arcs with the same periapsis distance $r_p$ are joined at periapsis, and each contributes half of its own turn angle (6.16). The distance $r_p$ is therefore the solution of ([11], equation 4)

```math
\arcsin\frac{1}{1 + r_p \lvert v^- \rvert^2/\mu} + \arcsin\frac{1}{1 + r_p \lvert v^+ \rvert^2/\mu} = \alpha ,
\qquad\text{(6.26)}
```

which is unique because the left side decreases monotonically from $\pi$ to 0. The manoeuvre is the difference between the two periapsis speeds of (6.1) ([11], p. 287, unnumbered):

```math
\Delta v = \left\lvert \sqrt{\lvert v^+ \rvert^2 + \frac{2\mu}{r_p}} - \sqrt{\lvert v^- \rvert^2 + \frac{2\mu}{r_p}} \right\rvert .
\qquad\text{(6.27)}
```

If this $r_p$ is smaller than the lowest admissible periapsis distance, the second model is applied.

*The largest turn angle* (`flyby_model="max-turn"`). The flyby rotates $v^-$ by the angle $\alpha$, but at most by $\delta_{\max}$, the turn angle (6.16) at the lowest admissible $r_p$ and at the speed $\lvert v^- \rvert$. The remaining difference between the two velocities is provided by a manoeuvre far from the planet. By the law of cosines, its magnitude is ([12], source file `fb_vel.hpp`)

```math
\Delta v =
\begin{cases}
\bigl\lvert \lvert v^+ \rvert - \lvert v^- \rvert \bigr\rvert & \alpha \le \delta_{\max}, \\
\sqrt{\lvert v^- \rvert^2 + \lvert v^+ \rvert^2 - 2\lvert v^- \rvert\lvert v^+ \rvert\cos(\alpha - \delta_{\max})} & \alpha > \delta_{\max} .
\end{cases}
\qquad\text{(6.28)}
```

**Manoeuvres between the planets** (`encoding="mga-1dsm"`). In this transcription the flybys are ballistic, and every leg contains one impulsive manoeuvre at the fraction $\eta$ of its duration ([13], section "The models"). The variables are

| Variables | Meaning |
| --- | --- |
| $t_0$, $u$, $w$, $v_\infty$, $\eta_1$, $T_1$ | launch date; direction and magnitude of the hyperbolic excess velocity at launch; fraction of the manoeuvre and duration of the first leg |
| $\beta_k$, $r_{p,k}/R_k$, $\eta_k$, $T_k$ | for every flyby: angle of the plane of the hyperbola and periapsis distance in radii of the planet; fraction of the manoeuvre and duration of the following leg |

The direction at launch is $(\cos\phi\cos\vartheta, \cos\phi\sin\vartheta, \sin\phi)$ in ecliptic axes, with $\vartheta = 2\pi u$ and $\sin\phi = 1 - 2w$ for $0 \le u, w \le 1$. The same two variables are used in [13], where the axes are aligned with the velocity of the planet. Since the area of a zone of the unit sphere is proportional to its height, uniformly distributed $u$ and $w$ correspond to directions that are uniformly distributed on the sphere.

Each leg consists of the Kepler orbit from the planet to the manoeuvre (section 2.4) and of the solution of Lambert's problem from there to the next planet. The manoeuvre is the difference between the two velocities. The velocity relative to the planet after a flyby is ([12], source file `fb_prop.hpp`; [13], section "The models")

```math
v^+ = \lvert v^- \rvert \left( \cos\delta\, i + \cos\beta\sin\delta\, j + \sin\beta\sin\delta\, k \right), \qquad
i = \frac{v^-}{\lvert v^- \rvert}, \quad j = \frac{i \times V_P}{\lvert i \times V_P \rvert}, \quad k = i \times j .
\qquad\text{(6.29)}
```

In [13] the second axis is perpendicular to the position vector of the planet in place of its velocity, and the angle is measured from the third axis.

The cost function is the sum of the manoeuvres and of an arrival term, which is (6.3) for `arrival="orbit"` and $v_\infty$ for `arrival="rendezvous"`. For `arrival="flyby"` it is zero in the transcription `"mga"` and $v_\infty$ in the transcription `"mga-1dsm"`. In the latter, the arrival term is omitted with `add_vinf_arr=False`, and the hyperbolic excess speed at launch is added with `add_vinf_dep=True`. In the former, the excess speed at launch above `vinf_free` and the arrival term are always included.

## 6.8 Optimisation of the epochs

The cost function of section 6.7 has in general many local minima, and a global search precedes the local minimisation. The function `optimise.search(fun, lb, ub)` consists of the three steps described below, in each of which many points are evaluated in one call. The function `optimise.optimise(problem)` applies one evolutionary algorithm, by default the differential evolution `jde`, followed by one local minimisation with SciPy.

**Differential evolution** [14]. Let $x_1, \dots, x_n$ be the members of a population. For each member $x$, a trial vector $u$ is formed from three other members $a$, $b$ and $c$, which are selected at random ([14], equations 2 and 4):

```math
u_i = \begin{cases} x_{a,i} + F (x_{b,i} - x_{c,i}) & \text{with the probability } C_R, \\ x_i & \text{otherwise,} \end{cases}
\qquad\text{(6.30)}
```

for each variable $i$, where at least one variable is taken from the first line. The factor $F$ scales the difference, and $C_R$ is the crossover probability. The trial vector replaces the member if its cost is not higher; in [14] and [15] the cost has to be lower.

In `optimise.jde`, every member has its own values of $F$ and $C_R$, as proposed by Brest et al. ([15], section V). Before each trial, each of the two is replaced with the probability 0.1 by a random number that is uniformly distributed in $(0.1, 1)$ for $F$ and in $(0, 1)$ for $C_R$. The new values are retained if the trial vector is accepted.

**Local minimum.** The function `optimise.descend` is a quasi-Newton method with the BFGS update of the inverse Hessian. The gradients are approximated by finite differences.

**Basin hopping** [16]. In `optimise.basin_hopping`, a random displacement is applied to the best known point, a local minimisation follows, and the new minimum is retained if its cost is lower. Wales and Doye instead explore the minima by a canonical Monte Carlo simulation at a constant temperature, with random displacements that are bounded by a step size ([16], section II). The displacements in `optimise.basin_hopping` have a Cauchy distribution, so that most of them are small and a few are large.

The complete search is repeated independently by `optimise.search`. Agreement between the results supports the solution but does not prove that it is the global minimum.

## 6.9 Search for the flyby sequence

In the two preceding sections the sequence of planets is prescribed. If it is unknown, it has to be determined together with the epochs, which leads to a discrete search over sequences and dates. The function `star.star_search(spec)` performs such a search. The decomposition of a trajectory into encounters, legs and flybys is that of the Star search of Landau, Campagnola and Pellegrini [18], as described by Iijima, Oguri and Kuwahara ([17], section III.B). The implementation in Halo is separate from theirs.

Each encounter is a point of a grid that consists of a planet and an epoch. All orbits between two grid points are computed once by solving Lambert's problem. For two consecutive encounters with the same planet, the resonant returns of (6.25) and returns with one manoeuvre near aphelion are added.

Let $c_n(p, k)$ be the lowest cost of an arrival at the grid point $p$ on the orbit $k$ after $n$ flybys, and let $v_k^-$ and $v_l^+$ be the hyperbolic excess velocities of the arriving orbit $k$ and of a departing orbit $l$. With $\Delta v$ from (6.28), the cost of the orbit $l$ from $p$ to the grid point $q$ is computed from the recursion

```math
c_{n+1}(q, l) = \min_k \left[ c_n(p, k) + \Delta v(v_k^-, v_l^+) \right],
\qquad\text{(6.31)}
```

which starts from the launch cost $c_0 = w_0 v_\infty^2$, where $w_0$ is the argument `c3_price`. Each stage depends only on the results of the preceding one, so the computational effort increases with the number of flybys and not with the number of possible sequences.

The recursion gives the minimum on the grid only if all arrivals are retained. In the implementation, the arrival with the lowest cost is retained in each cell of 0.4 km/s of the components of $v_\infty$, and of these at most the `keep` arrivals with the lowest cost at each grid point. Returns to the same planet are computed for at most 60 arrivals at each grid point. Because the grid restricts the epochs, the best trajectories serve as initial approximations for the search of section 6.8. The function `star.decision_vector` expresses them in the variables of the table in section 6.7.

## 6.10 Functions

| Name | Meaning |
| --- | --- |
| `propagate.lambert(r1, r2, tof, mu, maxrev, cw)` | all solutions of Lambert's problem, section 6.2 |
| `mga.porkchop(dep, arr, dates, tof_days, maxrev=0, w=(1, 1), r_park=None)` | grid of launch dates and times of flight, section 6.3 |
| `flyby_steps.build(planet, r, v, vinf_in, altitude, theta)` | the quantities of sections 6.4 and 6.5 for one flyby |
| `flyby_steps.flown()` | data of flybys performed by spacecraft |
| `mga.bplane`, `mga.tisserand_parameter`, `mga.tisserand_curves`, `mga.tisserand_intersections`, `mga.resonant_vinf_out` | sections 6.5 and 6.6 |
| `mga.MGAProblem` | section 6.7; `fitness(X)` for many points, `decode(x)` and `to_trajectory(x)` for one |
| `optimise.optimise`, `optimise.search`, `optimise.jde`, `optimise.descend`, `optimise.basin_hopping`, `optimise.cmaes`, `optimise.pso` | section 6.8 |
| `mga.pareto_front(problem, tof_caps)` | the lowest cost for each upper bound of the time of flight |
| `star.StarSpec`, `star.star_search` | section 6.9 |

Lengths are in km, speeds in km/s and gravitational parameters in km³/s². Epochs are in days since 2000-01-01 00:00 (MJD2000), and durations are in days.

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

1. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014), chapters 2 and 8.
2. D. Izzo, *Revisiting Lambert's problem*, Celestial Mechanics and Dynamical Astronomy 121, 1–15 (2015). In the printed equation 13 the angles $\alpha$ and $\beta$ are interchanged; equation 15 of the same paper and equation 7.8 of [4] agree with (6.8).
3. R. H. Gooding, *A procedure for the solution of Lambert's orbital boundary-value problem*, Celestial Mechanics and Dynamical Astronomy 48, 145–165 (1990).
4. R. H. Battin, *An Introduction to the Mathematics and Methods of Astrodynamics*, revised ed., AIAA Education Series (1999), chapters 6, 7 and 9.
5. K. F. Wakker, *Fundamentals of Astrodynamics*, Delft University of Technology (2015), chapter 18.
6. N. J. Strange and J. M. Longuski, *Graphical method for gravity-assist trajectory design*, Journal of Spacecraft and Rockets 39, 9–16 (2002).
7. S. Campagnola and R. P. Russell, *Endgame problem part 2: multibody technique and the Tisserand–Poincaré graph*, Journal of Guidance, Control, and Dynamics 33, 476–486 (2010), appendix.
8. S. Kemble, *Interplanetary Mission Analysis and Design*, Springer–Praxis (2006), section 4.3.
9. J. C. García Mateas, R. Lozano Ortega and J. P. Sánchez Cuartielles, *Analysis of ballistic escape opportunities via multiple lunar swingbys for fast and flexible missions*, 73rd International Astronautical Congress, Paris, IAC-22-C1.9.8 (2022). The equation is written there for the Earth and the Moon.
10. R. P. Russell and C. A. Ocampo, *A geometric analysis of half and full-revolution return trajectories via planetary flybys*, paper AAS 03-508, AAS/AIAA Astrodynamics Specialists Meeting, Big Sky, Montana (2003).
11. D. Izzo, V. M. Becerra, D. R. Myatt, S. J. Nasuto and J. M. Bishop, *Search space pruning and global optimisation of multiple gravity assist spacecraft trajectories*, Journal of Global Optimization 38, 283–296 (2007).
12. The pykep development team, *pykep*, version 2.6.4, Advanced Concepts Team, European Space Agency; source files `fb_vel.hpp` and `fb_prop.hpp` in the directory `core_functions`.
13. T. Vinkó, D. Izzo and C. Bombardelli, *Benchmarking different global optimisation techniques for preliminary space trajectory design*, 58th International Astronautical Congress, Hyderabad, IAC-07-C1.3.01 (2007).
14. R. Storn and K. Price, *Differential evolution – a simple and efficient heuristic for global optimization over continuous spaces*, Journal of Global Optimization 11, 341–359 (1997).
15. J. Brest, S. Greiner, B. Bošković, M. Mernik and V. Žumer, *Self-adapting control parameters in differential evolution: a comparative study on numerical benchmark problems*, IEEE Transactions on Evolutionary Computation 10, 646–657 (2006).
16. D. J. Wales and J. P. K. Doye, *Global optimization by basin-hopping and the lowest energy structures of Lennard-Jones clusters containing up to 110 atoms*, The Journal of Physical Chemistry A 101, 5111–5116 (1997), read in the version arXiv:cond-mat/9803344.
17. R. Iijima, K. Oguri and T. Kuwahara, *Global optimization framework for automated low-thrust gravity-assist trajectory design*, arXiv:2609.09515 (2026).
18. D. Landau, S. Campagnola and E. Pellegrini, *Star searches for patched-conic trajectories*, The Journal of the Astronautical Sciences 69, 1613–1648 (2022).†

Works marked † could not be opened. They are named for credit, and the equations are cited from another source.
