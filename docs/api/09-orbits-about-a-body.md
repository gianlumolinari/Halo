# 9. Orbits about a body

Close to a planet or a moon the attraction of this body dominates, and a bounded orbit is approximately an ellipse that changes slowly under the action of small perturbations. This chapter describes the motion about a single central body. The topics are the orbital elements and their relation to the state, the secular perturbations caused by the oblateness, eclipses, visibility, impulsive changes of an orbit, linearised relative motion, the gravity of irregular small bodies, atmospheric drag and the longitude drift of geostationary satellites. The modules are [`orbit`](../../src/halo/orbit.py), [`elements`](../../src/halo/elements.py), [`coverage`](../../src/halo/coverage.py) and [`proximity`](../../src/halo/proximity.py). Numbers in square brackets refer to the sources at the end.

**Contents**

- [9.1 Orbital elements and state](#91-orbital-elements-and-state)
- [9.2 Position and time](#92-position-and-time)
- [9.3 Other sets of elements](#93-other-sets-of-elements)
- [9.4 Secular perturbations due to the oblateness](#94-secular-perturbations-due-to-the-oblateness)
- [9.5 Orbits with a prescribed secular rate](#95-orbits-with-a-prescribed-secular-rate)
- [9.6 Eclipses](#96-eclipses)
- [9.7 Visibility](#97-visibility)
- [9.8 Orbital manoeuvres](#98-orbital-manoeuvres)
- [9.9 Relative motion](#99-relative-motion)
- [9.10 Gravity and motion near small bodies](#910-gravity-and-motion-near-small-bodies)
- [9.11 Drag and the geostationary orbit](#911-drag-and-the-geostationary-orbit)
- [9.12 Functions](#912-functions)
- [Sources](#sources)

Throughout the chapter $\mu$ denotes the gravitational parameter of the central body in km³/s², $R$ its equatorial radius in km, $n = \sqrt{\mu/a^3}$ the mean motion in rad/s and $p = a(1 - e^2)$ the semi-latus rectum in km. The Keplerian elements are the semi-major axis $a$, the eccentricity $e$, the inclination $i$, the right ascension of the ascending node $\Omega$, the argument of periapsis $\omega$ and the true anomaly $\nu$. The reference plane is the equator of J2000 for the Earth, the mean equator at the chosen epoch for the other bodies, and the ecliptic of J2000 for the Sun.

## 9.1 Orbital elements and state

The six Keplerian elements and the state, which consists of the position $r$ and the velocity $v$, are equivalent descriptions of a two-body orbit. The state is used for numerical integration, whereas the elements describe the size, the shape and the orientation of the orbit and the position on it. The transformation in both directions is as follows.

Consider the perifocal frame, whose first axis is directed towards the periapsis, whose second axis lies in the orbital plane at the true anomaly 90°, and whose third axis is parallel to the angular momentum. In this frame the state is

```math
r = \frac{p}{1 + e\cos\nu} \begin{pmatrix} \cos\nu \\ \sin\nu \\ 0 \end{pmatrix}, \qquad
v = \sqrt{\frac\mu p} \begin{pmatrix} -\sin\nu \\ e + \cos\nu \\ 0 \end{pmatrix}
\qquad\text{(9.1)}
```

([1], equations 4.45 and 4.46, with the magnitude $h = \sqrt{\mu p}$ of the angular momentum). The first expression is the orbit equation. The second one follows from it by differentiation with $\lvert r \rvert^2\dot\nu = h$.

The equatorial frame is transformed into the perifocal frame by three successive rotations: about the third axis by $\Omega$, about the new first axis by $i$, and about the new third axis by $\omega$ ([1], equation 4.47). The equatorial components of both vectors are therefore obtained from (9.1) by multiplication with the transposed matrix

```math
Q = \left[ R_3(\omega)\, R_1(i)\, R_3(\Omega) \right]^{\mathsf T} ,
\qquad\text{(9.2)}
```

where $R_1$ and $R_3$ are the rotation matrices of [section 10.1](10-frames-and-time.md#101-rotations) ([1], equations 4.49 and 4.51).

For the inverse transformation let $h = r \times v$ be the angular momentum vector and $N = k \times h$ the vector along the line of nodes towards the ascending node, where $k$ is the unit vector along the third equatorial axis. The eccentricity vector

```math
e = \frac{v \times h}{\mu} - \frac{r}{\lvert r \rvert}
\qquad\text{(9.3)}
```

is directed towards the periapsis, and its magnitude is the eccentricity ([1], equation 2.40). The inclination follows from the third component of $h$ ([1], equation 4.7), and the semi-major axis from the energy equation $\frac12\lvert v \rvert^2 - \mu/\lvert r \rvert = -\mu/(2a)$ ([1], equation 2.81):

```math
\cos i = \frac{h_z}{\lvert h \rvert}, \qquad a = \left( \frac{2}{\lvert r \rvert} - \frac{\lvert v \rvert^2}{\mu} \right)^{-1} .
\qquad\text{(9.4)}
```

The remaining elements are the angle $\Omega$ from the first equatorial axis to $N$, the angle $\omega$ from $N$ to the vector $e$, and the angle $\nu$ from the vector $e$ to $r$ ([1], section 4.4).

**Implementation.** The function `orbit.rv2coe` evaluates the three angles with the two-argument arctangent, because the arccosine loses accuracy near 0 and 180°. For an equatorial orbit the node is undefined, and the convention $\Omega = 0$ is used. For a circular orbit the convention is $\omega = 0$, so that $\nu$ is measured from the node.

## 9.2 Position and time

The position on an elliptic orbit is related to the time by the mean anomaly $M$, which increases at the constant rate $n$ and is zero at the periapsis. With the eccentric anomaly $E$, Kepler's equation and the relation between $E$ and the true anomaly are ([1], equations 3.14 and 3.13a)

```math
M = E - e\sin E, \qquad \tan\frac\nu2 = \sqrt{\frac{1 + e}{1 - e}}\, \tan\frac E2 .
\qquad\text{(9.5)}
```

For a given $M$ the first equation is solved for $E$ with Newton's method in `orbit.mean_to_ecc`. The propagation of a position and a velocity for all types of conics is described in [section 2.4](02-propagation.md#24-two-body-propagation-in-closed-form).

## 9.3 Other sets of elements

The Keplerian elements are singular for circular and for equatorial orbits, and several applications use other sets. The function `elements.convert(state, src, dst, mu)` transforms a state between the sets of the following table, and `elements.jacobian` returns the matrix of the partial derivatives of the transformation.

| Name | Elements |
| --- | --- |
| `cartesian` | $x, y, z, \dot x, \dot y, \dot z$ |
| `keplerian` | $a, e, i, \Omega, \omega, \nu$ |
| `mee` | $p,\ f = e\cos(\omega + \Omega),\ g = e\sin(\omega + \Omega),\ h = \tan\frac i2 \cos\Omega,\ k = \tan\frac i2\sin\Omega,\ L = \Omega + \omega + \nu$ ([2], equation 2) |
| `delaunay` | $M,\ \omega,\ \Omega,\ L = \sqrt{\mu a},\ G = L\sqrt{1 - e^2},\ H = G\cos i$ ([14], equation 22.37) |
| `spherical` | distance, right ascension, declination, magnitude of the velocity, flight-path angle above the local horizontal plane, azimuth |
| `cylindrical` | $\rho, \phi, z$ and the components of the velocity |

**Modified equinoctial elements.** The set `mee` has no singularity at $e = 0$ and at $i = 0$. With $\ell = 1 + f\cos L + g\sin L$ the state is

```math
r = \frac p\ell \left( \cos L\, \hat f + \sin L\, \hat g \right), \qquad
v = \sqrt{\frac\mu p} \left[ -(g + \sin L)\, \hat f + (f + \cos L)\, \hat g \right] ,
\qquad\text{(9.6)}
```

where the unit vectors of the equinoctial frame are

```math
\hat f = \frac{1}{1 + h^2 + k^2} \begin{pmatrix} 1 + h^2 - k^2 \\ 2hk \\ -2k \end{pmatrix}, \qquad
\hat g = \frac{1}{1 + h^2 + k^2} \begin{pmatrix} 2hk \\ 1 - h^2 + k^2 \\ 2h \end{pmatrix} .
\qquad\text{(9.7)}
```

Equations (9.6) and (9.7) are equations 36 to 41 and 23 of [15] for a vanishing perturbing potential, with the notation $p_1 = g$, $p_2 = f$, $q_1 = k$ and $q_2 = h$. They express (9.1) in terms of the true longitude $L$. The vectors $\hat f$ and $\hat g$ are obtained from the first two equatorial axes by the rotation through $i$ about the line of nodes, and $\hat f$ forms the angle $-\Omega$ with the direction of the ascending node. The elements $h$ and $k$ are not defined for $i = 180°$. For such orbits the argument `retrograde=True` of `elements.rv_to_mee` and `elements.mee_to_rv` selects a second set with $h = \cot\frac i2\cos\Omega$ and $k = \cot\frac i2\sin\Omega$.

**Relative elements.** For two spacecraft on neighbouring orbits, denoted by the subscripts 1 and 2, `elements.roe_from_states` returns the quasi-nonsingular relative elements

```math
\delta a = \frac{a_2 - a_1}{a_1}, \quad \delta\lambda = u_2 - u_1 + \Delta\Omega\cos i_1, \quad
\delta e = e_2 \binom{\cos\omega_2}{\sin\omega_2} - e_1 \binom{\cos\omega_1}{\sin\omega_1}, \quad
\delta i = \binom{i_2 - i_1}{\Delta\Omega\sin i_1} ,
\qquad\text{(9.8)}
```

where $u = \omega + M$ is the mean argument of latitude and $\Delta\Omega = \Omega_2 - \Omega_1$ ([16], table 1 and equation 3).

## 9.4 Secular perturbations due to the oblateness

The oblateness of the central body causes periodic variations of all elements and secular variations of the three angles $\Omega$, $\omega$ and $M$. This section derives the secular rates to first order in $J_2$ by averaging the perturbing potential over one revolution.

**Lagrange's planetary equations.** Let the acceleration consist of that of a point mass and of the gradient $\nabla ℛ$ of a perturbing potential $ℛ$ in km²/s². The averaged potential does not depend on $M$, because $ℛ$ is averaged over one revolution. If the perturbation is also symmetric about the third axis, it does not depend on $\Omega$. Under these two assumptions Lagrange's planetary equations are

```math
\begin{aligned}
\dot a &= 0, \qquad
\dot e = -\frac{\sqrt{1 - e^2}}{na^2 e} \frac{\partial ℛ}{\partial\omega}, \qquad
\frac{di}{dt} = \frac{\cot i}{na^2\sqrt{1 - e^2}} \frac{\partial ℛ}{\partial\omega}, \\
\dot\Omega &= \frac{1}{na^2\sqrt{1 - e^2}\,\sin i} \frac{\partial ℛ}{\partial i}, \qquad
\dot\omega = \frac{\sqrt{1 - e^2}}{na^2 e} \frac{\partial ℛ}{\partial e} - \frac{\cot i}{na^2\sqrt{1 - e^2}} \frac{\partial ℛ}{\partial i}, \\
\dot M &= n - \frac{2}{na} \frac{\partial ℛ}{\partial a} - \frac{1 - e^2}{na^2 e} \frac{\partial ℛ}{\partial e} .
\end{aligned}
\qquad\text{(9.9)}
```

They are equations 22.35 and 22.45 of [14] with $\partial ℛ/\partial M = \partial ℛ/\partial\Omega = 0$ and $\sqrt{\mu a} = na^2$. The equivalent form with the longitude of periapsis $\varpi = \omega + \Omega$ and the mean longitude at epoch is given in [3], equations 6.145 to 6.150.

**Theorem 9.1.** *Let the central body be a point mass with the additional zonal term $`J_2`$ of its gravitational potential, and let no other perturbation act on an elliptic orbit. To first order in $`J_2`$ the mean values of $`a`$, $`e`$ and $`i`$ are constant, and the secular rates of the angles are*

```math
\begin{aligned}
\dot\Omega &= -\frac32 n J_2 \left(\frac Rp\right)^2 \cos i, \qquad
\dot\omega = \frac34 n J_2 \left(\frac Rp\right)^2 (5\cos^2 i - 1), \\
\dot M &= n + \frac34 n J_2 \left(\frac Rp\right)^2 \sqrt{1 - e^2}\, (3\cos^2 i - 1) .
\end{aligned}
\qquad\text{(9.10)}
```

([4], equation 12.3.23, first-order terms; [14], equations 23.25, 23.32 and 23.35. The first two rates are also equations 4.52 and 4.53 of [1].)

*Proof.* The proof follows [14], section 23.3. By (1.38) the part of the potential with $J_2$ is $ℛ = -\mu J_2 R^2 (3s^2 - 1)/(2\lvert r \rvert^3)$, where $s = \sin i\sin(\omega + \nu)$ is the sine of the latitude. Conservation of angular momentum yields $dM = \lvert r \rvert^2\thinspace d\nu/(a^2\sqrt{1 - e^2})$. For a function $F$ of the true anomaly, the average over one revolution of the quotient $F/\lvert r \rvert^3$ is therefore, as in equation 23.22 of [14],

```math
\overline{\frac{F(\nu)}{\lvert r \rvert^3}} = \frac{1}{a^3(1 - e^2)^{3/2}}\, \frac{1}{2\pi} \int_0^{2\pi} (1 + e\cos\nu)\, F(\nu)\, d\nu .
\qquad\text{(9.11)}
```

For $F = s^2$ the term with $e\cos\nu$ integrates to zero, and the mean value of $\sin^2(\omega + \nu)$ is $\frac12$. The averaged potential is consequently ([14], equation 23.23)

```math
\overline{ℛ} = \frac{\mu J_2 R^2}{4a^3(1 - e^2)^{3/2}} (2 - 3\sin^2 i) .
\qquad\text{(9.12)}
```

It does not depend on $\omega$, so that $e$ and $i$ are constant by (9.9). Its partial derivatives are $\partial_i\overline{ℛ} = -6\sin i\cos i\thickspace \overline{ℛ}/(2 - 3\sin^2 i)$, $\partial_e\overline{ℛ} = 3e\overline{ℛ}/(1 - e^2)$ and $\partial_a\overline{ℛ} = -3\overline{ℛ}/a$. Substituting them into (9.9) yields (9.10). ∎

**Mean and osculating elements.** The osculating elements, which are computed from an instantaneous position and velocity, oscillate about the mean elements during a revolution. The transformation between both sets is available as `elements.osculating_to_brouwer_mean` and `elements.brouwer_mean_to_osculating`. It is the first-order mapping of Brouwer ([5], pp. 394–395), restricted to the terms with $J_2$, with the modification of Lyddane for small eccentricities and inclinations ([6], section 3), in the formulation of [7], equations G.296 to G.317. The mapping is singular at the critical inclinations, where $5\cos^2 i = 1$.

The neglected terms are of second order in $J_2$; in the example at the end of the chapter the variation of the mean semi-major axis along a numerically integrated orbit is about one thousandth of the variation of the osculating one. In one point the function follows [5] instead of [7]. The short-period terms of the mean anomaly and of the argument of periapsis on p. 395 of [5] contain the same bracket with the factors $-\eta^3/(4e)$ and $\eta^2/(4e)$, where $\eta = \sqrt{1 - e^2}$. Their sum, with the factor $\eta^2 e/(4(1 + \eta))$, does not vanish, and it is absent from equation G.306 of [7], which gives $M + \omega + \Omega$. The function includes this term. Without it, the mean value of the argument of periapsis has an error of the order $eJ_2$.

**Numerical comparison.** The function `orbit.propagate_numerical` integrates the same initial state numerically in the ephemeris model of [section 1.11](01-models.md#111-the-ephemeris-model). The model contains the central body with its $J_2$ term and point masses with positions from the ephemeris DE440. These are the Sun and the Moon for an orbit about the Earth, the Sun and the Earth for an orbit about the Moon, Jupiter and the Earth for an orbit about the Sun, and the Sun alone for the other central bodies.

## 9.5 Orbits with a prescribed secular rate

The secular rates (9.10) depend on $a$, $e$ and $i$ and can therefore be adjusted by the choice of the orbit. Several classes of orbits are defined by a condition on these rates.

**Sun-synchronous orbits.** The nodal rate is equal to the mean angular velocity $2\pi/Y$ of the central body about the Sun, where $Y$ is the length of its year. The orientation of the orbital plane relative to the mean Sun is then constant. Equating the first rate of (9.10) with $2\pi/Y$ yields ([14], equation 23.55)

```math
\cos i = -\frac{2\pi/Y}{\frac32 n J_2 (R/p)^2} .
\qquad\text{(9.13)}
```

For the Earth the right-hand side is negative, and therefore $i > 90°$. A Sun-synchronous orbit with the given $a$ and $e$ does not exist if the right-hand side is smaller than $-1$.

**Critical inclination.** By (9.10) the argument of periapsis has no secular variation if $\cos^2 i = \frac15$, that is for $i = 63.43°$ or $i = 116.57°$ ([14], section 23.7, p. 655). The periapsis then remains at a constant latitude.

**Theorem 9.2 (frozen orbits).** *Let the perturbing potential consist of the zonal terms $`J_2`$ and $`J_3`$, let $`e`$ be small, and let $`i`$ lie outside narrow bands about $`0°`$, $`180°`$ and the critical inclinations. To first order the mean values of $`e`$ and $`\omega`$ are both constant for*

```math
\omega = 90°, \qquad e = -\frac{J_3}{2J_2} \frac Ra \sin i ,
\qquad\text{(9.14)}
```

*where a negative value of $`e`$ corresponds to the magnitude $`\lvert e \rvert`$ with $`\omega = 270°`$.*

([14], equation 23.61, with the bands of inclination on p. 657; [4], equation 12.3.41, for both values of $\omega$.)

*Proof.* The proof follows [14], section 23.7. The part of the potential with $J_3$ is $-\mu J_3 R^3 P_3(s)/\lvert r \rvert^4$ with the Legendre polynomial $P_3(s) = (5s^3 - 3s)/2$. By the change of variable that leads to (9.11), its average requires the integral of $(1 + e\cos\nu)^2 P_3$. With $\sin^3 u = (3\sin u - \sin 3u)/4$ the only product with a non-zero mean is $2e\cos\nu\sin(\omega + \nu)$, whose mean value is $e\sin\omega$. This yields the term with $J_3$ in equation 23.58 of [14],

```math
\overline{ℛ}_3 = \frac{3\mu J_3 R^3}{2a^4(1 - e^2)^{5/2}}\, e\sin\omega \sin i \left( 1 - \tfrac54\sin^2 i \right).
\qquad\text{(9.15)}
```

By (9.9) $\dot e$ is proportional to $\cos\omega$ and vanishes at $\omega = 90°$. For small $e$ the largest contribution of (9.15) to $\dot\omega$ is $\partial_e\overline{ℛ}_3/(na^2e)$. Adding the rate (9.10), where $\frac34(5\cos^2 i - 1) = 3(1 - \frac54\sin^2 i)$, and neglecting terms of the order of $e^2$ relative to one gives ([14], equations 23.59 and 23.60)

```math
\dot\omega = 3n \left(\frac Ra\right)^2 \left( 1 - \tfrac54\sin^2 i \right) \left[ J_2 + \frac{J_3}{2e} \frac Ra \sin i\sin\omega \right] .
\qquad\text{(9.16)}
```

The bracket vanishes for (9.14). ∎

**Repeating ground tracks.** Let $\omega_b$ be the angular velocity of the rotation of the central body. Relative to the rotating body, the ascending node returns to the same longitude after the nodal day $2\pi/(\omega_b - \dot\Omega)$. The spacecraft returns to the ascending node after the nodal period $2\pi/(\dot M + \dot\omega)$. The ground track repeats after $k$ nodal revolutions in $d$ nodal days if ([14], equation 23.64)

```math
k\,(\omega_b - \dot\Omega) = d\,(\dot M + \dot\omega) .
\qquad\text{(9.17)}
```

For given $k$, $d$, $e$ and $i$ the function `orbit.repeat_ground_track` solves this equation for $a$ with Brent's method, where the rates are those of (9.10).

## 9.6 Eclipses

An eclipse occurs when the central body covers a part of the solar disc or the whole disc as seen from the spacecraft. The eclipse intervals are computed numerically in general, and for a circular orbit the duration is obtained in closed form.

The covered fraction of the solar disc is computed from the apparent radii of the Sun and the body and from the angle between their directions, as described in [section 1.13](01-models.md#113-solar-radiation-pressure-and-shadow). The function `orbit.eclipses` evaluates this fraction on a time grid along the orbit with the secular rates (9.10) and determines the entry into and the exit from the penumbra and the umbra by bisection.

The solar beta angle $\beta$ is the angle between the direction $\hat s$ of the Sun and the orbital plane, so that $\sin\beta = \hat h \cdot \hat s$, where $\hat h$ is the unit vector normal to the orbital plane.

**Theorem 9.3.** *Consider a circular orbit of radius $`a`$ and period $`P`$ about a spherical body of radius $`R`$ with a cylindrical shadow, and let the direction of the Sun be constant during one revolution. There is no eclipse if $`\sin\lvert\beta\rvert \ge R/a`$. Otherwise the duration of the eclipse is*

```math
t = \frac P\pi \arccos\frac{\sqrt{a^2 - R^2}}{a\cos\beta} .
\qquad\text{(9.18)}
```

([4], equations 14.1.3 and 14.1.4.)

*Proof.* Let $\theta$ be the angle in the orbital plane measured from the point farthest from the Sun, and let $\psi$ be the angle between the position of the spacecraft and the axis of the shadow. Then $\cos\psi = \cos\beta\cos\theta$. The spacecraft is in the shadow if $\cos\psi > 0$ and $a\sin\psi < R$, that is if $\cos\psi > \sqrt{1 - R^2/a^2}$. This condition holds for $\lvert\theta\rvert$ smaller than the arccosine in (9.18). The fraction of the period spent in the shadow is this angle divided by $\pi$. ∎

## 9.7 Visibility

Whether a spacecraft is visible from a station on the surface depends on its elevation above the horizon of the station. From the elevation follow the region on the surface from which the spacecraft is visible and the intervals of access.

Consider a station at the position $r_s$ with the unit vector $\hat u$ along the local vertical, which is the radial direction in the spherical model used here. The elevation $\varepsilon$ is the angle of the line of sight above the plane perpendicular to $\hat u$. The third component of equation 5.58 in [1] yields, for a spacecraft at the position $r$,

```math
\sin\varepsilon = \frac{(r - r_s) \cdot \hat u}{\lvert r - r_s \rvert} .
\qquad\text{(9.19)}
```

**Theorem 9.4.** *Consider a spherical body of radius $`R`$ and a spacecraft at the altitude $`h`$ above its surface. The elevation of the spacecraft at a station on the surface is at least $`\varepsilon`$ if the central angle between the station and the spacecraft does not exceed*

```math
\lambda = \arccos\left( \frac{R\cos\varepsilon}{R + h} \right) - \varepsilon .
\qquad\text{(9.20)}
```

([17], equations 32 to 34.)

*Proof.* In the triangle formed by the centre of the body, the station and the spacecraft, the angle at the station is $90° + \varepsilon$ and the angle at the spacecraft is $90° - \varepsilon - \lambda$. The law of sines gives $R/\cos(\varepsilon + \lambda) = (R + h)/\cos\varepsilon$, which is (9.20). For a constant altitude the elevation decreases as the central angle increases. ∎

**Access intervals.** In the module `coverage` every condition is described by a function $g_k(t)$ that is non-negative when the condition is satisfied. Examples are the elevation above a limit, the angle from the axis of an instrument, a line of sight that is not blocked by a body, and illumination by the Sun. Access exists where $\min_k g_k \ge 0$. The function `coverage.access_windows` determines the changes of sign on a time grid and refines them with Brent's method. An interval shorter than the step of the grid can remain undetected.

**Waiting time.** Let $\Delta_j$ be the durations of the intervals without access within a time span of the length $D$. For a request at a uniformly distributed random time, `coverage.metrics` returns the mean waiting time until the next access. The distribution of the residual waiting time of a request that falls into such an interval is given in [18], equation 16. Its mean value is $\sum_j\Delta_j^2/(2\sum_j\Delta_j)$, and multiplication by the fraction $\sum_j\Delta_j/D$ of the time without access gives

```math
\overline w = \frac1D \sum_j \int_0^{\Delta_j} (\Delta_j - \tau)\, d\tau = \frac{1}{2D} \sum_j \Delta_j^2 .
\qquad\text{(9.21)}
```

The interval after the last access is terminated at the end of the time span.

## 9.8 Orbital manoeuvres

An impulsive manoeuvre changes the velocity at a fixed position, so that the orbits before and after it intersect at the position of the manoeuvre. The total $\Delta v$ of the usual changes of a two-body orbit follows from this property and from the energy equation. Velocities are in km/s.

**Single manoeuvre.** Consider a manoeuvre that changes the magnitude of the velocity from $v_a$ to $v_b$ and its direction by the angle $\Delta i$. By the law of cosines ([1], equation 6.21)

```math
\Delta v = \sqrt{v_a^2 + v_b^2 - 2v_a v_b\cos\Delta i} .
\qquad\text{(9.22)}
```

If the magnitude $v$ does not change, the expression reduces to $\Delta v = 2v\sin(\Delta i/2)$ ([1], equation 6.23).

**Hohmann transfer.** The transfer between two coplanar circular orbits of the radii $r_1 < r_2$ is one half of an ellipse with the semi-major axis $a = (r_1 + r_2)/2$ that is tangent to both circles. With $v^2 = \mu(2/r - 1/a)$ at the periapsis and at the apoapsis, the two manoeuvres and the time of flight are ([4], equations 8.3.2, 8.3.3 and 8.3.6)

```math
\Delta v_1 = \sqrt{\mu\left(\frac{2}{r_1} - \frac1a\right)} - \sqrt{\frac{\mu}{r_1}}, \qquad
\Delta v_2 = \sqrt{\frac{\mu}{r_2}} - \sqrt{\mu\left(\frac{2}{r_2} - \frac1a\right)}, \qquad
t = \pi\sqrt{\frac{a^3}{\mu}} .
\qquad\text{(9.23)}
```

For $r_1 > r_2$ both differences are negative, which corresponds to manoeuvres against the direction of motion, and their magnitudes are added.

**Bi-elliptic transfer.** The bi-elliptic transfer consists of two half ellipses with a common apoapsis at the distance $r_b > r_2$ and requires three manoeuvres. For $r_2/r_1 > 15.58$ its total $\Delta v$ is smaller than that of the Hohmann transfer for every $r_b > r_2$, and for $r_2/r_1 < 11.94$ it is larger for every $r_b$. Between these ratios it is smaller only if $r_b$ is sufficiently large ([1], section 6.4, p. 308). The limits 11.939 and 15.582 are given in [14], pp. 298–299. The same values result from the functions `orbit.hohmann` and `orbit.bielliptic`.

**Transfer with a change of the plane.** The function `orbit.hohmann_with_plane_change` divides the angle $\Delta i$ between the two manoeuvres of the Hohmann transfer such that the sum of the two terms (9.22) is minimal. A difference $\Delta\Omega$ of the ascending nodes can also be removed without a manoeuvre out of the plane, if the spacecraft waits on an orbit with a different nodal rate. By (9.10) the waiting time is $\Delta\Omega/\lvert\dot\Omega_1 - \dot\Omega_2\rvert$. For a transfer with continuous low thrust the total $\Delta v$ is (8.3).

**Launch.** Let $\varphi$ be the latitude of the launch site and $A$ the azimuth of the inertial velocity at the insertion into the orbit, measured clockwise from north. The component of the angular momentum along the pole is the fraction $\cos\varphi\sin A$ of its magnitude, and by (9.4) this fraction is $\cos i$. Hence ([1], equation 6.24)

```math
\sin A = \frac{\cos i}{\cos\varphi} ,
\qquad\text{(9.24)}
```

which requires $\lvert\varphi\rvert \le i \le 180° - \lvert\varphi\rvert$ for a direct launch ([14], p. 383). The function `orbit.rotation_assisted_azimuth` subtracts the velocity of the ground, which is proportional to $\cos\varphi$ ([1], p. 336), from the inertial velocity. The function `orbit.launch_windows` determines the epochs at which the launch site lies in the orbital plane.

## 9.9 Relative motion

During a rendezvous or a formation flight the quantity of interest is the motion of one spacecraft relative to another. If the first spacecraft moves on a circular orbit and the distance is small compared with the orbital radius, the equations of the relative motion are linear with constant coefficients and can be solved in closed form.

Let $n$ be the mean motion of the circular orbit. Let $x$, $y$ and $z$ be the coordinates of the second spacecraft in the rotating frame of the first one, along the radius vector, along the direction of motion and along the normal of the orbital plane. To first order in the distance the equations of motion are ([1], equations 7.38a to 7.38c)

```math
\ddot x - 2n\dot y - 3n^2x = 0, \qquad \ddot y + 2n\dot x = 0, \qquad \ddot z + n^2z = 0 .
\qquad\text{(9.25)}
```

They are named after Clohessy and Wiltshire [8]. In units with $n = 1$ they are the equations (1.56) of Hill's problem without the attraction of the smaller primary ([section 1.15](01-models.md#115-hills-problem)).

The system is linear with constant coefficients and has a solution in closed form. Integration of the second equation yields $\dot y + 2nx = \dot y_0 + 2nx_0$, where the subscript 0 denotes initial values. Substituting this integral into the first equation gives $\ddot x + n^2x = 2n(\dot y_0 + 2nx_0)$, the equation of a harmonic oscillator with a constant forcing term. The solution is ([1], equations 7.49 to 7.51)

```math
\begin{aligned}
x &= (4 - 3c)\,x_0 + \frac sn\, \dot x_0 + \frac{2(1 - c)}{n}\, \dot y_0, \\
y &= 6(s - nt)\,x_0 + y_0 - \frac{2(1 - c)}{n}\, \dot x_0 + \frac{4s - 3nt}{n}\, \dot y_0, \\
z &= c\,z_0 + \frac sn\, \dot z_0 , \qquad c = \cos nt, \quad s = \sin nt .
\end{aligned}
\qquad\text{(9.26)}
```

The coordinate $y$ contains the secular term $-3(2nx_0 + \dot y_0)t$. The relative motion is therefore bounded in this approximation only if $\dot y_0 = -2nx_0$.

**Implementation.** The function `orbit.cw_propagate` evaluates (9.26). The function `orbit.relative_motion` compares this linear solution with the difference of two Keplerian orbits.

## 9.10 Gravity and motion near small bodies

The gravity field of an asteroid, a comet or a small moon can deviate strongly from that of a point mass. Three models for bodies of irregular shape are described, followed by two non-gravitational effects. In the following, $\sigma$ is the constant density of the body and $G$ the gravitational constant. The functions return the acceleration at a point outside the body.

**Point masses.** The function `proximity.mascon_gravity` represents the body by point masses with the gravitational parameters $\mu_j$ at the positions $r_j$. The acceleration is the sum of $-\mu_j(r - r_j)/\lvert r - r_j \rvert^3$ over all points.

**Ellipsoid.** Let $a_1, a_2, a_3$ be the semi-axes of a homogeneous ellipsoid, $x_k$ the coordinates along these axes, $\mu$ its gravitational parameter and $\Delta(s) = \sqrt{(a_1^2 + s)(a_2^2 + s)(a_3^2 + s)}$. For a point outside the ellipsoid let $\lambda > 0$ be the solution of $\sum_k x_k^2/(a_k^2 + \lambda) = 1$. For a point inside let $\lambda = 0$.

**Theorem 9.5.** *The gravitational potential of a homogeneous ellipsoid and the components of the acceleration are*

```math
U = \frac{3\mu}{4} \int_\lambda^\infty \left( 1 - \sum_k \frac{x_k^2}{a_k^2 + s} \right) \frac{ds}{\Delta(s)}, \qquad
\ddot x_k = -\frac{3\mu}{2}\, x_k \int_\lambda^\infty \frac{ds}{(a_k^2 + s)\,\Delta(s)} .
\qquad\text{(9.27)}
```

([19], equations 1 to 4 and 6 to 8, where the integration variable is $l = s - \lambda$ and the terms of the bracket have the opposite sign.)

*Proof of the second expression.* The components of the acceleration are the partial derivatives of the potential, which is taken from [19]. The derivative of the lower limit of the integral does not contribute, because the bracket vanishes at $s = \lambda$ outside the ellipsoid and $\lambda$ is constant inside. Differentiation of the integrand yields the second expression. ∎

For the numerical evaluation the integral of the second expression is written as $\frac23$ of Carlson's elliptic integral $R_D$ with the arguments $a_j^2 + \lambda$, where that of the axis $k$ is the last one ([9], equation 19.16.5). The function `proximity.triaxial_ellipsoid_accel` uses this form.

**Polyhedron.** Let the surface of a homogeneous body consist of plane triangles $f$ with the outward unit normals $\hat n_f$. For a given field point let $q$ be the vector from this point to a point of the body, $q_f$ the vector to an arbitrary point of the face $f$, and $q_e$ the vector to an arbitrary point of the edge $e$. For an edge of the face $f$, the unit vector $\hat\nu_{fe}$ lies in the plane of the face, is perpendicular to the edge and is directed out of the face.

**Theorem 9.6 (Werner and Scheeres [10]).** *The gravitational potential of a homogeneous polyhedron and the acceleration are*

```math
U = \frac{G\sigma}{2} \sum_f (\hat n_f \cdot q_f) \left[ \sum_{e \in f} (\hat\nu_{fe} \cdot q_e) L_e - (\hat n_f \cdot q_f)\, \omega_f \right], \qquad
\ddot r = -G\sigma \sum_f \hat n_f \left[ \sum_{e \in f} (\hat\nu_{fe} \cdot q_e) L_e - (\hat n_f \cdot q_f)\, \omega_f \right],
\qquad\text{(9.28)}
```

*where $`L_e = \ln\frac{q_1 + q_2 + l}{q_1 + q_2 - l}`$ for an edge of the length $`l`$ with end points at the distances $`q_1`$ and $`q_2`$, and $`\omega_f`$ is the solid angle of the face as seen from the field point, with the sign of $`\hat n_f \cdot q_f`$.*

([10], equations 7, 10 and 15, where the sums are ordered by edges and faces and the products of the normals are written as dyads.)

*Proof.* The proof follows [10], sections 2.1 and 2.2. The identity $\nabla_q \cdot (q/\lvert q \rvert) = 2/\lvert q \rvert$ and Gauss's theorem convert the volume integrals into integrals over the faces ([10], equations 1 and 2 for the potential):

```math
U = G\sigma \int \frac{dV}{\lvert q \rvert} = \frac{G\sigma}{2} \sum_f (\hat n_f \cdot q_f) \int_f \frac{dS}{\lvert q \rvert}, \qquad
\ddot r = -G\sigma \int \nabla_q \frac{1}{\lvert q \rvert}\, dV = -G\sigma \sum_f \hat n_f \int_f \frac{dS}{\lvert q \rvert} .
\qquad\text{(9.29)}
```

Here $\hat n_f \cdot q$ is constant on a face and has been taken out of the integral. In the plane of the face let $w$ be the vector from the foot of the perpendicular through the field point, and let $\eta = \hat n_f \cdot q_f$, so that $\lvert q \rvert^2 = \lvert w \rvert^2 + \eta^2$. The divergence theorem in the plane yields ([10], equations 3 to 8)

```math
\nabla_w \cdot \frac{w}{\lvert q \rvert} = \frac{2}{\lvert q \rvert} - \frac{\lvert w \rvert^2}{\lvert q \rvert^3} = \frac{1}{\lvert q \rvert} + \frac{\eta^2}{\lvert q \rvert^3}
\quad\Rightarrow\quad
\int_f \frac{dS}{\lvert q \rvert} = \sum_{e \in f} (\hat\nu_{fe} \cdot q_e) \int_e \frac{dl}{\lvert q \rvert} - \eta \int_f \frac{\eta\, dS}{\lvert q \rvert^3} .
\qquad\text{(9.30)}
```

The first integral on the right-hand side is $L_e$, and the second one is the solid angle $\omega_f$. Substituting (9.30) into (9.29) gives (9.28). ∎

The solid angle of a triangle whose corners have the position vectors $q_1$, $q_2$ and $q_3$ relative to the field point is ([10], equation 27; the formula is due to Van Oosterom and Strackee [11])

```math
\tan\frac{\omega_f}{2} = \frac{q_1 \cdot (q_2 \times q_3)}{\lvert q_1 \rvert\lvert q_2 \rvert\lvert q_3 \rvert + \lvert q_1 \rvert\, q_2 \cdot q_3 + \lvert q_2 \rvert\, q_3 \cdot q_1 + \lvert q_3 \rvert\, q_1 \cdot q_2} .
\qquad\text{(9.31)}
```

The sum of all $\omega_f$ is $4\pi$ for a field point inside the body and 0 outside ([10], equation 17). The function `proximity.polyhedron_gravity` returns this sum as a check of the position and of the orientation of the faces.

The function `proximity.load_shape_model(name)` loads one of the shape models included in the package. The function `proximity.surface_slope_and_geopotential` adds the centrifugal acceleration of the rotating body and returns the slope and the geopotential of every face. The slope is the angle between the total acceleration and the inward normal ([20], section 3.2). It is zero where the acceleration is perpendicular to the surface.

**Comets.** The outgassing of a comet causes a non-gravitational acceleration. In the model of Marsden, Sekanina and Yeomans ([12], equations 1 and 5) it is

```math
\ddot r_{ng} = g(\lvert r \rvert) \left( A_1\hat r + A_2\hat t + A_3\hat n \right), \qquad
g = \alpha \left( \frac{\lvert r \rvert}{r_0} \right)^{-m} \left[ 1 + \left( \frac{\lvert r \rvert}{r_0} \right)^{n'} \right]^{-k} ,
\qquad\text{(9.32)}
```

where $r$ is the heliocentric position, $\hat r$, $\hat t$ and $\hat n$ are the radial, transverse and normal unit vectors, and the parameters $A_1$, $A_2$ and $A_3$ are in au/day². The constants are $r_0 = 2.808$ au, $m = 2.15$, $n' = 5.093$, $k = 4.6142$ and $\alpha = 0.1112620426$, the default values of JPL Horizons [13] and of the function `proximity.marsden_nongrav_accel`, for which $g = 1$ at 1 au.

**Yarkovsky effect.** The function `proximity.yarkovsky_dadt` estimates the secular drift of the semi-major axis caused by the anisotropic thermal emission of a rotating asteroid. A reference value of $1.9 \cdot 10^{-3}$ au/Myr, for the diameter 0.49 km, the density 1190 kg/m³ and the semi-major axis 1.126 au of the asteroid (101955) Bennu and for zero eccentricity and obliquity, is scaled with the inverse diameter, the inverse density, the factor $1/(1 - e^2)$ and the cosine of the obliquity. These four factors also occur in the scaling formula of [21], section 4.1, p. 21. The dependence on the semi-major axis is $a^{-2}$, which is described as typical of the effect in [22], p. 341, whereas the formula of [21] contains $a^{-1/2}$. Thermal properties are not modelled, and the result is an order of magnitude.

## 9.11 Drag and the geostationary orbit

Two slow changes of an orbit about the Earth are of practical importance: the orbital decay caused by atmospheric drag and the longitude drift of a geostationary satellite caused by the ellipticity of the equator.

**Drag.** The deceleration by drag is $\frac12\varrho Bv^2$, where $\varrho$ is the density of the atmosphere and $B = c_DA/m$ is formed from the drag coefficient $c_D$, the cross-sectional area $A$ and the mass $m$ ([14], equation 21.46). On a nearly circular orbit the specific energy $ℰ = -\mu/(2a)$ changes at the rate $\dot{ℰ} = -\frac12\varrho Bv^3$. With $v^2 = \mu/a$ this yields the rate of the semi-major axis and, by separation of the variables, the time ([4], equations 12.7.11 and 12.7.13)

```math
\dot a = -\varrho(a)\, B\, \sqrt{\mu a} , \qquad t = \int \frac{da}{\varrho B\sqrt{\mu a}} .
\qquad\text{(9.33)}
```

The time of decay from a larger to a smaller value of $a$ is the integral between these two limits. The function `orbit.decay` evaluates it numerically with a density that is a piecewise exponential function of the altitude. The table of this function does not depend on the solar activity. Above an altitude of 300 km the solar activity is the largest source of variation of the density, and above 500 km the density at maximum activity can exceed that at minimum activity by a factor of more than 200 ([14], pp. 536–538). The computed lifetime is therefore an estimate.

**Geostationary orbit.** The equator of the Earth is slightly elliptic, which is represented by the coefficient $J_{22}$ and the longitude $\lambda_{22}$ of the corresponding term of the gravitational potential. In the equatorial plane this term is $3\mu R^2J_{22}\cos 2(\lambda - \lambda_{22})/r^3$, where $\lambda$ is the geographic longitude. Its transverse acceleration at $r = a$ is ([14], equations 20.9 and 20.10)

```math
f_t = -\frac{6\mu R^2J_{22}}{a^4} \sin 2(\lambda - \lambda_{22}) .
\qquad\text{(9.34)}
```

A constant transverse acceleration $f_t$ changes the semi-major axis at the rate $2f_t/n$ and the mean motion at the rate $-3f_t/a$. The corresponding secular displacement along the orbit is $-\frac32f_tt^2$ ([14], equation 21.97). Substituting (9.34) into $\ddot\lambda = -3f_t/a$ gives

```math
\ddot\lambda = 18n^2J_{22} \left( \frac Ra \right)^2 \sin 2(\lambda - \lambda_{22}) .
\qquad\text{(9.35)}
```

The longitudes $\lambda_{22} \pm 90°$ are stable equilibrium points of this equation ([14], p. 582).

**Implementation.** The function `orbit.geo_east_west` returns (9.35) and the $\Delta v$ per unit of time that is required to maintain the longitude, $\lvert f_t \rvert = a\lvert\ddot\lambda\rvert/3$. The function `orbit.geo_inclination_drift` integrates the orbit numerically in the ephemeris model with the Sun, the Moon and the $J_2$ term of the Earth, and returns the change of the inclination vector per year.

## 9.12 Functions

| Name | Meaning |
| --- | --- |
| `orbit.Body.get(name, et)` | constants and equator of a body |
| `orbit.Elements(a, e, i, raan, argp, nu)`, `Elements.from_state`, `Elements.from_rp_ra`, `Elements.from_period` | angles in rad, lengths in km; `state(mu)` |
| `orbit.coe2rv`, `orbit.rv2coe`, `orbit.derived` | section 9.1 |
| `elements.convert`, `elements.jacobian`, `elements.roe_from_states`, `elements.deputy_state_from_roe` | section 9.3 |
| `orbit.secular_rates`, `orbit.states_analytic`, `orbit.propagate_numerical`, `elements.osculating_to_brouwer_mean`, `elements.brouwer_mean_to_osculating` | section 9.4 |
| `orbit.sso_inclination`, `orbit.frozen_eccentricity`, `orbit.repeat_ground_track`, `orbit.ground_track` | section 9.5 |
| `orbit.eclipses`, `orbit.eclipse_season`, `orbit.beta_angle`, `orbit.cylindrical_eclipse_minutes` | section 9.6 |
| `orbit.passes`, `orbit.elevation`, `orbit.visibility_circle`, `coverage.access_windows`, `coverage.metrics`, `coverage.grid_coverage` | section 9.7 |
| `orbit.hohmann`, `orbit.bielliptic`, `orbit.plane_change`, `orbit.combined_burn`, `orbit.hohmann_with_plane_change`, `orbit.transfer_summary`, `orbit.launch_azimuth`, `orbit.launch_windows` | section 9.8 |
| `orbit.cw_propagate`, `orbit.relative_ric`, `orbit.relative_motion` | section 9.9 |
| `proximity.mascon_gravity`, `proximity.triaxial_ellipsoid_accel`, `proximity.polyhedron_gravity`, `proximity.load_shape_model`, `proximity.marsden_nongrav_accel` | section 9.10 |
| `orbit.decay`, `orbit.density`, `orbit.geo_east_west`, `orbit.geo_inclination_drift` | section 9.11 |
| `orbit.covariance_ric` | uncertainty of the position along the orbit, with [chapter 2](02-propagation.md) |
| `orbit.parse_tle` | elements of a two-line set; not a replacement of SGP4 |

```python
import numpy as np
from halo import elements, orbit, proximity
from halo.models import EphemerisNBody
from halo.propagate import propagate

E = orbit.Body.get("EARTH")

# Theorem 9.1 and the mean elements against an integrated orbit with J2 only
c = np.array([12000.0, 0.3, 1.4, 1.0, 2.0, 1.0])
m = EphemerisNBody(center="EARTH", bodies=("SUN",), et_ref=0.0, lstar=E.R, span=(-1.0, 2.0), eps=0.0,
                   j2=E.J2, j2_radius=E.R_ref, pole=(0.0, 0.0, 1.0))
t = np.linspace(0.0, 3 * 2 * np.pi * np.sqrt(c[0]**3 / E.mu), 241)
s = propagate(m, m.from_dim(elements.coe_to_rv(c, E.mu)), 0.0, float(m.tau(t[-1])), t_eval=m.tau(t), rtol=1e-12, atol=1e-12)
osc, mean = [], []
for x in s.x:
    q = elements.rv_to_coe(m.to_dim(x), E.mu)
    q[5] = orbit.true_to_mean(q[5], q[1])
    osc.append(q)
    mean.append(elements.osculating_to_brouwer_mean(q, E.J2, E.R_ref))
osc, mean = np.array(osc), np.array(mean)
print("range of a [km]: osculating", round(np.ptp(osc[:, 0]), 3), " mean", round(np.ptp(mean[:, 0]), 3))
rate = np.polyfit(t, np.unwrap(mean[:, 3]), 1)[0]
print("rate of the node [rad/s]: measured", rate, " (9.10)", orbit.secular_rates(*mean[:, :3].mean(0), E)[0])

# Theorem 9.6 for a polyhedron close to a sphere, and the ellipsoid with equal axes
v, f = proximity.icosphere_mesh(1.0, 3)
p = np.array([1.5, 0.7, -0.4])
g = proximity.polyhedron_gravity(p, v, f, 2000.0)
mu = proximity.G_KM * 2000e9 * g["volume_km3"]
print("polyhedron", g["accel"])
print("sphere    ", -mu * p / np.linalg.norm(p)**3)
print("ellipsoid ", proximity.triaxial_ellipsoid_accel(p, mu, 1.0, 1.0, 1.0))
```

## Sources

1. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014).
2. M. J. H. Walker, B. Ireland and J. Owens, *A set of modified equinoctial orbit elements*, Celestial Mechanics 36, 409–419 (1985).
3. C. D. Murray and S. F. Dermott, *Solar System Dynamics*, Cambridge University Press (2000), section 6.8.
4. U. Walter, *Astronautics: The Physics of Space Flight*, 3rd ed., Springer (2018), chapters 8, 12 and 14.
5. D. Brouwer, *Solution of the problem of artificial satellite theory without drag*, The Astronomical Journal 64, 378–397 (1959).
6. R. H. Lyddane, *Small eccentricities or inclinations in the Brouwer theory of the artificial satellite*, The Astronomical Journal 68, 555–558 (1963).
7. H. Schaub and J. L. Junkins, *Analytical Mechanics of Aerospace Systems* (2002), appendix G.
8. W. H. Clohessy and R. S. Wiltshire, *Terminal guidance system for satellite rendezvous*, Journal of the Aerospace Sciences 27, 653–658 (1960).†
9. NIST Digital Library of Mathematical Functions, [section 19.16](https://dlmf.nist.gov/19.16).
10. R. A. Werner and D. J. Scheeres, *Exterior gravitation of a polyhedron derived and compared with harmonic and mascon gravitation representations of asteroid 4769 Castalia*, Celestial Mechanics and Dynamical Astronomy 65, 313–344 (1996).
11. A. Van Oosterom and J. Strackee, *The solid angle of a plane triangle*, IEEE Transactions on Biomedical Engineering BME-30, 125–126 (1983).†
12. B. G. Marsden, Z. Sekanina and D. K. Yeomans, *Comets and nongravitational forces. V*, The Astronomical Journal 78, 211–225 (1973).
13. JPL Horizons, [manual](https://ssd.jpl.nasa.gov/horizons/manual.html), constants of the model for comets.
14. K. F. Wakker, *Fundamentals of Astrodynamics*, Delft University of Technology (2015), ISBN 978-94-6186-419-2.
15. M. Gupta and K. J. DeMars, *Cislunar State and Uncertainty Propagation via the Modified Generalized Equinoctial Orbital Elements*, [arXiv:2603.20110](https://arxiv.org/abs/2603.20110) (2026).
16. Y. Takubo and S. D'Amico, *Unified Relative Orbital Element Framework for Eccentric Formation Flying*, [arXiv:2610.09379](https://arxiv.org/abs/2610.09379) (2026).
17. S. Jeon and S.-Y. Park, *Communication Constellation Design of Minimum Number of Satellites with Continuous Coverage and Inter-Satellite Link*, paper AAS 25-254, [arXiv:2410.03354](https://arxiv.org/abs/2410.03354) (2025).
18. L. Rombouts, J. Famaey and R. Sanchez-Vital, *LEO Constellation Analysis for Satellite IoT: An Analysis of Coverage Gaps and Retransmissions*, [arXiv:2610.41440](https://arxiv.org/abs/2610.41440) (2026).
19. N. Pushparaj, N. Baresi and Y. Kawakatsu, *Transfers and orbital maintenance of spatial retrograde orbits for Phobos exploration*, Acta Astronautica 189, 452–464 (2021).
20. D. J. Scheeres, S. Van wal, Z. Olikara and N. Baresi, *Dynamics in the Phobos environment*, Advances in Space Research 63, 476–495 (2019).
21. F. Spoto, A. Milani and Z. Knežević, *Asteroid family ages*, [arXiv:1504.05461](https://arxiv.org/abs/1504.05461) (2015).
22. M. Ćuk, A. A. Christou and D. P. Hamilton, *Yarkovsky-driven spreading of the Eureka family of Mars Trojans*, Icarus 252, 339–346 (2015).

Works marked † could not be opened. They are named for credit, and the equations are cited from another source.
