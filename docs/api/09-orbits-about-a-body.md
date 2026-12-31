# 9. Orbits about a body

This chapter treats orbits about one body: the elements, the slow changes caused by the oblateness, eclipses, visibility, changes of the orbit, relative motion, drag and the gravity of irregular small bodies. The modules are [`orbit`](../../src/halo/orbit.py), [`elements`](../../src/halo/elements.py), [`coverage`](../../src/halo/coverage.py) and [`proximity`](../../src/halo/proximity.py). Numbers in square brackets refer to the sources at the end.

**Contents**

- [9.1 Elements and state](#91-elements-and-state)
- [9.2 Position and time](#92-position-and-time)
- [9.3 Other sets of elements](#93-other-sets-of-elements)
- [9.4 The slow change of an orbit by the oblateness](#94-the-slow-change-of-an-orbit-by-the-oblateness)
- [9.5 Orbits with a special rate](#95-orbits-with-a-special-rate)
- [9.6 Eclipses](#96-eclipses)
- [9.7 Visibility](#97-visibility)
- [9.8 Changes of an orbit](#98-changes-of-an-orbit)
- [9.9 Relative motion](#99-relative-motion)
- [9.10 Small bodies](#910-small-bodies)
- [9.11 Drag and the geostationary orbit](#911-drag-and-the-geostationary-orbit)
- [9.12 Functions](#912-functions)
- [Sources](#sources)

In this chapter $\mu$ is the gravitational parameter of the central body, $R$ its equatorial radius, $n = \sqrt{\mu/a^3}$ the mean motion and $p = a(1 - e^2)$. The elements are the semi-major axis $a$, the eccentricity $e$, the inclination $i$, the direction of the ascending node $\Omega$, the argument of the closest point $\omega$ and the true anomaly $\nu$. They refer to the equator of the central body, and for the Sun to the ecliptic of the year 2000.

## 9.1 Elements and state

In the plane of the orbit, with the first axis towards the closest point,

```math
r = \frac{p}{1 + e\cos\nu} \begin{pmatrix} \cos\nu \\ \sin\nu \\ 0 \end{pmatrix}, \qquad
v = \sqrt{\frac\mu p} \begin{pmatrix} -\sin\nu \\ e + \cos\nu \\ 0 \end{pmatrix} .
\qquad\text{(9.1)}
```

The first equation is the conic. The second follows from $\lvert r \rvert^2\dot\nu = h = \sqrt{\mu p}$ by differentiation of the first. The axes of the orbit are obtained from those of the equator by turning about the third axis by $\Omega$, about the new first axis by $i$ and about the new third axis by $\omega$. Both vectors are therefore multiplied by

```math
Q = \left[ R_3(\omega)\, R_1(i)\, R_3(\Omega) \right]^{\mathsf T} ,
\qquad\text{(9.2)}
```

where $R_1$ and $R_3$ are the matrices of [section 10.1](10-frames-and-time.md#101-rotations) ([1], equations 4.45 to 4.47).

In the other direction, with $h = r \times v$, the vector $N = k \times h$ towards the node and the vector

```math
e = \frac{v \times h}{\mu} - \frac{r}{\lvert r \rvert}
\qquad\text{(9.3)}
```

towards the closest point, whose length is the eccentricity, the elements are

```math
\cos i = \frac{h_z}{\lvert h \rvert}, \qquad a = \left( \frac{2}{\lvert r \rvert} - \frac{\lvert v \rvert^2}{\mu} \right)^{-1} ,
\qquad\text{(9.4)}
```

and $\Omega$, $\omega$ and $\nu$ are the angles from the first axis to $N$, from $N$ to $e$ and from $e$ to $r$. These are the definitions of [1], section 4.4. Halo computes the three angles with the two-argument arctangent, which has no loss of accuracy near 0 and 180°. For $i = 0$ the node is set to $\Omega = 0$, and for $e = 0$ $\omega = 0$.

## 9.2 Position and time

The mean anomaly $M$ grows with the constant rate $n$. With the eccentric anomaly $E$,

```math
M = E - e\sin E, \qquad \tan\frac\nu2 = \sqrt{\frac{1 + e}{1 - e}}\, \tan\frac E2 .
\qquad\text{(9.5)}
```

`orbit.mean_to_ecc` solves the first equation with Newton's method. The solution for all types of conics from a position and a velocity is in [section 2.4](02-propagation.md#24-two-bodies-in-closed-form).

## 9.3 Other sets of elements

`elements.convert(state, src, dst, mu)` changes between the following sets, and `elements.jacobian` gives the matrix of derivatives.

| Name | Elements |
| --- | --- |
| `cartesian` | $x, y, z, \dot x, \dot y, \dot z$ |
| `keplerian` | $a, e, i, \Omega, \omega, \nu$ |
| `mee` | $p,\ f = e\cos(\omega + \Omega),\ g = e\sin(\omega + \Omega),\ h = \tan\frac i2 \cos\Omega,\ k = \tan\frac i2\sin\Omega,\ L = \Omega + \omega + \nu$ [2] |
| `delaunay` | $M,\ \omega,\ \Omega,\ L = \sqrt{\mu a},\ G = L\sqrt{1 - e^2},\ H = G\cos i$ |
| `spherical` | distance, right ascension, declination, speed, angle of the velocity above the horizon, azimuth |
| `cylindrical` | $\rho, \phi, z$ and the components of the velocity |

The set `mee` has no singularity at $e = 0$ and $i = 0$. With $\ell = 1 + f\cos L + g\sin L$ the state is

```math
r = \frac p\ell \left( \cos L\, \hat f + \sin L\, \hat g \right), \qquad
v = \sqrt{\frac\mu p} \left[ -(g + \sin L)\, \hat f + (f + \cos L)\, \hat g \right] ,
\qquad\text{(9.6)}
```

```math
\hat f = \frac{1}{1 + h^2 + k^2} \begin{pmatrix} 1 + h^2 - k^2 \\ 2hk \\ -2k \end{pmatrix}, \qquad
\hat g = \frac{1}{1 + h^2 + k^2} \begin{pmatrix} 2hk \\ 1 - h^2 + k^2 \\ 2h \end{pmatrix} .
\qquad\text{(9.7)}
```

This is (9.1) written with the angle $L$. The vectors $\hat f$ and $\hat g$ are the first two axes after a rotation of the equator by $i$ about the line of the node, and $\hat f$ lies at the angle $-\Omega$ from the node.

For two spacecraft near each other `elements.roe_from_states` uses the relative elements

```math
\delta a = \frac{a_2 - a_1}{a_1}, \quad \delta\lambda = u_2 - u_1 + \Delta\Omega\cos i_1, \quad
\delta e = e_2 \binom{\cos\omega_2}{\sin\omega_2} - e_1 \binom{\cos\omega_1}{\sin\omega_1}, \quad
\delta i = \binom{i_2 - i_1}{\Delta\Omega\sin i_1} ,
\qquad\text{(9.8)}
```

with $u = \omega + M$ and $\Delta\Omega = \Omega_2 - \Omega_1$.

## 9.4 The slow change of an orbit by the oblateness

With the acceleration $\nabla\mathcal R$ in addition to that of a point mass, and an $\mathcal R$ that is averaged over one revolution, $\mathcal R$ no longer depends on $M$. If the perturbation is also symmetric about the third axis, it does not depend on $\Omega$ either, and Lagrange's equations are

```math
\begin{aligned}
\dot a &= 0, \qquad
\dot e = -\frac{\sqrt{1 - e^2}}{na^2 e} \frac{\partial\mathcal R}{\partial\omega}, \qquad
\frac{di}{dt} = \frac{\cot i}{na^2\sqrt{1 - e^2}} \frac{\partial\mathcal R}{\partial\omega}, \\
\dot\Omega &= \frac{1}{na^2\sqrt{1 - e^2}\,\sin i} \frac{\partial\mathcal R}{\partial i}, \qquad
\dot\omega = \frac{\sqrt{1 - e^2}}{na^2 e} \frac{\partial\mathcal R}{\partial e} - \frac{\cot i}{na^2\sqrt{1 - e^2}} \frac{\partial\mathcal R}{\partial i}, \\
\dot M &= n - \frac{2}{na} \frac{\partial\mathcal R}{\partial a} - \frac{1 - e^2}{na^2 e} \frac{\partial\mathcal R}{\partial e} .
\end{aligned}
\qquad\text{(9.9)}
```

They follow from [3], equations 6.145 to 6.150, by $\omega = \varpi - \Omega$ and $M = nt + \epsilon - \varpi$.

**Theorem 9.1.** *To first order in $J_2$ the oblateness leaves the mean values of $a$, $e$ and $i$ constant and changes the angles at the rates*

```math
\begin{aligned}
\dot\Omega &= -\frac32 n J_2 \left(\frac Rp\right)^2 \cos i, \qquad
\dot\omega = \frac34 n J_2 \left(\frac Rp\right)^2 (5\cos^2 i - 1), \\
\dot M &= n + \frac34 n J_2 \left(\frac Rp\right)^2 \sqrt{1 - e^2}\, (3\cos^2 i - 1) .
\end{aligned}
\qquad\text{(9.10)}
```

*Proof.* The potential of [section 1.12](01-models.md#112-oblateness) beyond the point mass is $\mathcal R = -\mu J_2 R^2 (3s^2 - 1)/(2\lvert r \rvert^3)$ with $s = \sin i\sin(\omega + \nu)$, the sine of the latitude. The mean over the time uses $dM = \lvert r \rvert^2\, d\nu/(a^2\sqrt{1 - e^2})$, so

```math
\overline{\frac{F(\nu)}{\lvert r \rvert^3}} = \frac{1}{a^3(1 - e^2)^{3/2}}\, \frac{1}{2\pi} \int_0^{2\pi} (1 + e\cos\nu)\, F(\nu)\, d\nu .
\qquad\text{(9.11)}
```

For $F = s^2$ the part with $e\cos\nu$ integrates to zero, and the mean of $\sin^2(\omega + \nu)$ is $\frac12$. Hence

```math
\overline{\mathcal R} = \frac{\mu J_2 R^2}{4a^3(1 - e^2)^{3/2}} (2 - 3\sin^2 i) .
\qquad\text{(9.12)}
```

It does not depend on $\omega$, so $e$ and $i$ stay constant. The derivatives are $\partial_i\overline{\mathcal R} = -6\sin i\cos i\; \overline{\mathcal R}/(2 - 3\sin^2 i)$, $\partial_e\overline{\mathcal R} = 3e\overline{\mathcal R}/(1 - e^2)$ and $\partial_a\overline{\mathcal R} = -3\overline{\mathcal R}/a$. Inserting them into (9.9) gives (9.10). ∎ (The first two rates are equations 4.52 and 4.53 of [1]; all three are equation 12.3.23 of [4].)

**Mean and osculating elements.** The elements computed from a position and a velocity oscillate about these mean values during a revolution. `elements.osculating_to_brouwer_mean` and its inverse use the first-order mapping of Brouwer [5] and Lyddane [6] in the form of [7], appendix G. The example at the end shows that it removes the oscillation of $a$ of an integrated orbit except for a part of about one thousandth. The mapping is not defined at the inclinations where $5\cos^2 i = 1$.

`orbit.propagate_numerical` integrates the same orbit in the ephemeris model of [section 1.11](01-models.md#111-the-ephemeris-model), for comparison. It contains the central body with its $J_2$, and as point masses the Sun and the Moon, or the Earth for an orbit about the Moon.

## 9.5 Orbits with a special rate

**Sun-synchronous orbits.** The node turns once in a year $Y$, so the plane keeps its position with respect to the mean Sun. From (9.10)

```math
\cos i = -\frac{2\pi/Y}{\frac32 n J_2 (R/p)^2} .
\qquad\text{(9.13)}
```

For the Earth the right side is negative, so $i > 90°$. No such orbit exists if it is below $-1$.

**Critical inclination.** $\dot\omega = 0$ for $\cos^2 i = \frac15$, that is $i = 63.43°$ or $116.57°$. The closest point then stays at the same latitude.

**Theorem 9.2 (frozen orbits).** *Let $e$ be small. Under $J_2$ and $J_3$ the mean values of both $e$ and $\omega$ are constant to first order for*

```math
\omega = 90°, \qquad e = -\frac{J_3}{2J_2} \frac Ra \sin i ,
\qquad\text{(9.14)}
```

*and a negative value stands for $\omega = 270°$.*

*Proof.* The part of the potential with $J_3$ is $-\mu J_3 R^3 P_3(s)/\lvert r \rvert^4$ with $P_3(s) = (5s^3 - 3s)/2$. As in (9.11), its mean needs the integral of $(1 + e\cos\nu)^2 P_3$. Of all products only $2e\cos\nu\sin(\omega + \nu)$, with the mean $e\sin\omega$, contributes, and with $\sin^3 u = (3\sin u - \sin 3u)/4$

```math
\overline{\mathcal R}_3 = \frac{3\mu J_3 R^3}{2a^4(1 - e^2)^{5/2}}\, e\sin\omega \sin i \left( 1 - \tfrac54\sin^2 i \right).
\qquad\text{(9.15)}
```

By (9.9) $\dot e$ is proportional to $\cos\omega$ and vanishes at $\omega = 90°$. For small $e$ the largest term of $\dot\omega$ is $\partial_e\overline{\mathcal R}_3/(na^2e)$. Together with (9.10), where $\frac34(5\cos^2 i - 1) = 3(1 - \frac54\sin^2 i)$,

```math
\dot\omega = 3n \left(\frac Ra\right)^2 \left( 1 - \tfrac54\sin^2 i \right) \left[ J_2 + \frac{J_3}{2e} \frac Ra \sin i\sin\omega \right] ,
\qquad\text{(9.16)}
```

which vanishes at (9.14). ∎

**Repeating ground tracks.** With respect to the turning body the node passes the same longitude after the time $2\pi/(\omega_b - \dot\Omega)$, where $\omega_b$ is the rate of rotation. The spacecraft returns to the node after $2\pi/(\dot M + \dot\omega)$. The track repeats after $k$ revolutions in $d$ such days if

```math
k\,(\omega_b - \dot\Omega) = d\,(\dot M + \dot\omega) .
\qquad\text{(9.17)}
```

`orbit.repeat_ground_track` solves this equation for $a$.

## 9.6 Eclipses

The share of the Sun that is hidden follows from the apparent radii of Sun and body and the angle between them, as derived in [section 1.13](01-models.md#113-sunlight-and-shadow). `orbit.eclipses` evaluates it on the orbit (9.10) and finds the beginning and end by bisection, for the penumbra and for the umbra.

The angle $\beta$ between the direction of the Sun $\hat s$ and the orbit plane is given by $\sin\beta = \hat h \cdot \hat s$.

**Theorem 9.3.** *In a circular orbit of radius $a$ and period $P$, with a cylindrical shadow, the eclipse lasts*

```math
t = \frac P\pi \arccos\frac{\sqrt{a^2 - R^2}}{a\cos\beta} ,
\qquad\text{(9.18)}
```

*and there is none if $\sin\lvert\beta\rvert \ge R/a$.*

*Proof.* Let $\theta$ be the angle in the orbit from the point farthest from the Sun, and $\psi$ the angle between the spacecraft and the axis of the shadow. Then $\cos\psi = \cos\beta\cos\theta$. The spacecraft is in the shadow if $\cos\psi > 0$ and $a\sin\psi < R$, that is $\cos\psi > \sqrt{1 - R^2/a^2}$. This holds for $\lvert\theta\rvert$ up to the arccosine in (9.18), and the time is the same share of the period. ∎

## 9.7 Visibility

From a station at $r_s$ with the vertical $\hat u$ the elevation $\varepsilon$ of a spacecraft at $r$ is

```math
\sin\varepsilon = \frac{(r - r_s) \cdot \hat u}{\lvert r - r_s \rvert} .
\qquad\text{(9.19)}
```

**Theorem 9.4.** *On a sphere of radius $R$ a spacecraft at the altitude $h$ is seen above the elevation $\varepsilon$ if the angle at the centre between station and spacecraft is at most*

```math
\lambda = \arccos\left( \frac{R\cos\varepsilon}{R + h} \right) - \varepsilon .
\qquad\text{(9.20)}
```

*Proof.* In the triangle of centre, station and spacecraft the angle at the station is $90° + \varepsilon$, and the one at the spacecraft is $90° - \varepsilon - \lambda$. The law of sines gives $R/\cos(\varepsilon + \lambda) = (R + h)/\cos\varepsilon$. ∎

The module `coverage` describes every condition by a function $g_k(t)$ that is positive when the condition is met, for example the elevation above a limit, the angle from the axis of an instrument, a line of sight that misses a body, or sunlight. Access is given where $\min_k g_k \ge 0$. `coverage.access_windows` finds the changes of sign on a grid of times and refines them with Brent's method; a window shorter than the step of the grid can be missed. For the gaps $\Delta_j$ between the windows in the span $D$, `coverage.metrics` also returns the mean waiting time for a request at a random moment,

```math
\overline w = \frac1D \sum_j \int_0^{\Delta_j} (\Delta_j - \tau)\, d\tau = \frac{1}{2D} \sum_j \Delta_j^2 .
\qquad\text{(9.21)}
```

## 9.8 Changes of an orbit

**One burn** that changes the speed from $v_a$ to $v_b$ and the direction by $\Delta i$ costs, by the cosine rule,

```math
\Delta v = \sqrt{v_a^2 + v_b^2 - 2v_a v_b\cos\Delta i} ,
\qquad\text{(9.22)}
```

and $2v\sin(\Delta i/2)$ if the speed is kept ([1], equations 6.21 and 6.23).

**Hohmann's transfer** between circles of radii $r_1$ and $r_2$ follows half an ellipse with $a = (r_1 + r_2)/2$. With $v^2 = \mu(2/r - 1/a)$ at its two ends,

```math
\Delta v_1 = \sqrt{\mu\left(\frac{2}{r_1} - \frac1a\right)} - \sqrt{\frac{\mu}{r_1}}, \qquad
\Delta v_2 = \sqrt{\frac{\mu}{r_2}} - \sqrt{\mu\left(\frac{2}{r_2} - \frac1a\right)}, \qquad
t = \pi\sqrt{\frac{a^3}{\mu}} .
\qquad\text{(9.23)}
```

**The bi-elliptic transfer** goes over a larger distance $r_b$ with three burns. For $r_2/r_1 > 15.58$ it costs less than Hohmann's transfer for every $r_b > r_2$, for $r_2/r_1 < 11.94$ it never does, and between these ratios $r_b$ has to be large enough ([1], section 6.4). The functions of Halo give 11.939 and 15.582 for the two limits.

**With a change of the plane** `orbit.hohmann_with_plane_change` divides $\Delta i$ between the two burns such that the sum of the two costs (9.22) is smallest. A difference of the nodes can also be removed by waiting on an orbit with another rate (9.10), for the time $\Delta\Omega/\lvert\dot\Omega_1 - \dot\Omega_2\rvert$. With low thrust the cost is (8.3).

**Launch.** From the latitude $\varphi$ in the direction $A$, measured from north to east, the angular momentum has the component $\cos\varphi\sin A$ of its length along the pole. So

```math
\sin A = \frac{\cos i}{\cos\varphi} ,
\qquad\text{(9.24)}
```

which requires $\lvert\varphi\rvert \le i \le 180° - \lvert\varphi\rvert$ for a direct launch ([1], equation 6.24). `orbit.rotation_assisted_azimuth` subtracts the velocity of the ground, and `orbit.launch_windows` finds the times at which the site lies in the plane of the orbit.

## 9.9 Relative motion

Let $n$ be the mean motion of a circular orbit and $x$, $y$, $z$ the position of a second spacecraft relative to the first, along the radius, along the motion and along the normal. To first order in the distance

```math
\ddot x - 2n\dot y - 3n^2x = 0, \qquad \ddot y + 2n\dot x = 0, \qquad \ddot z + n^2z = 0 .
\qquad\text{(9.25)}
```

These are the linear parts of Hill's problem without the attraction of the small body ([section 1.15](01-models.md#115-hills-problem)). The second equation gives $\dot y + 2nx = \dot y_0 + 2nx_0$. Inserted into the first one it leaves $\ddot x + n^2x = 2n(\dot y_0 + 2nx_0)$, and

```math
\begin{aligned}
x &= (4 - 3c)\,x_0 + \frac sn\, \dot x_0 + \frac{2(1 - c)}{n}\, \dot y_0, \\
y &= 6(s - nt)\,x_0 + y_0 - \frac{2(1 - c)}{n}\, \dot x_0 + \frac{4s - 3nt}{n}\, \dot y_0, \\
z &= c\,z_0 + \frac sn\, \dot z_0 , \qquad c = \cos nt, \quad s = \sin nt .
\end{aligned}
\qquad\text{(9.26)}
```

([1], equations 7.38 to 7.51; the equations are named after Clohessy and Wiltshire [8].) The distance along the orbit grows without limit unless $\dot y_0 = -2nx_0$. `orbit.cw_propagate` computes (9.26) and `orbit.relative_motion` compares it with two Kepler orbits.

## 9.10 Small bodies

Let $\sigma$ be the constant density and $G$ the gravitational constant. The functions below return the acceleration outside the body.

**Point masses.** `proximity.mascon_gravity` adds $-\mu_j(r - r_j)/\lvert r - r_j \rvert^3$ over a set of points.

**Ellipsoid.** Let $a_1, a_2, a_3$ be the half axes, $\mu$ the gravitational parameter, $\Delta(s) = \sqrt{(a_1^2 + s)(a_2^2 + s)(a_3^2 + s)}$, and let $\lambda \ge 0$ solve $\sum_k x_k^2/(a_k^2 + \lambda) = 1$ outside, with $\lambda = 0$ inside.

**Theorem 9.5.** *The potential and the acceleration of the ellipsoid are*

```math
U = \frac{3\mu}{4} \int_\lambda^\infty \left( 1 - \sum_k \frac{x_k^2}{a_k^2 + s} \right) \frac{ds}{\Delta(s)}, \qquad
\ddot x_k = -\frac{3\mu}{2}\, x_k \int_\lambda^\infty \frac{ds}{(a_k^2 + s)\,\Delta(s)} .
\qquad\text{(9.27)}
```

*Proof.* The bracket vanishes at $s = \lambda$ outside, so the derivative of the limit does not contribute to $\nabla U$, which gives the second equation. Both $U$ and $\nabla U$ are continuous at the surface. For a second derivative use

```math
\sum_k \frac{1}{(a_k^2 + s)\Delta} = -2\,\frac{d}{ds}\frac1\Delta, \qquad
\sum_k \frac{x_k}{a_k^2 + \lambda}\, \frac{\partial\lambda}{\partial x_k} = 2 \quad \text{(outside)} ,
\qquad\text{(9.28)}
```

where the second equation follows from differentiating the condition for $\lambda$. Outside, $\nabla^2U = -\frac{3\mu}{2}\left( \frac{2}{\Delta(\lambda)} - \frac{2}{\Delta(\lambda)} \right) = 0$. Inside, where $\lambda = 0$ is constant, $\nabla^2U = -3\mu/(a_1a_2a_3) = -4\pi G\sigma$, because $\mu = \frac43\pi a_1a_2a_3G\sigma$. Far away $s \ge \lambda \approx \lvert r \rvert^2$, and the integral tends to $\frac{3\mu}{4}\left( 2 - \frac23 \right)/\lvert r \rvert = \mu/\lvert r \rvert$. The solution of Poisson's equation with these properties is unique. ∎

The integral is $\frac23$ of Carlson's function $R_D$ with the arguments $a_j^2 + \lambda$, those of the axis $k$ last ([9], equation 19.16.5). `proximity.triaxial_ellipsoid_accel` uses it.

**Polyhedron.** Let the surface consist of plane triangles $f$ with the outer normals $\hat n_f$. For the field point let $q$ be the vector to a point of the body, $q_f$ the one to any point of the face $f$ and $q_e$ the one to any point of the edge $e$. For an edge of the face, $\hat\nu_{fe}$ is the normal of the edge in the plane of the face, pointing out of it.

**Theorem 9.6 (Werner and Scheeres [10]).**

```math
U = \frac{G\sigma}{2} \sum_f (\hat n_f \cdot q_f) \left[ \sum_{e \in f} (\hat\nu_{fe} \cdot q_e) L_e - (\hat n_f \cdot q_f)\, \omega_f \right], \qquad
\ddot r = -G\sigma \sum_f \hat n_f \left[ \sum_{e \in f} (\hat\nu_{fe} \cdot q_e) L_e - (\hat n_f \cdot q_f)\, \omega_f \right],
\qquad\text{(9.29)}
```

*where $L_e = \ln\frac{q_1 + q_2 + l}{q_1 + q_2 - l}$ for an edge of the length $l$ whose ends are at the distances $q_1$, $q_2$, and $\omega_f$ is the solid angle of the face, with the sign of $\hat n_f \cdot q_f$.*

*Proof.* With $\nabla_q \cdot (q/\lvert q \rvert) = 2/\lvert q \rvert$ and Gauss's theorem

```math
U = G\sigma \int \frac{dV}{\lvert q \rvert} = \frac{G\sigma}{2} \sum_f (\hat n_f \cdot q_f) \int_f \frac{dS}{\lvert q \rvert}, \qquad
\ddot r = -G\sigma \int \nabla_q \frac{1}{\lvert q \rvert}\, dV = -G\sigma \sum_f \hat n_f \int_f \frac{dS}{\lvert q \rvert} ,
\qquad\text{(9.30)}
```

because $\hat n_f \cdot q$ is constant on a face. In the plane of the face let $w$ be the vector from the foot of the perpendicular, and $\eta = \hat n_f \cdot q_f$, so $\lvert q \rvert^2 = \lvert w \rvert^2 + \eta^2$. Then

```math
\nabla_w \cdot \frac{w}{\lvert q \rvert} = \frac{2}{\lvert q \rvert} - \frac{\lvert w \rvert^2}{\lvert q \rvert^3} = \frac{1}{\lvert q \rvert} + \frac{\eta^2}{\lvert q \rvert^3}
\quad\Rightarrow\quad
\int_f \frac{dS}{\lvert q \rvert} = \sum_{e \in f} (\hat\nu_{fe} \cdot q_e) \int_e \frac{dl}{\lvert q \rvert} - \eta \int_f \frac{\eta\, dS}{\lvert q \rvert^3} .
\qquad\text{(9.31)}
```

The first integral on the right is $L_e$, and the second one is the solid angle. ∎

The solid angle of a triangle with the corners $q_1, q_2, q_3$ is

```math
\tan\frac{\omega_f}{2} = \frac{q_1 \cdot (q_2 \times q_3)}{\lvert q_1 \rvert\lvert q_2 \rvert\lvert q_3 \rvert + \lvert q_1 \rvert\, q_2 \cdot q_3 + \lvert q_2 \rvert\, q_3 \cdot q_1 + \lvert q_3 \rvert\, q_1 \cdot q_2} ,
\qquad\text{(9.32)}
```

the formula of Van Oosterom and Strackee [11]. The sum of all $\omega_f$ is $4\pi$ inside the body and 0 outside, which `polyhedron_gravity` returns as a check. `proximity.load_shape_model(name)` loads one of the bundled shapes; `proximity.surface_slope_and_geopotential` adds the rotation and gives the slope of every face, the angle between the total acceleration and the inward normal. It is zero where the acceleration is perpendicular to the surface.

**Comets.** The gas that leaves a comet pushes it with

```math
\ddot r_{ng} = g(\lvert r \rvert) \left( A_1\hat r + A_2\hat t + A_3\hat n \right), \qquad
g = \alpha \left( \frac{\lvert r \rvert}{r_0} \right)^{-m} \left[ 1 + \left( \frac{\lvert r \rvert}{r_0} \right)^{n'} \right]^{-k} ,
\qquad\text{(9.33)}
```

with $r_0 = 2.808$ au, $m = 2.15$, $n' = 5.093$, $k = 4.6142$ and $\alpha = 0.1112620426$, for which $g = 1$ at 1 au. The default of the function is $\alpha = 0.111262$, for which $g$ is smaller by $4 \cdot 10^{-7}$. The form is that of Marsden, Sekanina and Yeomans [12]; the constants are the default values of JPL Horizons [13].

`proximity.yarkovsky_dadt` scales the measured drift of one asteroid, Bennu, with the diameter, the density, the semi-major axis, the factor $1/(1 - e^2)$ and the cosine of the obliquity. It gives the order of magnitude and is not a thermal model.

## 9.11 Drag and the geostationary orbit

**Drag.** The deceleration is $\frac12\varrho Bv^2$ with the density $\varrho$ of the air and $B = c_DA/m$. In a nearly circular orbit $\dot{\mathcal E} = -\frac12\varrho Bv^3$ with $\mathcal E = -\mu/2a$ and $v^2 = \mu/a$, so

```math
\dot a = -\varrho(a)\, B\, \sqrt{\mu a} , \qquad t = \int \frac{da}{\varrho B\sqrt{\mu a}} .
\qquad\text{(9.34)}
```

`orbit.decay` computes the second integral with a table of densities that does not depend on the activity of the Sun. The real density at a few hundred kilometres varies by a large factor over the solar cycle, so the lifetime is an estimate.

**Geostationary orbit.** The equator of the Earth is slightly elliptic. The corresponding potential in the plane of the equator is $3\mu R^2J_{22}\cos 2(\lambda - \lambda_{22})/r^3$, and its force along the orbit is

```math
f_t = -\frac{6\mu R^2J_{22}}{a^4} \sin 2(\lambda - \lambda_{22}) .
\qquad\text{(9.35)}
```

A force along the motion changes $a$ at the rate $2f_t/n$ and hence $n$ at the rate $-3f_t/a$, so the longitude obeys

```math
\ddot\lambda = 18n^2J_{22} \left( \frac Ra \right)^2 \sin 2(\lambda - \lambda_{22}) .
\qquad\text{(9.36)}
```

The longitudes $\lambda_{22} \pm 90°$ are stable. `orbit.geo_east_west` gives (9.36) and the cost $a\lvert\ddot\lambda\rvert/3$ per unit of time of keeping the longitude. `orbit.geo_inclination_drift` integrates the full model to find the yearly change of the inclination by the Sun, the Moon and the oblateness.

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
2. M. J. H. Walker, B. Ireland and J. Owens, *A set of modified equinoctial orbit elements*, Celestial Mechanics 36, 409–419 (1985).†
3. C. D. Murray and S. F. Dermott, *Solar System Dynamics*, Cambridge University Press (2000), section 6.8.
4. U. Walter, *Astronautics: The Physics of Space Flight*, 3rd ed., Springer (2018), chapter 12.
5. D. Brouwer, *Solution of the problem of artificial satellite theory without drag*, The Astronomical Journal 64, 378 (1959).†
6. R. H. Lyddane, *Small eccentricities or inclinations in the Brouwer theory of the artificial satellite*, The Astronomical Journal 68, 555 (1963).†
7. H. Schaub and J. L. Junkins, *Analytical Mechanics of Aerospace Systems* (2002), appendix G.
8. W. H. Clohessy and R. S. Wiltshire, *Terminal guidance system for satellite rendezvous*, Journal of the Aerospace Sciences 27, 653–658 (1960).†
9. NIST Digital Library of Mathematical Functions, [section 19.16](https://dlmf.nist.gov/19.16).
10. R. A. Werner and D. J. Scheeres, *Exterior gravitation of a polyhedron derived and compared with harmonic and mascon gravitation representations of asteroid 4769 Castalia*, Celestial Mechanics and Dynamical Astronomy 65 (1997).†
11. A. Van Oosterom and J. Strackee, *The solid angle of a plane triangle*, IEEE Transactions on Biomedical Engineering BME-30, 125–126 (1983).†
12. B. G. Marsden, Z. Sekanina and D. K. Yeomans, *Comets and nongravitational forces. V*, The Astronomical Journal 78, 211 (1973).†
13. JPL Horizons, [manual](https://ssd.jpl.nasa.gov/horizons/manual.html), constants of the model for comets.

Works marked † were not available for the check; see the [introduction](README.md#sources).
