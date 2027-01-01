# 10. Frames and time

The components of a position and a velocity have a meaning only in a specified coordinate frame, and an epoch has one only in a specified time scale. This chapter defines the coordinate frames and time scales of the library and the transformations between them. It covers rotation matrices, the synodic frame of two bodies whose positions are taken from an ephemeris, the interpolation of tabulated ephemerides, the orientation of the Earth, and the relations between the time scales. The corresponding modules are [`rotations`](../../src/halo/rotations.py), [`synodic`](../../src/halo/synodic.py), [`spice`](../../src/halo/spice.py), [`earth`](../../src/halo/earth.py) and [`time`](../../src/halo/time.py). Numbers in square brackets refer to the sources at the end of the chapter.

**Contents**

- [10.1 Rotations](#101-rotations)
- [10.2 Synodic frames from an ephemeris](#102-synodic-frames-from-an-ephemeris)
- [10.3 Transformation between rotating frames](#103-transformation-between-rotating-frames)
- [10.4 Tabulated ephemerides](#104-tabulated-ephemerides)
- [10.5 Rotation of the Earth](#105-rotation-of-the-earth)
- [10.6 Time scales](#106-time-scales)
- [10.7 Functions](#107-functions)
- [Sources](#sources)

## 10.1 Rotations

The orientation of one frame relative to another is described by a rotation matrix, by the axis and the angle of a rotation or by the Euler parameters. The three descriptions are equivalent, and their relation depends on the convention for the direction of the rotation, which is stated first.

In this chapter a matrix $C$ transforms the components of a vector in the old axes to the components of the same vector in the new axes. The rows of $C$ are the unit vectors of the new axes, expressed in the old ones, and therefore $C^{-1} = C^{\mathsf T}$ ([2], equations 3.5 to 3.11). A rotation of the axes by the angle $\alpha$ about the first, second or third axis has the matrix

```math
R_1 = \begin{pmatrix} 1 & 0 & 0 \\ 0 & \cos\alpha & \sin\alpha \\ 0 & -\sin\alpha & \cos\alpha \end{pmatrix}, \quad
R_2 = \begin{pmatrix} \cos\alpha & 0 & -\sin\alpha \\ 0 & 1 & 0 \\ \sin\alpha & 0 & \cos\alpha \end{pmatrix}, \quad
R_3 = \begin{pmatrix} \cos\alpha & \sin\alpha & 0 \\ -\sin\alpha & \cos\alpha & 0 \\ 0 & 0 & 1 \end{pmatrix}
\qquad\text{(10.1)}
```

([1], equations 4.32 to 4.34). For successive rotations the matrix of the last rotation is the leftmost factor of the product. The matrix $R(\theta)$ of [section 1.3](01-models.md#13-rotating-and-pulsating-reference-frames) transforms components from the rotating frame to the inertial frame and is equal to $R_3(\theta)^{\mathsf T}$.

**Theorem 10.1.** *Let the new axes result from the old ones by a rotation through the angle $`\theta`$ about the unit vector $`\hat a`$. The matrix of the transformation is*

```math
C = \cos\theta\, I + (1 - \cos\theta)\, \hat a\hat a^{\mathsf T} - \sin\theta\, [\hat a]_\times
  = (q_0^2 - q \cdot q)\, I + 2qq^{\mathsf T} - 2q_0[q]_\times ,
\qquad\text{(10.2)}
```

*where $`q_0 = \cos\frac\theta2`$, $`q = \hat a\sin\frac\theta2`$, and $`[\hat a]_\times r = \hat a \times r`$ for every vector $`r`$.*

*Proof.* The components of a fixed vector $r$ in the new axes are equal to the components in the old axes of the vector that results from $r$ by the rotation through $-\theta$ about $\hat a$. This rotation leaves the component of $r$ along $\hat a$ unchanged and transforms the perpendicular component $r_\perp$ to $\cos\theta\thinspace r_\perp - \sin\theta\thinspace \hat a \times r$. Substituting $r_\perp = r - \hat a(\hat a \cdot r)$ yields the first form. The second form follows from $\cos\theta = q_0^2 - q \cdot q$, $1 - \cos\theta = 2\sin^2\frac\theta2$ and $\sin\theta = 2\sin\frac\theta2\cos\frac\theta2$. ∎

That every change between two right-handed orthonormal bases is such a rotation is Euler's theorem on the principal rotation ([2], Theorem 3.1). The first form of (10.2) is given by equations 3.70, 3.71 and 3.81 of [2], and the second one by equation 3.92.

The four numbers $(q_0, q)$ are called Euler parameters or a quaternion ([2], equation 3.90). They are obtained from the elements of $C$ by

```math
1 + C_{11} + C_{22} + C_{33} = 4q_0^2, \qquad 1 + 2C_{kk} - (C_{11} + C_{22} + C_{33}) = 4q_k^2 ,
\qquad\text{(10.3)}
```

for $k = 1, 2, 3$ ([2], equation 3.94), and the sums and differences of the off-diagonal elements give the products $4q_0q_k$ and $4q_jq_k$ ([2], equation 3.95). The function `rotations.quaternion` computes the largest of the four squares first and divides the products by the corresponding number. This is the method of Stanley, described in the same section of [2], and it avoids a division by a number close to zero.

**Implementation.** The class `rotations.Sequence` multiplies the matrices of a sequence of rotations, numerically and in symbolic form. The function `rotations.euler_angles(C, axes)` returns the three angles of a prescribed sequence. For sequences in which the first and the third axis are the same, the angles are singular if the second angle is 0° or 180°, and for sequences of three different axes if it is ±90° ([2], section 3.2). In this case only the sum or the difference of the first and the third angle is defined. The function then sets the third angle to zero and reports the singularity.

**Rotating axes.** Let the new axes rotate with the angular velocity $\omega$, expressed in the new axes. The matrix $C$ then satisfies $\dot C = -[\omega]_\times C$ ([2], equation 3.27). Differentiation of $r' = Cr$ with respect to time yields

```math
r' = Cr, \qquad v' = Cv - \omega \times r', \qquad
\begin{pmatrix} r' \\ v' \end{pmatrix} = \begin{pmatrix} C & 0 \\ -[\omega]_\times C & C \end{pmatrix} \begin{pmatrix} r \\ v \end{pmatrix} .
\qquad\text{(10.4)}
```

The matrix with six rows is returned by `rotations.state_matrix`. It has the form of the state transformation matrices of SPICE ([13], *Rotation*, section on state transformations). Its inverse is not its transpose.

## 10.2 Synodic frames from an ephemeris

In the ephemeris model the distance and the direction of the two primaries change with time. The synodic frame defined here follows their instantaneous positions and is used to transform states between the CR3BP and an inertial frame. Frames of this kind are called rotating and pulsating ([4], section 2.1).

Let $R$, $V$ and $A$ be the position, velocity and acceleration of the smaller primary relative to the larger one, expressed in an inertial frame. Let $L = \lvert R \rvert$ be their distance and $h = \lvert R \times V \rvert$ the magnitude of the angular momentum per unit of mass, with $h > 0$. The unit vectors of the axes are

```math
\hat x = \frac RL, \qquad \hat z = \frac{R \times V}{h}, \qquad \hat y = \hat z \times \hat x
\qquad\text{(10.5)}
```

([5], equations 2.53 to 2.55; [4], equation 1). In equation 3 of [3] the factors of the vector product for the third axis are printed in the opposite order.

**Theorem 10.2.** *Let $`R(t)`$ be twice differentiable with $`h > 0`$. The components along the axes (10.5) of the angular velocity of these axes, and the rate of change of the distance, are*

```math
\omega = \left( \frac{L\,(A \cdot \hat z)}{h},\ 0,\ \frac{h}{L^2} \right), \qquad \dot L = V \cdot \hat x .
\qquad\text{(10.6)}
```

*Proof.* The unit vectors satisfy $\dot{\hat x} = \omega \times \hat x = \omega_z\hat y - \omega_y\hat z$. Substituting this into $V = \dot L\hat x + L\dot{\hat x}$ yields $\dot L = V \cdot \hat x$, $\omega_z = V \cdot \hat y/L = h/L^2$ and $\omega_y = -V \cdot \hat z/L = 0$. The derivative of $h\hat z = R \times V$ is $R \times A$, and therefore $\dot{\hat z} \cdot \hat y = (R \times A) \cdot \hat y/h = L\thinspace (\hat x \times A) \cdot \hat y/h = -L\thinspace (A \cdot \hat z)/h$. On the other hand, $\dot{\hat z} \cdot \hat y = (\omega \times \hat z) \cdot \hat y = -\omega_x$. Comparison yields the first component. ∎

Equation (10.6) is given in [6], equations 2.10, 2.11 and 2.13, for another order of the axes, where the third axis is directed towards the larger primary and the second one opposite to the angular momentum. The first component describes the rotation of the orbital plane, called the steering rate in [6]. It is zero for Keplerian relative motion, in which $A$ is parallel to $R$, and it is neglected in [5], equations 2.58 to 2.60.

Let $C$ be the matrix with the rows (10.5), let $\mu$ be the mass ratio, and let $r$ and $v$ be the inertial position and velocity relative to the larger primary. The origin of the synodic frame is the barycentre of the primaries at $\mu R$. The unit of length is the instantaneous distance $L$, and the unit of time is $1/\omega_z$. Applying (10.4) to the state relative to the barycentre and differentiating $q/L$ yields

```math
q = C\,(r - \mu R), \qquad \dot q = C\,(v - \mu V) - \omega \times q, \qquad
\xi = \frac qL, \qquad \xi' = \frac{1}{\omega_z} \left( \frac{\dot q}{L} - \frac{\dot L}{L^2}\, q \right) .
\qquad\text{(10.7)}
```

Here $q$ and $\dot q$ are the position and velocity in the rotating frame in km and km/s, and $\xi$ and $\xi'$ are the dimensionless ones. In these coordinates the primaries are at rest at $-\mu$ and $1 - \mu$ on the first axis, although their distance changes with time.

The definition of $\xi$ in (10.7) is that of equations 2 and 17 of [4] and of equations 1 to 3 of [3]. The sources differ in the unit of time. In [4] it is $\sqrt{L^3/(Gm_1 + Gm_2)}$ with the instantaneous distance (equation 16) or a constant (equation 15), and in [3] it is a constant that belongs to the mean distance (equation 4). The unit $1/\omega_z$ is equal to the instantaneous one of [4] for a circular orbit. The dimensionless velocities of two such definitions differ by the ratio of the units of time.

**Implementation.** The function `synodic.convert(state, et, old, new)` evaluates (10.7) and its inverse. The vectors $R$ and $V$ are taken from the ephemeris, and $A$ is the central difference of $V$ over ±60 s. The function `synodic.conversion` returns all intermediate quantities. In `spice.synodic_to_inertial` and `spice.inertial_to_synodic` the derivative of $C$ is computed by a central difference instead of (10.6).

Because the unit of time varies, the dimensionless time is defined by an integral. The angle

```math
\tau(t) = \int_{t_0}^{t} \omega_z\, dt
\qquad\text{(10.8)}
```

with $\omega_z$ from (10.6) is the time since the initial epoch $t_0$ in these units. For Keplerian relative motion $h/L^2$ is the rate of the true anomaly ([1], equation 2.47), and $\tau$ is then the difference of the true anomalies, which is the independent variable of the elliptic restricted three-body problem ([4], equation 11). For a circular orbit $\tau = (t - t_0)/t^\ast$, where $t^\ast$ is the constant unit of time. The class `synodic.Turned` interpolates $\omega_z$ by a cubic spline, integrates the spline, and returns $\tau(t)$ and the inverse function.

## 10.3 Transformation between rotating frames

A trajectory that connects two systems, for example the Earth–Moon and the Sun–Earth system, has to be expressed in the synodic frames of both. The transformation between the two frames is described first with positions from the ephemeris and then for the circular orbits of the bicircular model.

With positions from the ephemeris, the state is transformed to an inertial frame by the inverse of (10.7) for the first pair and then to the second frame by (10.7) for the second pair. The function `synodic.convert` accepts the following names:

| Name | Frame |
| --- | --- |
| `EM` | synodic frame of the Earth and the Moon |
| `SE`, `SE*` | synodic frame of the Sun and the barycentre of the Earth and the Moon; of the Sun and the Earth |
| `SM`, `SJ` | synodic frame of the Sun and Mars, and of the Sun and Jupiter, with the barycentres of the planetary systems |
| `J2000/EARTH`, `J2000/SUN` | inertial frame J2000 of SPICE with the origin at the Earth or the Sun, in km and km/s |
| `ECLIPJ2000/EARTH`, `ECLIPJ2000/SUN` | the same, rotated about the first axis by the obliquity of the ecliptic, 84381.448″ |

In the bicircular model the primaries move on circular orbits in one plane, and the transformation has a closed form. Let the pair 1 (Earth and Moon) have the units of length and time $l_1$ and $t_1$. Let the pair 2 (Sun and barycentre of the pair 1) have the units $l_2$ and $t_2$ and the mass ratio $\mu_2$. The units of time are the reciprocals of the two mean motions. The angle from the first axis of frame 2 to the first axis of frame 1 is denoted by $\theta$.

**Theorem 10.3.** *Let both pairs move on circular orbits in the same plane, and let the origin of frame 1 be the smaller primary of pair 2. With $`\kappa = l_1/l_2`$, $`g = t_2/t_1`$ and the matrices $`R`$ and $`K`$ of (1.4) and (1.5), a state $`(\xi, \xi')`$ in frame 1 has in frame 2 the coordinates*

```math
\rho = \kappa R(\theta)\,\xi + \begin{pmatrix} 1 - \mu_2 \\ 0 \\ 0 \end{pmatrix}, \qquad
\rho' = \kappa \left[\, g R(\theta)\,\xi' + (g - 1)\, K R(\theta)\,\xi \,\right] .
\qquad\text{(10.9)}
```

*Proof.* The origin of frame 1 is at rest at $1 - \mu_2$ on the first axis of frame 2, which yields the first equation. The frames rotate with the rates $1/t_1$ and $1/t_2$, so that $\dot\theta = 1/t_1 - 1/t_2$ and $\dot R = \dot\theta KR$. The derivative with respect to the dimensionless time of frame 2 is $t_2$ times the derivative with respect to $t$, and $\dot\xi = \xi'/t_1$. Hence $\rho' = t_2\kappa\thinspace (R\xi'/t_1 + \dot\theta KR\xi)$, which is the second equation. ∎

The transformation is given in [8], equations 2.13 and 2.14, with another definition of the angle (equation 2.12). To agree with (10.9), the rate of the angle in equation 2.14 has to be expressed in the unit of time of frame 1. For planar motion it also results from the composition of the transformations 5.3.15 to 5.3.21 of [7] between each rotating frame and the inertial frame. The function `synodic.circular(small, large)` returns an object with this transformation (`forward`) and its inverse (`back`).

## 10.4 Tabulated ephemerides

The numerical integration in the ephemeris model requires the positions of the bodies at many epochs. They are taken from the ephemeris DE440 with the SPICE library, which has no mechanisms for thread-safe use ([13], *Common Problems*). The class `spice.EphemerisTable` therefore samples the positions once and stores tabulated ephemerides with Chebyshev interpolation, which are evaluated in the Fortran code.

The time span is divided into intervals of the length $H$ (`seg`, in seconds). The ephemeris model of [section 1.11](01-models.md#111-the-ephemeris-model) uses intervals of `seg_days`, which is 1 day by default. On each interval the time is mapped linearly to $s \in [-1, 1]$. Every coordinate $f$ of a position is represented by $N$ (`ncoef`, 12 by default) Chebyshev polynomials $T_n$, which are defined by $T_n(\cos\vartheta) = \cos n\vartheta$:

```math
p(s) = \sum_{n=0}^{N-1} c_n T_n(s), \qquad
c_n = \frac{2 - \delta_{n0}}{N} \sum_{k=0}^{N-1} f(s_k)\, T_n(s_k), \qquad
s_k = \cos\frac{\pi(k + \frac12)}{N} .
\qquad\text{(10.10)}
```

The points $s_k$ are the zeros of $T_N$, and $\delta_{n0}$ is 1 for $n = 0$ and 0 otherwise. These are equations 1 to 3 of [11], where the factor $\frac12$ of the first coefficient is written in the sum for $p$.

**Theorem 10.4.** *The polynomial (10.10) agrees with $`f`$ at the points $`s_k`$. If $`f`$ has $`N`$ continuous derivatives with respect to time on the interval, then*

```math
\lvert f - p \rvert \le \frac{2}{N!} \left( \frac H4 \right)^N \max \left\lvert \frac{d^Nf}{dt^N} \right\rvert .
\qquad\text{(10.11)}
```

*Proof.* Let $\vartheta_k = \pi(k + \frac12)/N$. For $0 < j < 2N$ the summation of a geometric series yields $\sum_k\cos j\vartheta_k = \sin(j\pi)/(2\sin\frac{j\pi}{2N}) = 0$. With $2\cos m\vartheta\cos n\vartheta = \cos(m + n)\vartheta + \cos(m - n)\vartheta$ it follows that $\sum_k T_m(s_k)T_n(s_k)$ is zero for $m \ne n$, $N/2$ for $m = n > 0$ and $N$ for $m = n = 0$, where $m, n < N$. The coefficients of the interpolating polynomial of degree less than $N$ are therefore those in (10.10).

For the error, fix a point $s$ that is not one of the $s_k$ and let $w(\sigma) = \prod_k(\sigma - s_k)$. The function $f(\sigma) - p(\sigma) - w(\sigma)\thinspace (f(s) - p(s))/w(s)$ has the $N + 1$ zeros $s_k$ and $s$. By repeated application of Rolle's theorem its derivative of order $N$ has a zero $\zeta$, which yields $f(s) - p(s) = w(s)f^{(N)}(\zeta)/N!$. The leading coefficient of $T_N$ is $2^{N-1}$, so that $w = 2^{1-N}T_N$ and $\lvert w \rvert \le 2^{1-N}$. Since a derivative with respect to $s$ is $H/2$ times the derivative with respect to time, (10.11) follows. ∎

The bound is the theorem on the interpolation error for Chebyshev interpolation in [9], page 5, with $N$ in place of $n + 1$, and the proof of the general error formula is given there on pages 2 and 3. The discrete orthogonality and the leading coefficient of $T_N$ are given in [10], section 18.3.

The sum in (10.10) is evaluated by Clenshaw's recurrence ([10], section 3.11(ii)). With $b_{N+1} = b_N = 0$ and $b_n = 2sb_{n+1} - b_{n+2} + c_n$ for $n = N - 1, \dots, 1$, the result is $p = sb_1 - b_2 + c_0$. By default the velocities are the derivative of $p$.

The function `EphemerisTable.fit_error` compares the interpolated positions with SPICE at one point in each of up to 200 intervals and returns the largest difference of a coordinate. The result is a numerical estimate at these points and not a bound.

## 10.5 Rotation of the Earth

The position of a station on the surface is constant only in a frame fixed to the Earth. The transformation from the inertial frame J2000 to this frame consists of precession, nutation, the rotation about the axis and polar motion.

The function `earth.earth_fixed(et)` combines these rotations in the matrix

```math
C = W\, R_3(\theta_G)\; \left[ R_1(-\varepsilon - \Delta\varepsilon)\, R_3(-\Delta\psi)\, R_1(\varepsilon) \right]\; \left[ R_3(-z)\, R_2(\vartheta)\, R_3(-\zeta) \right] .
\qquad\text{(10.12)}
```

The structure of this product is that of [12], sections 5.4 and 6.5. The second bracket is the precession with the angles $\zeta$, $z$ and $\vartheta$ of the solution P03 ([12], page 44 with equation 5.11), which was adopted by the International Astronomical Union in 2006 ([15], notes of `p06e`). The first bracket is the nutation in longitude, $\Delta\psi$, and in obliquity, $\Delta\varepsilon$, about the mean obliquity $\varepsilon$ ([12], page 47 and equation 5.12). $\theta_G$ is the apparent sidereal time, and $W = R_2(-x_p)\thinspace R_1(-y_p)$ is the polar motion with the coordinates $x_p$ and $y_p$ of the pole.

The implementation is simplified in four respects. First, only the ten largest terms of the nutation model IAU 2000B are included; the complete model has 77 terms and agrees with the model IAU 2000A within a milliarcsecond between 1995 and 2050 ([12], page 47). Second, the polynomials of the precession angles are truncated after the fourth power of the time $T$, and those of $\varepsilon$ and of $p(T)$ in (10.13) after the third; in [12] all of them extend to the fifth power. Third, the frame bias between the axes of the ephemeris and the mean equator and equinox of J2000, about 0.02″, is neglected ([12], section 3.5 and page 41). Fourth, the two rotations of the polar motion are applied in the opposite order of [12], equation 6.13, and the small angle $s'$ is omitted; the order changes the result by terms of the second order in $x_p$ and $y_p$.

The apparent sidereal time is

```math
\theta_G = \theta_E + p(T) + \Delta\psi\cos\varepsilon + 0.00264''\sin\Omega_M, \qquad
\theta_E = 2\pi\,(0.7790572732640 + 1.00273781191135448\, D) ,
\qquad\text{(10.13)}
```

where $\theta_E$ is the Earth rotation angle, $D$ is the number of days of UT1 since 1 January 2000, 12:00 UT1, $T$ is the time in Julian centuries since J2000, and $\Omega_M$ is the longitude of the ascending node of the Moon. The angle $\theta_E$ is equation 2.11 of [12], and $p(T)$ is the polynomial of equation 2.12 for the precession in right ascension. The last two terms are the equation of the equinoxes, equations 2.13 and 2.14, with the first of its complementary terms only. The method `Epoch.gmst` evaluates $\theta_E + p(T)$ with all terms of the polynomial.

The implementation was compared with ERFA [15], which is derived from the reference routines of the International Astronomical Union. The angles $\theta_E$ and $\theta_E + p(T)$ of `Epoch.era` and `Epoch.gmst` agree with `era00` and `gmst06` at three dates between 1990 and 2028 up to rounding errors. With the same UT1 and the same coordinates of the pole, the matrix (10.12) agrees with `c2t06a` within 2 m on the surface of the Earth between 2010 and 2028 ([validation](../validation.md)).

Without further data UT1 is set equal to UTC. The difference of the two scales is kept below 0.9 s ([12], section 2.4), which corresponds to 0.42 km at the equator. Values of UT1 and of the coordinates of the pole from a table of the International Earth Rotation Service are used after `time.set_default_eop(EOPTable.from_finals2000a(path))`.

For other bodies the function `earth.body_fixed(body, et)` returns the body-fixed frame that SPICE derives from its file of planetary constants.

## 10.6 Time scales

Dates are usually given in Coordinated Universal Time (UTC), whereas the ephemerides and the equations of motion require a uniform time scale. In the library epochs are expressed in seconds of Barycentric Dynamical Time (TDB) since 1 January 2000, 12:00 TDB, which is called ephemeris time (ET) in SPICE ([13], *Time*).

**Implementation.** The functions `spice.utc2et` and `spice.et2utc` convert dates. The class `time.Epoch` stores the day and the seconds of the day as two numbers, so that the rounding error of an epoch is much smaller than for a single number of seconds.

| Scale | Relation |
| --- | --- |
| TAI | International Atomic Time |
| TT | Terrestrial Time, $\mathrm{TT} = \mathrm{TAI} + 32.184$ s ([12], equation 2.4) |
| GPS, GST | GPS time, $\mathrm{TAI} - 19$ s ([17]); the same relation is used for Galileo System Time (GST) |
| UTC | $\mathrm{TAI}$ minus the number of leap seconds, which is 37 s since 1 January 2017 ([14], [17]) |
| UT1 | defined by the Earth rotation angle in (10.13); from a table |
| TDB | Barycentric Dynamical Time, the time argument of the ephemeris, (10.14) |
| TCG, TCB | Geocentric and Barycentric Coordinate Time, (10.15) |

The difference between TDB and TT is approximated in SPICE by its largest periodic term,

```math
\mathrm{TDB} - \mathrm{TT} = 0.001657\,\mathrm s\, \sin(M + 0.01671\sin M), \qquad
M = 6.239996 + 1.99096871 \cdot 10^{-7}\, t ,
\qquad\text{(10.14)}
```

where $M$ is in radians and $t$ is in seconds since J2000. The formula is given in [13], *Time*, equations 1 to 3, with a stated accuracy of about 0.000030 s, and the constants are read from the file of leap seconds [14]. In a comparison between 1990 and 2050 the result differs from the function `dtdb` of ERFA, evaluated for the geocentre, by less than 0.00004 s.

The coordinate times TCG and TCB have rates that differ from those of TT and TDB:

```math
\mathrm{TT} = \mathrm{TCG} - L_G\,(\mathrm{TCG} - T_0), \qquad
\mathrm{TDB} = \mathrm{TCB} - L_B\,(\mathrm{TCB} - T_0) - 0.0000655\,\mathrm s ,
\qquad\text{(10.15)}
```

where $L_G = 6.969290134 \cdot 10^{-10}$, $L_B = 1.550519768 \cdot 10^{-8}$ and $T_0$ is the Julian date 2443144.5003725. The first relation is given by equations 2.2 and 2.3 of [12] and the second one by the resolution [16]. The results of `Epoch.to_scale` agree with the routines `tttcg` and `tdbtcb` of ERFA within $10^{-10}$ s.

## 10.7 Functions

| Name | Meaning |
| --- | --- |
| `rotations.elementary`, `rotations.Sequence`, `rotations.euler_angles`, `rotations.axis_angle`, `rotations.quaternion`, `rotations.state_matrix` | section 10.1 |
| `synodic.convert(state, et, old, new)`, `synodic.convert_many`, `synodic.conversion`, `synodic.Turned` | section 10.2 |
| `synodic.circular(small, large)` | section 10.3 |
| `spice.EphemerisTable` | section 10.4 |
| `spice.state`, `spice.position`, `spice.xform` | states of bodies and transformation matrices between frames, from SPICE |
| `spice.load_default`, `spice.load`, `spice.gm`, `spice.radius` | data files and constants |
| `earth.earth_fixed`, `earth.body_fixed` | section 10.5 |
| `time.Epoch`, `time.EOPTable`, `spice.utc2et`, `spice.et2utc` | section 10.6 |
| `jpl.horizons_vectors`, `jpl.horizons_spk`, `jpl.sbdb`, `jpl.periodic_orbits` | data from the servers of JPL, stored on disk after the first request |

```python
import numpy as np
from halo import rotations, spice, synodic
from halo.time import Epoch

spice.load_default()
et = spice.utc2et("2028-03-01")

# Theorem 10.2 against the numerical derivative of the axes
A = synodic.axes_of("EM", et)
C = lambda t: synodic.axes_of("EM", t).C
dC = (C(et + 10.0) - C(et - 10.0)) / 20.0
W = -dC @ A.C.T                                    # [omega]x in the new axes
print("omega", A.omega, " measured", np.array([W[2, 1], W[0, 2], W[1, 0]]))

# a state from the Earth-Moon to the Sun-Earth frame and back
x = np.array([1.12, 0.0, 0.02, 0.0, 0.15, 0.0])
y = synodic.convert(x, et, "EM", "SE")
print("Sun-Earth frame", y, " way back", np.abs(synodic.convert(y, et, "SE", "EM") - x).max())

# Theorem 10.1
q = rotations.quaternion(A.C)
K = rotations.skew(q[1:])
print("quaternion", np.abs((q[0]**2 - q[1:] @ q[1:]) * np.eye(3) + 2 * np.outer(q[1:], q[1:]) - 2 * q[0] * K - A.C).max())

# error of the table of the Moon for two lengths of the pieces [km]
for days in (1.0, 4.0):
    T = spice.EphemerisTable(["MOON"], "EARTH", et, et + 40 * 86400.0, days * 86400.0)
    print(f"pieces of {days} days: {T.fit_error():.1e} km")

e = Epoch.parse("2028-03-01T00:00:00 UTC")
print("ET", e.et, et, " sidereal time [deg]", np.degrees(e.gmst()))
```

## Sources

1. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014).
2. H. Schaub and J. L. Junkins, *Analytical Mechanics of Aerospace Systems* (2002), sections 3.1 to 3.4.
3. D. A. Dei Tos and F. Topputo, *Trajectory refinement of three-body orbits in the real solar system model*, Advances in Space Research 59, 2117–2132 (2017).
4. B. Park and K. C. Howell, *Assessment of dynamical models for transitioning from the Circular Restricted Three-Body Problem to an ephemeris model with applications*, Celestial Mechanics and Dynamical Astronomy 136, 6 (2024).
5. T. A. Pavlak, *Trajectory design and orbit maintenance strategies in multi-body dynamical regimes*, PhD dissertation, Purdue University (2013).
6. G. Franzini, *Relative motion dynamics and control in the two-body and in the restricted three-body problems*, doctoral thesis, Università di Pisa (2018), section 2.2.1.
7. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Dynamical Systems, the Three-Body Problem and Space Mission Design* (2022 edition).
8. K. K. Boudad, *Trajectory design between cislunar space and Sun-Earth libration points in a four-body model*, PhD dissertation, Purdue University (2022).
9. A. Kværnø, modified by A. Massing, *Polynomial interpolation: Error theory*, lecture notes, Norwegian University of Science and Technology (2021).
10. *NIST Digital Library of Mathematical Functions*, sections [3.11](https://dlmf.nist.gov/3.11) and [18.3](https://dlmf.nist.gov/18.3).
11. E. W. Weisstein, [*Chebyshev Approximation Formula*](https://mathworld.wolfram.com/ChebyshevApproximationFormula.html), MathWorld.
12. G. H. Kaplan, *The IAU Resolutions on Astronomical Reference Systems, Time Scales, and Earth Rotation Models: Explanation and Implementation*, U.S. Naval Observatory Circular 179 (2005), [arXiv:astro-ph/0602086](https://arxiv.org/abs/astro-ph/0602086).
13. NAIF, documentation of the SPICE Toolkit: *Time* and *Rotation* Required Reading, and the page *Common Problems*.
14. NAIF, file of leap seconds `naif0012.tls`, part of the installation.
15. ERFA, *Essential Routines for Fundamental Astronomy*, version 2.0.1.
16. IAU Working Group "Nomenclature for Fundamental Astronomy", proposal for the resolution *Re-definition of Barycentric Dynamical Time, TDB* (2006), adopted as Resolution B3 of the General Assembly of 2006 according to the notes of [15].
17. Bureau International des Poids et Mesures, annual report on time activities, relations of UTC and TAI with GPS time.
