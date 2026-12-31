# 10. Frames and time

This chapter explains how Halo turns axes, how a state is carried between inertial axes and the rotating frame of two real bodies, how the positions of the bodies are stored, how the Earth is turned at a given moment, and how the time scales are related. The modules are [`rotations`](../../src/halo/rotations.py), [`synodic`](../../src/halo/synodic.py), [`spice`](../../src/halo/spice.py), [`earth`](../../src/halo/earth.py) and [`time`](../../src/halo/time.py). Numbers in square brackets refer to the sources at the end.

**Contents**

- [10.1 Rotations](#101-rotations)
- [10.2 The frame of two real bodies](#102-the-frame-of-two-real-bodies)
- [10.3 From one rotating frame to another](#103-from-one-rotating-frame-to-another)
- [10.4 Tables of the positions of bodies](#104-tables-of-the-positions-of-bodies)
- [10.5 The turning Earth](#105-the-turning-earth)
- [10.6 Time scales](#106-time-scales)
- [10.7 Functions](#107-functions)
- [Sources](#sources)

## 10.1 Rotations

A matrix $C$ in this chapter takes the components of a vector in the old axes to its components in the new axes. The vector itself does not move. The rows of $C$ are the new axes, written in the old ones, so $C^{-1} = C^{\mathsf T}$. For a turn of the axes by the angle $\alpha$ about the first, second or third axis

```math
R_1 = \begin{pmatrix} 1 & 0 & 0 \\ 0 & \cos\alpha & \sin\alpha \\ 0 & -\sin\alpha & \cos\alpha \end{pmatrix}, \quad
R_2 = \begin{pmatrix} \cos\alpha & 0 & -\sin\alpha \\ 0 & 1 & 0 \\ \sin\alpha & 0 & \cos\alpha \end{pmatrix}, \quad
R_3 = \begin{pmatrix} \cos\alpha & \sin\alpha & 0 \\ -\sin\alpha & \cos\alpha & 0 \\ 0 & 0 & 1 \end{pmatrix}
\qquad\text{(10.1)}
```

([1], equations 4.32 to 4.34). For turns one after the other the matrix of the last turn stands on the left. The matrix $R(\theta)$ of [section 1.3](01-models.md#13-a-frame-that-turns-and-stretches) goes from the rotating axes to the fixed ones and is $R_3(\theta)^{\mathsf T}$.

**Theorem 10.1.** *A turn of the axes by the angle $`\theta`$ about the unit vector $`\hat a`$ has the matrix*

```math
C = \cos\theta\, I + (1 - \cos\theta)\, \hat a\hat a^{\mathsf T} - \sin\theta\, [\hat a]_\times
  = (q_0^2 - q \cdot q)\, I + 2qq^{\mathsf T} - 2q_0[q]_\times ,
\qquad\text{(10.2)}
```

*with $`q_0 = \cos\frac\theta2`$, $`q = \hat a\sin\frac\theta2`$, and $`[\hat a]_\times r = \hat a \times r`$.*

*Proof.* The components of a fixed vector $r$ in the turned axes are the components in the old axes of the vector that is turned by $-\theta$. The part of $r$ along $\hat a$ stays. The part $r_\perp$ across it becomes $\cos\theta\thinspace r_\perp - \sin\theta\thinspace \hat a \times r$. With $r_\perp = r - \hat a(\hat a \cdot r)$ this is the first form. The second one follows from $\cos\theta = q_0^2 - q \cdot q$, $1 - \cos\theta = 2\sin^2\frac\theta2$ and $\sin\theta = 2\sin\frac\theta2\cos\frac\theta2$. ∎

The four numbers $(q_0, q)$ are the quaternion, or the Euler parameters of [2], equation 3.92. From (10.2)

```math
1 + C_{11} + C_{22} + C_{33} = 4q_0^2, \qquad 1 + 2C_{kk} - (C_{11} + C_{22} + C_{33}) = 4q_k^2 ,
\qquad\text{(10.3)}
```

and the differences and sums of the elements beside the diagonal give the products $4q_0q_k$ and $4q_jq_k$. `rotations.quaternion` starts with the largest of the four squares, so it never divides by a small number.

`rotations.Sequence` multiplies the matrices of a sequence of turns, in numbers and written out with symbols. `rotations.euler_angles(C, axes)` returns the three angles of a given sequence. If the first and the third axis become parallel, only the sum or the difference of their angles is defined; the function sets the third angle to zero and reports it.

**Axes that turn.** If the new axes turn with the angular velocity $\omega$, in components of the new axes, then

```math
r' = Cr, \qquad v' = Cv - \omega \times r', \qquad
\begin{pmatrix} r' \\ v' \end{pmatrix} = \begin{pmatrix} C & 0 \\ -[\omega]_\times C & C \end{pmatrix} \begin{pmatrix} r \\ v \end{pmatrix} .
\qquad\text{(10.4)}
```

`rotations.state_matrix` returns this matrix.

## 10.2 The frame of two real bodies

The distance and the direction of two real bodies change in time. A frame that follows them is needed to carry an orbit of the circular problem into the ephemeris model and back.

Let $R$, $V$ and $A$ be the position, velocity and acceleration of the second body relative to the first one in inertial axes, $L = \lvert R \rvert$ and $h = \lvert R \times V \rvert$. The axes are

```math
\hat x = \frac RL, \qquad \hat z = \frac{R \times V}{h}, \qquad \hat y = \hat z \times \hat x .
\qquad\text{(10.5)}
```

**Theorem 10.2.** *The components of the angular velocity along these axes, and the rate of the distance, are*

```math
\omega = \left( \frac{L\,(A \cdot \hat z)}{h},\ 0,\ \frac{h}{L^2} \right), \qquad \dot L = V \cdot \hat x .
\qquad\text{(10.6)}
```

*Proof.* The axes move with $\dot{\hat x} = \omega \times \hat x = \omega_z\hat y - \omega_y\hat z$. From $V = \dot L\hat x + L\dot{\hat x}$ one finds $\dot L = V \cdot \hat x$, $\omega_z = V \cdot \hat y/L = h/L^2$, and $\omega_y = -V \cdot \hat z/L = 0$. The derivative of $h\hat z = R \times V$ is $R \times A$, so $\dot{\hat z} \cdot \hat y = (R \times A) \cdot \hat y/h = L\thinspace (\hat x \times A) \cdot \hat y/h = -L\thinspace (A \cdot \hat z)/h$. On the other hand $\dot{\hat z} \cdot \hat y = (\omega \times \hat z) \cdot \hat y = -\omega_x$. ∎

The first component describes the turning of the orbit plane. It is zero for two bodies that attract only each other.

Let $C$ be the matrix with the rows (10.5), $\mu$ the mass ratio, and $r$, $v$ the inertial state relative to the first body. The origin of the frame is the barycentre of the pair at $\mu R$. The unit of length is the distance $L$ of the moment, and the unit of time is $1/\omega_z$. Then

```math
q = C\,(r - \mu R), \qquad \dot q = C\,(v - \mu V) - \omega \times q, \qquad
\xi = \frac qL, \qquad \xi' = \frac{1}{\omega_z} \left( \frac{\dot q}{L} - \frac{\dot L}{L^2}\, q \right) .
\qquad\text{(10.7)}
```

The last equation is the derivative of $q/L$. In these coordinates the bodies stand still at $-\mu$ and $1 - \mu$ on the first axis, although their real distance changes. The place $\xi$ and the axes are those of equations (1) to (3) of Dei Tos and Topputo [3], where the vector product for the third axis is printed in the opposite order. Their unit of time (4) belongs to the mean distance over a long interval and is constant, whereas $1/\omega_z$ is the unit of the moment. Their velocities therefore differ from $\xi'$ by the ratio of the two units. `synodic.convert(state, et, old, new)` evaluates (10.7) and its inverse; $R$ and $V$ come from the ephemeris, and $A$ is a central difference of $V$. `synodic.conversion` returns every intermediate number.

`spice.synodic_to_inertial` and `spice.inertial_to_synodic` do the same with the derivative of $C$ as a central difference.

The unit of time changes during the motion. The time in these units since a first moment is the angle

```math
\tau(t) = \int_{t_0}^{t} \omega_z\, dt ,
\qquad\text{(10.8)}
```

which `synodic.Turned` returns together with its inverse. On a circular orbit it is $(t - t_0)/t^\ast$.

## 10.3 From one rotating frame to another

With real positions the state goes through inertial axes, by the inverse of (10.7) for the first pair and (10.7) for the second one. `synodic.convert` accepts these names:

| Name | Frame |
| --- | --- |
| `EM` | Earth and Moon |
| `SE`, `SE*` | Sun and barycentre of Earth and Moon; Sun and Earth alone |
| `SM`, `SJ` | Sun and Mars, Sun and Jupiter |
| `J2000/EARTH`, `J2000/SUN` | inertial axes of the mean equator of the epoch J2000, in km and km/s |
| `ECLIPJ2000/EARTH`, `ECLIPJ2000/SUN` | the same, turned about the first axis by the obliquity 84381.448″ to the ecliptic |

In the bicircular model all orbits are circles in one plane, and a direct formula exists. Let the pair 1 (Earth and Moon) have the units $l_1$, $t_1$, and the pair 2 (Sun and the barycentre of pair 1) the units $l_2$, $t_2$ and the mass ratio $\mu_2$. The angle from the first axis of frame 2 to that of frame 1 is $\theta$.

**Theorem 10.3.** *With $`\kappa = l_1/l_2`$, $`g = t_2/t_1`$ and the matrices $`R`$ and $`K`$ of (1.4) and (1.5), a state $`(\xi, \xi')`$ in frame 1 is in frame 2*

```math
\rho = \kappa R(\theta)\,\xi + \begin{pmatrix} 1 - \mu_2 \\ 0 \\ 0 \end{pmatrix}, \qquad
\rho' = \kappa \left[\, g R(\theta)\,\xi' + (g - 1)\, K R(\theta)\,\xi \,\right] .
\qquad\text{(10.9)}
```

*Proof.* The origin of frame 1 is the second body of pair 2, at rest at $1 - \mu_2$. This gives the first equation. The frames turn at the rates $1/t_1$ and $1/t_2$, so $\dot\theta = 1/t_1 - 1/t_2$ and $\dot R = \dot\theta KR$. A derivative with respect to the time of frame 2 is $t_2$ times the one with respect to $t$, and $\dot\xi = \xi'/t_1$. Then $\rho' = t_2\kappa\thinspace (R\xi'/t_1 + \dot\theta KR\xi)$. ∎

`synodic.circular(small, large)` returns an object with this transformation (`forward`) and its inverse (`back`).

## 10.4 Tables of the positions of bodies

The positions of the planets and the Moon come from the ephemeris DE440 through the library SPICE. SPICE cannot be called from several threads. `spice.EphemerisTable` therefore samples the positions once and stores polynomials that the Fortran code evaluates.

The time is divided into pieces of the length $H$ (`seg`, in seconds). The ephemeris model of [section 1.11](01-models.md#111-the-ephemeris-model) uses pieces of `seg_days`, 1 day by default. On each piece, with $s \in [-1, 1]$, every coordinate is represented by $N$ (`ncoef`, 12 by default) Chebyshev polynomials $T_n(\cos\vartheta) = \cos n\vartheta$,

```math
p(s) = \sum_{n=0}^{N-1} c_n T_n(s), \qquad
c_n = \frac{2 - \delta_{n0}}{N} \sum_{k=0}^{N-1} f(s_k)\, T_n(s_k), \qquad
s_k = \cos\frac{\pi(k + \frac12)}{N} .
\qquad\text{(10.10)}
```

**Theorem 10.4.** *The polynomial (10.10) agrees with $`f`$ at the points $`s_k`$, and if $`f`$ has $`N`$ continuous derivatives with respect to time,*

```math
\lvert f - p \rvert \le \frac{2}{N!} \left( \frac H4 \right)^N \max \left\lvert \frac{d^Nf}{dt^N} \right\rvert .
\qquad\text{(10.11)}
```

*Proof.* Let $\vartheta_k = \pi(k + \frac12)/N$. For $0 < j < 2N$ the geometric sum gives $\sum_k\cos j\vartheta_k = \sin(j\pi)/(2\sin\frac{j\pi}{2N}) = 0$. From $2\cos m\vartheta\cos n\vartheta = \cos(m + n)\vartheta + \cos(m - n)\vartheta$ it follows that $\sum_k T_m(s_k)T_n(s_k)$ is zero for $m \ne n$, $N/2$ for $m = n > 0$ and $N$ for $m = n = 0$. So the coefficients of the interpolating polynomial, of degree below $N$, are those in (10.10).

For the error, fix $s$ and let $w(\sigma) = \prod_k(\sigma - s_k)$. The function $f(\sigma) - p(\sigma) - w(\sigma)\thinspace (f(s) - p(s))/w(s)$ has the $N + 1$ zeros $s_k$ and $s$. By Rolle's theorem its derivative of order $N$ has a zero $\zeta$, which gives $f(s) - p(s) = w(s)f^{(N)}(\zeta)/N!$. The leading coefficient of $T_N$ is $2^{N-1}$, so $w = 2^{1-N}T_N$ and $\lvert w \rvert \le 2^{1-N}$. A derivative with respect to $s$ is $H/2$ times one with respect to time. ∎

The sum is evaluated with Clenshaw's recurrence. With $b_{N+1} = b_N = 0$ and $b_n = 2sb_{n+1} - b_{n+2} + c_n$ for $n = N - 1, \dots, 1$, the result is $p = sb_1 - b_2 + c_0$; to verify it, replace $c_n$ by the $b_n$ and use $T_{n+1} = 2sT_n - T_{n-1}$. The velocities are the derivative of $p$. `EphemerisTable.fit_error` compares the table with SPICE at one point in each of up to 200 pieces and returns the largest difference of a coordinate.

## 10.5 The turning Earth

`earth.earth_fixed(et)` returns the matrix from the inertial axes J2000 to the axes fixed to the Earth. It is the product of three parts,

```math
C = W\, R_3(\theta_G)\; \left[ R_1(-\varepsilon - \Delta\varepsilon)\, R_3(-\Delta\psi)\, R_1(\varepsilon) \right]\; \left[ R_3(-z)\, R_2(\vartheta)\, R_3(-\zeta) \right] .
\qquad\text{(10.12)}
```

The last bracket is the precession with the angles of the model IAU 2006 [4]. The first bracket is the nutation, with $\Delta\psi$ and $\Delta\varepsilon$ from the ten largest terms of the model IAU 2000B [5], and $\varepsilon$ is the mean obliquity. $\theta_G$ is the sidereal time,

```math
\theta_G = \theta_E + p(T) + \Delta\psi\cos\varepsilon + 0.00264''\sin\Omega_M, \qquad
\theta_E = 2\pi\,(0.7790572732640 + 1.00273781191135448\, D) ,
\qquad\text{(10.13)}
```

where $D$ is the number of days of UT1 since the noon of 1 January 2000, $T$ the time in Julian centuries, $\Omega_M$ the node of the Moon and $p(T)$ the polynomial for the precession in right ascension of [6]. $W$ is the motion of the pole.

The formulas and constants were compared with ERFA, the free version of the reference routines of the International Astronomical Union [7]. The angles $\theta_E$ and $\theta_E + p(T)$ of `Epoch.era` and `Epoch.gmst` agree with `era00` and `gmst06` to all digits at three dates between 1990 and 2028. With the same UT1 the matrix (10.12) agrees with `c2t06a` within 2 m on the surface of the Earth ([validation](../validation.md)).

Without further data UT1 is taken as UTC, from which it differs by less than 0.9 s, or 0.42 km at the equator. A table of the International Earth Rotation Service with UT1 and the position of the pole is used after `time.set_default_eop(EOPTable.from_finals2000a(path))`.

For other bodies `earth.body_fixed(body, et)` returns the axes of the constants file of SPICE.

## 10.6 Time scales

All times in Halo are seconds of TDB since 1 January 2000, 12:00 TDB, which SPICE calls ET. `spice.utc2et` and `spice.et2utc` convert dates. The class `time.Epoch` stores the day and the seconds of the day separately, so that it keeps the rounding error of a date far below that of a single number.

| Scale | Relation |
| --- | --- |
| TAI | atomic time |
| TT | $\mathrm{TT} = \mathrm{TAI} + 32.184$ s |
| GPS, GST | $\mathrm{TAI} - 19$ s |
| UTC | $\mathrm{TAI}$ minus the number of leap seconds, 37 s since 2017 |
| UT1 | the angle (10.13) of the Earth; from a table |
| TDB | time for the motion of the planets, (10.14) |
| TCG, TCB | coordinate times for the surroundings of the Earth and for the solar system, (10.15) |

SPICE uses the largest periodic term of the difference between TDB and TT,

```math
\mathrm{TDB} - \mathrm{TT} = 0.001657\,\mathrm s\, \sin(M + 0.01671\sin M), \qquad
M = 6.239996 + 1.99096871 \cdot 10^{-7}\, t ,
\qquad\text{(10.14)}
```

with $t$ in seconds since J2000; the constants are in its file of leap seconds [8]. Between 1990 and 2050 the result differs from the full series in ERFA by less than 0.00004 s. The other two scales run at different rates,

```math
\mathrm{TT} = \mathrm{TCG} - L_G\,(\mathrm{TCG} - T_0), \qquad
\mathrm{TDB} = \mathrm{TCB} - L_B\,(\mathrm{TCB} - T_0) - 0.0000655\,\mathrm s ,
\qquad\text{(10.15)}
```

with $L_G = 6.969290134 \cdot 10^{-10}$, $L_B = 1.550519768 \cdot 10^{-8}$ and $T_0$ the Julian date 2443144.5003725 [6]. `Epoch.to_scale` agrees with the routines `tttcg` and `tdbtcb` of ERFA within $10^{-10}$ s.

## 10.7 Functions

| Name | Meaning |
| --- | --- |
| `rotations.elementary`, `rotations.Sequence`, `rotations.euler_angles`, `rotations.axis_angle`, `rotations.quaternion`, `rotations.state_matrix` | section 10.1 |
| `synodic.convert(state, et, old, new)`, `synodic.convert_many`, `synodic.conversion`, `synodic.Turned` | section 10.2 |
| `synodic.circular(small, large)` | section 10.3 |
| `spice.EphemerisTable` | section 10.4 |
| `spice.state`, `spice.position`, `spice.xform` | states of bodies and matrices between frames, from SPICE |
| `spice.load_default`, `spice.load`, `spice.gm`, `spice.radius` | data files and constants |
| `earth.earth_fixed`, `earth.body_fixed` | section 10.5 |
| `time.Epoch`, `time.EOPTable`, `spice.utc2et`, `spice.et2utc` | section 10.6 |
| `jpl.horizons_vectors`, `jpl.horizons_spk`, `jpl.sbdb`, `jpl.periodic_orbits` | data from the servers of JPL, kept on disk after the first request |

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
2. H. Schaub and J. L. Junkins, *Analytical Mechanics of Aerospace Systems* (2002), sections 3.3 and 3.4.
3. D. A. Dei Tos and F. Topputo, *Trajectory refinement of three-body orbits in the real solar system model*, Advances in Space Research 59, 2117–2132 (2017).
4. N. Capitaine, P. T. Wallace and J. Chapront, *Expressions for IAU 2000 precession quantities*, Astronomy & Astrophysics 412, 567 (2003).†
5. D. D. McCarthy and B. J. Luzum, *An abridged model of the precession-nutation of the celestial pole*, Celestial Mechanics and Dynamical Astronomy 85, 37 (2003).†
6. G. Petit and B. Luzum (eds.), *IERS Conventions (2010)*, IERS Technical Note 36, chapters 5 and 10.†
7. ERFA, *Essential Routines for Fundamental Astronomy*, version 2.0.1.
8. NAIF, file of leap seconds `naif0012.tls`, part of the installation.

Works marked † were not available for the check; see the [introduction](README.md#sources).
