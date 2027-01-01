# 1. Models and equations of motion

The analysis of a trajectory begins with the choice of a dynamical model. A simple model permits general statements, for example on first integrals, equilibrium points and symmetries, whereas a detailed model is required to predict the motion of a spacecraft on a given date. The library therefore contains a sequence of models, from the attraction of a single point mass to that of bodies with positions from an ephemeris. This chapter derives the equations of motion of every dynamical model in [`halo.models`](../../src/halo/models.py) from Newton's law of gravitation. It also establishes the properties on which the later chapters rely: the Jacobi constant, the five libration points, the linearised motion about them, and the perturbing accelerations of the ephemeris model. Numbers in square brackets refer to the [sources](#sources) at the end of the chapter; the notation is explained in the [introduction](README.md).

**Contents**

- [1.1 The interface of a model](#11-the-interface-of-a-model)
- [1.2 The two-body problem](#12-the-two-body-problem)
- [1.3 Rotating and pulsating reference frames](#13-rotating-and-pulsating-reference-frames)
- [1.4 The circular restricted three-body problem](#14-the-circular-restricted-three-body-problem)
- [1.5 The Jacobi constant](#15-the-jacobi-constant)
- [1.6 Equilibrium points](#16-equilibrium-points)
- [1.7 Linear motion near the equilibrium points](#17-linear-motion-near-the-equilibrium-points)
- [1.8 The elliptic restricted three-body problem](#18-the-elliptic-restricted-three-body-problem)
- [1.9 The bicircular problem](#19-the-bicircular-problem)
- [1.10 The bicircular problem in the Sun–Earth frame](#110-the-bicircular-problem-in-the-sunearth-frame)
- [1.11 The ephemeris model](#111-the-ephemeris-model)
- [1.12 Oblateness](#112-oblateness)
- [1.13 Solar radiation pressure and shadow](#113-solar-radiation-pressure-and-shadow)
- [1.14 Gravity field in spherical harmonics](#114-gravity-field-in-spherical-harmonics)
- [1.15 Hill's problem](#115-hills-problem)
- [1.16 The restricted four-body problem with elliptic and inclined orbits](#116-the-restricted-four-body-problem-with-elliptic-and-inclined-orbits)
- [1.17 Comparison of the models](#117-comparison-of-the-models)
- [Sources](#sources)

## 1.1 The interface of a model

A dynamical model is defined by the right-hand side of a first-order system for the state $x = (r, v)$, which consists of the position $r$ and the velocity $v$ of the spacecraft. With the acceleration $a(t, r, v)$, the vector field $f$ and its Jacobian matrix $A$ are ([8], equations 4.4 to 4.16)

```math
\dot x = f(t, x) = \begin{pmatrix} v \\ a(t, r, v) \end{pmatrix},
\qquad
A(t, x) = \frac{\partial f}{\partial x} = \begin{pmatrix} 0 & I \\ G & H \end{pmatrix},
\qquad
G = \frac{\partial a}{\partial r}, \quad H = \frac{\partial a}{\partial v}.
\qquad\text{(1.1)}
```

Here $I$ is the $3 \times 3$ identity matrix. The $3 \times 3$ matrix $G$ contains the partial derivatives of the acceleration with respect to the position, and $H$ those with respect to the velocity. In an inertial frame $H$ vanishes for all models of this chapter, because none of their accelerations depends on the velocity. For every model, $a$, $G$ and $H$ are evaluated in the same Fortran routine (`accel` in [`fortran/md_models.f90`](../../fortran/md_models.f90)), so that the state and its partial derivatives with respect to the initial state refer to the same equations of motion.

| Name | Meaning |
| --- | --- |
| `model.f(t, x)` | the vector field $f$, six components |
| `model.A(t, x)` | the matrix $A$, 6 × 6 |
| `model.lstar`, `model.tstar`, `model.vstar` | the units of length [km], time [s] and speed [km/s] of the model |
| `model.to_dim(x)`, `model.from_dim(x)` | conversion of states from model units to km and km/s, and the inverse conversion |
| `model.integral(x)` | the first integral, if the model has one: the energy for two bodies, the Jacobi constant for the circular problem |
| `model.to_dict()`, `models.model_from_dict(d)` | a model as plain data, and its reconstruction |

The units enter the equations only through three conversions: a length is divided by `lstar`, a time by `tstar`, and a gravitational parameter is multiplied by `tstar**2 / lstar**3`.

```python
import numpy as np
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
x = np.array([0.83, 0.01, 0.02, 0.03, 0.12, -0.01])
h = 1e-6
A = np.column_stack([(m.f(0, x + h * e) - m.f(0, x - h * e)) / (2 * h) for e in np.eye(6)])
print("unit of length [km], of time [d]", m.lstar, m.tstar / 86400)
print("largest difference between A and finite differences", abs(A - m.A(0, x)).max())
```

## 1.2 The two-body problem

The simplest model is the motion of a spacecraft of negligible mass about one point mass. It is the basis of the orbital elements of [chapter 9](09-orbits-about-a-body.md) and of the patched conics of [chapter 6](06-interplanetary.md), and it approximates every other model of this chapter close to one of the attracting bodies. The body has the gravitational parameter $\mu_0$, the product of the gravitational constant and its mass. The acceleration ([6], equation 2.22) and its gradient ([8], equation 4.28) are

```math
\ddot r = -\mu_0 \frac{r}{\lvert r \rvert^3},
\qquad
G = \mu_0 \left( \frac{3\, r r^{\mathsf T}}{\lvert r \rvert^5} - \frac{I}{\lvert r \rvert^3} \right).
\qquad\text{(1.2)}
```

The gradient $G$ follows from $\partial \lvert r \rvert^{-3} / \partial r = -3 r^{\mathsf T} \lvert r \rvert^{-5}$. In the library this model is `TwoBody(mu, lstar=1, tstar=1)`. The specific energy

```math
E = \tfrac12 \lvert v \rvert^2 - \frac{\mu_0}{\lvert r \rvert}
\qquad\text{(1.3)}
```

is constant along every solution ([6], equation 2.57), because $\dot E = v \cdot \dot v + \mu_0\thinspace r \cdot v / \lvert r \rvert^3 = 0$ by (1.2). The solution in closed form and its derivatives are given in [chapter 2](02-propagation.md#24-two-body-propagation-in-closed-form), the orbital elements in [chapter 9](09-orbits-about-a-body.md).

## 1.3 Rotating and pulsating reference frames

The restricted three-body models of this chapter are formulated in a frame that follows the two primaries. Its kinematic relations are derived here once, for a moving origin, a variable rate of rotation and a variable unit of length; the individual models are special cases.

Let the axes of the frame be rotated about the $z$ axis of an inertial frame by the angle $\theta(t)$, let the origin be at $B(t)$, and let $l(t) > 0$ be the unit of length. A point with the coordinates $\xi$ in the moving frame then has the inertial position

```math
X = B(t) + l(t)\, R(\theta(t))\, \xi,
\qquad
R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{pmatrix}
\qquad\text{(1.4)}
```

([4], equation 3, with an arbitrary rotation matrix). The derivative of the rotation matrix is $\dot R = \dot\theta R K$ ([2], equations 2.3.2 and 2.3.3, with $J = -K$), where $K$ is the constant matrix

```math
K = \begin{pmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix},
\qquad
K^2 = -\begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \end{pmatrix}.
\qquad\text{(1.5)}
```

**Lemma 1.1.** *Let $`B`$, $`l`$, $`\theta`$ and $`\xi`$ be twice differentiable functions of the time. The inertial velocity and the inertial acceleration of the point (1.4) are*

```math
\begin{aligned}
\dot X &= \dot B + R \left[\, l \dot\xi + \dot l\, \xi + l \dot\theta K \xi \,\right], \\
\ddot X &= \ddot B + R \left[\, l \ddot\xi + 2 (\dot l + l \dot\theta K)\, \dot\xi
          + \left( \ddot l + (2 \dot l \dot\theta + l \ddot\theta) K + l \dot\theta^2 K^2 \right) \xi \,\right].
\end{aligned}
\qquad\text{(1.6)}
```

*Proof.* The first line follows from (1.4) by the product rule and $\dot R = \dot\theta R K$. In its derivative, the bracket contributes $l\ddot\xi + \dot l \dot\xi + \dot l \dot\xi + \ddot l \xi + (\dot l \dot\theta + l \ddot\theta) K \xi + l \dot\theta K \dot\xi$, and the derivative of the factor $R$ contributes $\dot\theta K (l \dot\xi + \dot l \xi + l \dot\theta K \xi)$. Collecting the coefficients of $\dot\xi$ and $\xi$ yields the second line. ∎

The second line contains the kinematic terms of equation 5 of [4] and equation 8 of [5], which hold for an arbitrary rotation, restricted to a rotation about the $z$ axis. For a constant unit of length the two lines reduce to equations 1.66 and 1.70 of [6].

If the two primaries move on a Keplerian orbit about each other with the distance $l$, the specific angular momentum $h$ and the total gravitational parameter $\mu_0$, and if $\theta$ is the polar angle of this orbit, two coefficients of (1.6) simplify, because ([1], page 593, relations a to c)

```math
l^2 \dot\theta = h \;\Rightarrow\; 2 \dot l \dot\theta + l \ddot\theta = 0,
\qquad
\ddot l = l \dot\theta^2 - \frac{\mu_0}{l^2}.
\qquad\text{(1.7)}
```

## 1.4 The circular restricted three-body problem

The circular restricted three-body problem (CR3BP) describes the motion of a spacecraft of negligible mass under the gravitational attraction of two point masses. These masses, $m_1 \ge m_2$, are called the larger and the smaller primary; they move on circular orbits about their barycentre at the constant distance $L$ from each other. With the gravitational constant $G$, the unit of length, the unit of time and the mass parameter are ([2], page 25; [3], equations 3.1 and 3.2)

```math
l^\ast = L, \qquad t^\ast = \sqrt{\frac{L^3}{G(m_1 + m_2)}}, \qquad \mu = \frac{m_2}{m_1 + m_2}.
\qquad\text{(1.8)}
```

In these units the distance between the primaries, the sum of their gravitational parameters and the angular velocity of their motion are equal to 1, and one revolution lasts $2\pi$. In the rotating frame with the origin at the barycentre and the $x$ axis directed from the larger to the smaller primary, the larger primary is at rest at $(-\mu, 0, 0)$ and the smaller primary at $(1 - \mu, 0, 0)$.

**Equations of motion.** Let $r = (x, y, z)$ be the position in the rotating frame. Setting $l = 1$, $\dot\theta = 1$ and $\ddot B = 0$ in Lemma 1.1 yields the inertial acceleration $\ddot X = R\thinspace (\ddot r + 2 K \dot r + K^2 r)$, which equals the sum of the gravitational attractions of the two primaries. With the distances from the primaries ([3], equations 3.8 and 3.9),

```math
r_1^2 = (x + \mu)^2 + y^2 + z^2, \qquad r_2^2 = (x - 1 + \mu)^2 + y^2 + z^2
\qquad\text{(1.9)}
```

and the pseudo-potential ([3], equation 3.22)

```math
\Omega(x, y, z) = \tfrac12 (x^2 + y^2) + \frac{1 - \mu}{r_1} + \frac{\mu}{r_2},
\qquad\text{(1.10)}
```

the three components are ([3], equations 3.19 to 3.21)

```math
\ddot x - 2 \dot y = \frac{\partial \Omega}{\partial x}, \qquad
\ddot y + 2 \dot x = \frac{\partial \Omega}{\partial y}, \qquad
\ddot z = \frac{\partial \Omega}{\partial z},
\qquad\text{(1.11)}
```

with the partial derivatives

```math
\begin{aligned}
\Omega_x &= x - \frac{(1 - \mu)(x + \mu)}{r_1^3} - \frac{\mu (x - 1 + \mu)}{r_2^3}, \\
\Omega_y &= y \,(1 - S), \qquad \Omega_z = -z\, S, \qquad S = \frac{1 - \mu}{r_1^3} + \frac{\mu}{r_2^3}.
\end{aligned}
\qquad\text{(1.12)}
```

([3], equations 3.16 to 3.18; [1], section 10.2.1). The term $\frac12 (x^2 + y^2)$ of the pseudo-potential results from $-K^2 r$, and the terms $2\dot y$ and $-2\dot x$ result from $-2K\dot r$. The planar equations are equations 52 and 58 in chapter 1 of [1]; there the larger primary is also on the negative $x$ axis, but $r_1$ denotes the distance from the smaller primary and $r_2$ that from the larger one. The function $\Omega$ of [1] contains the additional constant $\frac12\mu(1 - \mu)$ (equation 49), which has no effect on the equations of motion.

**The matrix $A$.** The second partial derivatives of $\Omega$ are the elements of $G$, and $H = -2K$. From (1.12),

```math
\begin{aligned}
\Omega_{xx} &= 1 - S + \frac{3(1 - \mu)(x + \mu)^2}{r_1^5} + \frac{3\mu(x - 1 + \mu)^2}{r_2^5}, &
\Omega_{xy} &= \left[ \frac{3(1 - \mu)(x + \mu)}{r_1^5} + \frac{3\mu(x - 1 + \mu)}{r_2^5} \right] y, \\
\Omega_{yy} &= 1 - S + S_5\, y^2, &
\Omega_{xz} &= \left[ \frac{3(1 - \mu)(x + \mu)}{r_1^5} + \frac{3\mu(x - 1 + \mu)}{r_2^5} \right] z, \\
\Omega_{zz} &= -S + S_5\, z^2, \qquad S_5 = \frac{3(1 - \mu)}{r_1^5} + \frac{3\mu}{r_2^5}, &
\Omega_{yz} &= S_5\, y z.
\end{aligned}
\qquad\text{(1.13)}
```

The derivatives in the plane are equations 3.128 to 3.134 of [3]; those with respect to $z$ follow from (1.12) in the same way.

**Functions**

| Name | Meaning |
| --- | --- |
| `CR3BP.system("earth-moon")` | a named pair of primaries: `"earth-moon"`, `"sun-earth"`, `"jupiter-europa"`, … ; the mass of the moons of a planet is included in Sun–planet pairs |
| `CR3BP.from_bodies(p1, p2, distance=None)` | the same from two names and, optionally, another distance [km] |
| `CR3BP(mu, lstar, tstar, primaries)` | any other pair |
| `m.lagrange_points()` | dictionary with the positions of L1 to L5 |
| `m.jacobi(x)` | the constant of section 1.5, for one state or for rows of states |
| `m.primary_positions()`, `m.primary_radii_lu()` | the positions and the radii of the primaries, in units of $l^\ast$ |
| `m.min_altitudes_km(points)` | the minimum altitudes of a trajectory above the surfaces of both primaries [km] |

For the Earth–Moon pair the constants are those of the JPL catalogue of periodic orbits, $\mu = 0.01215058560962404$ and $l^\ast = 389{,}703.265$ km ([10]), so that states of the catalogue can be used without conversion. This $l^\ast$ differs from the semi-major axis of the lunar orbit, 384,400 km ([3], table A.5).

## 1.5 The Jacobi constant

The equations of motion (1.11) are autonomous and possess a first integral, which bounds the region accessible to the spacecraft.

**Theorem 1.2.** *Along every solution of (1.11) the quantity*

```math
C = 2\,\Omega(x, y, z) - (\dot x^2 + \dot y^2 + \dot z^2)
\qquad\text{(1.14)}
```

*the Jacobi constant, is constant.*

*Proof.* With $v = (\dot x, \dot y, \dot z)$ the equations of motion (1.11) read $\dot v = \nabla\Omega - 2 K v$. Differentiating (1.14) and substituting $\dot v$ yields

```math
\dot C = 2\, \nabla\Omega \cdot v - 2\, v \cdot \dot v = 4\, v \cdot K v = 4\,(-\dot x \dot y + \dot y \dot x) = 0.
\qquad\text{(1.15)}
```

∎

The proof follows equations 3.26 to 3.29 of [3]; the same integral is equation 4 in section 10.2.1 of [1].

Several authors add $\mu(1 - \mu)$ to $2\Omega$, so that $C = 3$ at L4 and L5 for every $\mu$ ([1], section 4.5). This convention is used in equation 2.3.14 of [2] and in equation 2.5 of [11]. The library omits the constant, in agreement with [3] and with the values listed in the JPL catalogue [10]. The functions `m.klmr_to_halo_jacobi(C)` and `m.halo_to_klmr_jacobi(C)` convert between the two conventions.

**Forbidden regions.** Since the square of the speed cannot be negative, motion with the constant $C$ is confined to the region $2\Omega \ge C$ ([3], page 70; [2], equation 2.4.2). At a given position a smaller value of $C$ corresponds to a larger speed in the rotating frame, and the accessible region grows as $C$ decreases. Its boundary $2\Omega = C$ is the zero-velocity surface. `cr3bp.zero_velocity_grid` evaluates $2\Omega - C$ on a grid in the plane $z = 0$, and `cr3bp.zero_velocity_surface` computes the zero-velocity surface in space.

**Relation to energy and angular momentum.** Let $V = v + K r$ be the inertial velocity, resolved along the rotating axes. With the specific energy $E = \frac12 \lvert V \rvert^2 - (1 - \mu)/r_1 - \mu / r_2$ and the $z$ component $h_z = (K r) \cdot V$ of the specific angular momentum ([3], equations 3.36 and 3.37),

```math
E - h_z = \tfrac12 \lvert v \rvert^2 + v \cdot K r + \tfrac12 \lvert K r \rvert^2 - v \cdot K r - \lvert K r \rvert^2 - \frac{1 - \mu}{r_1} - \frac{\mu}{r_2}
        = -\tfrac12 C .
\qquad\text{(1.16)}
```

Neither $E$ nor $h_z$ is constant, whereas the combination $C = 2 h_z - 2E$ is constant ([3], page 68). At a large distance from the smaller primary the orbit about the larger primary is approximately Keplerian, with the semi-major axis $a$ in units of $l^\ast$, the eccentricity $e$ and the inclination $i$ to the plane of the primaries. Then $-2E \approx 1/a$ and $h_z \approx \sqrt{a(1 - e^2)} \cos i$ up to terms of the order of $\mu$, which yields **Tisserand's parameter** ([1], section 10.2, equation 46; [3], equations 3.40 to 3.47, for half of this quantity)

```math
C \approx T = \frac1a + 2 \sqrt{a (1 - e^2)} \cos i .
\qquad\text{(1.17)}
```

It is used in chapters [6](06-interplanetary.md) and [7](07-moon-tours.md) to relate the orbits before and after a flyby.

```python
import numpy as np
from halo.models import CR3BP
from halo.propagate import propagate

m = CR3BP.system("earth-moon")
x0 = np.array([0.5, 0.0, 0.1, 0.0, 0.9, 0.2])
sol = propagate(m, x0, 0.0, 20.0)
print("C at the start", m.jacobi(x0))
print("largest change over", round(20 * m.tstar / 86400, 1), "days:", abs(m.jacobi(sol.x) - m.jacobi(x0)).max())
```

## 1.6 Equilibrium points

A spacecraft can remain at rest in the rotating frame only where the gradient of $\Omega$ vanishes, that is, where the attraction of the two primaries and the centrifugal acceleration cancel. These positions are the equilibrium points of the CR3BP, also called libration points, and they are the constant solutions of (1.11).

**Theorem 1.3.** *For $`0 < \mu \le \frac12`$ the equations of motion (1.11) have exactly five equilibrium points. Three of them, the collinear points, lie on the $`x`$ axis, one in each of the intervals $`(-\infty, -\mu)`$, $`(-\mu, 1 - \mu)`$ and $`(1 - \mu, \infty)`$. The other two, the triangular points $`(\frac12 - \mu, \pm\frac{\sqrt3}{2}, 0)`$, form equilateral triangles with the primaries.*

*Proof.* At an equilibrium point $\nabla\Omega = 0$. The third component of this condition, $-zS = 0$, requires $z = 0$, because $S > 0$. The second component, $y(1 - S) = 0$, distinguishes two cases.

*Case $`y \neq 0`$.* Then $S = 1$. From (1.12), the first component can be written as

```math
\Omega_x = x\,(1 - S) - \mu(1 - \mu)\left( \frac{1}{r_1^3} - \frac{1}{r_2^3} \right),
\qquad\text{(1.18)}
```

so that $S = 1$ and $\Omega_x = 0$ imply $r_1 = r_2$. Substituting $r_1 = r_2$ into $S = 1$ then yields $r_1 = r_2 = 1$. These conditions define the two triangular points.

*Case $`y = 0`$.* On the $x$ axis $\Omega_x$ is a function of $x$ alone, with the derivative $\Omega_{xx} = 1 + 2(1 - \mu)/r_1^3 + 2\mu/r_2^3 > 0$. In each of the three intervals $\Omega_x$ increases monotonically from $-\infty$ to $+\infty$, since the attraction of a primary diverges at its position and the term $x$ dominates at large distances. It therefore vanishes exactly once in each interval. ∎

The theorem and its proof are given in section 2.5 of [2], and in sections 4.3 and 4.6.4 of [1] for the plane; section 10.2.2 of [1] shows that all equilibrium points lie in the plane of the primaries.

**Implementation.** The function `m.lagrange_points()` computes the three collinear points as roots of $\Omega_x$ with Brent's method. In the numbering used here L1 lies between the primaries, L2 beyond the smaller primary and L3 beyond the larger primary; L4 leads the smaller primary by 60° and L5 trails it by 60° ([2], section 2.5). In [1] the names L1 and L2 are interchanged.

**Distance of L1 and L2.** For small $\mu$, let $x = 1 - \mu + \varrho$ with $\lvert\varrho\rvert \ll 1$. To lowest order (1.12) gives $\Omega_x = 3\varrho - \mu\varrho/\lvert\varrho\rvert^3$, so that on both sides of the smaller primary the equilibrium point is at the distance

```math
r_H = \left( \frac{\mu}{3} \right)^{1/3},
\qquad\text{(1.19)}
```

the **Hill radius** ([2], page 42; [3], equation 3.207). Expansions to higher order in $(\mu/3)^{1/3}$ are given in section 4.4 of [1]. `cr3bp_advanced.hill_radius(m)` returns $r_H$. Several search functions express their step sizes in units of $r_H$, so that the same relative values apply to every pair of primaries.

## 1.7 Linear motion near the equilibrium points

The linearised equations of motion at an equilibrium point determine its stability and supply the initial approximations for the periodic orbits in its vicinity. Let $c$ be the value of $S$ at a collinear point. Since $y = z = 0$ there, (1.13) reduces to ([3], equation 3.136; [2], equation 6.4.1, for the motion in space)

```math
\Omega_{xx} = 1 + 2c, \qquad \Omega_{yy} = 1 - c, \qquad \Omega_{zz} = -c, \qquad \Omega_{xy} = \Omega_{xz} = \Omega_{yz} = 0 .
\qquad\text{(1.20)}
```

**Theorem 1.4.** *For every $`\mu`$ in $`(0, \frac12]`$ the linearised motion at L1, L2 and L3 is the product of a hyperbolic motion in the plane of the primaries, an oscillation in this plane and an oscillation perpendicular to it.*

*Proof.* It is first shown that $c > 1$. At L1 both distances are smaller than 1, so that $c > (1 - \mu) + \mu = 1$. At L2 and L3, (1.18) with $\Omega_x = 0$ and $S = c$ reads

```math
x\,(1 - c) = \mu(1 - \mu)\left( \frac{1}{r_1^3} - \frac{1}{r_2^3} \right).
\qquad\text{(1.21)}
```

At L2, $x > 0$ and $r_1 > r_2$, so that $1 - c < 0$. At L3, $x < 0$ and $r_1 < r_2$, so that again $1 - c < 0$.

By (1.20) the equation in $z$ is $\ddot z = -c z$, an oscillation with the frequency $\sqrt c$. In the plane, $e^{\lambda t}$ solves the linearised equations if

```math
\lambda^4 + (2 - c)\, \lambda^2 + (1 + 2c)(1 - c) = 0,
\qquad
\lambda^2 = \tfrac12 \left[\, c - 2 \pm \sqrt{9c^2 - 8c}\, \right].
\qquad\text{(1.22)}
```

The product of the two values of $\lambda^2$ is $(1 + 2c)(1 - c) < 0$. One of them is positive and yields the pair of real exponents $\pm\lambda$ of a hyperbolic motion; the other is negative and yields an oscillation with the frequency $\omega = \sqrt{-\lambda^2}$. ∎

The planar part of the theorem is proved in section 5.3 of [1] for $0 < \mu < \frac12$, with $\Omega_{yy} < 0$ from section 4.6.2, and the characteristic equation (1.22) is given in section 2.7 of [2]. The motion in space at L1 and L2 is treated in section 6.4 of [2]. The proof above includes $\mu = \frac12$.

The hyperbolic motion makes the collinear points unstable: in the linear approximation almost every small deviation grows exponentially. The two oscillations are the origin of periodic orbits in the vicinity of these points, in the plane and perpendicular to it ([section 3.5](03-periodic-orbits.md#35-families-of-periodic-orbits-in-the-library)).

The oscillation in the plane is an ellipse about the libration point,

```math
x - x_L = -A_x \cos\omega t, \qquad y = \kappa A_x \sin\omega t, \qquad \kappa = \frac{\omega^2 + 1 + 2c}{2\omega},
\qquad\text{(1.23)}
```

where $x_L$ is the $x$ coordinate of the point and $A_x$ the amplitude ([2], equations 6.4.2 and 6.4.3; [1], section 5.3, equations 19 to 21). The ratio $\kappa$ of the semi-axes follows from substituting the first two expressions into $\ddot x - 2\dot y = (1 + 2c)(x - x_L)$. This ellipse is the initial approximation of a planar Lyapunov orbit in [chapter 3](03-periodic-orbits.md).

**Theorem 1.5.** *The linearised motion about L4 and L5 is oscillatory when $`27\mu(1 - \mu) < 1`$, that is for $`\mu < 0.03852`$.*

*Proof.* With $r_1 = r_2 = 1$ equation (1.13) gives $\Omega_{xx} = \frac34$, $\Omega_{yy} = \frac94$ and $\Omega_{xy} = \pm\frac{3\sqrt3}{4}(1 - 2\mu)$. The characteristic equation of the planar motion is

```math
\lambda^4 + (4 - \Omega_{xx} - \Omega_{yy})\lambda^2 + \Omega_{xx}\Omega_{yy} - \Omega_{xy}^2
= \lambda^4 + \lambda^2 + \tfrac{27}{4}\mu(1 - \mu) = 0 .
\qquad\text{(1.24)}
```

Both values of $\lambda^2$ are real, distinct and negative exactly when the discriminant $1 - 27\mu(1 - \mu)$ is positive. The equation in $z$ is $\ddot z = -z$, which is an oscillation for every $\mu$. ∎

The theorem is given in section 5.4 of [1], equations 25 to 27, and in equations 3.141 to 3.145 of [3]. The condition is satisfied for the Earth and the Moon, with $\mu \approx 0.01215$. When $27\mu(1 - \mu) = 1$ the linear solution contains secular terms ([1], section 5.4).

```python
import numpy as np
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
for name, p in m.lagrange_points().items():
    lam = np.linalg.eigvals(m.A(0, np.r_[p, 0, 0, 0]))
    print(name, p[:2].round(6), "C =", round(m.jacobi(np.r_[p, 0, 0, 0]), 6), "largest growth rate", round(lam.real.max(), 4))
```

## 1.8 The elliptic restricted three-body problem

The elliptic restricted three-body problem takes the eccentricity of the orbit of the primaries into account, which is 0.055 for the Moon and 0.206 for Mercury ([3], tables A.5 and A.2). In the model `ER3BP` the primaries move on a Keplerian ellipse. The coordinates are divided by the instantaneous distance between the primaries, so that both primaries are at rest at the same positions as in the CR3BP, and the true anomaly $\nu$ of their orbit replaces the time as the independent variable.

**Theorem 1.6.** *Let the primaries move on a Keplerian ellipse with the semi-major axis 1, the total gravitational parameter 1 and the eccentricity $`0 \le e < 1`$. Let $`\xi = (\xi, \eta, \zeta)`$ be the coordinates of the spacecraft in the frame that rotates with the primaries, divided by the instantaneous distance between them. With primes for derivatives with respect to $`\nu`$ and with $`\Omega`$ from (1.10),*

```math
\begin{aligned}
\xi'' - 2\eta' &= \frac{1}{1 + e\cos\nu}\, \frac{\partial\Omega}{\partial\xi}, \\
\eta'' + 2\xi' &= \frac{1}{1 + e\cos\nu}\, \frac{\partial\Omega}{\partial\eta}, \\
\zeta'' &= \frac{1}{1 + e\cos\nu} \left( \frac{\partial\Omega}{\partial\zeta} - e\cos\nu\; \zeta \right).
\end{aligned}
\qquad\text{(1.25)}
```

*Proof.* In Lemma 1.1 let $\theta = \nu$, $\ddot B = 0$ and $l = p/(1 + e\cos\nu)$ with $p = 1 - e^2$. By (1.7) the term with $2\dot l\dot\nu + l\ddot\nu$ vanishes. The derivatives transform as $\dot\xi = \dot\nu\thinspace \xi'$ and $\ddot\xi = \dot\nu^2 \xi'' + \ddot\nu\thinspace \xi'$, so that the coefficient of $\xi'$ is $l\ddot\nu + 2\dot l\dot\nu + 2 l\dot\nu^2 K = 2 l \dot\nu^2 K$. Equating the acceleration to the attraction of the two primaries yields

```math
l \dot\nu^2 \left( \xi'' + 2K\xi' + K^2 \xi \right) + \ddot l\, \xi
= -\frac{1}{l^2} \left[ \frac{(1 - \mu)(\xi - \xi_1)}{r_1^3} + \frac{\mu(\xi - \xi_2)}{r_2^3} \right],
\qquad\text{(1.26)}
```

where $\xi_1$ and $\xi_2$ are the positions of the primaries. This equation is divided by $l\dot\nu^2$. With $h^2 = p$ and $l^2\dot\nu = h$,

```math
\frac{1}{l^3\dot\nu^2} = \frac{l}{h^2} = \frac{1}{1 + e\cos\nu},
\qquad
\frac{\ddot l}{l\dot\nu^2} = 1 - \frac{1}{l^3\dot\nu^2} = \frac{e\cos\nu}{1 + e\cos\nu}.
\qquad\text{(1.27)}
```

In the plane of the primaries $K^2\xi = -\xi$, and $-\xi + \xi\thinspace e\cos\nu/(1 + e\cos\nu) = -\xi/(1 + e\cos\nu)$. Transferred to the right-hand side, this term completes $\partial\Omega/\partial\xi$ and $\partial\Omega/\partial\eta$. Perpendicular to the plane the matrix $K^2$ has no component and the term $\ddot l\thinspace \zeta$ remains, which yields the third equation. ∎

The proof follows section 10.3.2 of [1], where (1.26) is equation 61 for planar motion and (1.27) follows from the relations a to d on page 593. The spatial equations (1.25) are equations 50′ and 50″ of [1], section 10.3, where the larger primary is at $+\mu$, and equations 14 and 15 of [5], where it is at $-\mu$ as here. For $e = 0$ they reduce to (1.11).

**Variation of the Jacobi constant.** The combination

```math
C_e = \frac{2\Omega - e\cos\nu\; \zeta^2}{1 + e\cos\nu} - \lvert\xi'\rvert^2
\qquad\text{changes as}\qquad
\frac{dC_e}{d\nu} = \frac{e\sin\nu}{(1 + e\cos\nu)^2} \left( 2\Omega + \zeta^2 \right).
\qquad\text{(1.28)}
```

The right-hand sides of (1.25) are the components of the gradient of half of the first term of $C_e$. The calculation of Theorem 1.2 therefore leaves only the contribution of the explicit dependence on $\nu$, and $C_e$ is not constant for $e > 0$. For planar motion (1.28) is the differential form of equation 66 of [1], section 10.3.3. `ER3BP.jacobi(x, nu)` returns the value of (1.14) for the state (1.29), and not $C_e$.

**Time and scale.** The conversion to the state $(r, \dot r)$ in units of the semi-major axis and of the mean motion, with the time $\tau$ in the same units, is

```math
\rho = \frac{1 - e^2}{1 + e\cos\nu}, \qquad
\frac{d\nu}{d\tau} = \frac{(1 + e\cos\nu)^2}{(1 - e^2)^{3/2}}, \qquad
r = \rho\, \xi, \qquad
\dot r = \frac{d\nu}{d\tau} \left( \frac{d\rho}{d\nu}\, \xi + \rho\, \xi' \right).
\qquad\text{(1.29)}
```

The first three expressions are equations 48, 49 and 60 of [1], section 10.3; the fourth is the derivative of the third.

| Name | Meaning |
| --- | --- |
| `ER3BP.system(name, e=None, nu0=0)` | a named pair of primaries with its mean eccentricity, or with a given one |
| `m.scale(nu)` | $\rho$, $d\rho/d\nu$ and $d\nu/d\tau$ |
| `m.pulsating_to_synodic(x, nu)`, `m.synodic_to_pulsating(x, nu)` | equation (1.29) and its inverse |
| `m.nu_to_time(nu)`, `m.time_to_nu(tau)` | Kepler's equation, for any number of revolutions |

For this model the independent variable of `propagate` is the true anomaly.

```python
import numpy as np
from halo.models import CR3BP, ER3BP
from halo.propagate import propagate

m = ER3BP.system("earth-moon")
x0 = m.synodic_to_pulsating(np.array([0.5, 0.0, 0.0, 0.0, 0.9, 0.0]), 0.0)
nu = m.time_to_nu(5.0)                                     # the true anomaly after 5 units of time
end = m.pulsating_to_synodic(propagate(m, x0, 0.0, nu).xf, nu)
circular = propagate(CR3BP.system("earth-moon"), [0.5, 0.0, 0.0, 0.0, 0.9, 0.0], 0.0, 5.0).xf
print("e =", m.e, " true anomaly [deg]", np.degrees(nu))
print("distance from the circular problem [km]", np.linalg.norm(end[:3] - circular[:3]) * m.lstar)
```

## 1.9 The bicircular problem

The bicircular problem extends the CR3BP by the gravitational attraction of a fourth body, which moves on a circular orbit about the barycentre of the primaries ([12], page 344; [2], section 5.3). In the model `BCP` the fourth body is the Sun for a planet and its moon, Jupiter for the Sun and a planet, and Saturn for the Sun and Jupiter. In the units of (1.8) it has the mass $m_s$ and the distance $a_s$ from the barycentre, and its position in the rotating frame is

```math
r_s(t) = a_s \left( \cos\theta_s,\; \sin\theta_s,\; 0 \right), \qquad \theta_s(t) = \theta_{s0} + \omega_s t .
\qquad\text{(1.30)}
```

Here $\theta_{s0}$ is the phase angle at $t = 0$ and $\omega_s$ the angular velocity relative to the rotating frame.

**Derivation.** The origin of the rotating frame is the barycentre of the primaries. It is accelerated by the fourth body; in the rotating axes this acceleration is $\ddot B = m_s r_s / a_s^3$. Transferring the term $\ddot B$ of Lemma 1.1 to the right-hand side yields

```math
\ddot r = \nabla\Omega - 2K\dot r - \varepsilon\, m_s \left( \frac{r - r_s}{\lvert r - r_s \rvert^3} + \frac{r_s}{a_s^3} \right).
\qquad\text{(1.31)}
```

For $\varepsilon = 1$ this is the model of [12], page 344, where the Earth is at $+\mu$, and of equations 4 to 6 of [13]; for planar motion it is given by equations 5.3.1 to 5.3.3 of [2]. The acceleration of the origin is that of a point mass at the barycentre; equation 21 of [5] uses the attraction of the fourth body on each primary instead. The first term in the bracket is called the direct term and the second the indirect term. Near the origin the two terms nearly cancel, and the remainder is the tidal acceleration of the fourth body. The factor $\varepsilon$ is an addition of the library. The physical problem has $\varepsilon = 1$; intermediate values from 0 to 1 are used to continue a solution of the CR3BP into the bicircular problem, as is done with a similar parameter in [12], page 345.

**Parameters.** The angular velocity in the rotating frame is $\omega_s = n_s t^\ast - 1$, where $n_s$ is the mean motion of the fourth body. It is negative for a planet with a moon, because the mean motion of the primaries is larger than that of the Sun. For the Earth–Moon pair the default values are $m_s = 328{,}900.5614$ ([14], table B.3), $a_s = 388.811143$ and $\omega_s = -0.925195985520347$. The last two agree with equations 5.3.6 and 5.3.7 of [2] and with the expressions on page 345 of [12]; both works define the angular velocity with the opposite sign. For the mass, the quotient on page 344 of [12] is 328,900.55 and equation 5.3.5 of [2] gives 328,900.54; both differ from the default by less than one part in ten million.

By Kepler's third law these values correspond to a distance between the Earth and the Moon of about 384,750 km. The library uses them unchanged together with the unit of length $l^\ast$ of section 1.4, which is 1.3 % longer.

**Limits of the model.** The prescribed circular motions of the three massive bodies do not satisfy Newton's equations ([12], page 344; [2], page 128). The model is therefore not a solution of the problem of three massive bodies.

**Variation of the Jacobi constant.** Let $a_4$ be the last term of (1.31), including its sign. With this additional acceleration, the calculation of (1.15) yields

```math
\dot C = -2\, v \cdot a_4 .
\qquad\text{(1.32)}
```

| Name | Meaning |
| --- | --- |
| `BCP.system(name, theta_s0=0, eps=1, fourth_body=None)` | a named pair of primaries and its fourth body |
| `BCP(mu, lstar, tstar, ms, a_s, omega_s, theta_s0, eps)` | any other values |

`BCR4BP` is another name of the same class.

## 1.10 The bicircular problem in the Sun–Earth frame

The choice of the rotating frame does not change the motion, but it determines which bodies are at rest. For trajectories that leave the vicinity of the Earth–Moon pair, the frame that rotates with the Sun and the barycentre $B_1$ of the Earth and the Moon is more suitable than that of the preceding section. The model `BCP_SB1` formulates the bicircular problem in this frame. The units are those of (1.8) for the Sun and $B_1$ as primaries: the unit of length is the distance between them, and the unit of mass is the sum of the three masses. The Sun, with the mass $1 - \mu$, is at rest at $r_\odot = (-\mu, 0, 0)$, and $B_1$ at $(1 - \mu, 0, 0)$. The Earth and the Moon, with the masses $m_E$ and $m_M$ and $m_E + m_M = \mu$, move on circular orbits about $B_1$ ([13], equation 11),

```math
\begin{aligned}
r_E(t) &= B_1 - \frac{m_M}{m_E + m_M}\, a_{EM}\, u(t), \qquad
r_M(t) = B_1 + \frac{m_E}{m_E + m_M}\, a_{EM}\, u(t), \\
u(t) &= \left( \cos\theta, \sin\theta, 0 \right), \qquad \theta(t) = \theta_0 + \omega_{EM}\, t .
\end{aligned}
\qquad\text{(1.33)}
```

Here $a_{EM}$ is the distance between the Earth and the Moon, $\omega_{EM}$ their angular velocity relative to the rotating frame and $\theta_0$ the initial angle. The equations of motion are (1.11) with the attraction of the smaller primary replaced by those of the Earth and the Moon ([13], equations 9 and 10),

```math
\ddot r = -2K\dot r - K^2 r - (1 - \mu)\frac{r - r_\odot}{\lvert r - r_\odot\rvert^3} - m_E \frac{r - r_E}{\lvert r - r_E \rvert^3} - m_M \frac{r - r_M}{\lvert r - r_M \rvert^3} .
\qquad\text{(1.34)}
```

There is no indirect term, because the origin is the barycentre of the Sun, the Earth and the Moon together, which is not accelerated. For $a_{EM} \to 0$ the model reduces to the CR3BP of the Sun and $B_1$. By default $a_{EM}$ corresponds to 384,400 km and $\omega_{EM}$ follows from Kepler's third law for this distance, so that the constants are not exactly those of section 1.9. `m.body_positions(t)` returns $r_E$ and $r_M$.

## 1.11 The ephemeris model

The models of the preceding sections prescribe the motion of the attracting bodies by circles or ellipses. The ephemeris model makes no such assumption: the positions of the bodies are read from a numerical ephemeris, and the equations of motion depend on the date. In the model `EphemerisNBody` the spacecraft is attracted by a central body and by further bodies, all regarded as point masses, with the positions of the bodies from the ephemeris DE440 of the Jet Propulsion Laboratory (JPL) or from another SPICE file. The origin is at one of the bodies, called the *centre*, which has the gravitational parameter $\mu_0$, and the axes are those of an inertial frame, by default J2000.

**Derivation.** Let $X$, $X_0$ and $X_j$ be the inertial positions of the spacecraft, of the centre and of the other bodies, and let $r = X - X_0$ and $r_j = X_j - X_0$. The body $j$, with the gravitational parameter $\mu_j$, attracts both the spacecraft and the centre. Subtracting the acceleration of the centre from that of the spacecraft yields ([7], equation 8.55; [8], equation 4.25)

```math
\ddot r = -\mu_0 \frac{r}{\lvert r \rvert^3} - \sum_j \mu_j \left( \frac{r - r_j(t)}{\lvert r - r_j(t) \rvert^3} + \frac{r_j(t)}{\lvert r_j(t) \rvert^3} \right) + a_{J_2} + a_{\mathrm{sun}} + a_{\mathrm{field}} .
\qquad\text{(1.35)}
```

The last three terms are optional: $a_{J_2}$ is the acceleration by the oblateness of the centre (section 1.12), $a_{\mathrm{sun}}$ that by solar radiation pressure (section 1.13), and $a_{\mathrm{field}}$ that of a gravity field in spherical harmonics (section 1.14).

**Accuracy close to the centre.** For a satellite of the Earth, $\lvert r \rvert / \lvert r_j \rvert$ is of the order of $10^{-4}$ for the Sun. The two terms in the bracket then agree in about four digits, which would be lost in the subtraction. With ([7], equations 8.59 and 8.60)

```math
q = \frac{r \cdot (r - 2 r_j)}{\lvert r_j \rvert^2}, \qquad
F(q) = \frac{q\,(3 + 3q + q^2)}{1 + (1 + q)^{3/2}},
\qquad\text{(1.36)}
```

the bracket is exactly ([7], equation 8.61)

```math
\frac{r - r_j}{\lvert r - r_j \rvert^3} + \frac{r_j}{\lvert r_j \rvert^3} = \frac{r + F(q)\, r_j}{\lvert r - r_j \rvert^3} .
\qquad\text{(1.37)}
```

*Proof.* The definition of $q$ implies $\lvert r - r_j \rvert^2 = \lvert r_j \rvert^2 (1 + q)$. The left-hand side of (1.37) multiplied by $\lvert r - r_j \rvert^3$ is $r - r_j + (1 + q)^{3/2} r_j$, so that $F = (1 + q)^{3/2} - 1$. Multiplying and dividing by $(1 + q)^{3/2} + 1$ transforms the numerator into $(1 + q)^3 - 1 = q(3 + 3q + q^2)$. ∎

The library evaluates (1.37) where $\lvert r \rvert < \frac12 \lvert r_j \rvert$, and the two terms of the bracket in (1.35) separately elsewhere.

**Positions of the bodies.** The positions $r_j(t)$ are approximated once by Chebyshev polynomials on intervals of `seg_days` days, and the polynomials are evaluated in Fortran during the numerical integration; see [chapter 10](10-frames-and-time.md#104-tabulated-ephemerides). The time in this model is $\tau = (t - t_{\mathrm{ref}})/t^\ast$, where $t_{\mathrm{ref}}$ is the reference epoch; `m.tau(et)` and `m.et(tau)` convert.

**Parameters**

| Parameter | Meaning |
| --- | --- |
| `center`, `bodies` | the origin, and the other bodies whose attraction is included |
| `et_ref`, `span` | the reference epoch $\tau = 0$ [TDB seconds after J2000], and the days before and after it that the tabulated ephemeris covers |
| `lstar`, `tstar` | units; without `tstar` it is chosen so that $\mu_0 = 1$ |
| `eps`, `eps_bodies` | a factor on the gravitational parameters of the bodies named (all if none is named), for continuation from a simpler model |
| `gm` | gravitational parameters [km³/s²] if others than those of DE440 are required, for the centre and for all bodies |
| `srp_k`, `srp_shadow`, `shadow_radius` | solar radiation pressure, section 1.13 |
| `j2`, `j2_radius`, `pole`, `figure` | oblateness of the centre, section 1.12 |
| `gravity_field` | a field in spherical harmonics, section 1.14 |
| `slot` | the place of the tabulated ephemeris in the Fortran memory; models that are used at the same time need different ones |

A planet with moons is represented by a point mass at the barycentre of its system, with the mass of the moons included. Relativistic accelerations and the tides of the Earth are not modelled.

```python
import numpy as np
from halo import spice
from halo.models import EphemerisNBody
from halo.propagate import propagate

et0 = spice.utc2et("2028-10-01T00:00:00")
m = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), et_ref=et0, span=(-1, 31))
x0 = np.array([42164.17, 0.0, 0.0, 0.0, 3.0746600, 0.0])          # km, km/s: a circle of one sidereal day
sol = propagate(m, m.from_dim(x0), 0.0, m.tau(et0 + 30 * 86400))
end = m.to_dim(sol.xf)
print("distance from the Earth after 30 days [km]", np.linalg.norm(end[:3]))
print("height above the equator [km]", end[2])
```

## 1.12 Oblateness

The oblateness of a rotating planet is represented by the first zonal term of its gravitational potential. With the point mass and this term, the potential is

```math
U(r) = \frac{\mu_0}{\lvert r \rvert} - \frac{\mu_0 J_2 R^2}{2} \left( \frac{3 u^2}{\lvert r \rvert^5} - \frac{1}{\lvert r \rvert^3} \right), \qquad u = r \cdot k ,
\qquad\text{(1.38)}
```

where $R$ is the equatorial radius, $k$ the unit vector along the pole and $J_2$ a dimensionless coefficient ([6], equations 12.19 and 12.24, where the potential has the opposite sign and the angle is measured from the pole). The second term is often written with the Legendre polynomial $P_2(\sin\varphi) = \frac12(3\sin^2\varphi - 1)$ of the latitude $\varphi$, where $\sin\varphi = u/\lvert r \rvert$.

**Acceleration.** With $\nabla u = k$ and $\nabla\lvert r \rvert^{-n} = -n\thinspace r\thinspace \lvert r \rvert^{-n-2}$ the gradient of the second term is

```math
a_{J_2}(r) = -\frac{3}{2} \frac{\mu_0 J_2 R^2}{\lvert r \rvert^5} \left[ \left( 1 - \frac{5u^2}{\lvert r \rvert^2} \right) r + 2 u\, k \right].
\qquad\text{(1.39)}
```

For a pole along the $z$ axis this is equation 12.30 of [6].

**Attraction of the oblate centre by the other bodies.** The oblateness also changes the attraction of the centre by the other bodies, and therefore the acceleration of the origin. By Newton's third law the body $j$, with the mass $m_j$, exerts the additional force $-m_j\thinspace a_{J_2}(r_j)$ on the centre, where $a_{J_2}(r_j)$ is (1.39) at the position of the body. Dividing by the mass of the centre and subtracting this acceleration of the origin adds the term

```math
\sum_j \frac{\mu_j}{\mu_0}\, a_{J_2}(r_j)
\qquad\text{(1.40)}
```

to the right-hand side of (1.35) ([9], equations 4.8, 4.9, 4.15 and 4.21). It is included with `figure=True`, the default, if `j2` or a gravity field (section 1.14) is given. In the second case $J_2$, $R$ and the pole are those of the field.

The pole is a constant direction in the axes of the model. The secular effects of $J_2$ on an orbit are derived in [chapter 9](09-orbits-about-a-body.md#94-secular-perturbations-due-to-the-oblateness).

## 1.13 Solar radiation pressure and shadow

Solar radiation pressure is modelled for a sphere (the cannonball model), whose acceleration is directed away from the Sun,

```math
a_{\mathrm{sun}} = \nu_s\, k_s\, \frac{r - r_\odot}{\lvert r - r_\odot \rvert^3},
\qquad k_s = C_r \frac{A}{m}\, P_0\, d_0^2 ,
\qquad\text{(1.41)}
```

([6], equations 12.94 to 12.98; [8], equations 4.77 and 4.78). Here $r_\odot$ is the position of the Sun relative to the centre, $A/m$ the ratio of the cross-sectional area to the mass [m²/kg] and $C_r$ the radiation pressure coefficient, which is 1 for a black surface. $P_0 = 4.56 \cdot 10^{-6}$ N/m² is the radiation pressure at the distance $d_0 = 1$ au, that is the flux 1367 W/m² divided by the speed of light. The shadow function $\nu_s$ is the visible fraction of the solar disc. The product $P_0 d_0^2$ for 1 m²/kg is `constants.SRP_FLUX_1AU` [km³/s²], so that `srp_k = Cr * area / mass * constants.SRP_FLUX_1AU`.

**The visible fraction of the solar disc.** Seen from the spacecraft, the Sun with the radius $R_\odot$ and the central body with the radius $R_0$ appear as discs. Their angular radii $\alpha$ and $\beta$ and the angle $\gamma$ between their centres are

```math
\alpha = \arcsin\frac{R_\odot}{\lvert r_\odot - r \rvert}, \qquad
\beta = \arcsin\frac{R_0}{\lvert r \rvert}, \qquad
\gamma = \arccos\frac{-r \cdot (r_\odot - r)}{\lvert r \rvert\, \lvert r_\odot - r \rvert},
\qquad\text{(1.42)}
```

([8], equations 3.143 to 3.147). If $\gamma \ge \alpha + \beta$, the discs do not overlap and $\nu_s = 1$. If $\gamma \le \beta - \alpha$, the Sun is completely covered and $\nu_s = 0$. If $\gamma \le \alpha - \beta$, the central body lies inside the solar disc without covering it, and $\nu_s = 1 - \beta^2/\alpha^2$. In all other cases the discs overlap partially. With

```math
x = \frac{\gamma^2 + \alpha^2 - \beta^2}{2\gamma}, \qquad y = \sqrt{\alpha^2 - x^2},
\qquad\text{(1.43)}
```

the common area consists of two circular segments, and

```math
\nu_s = 1 - \frac{1}{\pi\alpha^2} \left( \alpha^2 \arccos\frac{x}{\alpha} + \beta^2 \arccos\frac{\gamma - x}{\beta} - \gamma y \right).
\qquad\text{(1.44)}
```

The cases and these expressions are equations 3.148 to 3.154 of [8], where they are adapted from pages 80 to 83 of [17]†.

*Derivation.* The two circles intersect at the distance $x$ from the centre of the first circle, measured along the line of centres, and at the heights $\pm y$, which follows from $x^2 + y^2 = \alpha^2$ and $(\gamma - x)^2 + y^2 = \beta^2$. A circular segment is a sector without a triangle. The two sectors have the areas $\alpha^2\arccos(x/\alpha)$ and $\beta^2\arccos((\gamma - x)/\beta)$, and the two triangles have the total area $xy + (\gamma - x)y = \gamma y$. ∎

The apparent discs are treated as plane circles, which is an approximation for small angular radii.

**Implementation.** The option `srp_shadow="conical"` applies this fraction. With `"cylindrical"` the shadow is a cylinder with the radius of the central body, and with `"none"`, the default, the Sun is always visible. Only the central body casts a shadow. The derivative of $\nu_s$ is omitted from the matrix $G$, so that the variational equations are not exact inside the penumbra.

## 1.14 Gravity field in spherical harmonics

The term with $J_2$ is the first of an infinite series, and its successors become noticeable as the distance from the body decreases, because the term of degree $n$ contains the factor $(R/r)^n$. The argument `gravity_field` of the ephemeris model replaces the single term by a gravity field of arbitrary degree. In axes fixed to the body, with the distance $r$ from its centre, the latitude $\varphi$ and the longitude $\lambda$, the potential up to the degree $N$ is

```math
U = \frac{\mu_0}{r} \left[ 1 + \sum_{n=2}^{N} \left( \frac{R}{r} \right)^n \sum_{m=0}^{n} \bar P_{nm}(\sin\varphi) \left( \bar C_{nm}\cos m\lambda + \bar S_{nm}\sin m\lambda \right) \right],
\qquad\text{(1.45)}
```

([9], equations 2.12 and 2.13), where $\bar C_{nm}$ and $\bar S_{nm}$ are the fully normalised coefficients of degree $n$ and order $m$ that the published fields contain. The zonal coefficients are related to the coefficients $J_n$ by $\bar C_{n0} = -J_n / \sqrt{2n + 1}$ ([9], section 2.2.2).

The normalised associated Legendre functions are $\bar P_{nm}(u) = (1 - u^2)^{m/2} \bar A_{nm}(u)$, where $\bar A_{nm}$ is a multiple of the derivative of order $m$ of the Legendre polynomial $P_n$ ([8], equations 4.38, 4.40 and 4.44) and $N_{nm}$ the normalisation factor ([9], equations 2.19 and 2.20),

```math
\bar A_{nm}(u) = N_{nm} \frac{d^m P_n}{du^m}, \qquad
N_{nm} = \sqrt{(2 - \delta_{m0})(2n + 1) \frac{(n - m)!}{(n + m)!}} .
\qquad\text{(1.46)}
```

**Without a singularity at the poles.** The longitude is not defined at the poles, and the gradient in spherical coordinates is singular there. The formulation of S. Pines [18]† avoids this singularity. It is given here as in section 4.2.2 of [8] and uses the direction cosines

```math
s = \frac{x}{r}, \qquad t = \frac{y}{r}, \qquad u = \frac{z}{r} .
\qquad\text{(1.47)}
```

Since $\cos\varphi\thinspace e^{i\lambda} = s + it$ and $\cos\varphi = \sqrt{1 - u^2}$, the angular functions become ([8], equations 4.36 and 4.37)

```math
\bar P_{nm}(\sin\varphi)\, e^{im\lambda} = \bar A_{nm}(u)\, (s + it)^m .
\qquad\text{(1.48)}
```

Let $c_m$ and $d_m$ be the real and the imaginary part of $(s + it)^m$, and let ([8], equations 4.49 to 4.51)

```math
\rho_n = \frac{\mu_0}{r} \left( \frac{R}{r} \right)^n, \qquad
D_{nm} = \bar C_{nm} c_m + \bar S_{nm} d_m .
\qquad\text{(1.49)}
```

The potential is then a sum of terms $\rho_n \bar A_{nm}(u) D_{nm}(s, t)$ and a function of $r$, $s$, $t$ and $u$. With $\nabla r = \hat r$ and $\nabla s = (e_x - s\hat r)/r$, and similarly for $t$ and $u$, the chain rule yields

```math
\nabla U = \frac1r \left( U_s\, e_x + U_t\, e_y + U_u\, e_z \right) + \left[ U_r - \frac{s U_s + t U_t + u U_u}{r} \right] \hat r ,
\qquad\text{(1.50)}
```

where subscripts denote partial derivatives ([8], equation 4.48). No term contains a division by $\cos\varphi$. The functions $\bar A_{nm}$ are computed with recurrences in the degree,

```math
\begin{aligned}
\bar A_{00} &= 1, \qquad \bar A_{11} = \sqrt3, \qquad
\bar A_{nn} = \sqrt{\frac{2n + 1}{2n}}\, \bar A_{n-1,n-1}, \qquad
\bar A_{n,n-1} = \sqrt{2n + 1}\; u\, \bar A_{n-1,n-1}, \\
\bar A_{nm} &= \sqrt{\frac{(2n+1)(2n-1)}{(n-m)(n+m)}}\; u\, \bar A_{n-1,m}
 - \sqrt{\frac{(2n+1)(n-m-1)(n+m-1)}{(2n-3)(n-m)(n+m)}}\; \bar A_{n-2,m},
\end{aligned}
\qquad\text{(1.51)}
```

and the derivative required for $U_u$ follows from the next order,

```math
\frac{d\bar A_{nm}}{du} = \alpha_{nm}\, \bar A_{n,m+1}, \qquad
\alpha_{n0} = \sqrt{\frac{n(n+1)}{2}}, \qquad
\alpha_{nm} = \sqrt{(n-m)(n+m+1)} \quad (m \ge 1).
\qquad\text{(1.52)}
```

The last line of (1.51) is equation 4.45 of [8]. The factors of the diagonal terms are those of equations 4.46 and 4.47, which are printed there with an additional factor $\cos\varphi$, as they hold for $\bar P_{nn}$. The factor $\alpha_{nm}$ for $m \ge 1$ is $c_{n,m+1}$ on page 88 of [8]. The following calculation confirms all of them, including the case $m = 0$.

*Proof.* Without the factors $N_{nm}$, let $A_{nm} = d^m P_n/du^m$, so that $dA_{nm}/du = A_{n,m+1}$. From (1.46), the ratio $N_{nm}/N_{n,m+1}$ is $\sqrt{(n - m)(n + m + 1)}$, divided by $\sqrt2$ for $m = 0$. This is (1.52). For (1.51), consider the two relations

```math
n P_n = (2n - 1) u P_{n-1} - (n - 1) P_{n-2}, \qquad P_n' - P_{n-2}' = (2n - 1) P_{n-1} ,
\qquad\text{(1.53)}
```

The first is equation 8.71 of [7], and the second is the sum of its equation 8.73 and of its equation 8.72 for $n - 1$. The first relation is differentiated $m$ times and the second $m - 1$ times. By the second relation, the term $(2n - 1)m A_{n-1,m-1}$ in the first is equal to $m(A_{nm} - A_{n-2,m})$, and

```math
(n - m) A_{nm} = (2n - 1)\, u\, A_{n-1,m} - (n + m - 1) A_{n-2,m} .
\qquad\text{(1.54)}
```

Multiplying by $N_{nm}/(n - m)$ yields the last line of (1.51). For $m = n - 1$ the last term vanishes, which yields the expression for $\bar A_{n,n-1}$. The highest derivative $A_{nn}$ is a constant with $A_{nn} = (2n - 1) A_{n-1,n-1}$, which yields the expression for $\bar A_{nn}$. ∎

**Orientation and gradient.** The body rotates about a fixed pole at a constant rate. A vector is transformed from the axes of the model to those of the body by $R_3(W_0 + \dot W t)\thinspace Q$. The matrix $Q$ transforms to axes whose third axis is the pole, and $R_3(W) = R(W)^{\mathsf T}$, with the matrix $R$ from (1.4), to axes rotated about it by the angle $W$. The gradient of the acceleration is obtained by differentiating (1.50) once more ([8], equations 4.56 to 4.72) and contains no further approximation.

| Name | Meaning |
| --- | --- |
| `GravityField.from_file(path, degree, order, body, et_ref)` | coefficients from an ICGEM (`.gfc`) or GMAT (`.cof`) file, rotating with the named body |
| `GravityField.zonal(mu, radius, j2, j3, j4, pole)` | a field from the coefficients $J_2$, $J_3$ and $J_4$ |
| `field.acceleration(r_km, t)` | the acceleration without the point mass, and its gradient |

```python
import numpy as np
from halo.gravity import GravityField

mu, R, J2 = 398600.4355, 6378.1366, 1.0826e-3
r = np.array([4000.0, 3000.0, 5000.0])
field = GravityField.zonal(mu, R, j2=J2)
a, G = field.acceleration(r)
d, u = np.linalg.norm(r), r[2]
by_hand = -1.5 * mu * J2 * R**2 / d**5 * ((1 - 5 * u**2 / d**2) * r + 2 * u * np.array([0, 0, 1]))
print("field      [km/s²]", a)
print("eq. (1.39) [km/s²]", by_hand)
```

Models of irregular small bodies, from point masses to polyhedra, are described in [chapter 9](09-orbits-about-a-body.md#910-gravity-and-motion-near-small-bodies).

## 1.15 Hill's problem

Hill's problem is the limit of the CR3BP for a vanishing mass of the smaller primary. The model `Hill` describes the motion in its vicinity, for example near a moon, near an asteroid or near the Earth in the gravitational field of the Sun.

**Derivation.** The origin of the CR3BP is moved to the smaller primary, and lengths are measured in units of $\mu^{1/3}$, while the unit of time is unchanged:

```math
x = 1 - \mu + \mu^{1/3} X, \qquad y = \mu^{1/3} Y, \qquad z = \mu^{1/3} Z .
\qquad\text{(1.55)}
```

With $\varrho = \sqrt{X^2 + Y^2 + Z^2}$ the attraction of the smaller primary along the $x$ axis is $-\mu\thinspace \mu^{1/3}X/(\mu\varrho^3)$, that is $\mu^{1/3}$ times $-X/\varrho^3$. The attraction of the larger primary and the centrifugal term are expanded about $r_1 = 1$. At the new origin their sum is $(1 - \mu) - (1 - \mu) = 0$. Its first derivatives are 3, 0 and $-1$ along the three axes, by (1.20) with $c = 1$ for the larger primary alone, up to terms of the order of $\mu$. The second derivatives contribute terms of the order of $\mu^{2/3}$. Dividing by $\mu^{1/3}$ and taking the limit $\mu \to 0$ yields

```math
\ddot X - 2\dot Y = 3X - \frac{X}{\varrho^3}, \qquad
\ddot Y + 2\dot X = -\frac{Y}{\varrho^3}, \qquad
\ddot Z = -Z - \frac{Z}{\varrho^3} .
\qquad\text{(1.56)}
```

These are equation 4 of [15], where the transformation is derived for the opposite direction of the $x$ axis; the planar equations are derived in section 10.4.2 of [1]. The first neglected terms are of the relative order $\mu^{1/3}$ ([15], equation 3), which is 0.23 for the Earth and the Moon and 0.014 for the Sun and the Earth. The equations contain no parameter, so that one solution of (1.56) approximates a solution near the smaller primary for every small value of $\mu$.

**Jacobi constant.** The right-hand sides of (1.56) are the components of the gradient of $\Omega_H = \frac12(3X^2 - Z^2) + 1/\varrho$. The calculation of Theorem 1.2 then yields the constant ([15], equation 6)

```math
C_H = 3X^2 - Z^2 + \frac{2}{\varrho} - \left( \dot X^2 + \dot Y^2 + \dot Z^2 \right) .
\qquad\text{(1.57)}
```

**Equilibrium points.** There are two equilibrium points ([15], section 1.2). The second and third equations of (1.56) require $Y = Z = 0$, and the first equation then requires $3X = X/\lvert X\rvert^3$, so that $X = \pm 3^{-1/3}$. This distance is the Hill radius (1.19) in units of $\mu^{1/3}$.

| Name | Meaning |
| --- | --- |
| `Hill.system(name)`, `Hill.of(m)` | the problem near the smaller primary of a named pair, or of a `CR3BP` |
| `h.to_pair(x)`, `h.from_pair(x)` | equation (1.55), for states: from the units of Hill's problem to those of the CR3BP, and the inverse |
| `h.jacobi(x)` | equation (1.57) |
| `h.lagrange_points()` | the two equilibrium points |

```python
import numpy as np
from halo.models import CR3BP, Hill
from halo.propagate import propagate

u = np.array([0.2, 0.0, 0.05, 0.0, 2.6, 0.0])                         # the same start in Hill's units near three bodies
for name in ("earth-moon", "jupiter-europa", "sun-earth"):
    m = CR3BP.system(name)
    h = Hill.of(m)
    a, b = propagate(h, u, 0.0, 0.5).xf, h.from_pair(propagate(m, h.to_pair(u), 0.0, 0.5).xf)
    print(f"{name:12s} mu^(1/3) = {m.mu ** (1 / 3):.5f}  difference from the circular problem {np.linalg.norm(a[:3] - b[:3]):.5f}")
```

## 1.16 The restricted four-body problem with elliptic and inclined orbits

The elliptic problem of section 1.8 takes the eccentricity of the primaries into account but no further body, and the bicircular problem of sections 1.9 and 1.10 includes a further body but no eccentricity. The model `ER4BP` combines the two. The primaries move on a Keplerian ellipse as in section 1.8, and a further body moves on an ellipse of its own, whose plane may be inclined to that of the primaries. The model thus retains the eccentricities of both orbits and their mutual inclination, while both ellipses are fixed.

**Position of the further body.** Its orbit has the semi-major axis $a_4$ in units of that of the primaries, the eccentricity $e_4$ and the mean motion $n_4$ in units of that of the primaries. $M_4$ is its mean anomaly at the time at which the primaries are at periapsis. At the true anomaly $\nu$ of the primaries the time since then is the mean anomaly $ℳ(\nu)$ of their orbit, from Kepler's equation. The eccentric anomaly $E$ of the further body follows from $E - e_4 \sin E = M_4 + n_4 ℳ(\nu)$, and its inertial position is

```math
R_4 = a_4 \left[ (\cos E - e_4)\, \hat P + \sqrt{1 - e_4^2}\, \sin E\; \hat Q \right],
\qquad\text{(1.58)}
```

where $\hat P$ is the unit vector towards the periapsis of the orbit, and $\hat Q$ is perpendicular to it in the orbital plane, in the direction of the motion ([3], equations 2.41 and 2.52; the orientation follows from equations 2.119 to 2.121). In the frame of section 1.8 the position is $\xi_4 = R_3(\nu) R_4/\rho$, with $\rho$ from (1.29) and $R_3$ as in section 1.14.

**Equations of motion.** Let $m_4$ be the mass of the further body in units of the total mass of the primaries. Relative to the barycentre of the primaries, the further body adds the inertial acceleration $-m_4 \left[ (X - R_4)/\lvert X - R_4 \rvert^3 + R_4/\lvert R_4 \rvert^3 \right]$, as in (1.31). All lengths are $\rho$ times those of the pulsating frame, so that in its axes this acceleration is $-m_4\rho^{-2}$ times the sum in round brackets in (1.59). In the derivation of (1.25) every acceleration is divided by $l\dot\nu^2$ with $l = \rho$, and $1/(l^3\dot\nu^2) = 1/(1 + e\cos\nu)$ by (1.27). From (1.25) with this additional term,

```math
\xi'' + 2K\xi' = \frac{1}{1 + e\cos\nu} \left[ \nabla\Omega(\xi) - e\cos\nu\; \zeta\, \hat z
- m_4 \left( \frac{\xi - \xi_4}{\lvert \xi - \xi_4 \rvert^3} + \frac{\xi_4}{\lvert \xi_4 \rvert^3} \right) \right].
\qquad\text{(1.59)}
```

For $e = e_4 = 0$ and no inclination (1.59) is the bicircular problem (1.31) with $\varepsilon = 1$, and for $m_4 = 0$ the elliptic problem (1.25). Equation 3 of [16] has the same form without the last term, which is the acceleration of the barycentre by the further body. In that work the unit of mass is the sum of all three masses, and the model is applied to Jupiter, Europa and Io.

**A pair of bodies as the smaller primary.** For the Sun with the Earth and the Moon, `split=True` divides the smaller primary into two bodies, as in section 1.10. The further body is then the smaller one of the pair, $m_4$ is its fraction of the mass of the pair, and (1.58) is its position relative to the larger one. With $\xi_2 = (1 - \mu, 0, 0)$, the definition of the barycentre gives the positions of the larger and of the smaller body of the pair as

```math
\xi_a = \xi_2 - m_4\, \xi_4, \qquad \xi_b = \xi_2 + (1 - m_4)\, \xi_4 ,
\qquad\text{(1.60)}
```

as in (1.33). In $\nabla\Omega$ the attraction of the smaller primary is replaced by those of the masses $\mu(1 - m_4)$ and $\mu m_4$ at these positions, and the term with $m_4$ in (1.59) is omitted. There is no indirect term, because the origin is the barycentre of all three bodies.

| Name | Meaning |
| --- | --- |
| `ER4BP.system(name, e=None, nu0=0, e4=None, inclination=0, node=0, periapsis=0, M4=0)` | a named pair with its further body, and the angles of the orbit of that body [rad]; eccentricities that are not given are taken from a table |
| `ER4BP.on_date(primaries, et, fourth, split=False)` | both osculating ellipses at an epoch, from the ephemeris |
| `m.fourth_position(nu)` | $\xi_4$ |
| `m.inclination` | the angle between the two orbital planes |

**Limits of the model.** The orbital elements of both ellipses are constant, whereas in the ephemeris they change because of the mutual perturbations of the bodies. The model therefore approximates the positions of the ephemeris only near the epoch for which it was constructed. The following example computes the angle between the directions to the Sun in the model and in the ephemeris after 0, 5 and 30 days.

```python
import numpy as np
from halo import spice, synodic
from halo.models import ER4BP

et = spice.utc2et("2028-03-01")
m = ER4BP.on_date(("EARTH", "MOON"), et, "SUN")
print("eccentricities", round(m.e, 5), round(m.e4, 5), " inclination [deg]", round(np.degrees(m.inclination), 3))
for days in (0, 5, 30):
    t = et + days * 86400
    real = synodic.convert(spice.state("SUN", t, "EARTH", "J2000"), t, "J2000/EARTH", "EM")[:3]
    nu = m.time_to_nu(m.nu_to_time(m.nu0) + days * 86400 / m.tstar)
    model = m.fourth_position(nu)
    print(f"after {days:2d} days the direction to the Sun differs by {np.degrees(np.arccos(model @ real / np.linalg.norm(model) / np.linalg.norm(real))):.2f} deg")
```

## 1.17 Comparison of the models

The effect of a simplification on a particular trajectory can be determined by computing the trajectory in several models. The function `fidelity.compare_models` integrates the same initial state numerically in the two-body problem, the CR3BP, the elliptic and bicircular problems and the ephemeris model, and evaluates the distances between the trajectories. For the comparison every state is expressed in the coordinates in which both primaries are at rest. In the elliptic problem and in the ephemeris model these are lengths divided by the instantaneous distance between the primaries (section 1.8 and [chapter 10](10-frames-and-time.md)). The differences are then multiplied by the constant $l^\ast$.

With `mode="transition"` the trajectory of the CR3BP is corrected by multiple shooting in each of the other three-body, four-body and ephemeris models, so that it is continuous without impulsive manoeuvres. This includes `"de440_hifi"`, the ephemeris model `"de440"` with the additional accelerations by $J_2$ and by solar radiation pressure. If the direct correction does not converge in an ephemeris model, the homotopy (3.22) in the masses of the further bodies is used ([section 3.9](03-periodic-orbits.md#39-transition-from-the-cr3bp-to-the-ephemeris-model)), which also defines the unit $t^\ast$ that relates the epochs to the nondimensional time. The trajectory of the two-body problem is integrated from the initial state in both modes.

```python
from halo import fidelity

seed = fidelity.get_archetype_seed(next(iter(fidelity.MISSION_ARCHETYPES)))
r = fidelity.compare_models("earth-moon", seed["x0_syn"], 6.0, models=("cr3bp", "er3bp", "bcr4bp"))
for name, d in r["results"].items():
    print(f"{name:8s} distance from the circular problem after 6 days: {d['dr_km'][-1]:10.1f} km")
```

`fidelity.sweep_model_parameter` repeats the comparison for a sequence of values of one parameter: the true anomaly or the eccentricity of the elliptic problem, or the phase angle or the mass of the fourth body of the bicircular problem.

## Sources

1. V. Szebehely, *Theory of Orbits: The Restricted Problem of Three Bodies*, Academic Press (1967).
2. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Dynamical Systems, the Three-Body Problem and Space Mission Design*, online edition, version 1.3 (2022).
3. C. D. Murray and S. F. Dermott, *Solar System Dynamics*, Cambridge University Press (2000).
4. G. Gómez, J. J. Masdemont and J. M. Mondelo, *Solar system models with a selected set of frequencies*, Astronomy & Astrophysics 390, 733–749 (2002).
5. D. A. Dei Tos and F. Topputo, *On the advantages of exploiting the hierarchical structure of astrodynamical models*, Acta Astronautica 136, 236–247 (2017).
6. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014).
7. R. H. Battin, *An Introduction to the Mathematics and Methods of Astrodynamics*, revised ed., AIAA (1999).
8. NASA Goddard Space Flight Center, *General Mission Analysis Tool (GMAT) Mathematical Specifications*, draft for release R2026a (2026).
9. D. Dirkx, *Tudat mathematical model definition*, Delft University of Technology (2022).
10. JPL Solar System Dynamics, [Three-Body Periodic Orbits API](https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html), constants of the Earth–Moon system.
11. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Heteroclinic connections between periodic orbits and resonance transitions in celestial mechanics*, Chaos 10, 427–469 (2000). The number of the equation is that of the authors' version of April 2000.
12. C. Simó, G. Gómez, À. Jorba and J. Masdemont, *The bicircular model near the triangular libration points of the RTBP*, in A. E. Roy and B. A. Steves (eds.), *From Newton to Chaos*, Plenum Press, 343–370 (1995).
13. K. K. Boudad, K. C. Howell and D. C. Davis, *Dynamics of synodic resonant near rectilinear halo orbits in the bicircular four-body problem*, Advances in Space Research 66, 2194–2214 (2020).
14. K. F. Wakker, *Fundamentals of Astrodynamics*, Delft University of Technology (2015).
15. G. Gómez, M. Marcote and J. M. Mondelo, *The invariant manifold structure of the spatial Hill's problem*, Dynamical Systems 20, 115–147 (2005).
16. S. Carletta, M. Pontani and P. Teofilatto, *Characterization of low-energy quasiperiodic orbits in the elliptic restricted 4-body problem with orbital resonance*, Aerospace 9, 175 (2022).
17. O. Montenbruck and E. Gill, *Satellite Orbits: Models, Methods and Applications*, Springer (2000).†
18. S. Pines, *Uniform representation of the gravitational potential and its derivatives*, AIAA Journal 11, 1508–1511 (1973).†

Works marked † could not be opened. They are named for credit, and the equations are cited from another source.
