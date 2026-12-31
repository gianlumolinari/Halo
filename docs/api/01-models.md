# 1. Models and equations of motion

This chapter derives the equations of motion of every model in [`halo.models`](../../src/halo/models.py) from Newton's law, together with the properties that follow from them: the Jacobi constant, the five equilibrium points, the motion near them, and the terms that are added for real missions. Notation and sources are explained in the [introduction](README.md).

**Contents**

- [1.1 The interface of a model](#11-the-interface-of-a-model)
- [1.2 Two bodies](#12-two-bodies)
- [1.3 A frame that turns and stretches](#13-a-frame-that-turns-and-stretches)
- [1.4 The circular restricted three-body problem](#14-the-circular-restricted-three-body-problem)
- [1.5 The Jacobi constant](#15-the-jacobi-constant)
- [1.6 The five equilibrium points](#16-the-five-equilibrium-points)
- [1.7 Motion near the equilibrium points](#17-motion-near-the-equilibrium-points)
- [1.8 The elliptic problem](#18-the-elliptic-problem)
- [1.9 The bicircular problem](#19-the-bicircular-problem)
- [1.10 The Sun and the Earth–Moon pair](#110-the-sun-and-the-earthmoon-pair)
- [1.11 The ephemeris model](#111-the-ephemeris-model)
- [1.12 Oblateness](#112-oblateness)
- [1.13 Sunlight and shadow](#113-sunlight-and-shadow)
- [1.14 A gravity field in spherical harmonics](#114-a-gravity-field-in-spherical-harmonics)
- [1.15 Hill's problem](#115-hills-problem)
- [1.16 Four bodies with elliptic and inclined orbits](#116-four-bodies-with-elliptic-and-inclined-orbits)
- [1.17 One state in several models](#117-one-state-in-several-models)

## 1.1 The interface of a model

A model is the right-hand side of a first-order system for the state $x = (r, v)$ with six components,

```math
\dot x = f(t, x) = \begin{pmatrix} v \\ a(t, r, v) \end{pmatrix},
\qquad
A(t, x) = \frac{\partial f}{\partial x} = \begin{pmatrix} 0 & I \\ G & H \end{pmatrix},
\qquad
G = \frac{\partial a}{\partial r}, \quad H = \frac{\partial a}{\partial v}.
\qquad\text{(1.1)}
```

The $3 \times 3$ matrix $G$ holds the derivatives of the acceleration with respect to the position, and $H$ those with respect to the velocity. $H$ is zero in axes that do not turn. Every model writes $a$, $G$ and $H$ in the same Fortran routine (`accel` in [`fortran/md_models.f90`](../../fortran/md_models.f90)), so the state and its derivatives with respect to the initial state always belong to the same equations.

| Name | Meaning |
| --- | --- |
| `model.f(t, x)` | the vector field $f$, six numbers |
| `model.A(t, x)` | the matrix $A$, 6 × 6 |
| `model.lstar`, `model.tstar`, `model.vstar` | the units of length [km], time [s] and speed [km/s] in which the model works |
| `model.to_dim(x)`, `model.from_dim(x)` | states from model units to km and km/s, and back |
| `model.integral(x)` | the first integral where there is one: the energy for two bodies, the Jacobi constant for the circular problem |
| `model.to_dict()`, `models.model_from_dict(d)` | a model as plain data, and back |

Units matter in one respect only: a length is divided by `lstar`, a time by `tstar`, and a gravitational parameter is multiplied by `tstar**2 / lstar**3`.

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

## 1.2 Two bodies

`TwoBody(mu, lstar=1, tstar=1)` is the motion about one point mass with gravitational parameter $\mu_0 = GM$:

```math
\ddot r = -\mu_0 \frac{r}{\lvert r \rvert^3},
\qquad
G = \mu_0 \left( \frac{3\, r r^{\mathsf T}}{\lvert r \rvert^5} - \frac{I}{\lvert r \rvert^3} \right).
\qquad\text{(1.2)}
```

The gradient $G$ follows from $\partial \lvert r \rvert^{-3} / \partial r = -3 r^{\mathsf T} \lvert r \rvert^{-5}$. The energy per unit of mass

```math
E = \tfrac12 \lvert v \rvert^2 - \frac{\mu_0}{\lvert r \rvert}
\qquad\text{(1.3)}
```

is constant, because $\dot E = v \cdot \dot v + \mu_0\thinspace r \cdot v / \lvert r \rvert^3 = 0$. The solution in closed form and its derivatives are in [chapter 2](02-propagation.md#24-two-bodies-in-closed-form), the orbital elements in [chapter 9](09-orbits-about-a-body.md).

## 1.3 A frame that turns and stretches

All the three-body models use axes that follow the two main bodies. One result covers them all.

Let the axes turn about the $z$ axis by the angle $\theta(t)$, let their origin be at $B(t)$, and let the unit of length be $l(t)$. A point with coordinates $\xi$ in the moving axes is then at

```math
X = B(t) + l(t)\, R(\theta(t))\, \xi,
\qquad
R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{pmatrix}
\qquad\text{(1.4)}
```

in axes that do not turn. The derivative of the rotation is $\dot R = \dot\theta R K$ with the constant matrix

```math
K = \begin{pmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix},
\qquad
K^2 = -\begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \end{pmatrix}.
\qquad\text{(1.5)}
```

**Lemma 1.1.** *The velocity and the acceleration of the point are*

```math
\begin{aligned}
\dot X &= \dot B + R \left[\, l \dot\xi + \dot l\, \xi + l \dot\theta K \xi \,\right], \\
\ddot X &= \ddot B + R \left[\, l \ddot\xi + 2 (\dot l + l \dot\theta K)\, \dot\xi
          + \left( \ddot l + (2 \dot l \dot\theta + l \ddot\theta) K + l \dot\theta^2 K^2 \right) \xi \,\right].
\end{aligned}
\qquad\text{(1.6)}
```

*Proof.* The first line is the product rule with $\dot R = \dot\theta R K$. Differentiating it once more, the bracket contributes $l\ddot\xi + \dot l \dot\xi + \dot l \dot\xi + \ddot l \xi + (\dot l \dot\theta + l \ddot\theta) K \xi + l \dot\theta K \dot\xi$, and the derivative of $R$ in front contributes $\dot\theta K (l \dot\xi + \dot l \xi + l \dot\theta K \xi)$. Collecting the factors of $\dot\xi$ and $\xi$ gives the second line. ∎

If the two main bodies move on a Kepler orbit about each other with distance $l$, angular momentum $h$ and total gravitational parameter $\mu_0$, two terms simplify, because

```math
l^2 \dot\theta = h \;\Rightarrow\; 2 \dot l \dot\theta + l \ddot\theta = 0,
\qquad
\ddot l = l \dot\theta^2 - \frac{\mu_0}{l^2}.
\qquad\text{(1.7)}
```

## 1.4 The circular restricted three-body problem

Two bodies of masses $m_1 \ge m_2$ move on circles about their barycentre, at the distance $L$ from each other. A third body feels their gravity and is too light to disturb them. The units are chosen as

```math
l^\ast = L, \qquad t^\ast = \sqrt{\frac{L^3}{G(m_1 + m_2)}}, \qquad \mu = \frac{m_2}{m_1 + m_2}.
\qquad\text{(1.8)}
```

In these units the distance between the bodies, the sum of their gravitational parameters and their angular velocity are all 1, and one revolution lasts $2\pi$. In the frame that turns with them, with the origin at the barycentre, the larger body rests at $(-\mu, 0, 0)$ and the smaller at $(1 - \mu, 0, 0)$.

**Equations of motion.** In Lemma 1.1 put $l = 1$, $\dot\theta = 1$ and $\ddot B = 0$. The acceleration is $\ddot X = R\thinspace (\ddot r + 2 K \dot r + K^2 r)$ and equals the sum of the two attractions. With

```math
r_1^2 = (x + \mu)^2 + y^2 + z^2, \qquad r_2^2 = (x - 1 + \mu)^2 + y^2 + z^2
\qquad\text{(1.9)}
```

and the function

```math
\Omega(x, y, z) = \tfrac12 (x^2 + y^2) + \frac{1 - \mu}{r_1} + \frac{\mu}{r_2},
\qquad\text{(1.10)}
```

the three components are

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

The term $\frac12 (x^2 + y^2)$ comes from $-K^2 r$ and the terms $2\dot y$ and $-2\dot x$ from $-2K\dot r$. The planar equations are (52) with (58) in chapter 1 of Szebehely, *Theory of Orbits* (1967). There the larger body is at $+\mu$, and $r_1$ and $r_2$ are exchanged. His $\Omega$ contains the constant $\frac12\mu(1 - \mu)$ in addition, which has no effect on the motion.

**The matrix $A$.** The second derivatives of $\Omega$ fill $G$, and $H = -2K$:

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

**Functions**

| Name | Meaning |
| --- | --- |
| `CR3BP.system("earth-moon")` | a named pair: `"earth-moon"`, `"sun-earth"`, `"jupiter-europa"`, … ; the mass of the moons of a planet is included in Sun–planet pairs |
| `CR3BP.from_bodies(p1, p2, distance=None)` | the same from two names and, if wanted, another distance [km] |
| `CR3BP(mu, lstar, tstar, primaries)` | any other pair |
| `m.lagrange_points()` | dictionary with the positions of L1 to L5 |
| `m.jacobi(x)` | the constant of section 1.5, for one state or for rows of states |
| `m.primary_positions()`, `m.primary_radii_lu()` | where the bodies are and how large they are |
| `m.min_altitudes_km(points)` | the lowest passes of a path over both surfaces |

For the Earth–Moon pair the constants are those of the JPL catalogue of periodic orbits, $\mu = 0.01215058560962404$ and $l^\ast = 389{,}703.265$ km, so that states of the catalogue can be used without conversion. This $l^\ast$ is not the mean distance of the Moon, 384,400 km.

## 1.5 The Jacobi constant

**Theorem 1.2.** *Along every solution of (1.11) the quantity*

```math
C = 2\,\Omega(x, y, z) - (\dot x^2 + \dot y^2 + \dot z^2)
\qquad\text{(1.14)}
```

*is constant.*

*Proof.* With $v = (\dot x, \dot y, \dot z)$ the equations read $\dot v = \nabla\Omega - 2 K v$. Therefore

```math
\dot C = 2\, \nabla\Omega \cdot v - 2\, v \cdot \dot v = 4\, v \cdot K v = 4\,(-\dot x \dot y + \dot y \dot x) = 0.
\qquad\text{(1.15)}
```

∎

Some authors add $\mu(1 - \mu)$ to $2\Omega$, which makes $C = 3$ exactly at L4 and L5. Halo does not, in agreement with the JPL catalogue. `m.klmr_to_halo_jacobi(C)` and `m.halo_to_klmr_jacobi(C)` convert between the two conventions; the second is used by Koon, Lo, Marsden and Ross (2000).

**Forbidden regions.** Because the square of the speed cannot be negative, a spacecraft with the constant $C$ stays where $2\Omega \ge C$. The boundary $2\Omega = C$ is the zero-velocity surface. `cr3bp.zero_velocity_grid` gives $2\Omega - C$ on a grid in the plane, and `cr3bp.zero_velocity_surface` the surface in space.

**Relation to energy and angular momentum.** Let $V = v + K r$ be the velocity in axes that do not turn. With $E = \frac12 \lvert V \rvert^2 - (1 - \mu)/r_1 - \mu / r_2$ and $h_z = (K r) \cdot V$, the component of the angular momentum along $z$,

```math
E - h_z = \tfrac12 \lvert v \rvert^2 + v \cdot K r + \tfrac12 \lvert K r \rvert^2 - v \cdot K r - \lvert K r \rvert^2 - \frac{1 - \mu}{r_1} - \frac{\mu}{r_2}
        = -\tfrac12 C .
\qquad\text{(1.16)}
```

Neither $E$ nor $h_z$ is constant, but $C = 2 h_z - 2E$ is. Far from the smaller body the orbit about the larger one is nearly a Kepler orbit with elements $a$, $e$, $i$. Then $-2E \approx 1/a$ and $h_z \approx \sqrt{a(1 - e^2)} \cos i$ up to terms of the size of $\mu$, which gives **Tisserand's parameter**

```math
C \approx T = \frac1a + 2 \sqrt{a (1 - e^2)} \cos i .
\qquad\text{(1.17)}
```

It is used in chapters [6](06-interplanetary.md) and [7](07-moon-tours.md) to compare the orbits before and after a flyby.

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

## 1.6 The five equilibrium points

**Theorem 1.3.** *For $`0 < \mu \le \frac12`$ the equations (1.11) have exactly five points of rest. Three lie on the $`x`$ axis, one in each of the intervals $`(-\infty, -\mu)`$, $`(-\mu, 1 - \mu)`$ and $`(1 - \mu, \infty)`$. The other two, at $`(\frac12 - \mu, \pm\frac{\sqrt3}{2}, 0)`$, form equilateral triangles with the two bodies.*

*Proof.* At a point of rest $\nabla\Omega = 0$. The third component $-zS = 0$ requires $z = 0$, because $S > 0$. The second, $y(1 - S) = 0$, leaves two cases.

*Case $`y \neq 0`$.* Then $S = 1$. The first component can be written as

```math
\Omega_x = x\,(1 - S) - \mu(1 - \mu)\left( \frac{1}{r_1^3} - \frac{1}{r_2^3} \right),
\qquad\text{(1.18)}
```

so $r_1 = r_2$, and $S = 1$ then gives $r_1 = r_2 = 1$. These are the two triangular points.

*Case $`y = 0`$.* On the axis $\Omega_x$ is a function of $x$ alone, with the derivative $\Omega_{xx} = 1 + 2(1 - \mu)/r_1^3 + 2\mu/r_2^3 > 0$. In each of the three intervals it rises from $-\infty$ to $+\infty$, since the attraction of each body diverges at the ends of the intervals and the term $x$ dominates at large distances. It therefore vanishes exactly once in each. ∎

`m.lagrange_points()` finds the three roots with Brent's method. In the usual numbering L1 lies between the bodies, L2 beyond the smaller and L3 beyond the larger one; L4 is ahead of the smaller body and L5 behind it.

**Distance of L1 and L2.** Near a small second body put $x = 1 - \mu + \varrho$ with $\lvert\varrho\rvert \ll 1$. To lowest order $\Omega_x = 3\varrho - \mu\varrho/\lvert\varrho\rvert^3$, and the equilibrium is at the distance

```math
r_H = \left( \frac{\mu}{3} \right)^{1/3},
\qquad\text{(1.19)}
```

the **Hill radius**, on both sides. `cr3bp_advanced.hill_radius(m)` returns it. Step sizes in several searches are measured in $r_H$, so that the same numbers suit every pair of bodies.

## 1.7 Motion near the equilibrium points

At a point on the axis $r_1$ and $r_2$ are measured along $x$, and all second derivatives of $\Omega$ depend on one number, $c = S$ at that point:

```math
\Omega_{xx} = 1 + 2c, \qquad \Omega_{yy} = 1 - c, \qquad \Omega_{zz} = -c, \qquad \Omega_{xy} = \Omega_{xz} = \Omega_{yz} = 0 .
\qquad\text{(1.20)}
```

**Theorem 1.4.** *At L1, L2 and L3 the linear motion is the product of a hyperbolic direction, an oscillation in the plane and an oscillation perpendicular to it, for every $`\mu`$ in $`(0, \frac12]`$.*

*Proof.* First, $c > 1$. At L1 both distances are below 1, so $c > (1 - \mu) + \mu = 1$. At the other two points (1.18) with $\Omega_x = 0$ reads

```math
x\,(1 - c) = \mu(1 - \mu)\left( \frac{1}{r_1^3} - \frac{1}{r_2^3} \right).
\qquad\text{(1.21)}
```

At L2, $x > 0$ and $r_1 > r_2$, so $1 - c < 0$. At L3, $x < 0$ and $r_1 < r_2$, so again $1 - c < 0$.

The equation in $z$ is $\ddot z = -c z$, an oscillation with the frequency $\sqrt c$. In the plane, $e^{\lambda t}$ solves the linear equations if

```math
\lambda^4 + (2 - c)\, \lambda^2 + (1 + 2c)(1 - c) = 0,
\qquad
\lambda^2 = \tfrac12 \left[\, c - 2 \pm \sqrt{9c^2 - 8c}\, \right].
\qquad\text{(1.22)}
```

The product of the two values of $\lambda^2$ is $(1 + 2c)(1 - c) < 0$. One of them is positive and gives the exponents $\pm\lambda$ of a hyperbolic direction; the other is negative and gives an oscillation with the frequency $\omega = \sqrt{-\lambda^2}$. ∎

The periodic part in the plane is an ellipse about the point,

```math
x - x_L = -A_x \cos\omega t, \qquad y = \kappa A_x \sin\omega t, \qquad \kappa = \frac{\omega^2 + 1 + 2c}{2\omega},
\qquad\text{(1.23)}
```

where $\kappa$ follows from inserting the first two expressions into $\ddot x - 2\dot y = (1 + 2c)(x - x_L)$. This ellipse is the first guess for a Lyapunov orbit in [chapter 3](03-periodic-orbits.md).

**Theorem 1.5.** *The linear motion about L4 and L5 is oscillatory when $`27\mu(1 - \mu) < 1`$, that is for $`\mu < 0.03852`$.*

*Proof.* With $r_1 = r_2 = 1$ equation (1.13) gives $\Omega_{xx} = \frac34$, $\Omega_{yy} = \frac94$ and $\Omega_{xy} = \pm\frac{3\sqrt3}{4}(1 - 2\mu)$. The planar equation is

```math
\lambda^4 + (4 - \Omega_{xx} - \Omega_{yy})\lambda^2 + \Omega_{xx}\Omega_{yy} - \Omega_{xy}^2
= \lambda^4 + \lambda^2 + \tfrac{27}{4}\mu(1 - \mu) = 0 .
\qquad\text{(1.24)}
```

Both values of $\lambda^2$ are real, different and negative exactly when the discriminant $1 - 27\mu(1 - \mu)$ is positive. The motion in $z$, $\ddot z = -z$, is always an oscillation. ∎

```python
import numpy as np
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
for name, p in m.lagrange_points().items():
    lam = np.linalg.eigvals(m.A(0, np.r_[p, 0, 0, 0]))
    print(name, p[:2].round(6), "C =", round(m.jacobi(np.r_[p, 0, 0, 0]), 6), "largest growth rate", round(lam.real.max(), 4))
```

## 1.8 The elliptic problem

The Moon's orbit has an eccentricity of 0.055 and Mercury's 0.206. `ER3BP` lets the two bodies move on a Kepler ellipse. The coordinates are divided by the momentary distance of the bodies, so that both rest at the same places as in the circular problem, and the true anomaly $\nu$ replaces the time.

**Theorem 1.6.** *Let the bodies move on an ellipse with semi-major axis 1 and eccentricity $`e`$, and let $`\xi = (\xi, \eta, \zeta)`$ be the coordinates in the frame that turns with them, divided by their distance. With primes for derivatives with respect to $`\nu`$ and with $`\Omega`$ from (1.10),*

```math
\begin{aligned}
\xi'' - 2\eta' &= \frac{1}{1 + e\cos\nu}\, \frac{\partial\Omega}{\partial\xi}, \\
\eta'' + 2\xi' &= \frac{1}{1 + e\cos\nu}\, \frac{\partial\Omega}{\partial\eta}, \\
\zeta'' &= \frac{1}{1 + e\cos\nu} \left( \frac{\partial\Omega}{\partial\zeta} - e\cos\nu\; \zeta \right).
\end{aligned}
\qquad\text{(1.25)}
```

*Proof.* Use Lemma 1.1 with $\theta = \nu$, $\ddot B = 0$, and the distance $l = p/(1 + e\cos\nu)$ with $p = 1 - e^2$. By (1.7) the term with $2\dot l\dot\nu + l\ddot\nu$ vanishes. Derivatives change as $\dot\xi = \dot\nu\thinspace \xi'$ and $\ddot\xi = \dot\nu^2 \xi'' + \ddot\nu\thinspace \xi'$, so the factor of $\xi'$ is $l\ddot\nu + 2\dot l\dot\nu + 2 l\dot\nu^2 K = 2 l \dot\nu^2 K$. What remains is

```math
l \dot\nu^2 \left( \xi'' + 2K\xi' + K^2 \xi \right) + \ddot l\, \xi
= -\frac{1}{l^2} \left[ \frac{(1 - \mu)(\xi - \xi_1)}{r_1^3} + \frac{\mu(\xi - \xi_2)}{r_2^3} \right],
\qquad\text{(1.26)}
```

where $\xi_1$ and $\xi_2$ are the places of the two bodies. Divide by $l\dot\nu^2$. With $h^2 = p$ and $l^2\dot\nu = h$,

```math
\frac{1}{l^3\dot\nu^2} = \frac{l}{h^2} = \frac{1}{1 + e\cos\nu},
\qquad
\frac{\ddot l}{l\dot\nu^2} = 1 - \frac{1}{l^3\dot\nu^2} = \frac{e\cos\nu}{1 + e\cos\nu}.
\qquad\text{(1.27)}
```

In the plane $K^2\xi = -\xi$, and $-\xi + \xi\thinspace e\cos\nu/(1 + e\cos\nu) = -\xi/(1 + e\cos\nu)$. Moved to the right this completes $\partial\Omega/\partial\xi$ and $\partial\Omega/\partial\eta$. Perpendicular to the plane $K^2$ contributes nothing and the term $\ddot l\thinspace \zeta$ stays, which gives the third line. ∎

The equations are equations (50′) and (50″) of Szebehely (1967), section 10.3, where the larger body is again at $+\mu$. For $e = 0$ they are those of the circular problem.

**No constant.** The combination

```math
C_e = \frac{2\Omega - e\cos\nu\; \zeta^2}{1 + e\cos\nu} - \lvert\xi'\rvert^2
\qquad\text{changes as}\qquad
\frac{dC_e}{d\nu} = \frac{e\sin\nu}{(1 + e\cos\nu)^2} \left( 2\Omega + \zeta^2 \right).
\qquad\text{(1.28)}
```

The right-hand side of (1.25) is the gradient of half the first term, so only the explicit dependence on $\nu$ remains, by the same calculation as in Theorem 1.2. `ER3BP.jacobi(x, nu)` returns the constant that the circular problem would have at that moment, not $C_e$.

**Time and scale.** The state in units of the semi-major axis and of the mean motion follows from

```math
\rho = \frac{1 - e^2}{1 + e\cos\nu}, \qquad
\frac{d\nu}{d\tau} = \frac{(1 + e\cos\nu)^2}{(1 - e^2)^{3/2}}, \qquad
r = \rho\, \xi, \qquad
\dot r = \frac{d\nu}{d\tau} \left( \frac{d\rho}{d\nu}\, \xi + \rho\, \xi' \right).
\qquad\text{(1.29)}
```

| Name | Meaning |
| --- | --- |
| `ER3BP.system(name, e=None, nu0=0)` | a named pair with its mean eccentricity, or another one |
| `m.scale(nu)` | $\rho$, $d\rho/d\nu$ and $d\nu/d\tau$ |
| `m.pulsating_to_synodic(x, nu)`, `m.synodic_to_pulsating(x, nu)` | equation (1.29) and its inverse |
| `m.nu_to_time(nu)`, `m.time_to_nu(tau)` | Kepler's equation, for any number of revolutions |

The independent variable of `propagate` is the true anomaly for this model.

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

`BCP` adds a fourth body on a circle around the barycentre of the first two. For a planet and its moon this is the Sun, for the Sun and a planet it is Jupiter, and for the Sun and Jupiter it is Saturn. In the units of (1.8) it has the mass $m_s$, the distance $a_s$ and the direction

```math
r_s(t) = a_s \left( \cos\theta_s,\; \sin\theta_s,\; 0 \right), \qquad \theta_s(t) = \theta_{s0} + \omega_s t .
\qquad\text{(1.30)}
```

**Derivation.** The origin is the barycentre of the first two bodies. The fourth body attracts it, so the origin is accelerated: $\ddot B = m_s r_s / a_s^3$ in the rotating axes. Moving this term of Lemma 1.1 to the right-hand side gives

```math
\ddot r = \nabla\Omega - 2K\dot r - \varepsilon\, m_s \left( \frac{r - r_s}{\lvert r - r_s \rvert^3} + \frac{r_s}{a_s^3} \right).
\qquad\text{(1.31)}
```

The first term in the bracket is called direct, the second indirect. Near the origin they almost cancel, and the difference is the tide. The number $\varepsilon$ is 1 in nature. With values between 0 and 1 a solution can be led step by step from the circular problem to this one.

The angular velocity in the rotating frame is $\omega_s = n_s t^\ast - 1$, where $n_s$ is the mean motion of the fourth body; it is negative for a planet with a moon, because the frame turns faster than the Sun moves. For the Earth–Moon pair the defaults are $m_s = 328{,}900.5614$, $a_s = 388.811143$ and $\omega_s = -0.925195985520347$. The last two are the values of Simó, Gómez, Jorba and Masdemont, *The bicircular model near the triangular libration points of the RTBP* (1995), pp. 344–345, who write the angular velocity with the opposite sign, and of Koon, Lo, Marsden and Ross, *Dynamical Systems, the Three-Body Problem and Space Mission Design* (2022), equations (5.3.5) to (5.3.7). For the mass both have 328,900.55 and 328,900.54, which differ from the default by less than one part in ten million. The numbers belong to a mean distance of about 384,400 km. Halo uses them unchanged with its own unit of length, which is 1.4 % longer (section 1.2).

The model is not a solution of the four-body problem. The three heavy bodies are moved on given circles, which do not satisfy Newton's equations together.

**The Jacobi constant changes.** With $a_4$ for the last term of (1.31), the proof of Theorem 1.2 now gives

```math
\dot C = -2\, v \cdot a_4 .
\qquad\text{(1.32)}
```

| Name | Meaning |
| --- | --- |
| `BCP.system(name, theta_s0=0, eps=1, fourth_body=None)` | a named pair and its fourth body |
| `BCP(mu, lstar, tstar, ms, a_s, omega_s, theta_s0, eps)` | any other values |

`BCR4BP` is another name of the same class.

## 1.10 The Sun and the Earth–Moon pair

`BCP_SB1` is the bicircular problem seen from the other side. The frame turns with the Sun and the barycentre $B_1$ of the Earth and the Moon, and is useful for paths that leave the Earth–Moon pair. The Sun rests at $(-\mu, 0, 0)$ with the mass $1 - \mu$, and $B_1$ at $(1 - \mu, 0, 0)$. The Earth and the Moon, with the masses $m_E$ and $m_M$, move on circles about it:

```math
\begin{aligned}
r_E(t) &= B_1 - \frac{m_M}{m_E + m_M}\, a_{EM}\, u(t), \qquad
r_M(t) = B_1 + \frac{m_E}{m_E + m_M}\, a_{EM}\, u(t), \\
u(t) &= \left( \cos\theta, \sin\theta, 0 \right), \qquad \theta(t) = \theta_0 + \omega_{EM}\, t .
\end{aligned}
\qquad\text{(1.33)}
```

The equation of motion is (1.11) with $\mu/r_2$ replaced by two terms,

```math
\ddot r = -2K\dot r - K^2 r - (1 - \mu)\frac{r - r_\odot}{\lvert r - r_\odot\rvert^3} - m_E \frac{r - r_E}{\lvert r - r_E \rvert^3} - m_M \frac{r - r_M}{\lvert r - r_M \rvert^3} .
\qquad\text{(1.34)}
```

There is no indirect term, because the origin is the barycentre of the Sun, the Earth and the Moon together and is not accelerated. For $a_{EM} \to 0$ the model becomes the circular problem of the Sun and $B_1$. `m.body_positions(t)` returns $r_E$ and $r_M$.

## 1.11 The ephemeris model

`EphemerisNBody` takes the positions of the bodies from JPL's DE440, or from any other SPICE file. The origin is one of the bodies, the *centre* with gravitational parameter $\mu_0$, and the axes do not turn (J2000 by default).

**Derivation.** Let $X$, $X_0$ and $X_j$ be the positions of the spacecraft, the centre and the other bodies in an inertial frame, $r = X - X_0$ and $r_j = X_j - X_0$. The bodies attract the spacecraft and the centre. Subtracting the two accelerations gives

```math
\ddot r = -\mu_0 \frac{r}{\lvert r \rvert^3} - \sum_j \mu_j \left( \frac{r - r_j(t)}{\lvert r - r_j(t) \rvert^3} + \frac{r_j(t)}{\lvert r_j(t) \rvert^3} \right) + a_{J_2} + a_{\mathrm{sun}} + a_{\mathrm{field}} .
\qquad\text{(1.35)}
```

The last three terms are optional and are explained in the next sections.

**Accuracy close to the centre.** For a satellite of the Earth the two terms in the bracket for the Sun agree in about four digits, and these digits would be lost in the subtraction. With

```math
q = \frac{r \cdot (r - 2 r_j)}{\lvert r_j \rvert^2}, \qquad
F(q) = \frac{q\,(3 + 3q + q^2)}{1 + (1 + q)^{3/2}},
\qquad\text{(1.36)}
```

the bracket is exactly

```math
\frac{r - r_j}{\lvert r - r_j \rvert^3} + \frac{r_j}{\lvert r_j \rvert^3} = \frac{r + F(q)\, r_j}{\lvert r - r_j \rvert^3} .
\qquad\text{(1.37)}
```

*Proof.* From the definition $\lvert r - r_j \rvert^2 = \lvert r_j \rvert^2 (1 + q)$. The left side times $\lvert r - r_j \rvert^3$ is $r - r_j + (1 + q)^{3/2} r_j$, so $F = (1 + q)^{3/2} - 1$. Multiplying and dividing by $(1 + q)^{3/2} + 1$ turns the numerator into $(1 + q)^3 - 1 = q(3 + 3q + q^2)$. ∎

Halo uses this form where $\lvert r \rvert < \frac12 \lvert r_j \rvert$. It is equations (8.59) to (8.61) of Battin, *An Introduction to the Mathematics and Methods of Astrodynamics* (1999).

**Positions of the bodies.** The positions $r_j(t)$ are fitted once with Chebyshev polynomials on pieces of `seg_days` days and are then evaluated in Fortran, see [chapter 10](10-frames-and-time.md#104-tables-of-the-positions-of-bodies). Time in this model is $\tau = (t - t_{\mathrm{ref}})/t^\ast$; `m.tau(et)` and `m.et(tau)` convert.

**Parameters**

| Parameter | Meaning |
| --- | --- |
| `center`, `bodies` | the origin, and the other bodies whose gravity acts |
| `et_ref`, `span` | the moment $\tau = 0$ [TDB seconds after J2000], and the days before and after it that the table covers |
| `lstar`, `tstar` | units; without `tstar` it is chosen so that $\mu_0 = 1$ |
| `eps`, `eps_bodies` | a factor on the gravitational parameters of the bodies named (all if none is named), for continuation from a simpler model |
| `gm` | gravitational parameters [km³/s²] if others than those of DE440 are wanted, for the centre and for all bodies |
| `srp_k`, `srp_shadow`, `shadow_radius` | sunlight, section 1.13 |
| `j2`, `j2_radius`, `pole`, `figure` | oblateness of the centre, section 1.12 |
| `gravity_field` | a field in spherical harmonics, section 1.14 |
| `slot` | the place of the table in the Fortran memory; models that are used at the same time need different ones |

The planets with moons stand at the barycentres of their systems, with the mass of the moons. Relativity and the tides of the Earth are not in the model.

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

A planet that is flattened by its rotation has the potential, to the first term beyond the point mass,

```math
U(r) = \frac{\mu_0}{\lvert r \rvert} - \frac{\mu_0 J_2 R^2}{2} \left( \frac{3 u^2}{\lvert r \rvert^5} - \frac{1}{\lvert r \rvert^3} \right), \qquad u = r \cdot k ,
\qquad\text{(1.38)}
```

with the equatorial radius $R$, the unit vector $k$ along the pole and the coefficient $J_2$. In textbooks the second term is often written with the Legendre polynomial $P_2(\sin\varphi) = \frac12(3\sin^2\varphi - 1)$ of the latitude, where $\sin\varphi = u/\lvert r \rvert$.

**Acceleration.** With $\nabla u = k$ and $\nabla\lvert r \rvert^{-n} = -n\thinspace r\thinspace \lvert r \rvert^{-n-2}$ the gradient of the second term is

```math
a_{J_2}(r) = -\frac{3}{2} \frac{\mu_0 J_2 R^2}{\lvert r \rvert^5} \left[ \left( 1 - \frac{5u^2}{\lvert r \rvert^2} \right) r + 2 u\, k \right].
\qquad\text{(1.39)}
```

**The pull on the bulge.** The other bodies attract the bulge of the centre as well, which moves the origin. By Newton's third law the body $j$ exerts the force $-m_j\thinspace a_{J_2}(r_j)$ on the centre, where $a_{J_2}(r_j)$ is (1.39) at the place of the body. Dividing by the mass of the centre and subtracting this acceleration of the origin adds

```math
\sum_j \frac{\mu_j}{\mu_0}\, a_{J_2}(r_j)
\qquad\text{(1.40)}
```

to the right-hand side of (1.35). It is included with `figure=True`, the default, if `j2` is given.

The pole is a fixed direction in the axes of the model. The secular effects of $J_2$ on an orbit are derived in [chapter 9](09-orbits-about-a-body.md#94-the-slow-change-of-an-orbit-by-the-oblateness).

## 1.13 Sunlight and shadow

Light that falls on a sphere pushes it away from the Sun with

```math
a_{\mathrm{sun}} = \nu_s\, k_s\, \frac{r - r_\odot}{\lvert r - r_\odot \rvert^3},
\qquad k_s = C_r \frac{A}{m}\, P_0\, d_0^2 ,
\qquad\text{(1.41)}
```

where $A/m$ is the area per mass [m²/kg], $C_r$ the coefficient of reflection (1 for a black sphere), $P_0 = 4.56 \cdot 10^{-6}$ N/m² the pressure of sunlight at the distance $d_0 = 1$ au, which is the flux 1367 W/m² divided by the speed of light, and $\nu_s$ the share of the solar disc that is visible. The product $P_0 d_0^2$ for 1 m²/kg is `constants.SRP_FLUX_1AU`, so `srp_k = Cr * area / mass * constants.SRP_FLUX_1AU`.

**The visible share.** Seen from the spacecraft, the Sun and the central body are discs with the angular radii

```math
\alpha = \arcsin\frac{R_\odot}{\lvert r_\odot - r \rvert}, \qquad
\beta = \arcsin\frac{R_0}{\lvert r \rvert}, \qquad
\gamma = \arccos\frac{-r \cdot (r_\odot - r)}{\lvert r \rvert\, \lvert r_\odot - r \rvert},
\qquad\text{(1.42)}
```

where $\gamma$ is the angle between their centres. If $\gamma \ge \alpha + \beta$ the discs do not touch and $\nu_s = 1$. If $\gamma \le \beta - \alpha$ the Sun is covered and $\nu_s = 0$. If $\gamma \le \alpha - \beta$ the body stands in front of the Sun without covering it, and $\nu_s = 1 - \beta^2/\alpha^2$. Otherwise the discs overlap in a lens. With

```math
x = \frac{\gamma^2 + \alpha^2 - \beta^2}{2\gamma}, \qquad y = \sqrt{\alpha^2 - x^2},
\qquad\text{(1.43)}
```

the lens consists of two segments of circles, and

```math
\nu_s = 1 - \frac{1}{\pi\alpha^2} \left( \alpha^2 \arccos\frac{x}{\alpha} + \beta^2 \arccos\frac{\gamma - x}{\beta} - \gamma y \right).
\qquad\text{(1.44)}
```

*Derivation.* The circles cross at the distance $x$ from the centre of the first, at the height $\pm y$, which follows from $x^2 + y^2 = \alpha^2$ and $(\gamma - x)^2 + y^2 = \beta^2$. A segment of a circle is a sector minus a triangle. The two sectors have the areas $\alpha^2\arccos(x/\alpha)$ and $\beta^2\arccos((\gamma - x)/\beta)$, and the two triangles together $xy + (\gamma - x)y = \gamma y$. ∎ The discs are treated as flat, which is good for small angles. The same formulas are in Montenbruck and Gill, *Satellite Orbits* (2000), section 3.4.†

`srp_shadow="conical"` uses this share. With `"cylindrical"` the shadow is a cylinder with the radius of the body, and with `"none"`, the default, the Sun is always visible. Only the central body casts a shadow. The derivative of $\nu_s$ is left out of the matrix $G$, so that the variational equations are slightly inexact inside the penumbra.

## 1.14 A gravity field in spherical harmonics

For low orbits `gravity_field` replaces the single term $J_2$ by a field up to any degree. In axes fixed to the body, with the latitude $\varphi$ and the longitude $\lambda$,

```math
U = \frac{\mu_0}{r} \left[ 1 + \sum_{n=2}^{N} \left( \frac{R}{r} \right)^n \sum_{m=0}^{n} \bar P_{nm}(\sin\varphi) \left( \bar C_{nm}\cos m\lambda + \bar S_{nm}\sin m\lambda \right) \right],
\qquad\text{(1.45)}
```

with the fully normalised coefficients that the published fields contain. The zonal coefficients are related to the usual $J_n$ by $\bar C_{n0} = -J_n / \sqrt{2n + 1}$.

Here $\bar P_{nm}(u) = (1 - u^2)^{m/2} \bar A_{nm}(u)$, where $\bar A_{nm}$ is a multiple of the $m$-th derivative of the Legendre polynomial $P_n$,

```math
\bar A_{nm}(u) = N_{nm} \frac{d^m P_n}{du^m}, \qquad
N_{nm} = \sqrt{(2 - \delta_{m0})(2n + 1) \frac{(n - m)!}{(n + m)!}} .
\qquad\text{(1.46)}
```

**Without a singularity at the poles.** The longitude is not defined at the poles. S. Pines† (*Uniform representation of the gravitational potential and its derivatives*, AIAA Journal 11, 1508–1511, 1973) writes the potential with the direction cosines

```math
s = \frac{x}{r}, \qquad t = \frac{y}{r}, \qquad u = \frac{z}{r} .
\qquad\text{(1.47)}
```

Since $\cos\varphi\thinspace e^{i\lambda} = s + it$ and $\cos\varphi = \sqrt{1 - u^2}$,

```math
\bar P_{nm}(\sin\varphi)\, e^{im\lambda} = \bar A_{nm}(u)\, (s + it)^m .
\qquad\text{(1.48)}
```

Let $c_m$ and $d_m$ be the real and the imaginary part of $(s + it)^m$, and

```math
\rho_n = \frac{\mu_0}{r} \left( \frac{R}{r} \right)^n, \qquad
D_{nm} = \bar C_{nm} c_m + \bar S_{nm} d_m .
\qquad\text{(1.49)}
```

Then $U$ is a sum of terms $\rho_n \bar A_{nm}(u) D_{nm}(s, t)$, a function of $r$, $s$, $t$ and $u$. The chain rule with $\nabla r = \hat r$ and $\nabla s = (e_x - s\hat r)/r$, and similarly for $t$ and $u$, gives

```math
\nabla U = \frac1r \left( U_s\, e_x + U_t\, e_y + U_u\, e_z \right) + \left[ U_r - \frac{s U_s + t U_t + u U_u}{r} \right] \hat r ,
\qquad\text{(1.50)}
```

in which subscripts are partial derivatives. No term divides by $\cos\varphi$. The polynomials follow from recurrences in the degree,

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

and the derivative needed for $U_u$ from the next order,

```math
\frac{d\bar A_{nm}}{du} = \alpha_{nm}\, \bar A_{n,m+1}, \qquad
\alpha_{n0} = \sqrt{\frac{n(n+1)}{2}}, \qquad
\alpha_{nm} = \sqrt{(n-m)(n+m+1)} \quad (m \ge 1).
\qquad\text{(1.52)}
```

*Proof.* Without the factors $N_{nm}$, write $A_{nm} = d^m P_n/du^m$, so that $dA_{nm}/du = A_{n,m+1}$. The ratio $N_{nm}/N_{n,m+1}$ is $\sqrt{(n - m)(n + m + 1)}$, divided by $\sqrt2$ for $m = 0$. This is (1.52). For (1.51) take the two relations

```math
n P_n = (2n - 1) u P_{n-1} - (n - 1) P_{n-2}, \qquad P_n' - P_{n-2}' = (2n - 1) P_{n-1} ,
\qquad\text{(1.53)}
```

the first of which is (8.71) of Battin (1999), and the second the sum of his (8.73) and of his (8.72) for $n - 1$. Differentiate the first $m$ times and the second $m - 1$ times. The term $(2n - 1)m A_{n-1,m-1}$ in the first is then $m(A_{nm} - A_{n-2,m})$ by the second, and

```math
(n - m) A_{nm} = (2n - 1)\, u\, A_{n-1,m} - (n + m - 1) A_{n-2,m} .
\qquad\text{(1.54)}
```

Multiplying by $N_{nm}/(n - m)$ gives the last line of (1.51). For $m = n - 1$ the last term is zero. The highest derivative $A_{nn}$ is a constant, $A_{nn} = (2n - 1) A_{n-1,n-1}$, which gives the first line. ∎

The body turns about a fixed pole at a constant rate. A vector goes from the axes of the model to those of the body by $R_3(W_0 + \dot W t)\thinspace Q$. The matrix $Q$ goes to axes whose third one is the pole, and $R_3(W)$ to axes turned about it by the angle $W$. The gradient of the acceleration comes from differentiating (1.50) once more and is exact as well.

| Name | Meaning |
| --- | --- |
| `GravityField.from_file(path, degree, order, body, et_ref)` | coefficients from an ICGEM (`.gfc`) or GMAT (`.cof`) file, turning with the named body |
| `GravityField.zonal(mu, radius, j2, j3, j4, pole)` | a field from the usual $J_2$, $J_3$ and $J_4$ |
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

Models of irregular small bodies, from point masses to polyhedra, are in [chapter 9](09-orbits-about-a-body.md#910-small-bodies).

## 1.15 Hill's problem

`Hill` describes the motion near the smaller body when its mass is very small, for a moon, an asteroid or the Earth in the field of the Sun.

**Derivation.** Put the origin of the circular problem into the smaller body and measure lengths there in units of $\mu^{1/3}$,

```math
x = 1 - \mu + \mu^{1/3} X, \qquad y = \mu^{1/3} Y, \qquad z = \mu^{1/3} Z .
\qquad\text{(1.55)}
```

The time does not change. With $\varrho = \sqrt{X^2 + Y^2 + Z^2}$ the attraction of the smaller body is $-\mu\thinspace \mu^{1/3}X/(\mu\varrho^3)$, that is $\mu^{1/3}$ times $-X/\varrho^3$. The attraction of the larger body and the centrifugal term are expanded about $r_1 = 1$. At the origin they are $(1 - \mu) - (1 - \mu) = 0$. Their first derivatives are 3, 0 and $-1$ along the three axes, by (1.20) with $c = 1$ for the larger body alone, up to terms of the size of $\mu$. The second derivatives contribute terms of the size of $\mu^{2/3}$. Dividing by $\mu^{1/3}$ and letting $\mu \to 0$,

```math
\ddot X - 2\dot Y = 3X - \frac{X}{\varrho^3}, \qquad
\ddot Y + 2\dot X = -\frac{Y}{\varrho^3}, \qquad
\ddot Z = -Z - \frac{Z}{\varrho^3} .
\qquad\text{(1.56)}
```

The error of the accelerations is of the relative size $\mu^{1/3}$, which is 0.23 for the Earth and the Moon and 0.014 for the Sun and the Earth. No parameter is left, so one orbit of (1.56) stands for an orbit about every small body. The equations are (1) to (4) of G. Gómez, M. Marcote and J. M. Mondelo, *The invariant manifold structure of the spatial Hill's problem*, Dynamical Systems 20, 115 (2005).

The right-hand side is the gradient of $\Omega_H = \frac12(3X^2 - Z^2) + 1/\varrho$, and the proof of Theorem 1.2 gives the constant

```math
C_H = 3X^2 - Z^2 + \frac{2}{\varrho} - \left( \dot X^2 + \dot Y^2 + \dot Z^2 \right) .
\qquad\text{(1.57)}
```

There are two points of rest. For $Y = Z = 0$ the first equation requires $3X = X/\lvert X\rvert^3$, so they lie at $X = \pm 3^{-1/3}$. This is the Hill radius (1.19) in units of $\mu^{1/3}$.

| Name | Meaning |
| --- | --- |
| `Hill.system(name)`, `Hill.of(m)` | the problem near the smaller body of a named pair, or of a `CR3BP` |
| `h.to_pair(x)`, `h.from_pair(x)` | equation (1.55), for states: Hill's units to those of the circular problem, and back |
| `h.jacobi(x)` | equation (1.57) |
| `h.lagrange_points()` | the two points of rest |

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

## 1.16 Four bodies with elliptic and inclined orbits

`ER4BP` joins the problems of the last sections. The two main bodies move on an ellipse as in section 1.8, and a further body moves on an ellipse of its own, whose plane may be inclined to theirs. It is closer to the real motion than either the elliptic or the bicircular problem, while its orbits are still two fixed ellipses.

**The place of the further body.** Its orbit has the semi-major axis $a_4$ in units of that of the main bodies, the eccentricity $e_4$, the mean motion $n_4$ in units of theirs, and the mean anomaly $M_4$ at the moment at which the main bodies are closest. At the true anomaly $\nu$ of the main bodies the time since then is the mean anomaly $ℳ(\nu)$ of their orbit, from Kepler's equation. The eccentric anomaly $E$ of the further body follows from $E - e_4 \sin E = M_4 + n_4 ℳ(\nu)$, and its position in axes that do not turn is

```math
R_4 = a_4 \left[ (\cos E - e_4)\, \hat P + \sqrt{1 - e_4^2}\, \sin E\; \hat Q \right],
\qquad\text{(1.58)}
```

where $\hat P$ points to the closest point of the orbit and $\hat Q$ is perpendicular to it in the plane of the orbit, in the direction of the motion. In the frame of section 1.8 the place is $\xi_4 = R_3(\nu) R_4/\rho$, with $\rho$ from (1.29) and $R_3$ as in section 1.14.

**Theorem 1.7.** *With the further body of the mass $`m_4`$, in units of the mass of the two main bodies, the equations are*

```math
\xi'' + 2K\xi' = \frac{1}{1 + e\cos\nu} \left[ \nabla\Omega(\xi) - e\cos\nu\; \zeta\, \hat z
- m_4 \left( \frac{\xi - \xi_4}{\lvert \xi - \xi_4 \rvert^3} + \frac{\xi_4}{\lvert \xi_4 \rvert^3} \right) \right].
\qquad\text{(1.59)}
```

*Proof.* The first two terms are Theorem 1.6. In axes that do not turn the further body adds the acceleration $-m_4 \left[ (X - R_4)/\lvert X - R_4 \rvert^3 + R_4/\lvert R_4 \rvert^3 \right]$ relative to the barycentre of the main bodies, as in (1.31). All lengths are $\rho$ times those of the frame, so in its axes this is $\rho^{-2}$ times the bracket of (1.59). In the proof of Theorem 1.6 every acceleration was divided by $l\dot\nu^2$, and $1/(l^3\dot\nu^2) = 1/(1 + e\cos\nu)$ by (1.27). ∎

For $e = e_4 = 0$ and no inclination (1.59) is the bicircular problem (1.31), and for $m_4 = 0$ the elliptic problem (1.25). S. Carletta, M. Pontani and P. Teofilatto, *Aerospace* 9, 175 (2022), equation (3), write the same problem for three bodies of any mass without the last term, the acceleration of the barycentre, and apply it to Jupiter, Europa and Io.

**A pair in the place of the second body.** For the Sun with the Earth and the Moon, `split=True` divides the second body into two, as in section 1.10. The further body is then the smaller one of the pair, $m_4$ its part of the mass of the pair, and (1.58) its position relative to the larger one. With $\xi_2 = (1 - \mu, 0, 0)$ the two stand at

```math
\xi_a = \xi_2 - m_4\, \xi_4, \qquad \xi_b = \xi_2 + (1 - m_4)\, \xi_4 ,
\qquad\text{(1.60)}
```

and in $\nabla\Omega$ the attraction of the second body is replaced by those of the masses $\mu(1 - m_4)$ and $\mu m_4$ at these places. There is no further term, because the origin is the barycentre of all three.

| Name | Meaning |
| --- | --- |
| `ER4BP.system(name, e=None, nu0=0, e4=None, inclination=0, node=0, periapsis=0, M4=0)` | a named pair with its further body, and the angles of the orbit of that body [rad]; eccentricities that are not given are taken from a table |
| `ER4BP.on_date(primaries, et, fourth, split=False)` | both ellipses as they are at a date, from the ephemeris |
| `m.fourth_position(nu)` | $\xi_4$ |
| `m.inclination` | the angle between the two planes |

The further body moves on a fixed ellipse. The Sun changes the orbit of the Moon within weeks, so the model describes the real motion well only near the date for which it was made.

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

## 1.17 One state in several models

`fidelity.compare_models` flies the same initial state in the two-body problem, the circular, elliptic and bicircular problems and the ephemeris model, and measures how far the paths move apart. For the comparison every state is given in the coordinates in which both bodies are at rest. In the elliptic problem and the ephemeris model these are lengths divided by the momentary distance of the bodies (section 1.8 and [chapter 10](10-frames-and-time.md)). The differences are then multiplied by the constant $\ell^\ast$. With `mode="transition"` the path of the circular problem is corrected in the elliptic and bicircular problems and in the ephemeris model `"de440"` by multiple shooting, so that it stays continuous without burns. The path of the two-body problem is flown in both modes. `"de440_hifi"` flies the corrected states of `"de440"` with $J_2$ and sunlight and does not correct them again.

```python
from halo import fidelity

seed = fidelity.get_archetype_seed(next(iter(fidelity.MISSION_ARCHETYPES)))
r = fidelity.compare_models("earth-moon", seed["x0_syn"], 6.0, models=("cr3bp", "er3bp", "bcr4bp"))
for name, d in r["results"].items():
    print(f"{name:8s} distance from the circular problem after 6 days: {d['dr_km'][-1]:10.1f} km")
```

`fidelity.sweep_model_parameter` repeats the comparison while one parameter changes: the true anomaly or the eccentricity of the elliptic problem, or the direction or the mass of the fourth body.
