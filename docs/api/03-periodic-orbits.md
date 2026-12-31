# 3. Periodic orbits

Periodic orbits of the circular problem are the skeleton of its motion. This chapter covers how they are found, followed through their families, tested for stability, carried into the ephemeris model and kept with small burns. The modules are [`cr3bp`](../../src/halo/cr3bp.py), [`solvers`](../../src/halo/solvers.py), [`cr3bp_advanced`](../../src/halo/cr3bp_advanced.py), [`discovery`](../../src/halo/discovery.py), [`poincare`](../../src/halo/poincare.py), [`shooting`](../../src/halo/shooting.py) and [`station_keeping`](../../src/halo/station_keeping.py).

**Contents**

- [3.1 Symmetry](#31-symmetry)
- [3.2 Differential correction](#32-differential-correction)
- [3.3 Families and continuation](#33-families-and-continuation)
- [3.4 Stability](#34-stability)
- [3.5 The families of the library](#35-the-families-of-the-library)
- [3.6 Searching without a guess](#36-searching-without-a-guess)
- [3.7 Poincaré maps and resonant orbits](#37-poincaré-maps-and-resonant-orbits)
- [3.8 Multiple shooting](#38-multiple-shooting)
- [3.9 From the circular problem to the ephemeris model](#39-from-the-circular-problem-to-the-ephemeris-model)
- [3.10 Staying on an orbit](#310-staying-on-an-orbit)
- [3.11 A given trajectory in another model](#311-a-given-trajectory-in-another-model)

## 3.1 Symmetry

The function $\Omega$ of (1.10) contains $y$ and $z$ only through their squares. This gives the motion three mirror images. Define the diagonal matrices

```math
\begin{aligned}
G_{xz} &= \mathrm{diag}(1, -1, 1, -1, 1, -1), \\
G_x &= \mathrm{diag}(1, -1, -1, -1, 1, 1), \\
Z &= \mathrm{diag}(1, 1, -1, 1, 1, -1).
\end{aligned}
\qquad\text{(3.1)}
```

**Theorem 3.1.** *If $`x(t)`$ is a solution of (1.11), so are $`G_{xz}\thinspace x(-t)`$, $`G_x\thinspace x(-t)`$ and $`Z\thinspace x(t)`$.*

*Proof.* Reversing the time changes the sign of the velocity and keeps the acceleration. For $G_{xz}$ the new path is $(x, -y, z)$ at the time $-t$, with the velocity $(-\dot x, \dot y, -\dot z)$ and the acceleration $(\ddot x, -\ddot y, \ddot z)$. Inserted into (1.11), both sides of the first and the third equation are unchanged and both sides of the second change sign, since $\Omega_x$ and $\Omega_z$ are even in $y$ and $\Omega_y$ is odd. The other two cases are checked in the same way. ∎

**Theorem 3.2.** *Let a solution satisfy $`x(0) = G x(0)`$ and $`x(\tau) = G x(\tau)`$ with $`\tau > 0`$ and $`G`$ one of $`G_{xz}`$, $`G_x`$. Then it is periodic with the period $`2\tau`$.*

*Proof.* The solutions $x(t)$ and $Gx(-t)$ agree at $t = 0$ and are therefore the same: $x(-t) = Gx(t)$. At $t = \tau$ this gives $x(-\tau) = Gx(\tau) = x(\tau)$. Two moments $2\tau$ apart have the same state. ∎

The condition $x = G_{xz}\thinspace x$ means $y = \dot x = \dot z = 0$: the orbit crosses the plane $y = 0$ at a right angle. The condition $x = G_x\thinspace x$ means $y = z = \dot x = 0$: it crosses the $x$ axis at a right angle. Lyapunov, halo, butterfly and distant retrograde orbits have the first symmetry, axial orbits the second, and vertical orbits both. Half a revolution is enough to compute such an orbit, which halves the work and takes the square root of the growth of errors.

## 3.2 Differential correction

**Newton's method.** Every correction in the library is a system $F(X) = 0$ for a vector $X$ of unknowns, solved by `solvers.newton(fun, X0)`, where `fun` returns $F$ and the matrix $DF$ of its derivatives. Linearising at the current $X$ gives the step $\delta$ from

```math
DF\, \delta = -F .
\qquad\text{(3.2)}
```

With as many equations as unknowns the step is unique. With fewer equations there are many solutions and Halo takes the shortest.

**Theorem 3.3.** *If $`DF`$ has full row rank, the shortest solution of (3.2) is*

```math
\delta = -DF^{\mathsf T} \left( DF\, DF^{\mathsf T} \right)^{-1} F .
\qquad\text{(3.3)}
```

*Proof.* It is a solution, as multiplying by $DF$ shows. Any other solution is $\delta + w$ with $DF\thinspace w = 0$. Since $\delta$ is a combination of the rows of $DF$, it is perpendicular to $w$, so $\lvert \delta + w \rvert^2 = \lvert\delta\rvert^2 + \lvert w \rvert^2$. ∎

With more equations than unknowns the step of least squares is used, and also where the matrix in (3.3) is singular. A step that does not make $\lvert F \rvert$ smaller is halved. Below 1/64 of its full length it is accepted in any case. Close to a solution with a regular matrix each step squares the error, up to a constant factor, because the terms left out in (3.2) are quadratic in the error.

**Symmetric orbits.** By Theorem 3.2 an orbit with the symmetry $G_{xz}$ is given by $X = (x_0, z_0, \dot y_0, \tau)$, the start $(x_0, 0, z_0, 0, \dot y_0, 0)$ and the time $\tau$ of half a revolution. The conditions and their derivatives are

```math
F = \begin{pmatrix} y(\tau) \\ \dot x(\tau) \\ \dot z(\tau) \end{pmatrix},
\qquad
DF = \begin{pmatrix}
\Phi_{21} & \Phi_{23} & \Phi_{25} & \dot y \\
\Phi_{41} & \Phi_{43} & \Phi_{45} & \ddot x \\
\Phi_{61} & \Phi_{63} & \Phi_{65} & \ddot z
\end{pmatrix},
\qquad\text{(3.4)}
```

where $\Phi = \Phi(\tau, 0)$, and the last column, the derivative with respect to $\tau$, is taken at the time $\tau$. There are three equations for four unknowns, because the orbits form families. A fourth equation selects one: a fixed value of one of the unknowns, or a given Jacobi constant with the derivative

```math
\nabla C = \left( 2\Omega_x,\; 2\Omega_y,\; 2\Omega_z,\; -2\dot x,\; -2\dot y,\; -2\dot z \right).
\qquad\text{(3.5)}
```

For the symmetry $G_x$ the unknowns are $(x_0, \dot y_0, \dot z_0, \tau)$ and the conditions $y = z = \dot x = 0$. Halo families for mass ratios between 0 and 1 were computed by K. C. Howell, *Three-dimensional, periodic, 'halo' orbits*, Celestial Mechanics 32, 53–71 (1984).

**Orbits without symmetry** are closed over a full period. `correct_periodic` solves $\varphi_T(x_0) - x_0 = 0$ with $y_0 = 0$. `correct_at_jacobi` starts in the plane through the first guess $\hat x$ perpendicular to the motion there and fixes the energy,

```math
F = \begin{pmatrix} \varphi_T(x_0) - x_0 \\ f(\hat x) \cdot (x_0 - \hat x) \\ C(x_0) - C_{\mathrm{ref}} \end{pmatrix},
\qquad
DF = \begin{pmatrix} \Phi(T, 0) - I & f(\varphi_T(x_0)) \\ f(\hat x)^{\mathsf T} & 0 \\ \nabla C(x_0)^{\mathsf T} & 0 \end{pmatrix}.
\qquad\text{(3.6)}
```

These are eight equations for seven unknowns, but one follows from the others: if five independent components of the state return, the sixth does as well, because $C$ is constant along the flight.

| Name | Meaning |
| --- | --- |
| `cr3bp.correct_symmetric(m, x0, half_period, sym="xz", fix="z")` | equation (3.4); `sym` is `"xz"` or `"x-axis"`, `fix` one of `"x"`, `"z"`, `"vy"`, `"vz"`, `"tau"`, `"jacobi"` |
| `cr3bp.correct_periodic(m, x0, period)` | an orbit without symmetry |
| `cr3bp.correct_at_jacobi(m, x0, period, jacobi)` | the same at a given Jacobi constant |
| `cr3bp_advanced.differential_correction_trace(system, family, …)` | the correction with every iteration kept, for study |
| `solvers.newton(fun, X0, tol, maxiter)` | the solver itself, for other problems |

All of them return, or contain, a `PeriodicOrbit` with the start `x0`, the `period`, the `jacobi` constant, `states(n)` along the orbit, and the quantities of section 3.4.

```python
import numpy as np
from halo import cr3bp
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
guess = np.array([0.8234, 0.0, 0.0224, 0.0, 0.1343, 0.0])
o = cr3bp.correct_symmetric(m, guess, 1.3718, fix="z")
print("start", o.x0.round(8))
print("period [d]", o.period * m.tstar / 86400, " Jacobi constant", o.jacobi)
print("distance between start and end after one revolution", o.periodicity_error())
```

## 3.3 Families and continuation

**Theorem 3.4.** *Let a periodic orbit have the period $`T`$ and the matrix $`M = \Phi(T, 0)`$. If the eigenvalue 1 of $`M`$ has the multiplicity two and no more, the orbit belongs to a family with one parameter, and nearby members can be labelled by their Jacobi constant.*

*Proof.* Take a plane through a point of the orbit across the motion, and on it only the states with one value of $C$. This leaves four dimensions. The return map to this set depends smoothly on $C$. The derivative of the return map at the orbit has the eigenvalues of $M$ without the pair $(1, 1)$ (section 3.4), so none of them is 1, and the implicit function theorem gives exactly one fixed point for every nearby $C$. ∎

`continue_family` follows a family with the **pseudo-arclength method**. Let $X_k$ be a member, a solution of (3.4), and $t_k$ the unit vector with $DF(X_k)\thinspace t_k = 0$, the direction of the family. The next member is predicted at $X_k + \Delta s\thinspace t_k$ and corrected with

```math
\begin{pmatrix} F(X) \\ (X - X_k) \cdot t_k - \Delta s \end{pmatrix} = 0 .
\qquad\text{(3.7)}
```

**Theorem 3.5.** *If $`DF`$ has full rank at $`X_k`$, the matrix of (3.7) is regular there, whatever the shape of the family.*

*Proof.* The matrix consists of $DF$ and the row $t_k^{\mathsf T}$. If it maps $w$ to zero, then $DF\thinspace w = 0$, so $w = c\thinspace t_k$, and $0 = t_k \cdot w = c$. ∎

This is the advantage over raising one coordinate or $C$ step by step. Where the family turns back in that quantity, the matrix of the simple method is singular, while (3.7) passes through. The step $\Delta s$ grows by half after at most two iterations, shrinks to 60 % after more than five, and is halved when the correction fails.

| Name | Meaning |
| --- | --- |
| `cr3bp.continue_family(m, seed, n=60, ds=1e-3, ds_max=0.02, direction=None)` | the family through a corrected orbit; `direction` in the order $(x_0, z_0, \dot y_0, \tau)$ chooses the side; `enforce_clearance=True` stops at the surface of a body |
| `family.at_jacobi(C)` | the member at a Jacobi constant, corrected again |
| `family.jacobi`, `family.period`, `family.stability`, `family.indices()` | arrays along the family |
| `family.bifurcations` | where a stability index passes $+1$ or $-1$, section 3.4 |
| `solvers.continuation(fun, X0, …)` | the method for any $F(X) = 0$ with one more unknown than equations |
| `cr3bp_advanced.pseudo_arclength_continuation_demo` | the predictions and corrections, for study |

## 3.4 Stability

The matrix $M = \Phi(T, 0)$ of a periodic orbit is called the monodromy matrix. A small error $\delta$ becomes $M^k \delta$ after $k$ revolutions, so the eigenvalues of $M$ decide whether it grows.

**Theorem 3.6.** *(a) With $`\lambda`$, also $`1/\lambda`$ is an eigenvalue of $`M`$. (b) The eigenvalue 1 occurs at least twice. The vector $`f(x_0)`$ belongs to it, and $`\nabla C(x_0)^{\mathsf T} M = \nabla C(x_0)^{\mathsf T}`$.*

*Proof.* (a) By Theorem 2.3, $M^{-1} = \Lambda^{-1} M^{\mathsf T} \Lambda$. So $M^{-1}$ has the same eigenvalues as $M^{\mathsf T}$, and these are the ones of $M$. (b) Theorem 2.2 for one period gives $M f(x_0) = f(x_0)$. Differentiating $C(\varphi_T(x)) = C(x)$ at $x_0$ gives the second statement. The multiplicity is even: the characteristic polynomials of $M$ and $M^{-1}$ agree, so eigenvalues other than $\pm 1$ come in pairs with the product 1. As $\det M = 1$, the eigenvalue $-1$ has even multiplicity, and what is left of the six belongs to 1. ∎

The six eigenvalues are therefore $1, 1, \lambda_1, 1/\lambda_1, \lambda_2, 1/\lambda_2$. Each pair is described by its **stability index**

```math
\nu_i = \tfrac12 \left( \lambda_i + \frac{1}{\lambda_i} \right).
\qquad\text{(3.8)}
```

If $\nu_i$ is real and $\lvert\nu_i\rvert < 1$, then $\lambda_i = e^{\pm i\alpha}$ with $\cos\alpha = \nu_i$, and an error only turns by the angle $\alpha$ per revolution. If $\lvert\nu_i\rvert > 1$ the pair is real, and an error grows by the factor $\lvert\lambda_i\rvert = \lvert\nu_i\rvert + \sqrt{\nu_i^2 - 1}$ per revolution. The orbit is linearly stable if both indices lie strictly between $-1$ and 1 and are different. If they are equal, the multipliers are double, and further terms decide. If the indices are not real, the four eigenvalues form a set $\lambda, \bar\lambda, 1/\lambda, 1/\bar\lambda$ and the orbit is unstable.

`o.stability_indices()` returns both indices, the one with the larger absolute value first. `o.stability` is the single number of the JPL catalogue, $\frac12(\lvert\lambda_{\max}\rvert + 1/\lvert\lambda_{\max}\rvert)$, which is 1 for stable orbits.

**Planar orbits.** For an orbit in the plane $z = 0$ the equations for $(z, \dot z)$ separate, and $M$ consists of a $4 \times 4$ block $M_4$ and a $2 \times 2$ block $M_2$. The pair $(1, 1)$ is in $M_4$. Since the trace is the sum of the eigenvalues,

```math
\nu = \tfrac12 \left( \mathrm{tr}\, M_4 - 2 \right), \qquad \nu_z = \tfrac12\, \mathrm{tr}\, M_2 .
\qquad\text{(3.9)}
```

**From half a revolution.** For a symmetric orbit the second half is the mirror image of the first, and

```math
M = G\, \Phi(\tau, 0)^{-1}\, G\, \Phi(\tau, 0), \qquad \tau = T/2 .
\qquad\text{(3.10)}
```

*Proof.* Theorem 3.1 says that the flow satisfies $\varphi_\tau = G \circ \varphi_{-\tau} \circ G$. Differentiate this at $x(\tau) = Gx(\tau)$. The derivative of $\varphi_{-\tau}$ there is the inverse of $\Phi(\tau, 0)$, so the matrix of the second half is $G\thinspace \Phi(\tau, 0)^{-1} G$. ∎ The inverse is taken from Theorem 2.3. This keeps several more digits for strongly unstable orbits, and `discovery` uses it.

**Bifurcations.** A new family of orbits with $q$ times the period can branch off only where $M^q$ has the eigenvalue 1 more than twice, that is where

```math
\nu_i = \cos\frac{2\pi p}{q}, \qquad p, q \text{ integers.}
\qquad\text{(3.11)}
```

Otherwise Theorem 3.4, applied to the orbit flown $q$ times, leaves only the family itself. The case $\nu_i = 1$ gives branches with the same period. The halo orbits leave the planar Lyapunov orbits in this way. The case $\nu_i = -1$ doubles the period. `continue_family` marks the places where an index passes $+1$ or $-1$ and refines them.

```python
import numpy as np
from halo import cr3bp
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
planar = cr3bp.lyapunov_family(m, "L1", n=40)
for i, kind, which, orbit in planar.bifurcations[:2]:
    print(kind, "at C =", round(orbit.jacobi, 6), "period [d]", round(orbit.period * m.tstar / 86400, 3))
o = planar[20]
M = o.monodromy
print("eigenvalues", np.sort(abs(np.linalg.eigvals(M))).round(6))
print("indices", o.stability_indices(), " from the traces", 0.5 * (np.trace(M[np.ix_([0, 1, 3, 4], [0, 1, 3, 4])]) - 2), 0.5 * np.trace(M[np.ix_([2, 5], [2, 5])]))
```

## 3.5 The families of the library

Each family needs a first member.

- **Lyapunov orbits** start from the ellipse (1.23), at the point $x_L - A_x$ with the speed $\kappa\omega A_x$ and half the period $\pi/\omega$.
- **Vertical orbits** start from the oscillation perpendicular to the plane, with the frequency $\sqrt{c}$ of Theorem 1.4.
- **Distant retrograde orbits** start from a circle about the smaller body, on the side towards the larger one, $x_0 = 1 - \mu - d$. At the distance $d$ the circular speed is $\sqrt{\mu/d}$. Seen from the turning axes a retrograde body moves faster by $d$, and its angular velocity is $\sqrt{\mu/d^3} + 1$. So

```math
\dot y_0 = \sqrt{\frac{\mu}{d}} + d, \qquad T = \frac{2\pi}{1 + \sqrt{\mu/d^3}} .
\qquad\text{(3.12)}
```

- **Halo orbits** start at the first bifurcation of the Lyapunov family where the vertical index is 1, with a small $z_0$ added.

| Name | Meaning |
| --- | --- |
| `cr3bp.lyapunov_family(m, "L1", n=60)` | planar orbits about L1, L2 or L3 |
| `cr3bp.halo_family(m, "L2", branch="S", n=60)` | halo orbits whose largest height is north (`"N"`) or south (`"S"`) of the plane |
| `cr3bp.vertical_seed(m, "L1")`, `cr3bp.dro_seed(m, d_km=None)` | first members, for `continue_family` |
| `cr3bp.from_catalogue(m, sys, family, libr, branch)` | families of the JPL Three-Body Periodic Orbit Catalog, <https://ssd.jpl.nasa.gov/tools/periodic_orbits.html> |
| `cislunar.get_catalog_orbit(name)` | well-known Earth–Moon orbits by name, such as `"NRHO L2 S 9:2"` |
| `special_orbits.names()`, `special_orbits.orbit(name)` | less common families, stored with their starting states |
| `workflows.family(system, point, kind, n)` | any of these in one call |

```python
from halo import cr3bp
from halo.cislunar import get_catalog_orbit
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
dro = cr3bp.dro_seed(m, d_km=70000)
nrho = get_catalog_orbit("NRHO L2 S 9:2")
for name, o in (("distant retrograde orbit", dro), ("near-rectilinear halo orbit", nrho)):
    print(f"{name:28s} period {o.period * m.tstar / 86400:6.3f} d, lowest pass over the Moon {o.min_altitudes_km()[1]:8.0f} km, stability {o.stability:.3f}")
```

## 3.6 Searching without a guess

`discovery` finds symmetric planar orbits in any system without a first guess. At a given $C$ an orbit that starts at a right angle on the $x$ axis is fixed by $x_0$ alone, since

```math
\dot y_0 = \pm\sqrt{2\Omega(x_0, 0, 0) - C} .
\qquad\text{(3.13)}
```

Many values of $x_0$ are flown together. Where $\dot x$ at the $k$-th crossing of the axis changes its sign between neighbours there is an orbit that crosses at a right angle, and by Theorem 3.2 it is periodic. It is located by bisection and finished with Newton's method for $(x_0, \tau)$. At constant $C$ the start speed depends on $x_0$ by $d\dot y_0/dx_0 = \Omega_x/\dot y_0$, from (3.13), so the matrix is

```math
\begin{pmatrix}
\Phi_{21} + \Phi_{25}\, \Omega_x/\dot y_0 & \dot y \\
\Phi_{41} + \Phi_{45}\, \Omega_x/\dot y_0 & \ddot x
\end{pmatrix}.
\qquad\text{(3.14)}
```

Two special searches start from an idea of the shape.

- **Resonant orbits** make $p$ revolutions about the larger body while the smaller one makes $q$. By Kepler's third law the ellipse has the semi-major axis $a = (q/p)^{2/3}$ up to terms of the size of $\mu$, and its Jacobi constant is close to (1.17). `find_resonant(m, p, q)` scans near the closest and the farthest points of these ellipses.
- **Cyclers** pass around both bodies through the neck at L1. A $(k_1, k_2)$ cycler crosses the axis $k_1$ times beyond the larger body and $k_2$ times beyond the smaller one per period, in the direction of prograde motion. The definition is that of S. D. Ross and M. Roberts-Tsoukkas, *Stable low-energy prograde Earth–Moon cycler orbits*, AAS 25-621 (2025). `find_cyclers(m, klass=(k1, k2))` starts on the axis around the larger body and looks for right-angled crossings between L1 and L2.

| Name | Meaning |
| --- | --- |
| `discovery.discover(m, C=None, region="all")` | every symmetric orbit found along the axis at one or several $C$ |
| `discovery.find_cyclers(m, C=None, klass=None)` | cyclers of a class |
| `discovery.find_resonant(m, p, q)` | resonant orbits |
| `discovery.follow(orbit, n=120)` | the family of an orbit in both directions, with the places where its stability changes |
| `discovery.vertical_branches(family)` | the three-dimensional families that leave it where $\nu_z = 1$ |

The result is a list of `SymOrbit` with the start, the period, the Jacobi constant, `nu` and `nu_z` of (3.9), the closest distances to both bodies and the winding numbers. Its method `orbit()` converts one to a `PeriodicOrbit`.

```python
from halo import discovery
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
found = discovery.find_resonant(m, 3, 1, n_e=4, n=120, progress=lambda *_: None)
for o in found[:4]:
    print(f"{o.kind:34s} C = {o.C:.5f}  period {o.period_days:7.3f} d  nu = {o.nu:9.3f}  nu_z = {o.nu_z:6.3f}")
```

## 3.7 Poincaré maps and resonant orbits

At a fixed Jacobi constant the planar problem has three dimensions. A section reduces them to two, and every orbit becomes a sequence of points in a plane. `poincare.compute(m, C, kind)` draws the picture for many orbits:

| `kind` | Section | Coordinates |
| --- | --- | --- |
| `"periapsis"` | closest points to the larger body | direction of the closest point from the smaller body [°], semi-major axis $a$ of the ellipse about the larger body |
| `"up"`, `"down"` | crossings of $y = 0$ with $\dot y > 0$ or $\dot y < 0$ | $x$ and $\dot x$ |

The semi-major axis is that of the Kepler ellipse with the momentary position $(X, Y) = (x + \mu, y)$ and velocity $(\dot x - Y, \dot y + X)$ relative to the larger body,

```math
\frac1a = \frac{2}{\lvert (X, Y) \rvert} - \frac{(\dot x - Y)^2 + (\dot y + X)^2}{1 - \mu} .
\qquad\text{(3.15)}
```

**Theorem 3.7.** *The return map of the section $`y = 0`$, $`\dot y > 0`$ at fixed $`C`$ preserves the area $`dx\thinspace d\dot x`$.*

*Proof.* Theorem 2.3 states that the flow preserves the form $\omega = dx \wedge dp_x + dy \wedge dp_y$ with $p_x = \dot x - y$ and $p_y = \dot y + x$. On the surface of constant $C$ the form vanishes if one of its two arguments is the direction of the motion, so sliding points along their orbits until they meet the section again does not change it. The return map therefore preserves the restriction of $\omega$ to the section. There $y = 0$, so $dy = 0$ and $p_x = \dot x$, and $\omega = dx \wedge d\dot x$. ∎

The map is also continuous and has an inverse. A closed curve on the section that is mapped to itself can therefore not be crossed by other orbits: points inside it stay inside. Such curves belong to ordered motion. A periodic orbit is a finite number of points, and chaotic orbits fill areas. With `growth=True`, `poincare.follow` also estimates how the matrix $\Phi$ grows. On an ordered orbit neighbouring points drift apart in proportion to the time, on a chaotic one exponentially, and `Map.regular` uses this difference.

**Resonant orbits on the map.** A $p{:}q$ orbit gives $p$ points near the semi-major axis

```math
a_{p:q} = \left[ (1 - \mu) \frac{q^2}{p^2} \right]^{1/3},
\qquad\text{(3.16)}
```

from Kepler's third law with $p$ periods $2\pi\sqrt{a^3/(1 - \mu)}$ in the time $2\pi q$. `poincare.resonant_orbits(m, C, p, q)` finds the symmetric ones at one $C$: usually one stable orbit in the middle of the islands and one unstable orbit between them. The invariant curves of the unstable one, `poincare.manifold(orbit, kind)`, start along the eigenvector of the linearised return map, and `poincare.mirror` gives the stable curves by symmetry.

```python
from halo import poincare
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
print("semi-major axis of the 3:1 resonance", poincare.resonant_axis(m, 3, 1))
for r in poincare.resonant_orbits(m, 3.15, 3, 1):
    u, v = poincare.section_points(r.orbit, "periapsis")[0]
    print("stable  " if r.stable else "unstable", f"nu = {r.nu:8.4f}  first point: {u:7.2f}°, a = {v:.5f}")
```

## 3.8 Multiple shooting

An unstable or long path cannot be corrected from its first state alone, because the end depends on it too strongly. `shooting.MultipleShooting` cuts it into $N$ arcs. The unknowns are the start $x_i$, the duration $T_i$ and, in models that depend on time, the epoch $t_i$ of every arc:

```math
X = \left( x_1, \dots, x_N,\; T_1, \dots, T_N,\; t_1, \dots, t_N \right).
\qquad\text{(3.17)}
```

The conditions join the arcs,

```math
\varphi(t_i + T_i;\, t_i, x_i) - x_{i+1} = 0, \qquad t_i + T_i - t_{i+1} = 0, \qquad i = 1, \dots, N - 1 .
\qquad\text{(3.18)}
```

At nodes named in `dv_nodes` only the position has to agree, and the jump of the velocity is a burn. Further conditions fix the first or the last state or position, the first or the last epoch, or close the path.

**Derivatives.** Let $x_f$ be the end of the arc $i$ and $\Phi_i$ its matrix. Then

```math
\frac{\partial x_f}{\partial x_i} = \Phi_i, \qquad
\frac{\partial x_f}{\partial T_i} = f(t_f, x_f), \qquad
\frac{\partial x_f}{\partial t_i} = f(t_f, x_f) - \Phi_i\, f(t_i, x_i) .
\qquad\text{(3.19)}
```

*Proof of the last one.* Shifting the epoch at constant duration moves the end time, which contributes $f(t_f, x_f)$, and the start time. Starting later by $dt$ from the same $x_i$ is the same as having started at $t_i$ from $x_i - f(t_i, x_i)\thinspace dt$, which contributes $-\Phi_i f(t_i, x_i)$. ∎ In a model without explicit time the sum is zero, by Theorem 2.2, as it must be.

The matrix has a block for each arc and is stored as a sparse one.

- `solve("feasibility")` applies Newton's method with the shortest step (3.3). It changes the guess as little as possible and is the usual way to repair a path in a better model.
- `solve("min-dv")` then minimises the sum of the burns, or of their squares, with (3.18) as constraints. Possible methods are SLSQP, the trust-region method of SciPy and `solvers.reduced_newton`, which works in the few directions that the constraints leave free.

```python
import numpy as np
from halo.models import CR3BP
from halo.shooting import MultipleShooting, patch_points

m = CR3BP.system("earth-moon")
x, t, T = patch_points(m, [1.12, 0.0, 0.02, 0.0, 0.18, 0.0], 0.0, 3.0, 5)
rng = np.random.default_rng(1)
s = MultipleShooting(m, x + rng.normal(0, 1e-3, x.shape), t, T)
r = s.solve("feasibility")
print("largest gap before and after", r.residuals[0], r.residuals[-1], "in", r.iterations, "steps")
```

## 3.9 From the circular problem to the ephemeris model

`shooting.transition(m, x0, period, revs, et0)` carries a periodic orbit into the model of section 1.11. The orbit is repeated `revs` times and cut into arcs. Each node is placed in space with the real positions of the two bodies at its date: lengths are multiplied by their momentary distance, times by the inverse of their momentary angular velocity, and the axes follow the bodies, see [section 10.2](10-frames-and-time.md#102-the-frame-of-two-real-bodies). The arcs no longer meet, because the Moon's distance varies by some 40,000 km. Multiple shooting with free states, durations and epochs closes the gaps. The result is continuous in position and velocity, and close to the original, but no longer periodic.

If the correction fails in one stage, `homotopy=[0, 0.25, 0.5, 1]` raises the masses of the perturbing bodies step by step. `shooting.transition_path` treats a path made of several arcs in the same way, `shooting.epoch_scan` tries several dates, and `workflows.ephemeris_orbit` is the complete task as the application runs it.

```python
from halo import workflows
from halo.cislunar import get_catalog_orbit

r = workflows.ephemeris_orbit(get_catalog_orbit("NRHO L2 S 9:2"), "earth-moon", revs=3, progress=lambda *_: None)
print("converged:", r["ok"], "in", r["iterations"], "iterations; largest gap before", r["initial_gap"], "and after", r["residuals"][-1])
```

## 3.10 Staying on an orbit

On an unstable orbit navigation errors grow by $\lvert\lambda_1\rvert$ per revolution and have to be corrected. `station_keeping.simulate(orbit, …)` flies many trials with random errors and adds up the burns.

**The rule for a burn.** A symmetric orbit crosses the plane $y = 0$ with $\dot x = 0$. The burn is the smallest one that restores $\dot x = 0$ at a chosen crossing some revolutions ahead. Let $\Phi$ be the matrix from the burn to the crossing. A change $\Delta v$ of the velocity shifts the crossing in time by

```math
\delta t = -\frac{\Phi_{2v} \cdot \Delta v}{\dot y},
\qquad\text{(3.20)}
```

because $y$ has to be zero again, where $\Phi_{2v}$ is the second row of $\Phi$ in the columns of the velocity. The change of $\dot x$ at the crossing is then

```math
\delta\dot x = a \cdot \Delta v, \qquad a = \Phi_{4v} - \frac{\ddot x}{\dot y}\, \Phi_{2v} .
\qquad\text{(3.21)}
```

Of all $\Delta v$ with $a \cdot \Delta v = -\dot x$ the smallest is, by Theorem 3.3 with a single row,

```math
\Delta v = -\frac{\dot x}{a \cdot a}\, a .
\qquad\text{(3.22)}
```

This step is repeated until $\dot x$ is below 0.001 m/s. The equations correspond to (6.1) to (6.5) of J. S. Parker and R. L. Anderson, *Low-Energy Lunar Trajectory Design* (JPL, 2013); the strategy and its application to near-rectilinear orbits are studied in chapter 5 of V. Muralidharan, *Stretching Directions in Cislunar Space* (PhD thesis, Purdue University, 2021).

**The simulation.** Every trial starts with an error. At each burn the position and the velocity are known only with the navigation error, the burn is computed from this estimate, made with an execution error, and left out if it is smaller than the smallest possible one. The result holds the mean cost in m/s per year with its 95 % interval, both for the trials that stayed near the orbit, the cost of every trial, and the number of trials that stayed near the orbit.

| Argument | Meaning |
| --- | --- |
| `look_ahead` | revolutions from the burn to the crossing that is aimed at, in steps of one half |
| `burns_per_rev` | burns per revolution, evenly spaced |
| `position_km`, `velocity_cms` | standard deviation of the navigation error in each component |
| `burn_percent`, `burn_cms`, `smallest_cms` | error of a burn in proportion to its size and in absolute terms, and the smallest burn made |
| `trials`, `days`, `seed` | number and length of the flights, and the start of the random numbers |

`station_keeping.compare(orbit, looks)` repeats the simulation for several look-ahead times.

```python
from halo import station_keeping
from halo.cislunar import get_catalog_orbit

r = station_keeping.simulate(get_catalog_orbit("NRHO L2 S 9:2"), look_ahead=6.5, position_km=1.0, velocity_cms=1.0, days=90, trials=10)
print(f"mean cost {r['mean']:.2f} ± {r['error']:.2f} m/s per year, {r['kept']} of {r['trials']} trials stayed")
```

## 3.11 A given trajectory in another model

A trajectory that was computed in one model does not solve the equations of another one. [`model_change`](../../src/halo/model_change.py) finds the trajectory of the new model that lies nearest to it. The application uses it on the page for trajectories from a file.

**The unknowns.** The trajectory is cut into $K$ arcs. The unknowns are the states $Z_0, \dots, Z_K$ at the starts of the arcs and at the end, and the times $t_0, \dots, t_K$. The first and the last time stay fixed. The gaps are

```math
F_k = \varphi(t_{k+1};\, t_k, Z_k) - Z_{k+1}, \qquad k = 0, \dots, K - 1 .
\qquad\text{(3.23)}
```

An arc ends where the largest singular value of its matrix $\Phi$ would pass a limit, 30 by default. A small error at the start then stays small at the end, so the arcs are short where the motion is sensitive.

At a burn only the positions have to meet, so the three rows for the velocity are left out, and the time of the burn stays. The size of the burn is a result.

By (3.19), with $\delta t_{k+1}$ at a constant start, the derivative $D$ of all the gaps has in the rows of the arc $k$ the blocks

```math
\frac{\partial F_k}{\partial(Z_k, Z_{k+1}, t_k, t_{k+1})} = \left[\, \Phi_k,\ -I,\ -\Phi_k f(t_k, Z_k),\ f(t_{k+1}, x_f) \,\right] ,
\qquad\text{(3.24)}
```

where $x_f$ is the end of the arc.

**The nearest solution.** Let $Y$ collect the free unknowns and $Y^{(0)}$ their values on the given trajectory, all in the units of the model. The aim is the smallest $\lvert Y - Y^{(0)} \rvert$ under $F(Y) = 0$.

**Theorem 3.8.** *Let $`D`$ have full row rank. Among all steps with $`F + D\thinspace \delta Y = 0`$ the one that brings $`Y`$ nearest to $`Y^{(0)}`$ is*

```math
\delta Y = (Y^{(0)} - Y) - D^{\mathsf T}(DD^{\mathsf T})^{-1} \left[ F + D\,(Y^{(0)} - Y) \right] .
\qquad\text{(3.25)}
```

*If the iteration comes to rest, $`\delta Y = 0`$, then $`F(Y) = 0`$, and $`Y`$ satisfies the first-order condition for the smallest distance.*

*Proof.* Put $\delta Y = (Y^{(0)} - Y) + u$. The distance after the step is $\lvert u \rvert$, and the condition becomes $Du = -[F + D(Y^{(0)} - Y)]$. By Theorem 3.3 the shortest $u$ is $-D^{\mathsf T}(DD^{\mathsf T})^{-1}[F + D(Y^{(0)} - Y)]$. If $\delta Y = 0$, the condition $F + D\thinspace \delta Y = 0$ gives $F = 0$, and (3.25) says that $Y - Y^{(0)}$ is a combination of the rows of $D$. This is Lagrange's condition for a smallest distance under $F = 0$. ∎

Halo first closes the gaps with the shortest Newton steps (3.3), halved while the gaps do not decrease. Then it applies (3.25), each time followed by Newton steps, until the distance no longer falls. The result is a local minimum.

**The models.** `refine(own, key)` accepts the following keys. Except for the last one the states are in the rotating frame of the two real bodies ([section 10.2](10-frames-and-time.md#102-the-frame-of-two-real-bodies)), and the time is the angle (10.8), so every state of the result has a date.

| Key | Model |
| --- | --- |
| `circular` | circular three-body problem, [section 1.4](01-models.md#14-the-circular-restricted-three-body-problem) |
| `hill` | Hill's problem, [section 1.15](01-models.md#115-hills-problem); only near the smaller body |
| `elliptic` | elliptic problem with the eccentricity and the anomaly of the date, [section 1.8](01-models.md#18-the-elliptic-problem) |
| `bicircular` | bicircular problem with a further body, [section 1.9](01-models.md#19-the-bicircular-problem); for the Sun and the Earth the Moon is the further body |
| `inclined` | four bodies on elliptic and inclined orbits, [section 1.16](01-models.md#116-four-bodies-with-elliptic-and-inclined-orbits) |
| `ephemeris` | Sun, Moon and planets from DE440, [section 1.11](01-models.md#111-the-ephemeris-model) |

`choices(own)` lists for each key the reason if the model does not suit a trajectory. The result of `refine` holds the states (`x`), the distance from the original (`km`), the largest gap before and after (`before_km`, `gap_km`) and the burns; `trajectory()` returns it in a form that can be written, shown in another frame, or refined again.

```python
import numpy as np
from halo import model_change, own_trajectory, spice
from halo.models import CR3BP
from halo.propagate import propagate
from halo.synodic import FRAMES, Turned, convert_many

# two weeks near the Moon in the circular problem, given dates and turned into km and km/s about the Earth
m = CR3BP.system("earth-moon")
et = spice.utc2et("2028-03-01") + np.linspace(0.0, 14 * 86400.0, 400)
tau = Turned("EM", et[0], et[-1]).angle(et)
s = propagate(m, [1.12, 0.0, 0.02, 0.0, 0.18, 0.0], 0.0, float(tau[-1]), t_eval=tau)
frame = FRAMES["J2000/EARTH"]
own = own_trajectory.Own(et=et, x=convert_many(s.x, et, "EM", frame), frame=frame, name="example")

for key in ("circular", "elliptic", "inclined", "ephemeris"):
    r = model_change.refine(own, key, burns=[], follows="circular")
    print(f"{key:10s} gaps {r.before_km:9.3f} km -> {r.gap_km:.1e} km; at most {r.km.max():8.1f} km from the original")
```
