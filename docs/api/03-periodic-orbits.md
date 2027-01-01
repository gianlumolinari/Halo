# 3. Periodic orbits

Periodic orbits are, after the equilibrium points, the simplest solutions of the circular restricted three-body problem (CR3BP). Their stability determines the motion in their vicinity, and they are the starting point of the two following chapters, on [invariant manifolds](04-manifolds.md) and on [tori](05-tori.md). This chapter describes the computation of periodic orbits and the analysis of their stability. It treats the symmetries of the equations of motion, differential correction, the numerical continuation of families, searches without an initial approximation, Poincaré maps and multiple shooting. The last three sections concern the transition of an orbit to an ephemeris model, station keeping with impulsive manoeuvres, and the refinement of a given trajectory in another model. The modules are [`cr3bp`](../../src/halo/cr3bp.py), [`solvers`](../../src/halo/solvers.py), [`cr3bp_advanced`](../../src/halo/cr3bp_advanced.py), [`discovery`](../../src/halo/discovery.py), [`poincare`](../../src/halo/poincare.py), [`shooting`](../../src/halo/shooting.py) and [`station_keeping`](../../src/halo/station_keeping.py).

The notation is that of [chapter 2](02-propagation.md). The function $f$ is the right side of the equations of motion, written as a first-order system for the state $(x, y, z, \dot x, \dot y, \dot z)$. The flow over the time $t$ is denoted by $\varphi_t$, the state transition matrix by $\Phi$, and its elements by $\Phi_{ij}$. All quantities are in the nondimensional units of [section 1.4](01-models.md#14-the-circular-restricted-three-body-problem) unless another unit is given. Numbers in square brackets refer to the sources at the end.

**Contents**

- [3.1 Symmetry](#31-symmetry)
- [3.2 Differential correction](#32-differential-correction)
- [3.3 Families and continuation](#33-families-and-continuation)
- [3.4 Stability](#34-stability)
- [3.5 Families of periodic orbits in the library](#35-families-of-periodic-orbits-in-the-library)
- [3.6 Search without an initial guess](#36-search-without-an-initial-guess)
- [3.7 Poincaré maps and resonant orbits](#37-poincaré-maps-and-resonant-orbits)
- [3.8 Multiple shooting](#38-multiple-shooting)
- [3.9 Transition from the CR3BP to the ephemeris model](#39-transition-from-the-cr3bp-to-the-ephemeris-model)
- [3.10 Station-keeping](#310-station-keeping)
- [3.11 Refinement of a given trajectory in another model](#311-refinement-of-a-given-trajectory-in-another-model)
- [Sources](#sources)

## 3.1 Symmetry

The symmetries of the equations of motion (1.11) reduce the computation of many periodic orbits to half a period. The function $\Omega$ of (1.10) depends on $y$ and $z$ only through their squares, and three transformations of the state follow from this property. They are represented by the diagonal matrices

```math
\begin{aligned}
G_{xz} &= \mathrm{diag}(1, -1, 1, -1, 1, -1), \\
G_x &= \mathrm{diag}(1, -1, -1, -1, 1, 1), \\
Z &= \mathrm{diag}(1, 1, -1, 1, 1, -1).
\end{aligned}
\qquad\text{(3.1)}
```

The matrix $G_{xz}$ describes the reflection in the plane $y = 0$, and $G_x$ describes the rotation by $\pi$ about the $x$ axis. Both are combined with a reversal of time, which changes the sign of the velocity. The matrix $Z$ describes the reflection in the plane $z = 0$ without a reversal of time.

**Theorem 3.1.** *Let $`x(t)`$ be a solution of (1.11). Then $`G_{xz}\thinspace x(-t)`$, $`G_x\thinspace x(-t)`$ and $`Z\thinspace x(t)`$ are also solutions.* See [1], section 1.1.2, p. 9, and [2], section 2.5.1.5, p. 39.

*Proof.* The reversal of time changes the sign of the velocity and leaves the acceleration unchanged. For $G_{xz}$ the transformed position is $(x, -y, z)$ at the time $-t$, with the velocity $(-\dot x, \dot y, -\dot z)$ and the acceleration $(\ddot x, -\ddot y, \ddot z)$. When these quantities are inserted into (1.11), both sides of the first and the third equation are unchanged and both sides of the second equation change sign, because $\Omega_x$ and $\Omega_z$ are even in $y$ and $\Omega_y$ is odd. The statement for $G_x$ is verified in the same way, and the statement for $Z$ follows from $Z = G_x G_{xz}$. ∎

**Theorem 3.2.** *Let $`G`$ be one of the matrices $`G_{xz}`$ and $`G_x`$, and let a solution of (1.11) satisfy $`x(0) = G x(0)`$ and $`x(\tau) = G x(\tau)`$ with $`\tau > 0`$. Then the solution is periodic with the period $`2\tau`$.* See [3], pp. 57–58, where the statement is called the mirror theorem, and [4], section 4.2, for the planar problem.

*Proof.* By Theorem 3.1 both $x(t)$ and $Gx(-t)$ are solutions. They agree at $t = 0$ and are therefore identical, so that $x(-t) = Gx(t)$ for all $t$. At $t = \tau$ this gives $x(-\tau) = Gx(\tau) = x(\tau)$. The states at two times that differ by $2\tau$ are equal, and since (1.11) does not depend on time the solution is periodic. ∎

The condition $x = G_{xz}\thinspace x$ is equivalent to $y = \dot x = \dot z = 0$, a perpendicular crossing of the plane $y = 0$. The condition $x = G_x\thinspace x$ is equivalent to $y = z = \dot x = 0$, a perpendicular crossing of the $x$ axis. Halo orbits have the first symmetry, axial orbits the second, and vertical orbits both ([5], section 3.3, pp. 48 and 51). Planar Lyapunov orbits and distant retrograde orbits are symmetric about the $x$ axis ([6], p. 68). For planar orbits the two conditions coincide, and the library assigns these orbits to $G_{xz}$. The butterfly orbits listed in [5], p. 74, have initial states with $y = \dot x = \dot z = 0$, which satisfy the first condition.

A symmetric orbit is determined by half a revolution, which halves the interval of integration. The use of $\Phi$ over half a period also reduces the errors of the numerical integration in the stability analysis ([7], p. 10).

## 3.2 Differential correction

A trajectory that starts from an approximation of a periodic orbit does not close after one revolution. Differential correction uses the state transition matrix of [section 2.2](02-propagation.md#22-the-state-transition-matrix) to determine the changes of the initial state and of the period that remove the remaining discontinuity. The iteration is the same for all corrections in the library; the systems of equations differ for symmetric and for general periodic orbits.

**Newton's method.** Every correction is formulated as a system $F(X) = 0$ for a vector $X$ of unknowns and solved by `solvers.newton(fun, X0)`, where `fun` returns $F$ and the Jacobian matrix $DF$ of its partial derivatives. Linearisation about the current value of $X$ gives the correction $\delta$ as a solution of ([8], equation 3.6, p. 32)

```math
DF\, \delta = -F .
\qquad\text{(3.2)}
```

If the number of equations is equal to the number of unknowns and $DF$ is regular, the correction is unique. If there are fewer equations than unknowns, the solution of smallest Euclidean norm is used.

**Theorem 3.3.** *If $`DF`$ has full row rank, the solution of (3.2) with the smallest Euclidean norm is*

```math
\delta = -DF^{\mathsf T} \left( DF\, DF^{\mathsf T} \right)^{-1} F .
\qquad\text{(3.3)}
```

See [8], equation 3.12, p. 33, and [1], equation 2.14, p. 94, with the identity as weight matrix.

*Proof.* Multiplication by $DF$ shows that (3.3) is a solution of (3.2). Any other solution has the form $\delta + w$ with $DF\thinspace w = 0$. Since $\delta$ is a linear combination of the rows of $DF$, it is orthogonal to $w$, and therefore $\lvert \delta + w \rvert^2 = \lvert\delta\rvert^2 + \lvert w \rvert^2 \ge \lvert\delta\rvert^2$. ∎

If there are more equations than unknowns, the least-squares solution of (3.2) is used. For dense matrices the least-squares solution also replaces the direct one when the matrix of (3.2) or (3.3) is singular. A correction that does not reduce $\lvert F \rvert$ is halved repeatedly, and it is accepted without this condition as soon as it is shorter than 1/64 of the full correction. Near a solution with a regular matrix the convergence is quadratic ([8], p. 32): the error after an iteration is proportional to the square of the previous error, because the terms neglected in (3.2) are of second order.

**Symmetric orbits.** By Theorem 3.2 a periodic orbit with the symmetry $G_{xz}$ is determined by $X = (x_0, z_0, \dot y_0, \tau)$, which contains the initial state $(x_0, 0, z_0, 0, \dot y_0, 0)$ and half the period $\tau$. The conditions for a perpendicular crossing at the time $\tau$ and their partial derivatives are ([2], equations 2.38 to 2.44, pp. 68–70)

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

where $\Phi = \Phi(\tau, 0)$. The last column contains the derivatives with respect to $\tau$ and is evaluated at the time $\tau$. The system has three equations for four unknowns, in agreement with the existence of families with one parameter ([section 3.3](#33-families-and-continuation)). A fourth equation selects one member of the family. It prescribes either the value of one of the unknowns or the Jacobi constant $C$, whose gradient with respect to the state follows from the definition (1.14),

```math
\nabla C = \left( 2\Omega_x,\; 2\Omega_y,\; 2\Omega_z,\; -2\dot x,\; -2\dot y,\; -2\dot z \right).
\qquad\text{(3.5)}
```

For the symmetry $G_x$ the unknowns are $(x_0, \dot y_0, \dot z_0, \tau)$ and the conditions at the time $\tau$ are $y = z = \dot x = 0$. Halo orbits were computed for many values of the mass ratio in [9]. According to the abstract of that numerical study, the families appear to exist for all mass ratios between 0 and 1.

**Orbits without symmetry** are corrected over the full period. The function `correct_periodic` solves $\varphi_T(x_0) - x_0 = 0$ together with $y_0 = 0$ and does not prescribe the member of the family. The function `correct_at_jacobi` prescribes the Jacobi constant $C_{\mathrm{ref}}$ and restricts the initial state to the hyperplane through the initial approximation $\hat x$ that is perpendicular to the direction of motion $f(\hat x)$. With (3.5) and the derivatives of the flow this gives

```math
F = \begin{pmatrix} \varphi_T(x_0) - x_0 \\ f(\hat x) \cdot (x_0 - \hat x) \\ C(x_0) - C_{\mathrm{ref}} \end{pmatrix},
\qquad
DF = \begin{pmatrix} \Phi(T, 0) - I & f(\varphi_T(x_0)) \\ f(\hat x)^{\mathsf T} & 0 \\ \nabla C(x_0)^{\mathsf T} & 0 \end{pmatrix}.
\qquad\text{(3.6)}
```

The system has eight equations for seven unknowns. One equation follows from the others at a solution, because the Jacobi constant is preserved along the trajectory and the periodicity of five components of the state therefore implies that of the sixth ([8], p. 53). The system is solved in the sense of least squares.

| Name | Meaning |
| --- | --- |
| `cr3bp.correct_symmetric(m, x0, half_period, sym="xz", fix="z")` | correction with (3.4); `sym` is `"xz"` or `"x-axis"`, `fix` is one of `"x"`, `"z"`, `"vy"`, `"vz"`, `"tau"`, `"jacobi"` and names the prescribed quantity |
| `cr3bp.correct_periodic(m, x0, period)` | correction of an orbit without symmetry |
| `cr3bp.correct_at_jacobi(m, x0, period, jacobi)` | correction with (3.6) at a prescribed Jacobi constant |
| `cr3bp_advanced.differential_correction_trace(system, family, …)` | the correction with the quantities of every iteration |
| `solvers.newton(fun, X0, tol, maxiter)` | the solver for a general system $F(X) = 0$ |

The three functions of `cr3bp` return a `PeriodicOrbit` with the initial state `x0`, the `period`, the `jacobi` constant, the method `states(n)` for states along the orbit, and the quantities of [section 3.4](#34-stability).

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

Periodic orbits of the CR3BP occur in families that depend on one parameter. Once a single member is known, the others can be computed step by step, with each orbit as the initial approximation of the next. The following theorem gives a sufficient condition for the existence of a family through a given orbit, and the method of continuation follows after it.

**Theorem 3.4.** *Let a periodic orbit of (1.11) have the period $`T`$ and the matrix $`M = \Phi(T, 0)`$. If the eigenvalue 1 of $`M`$ has the algebraic multiplicity two, the orbit belongs to a smooth family of periodic orbits with one parameter, and in a neighbourhood of the orbit the members are parametrised by the Jacobi constant.* This is the cylinder theorem, see [4], theorem 6.4.1, p. 161.

*Proof.* The proof follows [4]. Consider a hyperplane through a point of the orbit that is transversal to the flow, and on it the states with one value of $C$. These states form a surface of dimension four, because $\nabla C$ vanishes only at equilibrium points. The return map of this surface depends smoothly on the state and on $C$. Its derivative at the orbit has the eigenvalues of $M$ without one pair $(1, 1)$ ([4], lemma 6.4.6, p. 160), so that 1 is not among them. By the implicit function theorem there is exactly one fixed point in a neighbourhood of the orbit for every value of $C$ close to that of the orbit. ∎

The family is computed by **pseudo-arclength continuation**, which is implemented in the function `continue_family`. Let $X_k$ be a member of the family, that is a solution of $F(X) = 0$ with $F$ from (3.4), and let $t_k$ be the unit vector with $DF(X_k)\thinspace t_k = 0$, the tangent of the family. The next member is predicted at $X_k + \Delta s\thinspace t_k$ with the step $\Delta s$, and the prediction is corrected with Newton's method for the system ([8], equations 3.66 and 3.67, p. 57)

```math
\begin{pmatrix} F(X) \\ (X - X_k) \cdot t_k - \Delta s \end{pmatrix} = 0 .
\qquad\text{(3.7)}
```

**Theorem 3.5.** *Let $`F`$ consist of $`n`$ equations for $`n + 1`$ unknowns. If $`DF(X_k)`$ has the rank $`n`$, the Jacobian matrix of (3.7) is regular at $`X_k`$.* See [10], section 2.1, p. 1355.

*Proof.* The matrix consists of $DF$ and the additional row $t_k^{\mathsf T}$. Let $w$ be a vector that it maps to zero. Then $DF\thinspace w = 0$ implies $w = c\thinspace t_k$ with a number $c$, and the last row gives $0 = t_k \cdot w = c$, so that $w = 0$. ∎

Continuation in a single coordinate or in $C$ has a singular Jacobian matrix at a member where this quantity has an extremum along the family, because the tangent has no component in its direction there. By Theorem 3.5 the system (3.7) remains regular at such a member. The step $\Delta s$ is multiplied by 1.5 after a correction with at most two iterations and by 0.6 after one with more than five. It is halved when the correction does not converge.

| Name | Meaning |
| --- | --- |
| `cr3bp.continue_family(m, seed, n=60, ds=1e-3, ds_max=0.02, direction=None)` | the family through a corrected orbit; `direction`, in the order $(x_0, z_0, \dot y_0, \tau)$, selects the sense of the continuation; `enforce_clearance=True` ends it at the surface of a primary |
| `family.at_jacobi(C)` | the member with a prescribed Jacobi constant, corrected again |
| `family.jacobi`, `family.period`, `family.stability`, `family.indices()` | arrays of these quantities along the family |
| `family.bifurcations` | the members at which a stability index passes $+1$ or $-1$, [section 3.4](#34-stability) |
| `solvers.continuation(fun, X0, …)` | the method for a general system $F(X) = 0$ with one more unknown than equations |
| `cr3bp_advanced.pseudo_arclength_continuation_demo` | the predictions and corrections of a continuation |

## 3.4 Stability

The linear stability of a periodic orbit is determined by the matrix $M = \Phi(T, 0)$, which is called the monodromy matrix. In the linear approximation a displacement $\delta$ of the initial state becomes $M^k \delta$ after $k$ revolutions. The eigenvalues of $M$, the Floquet multipliers of the orbit, therefore determine whether the displacement grows.

**Theorem 3.6.** *Let $`M`$ be the monodromy matrix of a periodic orbit of (1.11) through the state $`x_0`$. (a) If $`\lambda`$ is an eigenvalue of $`M`$, then $`1/\lambda`$ is also an eigenvalue. (b) The eigenvalue 1 has at least the algebraic multiplicity two. The vector $`f(x_0)`$ is a right eigenvector of the eigenvalue 1, and the gradient of the Jacobi constant is a left eigenvector, $`\nabla C(x_0)^{\mathsf T} M = \nabla C(x_0)^{\mathsf T}`$.* See [11], section 4.3, pp. 106–109, and [4], proposition 2.3.1, lemma 6.4.2 and lemma 6.4.5, pp. 42, 156 and 159.

*Proof.* (a) By Theorem 2.3 the inverse is $M^{-1} = \Lambda^{-1} M^{\mathsf T} \Lambda$. The matrices $M^{-1}$ and $M^{\mathsf T}$ are therefore similar, and $M^{\mathsf T}$ has the eigenvalues of $M$. (b) Theorem 2.2 for one period gives $M f(x_0) = f(x_0)$. Differentiation of $C(\varphi_T(x)) = C(x)$ at $x_0$ gives the statement for $\nabla C$. By (a) the characteristic polynomials of $M$ and $M^{-1}$ are equal, so that the eigenvalues other than $1$ and $-1$ occur in pairs with the product 1. Since $\det M = 1$, the multiplicity of the eigenvalue $-1$ is even. The multiplicity of the eigenvalue 1 is then also even, and since it is not zero it is at least two. ∎

The six eigenvalues are therefore $1, 1, \lambda_1, 1/\lambda_1, \lambda_2, 1/\lambda_2$. Each of the two nontrivial pairs is described by its **stability index** ([1], p. 14; [7], equation 15)

```math
\nu_i = \tfrac12 \left( \lambda_i + \frac{1}{\lambda_i} \right).
\qquad\text{(3.8)}
```

If $\nu_i$ is real and $\lvert\nu_i\rvert < 1$, the multipliers are $\lambda_i = e^{\pm i\alpha}$ with $\cos\alpha = \nu_i$, and a displacement in the corresponding plane rotates by the angle $\alpha$ per revolution ([3], p. 65). If $\nu_i$ is real and $\lvert\nu_i\rvert > 1$, both multipliers are real, and the displacement along the eigenvector of the larger one grows by the factor $\lvert\nu_i\rvert + \sqrt{\nu_i^2 - 1}$ per revolution. If the indices are not real, the four multipliers form a set $\lambda, \bar\lambda, 1/\lambda, 1/\bar\lambda$ and the orbit is unstable.

An orbit is called linearly stable if both indices are real and lie strictly between $-1$ and 1 ([1], p. 14). If the indices are also different from each other, the four nontrivial multipliers are distinct, and displacements in the corresponding four-dimensional subspace remain bounded in the linear approximation. For equal indices the multipliers are double, and this conclusion does not follow from the indices alone. The pair $(1, 1)$ is not included in the definition: a displacement that changes the Jacobi constant leads to a drift along the orbit that is linear in time ([3], p. 65).

**Implementation.** The method `o.stability_indices()` returns both indices, the one with the larger absolute value first. The attribute `o.stability` is the single number $\frac12(\lvert\lambda_{\max}\rvert + 1/\lvert\lambda_{\max}\rvert)$, where $\lambda_{\max}$ is the multiplier of largest absolute value ([12], equation 3). It is equal to 1 for linearly stable orbits and corresponds to the stability index listed in the JPL catalogue of periodic orbits.

**Planar orbits.** For an orbit in the plane $z = 0$ the variational equations of $(z, \dot z)$ are uncoupled from those of $(x, y, \dot x, \dot y)$, and $M$ consists of a $4 \times 4$ block $M_4$ for the motion in the plane and a $2 \times 2$ block $M_2$ for the motion perpendicular to it ([13], pp. 18–19). The pair $(1, 1)$ belongs to $M_4$. Since the trace is the sum of the eigenvalues, (3.8) gives

```math
\nu = \tfrac12 \left( \mathrm{tr}\, M_4 - 2 \right), \qquad \nu_z = \tfrac12\, \mathrm{tr}\, M_2 .
\qquad\text{(3.9)}
```

The first relation is that of [14], pp. 16 and 22, where the index is $k = 2\nu$.

**Half a revolution.** The monodromy matrix of a symmetric orbit follows from the state transition matrix of half a period ([7], equations 13 and 14),

```math
M = G\, \Phi(\tau, 0)^{-1}\, G\, \Phi(\tau, 0), \qquad \tau = T/2 .
\qquad\text{(3.10)}
```

*Derivation.* By Theorem 3.1 the flow satisfies $\varphi_\tau = G \circ \varphi_{-\tau} \circ G$. Differentiation at the state $x(\tau) = Gx(\tau)$ gives the state transition matrix of the second half of the revolution. Since the derivative of $\varphi_{-\tau}$ at this state is the inverse of $\Phi(\tau, 0)$, the matrix of the second half is $G\thinspace \Phi(\tau, 0)^{-1} G$. The module `discovery` uses (3.10) and obtains the inverse from Theorem 2.3 without the solution of a linear system.

**Bifurcations.** A family of orbits with approximately $q$ times the period can branch off only at a member for which the eigenvalue 1 of $M^q$ has a multiplicity larger than two. At every other member Theorem 3.4, applied to the orbit traversed $q$ times, yields only the original family. The condition $\lambda_i^q = 1$ with (3.8) gives ([15], equations 3.12 to 3.14, pp. 39–40, for the index $s = 2\nu$, and [4], section 11.1.4)

```math
\nu_i = \cos\frac{2\pi p}{q}, \qquad p, q \text{ integers.}
\qquad\text{(3.11)}
```

For $\nu_i = 1$ the new orbits have the same period. The halo orbits bifurcate in this way from the planar Lyapunov orbits ([5], p. 48; [12], p. 5). For $\nu_i = -1$ the period is doubled ([12], p. 6). The function `continue_family` detects the passage of an index through $+1$ or $-1$ between consecutive members and determines the member at the passage iteratively with $x_0$ as the unknown.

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

## 3.5 Families of periodic orbits in the library

The continuation of [section 3.3](#33-families-and-continuation) requires a first member of each family. It is computed by the differential correction of one of the following analytical approximations.

- **Lyapunov orbits.** The approximation is the ellipse (1.23) of the linear motion about the libration point $x_L$. The initial state is $x_0 = x_L - A_x$ with $\dot y_0 = \kappa\omega A_x$, and half the period is $\pi/\omega$.
- **Vertical orbits.** The approximation is the linear oscillation perpendicular to the plane of the primaries, with the angular frequency $\sqrt{c}$ of Theorem 1.4.
- **Distant retrograde orbits.** The approximation is a circular orbit of the radius $d$ about the smaller primary with the initial position $x_0 = 1 - \mu - d$ on the side of the larger primary. In the two-body problem its speed is $\sqrt{\mu/d}$ ([16], equation 2.63, p. 81) and its angular velocity $\sqrt{\mu/d^3}$. The rotating frame has the angular velocity 1 in the opposite sense, so that in this frame the speed is larger by $d$ and the angular velocity larger by 1. This gives

```math
\dot y_0 = \sqrt{\frac{\mu}{d}} + d, \qquad T = \frac{2\pi}{1 + \sqrt{\mu/d^3}} .
\qquad\text{(3.12)}
```

- **Halo orbits.** The approximation is the member of the Lyapunov family at its first bifurcation with $\nu_z = 1$, to which a small displacement $z_0$ is added.

| Name | Meaning |
| --- | --- |
| `cr3bp.lyapunov_family(m, "L1", n=60)` | planar Lyapunov orbits about L1, L2 or L3 |
| `cr3bp.halo_family(m, "L2", branch="N", n=60)` | halo orbits whose largest distance from the plane of the primaries is north (`"N"`) or south (`"S"`) of it |
| `cr3bp.vertical_seed(m, "L1")`, `cr3bp.dro_seed(m, d_km=None)` | first members for `continue_family`; `d_km` is $d$ in km |
| `cr3bp.from_catalogue(m, sys, family, libr, branch)` | families of the JPL Three-Body Periodic Orbit Catalog, <https://ssd.jpl.nasa.gov/tools/periodic_orbits.html> |
| `cislunar.get_catalog_orbit(name)` | Earth–Moon orbits by name, such as `"NRHO L2 S 9:2"` |
| `special_orbits.names(point)`, `special_orbits.family(key)`, `special_orbits.orbit(key)` | further families of the Earth–Moon problem, listed below |
| `workflows.family(system, point, kind, n)` | any of these families in one call |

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

The module `special_orbits` contains further families of the Earth–Moon problem with their initial states. They are either families of the JPL catalogue, corrected again, or branches computed with (3.11): at a member of the original family with an index $\nu = \cos(2\pi p/q)$ a family with $q$ times the period begins, and it is followed by the continuation of [section 3.3](#33-families-and-continuation). Such a branch has the name P$m$[originating family]$n$, in which $m$ is the factor of the period and $n$ numbers the bifurcations of the same type in the order of increasing perilune radius; HO stands for the halo orbits ([12], section 3.1). P2HO1 is the butterfly family. The families P6HO1, P8V and P6DRO to P8DRO are named here by the same convention.

| Key | Name | Origin |
| --- | --- | --- |
| `axial1`, `axial2`, `axial3` | Axial | planar Lyapunov orbits of the same point, second bifurcation; connects to the vertical orbits ([28], section 3.5) |
| `butterfly` | Butterfly, P2HO1 | halo orbits of L2, $C = 3.0580$, 2 periods ([12], section 3.1) |
| `p4ho1` | P4HO1 | halo orbits of L2, $C = 3.0190$, 4 periods ([12], section 3.1) |
| `p2ho2` | P2HO2 | halo orbits of L2, $C = 3.0171$, 2 periods ([12], section 3.1) |
| `p4ho2` | P4HO2 | halo orbits of L2, $C = 3.0159$, 4 periods ([12], section 3.1) |
| `p6ho1` | P6HO1 | halo orbits of L2, $C = 3.0340$, 6 periods |
| `dragonfly` | Dragonfly | halo orbits of L2, $C = 3.0231$, 2 periods |
| `p8v` | P8V | vertical orbits of L3, $C = -1.2895$, 8 periods |
| `short4`, `short5` | Short-period | planar motion of the higher frequency in (1.24); connects L4 to L5 ([28], section 3.2) |
| `long4`, `long5` | Long-period | planar motion of the lower frequency in (1.24); ends on the short-period family ([28], section 3.2) |
| `vertical4`, `vertical5` | Vertical | motion perpendicular to the plane at L4 and L5 ([28], section 3.3) |
| `axial4`, `axial5` | Axial, W4 and W5 in [28] | vertical orbits of L4 and L5; connects to the halo orbits of L1 ([28], section 3.7) |
| `dpo` | Distant prograde orbits | planar orbits about the Moon ([29], section 4) |
| `lpo_east`, `lpo_west` | Low prograde orbits | planar orbits about the Moon ([29], section 4), in the two branches of the JPL catalogue |
| `p6dro` | P6DRO | distant retrograde orbits, $C = 3.0234$, 6 periods |
| `p7dro` | P7DRO | distant retrograde orbits, $C = 3.0498$, 7 periods |
| `p8dro` | P8DRO | distant retrograde orbits, $C = 3.0734$, 8 periods |
| `quasihalo` | Quasi-halo | tori about a halo orbit of L2 ([30]) |
| `lissajous1`, `lissajous2` | Lissajous | tori about a vertical orbit of L1 and of L2 ([30]) |

```python
from halo import special_orbits

print("about L2:", special_orbits.names("L2", periodic=True))
family = special_orbits.family("butterfly")
first = special_orbits.entry("butterfly")["origin"]
end = family[-1]
print("the branch ends at C =", round(end.jacobi, 4), "with the period", round(end.period, 3))
print("halo orbit at the bifurcation: C =", round(first["C"], 4), "and twice its period", round(2 * first["T"], 3))
```

## 3.6 Search without an initial guess

Differential correction and continuation presuppose an orbit from which the computation can start. Symmetric planar periodic orbits can also be found without such an initial approximation, because their initial states form a set of low dimension that can be scanned systematically. This is the purpose of the module `discovery`. At a prescribed Jacobi constant $C$ an initial state on the $x$ axis with a perpendicular velocity is determined by $x_0$ alone, because (1.14) gives ([7], p. 9)

```math
\dot y_0 = \pm\sqrt{2\Omega(x_0, 0, 0) - C} .
\qquad\text{(3.13)}
```

The states for a grid of values of $x_0$ are propagated together, and the crossings of the $x$ axis are recorded. If $\dot x$ at a crossing with the same number has opposite signs for two neighbouring values of $x_0$, and if the crossing depends continuously on $x_0$ between them, there is an intermediate value for which the crossing is perpendicular. By Theorem 3.2 the corresponding orbit is periodic. The value of $x_0$ is located by bisection and then corrected with Newton's method for the unknowns $(x_0, \tau)$ and the conditions $y(\tau) = \dot x(\tau) = 0$. At constant $C$ the initial velocity depends on $x_0$ with the derivative $d\dot y_0/dx_0 = \Omega_x/\dot y_0$ from (3.13), so that (3.4) gives the Jacobian matrix

```math
\begin{pmatrix}
\Phi_{21} + \Phi_{25}\, \Omega_x/\dot y_0 & \dot y \\
\Phi_{41} + \Phi_{45}\, \Omega_x/\dot y_0 & \ddot x
\end{pmatrix}.
\qquad\text{(3.14)}
```

A similar correction in terms of $x_0$ at constant $C$ is described in [7], p. 9.

Two further searches restrict the initial states to orbits of a prescribed type.

- **Resonant orbits.** The spacecraft completes $p$ revolutions about the larger primary while the smaller primary completes $q$ ([17], p. 181). Kepler's third law gives the semi-major axis $a = (q/p)^{2/3}$ up to terms of the order of $\mu$ ([18], equation 4.4, p. 87), and the Jacobi constant is close to the value (1.17). The function `find_resonant(m, p, q)` uses initial states near the periapsides and apoapsides of the corresponding ellipses.
- **Cyclers.** A $(k_1, k_2)$ cycler is a periodic orbit that passes both primaries. Per period it crosses the $x$ axis $k_1$ times beyond the larger primary and $k_2$ times beyond the smaller primary in the direction of prograde motion ([7], definition 1, p. 5). The function `find_cyclers(m, klass=(k1, k2))` uses initial states on the axis around the larger primary, and determines those whose next perpendicular crossing lies between L1 and L2. For small mass ratios the search is also made in the opposite direction, from initial states near the smaller primary.

| Name | Meaning |
| --- | --- |
| `discovery.discover(m, C=None, region="all")` | the symmetric orbits found along the axis at one or several values of $C$ |
| `discovery.find_cyclers(m, C=None, klass=None)` | cyclers of a class |
| `discovery.find_resonant(m, p, q)` | resonant orbits |
| `discovery.follow(orbit, n=120)` | the family of an orbit in both directions, with the members at which its stability changes |
| `discovery.vertical_branches(family)` | the three-dimensional families that bifurcate from it at $\nu_z = 1$ |

The functions for the search return a list of `SymOrbit` with the initial state, the period, the Jacobi constant, the indices `nu` and `nu_z` of (3.9), the smallest distances from both primaries and the winding numbers. The method `orbit()` converts an element to a `PeriodicOrbit`. The search covers the initial states of the grid only and gives no guarantee that all symmetric orbits have been found.

```python
from halo import discovery
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
found = discovery.find_resonant(m, 3, 1, n_e=4, n=120, progress=lambda *_: None)
for o in found[:4]:
    print(f"{o.kind:34s} C = {o.C:.5f}  period {o.period_days:7.3f} d  nu = {o.nu:9.3f}  nu_z = {o.nu_z:6.3f}")
```

## 3.7 Poincaré maps and resonant orbits

At a fixed value of the Jacobi constant the phase space of the planar problem has three dimensions. A Poincaré section, a surface that is transversal to the flow, reduces a trajectory to the sequence of its intersections with this surface, which are points in a plane ([19], p. 414). The function `poincare.compute(m, C, kind)` computes these points for a set of initial states on one of the following sections.

| `kind` | Section | Coordinates |
| --- | --- | --- |
| `"periapsis"` | periapsis passages with respect to the larger primary | direction of the periapsis, measured from the direction of the smaller primary [°], and osculating semi-major axis $a$ about the larger primary |
| `"up"`, `"down"` | crossings of $y = 0$ with $\dot y > 0$ or $\dot y < 0$ | $x$ and $\dot x$ |

The osculating semi-major axis is that of the two-body orbit about the larger primary, with the gravitational parameter $1 - \mu$, for the instantaneous position and velocity. Relative to the larger primary the position is $(X, Y) = (x + \mu, y)$ and the velocity in the inertial frame is $(\dot x - Y, \dot y + X)$. The energy equation of the two-body problem ([16], equation 2.81, p. 89; [18], equation 4.22) then gives

```math
\frac1a = \frac{2}{\lvert (X, Y) \rvert} - \frac{(\dot x - Y)^2 + (\dot y + X)^2}{1 - \mu} .
\qquad\text{(3.15)}
```

**Theorem 3.7.** *Consider the planar problem at a fixed value of $`C`$ and the section $`y = 0`$, $`\dot y > 0`$ with the coordinates $`(x, \dot x)`$. Where the return map of this section is defined, it preserves the area $`dx\thinspace d\dot x`$.* See [4], lemma 6.4.7, p. 160, and p. 32 for the equivalence of symplectic and area-preserving matrices in two dimensions.

*Proof.* With $p_x = \dot x - y$ and $p_y = \dot y + x$, Theorem 2.3 states that the flow preserves the form $\omega = dx \wedge dp_x + dy \wedge dp_y$. On a surface of constant $C$ this form vanishes if one of its two arguments is the direction of the flow. A displacement of points along their trajectories up to the next intersection with the section therefore does not change its value, and the return map preserves the restriction of $\omega$ to the section. On the section $y = 0$, so that $dy = 0$ and $p_x = \dot x$, and the restriction is $dx \wedge d\dot x$. ∎

The return map is continuous and invertible where it is defined. If it is defined in the interior of a closed curve that is mapped to itself, the trajectories that start in the interior remain there at all later intersections. A periodic orbit is represented by a finite number of points. Smooth closed curves around such points indicate regular motion, and points that are scattered over an area indicate chaotic motion ([19], p. 423).

With `growth=True` the function `poincare.follow` also fits the exponent $p$ of the growth $\lvert\Phi\rvert \sim t^p$ of the state transition matrix. The separation of neighbouring chaotic trajectories grows exponentially ([19], equation 9.6, p. 419), whereas the drift about a stable periodic orbit is linear in time ([3], p. 65). The attribute `Map.regular` classifies a trajectory as regular if $p \le 2$ and all requested intersections were found. This criterion is numerical evidence over a finite time and not a proof of regular motion.

**Resonant orbits on the section.** A $p{:}q$ resonant orbit has $p$ periapsis passages with a semi-major axis close to

```math
a_{p:q} = \left[ (1 - \mu) \frac{q^2}{p^2} \right]^{1/3},
\qquad\text{(3.16)}
```

which is equation 4.4 of [18] with the gravitational parameter $1 - \mu$ of the larger primary: $p$ periods $2\pi\sqrt{a^3/(1 - \mu)}$ are equal to $q$ revolutions of the primaries, each of the duration $2\pi$. The function `poincare.resonant_orbits(m, C, p, q)` determines the symmetric resonant orbits at one value of $C$. In the example of [17], p. 181, the stable resonant orbit lies at the centre of an island of the section and the unstable one in the chaotic region. For an unstable orbit `poincare.manifold(orbit, kind)` computes the unstable invariant curve from displacements along the eigenvector of the linearised return map, and `poincare.mirror` gives the stable curve by the symmetry of Theorem 3.1.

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

The final state of a long or strongly unstable trajectory is very sensitive to the initial state, and a correction of the initial state alone may therefore fail to converge. In multiple shooting the trajectory is divided into arcs, and the initial states of all arcs are corrected simultaneously. Each arc is short enough for its final state to depend only moderately on its initial state, and the sensitivity of the whole trajectory is distributed over the conditions of continuity between the arcs. The class `shooting.MultipleShooting` uses $N$ arcs. The unknowns are the initial state $x_i$ and the duration $T_i$ of every arc and, in models that depend on time, its initial epoch $t_i$ ([8], equation 3.46, p. 44, where the last node has no duration because no arc follows it):

```math
X = \left( x_1, \dots, x_N,\; T_1, \dots, T_N,\; t_1, \dots, t_N \right).
\qquad\text{(3.17)}
```

Let $\varphi(t; t_i, x_i)$ be the state at the time $t$ of the trajectory with the state $x_i$ at the epoch $t_i$. Continuity of the state and of the epoch between consecutive arcs requires ([8], equation 3.47, p. 45)

```math
\varphi(t_i + T_i;\, t_i, x_i) - x_{i+1} = 0, \qquad t_i + T_i - t_{i+1} = 0, \qquad i = 1, \dots, N - 1 .
\qquad\text{(3.18)}
```

The left sides are the defects of the trajectory. At the nodes listed in `dv_nodes` only the position has to be continuous, and the discontinuity of the velocity is an impulsive manoeuvre. Further conditions prescribe the first or the last state or position, the first or the last epoch, or the periodicity of the trajectory.

**Derivatives.** Let $t_f = t_i + T_i$ be the final time of the arc $i$, $x_f$ its final state and $\Phi_i$ its state transition matrix. Then ([8], equation 3.49, p. 45; [2], equation 2.27, p. 61)

```math
\frac{\partial x_f}{\partial x_i} = \Phi_i, \qquad
\frac{\partial x_f}{\partial T_i} = f(t_f, x_f), \qquad
\frac{\partial x_f}{\partial t_i} = f(t_f, x_f) - \Phi_i\, f(t_i, x_i) .
\qquad\text{(3.19)}
```

The third derivative follows from equation 2.27 of [2], which states $dx_f - f(t_f, x_f)\thinspace dt_f = \Phi_i \left( dx_i - f(t_i, x_i)\thinspace dt_i \right)$ to first order: at constant $x_i$ and constant duration, $dx_i = 0$ and $dt_f = dt_i$. In [8] this derivative enters the Jacobian matrix with the opposite sign, which does not agree with the derivative of equation 3.47 of that work. In a model without explicit dependence on time the third derivative is zero by Theorem 2.2.

The Jacobian matrix has one block for each arc and is stored in sparse form. Two modes of solution are available.

- `solve("feasibility")` applies Newton's method with the correction of smallest norm (3.3). The changes of the unknowns are therefore small when the initial approximation is close to a solution, and this mode is used to correct a trajectory in a model of higher fidelity.
- `solve("min-dv")` subsequently minimises the sum of the magnitudes of the manoeuvres, or the sum of their squares, subject to (3.18). The available methods are sequential quadratic programming (SLSQP), the trust-region method of SciPy, and `solvers.reduced_newton`, which solves the problem in the null space of the Jacobian matrix of the constraints.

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

## 3.9 Transition from the CR3BP to the ephemeris model

The periodic orbits of the preceding sections belong to an autonomous model with two attracting bodies on circular orbits. In the ephemeris model of [section 1.11](01-models.md#111-the-ephemeris-model) the distance of the primaries, the plane of their motion and the positions of all other bodies are prescribed functions of time. An orbit that is periodic in the CR3BP is therefore not periodic in the real solar system, and the most notable cause is the eccentricity of the orbits of the primaries ([2], p. 70), which for the Moon has a mean value of about 0.0549 ([2], p. 40).

The object that takes the place of the periodic orbit is a trajectory of the ephemeris model that is continuous in position, velocity and time and remains near many revolutions of the periodic orbit without retracing itself ([2], p. 71). It is not unique, since infinitely many trajectories of the ephemeris model can be derived from one periodic orbit ([24], p. 5086). Which of them is obtained depends on the initial approximation, on the correction method and on the initial epoch. The computation has three parts, and this section treats them in turn: the correction of a sequence of revolutions by multiple shooting, the homotopy, which introduces the perturbing bodies gradually, and the sweep of the initial epoch, which selects the phases of the Moon and of the Sun.

![Multiple shooting: the initial approximation with its defects, and the trajectory after the correction](figures/multiple_shooting.svg)

**Figure 3.1.** Multiple shooting with four arcs, schematic. (a) The nodes are taken from the orbit of the CR3BP, and the arcs are propagated in the ephemeris model; the defects $F_i$ are the differences between the end of an arc and the next node. (b) After the correction the defects vanish within the tolerance.

**Initial approximation.** The periodic orbit with the period $T_{\mathrm{p}}$ is repeated $n$ times, and each revolution is divided into $p$ arcs of equal duration. This yields $N = np$ nodes at the nondimensional times $\tau_k = (k - 1)\thinspace T_{\mathrm{p}}/p$ with the states $(\xi_k, \xi'_k)$. Let $t_0$ be the initial epoch. Each node is assigned an epoch and an inertial state relative to the larger primary by the inverse of (10.7),

```math
t_k = t_0 + \tau_k\, t^\ast, \qquad
r_k = \mu R + L\, C^{\mathsf T} \xi_k, \qquad
v_k = \mu V + C^{\mathsf T} \left( L\,\omega_z\, \xi'_k + \dot L\, \xi_k + \omega \times L\,\xi_k \right) ,
\qquad\text{(3.20)}
```

where $R$, $V$, $L$, $\dot L$, $\omega$ and the matrix $C$ of the axes are evaluated at the epoch $t_k$ from the ephemeris ([section 10.2](10-frames-and-time.md#102-synodic-frames-from-an-ephemeris)). The positions thus follow the instantaneous distance of the primaries, and the velocities include the change of this distance and the instantaneous angular velocity of the axes. The transformation corresponds to equations 2 and 3 of [22], and the relation between the epoch and $\tau$ is the uniform one of its equation 15. With the non-uniform relation, equation 16 of [22], the unit of time would follow the instantaneous distance of the primaries.

The nodes (3.20) are not on one trajectory of the ephemeris model. The motion of the spacecraft between them was computed without the eccentricity of the primaries and without further bodies, and a constant unit $t^\ast$ cannot agree with the varying angular velocity of the primaries. The value of $t^\ast$ has a noticeable influence on the result. Of three values compared in [23], section 5.3, pp. 20–21, for an $L_2$ halo orbit, $t^\ast \approx 4.348$ days gives the trajectory nearest to the original orbit. This value is the inverse of the mean motion of the Moon, as follows from the mean sidereal month of 27.321661 days ([26], p. 257). Halo therefore uses it in (3.20) for the Earth and the Moon. The attribute `tstar` of `CR3BP.system("earth-moon")` is 4.433 days, because it belongs to the unit of length $l^\ast = 389703$ km of the model. Since $l^\ast$ does not occur in (3.20), the difference does not affect the nondimensional orbit. For the other systems the two values agree within 0.1 %, and `tstar` of the model is used. Another value can be prescribed with the argument `tstar` of the functions listed at the end of this section.

**The system of equations.** A long trajectory cannot be corrected through its initial state alone. In an unstable region the deviations grow exponentially, and even round-off errors become large before the end of the trajectory is reached ([2], pp. 53–54). For orbits near a halo orbit about the point $L_1$ of the Sun and the Earth–Moon barycentre the amplification of errors over four years is of the order of $10^{26}$, which is the reason for the parallel shooting of [1], p. 345. Multiple shooting replaces this single sensitive problem by $N$ problems over short intervals, which are coupled through the conditions of continuity (Figure 3.1).

The unknowns are those of (3.17): the states $x_i$, the durations $T_i$ and the epochs $t_i$ of all arcs, together $8N$ numbers. The equations are the continuity of the state and of the epoch (3.18) at the $N - 1$ interior nodes, and the prescribed first epoch $t_1 = t_0$. The first epoch has to be specified because the equations of motion depend on time explicitly ([21], section 3.4, p. 2122). There are thus $7(N - 1) + 1 = 7N - 6$ equations, which leaves $N + 6$ free dimensions. Six of them are the components of the initial state, by which the trajectory is determined once its first epoch is given. The other $N$ are the durations, which only move the nodes and the end along the trajectory. No condition of periodicity is imposed.

The Jacobian matrix $D$ of the equations $F(X) = 0$ consists of the derivatives (3.19) and of entries $\pm 1$. Since the system has more unknowns than equations, Halo uses the correction of smallest norm from (3.3), multiplied by a factor $\lambda$ with $0 < \lambda \le 1$ ([22], equation 52, p. 29; [23], p. 16):

```math
X^{(j+1)} = X^{(j)} - \lambda\, D^{\mathsf T} \left( D D^{\mathsf T} \right)^{-1} F\!\left( X^{(j)} \right) .
\qquad\text{(3.21)}
```

Every iteration begins with $\lambda = 1$, and $\lambda$ is halved while $\lvert F \rvert$ does not decrease. The iteration ends when the Euclidean norm of all defects is below the tolerance `tol`, by default $10^{-9}$ in the units of the model. For the Earth and the Moon this corresponds to less than half a metre in position and to about 0.001 mm/s in velocity.

The step of smallest norm tends to preserve the geometry of the initial approximation ([23], p. 15), but it minimises the change in one iteration and not the distance between the final trajectory and the periodic orbit. This distance is evaluated afterwards, and [section 3.11](#311-refinement-of-a-given-trajectory-in-another-model) describes a method that minimises it. The norm also depends on the units, since states, durations and epochs enter it with equal weight; the influence of such a scaling on the corrected trajectory is shown in [23], section 5.3, p. 20.

**Number of revolutions and nodes.** Since the ends of the trajectory are free, the correction can change the first and the last revolution considerably. A single revolution may lose the shape of the original orbit for this reason. The inner revolutions are better protected, and a common remedy is to correct several revolutions together and to discard the outer ones ([2], pp. 72–73). The result should therefore be computed for more revolutions than required.

The arcs have to be short enough for the linearisation (3.19) to remain useful over their duration. The largest singular value of the state transition matrix $\Phi_i$ measures the amplification of a deviation along the arc $i$. For the $L_2$ halo orbit of the first example below it is about 3600 over a complete revolution and at most 7 over one eighth of it. For orbits with a low perilune the amplification is concentrated near the Moon, and more nodes are advisable where the motion is more unstable, for example near massive bodies ([2], p. 55). Halo distributes the nodes uniformly in time, so that the argument `patches_per_rev` has to be increased for such orbits, for example from 8 to 24 for near-rectilinear halo orbits.

**Homotopy.** If the correction does not converge from the nodes (3.20), a sequence of intermediate models can be placed between the initial approximation and the ephemeris model. Let $f_0$ be the right-hand side of the equations of motion (1.35) with the attraction of the two primaries alone, and $f_1$ that with all bodies. The linear homotopy between the two is ([25], equations 11 and 12, p. 238)

```math
f_\varepsilon = (1 - \varepsilon)\, f_0 + \varepsilon\, f_1, \qquad 0 \le \varepsilon \le 1 .
\qquad\text{(3.22)}
```

Because (1.35) is linear in the gravitational parameters, (3.22) is the ephemeris model in which the parameters $\mu_j$ of all bodies other than the primaries are replaced by $\varepsilon\mu_j$; for the Sun this is the substitution in [23], equation 25, p. 17. The values $0 = \varepsilon_0 < \varepsilon_1 < \dots < \varepsilon_m = 1$ are given by the argument `homotopy`, for example `[0, 0.25, 0.5, 0.75, 1]`. The system $F(X) = 0$ is solved for each of them, and the states, durations and epochs of one solution are the initial approximation for the next value. This is the continuation in a single parameter of [8], section 3.3.3, pp. 55–56. Only the solution for $\varepsilon = 1$ is a trajectory of the ephemeris model.

In (3.22) the primaries move according to the ephemeris for every value of $\varepsilon$. The model with $\varepsilon = 0$ is thus not the CR3BP, and the first correction already contains the step from the circular to the actual motion of the Moon. The homotopy separates this step from the perturbation by the Sun. The formulations of [23], equations 23 to 26, p. 17, and of [24], section 4.3, pp. 5087–5088, also interpolate the motion of the primaries, and their sequence begins at the CR3BP itself. If the correction in Halo fails already for $\varepsilon = 0$, smaller steps in $\varepsilon$ are of no use, and a larger number of nodes or another initial epoch should be tried.

A homotopy does not guarantee a better result. The curve of solutions may end before $\varepsilon = 1$ is reached ([25], p. 248), and steps that are too large may lead to another family of solutions or to no convergence ([25], p. 239). For one $L_1$ Lyapunov orbit in [23], section 5.4, pp. 21–23, three steps give a trajectory closer to the original orbit than the direct correction, whereas the opposite is found with another relation between time and epoch. The authors remark that a single best formulation is difficult to identify. The functions of the application therefore try the direct correction first and use the homotopy only if it fails.

**Sweep of the initial epoch.** The CR3BP is independent of time, and the initial epoch $t_0$ of the transition can be chosen freely. The result depends on this choice, and a favourable epoch has to be searched for ([22], p. 2). Two angles describe the configuration at an epoch to a first approximation. The angle $\theta_1$ gives the phase of the distance $L$ of the primaries, and $\theta_2$ the direction $\hat s$ from the barycentre to the Sun in the plane of the primaries, measured in the synodic frame ([22], equations 27, 37 and 38, pp. 16–18):

```math
L(t) \approx L_0 - L_1 \cos\theta_1, \quad \theta_1 = \nu_1 \frac{t}{t^\ast} + \theta_{1,0}, \qquad
\hat s(t) \approx (\cos\theta_2,\ \sin\theta_2), \quad \theta_2 = -\nu_2 \frac{t}{t^\ast} + \theta_{2,0} ,
\qquad\text{(3.23)}
```

with $L_0 = 385000$ km, $L_1 = 20905$ km, $\nu_1 \approx 0.9915$ and $\nu_2 \approx 0.9250$. The Moon is near perigee for $\theta_1 = 0°$ and near apogee for $\theta_1 = 180°$. The periods of the two angles are the anomalistic month, 27.55455 days on average, and the synodic month, 29.530589 days on average ([26], p. 257). Within one synodic month both angles take all values, but not all pairs of values. The same pair returns approximately after the time in which the two angles differ by a complete revolution, which is $(1/27.55455 - 1/29.530589)^{-1} \approx 412$ days.

The relative importance of the two angles depends on the orbit. The variation of the distance $L$ is in general the dominant perturbation in the vicinity of the Moon, and the attraction of the Sun gains importance with the distance from the axis of the primaries ([22], p. 20). For a halo orbit in 3:1 sidereal resonance, the transition in [22], p. 30, depends mainly on $\theta_1$. For transfers that leave the vicinity of the Earth and the Moon, the direction of the Sun at the largest distance is the relevant quantity ([27], section 3.2).

The sweep repeats the transition for a set of initial epochs and compares the results. The measure of comparison is the largest distance $d_{\max}$ of the trajectory from the periodic orbit. It is computed from the coordinates $\xi$ of (10.7), in which the primaries are at rest, as the maximum over the trajectory of the smallest distance from any point of the orbit, multiplied by $l^\ast$.

![Largest distance from the periodic orbit as a function of the initial epoch, below the distance of the Earth and the Moon](figures/epoch_sweep.svg)

**Figure 3.2.** Transition of an $L_2$ halo orbit over three revolutions with eight nodes each, for 60 initial epochs in two synodic months and $t^\ast = 4.348$ days. Above: distance of the Earth and the Moon at the initial epoch. Below: largest distance $d_{\max}$ of the corrected trajectory from the periodic orbit, for the whole trajectory and without the first and the last half revolution.

Figure 3.2 shows a sweep for an $L_2$ halo orbit. The largest distance varies between about 900 and 8900 km, and its smallest values occur for initial epochs near a perigee or an apogee of the Moon. The large values arise at the ends of the trajectory (Figure 3.3). Without the first and the last half revolution the distance remains between about 670 and 1430 km for all epochs, in agreement with the remark above on the inner revolutions.

![The corrected trajectories with the largest and the smallest distance from the periodic orbit](figures/epoch_paths.svg)

**Figure 3.3.** The trajectories of the first synodic month of Figure 3.2 with the largest and the smallest value of $d_{\max}$, projected on the $xy$ plane of the synodic frame with the instantaneous distance of the primaries as the unit of length.

**Summary of the method**

1. Select the periodic orbit, the number of revolutions $n$, the number of nodes $p$ per revolution and a set of initial epochs.
2. For each initial epoch, compute the nodes from (3.20) and solve $F(X) = 0$ with the steps (3.21) for $\varepsilon = 1$.
3. If the iteration does not converge, solve the sequence of problems (3.22) from $\varepsilon = 0$ to $\varepsilon = 1$.
4. Propagate the arcs again and verify the defects in position and time and the altitudes above the surfaces of the primaries.
5. Among the accepted trajectories, select the one with the smallest $d_{\max}$.

The function `workflows.cycler_ephemeris_job` carries out these steps. It distributes the initial epochs uniformly over one synodic month, or over one period of the smaller primary in other systems. A trajectory is accepted if the iteration converged at $\varepsilon = 1$, if the defects are below 1 km and 1 s, and if the altitudes are positive.

**Interpretation of the result.** The corrected trajectory is a solution of the ephemeris model within the tolerance, for the selected bodies and the given initial epoch. It requires no manoeuvre in this model. It is in general not periodic, and the computation makes no statement on its stability or on its continuation beyond the computed interval. If the iteration fails, it does not follow that no trajectory exists near the periodic orbit.

| Name | Meaning |
| --- | --- |
| `shooting.transition(m, x0, period, revs, et0)` | transition for one initial epoch, with the arguments `bodies`, `patches_per_rev`, `homotopy` and `tstar`; `info["initial_gap"]` of the result is the norm of all defects before the correction |
| `shooting.epoch_scan(m, x0, period, revs, epochs)` | the same for several initial epochs |
| `shooting.transition_path(m, segments, et0)` | transition of a trajectory that consists of several arcs, such as the two manifold arcs of a connection; the velocity may be discontinuous at the times `dv_times`; `homotopy` and `tstar` as above |
| `shooting.HOMOTOPY` | the values of $\varepsilon$ that the application uses, 0, 0.25, 0.5, 0.75 and 1 |
| `ephemeris_system.time_unit(m)` | the value of $t^\ast$ in (3.20) for the model `m`, in seconds |
| `workflows.ephemeris_orbit(orbit, system)` | direct correction, and the homotopy if it fails, for one initial epoch |
| `workflows.cycler_ephemeris_job(m, x0, period, system)` | sweep of the initial epoch for any periodic orbit, with the number of epochs `dates` |

The first example computes the amplification of deviations along the arcs of a halo orbit, and then the transition of three revolutions with and without homotopy.

```python
import numpy as np
from halo import spice
from halo.cislunar import get_catalog_orbit
from halo.propagate import propagate_batch
from halo.shooting import HOMOTOPY, patch_points, transition

orbit = get_catalog_orbit("L2 Halo S (medium)")
for p in (1, 8):
    x, t, T = patch_points(orbit.model, orbit.x0, 0.0, orbit.period, p)
    arcs = propagate_batch(orbit.model, x, t, t + T, stm=True)
    print(f"{p} arc(s) per revolution: largest singular value {np.linalg.norm(arcs.stm, 2, axis=(1, 2)).max():.1f}")

et0 = spice.utc2et("2028-03-10")
for steps in (None, HOMOTOPY):
    r = transition(orbit.model, orbit.x0, orbit.period, 3, et0, patches_per_rev=8, homotopy=steps)
    print("direct  " if steps is None else "homotopy", r.converged, f"defects {r.info['initial_gap']:.2f} -> {r.residuals[-1]:.1e}")
```

The second example is a sweep of ten initial epochs in one synodic month for the orbit of Figure 3.2.

```python
from halo import spice, workflows
from halo.cislunar import get_catalog_orbit

orbit = get_catalog_orbit("L2 Halo S (medium)")
first = float(spice.et_to_mjd2000(spice.utc2et("2028-03-01")))
r = workflows.cycler_ephemeris_job(orbit.model, orbit.x0, orbit.period, "earth-moon", revs=3, epoch_mjd=first, dates=10,
                                   patches_per_rev=8, progress=lambda *_: None)
for t in r["trials"]:
    print(t["date"], f"{t['dev_km']:6.0f} km" if t["ok"] else "no trajectory accepted")
print(f"smallest distance {r['max_dev_km']:.0f} km, defects at most {1e3 * r['gap_km']:.2g} m")
```

## 3.10 Station-keeping

In the linear approximation a deviation from an unstable periodic orbit grows by the factor $\lvert\lambda_1\rvert$ per revolution, with $\lambda_1$ the multiplier of largest absolute value, so that regular correction manoeuvres are required. The function `station_keeping.simulate(orbit, …)` estimates their total Δv in the CR3BP from a set of trials with random navigation and execution errors.

**The manoeuvre law.** The strategy is the control of the crossings of the plane $y = 0$ ([20], section 5.1, p. 111). An orbit with the symmetry $G_{xz}$ crosses this plane with $\dot x = 0$. Each impulsive manoeuvre $\Delta v$ is the one of smallest magnitude that restores $\dot x = 0$ at a selected later crossing. Let $\Phi$ be the state transition matrix from the manoeuvre to this crossing, and let $\Phi_{2v}$ and $\Phi_{4v}$ be its second and fourth rows, restricted to the columns of the velocity. The accelerations and velocities without argument are taken at the crossing. The derivation follows [2], equations 6.1 to 6.5, pp. 346–347. Since $y$ has to vanish again, a change $\Delta v$ of the velocity shifts the time of the crossing by ([2], equation 6.2)

```math
\delta t = -\frac{\Phi_{2v} \cdot \Delta v}{\dot y} .
\qquad\text{(3.24)}
```

The change of $\dot x$ at the crossing is the sum of the change at constant time and the term $\ddot x\thinspace \delta t$, which gives ([2], equations 6.3 and 6.4)

```math
\delta\dot x = a \cdot \Delta v, \qquad a = \Phi_{4v} - \frac{\ddot x}{\dot y}\, \Phi_{2v} .
\qquad\text{(3.25)}
```

Among all $\Delta v$ with $a \cdot \Delta v = -\dot x$ the one of smallest magnitude is given by Theorem 3.3 for a single equation ([2], equation 6.5),

```math
\Delta v = -\frac{\dot x}{a \cdot a}\, a .
\qquad\text{(3.26)}
```

The trajectory is then propagated with the nonlinear equations of motion, and the correction is repeated until $\lvert\dot x\rvert$ at the crossing is below 0.001 m/s. In [20], chapter 5, the strategy is applied to near-rectilinear halo orbits in an ephemeris model, where the value of $\dot x$ at the crossing is taken from a reference trajectory instead of zero.

**The simulation.** Every trial starts with a random deviation from the orbit. At each manoeuvre the state is known only from an estimate that contains the navigation error. The manoeuvre is computed from this estimate, executed with a random error, and omitted if its magnitude is below a threshold. All errors have normal distributions. A trial is counted as lost if the trajectory reaches the surface of a primary, if no manoeuvre attains the selected crossing, or if the distance from the orbit exceeds a limit. The result contains the mean total Δv in m/s per year with its 95 % confidence interval, both for the trials that were not lost, the value for every trial, and the number of trials that were not lost.

| Argument | Meaning |
| --- | --- |
| `look_ahead` | number of revolutions from the manoeuvre to the selected crossing, in steps of one half |
| `burns_per_rev` | number of manoeuvres per revolution, evenly spaced in time |
| `position_km`, `velocity_cms` | standard deviation of the navigation error in each component, in km and cm/s |
| `burn_percent`, `burn_cms`, `smallest_cms` | standard deviation of the execution error, relative to the magnitude in % and absolute in cm/s, and the smallest magnitude that is executed |
| `trials`, `days`, `seed` | number and duration of the trials, and the initial value of the random number generator |

The function `station_keeping.compare(orbit, looks)` repeats the simulation for several values of `look_ahead`.

```python
from halo import station_keeping
from halo.cislunar import get_catalog_orbit

r = station_keeping.simulate(get_catalog_orbit("NRHO L2 S 9:2"), look_ahead=6.5, position_km=1.0, velocity_cms=1.0, days=90, trials=10)
print(f"mean cost {r['mean']:.2f} ± {r['error']:.2f} m/s per year, {r['kept']} of {r['trials']} trials stayed")
```

## 3.11 Refinement of a given trajectory in another model

A trajectory that was computed in one model does not satisfy the equations of motion of another model. The module [`model_change`](../../src/halo/model_change.py) determines a trajectory of the new model near the given one by multiple shooting and then reduces the distance between the two. The application uses it for trajectories that are read from a file.

**Unknowns and defects.** The trajectory is divided into $K$ arcs. The unknowns are the states $Z_0, \dots, Z_K$ at the beginning of the arcs and at the end of the trajectory, and the times $t_0, \dots, t_K$, of which the first and the last are fixed. The defects are ([21], equation 12, p. 2121, for fixed times)

```math
F_k = \varphi(t_{k+1};\, t_k, Z_k) - Z_{k+1}, \qquad k = 0, \dots, K - 1 .
\qquad\text{(3.27)}
```

An arc ends where the largest singular value of its state transition matrix $\Phi$ would exceed a limit, which is 30 by default. In the linear approximation a deviation of the initial state of an arc is then amplified by at most this factor. The arcs are shorter where the motion is more sensitive to the initial conditions. The limit is doubled as long as more than 240 arcs result.

At an impulsive manoeuvre only the position is continuous. The three rows for the velocity are then omitted from (3.27), and the time of the manoeuvre is fixed. The magnitude of the manoeuvre is a result of the computation.

The derivatives follow from (3.19) with the final time of an arc as an independent variable. The Jacobian matrix $D$ of all defects contains in the rows of the arc $k$ the blocks

```math
\frac{\partial F_k}{\partial(Z_k, Z_{k+1}, t_k, t_{k+1})} = \left[\, \Phi_k,\ -I,\ -\Phi_k f(t_k, Z_k),\ f(t_{k+1}, x_f) \,\right] ,
\qquad\text{(3.28)}
```

where $x_f$ is the final state of the arc. The first two blocks are those of [21], equation 18.

**The nearest solution.** Let $Y$ be the vector of the free unknowns and $Y^{(0)}$ its value on the given trajectory, both in the units of the model. The distance $\lvert Y - Y^{(0)} \rvert$ is to be minimised subject to $F(Y) = 0$. In every iteration the constraint is replaced by its linearisation $F + D\thinspace \delta Y = 0$. With $\delta Y = (Y^{(0)} - Y) + u$ the distance after the step is $\lvert u \rvert$, and the constraint becomes $D u = -\left[ F + D\thinspace (Y^{(0)} - Y) \right]$. The solution of smallest norm from (3.3) gives the step

```math
\delta Y = (Y^{(0)} - Y) - D^{\mathsf T}(DD^{\mathsf T})^{-1} \left[ F + D\,(Y^{(0)} - Y) \right] .
\qquad\text{(3.29)}
```

The same step results from the Newton system of [21], equations 17 and 19, for the objective function $\frac12\lvert Y - Y^{(0)}\rvert^2$ if the second derivatives of the constraints are neglected. At $\delta Y = 0$ the linearised constraint gives $F(Y) = 0$, and by (3.29) the difference $Y - Y^{(0)}$ is a linear combination of the rows of $D$, which is the first-order condition for a minimum of the distance under the constraint.

The computation begins with corrections of smallest norm (3.3), which are halved while the defects do not decrease. When the defects are below the tolerance, steps (3.29) are applied, each followed by further corrections (3.3), until the distance no longer decreases. The result approximates a local minimum of the distance, and other local minima are not excluded.

**The models.** The function `refine(own, key)` accepts the following values of `key`. Except for `ephemeris`, the states are in the synodic frame defined by the instantaneous positions of the primaries ([section 10.2](10-frames-and-time.md#102-synodic-frames-from-an-ephemeris)) and the time is the angle (10.8), so that every state of the result corresponds to an epoch.

| Key | Model |
| --- | --- |
| `circular` | circular restricted three-body problem, [section 1.4](01-models.md#14-the-circular-restricted-three-body-problem) |
| `hill` | Hill's problem, [section 1.15](01-models.md#115-hills-problem); only near the smaller primary |
| `elliptic` | elliptic problem with the eccentricity and the true anomaly at the epoch, [section 1.8](01-models.md#18-the-elliptic-restricted-three-body-problem) |
| `bicircular` | bicircular problem with a further body, [section 1.9](01-models.md#19-the-bicircular-problem); for the Sun and the Earth as primaries the further body is the Moon |
| `inclined` | four bodies on elliptic and inclined orbits, [section 1.16](01-models.md#116-the-restricted-four-body-problem-with-elliptic-and-inclined-orbits) |
| `ephemeris` | Sun, Moon and planets as point masses with positions from DE440, [section 1.11](01-models.md#111-the-ephemeris-model) |

The function `choices(own)` returns for each key the reason if the model is not applicable to a trajectory. The result of `refine` contains the states (`x`), the distance from the given trajectory (`km`), the largest position defect before and after the computation (`before_km`, `gap_km`) and the manoeuvres. The method `trajectory()` returns the result in a form that can be written to a file, transformed to another frame or refined again.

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

## Sources

1. G. Gómez, J. Llibre, R. Martínez and C. Simó, *Dynamics and Mission Design Near Libration Points, Vol. I: Fundamentals: The Case of Collinear Libration Points*, World Scientific (2001).
2. J. S. Parker and R. L. Anderson, *Low-Energy Lunar Trajectory Design*, JPL Deep Space Communications and Navigation Series (2013).
3. D. J. Dichmann, R. Lebois and J. P. Carrico, *Dynamics of orbits near 3:1 resonance in the Earth–Moon system*, Journal of the Astronautical Sciences 60, 51–86 (2013).
4. K. R. Meyer and D. C. Offin, *Introduction to Hamiltonian Dynamical Systems and the N-Body Problem*, 3rd ed., Springer (2017).
5. D. J. Grebow, *Generating Periodic Orbits in the Circular Restricted Three-Body Problem with Applications to Lunar South Pole Coverage*, MS thesis, Purdue University (2006).
6. T. M. Vaquero Escribano, *Spacecraft Transfer Trajectory Design Exploiting Resonant Orbits in Multi-Body Environments*, PhD thesis, Purdue University (2013).
7. S. D. Ross and M. Roberts-Tsoukkas, *Stable low-energy prograde Earth–Moon cycler orbits*, AAS 25-621 (2025).
8. T. A. Pavlak, *Trajectory Design and Orbit Maintenance Strategies in Multi-Body Dynamical Regimes*, PhD thesis, Purdue University (2013).
9. K. C. Howell, *Three-dimensional, periodic, 'halo' orbits*, Celestial Mechanics 32, 53–71 (1984). Only the abstract was used.
10. E. J. Doedel, R. C. Paffenroth, H. B. Keller, D. J. Dichmann, J. Galán-Vioque and A. Vanderbauwhede, *Computation of periodic solutions of conservative systems with application to the 3-body problem*, International Journal of Bifurcation and Chaos 13, 1353–1381 (2003).
11. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Dynamical Systems, the Three-Body Problem and Space Mission Design*, version of October 2022.
12. E. M. Zimovan-Spreen, K. C. Howell and D. C. Davis, *Near rectilinear halo orbits and nearby higher-period dynamical structures: orbital stability and resonance properties*, Celestial Mechanics and Dynamical Astronomy 132, 28 (2020).
13. G. Gómez, J. Llibre, R. Martínez and C. Simó, *Dynamics and Mission Design Near Libration Points, Vol. II: Fundamentals: The Case of Triangular Libration Points*, World Scientific (2001).
14. R. A. Broucke, *Periodic Orbits in the Restricted Three-Body Problem with Earth–Moon Masses*, Technical Report 32-1168, Jet Propulsion Laboratory (1968).
15. N. Bosanac, *Leveraging Natural Dynamical Structures to Explore Multi-Body Systems*, PhD thesis, Purdue University (2016).
16. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014).
17. R. L. Anderson, S. Campagnola and G. Lantoine, *Broad search for unstable resonant orbits in the planar circular restricted three-body problem*, Celestial Mechanics and Dynamical Astronomy 124, 177–199 (2016).
18. M. Gupta, *Navigating Chaos: Resonant Orbits for Sustaining Cislunar Operations*, PhD thesis, Purdue University (2024).
19. C. D. Murray and S. F. Dermott, *Solar System Dynamics*, Cambridge University Press (2000).
20. V. Muralidharan, *Stretching Directions in Cislunar Space: Stationkeeping and an Application to Transfer Trajectory Design*, PhD thesis, Purdue University (2021).
21. D. A. Dei Tos and F. Topputo, *Trajectory refinement of three-body orbits in the real solar system model*, Advances in Space Research 59, 2117–2132 (2017).
22. B. Park and K. C. Howell, *Assessment of dynamical models for transitioning from the Circular Restricted Three-Body Problem to an ephemeris model with applications*, Celestial Mechanics and Dynamical Astronomy 136, 6 (2024).
23. R. R. Sanaga, B. Park and K. C. Howell, *Systematic numerical transitions of cislunar trajectories across dynamical models*, The Journal of the Astronautical Sciences 73, 10 (2026).
24. B. Park and K. C. Howell, *Characterization of Earth–Moon L2 halo analogs in an ephemeris model using the elliptic restricted three-body problem*, Advances in Space Research 75, 5078–5109 (2025).
25. N. Bradley and R. P. Russell, *A continuation method for converting trajectories from patched conics to full gravity models*, The Journal of the Astronautical Sciences 61, 227–254 (2014).
26. K. F. Wakker, *Fundamentals of Astrodynamics*, Delft University of Technology (2015).
27. C. T. Campana and F. Topputo, *Ephemeris refinement of low-energy Earth–Moon transfers via an astrodynamic model chain*, Acta Astronautica 232, 271–282 (2025).
28. E. J. Doedel, V. A. Romanov, R. C. Paffenroth, H. B. Keller, D. J. Dichmann, J. Galán-Vioque and A. Vanderbauwhede, *Elemental periodic orbits associated with the libration points in the circular restricted 3-body problem*, International Journal of Bifurcation and Chaos 17, 2625–2677 (2007).
29. D. C. Folta, N. Bosanac, D. Guzzetti and K. C. Howell, *An Earth–Moon system trajectory design reference catalog*, Acta Astronautica 110, 341–353 (2015).
30. G. Gómez, J. Masdemont and C. Simó, *Quasihalo orbits associated with libration points*, The Journal of the Astronautical Sciences 46, 135–176 (1998).
