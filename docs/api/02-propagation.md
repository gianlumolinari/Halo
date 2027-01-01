# 2. Propagation, derivatives and events

Almost every method of this guide relies on three operations: the computation of the state at a later time from the state at an initial time, the computation of its derivatives with respect to the initial state, and the location of the instant at which a trajectory satisfies a given condition. This chapter describes these operations, which are called propagation, variation and event location. It also covers the closed-form solution of the two-body problem, integration by Taylor series, symplectic integrators and the propagation of uncertainty. The modules are [`propagate`](../../src/halo/propagate.py), [`kepler_stm`](../../src/halo/kepler_stm.py), [`steppers`](../../src/halo/steppers.py), [`integrators`](../../src/halo/integrators.py) and [`analysis`](../../src/halo/analysis.py). The numbers in square brackets refer to the sources at the end.

**Contents**

- [2.1 Numerical integration of one and of many trajectories](#21-numerical-integration-of-one-and-of-many-trajectories)
- [2.2 The state transition matrix](#22-the-state-transition-matrix)
- [2.3 Event location](#23-event-location)
- [2.4 Two-body propagation in closed form](#24-two-body-propagation-in-closed-form)
- [2.5 Taylor-series integration](#25-taylor-series-integration)
- [2.6 Symplectic integrators](#26-symplectic-integrators)
- [2.7 Further integrators for verification](#27-further-integrators-for-verification)
- [2.8 Propagation of uncertainty and sensitivity to initial conditions](#28-propagation-of-uncertainty-and-sensitivity-to-initial-conditions)
- [Sources](#sources)

## 2.1 Numerical integration of one and of many trajectories

The motion in every model of [chapter 1](01-models.md) is described by a first-order differential equation $\dot x = f(t, x)$, where $x = (r, v)$ is the state, consisting of position and velocity, and $f$ is the vector field of the model. Together with an initial state it defines an initial value problem. The function `propagate(model, x0, t0, tf)` solves this problem numerically from the initial state $x_0$ at the initial epoch $t_0$ to the final epoch $t_f$, which may be later or earlier than $t_0$. All quantities are expressed in the units of the model.

The integrator is the explicit Runge–Kutta method of order 8 of Dormand and Prince, which has twelve stages. In the general form of explicit Runge–Kutta methods ([3], equations 1.101, 1.102 and 1.104), one step of length $h$ from the state $x$ at the epoch $t$ is

```math
k_i = f\!\left( t + c_i h,\; x + h \sum_{j < i} a_{ij} k_j \right), \qquad
x_{\mathrm{new}} = x + h \sum_{i=1}^{12} b_i k_i ,
\qquad\text{(2.1)}
```

with the constant coefficients $a_{ij}$, $b_i$ and $c_i$ of the method.

**Step-size control.** Two further linear combinations of the same $k_i$ provide estimates $e_5$ and $e_3$ of the error per unit of time. Each component of the two estimates is divided by the tolerance $s_c = \texttt{atol} + \texttt{rtol} \max(\lvert x \rvert, \lvert x_{\mathrm{new}} \rvert)$ of the same component. The scaled estimates are then combined into a single error measure, from which the length of the next step follows,

```math
\mathrm{err} = h\, \frac{\lVert e_5 \rVert^2}{\sqrt{n \left( \lVert e_5 \rVert^2 + 0.01\, \lVert e_3 \rVert^2 \right)}},
\qquad
h_{\mathrm{new}} = h \cdot \min\!\left( 10,\; \max\!\left( 0.2,\; 0.9\, \mathrm{err}^{-1/8} \right) \right),
\qquad\text{(2.2)}
```

where $n$ is the number of components, $\lVert \cdot \rVert$ is the Euclidean norm, and $h$ denotes the magnitude of the step. A step with $\mathrm{err} < 1$ is accepted. Otherwise it is repeated with the smaller length $h_{\mathrm{new}}$, and the step that follows a repeated one is not lengthened.

The coefficients, the error measure and the safety factor 0.9 are those of the Fortran program `dop853.f` of E. Hairer and G. Wanner [1]. That program restricts the ratio of consecutive step lengths to the interval from 0.333 to 6 by default. The wider limits 0.2 and 10 in (2.2) are those of the class `DOP853` of SciPy [2], from whose table the coefficients were generated. The implementation in [`md_integrator.f90`](../../fortran/md_integrator.f90) is independent of both programs. It adds the increments with compensated summation, which reduces the accumulation of rounding errors over long arcs.

| Argument | Meaning |
| --- | --- |
| `stm=True` | the state transition matrix is integrated together with the state, section 2.2 |
| `events=[…]` | functions whose zeros are located along the trajectory, section 2.3 |
| `t_eval` | epochs at which the state is returned; if it is omitted, the state is returned at every step |
| `rtol`, `atol` | relative and absolute tolerance, $10^{-12}$ by default, in the units of the model |
| `hmax` | upper bound of the step length, 0 for no bound |
| `stm0` | initial value of the matrix, if it differs from the identity |

The function returns a `Solution` with the epochs `t` and the states `x` (one state per row), the final epoch and state `tf` and `xf`, the matrix `stm`, the list `events`, and an integer `status`. The status is 0 if $t_f$ was reached, 1 if a terminal event ended the propagation, and negative if the integration failed.

**Many trajectories.** The function `propagate_batch(model, X0, t0, tf)` propagates many independent initial states in parallel on all processor cores. It returns only the final states, the state transition matrices and the events. The computation of maps, manifolds and searches is based on this function.

```python
import numpy as np
from halo.models import CR3BP
from halo.propagate import propagate, propagate_batch

m = CR3BP.system("earth-moon")
x0 = np.array([1.12, 0.0, 0.02, 0.0, 0.18, 0.0])
one = propagate(m, x0, 0.0, 3.0, t_eval=np.linspace(0, 3, 7))
print("states at seven times", one.x.shape, "evaluations of f", one.nfev)
many = propagate_batch(m, x0 + 1e-6 * np.eye(6), 0.0, 3.0)
print("six neighbours, all reached the end:", bool((many.status == 0).all()))
```

## 2.2 The state transition matrix

The state transition matrix describes to first order how the propagated state depends on the initial state. It is required for differential correction, for the stability analysis of periodic orbits and for the propagation of covariances. Let $\varphi(t; t_0, x_0)$ denote the state at the epoch $t$ of the solution with the initial state $x_0$ at the epoch $t_0$. The state transition matrix is the derivative ([4], section 4.2)

```math
\Phi(t, t_0) = \frac{\partial \varphi(t; t_0, x_0)}{\partial x_0} .
\qquad\text{(2.3)}
```

To first order, a displacement $\delta x_0$ of the initial state causes the displacement $\Phi(t, t_0)\thinspace \delta x_0$ at the epoch $t$ ([4], equation 4.2.3).

**Theorem 2.1 (variational equations).** *Let $`f`$ be smooth along the solution, and let $`A = \partial f/\partial x`$ be the Jacobian matrix (1.1). Then $`\Phi`$ is the solution of the initial value problem*

```math
\dot\Phi = A(t, \varphi(t))\, \Phi, \qquad \Phi(t_0, t_0) = I .
\qquad\text{(2.4)}
```

*Proof.* The proof is that of [4], equation 4.2.5. The identity $\partial\varphi/\partial t = f(t, \varphi)$ is differentiated with respect to $x_0$. Since $f$ is smooth away from the centres of the attracting bodies, the order of the two derivatives can be exchanged, and the right-hand side becomes $(\partial f/\partial x)(\partial\varphi/\partial x_0)$. The initial condition follows from $\varphi(t_0; t_0, x_0) = x_0$. ∎

The 36 scalar equations (2.4) are integrated together with the six equations of the state, as described in section 4.2 of [4], and all 42 components enter the error measure (2.2). Since the solution of (2.4) is unique, the matrices of consecutive arcs satisfy $\Phi(t_2, t_0) = \Phi(t_2, t_1)\thinspace \Phi(t_1, t_0)$; compare [6], equations 9.37 and 9.40.

**Theorem 2.2.** *If the vector field does not depend explicitly on time, then $`\Phi(t, t_0)\thinspace f(x_0) = f(\varphi(t))`$.*

*Proof.* The function $w(t) = f(\varphi(t))$ is the time derivative of the solution. Differentiating $\dot\varphi = f(\varphi)$ with respect to time shows that it satisfies the variational equation $\dot w = A w$ with the initial value $w(t_0) = f(x_0)$. The function $\Phi(t, t_0)\thinspace f(x_0)$ satisfies the same linear equation with the same initial value, and the two are equal because the solution is unique. ∎ The argument is the one by which [4], section 4.3, and [5], lemma 6.4.2, show that $f(x_0)$ is an eigenvector of the monodromy matrix of a periodic orbit. They state the result after one full period.

A further identity holds for the models of [chapter 1](01-models.md) whose acceleration is, apart from the Coriolis term, the gradient of a scalar function. In these models the block $G$ of the Jacobian matrix is symmetric. The block $H$ equals $-2K$ in a rotating frame, with the matrix $K$ of (1.5), and is zero in an inertial frame. The only exception is the solar radiation pressure with the shadow of a body ([section 1.13](01-models.md#113-solar-radiation-pressure-and-shadow)), which is not the gradient of a function.

**Theorem 2.3 (symplecticity).** *Let the block $`G`$ of the Jacobian matrix be symmetric, and let*

```math
\Lambda = \begin{pmatrix} 2K & I \\ -I & 0 \end{pmatrix}
\quad\text{in a rotating frame } (H = -2K), \qquad
\Lambda = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}
\quad\text{in an inertial frame } (H = 0).
\qquad\text{(2.5)}
```

*Then $`\Phi^{\mathsf T} \Lambda \Phi = \Lambda`$. Consequently $`\det\Phi = 1`$ and $`\Phi^{-1} = \Lambda^{-1} \Phi^{\mathsf T} \Lambda`$.*

*Proof.* The time derivative of $\Phi^{\mathsf T} \Lambda \Phi$ is $\Phi^{\mathsf T}(A^{\mathsf T}\Lambda + \Lambda A)\Phi$ by (2.4). With $G^{\mathsf T} = G$ and $K^{\mathsf T} = -K$ the two terms in the bracket are

```math
A^{\mathsf T}\Lambda = \begin{pmatrix} 0 & G \\ I & 2K \end{pmatrix} \begin{pmatrix} 2K & I \\ -I & 0 \end{pmatrix} = \begin{pmatrix} -G & 0 \\ 0 & I \end{pmatrix},
\qquad
\Lambda A = \begin{pmatrix} 2K & I \\ -I & 0 \end{pmatrix} \begin{pmatrix} 0 & I \\ G & -2K \end{pmatrix} = \begin{pmatrix} G & 0 \\ 0 & -I \end{pmatrix}.
\qquad\text{(2.6)}
```

Their sum is zero, and therefore $\Phi^{\mathsf T}\Lambda\Phi$ retains its initial value $\Lambda$. The same calculation with $K = 0$ proves the second case. Taking determinants gives $(\det\Phi)^2 = 1$, and $\det\Phi = 1$ follows because the determinant is continuous and equal to 1 at $t_0$. ∎

In the inertial frame this is the symplectic property of the state transition matrix in [6], equations 9.41 to 9.44. For general linear Hamiltonian systems it is theorem 2.1.3 of [5], stated for canonical variables with the matrix $J$ that has the blocks $0, I, -I, 0$. In the rotating frame the canonical momentum is $p = v + K r$ ([4], equation 2.3.11). With the linear map $(r, p) = P\thinspace (r, v)$ one obtains $P^{\mathsf T} J P = \Lambda$, so the matrix (2.5) expresses the same property in position and velocity.

Theorem 2.3 yields the inverse of $\Phi$ by multiplication with constant matrices. No linear system has to be solved, which is relevant for orbits along which small errors grow by a factor of the order of 1000 per revolution. The theorem also implies that the eigenvalues of the monodromy matrix of a periodic orbit occur in reciprocal pairs, see [section 3.4](03-periodic-orbits.md#34-stability).

```python
import numpy as np
from halo.models import CR3BP
from halo.propagate import propagate

m = CR3BP.system("earth-moon")
x0 = np.array([1.12, 0.0, 0.02, 0.0, 0.18, 0.0])
s = propagate(m, x0, 0.0, 3.0, stm=True)
K = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
L = np.block([[2 * K, np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
print("largest element of the matrix", abs(s.stm).max())
print("Theorem 2.2:", np.linalg.norm(s.stm @ m.f(0, x0) - m.f(0, s.xf)))
print("Theorem 2.3:", abs(s.stm.T @ L @ s.stm - L).max())
```

## 2.3 Event location

An event is a zero of a scalar function $g(t, x)$ along the trajectory. Events are used to compute crossings of a Poincaré section, periapsis passages and impacts. Four types of functions are available:

| Constructor | Function | Use |
| --- | --- | --- |
| `section(component, value)` | $g = x_k - \text{value}$ | crossing of a coordinate plane in the space of states |
| `plane(normal, offset)` | $g = n \cdot r - d$ | crossing of a plane with the normal $n$ at the offset $d$; a normal with six components defines a plane in the space of states |
| `apsis(center)` | $g = (r - r_c) \cdot (v - v_c)$ | extrema of the distance from the centre: periapsis and apoapsis passages |
| `range_event(center, radius)` | $g = \lvert r - r_c \rvert - R$ | crossing of a sphere of radius $R$, for example an impact |

The centre has the position $r_c$ and the velocity $v_c$. It is either a fixed point or, if `slot` and `body` are given, a body of an ephemeris model.

The argument `direction` selects the sign of the crossing. With `direction=1` only the zeros at which $g$ increases are reported, with `-1` those at which it decreases, and with `0` both. The sense refers to the direction of the integration. For `apsis` the function $g$ is half the derivative of the squared distance, so `direction=1` selects periapsis passages in a forward propagation and apoapsis passages in a backward propagation. With `terminal=k` the propagation ends at the $k$-th zero.

**Location of a zero.** The Dormand–Prince method provides, with three additional evaluations of $f$, an interpolating polynomial of degree 7 in the time for the state within a step ([1], [2]). If $g$ has opposite signs at the two ends of a step, its zero is located on this polynomial with Brent's method, without further integration.

Two limitations follow from this procedure. If $g$ has two zeros within one step, its signs at the ends are equal and both zeros are missed; a sufficiently small bound `hmax` prevents this. Furthermore, if the initial state lies exactly on the surface $g = 0$, the initial state itself is not reported as an event.

```python
import numpy as np
from halo.models import CR3BP
from halo.propagate import apsis, propagate, range_event, section

m = CR3BP.system("earth-moon")
moon = m.primary_positions()[1]
x0 = np.array([1.12, 0.0, 0.02, 0.0, 0.18, 0.0])
s = propagate(m, x0, 0.0, 10.0, events=[
    section(1, 0.0, name="y = 0"),
    apsis(moon, direction=1, name="closest to the Moon"),
    range_event(moon, m.primary_radii_lu()[1], terminal=1, name="impact")])
for e in s.events[:5]:
    print(f"{e.t * m.tstar / 86400:7.3f} d  {e.name:20s} {np.linalg.norm(e.x[:3] - moon) * m.lstar:10.0f} km from the Moon")
```

## 2.4 Two-body propagation in closed form

For the two-body problem the integration over many steps can be replaced by the solution of one scalar equation, which has no truncation error. The formulation with universal variables, which is implemented in `propagate.kepler(r0, v0, dt, mu)`, applies to elliptic, parabolic and hyperbolic orbits alike. It follows sections 4.5 and 4.6 of Battin [6], with $\mu_0$ for the gravitational parameter of the central body, $\vec r$ and $\vec v$ for the position and velocity vectors, and $r = \lvert \vec r\thinspace \rvert$.

**The universal variable.** The time is replaced by the universal variable $\chi$, defined by $d\chi/dt = \sqrt{\mu_0}/r$, and a prime denotes the derivative $d/d\chi$. Let $\alpha = 2/r - \lvert \vec v\thinspace \rvert^2/\mu_0$, which is the inverse of the semi-major axis and is constant by (1.3), and let $\sigma = \vec r \cdot \vec v/\sqrt{\mu_0}$. Then ([6], equations 4.71 to 4.73)

```math
r' = \sigma, \qquad \sigma' = \frac{r}{\mu_0}\left( \lvert \vec v\, \rvert^2 - \frac{\mu_0}{r} \right) = 1 - \alpha r .
\qquad\text{(2.7)}
```

Hence $r'' + \alpha r = 1$, which is a linear differential equation with constant coefficients. Its solutions are expressed by the universal functions ([6], equations 4.75 to 4.78)

```math
U_n(\chi, \alpha) = \chi^n \sum_{j \ge 0} \frac{(-\alpha\chi^2)^j}{(n + 2j)!}, \qquad
U_n' = U_{n-1}, \quad U_0' = -\alpha U_1, \quad U_n + \alpha U_{n+2} = \frac{\chi^n}{n!} .
\qquad\text{(2.8)}
```

For $\alpha > 0$ they are combinations of trigonometric functions and powers of $\chi$, for $\alpha < 0$ of hyperbolic functions and powers, and for $\alpha = 0$ they are powers. With the initial values $r_0$ and $\sigma_0$ ([6], equations 4.82 and 4.81),

```math
r = r_0 U_0 + \sigma_0 U_1 + U_2, \qquad
\sqrt{\mu_0}\, (t - t_0) = r_0 U_1 + \sigma_0 U_2 + U_3 .
\qquad\text{(2.9)}
```

The second equation is the integral of the first, because $\sqrt{\mu_0}\thinspace dt = r\thinspace d\chi$. It is the generalised form of Kepler's equation. Its right-hand side has the derivative $r > 0$ with respect to $\chi$ and therefore increases strictly, so the solution $\chi$ for a given time is unique. `propagate.kepler` computes it with Newton's method, safeguarded by an interval that contains the root and is reduced at every iteration. `kepler_stm.kepler_stm` uses an iteration of Laguerre's type, which also requires the second derivative.

**The state.** The position vector satisfies a similar equation. Differentiating $\vec r\thinspace ' = (r/\sqrt{\mu_0})\thinspace \vec v$ with respect to $\chi$ gives ([6], section 4.5)

```math
\vec r\,'' = \frac{\sigma}{\sqrt{\mu_0}} \vec v - \frac{\vec r}{r} = -\alpha\, \vec r - \vec e, \qquad
\vec e = \left( \frac1r - \alpha \right) \vec r - \frac{\sigma}{\sqrt{\mu_0}}\, \vec v .
\qquad\text{(2.10)}
```

The vector $\vec e$ is the eccentricity vector, a constant of the motion. Its form in (2.10) follows from the definition $\mu_0 \vec e = \vec v \times (\vec r \times \vec v) - (\mu_0/r)\thinspace \vec r$ ([6], equation 3.14) by expanding the vector product and inserting $\alpha$ and $\sigma$. The solution of (2.10) is $\vec r = \vec r_0 U_0 + (r_0/\sqrt{\mu_0})\thinspace \vec v_0 U_1 - \vec e\thinspace U_2$. If $\vec e$ is evaluated at the initial epoch and the terms are collected with (2.8) and (2.9), the state takes the form

```math
\vec r = f\, \vec r_0 + g\, \vec v_0, \qquad \vec v = \dot f\, \vec r_0 + \dot g\, \vec v_0,
\qquad\text{(2.11)}
```

with the Lagrange coefficients ([6], equations 9.68 and 9.69)

```math
f = 1 - \frac{U_2}{r_0}, \qquad g = t - t_0 - \frac{U_3}{\sqrt{\mu_0}}, \qquad
\dot f = -\frac{\sqrt{\mu_0}\, U_1}{r\, r_0}, \qquad \dot g = 1 - \frac{U_2}{r} .
\qquad\text{(2.12)}
```

**The derivatives.** `kepler_stm.kepler_stm(r0, v0, dt, mu)` returns the final position and velocity and the matrix $\Phi$, computed from the exact derivatives of (2.12). Battin gives the state transition matrix of the two-body problem in closed form in section 9.7 of [6]. The calculation requires the derivatives of $U_n$ with respect to $\alpha$ ([6], section 9.7),

```math
\frac{\partial U_n}{\partial\alpha} = \tfrac12 \left( n\, U_{n+2} - \chi\, U_{n+1} \right),
\qquad\text{(2.13)}
```

and the variation of $\chi$ at a fixed time, which is obtained by differentiating the second equation of (2.9).

*Proof of (2.13).* The two sides are compared as power series in $\alpha$. By (2.8) the coefficient of $\alpha^j$ on the left is $(-1)^{j+1}(j + 1)\chi^{n+2j+2}/(n + 2j + 2)!$. On the right it is $\frac12(-1)^j\chi^{n+2j+2}\thinspace [\thinspace n - (n + 2j + 2)\thinspace ]/(n + 2j + 2)!$, which is the same expression. ∎

```python
import numpy as np
from halo.kepler_stm import kepler_stm
from halo.models import TwoBody
from halo.propagate import propagate

mu = 398600.4355
r0, v0 = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 9.0, 3.0])
r, v, Phi = kepler_stm(r0, v0, 20000.0, mu)
s = propagate(TwoBody(mu, center="EARTH"), np.r_[r0, v0], 0.0, 20000.0, stm=True, atol=1e-10)
print("difference from the integration [km]", np.linalg.norm(r - s.xf[:3]))
print("relative difference of the matrices", abs(Phi - s.stm).max() / abs(Phi).max())
```

## 2.5 Taylor-series integration

The accuracy of a numerical solution can be assessed by comparison with a method of a different kind. For this purpose the function `propagate_taylor(model, x0, t0, tf, eps=1e-16, stm=False)` integrates the two-body problem and the CR3BP with Taylor series of high order. The method is independent of the Runge–Kutta method of section 2.1 and has a smaller error on long arcs. In tests with Earth–Moon arcs its computing time was at most about that of section 2.1 for the state alone, and about one and a half times as long with `stm=True`.

**The coefficients.** Within a step the solution is represented by the series $`x(t + h) = \sum x_k h^k`$. Its coefficients follow from the differential equation by the recursion $`x_{k+1} = [f(x)]_k/(k + 1)`$, where $`[\thinspace \cdot\thinspace ]_k`$ denotes the coefficient of $`h^k`$. The coefficients of $`f`$ are obtained from two rules of automatic differentiation ([7], proposition 2.1). A product $`u = pq`$ has the coefficients $`u_k = \sum_{j=0}^{k} p_j q_{k-j}`$. A power $`u = s^\gamma`$ has the coefficients

```math
u_k = \frac{1}{k\, s_0} \sum_{j=0}^{k-1} \left[ \gamma (k - j) - j \right] s_{k-j}\, u_j ,
\qquad\text{(2.14)}
```

which follow by comparing the coefficients of $h^{k-1}$ in $s\dot u = \gamma\dot s u$. With $\gamma = -\frac32$ and the squared distance $s$ from an attracting body, (2.14) yields the series of the gravitational attraction of that body.

**Order and step length.** Let $\varepsilon$ be the tolerance `eps` and $\lVert \cdot \rVert$ the largest absolute component. The order $p$ and the step length $h$ are ([7], equations 8 to 12)

```math
p = \left\lceil -\tfrac12 \ln\varepsilon \right\rceil + 1, \qquad
h = e^{-2} \min\!\left( \lVert x_{p-1} \rVert^{-1/(p-1)},\; \lVert x_p \rVert^{-1/p} \right).
\qquad\text{(2.15)}
```

If the largest component of the state exceeds 1, the coefficients $x_{p-1}$ and $x_p$ are divided by it before the norms are taken, so that $\varepsilon$ acts as a relative tolerance. The order is restricted to the range from 4 to 60.

*Derivation* ([7], proposition 3.1). Let the series have the radius of convergence $\varrho_c$ and coefficients of the magnitude $M \varrho_c^{-k}$. The error of a step of order $p$ is approximately $M (h/\varrho_c)^{p+1}$, and it equals $\varepsilon$ for $h = \varrho_c\thinspace (\varepsilon/M)^{1/(p+1)}$. The recursions up to the order $p$ require a number of operations proportional to $(p + 1)^2$, so the work per unit of time is proportional to $(p + 1)^2/h$. The logarithm of this ratio is $2\ln(p + 1) - \frac{1}{p + 1}\ln(\varepsilon/M)$ up to a constant. It has its minimum at $p + 1 = -\frac12\ln(\varepsilon/M)$, where $(\varepsilon/M)^{1/(p+1)} = e^{-2}$ and therefore $h = \varrho_c/e^2$. ∎

The implemented order follows equation 8 of [7]. It is obtained with $M = 1$ and is two units larger than the optimum of the derivation. The radius $\varrho_c$ is estimated from the last two coefficients of the series. The software of [7] (section 4.3.1) and the implementation of Biscani and Izzo ([8], equation 15) multiply $h$ by the additional safety factor $\exp(-0.7/(p - 1))$, which is not applied here.

## 2.6 Symplectic integrators

The integrators of sections 2.1 and 2.5 conserve the Jacobi constant only to the extent that their truncation and rounding errors are small. The derivative of the map of one step of a symplectic integrator satisfies the relation of Theorem 2.3 for every step length, apart from rounding errors. Such a map is the exact flow of a slightly perturbed Hamiltonian system, and for this reason the truncation error causes no secular change of the energy error ([9], section 1). The module `steppers` implements both types of integrators for comparison.

**The Hamiltonian.** Let $q$ be the position relative to the larger primary and $p = \dot q + Kq$ the velocity in the inertial frame, expressed in the axes of the rotating frame. The equations of motion of the CR3BP follow from the Hamiltonian

```math
H(q, p) = \tfrac12 \lvert p \rvert^2 - (q_x p_y - q_y p_x) - \frac{1 - \mu}{\lvert q \rvert} - \frac{\mu}{\lvert q - e_x \rvert} + \mu\, q_x
\qquad\text{(2.16)}
```

by $\dot q = \partial H/\partial p$ and $\dot p = -\partial H/\partial q$. Here $\mu$ is the mass parameter and $e_x$ the unit vector from the larger to the smaller primary. Equation (2.16) is obtained from the Hamiltonian relative to the barycentre ([4], equation 2.3.11) by the translation of the origin to the larger primary, $x = q_x - \mu$. The last term represents the acceleration of the new origin by the smaller primary. Constant terms are omitted.

The Jacobi constant is $C = \mu^2 - 2H$. *Proof.* From $p = \dot q + K q$ it follows that $\frac12\lvert p \rvert^2 - (q_x p_y - q_y p_x) = \frac12\lvert\dot q\rvert^2 - \frac12(q_x^2 + q_y^2)$. With $x = q_x - \mu$ one has $q_x^2 + q_y^2 = x^2 + y^2 + 2\mu q_x - \mu^2$. Inserting both into (2.16) and comparing with (1.10) gives $2H = \lvert\dot q\rvert^2 - 2\Omega + \mu^2$, and the statement follows from (1.14). ∎

**Splitting.** The Hamiltonian is the sum of two parts whose equations of motion have elementary solutions. The first two terms of (2.16) generate the *drift*, a uniform rectilinear motion in the inertial frame. The remaining terms depend on $q$ only and generate the *kick*, a change of $p$ at fixed $q$ that is proportional to the time. The flow of a Hamiltonian system is symplectic ([5], theorem 2.6.2), and the composition of symplectic maps is symplectic ([5], section 2.6). If $D_h$ and $S_h$ denote the drift and the kick over the time $h$, the leapfrog step

```math
L_h = D_{h/2} \circ S_h \circ D_{h/2}
\qquad\text{(2.17)}
```

has the order 2 ([9], equation 3.3; [10], proposition 6). It is symmetric with respect to time reversal, $L_{-h} \circ L_h = 1$ ([9], equation 3.4).

**Theorem 2.4.** *The composition $`L_{w_1 h} \circ L_{w_0 h} \circ L_{w_1 h}`$ has the order 4 if*

```math
2 w_1 + w_0 = 1, \quad 2 w_1^3 + w_0^3 = 0
\quad\Longrightarrow\quad
w_1 = \frac{1}{2 - 2^{1/3}}, \quad w_0 = 1 - 2 w_1 .
\qquad\text{(2.18)}
```

*Proof.* The proof is that of [9], equations 4.1 to 4.6; the result is also proposition 7 of [10] for $n = 1$. By the formula of Baker, Campbell and Hausdorff ([9], equation 3.1) a product of exact flows is, as a formal series in $h$, the exact flow of a modified Hamiltonian. For a symmetric method the exponent $hH + h^3 H_2 + \dots$ contains only odd powers of $h$, since it has to change its sign with $h$. In the composition the exponents of the three steps add up to $(2w_1 + w_0) h H + (2w_1^3 + w_0^3) h^3 H_2$ and terms with commutators. The commutators of two terms proportional to $hH$ vanish. Those of $hH$ with $h^3 H_2$ are proportional to $h^4$ and cancel, because the composition is symmetric as well and its exponent contains only odd powers of $h$. All other commutators are at least of the order $h^5$. The first condition of (2.18) preserves the length of the time step, and the second eliminates the term $h^3 H_2$, so that the local error is of the order $h^5$. ∎

The following methods are available. The last column gives the number of evaluations of the gravitational acceleration per step.

| Key | Method | Order | Evaluations per step |
| --- | --- | --- | --- |
| `euler`, `symplectic_euler` | explicit Euler method and symplectic Euler method, for comparison | 1 | 1 |
| `leapfrog` | equation (2.17) | 2 | 1 |
| `rk4` | classical Runge–Kutta method, not symplectic | 4 | 4 |
| `yoshida4`, `yoshida6` | equation (2.18), and a symmetric composition of seven leapfrog steps | 4, 6 | 3, 7 |
| `kahan_li8` | a symmetric composition of 17 leapfrog steps | 8 | 17 |
| `wisdom_holman` | splitting into the Kepler motion about the larger primary and the perturbation by the smaller one | 2 | 1 |
| `dop853` | section 2.1, not symplectic | 8 | adaptive |

The coefficients of `yoshida6` are those of solution A in Table 1 of [9]. The coefficients of `kahan_li8` are the set `s17odr8a` of Kahan and Li [11], read from the file distributed by the authors at <https://netlib.org/ode/composition.txt>. The order of both methods is verified numerically in `tests/test_steppers.py` by halving the step length.

The method `wisdom_holman` is the symplectic map of Wisdom and Holman ([12], equations 4 and 18) in its second-order form, called there the generalised leapfrog (section 6). The drift is the Kepler motion about the larger primary. The kick contains the direct attraction of the smaller primary and the indirect term $\mu\thinspace q_x$ of (2.16).

**Implementation.** The function `steppers.run(problem, key, revolutions, evaluations)` integrates a `Problem` with a fixed number of evaluations per revolution. `steppers.position_error` compares the result with a reference solution, which is Kepler's equation for two bodies and the Taylor series of section 2.5 for the CR3BP. `steppers.one_step` evaluates the map of a single step, so that its derivative can be tested against Theorem 2.3.

```python
from halo import steppers

problem = steppers.kepler(e=0.3)
for key in ("leapfrog", "yoshida4", "rk4"):
    coarse, fine = (steppers.run(problem, key, revolutions=10, evaluations=n).energy_error.max() for n in (600, 1200))
    print(f"{steppers.METHODS[key].name:28s} the energy error falls by {coarse / fine:6.1f} when the step is halved")
```

## 2.7 Further integrators for verification

Further methods of integration are available for the verification of results. They are written in Python, accept any function $f(t, x)$ or any model, and are slower than the compiled integrators.

| Name | Method |
| --- | --- |
| `integrators.rkf78(f, t0, x0, tf)` | Runge–Kutta method of orders 7 and 8 of Fehlberg [13] with 13 evaluations per step |
| `integrators.abm(f, t0, x0, tf, h=…, order=10)` | Adams–Bashforth–Moulton method with a fixed step length, in the sequence predict, evaluate, correct, evaluate |
| `integrators.abm_adaptive(f, t0, x0, tf)` | the same with variable step length and order |

An Adams method approximates $f$ along the preceding steps by the polynomial that interpolates its stored values, and integrates this polynomial over the next step ([14], equations 1 to 13),

```math
x_{n+1} = x_n + h \sum_j w_j f_{n-j}, \qquad w_j = \int_0^1 \ell_j(s)\, ds .
\qquad\text{(2.19)}
```

Here $s = (t - t_n)/h$ is the time in units of the step, and $\ell_j$ is the Lagrange polynomial that equals 1 at the node $j$ and 0 at all other nodes. If the new point $t_{n+1}$ is not one of the nodes, (2.19) is the Adams–Bashforth predictor. If it is, (2.19) is the Adams–Moulton corrector. The nodes may be unequally spaced. `integrators.adams_weights(nodes)` computes the weights $w_j$ for arbitrary nodes by Gauss–Legendre quadrature, which is exact for these polynomials apart from rounding errors.

## 2.8 Propagation of uncertainty and sensitivity to initial conditions

The initial state of a spacecraft is known only with a finite accuracy. Its uncertainty is described by a covariance matrix, and the question arises how this uncertainty develops along the trajectory. Two methods for the propagation of the covariance are described, followed by a scalar measure of the sensitivity to initial conditions.

**Linear covariance.** Let the initial state have the covariance matrix $P_0$. In the linear approximation $\delta x = \Phi\thinspace \delta x_0$, the covariance $P = \langle \delta x\thinspace \delta x^{\mathsf T} \rangle$ at the epoch $t$ is ([15], equation 16, without process noise)

```math
P(t) = \Phi(t, t_0)\, P_0\, \Phi(t, t_0)^{\mathsf T} .
\qquad\text{(2.20)}
```

`analysis.covariance_linear(model, x0, P0, t0, tf, times)` returns the state and $P$ at each epoch in `times`.

**Unscented transform.** If the linear approximation (2.20) is not sufficient, a set of $2n + 1$ states with $n = 6$ is propagated with the full nonlinear equations. The initial states are ([16], equation 15)

```math
x_0, \qquad x_0 \pm \sqrt{n + \lambda}\; L_i, \qquad L L^{\mathsf T} = P_0, \qquad \lambda = \alpha^2 (n + \kappa) - n ,
\qquad\text{(2.21)}
```

where $L_i$ is the $i$-th column of the Cholesky factor $L$, and $\alpha$ and $\kappa$ are scaling parameters. The mean and the covariance at the final epoch are weighted sums over the propagated states ([16], equations 16 to 18). In both sums the outer states have the weight $1/(2(n + \lambda))$. The central state has the weight $\lambda/(n + \lambda)$ in the mean and $\lambda/(n + \lambda) + 1 - \alpha^2 + \beta$ in the covariance. For a linear flow the result is equal to (2.20).

According to [16] the value $\beta = 2$ is optimal for a normal distribution, and $\alpha$ is usually small. `analysis.covariance_unscented` uses $\alpha = 1$, $\beta = 2$ and $\kappa = 0$. Then $\lambda = 0$, and all weights remain of the order of one, which avoids the amplification of integration errors by large weights.

**Finite-time Lyapunov exponent.** The largest factor by which the magnitude of a small displacement can grow until $t_0 + T$ is the largest singular value of $\Phi(t_0 + T, t_0)$. The corresponding mean exponential rate is the finite-time Lyapunov exponent ([17], equations 10 and 11; [18], equation 2)

```math
\sigma(x_0, T) = \frac{1}{\lvert T \rvert} \ln \sqrt{\lambda_{\max}\!\left( \Phi^{\mathsf T} \Phi \right)} ,
\qquad\text{(2.22)}
```

where $\lambda_{\max}$ denotes the largest eigenvalue. *Proof of the first statement.* The squared magnitude of the displacement is $\lvert \Phi\thinspace \delta x_0 \rvert^2 = \delta x_0^{\mathsf T} \Phi^{\mathsf T}\Phi\thinspace \delta x_0$. The maximum of this quadratic form over all unit vectors is the largest eigenvalue of the symmetric matrix $\Phi^{\mathsf T}\Phi$. ∎

`analysis.ftle(model, X0, t0, T)` evaluates (2.22) for the rows of `X0`, and `analysis.ftle_grid_planar` for a grid of positions in the plane of the primaries at one value of the Jacobi constant. The value depends on the units of the state, because positions and velocities enter the norm together.

```python
import numpy as np
from halo import analysis
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
x0 = np.array([1.12, 0.0, 0.02, 0.0, 0.18, 0.0])
P0 = np.diag([1.0 / m.lstar] * 3 + [1e-5 / m.vstar] * 3) ** 2       # 1 km and 1 cm/s in each direction
x, P = analysis.covariance_linear(m, x0, P0, 0.0, 1.5)[0]
mean, Pu = analysis.covariance_unscented(m, x0, P0, 0.0, 1.5)
print("largest uncertainty of the position after", round(1.5 * m.tstar / 86400, 1), "days [km]")
print("  linear   ", np.sqrt(np.linalg.eigvalsh(P[:3, :3])[-1]) * m.lstar)
print("  unscented", np.sqrt(np.linalg.eigvalsh(Pu[:3, :3])[-1]) * m.lstar)
print("rate of growth per unit of time", analysis.ftle(m, [x0], 0.0, 1.5)[0])
```

## Sources

1. E. Hairer and G. Wanner, *DOP853*, Fortran program, version of 25 April 1996, read in the copy distributed with [SciPy 1.10.0](https://raw.githubusercontent.com/scipy/scipy/v1.10.0/scipy/integrate/dop/dop853.f). The program belongs to E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary Differential Equations I*, 2nd ed., Springer (1993).†
2. SciPy, version 1.18.1, class `scipy.integrate.DOP853` with its table of coefficients.
3. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014), section 1.8.
4. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Dynamical Systems, the Three-Body Problem and Space Mission Design*, online edition, version 1.3 (2022).
5. K. R. Meyer and D. C. Offin, *Introduction to Hamiltonian Dynamical Systems and the N-Body Problem*, 3rd ed., Springer (2017).
6. R. H. Battin, *An Introduction to the Mathematics and Methods of Astrodynamics*, revised ed., AIAA (1999).
7. À. Jorba and M. Zou, *A software package for the numerical integration of ODEs by means of high-order Taylor methods*, Experimental Mathematics 14, 99–117 (2005). The numbers of equations and sections are those of the authors' [preprint of January 2004](https://www.maia.ub.edu/~angel/taylor/taylor-1.4/taylor.pdf).
8. F. Biscani and D. Izzo, *Revisiting high-order Taylor methods for astrodynamics and celestial mechanics*, arXiv:2105.00800 (2021).
9. H. Yoshida, *Construction of higher order symplectic integrators*, Physics Letters A 150, 262–268 (1990).
10. A. Bravetti, M. Seri, M. Vermeeren and F. Zadra, *Numerical integration in celestial mechanics: a case for contact geometry*, arXiv:1909.02613 (2019).
11. W. Kahan and R.-C. Li, *Composition constants for raising the orders of unconventional schemes for ordinary differential equations*, Mathematics of Computation 66, 1089–1099 (1997).† The coefficients were read in the authors' file.
12. J. Wisdom and M. Holman, *Symplectic maps for the N-body problem*, The Astronomical Journal 102, 1528–1538 (1991).
13. E. Fehlberg, *Classical fifth-, sixth-, seventh-, and eighth-order Runge–Kutta formulas with stepsize control*, NASA Technical Report R-287 (1968).†
14. A. P. Hayes, *The Adams–Bashforth–Moulton integration methods generalized to an adaptive grid*, arXiv:1104.3187 (2011).
15. Y. Luo and Z. Yang, *A review of uncertainty propagation in orbital mechanics*, Progress in Aerospace Sciences 89, 23–39 (2017).
16. E. A. Wan and R. van der Merwe, *The unscented Kalman filter for nonlinear estimation*, Proceedings of the IEEE Adaptive Systems for Signal Processing, Communications, and Control Symposium, 153–158 (2000).
17. E. S. Gawlik, J. E. Marsden, P. C. Du Toit and S. Campagnola, *Lagrangian coherent structures in the planar elliptic restricted three-body problem*, Celestial Mechanics and Dynamical Astronomy 103, 227–249 (2009).
18. C. R. Short and K. C. Howell, *Lagrangian coherent structures in various map representations for application to multi-body gravitational regimes*, Acta Astronautica 94, 592–607 (2014).

Works marked † could not be opened. They are named for credit, and the equations are cited from another source.
