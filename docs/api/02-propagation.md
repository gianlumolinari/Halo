# 2. Propagation, derivatives and events

This chapter explains how a state is carried through time, how its derivatives with respect to the initial state are obtained, and how crossings are found. The modules are [`propagate`](../../src/halo/propagate.py), [`kepler_stm`](../../src/halo/kepler_stm.py), [`steppers`](../../src/halo/steppers.py), [`integrators`](../../src/halo/integrators.py) and [`analysis`](../../src/halo/analysis.py).

**Contents**

- [2.1 One trajectory and many](#21-one-trajectory-and-many)
- [2.2 The state transition matrix](#22-the-state-transition-matrix)
- [2.3 Events](#23-events)
- [2.4 Two bodies in closed form](#24-two-bodies-in-closed-form)
- [2.5 Taylor series](#25-taylor-series)
- [2.6 Symplectic integrators](#26-symplectic-integrators)
- [2.7 Other integrators for cross-checks](#27-other-integrators-for-cross-checks)
- [2.8 Uncertainty and the growth of small differences](#28-uncertainty-and-the-growth-of-small-differences)

## 2.1 One trajectory and many

`propagate(model, x0, t0, tf)` solves $\dot x = f(t, x)$ from $t_0$ to $t_f$, forwards or backwards, with the explicit Runge–Kutta method of order 8 of Dormand and Prince. One step of length $h$ is

```math
k_i = f\!\left( t + c_i h,\; x + h \sum_{j < i} a_{ij} k_j \right), \qquad
x_{\mathrm{new}} = x + h \sum_{i=1}^{12} b_i k_i .
\qquad\text{(2.1)}
```

Two other combinations of the same $k_i$ give estimates $e_5$ and $e_3$ of the error per unit of time. Each component is divided by its tolerance $s_c = \texttt{atol} + \texttt{rtol} \max(\lvert x \rvert, \lvert x_{\mathrm{new}} \rvert)$, and the two are joined into one number,

```math
\mathrm{err} = h\, \frac{\lVert e_5 \rVert^2}{\sqrt{n \left( \lVert e_5 \rVert^2 + 0.01\, \lVert e_3 \rVert^2 \right)}},
\qquad
h_{\mathrm{new}} = h \cdot \min\!\left( 10,\; \max\!\left( 0.2,\; 0.9\, \mathrm{err}^{-1/8} \right) \right),
\qquad\text{(2.2)}
```

with $n$ the number of components. A step with $\mathrm{err} < 1$ is kept, otherwise it is repeated with the smaller $h_{\mathrm{new}}$. The coefficients and the estimate of the error are those of the public program `dop853.f` by E. Hairer and G. Wanner, which belongs to Hairer, Nørsett and Wanner, *Solving Ordinary Differential Equations I*, 2nd edition (Springer, 1993). Halo's version is written anew in Fortran ([`md_integrator.f90`](../../fortran/md_integrator.f90)), lets the step change by a factor between 0.2 and 10, and adds the increments with compensated summation, so that rounding errors do not accumulate over long arcs.

| Argument | Meaning |
| --- | --- |
| `stm=True` | also integrate the state transition matrix, section 2.2 |
| `events=[…]` | functions whose zeros are wanted, section 2.3 |
| `t_eval` | times at which the state is returned; without it the state is returned at every step |
| `rtol`, `atol` | tolerances, $10^{-12}$ by default, in the units of the model |
| `hmax` | longest step allowed, 0 for no limit |
| `stm0` | a matrix to start from instead of the identity |

The answer is a `Solution` with `t` and `x` (one state per row), the final time and state `tf` and `xf`, `stm`, `events`, and a `status`: 0 when $t_f$ was reached, 1 when an event stopped the flight, negative when the integration failed.

`propagate_batch(model, X0, t0, tf)` does the same for many initial states at once, on all processor cores. It returns only the final states, the matrices and the events. Maps, manifolds and searches use it.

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

Let $\varphi(t; t_0, x_0)$ be the state at the time $t$ of the solution that starts at $x_0$. Its derivative

```math
\Phi(t, t_0) = \frac{\partial \varphi(t; t_0, x_0)}{\partial x_0}
\qquad\text{(2.3)}
```

is the state transition matrix. To first order a change $\delta x_0$ of the start becomes $\Phi\thinspace \delta x_0$ at the time $t$.

**Theorem 2.1 (variational equations).** *$`\Phi`$ is the solution of*

```math
\dot\Phi = A(t, \varphi(t))\, \Phi, \qquad \Phi(t_0, t_0) = I .
\qquad\text{(2.4)}
```

*Proof.* Differentiate $\partial\varphi/\partial t = f(t, \varphi)$ with respect to $x_0$ and exchange the order of the derivatives, which is allowed because $f$ is smooth away from the bodies. The right-hand side becomes $(\partial f/\partial x)(\partial\varphi/\partial x_0)$. At $t = t_0$, $\varphi = x_0$. ∎

The 36 equations are integrated together with the six of the state, so the step control watches them too. From uniqueness of solutions it follows that $\Phi(t_2, t_0) = \Phi(t_2, t_1)\Phi(t_1, t_0)$.

**Theorem 2.2.** *If the model does not depend on time, then $`\Phi(t, t_0)\thinspace f(x_0) = f(\varphi(t))`$.*

*Proof.* The function $w(t) = f(\varphi(t))$ satisfies $\dot w = A w$ and $w(t_0) = f(x_0)$. So does $\Phi f(x_0)$, and the solution is unique. ∎

A second identity is specific to the models of [chapter 1](01-models.md). In them $G$ is symmetric, because the acceleration is a gradient, and $H = -2K$ or $H = 0$, with $K$ from (1.5). The only exception is sunlight with the shadow of a planet, which is not a gradient.

**Theorem 2.3 (symplecticity).** *Let*

```math
\Lambda = \begin{pmatrix} 2K & I \\ -I & 0 \end{pmatrix}
\quad\text{in turning axes,}\qquad
\Lambda = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}
\quad\text{in axes that do not turn.}
\qquad\text{(2.5)}
```

*Then $`\Phi^{\mathsf T} \Lambda \Phi = \Lambda`$. Consequently $`\det\Phi = 1`$ and $`\Phi^{-1} = \Lambda^{-1} \Phi^{\mathsf T} \Lambda`$.*

*Proof.* The time derivative of $\Phi^{\mathsf T} \Lambda \Phi$ is $\Phi^{\mathsf T}(A^{\mathsf T}\Lambda + \Lambda A)\Phi$. With $G^{\mathsf T} = G$ and $K^{\mathsf T} = -K$,

```math
A^{\mathsf T}\Lambda = \begin{pmatrix} 0 & G \\ I & 2K \end{pmatrix} \begin{pmatrix} 2K & I \\ -I & 0 \end{pmatrix} = \begin{pmatrix} -G & 0 \\ 0 & I \end{pmatrix},
\qquad
\Lambda A = \begin{pmatrix} 2K & I \\ -I & 0 \end{pmatrix} \begin{pmatrix} 0 & I \\ G & -2K \end{pmatrix} = \begin{pmatrix} G & 0 \\ 0 & -I \end{pmatrix}.
\qquad\text{(2.6)}
```

The sum is zero, so $\Phi^{\mathsf T}\Lambda\Phi$ keeps its initial value $\Lambda$. The same product with $K = 0$ proves the second case. Taking determinants gives $(\det\Phi)^2 = 1$; the determinant is 1 at the start and continuous. ∎

The inverse in Theorem 2.3 costs no elimination and loses no digits, which matters for orbits whose errors grow by a factor of a thousand per revolution. The theorem is also the reason why the eigenvalues of a periodic orbit come in reciprocal pairs, see [section 3.4](03-periodic-orbits.md#34-stability).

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

## 2.3 Events

An event is a zero of a function $g(t, x)$ along the flight. Four kinds cover the needs of the library:

| Constructor | Function | Use |
| --- | --- | --- |
| `section(component, value)` | $g = x_k - \text{value}$ | crossing of a coordinate plane |
| `plane(normal, offset)` | $g = n \cdot r - d$ | crossing of any plane; six numbers give a plane in the space of states |
| `apsis(center)` | $g = (r - r_c) \cdot (v - v_c)$ | closest and farthest points, where the distance has an extremum |
| `range_event(center, radius)` | $g = \lvert r - r_c \rvert - R$ | impact on a sphere, or entry into a region |

The centre is a fixed point, or a body of an ephemeris model if `slot` and `body` are given.

`direction=1` keeps only the zeros at which $g$ rises, `-1` those at which it falls, `0` both. Rising is meant in the direction of the integration. With `apsis` it means a closest point in a flight forwards, since $g$ is half the derivative of the squared distance, and a farthest point in a flight backwards. `terminal=k` stops the flight at the $k$-th zero.

**How a zero is found.** Dormand and Prince's method gives, with three more evaluations, a polynomial of degree 7 in the time that agrees with the solution inside the step. When $g$ has different signs at the two ends of a step, Brent's method finds the zero on this polynomial, without further integration. Two consequences are worth knowing. If $g$ crosses zero twice within one step the signs at the ends are equal and both zeros are missed; a limit `hmax` prevents it. And a flight that starts exactly on the surface does not count its own start as an event.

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

## 2.4 Two bodies in closed form

`propagate.kepler(r0, v0, dt, mu)` moves states along conic sections without integration. One formula serves ellipses, parabolas and hyperbolas.

**The universal variable.** Replace the time by $\chi$ with $d\chi/dt = \sqrt{\mu_0}/r$, where $r = \lvert r(t) \rvert$, and let a prime be $d/d\chi$. Define $\alpha = 2/r - \lvert v \rvert^2/\mu_0$, the inverse of the semi-major axis, which is constant by (1.3), and $\sigma = r \cdot v/\sqrt{\mu_0}$. Then

```math
r' = \sigma, \qquad \sigma' = \frac{r}{\mu_0}\left( \lvert v \rvert^2 - \frac{\mu_0}{r} \right) = 1 - \alpha r ,
\qquad\text{(2.7)}
```

so $r'' + \alpha r = 1$ is a linear equation with constant coefficients. Its solutions are written with the functions

```math
U_n(\chi, \alpha) = \chi^n \sum_{j \ge 0} \frac{(-\alpha\chi^2)^j}{(n + 2j)!}, \qquad
U_n' = U_{n-1}, \quad U_0' = -\alpha U_1, \quad U_n + \alpha U_{n+2} = \frac{\chi^n}{n!} .
\qquad\text{(2.8)}
```

For $\alpha > 0$ they are combinations of sines and cosines, for $\alpha < 0$ of hyperbolic functions, and for $\alpha = 0$ powers. With the values $r_0$ and $\sigma_0$ at the start,

```math
r = r_0 U_0 + \sigma_0 U_1 + U_2, \qquad
\sqrt{\mu_0}\, (t - t_0) = r_0 U_1 + \sigma_0 U_2 + U_3 .
\qquad\text{(2.9)}
```

The second equation is the integral of the first, because $\sqrt{\mu_0}\thinspace dt = r\thinspace d\chi$. It is Kepler's equation for all conics. Its right-hand side increases with $\chi$, since its derivative is $r > 0$, and so it has exactly one solution. Halo finds it with Newton's method inside a bracket that shrinks at every step.

**The state.** The position vector satisfies a similar equation. Differentiating $\vec r\thinspace ' = (r/\sqrt{\mu_0})\thinspace \vec v$ once more gives

```math
\vec r\,'' = \frac{\sigma}{\sqrt{\mu_0}} \vec v - \frac{\vec r}{r} = -\alpha\, \vec r - \vec e, \qquad
\vec e = \left( \frac1r - \alpha \right) \vec r - \frac{\sigma}{\sqrt{\mu_0}}\, \vec v ,
\qquad\text{(2.10)}
```

where $\vec e$ is the eccentricity vector, a constant of the motion. The solution $\vec r = \vec r_0 U_0 + (r_0/\sqrt{\mu_0})\thinspace \vec v_0 U_1 - \vec e\thinspace U_2$, with $\vec e$ taken at the start and (2.8), (2.9) used to collect terms, is

```math
\vec r = f\, \vec r_0 + g\, \vec v_0, \qquad \vec v = \dot f\, \vec r_0 + \dot g\, \vec v_0,
\qquad\text{(2.11)}
```

```math
f = 1 - \frac{U_2}{r_0}, \qquad g = t - t_0 - \frac{U_3}{\sqrt{\mu_0}}, \qquad
\dot f = -\frac{\sqrt{\mu_0}\, U_1}{r\, r_0}, \qquad \dot g = 1 - \frac{U_2}{r} .
\qquad\text{(2.12)}
```

**The derivatives.** `kepler_stm.kepler_stm(r0, v0, dt, mu)` returns the state and the matrix $\Phi$ from the exact derivatives of (2.12). They need the derivatives of $U_n$ with respect to $\alpha$,

```math
\frac{\partial U_n}{\partial\alpha} = \tfrac12 \left( n\, U_{n+2} - \chi\, U_{n+1} \right),
\qquad\text{(2.13)}
```

and the change of $\chi$ at a fixed time, which follows from differentiating the second equation of (2.9). *Proof of (2.13).* The coefficient of $\alpha^j$ in the derivative of (2.8) is $(-1)^{j+1}(j + 1)\chi^{n+2j+2}/(n + 2j + 2)!$. On the right the coefficient of $\alpha^j$ is $\frac12(-1)^j\chi^{n+2j+2}\thinspace [\thinspace n - (n + 2j + 2)\thinspace ]/(n + 2j + 2)!$, which is the same. ∎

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

## 2.5 Taylor series

`propagate_taylor(model, x0, t0, tf, eps=1e-16, stm=False)` integrates the two-body and the circular three-body problem with Taylor series of high order. It is more accurate than the method of section 2.1 on long arcs and serves as an independent reference. For the state alone it takes about the same time, with `stm=True` about half as much again.

The coefficients $`x_k`$ of $`x(t + h) = \sum x_k h^k`$ follow from $`x_{k+1} = [f(x)]_k/(k + 1)`$, where $`[\thinspace \cdot\thinspace ]_k`$ is the coefficient of $`h^k`$. The coefficients of $`f`$ are built from two rules. A product $`u = pq`$ has $`u_k = \sum_{j=0}^{k} p_j q_{k-j}`$. A power $`u = s^\gamma`$ has

```math
u_k = \frac{1}{k\, s_0} \sum_{j=0}^{k-1} \left[ \gamma (k - j) - j \right] s_{k-j}\, u_j ,
\qquad\text{(2.14)}
```

which follows from comparing the coefficients of $h^{k-1}$ in $s\dot u = \gamma\dot s u$. With $\gamma = -\frac32$ and $s = r_1^2$ or $r_2^2$ this gives the attraction of a body. The order and the step are

```math
p = \left\lceil -\tfrac12 \ln\varepsilon \right\rceil + 1, \qquad
h = e^{-2} \min\!\left( \lVert x_{p-1} \rVert^{-1/(p-1)},\; \lVert x_p \rVert^{-1/p} \right),
\qquad\text{(2.15)}
```

where the coefficients are divided by the largest component of the state if that is above 1.

*Derivation.* Near its radius of convergence $\varrho_c$ a power series has coefficients of the size $\varrho_c^{-k}$, so the last two of them estimate $\varrho_c$, and the error of a step with the order $p$ is about $(h/\varrho_c)^p$. It equals $\varepsilon$ for $h = \varrho_c\thinspace \varepsilon^{1/p}$. The sums in the rules above make the work of one step proportional to $p^2$, and the work per unit of time to $p^2/h$. Its logarithm $2\ln p - \frac1p\ln\varepsilon - \ln\varrho_c$ is smallest where $\frac2p + \frac{1}{p^2}\ln\varepsilon = 0$, that is for $p = -\frac12\ln\varepsilon$. Then $\varepsilon^{1/p} = e^{-2}$. ∎

The rule was proposed by À. Jorba and M. Zou† (*A software package for the numerical integration of ODEs by means of high-order Taylor methods*, Experimental Mathematics 14, 99–117, 2005). It is given as equations (12) to (16) in F. Biscani and D. Izzo, *Revisiting high-order Taylor methods for astrodynamics and celestial mechanics* (arXiv:2105.00800, 2021), whose step has the additional safety factor $\exp(-0.7/(p - 1))$.

## 2.6 Symplectic integrators

The methods above keep the Jacobi constant because their errors are small. A symplectic method keeps the structure of Theorem 2.3 exactly, whatever the step, and its energy error stays bounded over very long times on ordered orbits. `steppers` compares both kinds.

**The energy.** Let $q$ be the position relative to the larger body and $p = \dot q + Kq$ the velocity in axes that do not turn. The motion follows from the Hamiltonian

```math
H(q, p) = \tfrac12 \lvert p \rvert^2 - (q_x p_y - q_y p_x) - \frac{1 - \mu}{\lvert q \rvert} - \frac{\mu}{\lvert q - e_x \rvert} + \mu\, q_x
\qquad\text{(2.16)}
```

by $\dot q = \partial H/\partial p$ and $\dot p = -\partial H/\partial q$. The last term is there because the origin, the larger body, is accelerated by the smaller one. The Jacobi constant is $C = \mu^2 - 2H$. *Proof.* With $x = q_x - \mu$, $\frac12\lvert p \rvert^2 - (q_x p_y - q_y p_x) = \frac12\lvert\dot q\rvert^2 - \frac12(q_x^2 + q_y^2)$, and $q_x^2 + q_y^2 = x^2 + y^2 + 2\mu q_x - \mu^2$. Hence $2H = \lvert\dot q\rvert^2 - 2\Omega + \mu^2$. ∎

**Splitting.** $H$ is a sum of two parts whose motions are known exactly: the *drift*, a straight motion seen from turning axes, and the *kick*, a change of $p$ at fixed $q$ by the attraction. The motion of a Hamiltonian is symplectic, and so is any sequence of such motions. If $D_h$ and $S_h$ are the two for a time $h$, the leapfrog step

```math
L_h = D_{h/2} \circ S_h \circ D_{h/2}
\qquad\text{(2.17)}
```

has order 2 and is symmetric, $L_{-h} \circ L_h = 1$.

**Theorem 2.4.** *The composition $`L_{w_1 h} \circ L_{w_0 h} \circ L_{w_1 h}`$ has order 4 if*

```math
2 w_1 + w_0 = 1, \quad 2 w_1^3 + w_0^3 = 0
\quad\Longrightarrow\quad
w_1 = \frac{1}{2 - 2^{1/3}}, \quad w_0 = 1 - 2 w_1 .
\qquad\text{(2.18)}
```

*Proof.* By the formula of Baker, Campbell and Hausdorff a product of exact motions is, as a formal series in $h$, the exact motion of a slightly different Hamiltonian. For a symmetric method it contains even powers of $h$ only, $H + h^2 H_2 + h^4 H_4 + \dots$, because the exponent $hH + h^3 H_2 + \dots$ has to change its sign with $h$. In the composition the exponents of the three steps add up to $(2w_1 + w_0) h H + (2w_1^3 + w_0^3) h^3 H_2$ and terms with commutators. The composition is symmetric as well, so its exponent has odd powers of $h$ only. The commutators of two terms $hH$ are zero, those of $hH$ with $h^3 H_2$ have the power $h^4$ and cancel by the symmetry, and all others have at least the power $h^5$. The first condition makes the time correct, the second removes $h^3 H_2$. ∎ This is Proposition 7 of A. Bravetti, M. Seri, M. Vermeeren and F. Zadra, *Numerical integration in celestial mechanics: a case for contact geometry* (arXiv:1909.02613, 2019), for $n = 1$; the formula of Baker, Campbell and Hausdorff is their equation (17).

| Key | Method | Order | Evaluations of the force per step |
| --- | --- | --- | --- |
| `euler`, `symplectic_euler` | one evaluation, for comparison | 1 | 1 |
| `leapfrog` | equation (2.17) | 2 | 1 |
| `rk4` | classical Runge–Kutta, not symplectic | 4 | 4 |
| `yoshida4`, `yoshida6` | equation (2.18), and a symmetric composition of seven leapfrog steps | 4, 6 | 3, 7 |
| `kahan_li8` | a symmetric composition of 17 leapfrog steps | 8 | 17 |
| `wisdom_holman` | the drift is the Kepler motion about the larger body, the kick only the smaller one | 2 | 1 |
| `dop853` | section 2.1, not symplectic | 8 | adaptive |

The method of order 6 has the coefficients of solution A of H. Yoshida† (*Construction of higher order symplectic integrators*, Physics Letters A 150, 262–268, 1990), as printed in Table 1 of Bravetti et al. (2019). Those of order 8 are the set `s17odr8a` of W. Kahan and R.-C. Li† (*Composition constants for raising the orders of unconventional schemes for ordinary differential equations*, Mathematics of Computation 66, 1089–1099, 1997), taken from the file of the authors at <https://netlib.org/ode/composition.txt>. `tests/test_steppers.py` measures the order of both by halving the step. The method `wisdom_holman` is that of J. Wisdom and M. Holman, *Symplectic maps for the N-body problem*, Astronomical Journal 102, 1528–1538 (1991).

`steppers.run(problem, key, revolutions, evaluations)` integrates a `Problem` with a fixed number of evaluations per revolution, `steppers.position_error` compares the result with a reference, which is Kepler's equation for two bodies and the Taylor series of section 2.5 for three, and `steppers.one_step` gives the map of a single step, whose derivative can be tested against Theorem 2.3.

```python
from halo import steppers

problem = steppers.kepler(e=0.3)
for key in ("leapfrog", "yoshida4", "rk4"):
    coarse, fine = (steppers.run(problem, key, revolutions=10, evaluations=n).energy_error.max() for n in (600, 1200))
    print(f"{steppers.METHODS[key].name:28s} the energy error falls by {coarse / fine:6.1f} when the step is halved")
```

## 2.7 Other integrators for cross-checks

These run in Python on any function or model. They are slow and exist to confirm results by a different route.

| Name | Method |
| --- | --- |
| `integrators.rkf78(f, t0, x0, tf)` | the Runge–Kutta method of orders 7 and 8 of E. Fehlberg† (NASA TR R-287, 1968) with 13 evaluations per step |
| `integrators.abm(f, t0, x0, tf, h=…, order=10)` | Adams–Bashforth–Moulton with a fixed step: predict, evaluate, correct, evaluate |
| `integrators.abm_adaptive(f, t0, x0, tf)` | the same with variable step and order |

An Adams method replaces $f$ along the past steps by the polynomial through its last values and integrates it over the next step,

```math
x_{n+1} = x_n + h \sum_j w_j f_{n-j}, \qquad w_j = \int_0^1 \ell_j(s)\, ds ,
\qquad\text{(2.19)}
```

where $\ell_j$ is the Lagrange polynomial that is 1 at the node $j$ and 0 at the others. If the new point is not among the nodes this is the predictor, otherwise the corrector. `integrators.adams_weights(nodes)` computes $w_j$ for any nodes, exactly up to rounding, by Gauss–Legendre quadrature.

## 2.8 Uncertainty and the growth of small differences

**Linear covariance.** If the initial state has the covariance $P_0$, then to first order the state at $t$ has

```math
P(t) = \Phi(t, t_0)\, P_0\, \Phi(t, t_0)^{\mathsf T} ,
\qquad\text{(2.20)}
```

because $\delta x = \Phi\thinspace \delta x_0$ and $P = \langle \delta x\thinspace \delta x^{\mathsf T} \rangle$. `analysis.covariance_linear(model, x0, P0, t0, tf, times)` returns the state and $P$ at each time.

**Unscented transform.** Where (2.20) is not good enough, $2n + 1$ states are flown through the full equations, with $n = 6$,

```math
x_0, \qquad x_0 \pm \sqrt{n + \lambda}\; L_i, \qquad L L^{\mathsf T} = P_0, \qquad \lambda = \alpha^2 (n + \kappa) - n ,
\qquad\text{(2.21)}
```

where $L_i$ is the $i$-th column of the Cholesky factor. The mean and the covariance at the end are weighted sums with the weights $1/(2(n + \lambda))$, and $\lambda/(n + \lambda)$ for the central state in the mean, to which $1 - \alpha^2 + \beta$ is added in the covariance. For a linear motion the result is (2.20) exactly. These are equations (15) to (18) of E. A. Wan and R. van der Merwe, *The unscented Kalman filter for nonlinear estimation* (2000), who recommend $\beta = 2$ for a normal distribution. `analysis.covariance_unscented` uses $\alpha = 1$, $\beta = 2$ and $\kappa = 0$, which keeps all weights of the order of one.

**Finite-time Lyapunov exponent.** The largest factor by which a small difference can grow until $t_0 + T$ is the largest singular value of $\Phi$, so

```math
\sigma(x_0, T) = \frac{1}{\lvert T \rvert} \ln \sqrt{\lambda_{\max}\!\left( \Phi^{\mathsf T} \Phi \right)}
\qquad\text{(2.22)}
```

is its mean rate. *Proof.* $\lvert \Phi\thinspace \delta x_0 \rvert^2 = \delta x_0^{\mathsf T} \Phi^{\mathsf T}\Phi\thinspace \delta x_0$, and the maximum of this quadratic form over unit vectors is its largest eigenvalue. ∎ `analysis.ftle(model, X0, t0, T)` evaluates it for rows of states and `analysis.ftle_grid_planar` for a grid of positions at one Jacobi constant.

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
