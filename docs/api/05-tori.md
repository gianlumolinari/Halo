# 5. Quasi-periodic orbits and tori

Around many periodic orbits there are trajectories that never close but stay on a surface with the shape of a tube bent into a ring: a torus. This chapter defines these tori, derives the equations from which Halo computes them in three ways, and explains the directions along which they are left. The module is [`tori`](../../src/halo/tori.py). The numbers in square brackets refer to the sources at the end.

**Contents**

- [5.1 Invariant tori](#51-invariant-tori)
- [5.2 Tori of the linear motion](#52-tori-of-the-linear-motion)
- [5.3 Small divisors](#53-small-divisors)
- [5.4 From the torus to a curve](#54-from-the-torus-to-a-curve)
- [5.5 A curve in the computer](#55-a-curve-in-the-computer)
- [5.6 Four free numbers](#56-four-free-numbers)
- [5.7 GMOS: size and energy given](#57-gmos-size-and-energy-given)
- [5.8 Frequency, energy and phase given](#58-frequency-energy-and-phase-given)
- [5.9 The whole torus at once](#59-the-whole-torus-at-once)
- [5.10 Directions that leave a torus](#510-directions-that-leave-a-torus)
- [5.11 Functions](#511-functions)
- [Sources](#sources)

## 5.1 Invariant tori

Let $f$ be the vector field of the circular problem and $\varphi_t(x)$ the state that $x$ reaches after the time $t$. A smooth surface of states $u(\theta_0, \theta_1)$ that repeats after $2\pi$ in each angle is an invariant torus with quasi-periodic motion if there are two constant frequencies $\omega_0$, $\omega_1$ with

```math
\varphi_t\left( u(\theta_0, \theta_1) \right) = u(\theta_0 + \omega_0 t,\; \theta_1 + \omega_1 t)
\quad\text{for all angles and all } t,
\qquad\text{(5.1)}
```

```math
k_0 \omega_0 + k_1 \omega_1 \ne 0 \quad\text{for all integers } k_0, k_1 \text{ that are not both zero.}
\qquad\text{(5.2)}
```

Equation (5.1) says that a trajectory that starts on the surface stays on it and that both angles grow evenly. By (5.2) it never closes. In Halo $\theta_0$ runs along the periodic orbit and $\theta_1$ around the tube. ([1], equation 6; [5], equation 5.)

**Theorem 5.1 (invariance equation).** *(5.1) holds if and only if*

```math
\omega_0 \frac{\partial u}{\partial\theta_0} + \omega_1 \frac{\partial u}{\partial\theta_1} = f(u) .
\qquad\text{(5.3)}
```

*Proof.* Differentiate (5.1) with respect to $t$ at $t = 0$. The left side gives $f(u)$ and the right side, by the chain rule, the left side of (5.3). Conversely, let (5.3) hold and put $y(t) = u(\theta_0 + \omega_0 t, \theta_1 + \omega_1 t)$. Then $\dot y = f(y)$ and $y(0) = u(\theta_0, \theta_1)$. The solution of a differential equation from a given start is unique, so $y(t) = \varphi_t(u(\theta_0, \theta_1))$. ∎

This is equation 6 of [4] and equation 2 of [3].

## 5.2 Tori of the linear motion

Let a periodic orbit $x(t)$ have the period $T_0$ and the monodromy matrix $M$, and let $e^{\pm i\alpha}$ be a pair of eigenvalues on the unit circle, with the eigenvector $w = w_r + i w_i$, $M w = e^{i\alpha} w$. The deviations

```math
\delta(\theta) = A\, \mathrm{Re}\left( w\, e^{i\theta} \right) = A \left( w_r \cos\theta - w_i \sin\theta \right)
\qquad\text{(5.4)}
```

form an ellipse. Because $M$ is real,

```math
M \delta(\theta) = A\, \mathrm{Re}\left( M w\, e^{i\theta} \right) = A\, \mathrm{Re}\left( w\, e^{i(\theta + \alpha)} \right) = \delta(\theta + \alpha) .
\qquad\text{(5.5)}
```

Every point of the ellipse advances by the same angle $\alpha$ in one revolution, so the ellipse as a whole returns to itself. Along the orbit it sweeps the surface $x(t) + A\thinspace \mathrm{Re}(\Phi(t, 0)\thinspace w\thinspace e^{i(\theta - \alpha t/T_0)})$, which closes: the torus of the linear motion. It is the first guess for all three methods. An orbit with two pairs on the unit circle has two kinds of tori, which `mode` distinguishes. ([1], section 1.2; [3], equation 4.)

## 5.3 Small divisors

The linear motion has a torus of every size. In the full equations the tori change their shape and some of them disappear. The reason is visible when a torus is corrected by a small $h(\theta_0, \theta_1)$. In its simplest form the equation for the correction is

```math
\omega_0 \frac{\partial h}{\partial\theta_0} + \omega_1 \frac{\partial h}{\partial\theta_1} = g(\theta_0, \theta_1)
\qquad\text{(5.6)}
```

with a known right side of mean zero. With Fourier series in $e^{i(k_0\theta_0 + k_1\theta_1)}$ on both sides, a derivative multiplies a term by $ik_0$ or $ik_1$, and

```math
h_{k_0 k_1} = \frac{g_{k_0 k_1}}{i\, (k_0\omega_0 + k_1\omega_1)} .
\qquad\text{(5.7)}
```

By (5.2) no divisor is zero, but some are very small. The coefficients of a smooth $g$ fall faster than every power of $k$, so the series of $h$ converges if the divisors do not shrink faster than some power,

```math
\frac{1}{\lvert k_0\omega_0 + k_1\omega_1 \rvert} \le c\, \lVert k \rVert^{\nu}, \qquad c > 0, \; \nu \ge 1 .
\qquad\text{(5.8)}
```

This is the Diophantine condition ([5], section 2.2.1). The theory of Kolmogorov, Arnold and Moser shows that, under general conditions, tori with such frequencies remain. The frequencies that are left out lie near ratios of small whole numbers, so a family of tori has gaps. They do not disturb the computation as long as they are small ([1], section 2.2.5).

## 5.4 From the torus to a curve

Two of the three methods look for a curve instead of a surface. Fix $\theta_0$ and let the other angle run, $v(\theta) = u(\theta_0, \theta)$. After the time

```math
T = \frac{2\pi}{\omega_0}, \qquad \rho = \omega_1 T
\qquad\text{(5.9)}
```

the first angle has its old value and the second has grown by $\rho$, the rotation number. Then (5.1) becomes

```math
\varphi_T\left( v(\theta) \right) = v(\theta + \rho) \qquad\text{for every } \theta .
\qquad\text{(5.10)}
```

The curve as a whole is mapped to itself ([1], equations 7 and 8; [3], equation 19; [5], equation 7). Nothing is lost by this step.

**Theorem 5.2.** *Let a closed curve $`v`$, which is not a single point, satisfy (5.10), and let $`\rho/2\pi`$ be irrational. Then*

```math
u(\theta_0, \theta_1) = \varphi_\tau\left( v\left( \theta_1 - \frac{\rho}{2\pi}\theta_0 \right) \right), \qquad \tau = \frac{\theta_0}{2\pi} T ,
\qquad\text{(5.11)}
```

*is an invariant torus with the frequencies of (5.9).*

*Proof.* It closes: for $\theta_0 + 2\pi$ the time is $\tau + T$ and the argument of $v$ is smaller by $\rho$. With $\varphi_{\tau+T} = \varphi_\tau \circ \varphi_T$ and (5.10) the additional $T$ increases the argument by $\rho$ again, and the state is the same. It is invariant: a flight for the time $t$ changes $\tau$ into $\tau + t$, that is $\theta_0$ into $\theta_0 + \omega_0 t$. The argument of $v$ does not change, so $\theta_1$ has to grow by $\rho\thinspace \omega_0 t/2\pi = \omega_1 t$. This is (5.1). Condition (5.2) means that $\omega_1/\omega_0 = \rho/2\pi$ is irrational. ∎ ([1], equation 9 and proposition 2.1.)

The curve fixes $\rho$ only up to multiples of $2\pi$, which describe the same curve with a different way of counting the angles.

## 5.5 A curve in the computer

The curve is stored as $N$ states $v_j = v(\theta_j)$ with $\theta_j = 2\pi j/N$ and $N$ odd. Between them it is a Fourier series,

```math
c_k = \frac1N \sum_{j=0}^{N-1} v_j\, e^{-ik\theta_j}, \qquad
v(\theta) = \sum_{k=-(N-1)/2}^{(N-1)/2} c_k\, e^{ik\theta} .
\qquad\text{(5.12)}
```

As $N$ is odd, each $k$ has its partner $-k$ and the series is real for real states. A turn multiplies $c_k$ by $e^{ik\rho}$ and a derivative by $ik$. Inserting the first sum into the second turns both into real matrices,

```math
Q_{jm}(\rho) = \frac1N \sum_k \cos\left( k(\theta_j - \theta_m + \rho) \right), \qquad
D_{jm} = -\frac1N \sum_k k \sin\left( k(\theta_j - \theta_m) \right),
\qquad\text{(5.13)}
```

so that $v(\theta_j + \rho) = \sum_m Q_{jm} v_m$ and $v'(\theta_j) = \sum_m D_{jm} v_m$. `tori.fourier_ops(N, rho)` returns $Q$, $dQ/d\rho$ and $D$. The equations to be solved are

```math
F_j = \varphi_T(v_j) - \sum_m Q_{jm}(\rho)\, v_m = 0, \qquad j = 0, \dots, N - 1,
\qquad\text{(5.14)}
```

$6N$ equations for the $6N + 2$ unknowns $v_j$, $T$ and $\rho$. ([1], equations 12 to 16, for the coefficients $c_k$; [3], equation 21, and [5], equations 13 to 17, for the states. In [3] and [5] $\varphi_T$ is turned back by $\rho$ instead, which has the same solutions.)

## 5.6 Four free numbers

If $v(\theta)$ solves (5.10), so does $v(\theta + \beta)$, the same curve counted from another point, and so does $\varphi_s(v(\theta))$, another curve of the same torus, because $\varphi_T$ and $\varphi_s$ can be exchanged. These two shifts are called the phases. In addition the tori form families with two parameters, for example the size and the Jacobi constant. So the solution of (5.14) has four free numbers although there are only two more unknowns than equations. Two equations must therefore follow from the others.

**Theorem 5.3.** *Let $`v`$ solve (5.10), let $`\Lambda`$ be the matrix (2.5), and let $`\delta F(\theta)`$ be the change of $`\varphi_T(v(\theta)) - v(\theta + \rho)`$ caused by any small changes $`\delta v`$, $`\delta T`$, $`\delta\rho`$. Then*

```math
\int_0^{2\pi} \nabla C(v(\theta + \rho)) \cdot \delta F(\theta)\, d\theta = 0,
\qquad
\int_0^{2\pi} v'(\theta + \rho) \cdot \Lambda\, \delta F(\theta)\, d\theta = 0 .
\qquad\text{(5.15)}
```

*Proof.* The change is

```math
\delta F(\theta) = \Phi(\theta)\, \delta v(\theta) - \delta v(\theta + \rho) + f(v(\theta + \rho))\, \delta T - v'(\theta + \rho)\, \delta\rho ,
\qquad\text{(5.16)}
```

where $\Phi(\theta)$ is the derivative of $\varphi_T$ at $v(\theta)$.

First relation. Because $C(\varphi_T(x)) = C(x)$, $\nabla C(v(\theta + \rho))^{\mathsf T}\Phi(\theta) = \nabla C(v(\theta))^{\mathsf T}$. The first two terms of (5.16) give the integrals of $\nabla C(v) \cdot \delta v$ at $\theta$ and at $\theta + \rho$, which are equal over a full turn and cancel. The third is zero since $\nabla C \cdot f = 0$. The fourth is the derivative of $C(v(\theta))$ along the curve, whose integral over a full turn is zero.

Second relation. Differentiating (5.10) gives $v'(\theta + \rho) = \Phi(\theta) v'(\theta)$. With $\Phi^{\mathsf T}\Lambda\Phi = \Lambda$ from Theorem 2.3 the first term becomes $v'(\theta) \cdot \Lambda\thinspace \delta v(\theta)$, and cancels with the second as before. For the third, $\Lambda f = \frac12\nabla C$: with $f = (v, \nabla\Omega - 2Kv)$ for a state with the velocity $v$, $\Lambda f = (2Kv + \nabla\Omega - 2Kv,\thickspace -v) = (\nabla\Omega, -v)$, which is half the gradient (3.5). So the term is again the derivative of $C$ along the curve. The fourth vanishes because $\Lambda^{\mathsf T} = -\Lambda$. ∎

The matrix of the derivatives of (5.14) therefore has at most the rank $6N - 2$, up to the error of the interpolation. In the computed examples it has exactly this rank. Four conditions have to be added, and the system is solved by least squares. All its equations are met in the end.

## 5.7 GMOS: size and energy given

`torus_about(po, amplitude)` uses the method known as GMOS, after Gómez, Mondelo, Olikara and Scheeres ([1], [2]). The first two conditions choose the torus by its size $s$ and its Jacobi constant $C_0$, the other two fix the phases:

```math
\begin{aligned}
\frac1N \sum_j \lvert r_j - \bar r \rvert^2 &= s^2, &
\frac1N \sum_j C(v_j) &= C_0, \\
\frac1N \sum_j (v_j - \breve v_j) \cdot \breve v_j' &= 0, &
\frac1N \sum_j (v_j - \breve v_j) \cdot f(\breve v_j) &= 0 .
\end{aligned}
\qquad\text{(5.17)}
```

Here $r_j$ is the position in $v_j$, $\bar r$ the mean of the positions, and $\breve v$ the curve before the correction. ([7], equations 2.1c and 2.1d, with the distance along the family in place of the size.)

**Origin of the phase conditions.** Shift the new curve by an angle $\beta$ and ask for the smallest mean squared distance from $\breve v$. Half of its derivative at $\beta = 0$ is

```math
\frac{1}{2\pi} \int_0^{2\pi} (v - \breve v) \cdot v'\, d\theta = \frac{1}{2\pi} \int_0^{2\pi} (v - \breve v) \cdot \breve v'\, d\theta .
\qquad\text{(5.18)}
```

The two sides differ by the integral of $(v - \breve v) \cdot (v - \breve v)' = \frac12 \left( \lvert v - \breve v \rvert^2 \right)'$ over a full turn, which is zero. The right side is linear in the unknown $v$. The sum over the points replaces the integral, with an error that falls faster than every power of $1/N$ for smooth curves. The fourth condition does the same for a shift along the flight, whose direction is $f$.

**Newton's method.** Equation (5.16), taken at the points $\theta_j$ with $Q$ for the shifts, is the linear system. The matrices $\Phi_j$ are integrated together with the trajectories.

**Several short flights.** On an unstable orbit an error grows by a large factor during one revolution. The revolution is therefore cut into $S$ pieces with a curve $v^{(q)}$ at the start of each,

```math
\varphi_{T/S}\left( v^{(q)}(\theta) \right) = v^{(q+1)}(\theta) \quad (q < S - 1), \qquad
\varphi_{T/S}\left( v^{(S-1)}(\theta) \right) = v^{(0)}(\theta + \rho) .
\qquad\text{(5.19)}
```

([1], equation 14.) Let $e_j^{(q)}$ be the gap at the end of the piece $q$ in the point $j$. The linearised equations of the inner joints give

```math
\delta v_j^{(q+1)} = \Phi_j^{(q)}\, \delta v_j^{(q)} + \frac{1}{S} f\, \delta T + e_j^{(q)} ,
\qquad\text{(5.20)}
```

with $f$ at the end of the piece. Applied $S - 1$ times this expresses the change of the last curve by that of the first, and only the first curve, $T$ and $\rho$ remain as unknowns. The size of the system does not depend on $S$, while an error grows only by the $S$-th root of the factor for a full revolution.

The first guess is the ellipse (5.4). The size is raised in steps, a step that fails is halved, and points are added while the gap *between* the points $\theta_j$ is above the argument `between`, up to 65 points.

## 5.8 Frequency, energy and phase given

`solve_phased(circle, U, w1, C=…, theta=…)` is the form of GMOS by Henry and Scheeres [5]. It returns the state $u(\theta_0^\ast, \theta_1^\ast)$ at two chosen angles, on the torus with a chosen frequency $\omega_1^\ast$ and Jacobi constant $C_0$, as a smooth function of these numbers. A search for connections between tori needs this. The torus is chosen by

```math
\frac1N \sum_j C(v_j) - C_0 = 0, \qquad \frac{\rho}{T} - \omega_1^\ast = 0
\qquad\text{(5.21)}
```

([5], equation 18, which uses the energy $H = -C/2$).

**Moving a curve along its torus.** A torus $\breve u$ found before, with the frequencies $\breve\omega_0$, $\breve\omega_1$, defines where the angles are zero. Let $\breve v$ be its curve at $\breve\theta_0$. A flight for the time $\Delta\theta_0/\breve\omega_0$ adds $\Delta\theta_0$ to the first angle and $\breve\omega_1\Delta\theta_0/\breve\omega_0$ to the second, by (5.1). What is missing to $\Delta\theta_1$ is a turn of the curve:

```math
(𝒬 \breve v)(\theta) = \varphi_{\Delta\theta_0/\breve\omega_0}\left( \breve v\left( \theta + \Delta\theta_1 - \frac{\breve\omega_1}{\breve\omega_0}\Delta\theta_0 \right) \right) .
\qquad\text{(5.22)}
```

This is equation 22 of [5], and `at_phase(circle, U, theta0, theta1)`. From here on $\breve v$ is the curve after this map.

**The phase conditions.** The shift in $\theta_1$ gives (5.18). For the shift in $\theta_0$ the same calculation leaves a rest, because the integral runs over $\theta_1$ only:

```math
\frac{1}{2\pi} \int (v - \breve v) \cdot \frac{\partial u}{\partial\theta_0}\, d\theta
= \frac{1}{2\pi} \int (v - \breve v) \cdot \frac{\partial\breve u}{\partial\theta_0}\, d\theta
+ \frac{1}{4\pi} \frac{\partial}{\partial\theta_0} \int \lvert v - \breve v \rvert^2\, d\theta .
\qquad\text{(5.23)}
```

The last term is quadratic in the distance of the two tori. It is left out, which changes the zero of the angle slightly but not the torus. The conditions are

```math
\frac1N \sum_j (v_j - \breve v_j) \cdot \frac{\partial\breve u_j}{\partial\theta_q} = 0, \quad q = 0, 1,
\qquad
\frac{\partial\breve u}{\partial\theta_0} = \frac{1}{\breve\omega_0} \left( f(\breve v) - \breve\omega_1 \breve v' \right),
\qquad\text{(5.24)}
```

where the second equation is (5.3) solved for the derivative ([5], equations 19 to 25).

**The derivative with respect to the frequency.** Collect the unknowns in $y = (v_0, \dots, v_{N-1}, T, \rho)$ and all equations in $g(y, \omega_1^\ast) = 0$. Differentiating gives

```math
\frac{\partial g}{\partial y}\, \frac{dy}{d\omega_1^\ast} = -\frac{\partial g}{\partial\omega_1^\ast} .
\qquad\text{(5.25)}
```

The frequency appears in the second equation of (5.21) only, so the right side is 1 in that row and 0 in all others. The matrix is that of Newton's method, and the derivative costs one more solution of the linear system ([5], equations 38 to 43). It leads from one torus of the family to the next, and `phased_about(po, amplitude, theta=…)` uses it to find the frequency that belongs to a size. As $\sum_j (r_j - \bar r) = 0$, the change of $\bar r$ drops out of

```math
\frac{d(s^2)}{d\omega_1} = \frac2N \sum_j (r_j - \bar r) \cdot \frac{dr_j}{d\omega_1} .
\qquad\text{(5.26)}
```

Where the frequency has an extremum along the family it does not tell the tori apart, and the size must be used.

## 5.9 The whole torus at once

`surface_about(po, amplitude)` solves (5.3) as it stands, without flying any trajectory. The surface is stored at $N_0 \times N_1$ points $u_{ij} = u(2\pi i/N_0, 2\pi j/N_1)$, and both derivatives are products with the matrix $D$ of (5.13). This gives $6N_0N_1$ equations for the states and the two frequencies ([3], method PDE(DFT); [4] uses finite differences). The size and the Jacobi constant are prescribed on the curve $i = 0$, and the phases by

```math
\sum_{ij} (u_{ij} - \breve u_{ij}) \cdot \frac{\partial\breve u_{ij}}{\partial\theta_q} = 0, \qquad q = 0, 1,
\qquad\text{(5.27)}
```

which follows as (5.18) from the smallest mean squared distance, now over both angles, without a rest ([4], equation 7; [3], equation 8).

With these four conditions there are two equations more than unknowns. To obtain a square matrix, two more unknowns $\kappa_0$ and $\kappa_1$ are added to the equation:

```math
\omega_0 \frac{\partial u}{\partial\theta_0} + \omega_1 \frac{\partial u}{\partial\theta_1} - f(u)
+ \kappa_0 \Lambda \frac{\partial u}{\partial\theta_0} + \kappa_1 \Lambda \frac{\partial u}{\partial\theta_1} = 0 .
\qquad\text{(5.28)}
```

**Theorem 5.4.** *If a surface with linearly independent derivatives $`u_0 = \partial u/\partial\theta_0`$ and $`u_1 = \partial u/\partial\theta_1`$ satisfies (5.28), then $`\kappa_0 = \kappa_1 = 0`$, and the surface is an invariant torus.*

*Proof.* Take the product of (5.28) with $\Lambda^{\mathsf T} u_q$ from the left, that is $u_q \cdot \Lambda(\dots)$, and integrate over both angles.

The term with $f$ gives $u_q \cdot \Lambda f(u) = \frac12 u_q \cdot \nabla C(u) = \frac12 \partial C(u)/\partial\theta_q$, as in the proof of Theorem 5.3. Its integral over a full turn is zero.

The terms with the frequencies contain $u_q \cdot \Lambda u_q = 0$ and $I = \int\negthinspace \negthinspace \int u_1 \cdot \Lambda u_0$. Integrating by parts in $\theta_1$ gives $I = -\int\negthinspace \negthinspace \int u \cdot \Lambda u_{01}$, and in the same way $\int\negthinspace \negthinspace \int u_0 \cdot \Lambda u_1 = -\int\negthinspace \negthinspace \int u \cdot \Lambda u_{01} = I$. But $u_0 \cdot \Lambda u_1 = -u_1 \cdot \Lambda u_0$, so $I = -I = 0$.

What remains is $\sum_p \kappa_p \int\negthinspace \negthinspace \int u_q \cdot \Lambda\Lambda u_p = -\sum_p \kappa_p \int\negthinspace \negthinspace \int (\Lambda u_q) \cdot (\Lambda u_p) = 0$ for $q = 0, 1$. The matrix of these integrals is that of the scalar products of the two functions $\Lambda u_0$ and $\Lambda u_1$. They are linearly independent, because $\Lambda$ is regular, so the matrix is regular and both $\kappa_p$ vanish. ∎

Parameters of this kind are used in [7], section 2.2.2. In the code the terms have the opposite sign, which only changes the sign of the two numbers. They are unknowns of the linear system of every Newton step and are not kept, because they vanish at the solution. The method is not affected by the instability of the orbit, since no error can grow along a flight. Its system of equations is much larger, and orbits with a close pass need so many points along $\theta_0$ that the other two methods are the better choice.

## 5.10 Directions that leave a torus

A small deviation from the curve $v$ is carried by one map to $\Phi(\theta)\thinspace \delta v(\theta)$ at the point $v(\theta + \rho)$. A field of directions $\delta v(\theta)$ with

```math
\Phi(\theta)\, \delta v(\theta) = \lambda\, \delta v(\theta + \rho)
\qquad\text{(5.29)}
```

for one number $\lambda$ is called an invariant bundle. In the $N$ points this is the eigenvalue problem of the matrix $(Q(-\rho) \otimes I)\thinspace \mathrm{diag}(\Phi_0, \dots, \Phi_{N-1})$ of size $6N$. ([6]; [5], equations 10 and 27.)

**Theorem 5.5.** *(a) With $`\lambda`$ also $`\lambda e^{-ik\rho}`$ is an eigenvalue for every integer $`k`$, with the field $`e^{ik\theta}\delta v(\theta)`$. (b) If the bundles of $`\lambda_u`$ and $`\lambda_s`$ satisfy $`\delta v_s \cdot \Lambda\thinspace \delta v_u \ne 0`$ somewhere on the curve, then $`\lvert\lambda_u\lambda_s\rvert = 1`$.*

*Proof.* (a) $\Phi(\theta) e^{ik\theta}\delta v(\theta) = \lambda e^{ik\theta}\delta v(\theta + \rho) = \lambda e^{-ik\rho} \left[ e^{ik(\theta + \rho)}\delta v(\theta + \rho) \right]$. (b) Let $g(\theta) = \delta v_s(\theta) \cdot \Lambda\thinspace \delta v_u(\theta)$. By (5.29) and Theorem 2.3, $\lambda_s\lambda_u\thinspace g(\theta + \rho) = g(\theta)$. The largest value of $\lvert g \rvert$ is the same on both sides and not zero. ∎

The eigenvalues lie on circles, and all of one circle describe the same direction. `hyperbolic_bundle(circle, stable)` returns the real one. The states

```math
v(\theta) \pm \varepsilon\, \delta v(\theta)
\qquad\text{(5.30)}
```

with a small $\varepsilon$ start the unstable and the stable manifold of the torus ([5], equation 9). `torus_manifold` flies them from all points of the torus: from the curve the direction is carried along the flight by $\Phi(\tau)$, as for periodic orbits in Theorem 4.1. The starting states depend on the two angles, and with the time of flight each manifold has the dimension 3. By the count of [section 4.4](04-manifolds.md#44-how-often-manifolds-meet) two of them meet in single trajectories on one energy level. `patched_connection` finds such a meeting, or the smallest burn at a common position, with the four unknowns $(\theta_a, s_a, \theta_b, s_b)$, the two angles on each torus.

## 5.11 Functions

| Name | Meaning |
| --- | --- |
| `tori.torus_about(po, amplitude, N=25, segments=8, mode="max")` | section 5.7; returns the curve, the curves at the starts of the pieces and the largest gap of every step. `mode` is `"max"`, `"vertical"` or `"planar"` |
| `tori.phased_about(po, amplitude, theta=(0, 0))` | section 5.8 for a size; also returns the frequencies tried and the derivatives |
| `tori.solve_phased(circle, U, w1, C=None, theta=(0, 0))` | section 5.8 for a frequency |
| `tori.at_phase(circle, U, theta0, theta1)` | equation (5.22) |
| `tori.surface_about(po, amplitude, N1=11)` | section 5.9; returns a `TorusSurface` |
| `tori.circle_guess(po, amplitude)`, `tori.solve_circle(model, U0, T0, rho0)` | the ellipse (5.4) and the correction with one piece |
| `tori.torus_family(po, amplitudes)`, `tori.torus_continuation(circle, n=20)` | several tori: size by size, or by the pseudo-arclength method of section 3.3 at one Jacobi constant |
| `tori.circle_stability(circle)`, `tori.hyperbolic_bundle(circle, stable)` | section 5.10 |
| `tori.torus_manifold(circle, stable=…, events=…)`, `tori.patched_connection(A, B, p0, events)` | manifolds of tori and connections between them |
| `tori.torus_picture(circle, U, revolutions=40)` | the surface and one trajectory, for drawing |

An `InvariantCircle` has the states `U`, the time `T`, the angle `rho`, the Jacobi constant `jacobi`, the `amplitude`, `frequencies()`, `evaluate(theta)` by (5.12), `surface()`, and `invariance_error()`, the largest gap of (5.10) between the points. Lengths and velocities are in units of the model, and a gap is the largest difference of the six components.

```python
import numpy as np
from halo import manifold_links, tori
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
orbit = manifold_links.member(manifold_links.family(m, "L2", "halo (south)"), 0.6)
size = 3000 / m.lstar
a, curves, history = tori.torus_about(orbit, size)
b, _ = tori.surface_about(orbit, size)
c, curves_c, _, info = tori.phased_about(orbit, size, theta=np.radians([60, 145]))
print("largest gap of a component from step to step", [float(f"{h:.1e}") for h in history])
for name, q in (("GMOS", a), ("whole torus", b), ("phased", c)):
    print(f"{name:12s} T = {q.T:.12f}  rho = {q.rho:.12f}")
print("largest gap between the points", a.invariance_error())

# (5.1): fly the phased state for the time t and compare with the state at the angles it should have
from halo.propagate import propagate
w0, w1 = c.frequencies()
t = 1.0
end = propagate(m, c.U[0], 0.0, t).xf
there = tori.at_phase(c, curves_c, w0 * t, w1 * t)[0][0]
print("equation (5.1) holds to [km]", np.linalg.norm(end[:3] - there[:3]) * m.lstar)

lu, _ = tori.hyperbolic_bundle(a, stable=False)
ls, _ = tori.hyperbolic_bundle(a, stable=True)
print("lambda_u", lu, " lambda_u * lambda_s - 1 =", lu * ls - 1)
```

## Sources

1. G. Gómez and J. M. Mondelo, *The dynamics around the collinear equilibrium points of the RTBP*, Physica D 157, 283–321 (2001).
2. Z. P. Olikara and D. J. Scheeres, *Numerical method for computing quasi-periodic orbits and their stability in the restricted three-body problem*, Advances in the Astronautical Sciences 145, 911–930 (2012).†
3. N. Baresi, Z. P. Olikara and D. J. Scheeres, *Fully numerical methods for continuing families of quasi-periodic invariant tori in astrodynamics*, The Journal of the Astronautical Sciences 65, 157–182 (2018).
4. F. Schilder, H. M. Osinga and W. Vogt, *Continuation of quasi-periodic invariant tori*, SIAM Journal on Applied Dynamical Systems 4, 459–488 (2005). The numbers of equations are those of the open preprint M 04/12 of the Technical University of Ilmenau.
5. D. B. Henry and D. J. Scheeres, *Fully numerical computation of heteroclinic connection families in the spatial three-body problem*, Communications in Nonlinear Science and Numerical Simulation 130, 107780 (2024).
6. À. Jorba, *Numerical computation of the normal behaviour of invariant curves of n-dimensional maps*, Nonlinearity 14, 943–976 (2001)†, used as in À. Jorba and B. Nicolás, *Transport and invariant manifolds near L3 in the Earth–Moon bicircular model*, Communications in Nonlinear Science and Numerical Simulation 89, 105327 (2020), section 2.3.
7. Z. P. Olikara, *Computation of quasi-periodic tori and heteroclinic connections in astrodynamics using collocation techniques*, PhD thesis, University of Colorado Boulder (2016).

Works marked † were not available for the check; see the [introduction](README.md#sources).
