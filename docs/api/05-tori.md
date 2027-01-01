# 5. Quasi-periodic orbits and tori

The circular restricted three-body problem (CR3BP) has trajectories that do not close but remain on an invariant surface, a two-dimensional torus. Families of such tori start at periodic orbits whose monodromy matrix has a pair of non-real eigenvalues on the unit circle ([1], section 2.3; [7], section 2.1.4), and the conditions for their existence are discussed in section 5.3. This chapter defines such tori, formulates the equations that three numerical methods solve for them, and describes their linear stability and their stable and unstable manifolds. The corresponding module is [`tori`](../../src/halo/tori.py). Numbers in square brackets refer to the sources at the end of the chapter.

**Contents**

- [5.1 Invariant tori](#51-invariant-tori)
- [5.2 Tori of the linearised motion](#52-tori-of-the-linearised-motion)
- [5.3 Small divisors](#53-small-divisors)
- [5.4 The invariant curve of the stroboscopic map](#54-the-invariant-curve-of-the-stroboscopic-map)
- [5.5 Discretisation of the invariant curve](#55-discretisation-of-the-invariant-curve)
- [5.6 Free parameters of the solution](#56-free-parameters-of-the-solution)
- [5.7 GMOS with prescribed amplitude and energy](#57-gmos-with-prescribed-amplitude-and-energy)
- [5.8 Prescribed frequency, energy and phase](#58-prescribed-frequency-energy-and-phase)
- [5.9 The partial differential equation of the torus](#59-the-partial-differential-equation-of-the-torus)
- [5.10 Linear stability of a torus](#510-linear-stability-of-a-torus)
- [5.11 Functions](#511-functions)
- [Sources](#sources)

## 5.1 Invariant tori

A periodic orbit is a closed curve on which the motion is described by one angle that increases uniformly with time. If two such angles with incommensurable frequencies are required, the trajectory does not close, and it remains on a surface with the shape of a torus. The following definition expresses this property, and Theorem 5.1 replaces it by a partial differential equation.

Let $f$ be the vector field of the CR3BP in the rotating frame. A state $x$ consists of position and velocity in the units of the model, and $\varphi_t(x)$ denotes the state that is reached from $x$ after the time $t$. Consider a smooth function $u(\theta_0, \theta_1)$ with values in the space of states that is periodic with the period $2\pi$ in each of the two angles. The surface that it describes is an invariant torus with quasi-periodic motion if there are two constant frequencies $\omega_0$ and $\omega_1$, in radians per unit of time, with

```math
\varphi_t\left( u(\theta_0, \theta_1) \right) = u(\theta_0 + \omega_0 t,\; \theta_1 + \omega_1 t)
\quad\text{for all angles and all } t,
\qquad\text{(5.1)}
```

```math
k_0 \omega_0 + k_1 \omega_1 \ne 0 \quad\text{for all integers } k_0, k_1 \text{ that are not both zero.}
\qquad\text{(5.2)}
```

Equation (5.1) is equation 6 of [1] and equation 5 of [5], and condition (5.2) is given in [7], section 1.1.1. By (5.1), a trajectory with an initial state on the torus remains on the torus, and both angles are linear functions of time. By (5.2), the trajectory does not close. In the following $\theta_0$ is the angle along the underlying periodic orbit and $\theta_1$ is the angle around the tube.

**Theorem 5.1 (invariance equation).** *Let $`u`$ be a smooth function with the period $`2\pi`$ in both angles and let $`\omega_0`$, $`\omega_1`$ be constants. Then (5.1) holds if and only if*

```math
\omega_0 \frac{\partial u}{\partial\theta_0} + \omega_1 \frac{\partial u}{\partial\theta_1} = f(u) .
\qquad\text{(5.3)}
```

*Proof.* Differentiation of (5.1) with respect to $t$ at $t = 0$ yields $f(u)$ on the left side and, by the chain rule, the left side of (5.3) on the right side. Conversely, let (5.3) hold and define $y(t) = u(\theta_0 + \omega_0 t, \theta_1 + \omega_1 t)$. Then $\dot y = f(y)$ and $y(0) = u(\theta_0, \theta_1)$. Since the solution of the differential equation for a given initial state is unique, $y(t) = \varphi_t(u(\theta_0, \theta_1))$, which is (5.1). ∎

Equation (5.3) is equation 6 of [4], where the equivalence is stated in section 3.2, equation 2 of [3], equation 6 of [5] and equation 1.2 of [7].

## 5.2 Tori of the linearised motion

The linearised motion about a periodic orbit provides the initial approximation of a torus for all three numerical methods.

Let $x(t)$ be a periodic orbit with the period $T_0$, let $\Phi(t, 0)$ be the state transition matrix along it, and let $M = \Phi(T_0, 0)$ be the monodromy matrix. Assume that $M$ has a pair of eigenvalues $e^{\pm i\alpha}$ on the unit circle, and let $w = w_r + i w_i$ be the eigenvector with $M w = e^{i\alpha} w$. For an amplitude $A$, the displacements

```math
\delta(\theta) = A\, \mathrm{Re}\left( w\, e^{i\theta} \right) = A \left( w_r \cos\theta - w_i \sin\theta \right)
\qquad\text{(5.4)}
```

form an ellipse ([1], equation 18; [3], equation 4; [7], equation 2.3). Because $M$ is real,

```math
M \delta(\theta) = A\, \mathrm{Re}\left( M w\, e^{i\theta} \right) = A\, \mathrm{Re}\left( w\, e^{i(\theta + \alpha)} \right) = \delta(\theta + \alpha) .
\qquad\text{(5.5)}
```

This is Proposition 2.3 with equation 19 of [1]. During one period every point of the ellipse advances by the same angle $\alpha$, and the ellipse is therefore mapped onto itself. The displacements that are propagated along the orbit form the surface $x(t) + A\thinspace \mathrm{Re}(\Phi(t, 0)\thinspace w\thinspace e^{i(\theta - \alpha t/T_0)})$, which closes after one period by (5.5) and is a torus of the linearised motion ([1], equation 21; [3], equation 5; [7], equation 2.4). Its frequencies are $2\pi/T_0$ and $\alpha/T_0$.

If the monodromy matrix has two pairs of eigenvalues on the unit circle, each pair gives a family of tori. The argument `mode` selects the pair.

## 5.3 Small divisors

The linearised motion has a torus for every amplitude $A$. In the nonlinear problem the persistence of a torus depends on the arithmetic properties of its frequencies, because small divisors occur in the Fourier series of a correction. This section shows the mechanism and quotes the condition under which the series converges.

Consider the linear equation with constant frequencies

```math
\omega_0 \frac{\partial h}{\partial\theta_0} + \omega_1 \frac{\partial h}{\partial\theta_1} = g(\theta_0, \theta_1)
\qquad\text{(5.6)}
```

for an unknown periodic function $h$, where $g$ is a given periodic function with zero mean. An equation of this form determines the generating function in the first step of a perturbation method ([8], equations 2.10 and 2.13, where $h$ is denoted by $\chi$ and $g$ is the perturbation without its mean). If both sides are expanded in Fourier series in $e^{i(k_0\theta_0 + k_1\theta_1)}$, the coefficients of the solution are

```math
h_{k_0 k_1} = \frac{g_{k_0 k_1}}{i\, (k_0\omega_0 + k_1\omega_1)}
\qquad\text{(5.7)}
```

([8], equation 2.14). By (5.2) no divisor vanishes, but divisors of small magnitude occur. The Fourier coefficients of an analytic function decrease exponentially with the order of the harmonic ([8], equation 2.18). The series of $h$ therefore converges if the frequencies satisfy the Diophantine condition

```math
\frac{1}{\lvert k_0\omega_0 + k_1\omega_1 \rvert} \le c\, \lVert k \rVert^{\nu}, \qquad c > 0, \; \nu \ge 1 ,
\qquad\text{(5.8)}
```

for all integer vectors $k = (k_0, k_1) \ne 0$ ([5], section 2.2.1; [8], equation 2.21 and page 44).

The theorem of Kolmogorov, Arnold and Moser states that an analytic Hamiltonian system that is close to an integrable, locally nondegenerate one has invariant tori with Diophantine frequencies, provided that the perturbation is sufficiently small ([8], section 3.1). The frequencies that violate (5.8) are excluded, so that a family of tori is not continuous but contains gaps due to resonances. According to [1], section 2.2.5, numerical continuation is possible in practice as long as these gaps are not too large.

## 5.4 The invariant curve of the stroboscopic map

It is not necessary to compute the torus as a surface. A single closed curve on it is sufficient, because every other point of the torus lies on a trajectory through this curve. The methods of sections 5.7 and 5.8 are based on this reduction.

Fix $\theta_0$ and consider the curve $v(\theta) = u(\theta_0, \theta)$. Define the stroboscopic time $T$ and the rotation number $\rho$ by

```math
T = \frac{2\pi}{\omega_0}, \qquad \rho = \omega_1 T
\qquad\text{(5.9)}
```

([3], page 170; [5], section 2.2.1; [9], equations 3.1 and 3.2). After the time $T$ the first angle has increased by $2\pi$ and the second one by $\rho$. Equation (5.1) then becomes

```math
\varphi_T\left( v(\theta) \right) = v(\theta + \rho) \qquad\text{for every } \theta .
\qquad\text{(5.10)}
```

The curve is invariant under the stroboscopic map $\varphi_T$ ([1], equations 7 and 8; [3], equation 19; [5], equation 7; [7], equation 1.4).

**Theorem 5.2.** *Let a closed curve $`v`$, which is not a single point, satisfy (5.10), and let $`\rho/2\pi`$ be irrational. Then*

```math
u(\theta_0, \theta_1) = \varphi_\tau\left( v\left( \theta_1 - \frac{\rho}{2\pi}\theta_0 \right) \right), \qquad \tau = \frac{\theta_0}{2\pi} T ,
\qquad\text{(5.11)}
```

*is an invariant torus with the frequencies of (5.9).*

*Proof.* The function $u$ has the period $2\pi$ in $\theta_1$ because the curve is closed. If $\theta_0$ is increased by $2\pi$, the time becomes $\tau + T$ and the argument of $v$ decreases by $\rho$. By $\varphi_{\tau+T} = \varphi_\tau \circ \varphi_T$ and (5.10), the additional time $T$ increases the argument by $\rho$ again, and the state is the same. Hence $u$ has the period $2\pi$ in $\theta_0$ as well. Propagation over the time $t$ replaces $\tau$ by $\tau + t$, which corresponds to the increase of $\theta_0$ by $\omega_0 t$. The argument of $v$ is unchanged if $\theta_1$ increases by $\rho\thinspace \omega_0 t/2\pi = \omega_1 t$, and this is (5.1). Since $\omega_1/\omega_0 = \rho/2\pi$ is irrational, condition (5.2) is satisfied. ∎

The construction is equation 9 of [1], and the theorem follows Proposition 2.1 of that work; equation 2.2 of [7] has the same form. The rotation number of a given curve is defined only up to integer multiples of $2\pi$. Different choices describe the same torus with different angle coordinates ([1], remark after Proposition 2.1).

## 5.5 Discretisation of the invariant curve

The invariant curve is represented by a truncated Fourier series, and (5.10) is imposed at a finite number of points.

Let $v_j = v(\theta_j)$ be the states at the $N$ points $\theta_j = 2\pi j/N$, $j = 0, \dots, N - 1$, where $N$ is odd. The curve between these points is the trigonometric interpolant

```math
c_k = \frac1N \sum_{j=0}^{N-1} v_j\, e^{-ik\theta_j}, \qquad
v(\theta) = \sum_{k=-(N-1)/2}^{(N-1)/2} c_k\, e^{ik\theta}
\qquad\text{(5.12)}
```

([3], page 171; [5], equation 17; [9], equations 3.13 to 3.17). For odd $N$ the wave numbers are symmetric about zero, and the series is real for real states. A rotation of the curve by $\rho$ multiplies $c_k$ by $e^{ik\rho}$, and differentiation multiplies it by $ik$ ([9], equations 3.18, 3.19 and 3.32). Substituting the first sum of (5.12) into the second one yields the real matrices of these two operations,

```math
Q_{jm}(\rho) = \frac1N \sum_k \cos\left( k(\theta_j - \theta_m + \rho) \right), \qquad
D_{jm} = -\frac1N \sum_k k \sin\left( k(\theta_j - \theta_m) \right),
\qquad\text{(5.13)}
```

so that $v(\theta_j + \rho) = \sum_m Q_{jm} v_m$ and $v'(\theta_j) = \sum_m D_{jm} v_m$. The function `tori.fourier_ops(N, rho)` returns $Q$, $dQ/d\rho$ and $D$. The discretised invariance condition is

```math
F_j = \varphi_T(v_j) - \sum_m Q_{jm}(\rho)\, v_m = 0, \qquad j = 0, \dots, N - 1 .
\qquad\text{(5.14)}
```

These are $6N$ equations for the $6N + 2$ unknowns $v_j$, $T$ and $\rho$. In [1], equation 16, the unknowns are the coefficients $c_k$. In [3], equation 21, in [5], equation 15, and in [9], equations 3.5 and 3.11, they are the states $v_j$, and the propagated curve $\varphi_T(v)$ is rotated by $-\rho$ instead, which is an equivalent condition.

## 5.6 Free parameters of the solution

The solutions of (5.10) are not isolated, and Newton's method requires additional conditions that select one of them. Their number is equal to the number of free parameters of the solution, which is determined first. The linearisation of (5.10) follows after it.

If $v(\theta)$ satisfies (5.10), then $v(\theta + \beta)$ satisfies it for every constant $\beta$; this is the same curve with a different origin of the angle. The curve $\varphi_s(v(\theta))$ satisfies it for every time $s$, because $\varphi_T$ and $\varphi_s$ commute; this is another curve on the same torus. The two parameters $\beta$ and $s$ are called phases. In addition, the tori of the CR3BP form two-parameter families ([1], section 2.2.4; [7], section 2.1.1), which can be described, for example, by the size and the Jacobi constant. The solution of (5.14) thus has four free parameters, and four conditions have to be added ([3], page 163), although the number of unknowns exceeds the number of equations by two only.

The complete system has $6N + 4$ equations for $6N + 2$ unknowns. For this situation, [7], section 2.1.5, states that no redundant equations can be identified in an obvious way and names a pseudo-inverse, as in the Gauss–Newton method, as one approach. The system for the refinement of a torus in [1], section 2.4.2, also has two equations more than unknowns, and it has full rank. In `torus_about` and `solve_phased` every Newton step is a linear least-squares problem, and convergence requires that all equations are satisfied within the tolerance.

For small changes $\delta v$, $\delta T$ and $\delta\rho$, the linearisation of $\varphi_T(v(\theta)) - v(\theta + \rho)$ in (5.14) is

```math
\delta F(\theta) = \Phi(\theta)\, \delta v(\theta) - \delta v(\theta + \rho) + f(v(\theta + \rho))\, \delta T - v'(\theta + \rho)\, \delta\rho ,
\qquad\text{(5.15)}
```

where $\Phi(\theta)$ is the derivative of $\varphi_T$ at $v(\theta)$, that is, the state transition matrix over the time $T$, and $\varphi_T(v(\theta)) = v(\theta + \rho)$ was used in the third term. The corresponding derivatives of the form with the rotation by $-\rho$ are equations 3.21, 3.23 and 3.24 of [9].

## 5.7 GMOS with prescribed amplitude and energy

The four conditions of section 5.6 can be chosen in different ways. The most direct choice prescribes the size of the torus and its Jacobi constant. It is used by the function `torus_about(po, amplitude)`, together with a division of the trajectories into arcs as in [section 3.8](03-periodic-orbits.md#38-multiple-shooting). The method is known as GMOS, after Gómez, Mondelo, Olikara and Scheeres ([1], [2]; the name is used in [3], page 159).

The first two of the following conditions select the torus by its size $s$ and its Jacobi constant $C_0$, and the other two fix the phases:

```math
\begin{aligned}
\frac1N \sum_j \lvert r_j - \bar r \rvert^2 &= s^2, &
\frac1N \sum_j C(v_j) &= C_0, \\
\frac1N \sum_j (v_j - \breve v_j) \cdot \breve v_j' &= 0, &
\frac1N \sum_j (v_j - \breve v_j) \cdot f(\breve v_j) &= 0 .
\end{aligned}
\qquad\text{(5.16)}
```

Here $r_j$ is the position contained in $v_j$, $\bar r$ is the mean of these positions, and $\breve v$ is a known reference curve close to the solution. The mean of the Jacobi constant is prescribed as in [5], equation 18, [7], equation 2.30, and [9], equation 3.12. The phase conditions are equations 2.1c1 and 2.1c2 of [7]. The first condition defines the size used here; it takes the place of the condition on the distance along the family, equation 2.1d2 of [7].

**Origin of the phase conditions.** The parameter $\beta$ of the curves $v(\theta + \beta)$ is chosen such that the mean squared distance from $\breve v$ is stationary. At $\beta = 0$ this requires $\int (v - \breve v) \cdot v'\thinspace d\theta = 0$. The integral of $(v - \breve v) \cdot (v - \breve v)' = \frac12 ( \lvert v - \breve v \rvert^2 )'$ over a period vanishes, and $v'$ can therefore be replaced by $\breve v'$:

```math
\frac{1}{2\pi} \int_0^{2\pi} (v - \breve v) \cdot \breve v'\, d\theta = 0 .
\qquad\text{(5.17)}
```

This condition is linear in the unknown curve $v$ ([4], section 3.1; [5], equations 19 to 21). The integral is approximated by the mean over the $N$ points, as in [3], page 171. The fourth condition of (5.16) imposes the same requirement on a shift along the trajectories, for which the derivative of the curve is $f(\breve v)$.

**Newton's method.** Equation (5.15) at the points $\theta_j$, with the matrix $Q$ for the rotations, and the derivatives of (5.16) form the linear system of one step. The state transition matrices $\Phi_j$ are integrated together with the trajectories.

**Multiple shooting.** For an unstable orbit the integration over a full period amplifies errors strongly. The period is therefore divided into $S$ arcs of equal duration with a curve $v^{(q)}$ at the initial time of each arc,

```math
\varphi_{T/S}\left( v^{(q)}(\theta) \right) = v^{(q+1)}(\theta) \quad (q < S - 1), \qquad
\varphi_{T/S}\left( v^{(S-1)}(\theta) \right) = v^{(0)}(\theta + \rho)
\qquad\text{(5.18)}
```

([1], section 2.2.2 and equation 14). Let $e_j^{(q)} = \varphi_{T/S}(v_j^{(q)}) - v_j^{(q+1)}$ be the defect between the arcs $q$ and $q + 1$ at the point $j$. Linearisation of the first equations of (5.18), with (5.15) for the arc $q$, yields

```math
\delta v_j^{(q+1)} = \Phi_j^{(q)}\, \delta v_j^{(q)} + \frac{1}{S} f\, \delta T + e_j^{(q)} ,
\qquad\text{(5.19)}
```

where $f$ is evaluated at the final state of the arc. Applied $S - 1$ times, this recursion expresses the change of the last curve by the change of the first one. The unknowns that remain are the first curve, $T$ and $\rho$, so that the size of the linear system does not depend on $S$.

**Procedure.** The initial approximation is the ellipse (5.4). The size is increased in steps, and a step that does not converge is halved. The invariance error is then evaluated at angles between the points $\theta_j$. While it exceeds the argument `between`, the number of points is increased, up to a maximum of 65.

## 5.8 Prescribed frequency, energy and phase

Instead of the size of the torus, one of its frequencies can be prescribed, and the phases can be fixed by a point with given angles. The formulation of GMOS by Henry and Scheeres [5] has this form and is implemented in the function `solve_phased(circle, U, w1, C=…, theta=…)`. It computes the state $u(\theta_0^\ast, \theta_1^\ast)$ at two prescribed angles on the torus with a prescribed frequency $\omega_1^\ast$ and Jacobi constant $C_0$. In [5] this formulation is used to compute heteroclinic connections between tori. The torus is selected by

```math
\frac1N \sum_j C(v_j) - C_0 = 0, \qquad \frac{\rho}{T} - \omega_1^\ast = 0
\qquad\text{(5.20)}
```

([5], equation 18, with the energy $H = -C/2$ in place of $C$).

**Moving a curve along its torus.** A reference torus $\breve u$ with the frequencies $\breve\omega_0$ and $\breve\omega_1$ defines the origin of the angles. Let $\breve v$ be its curve at the angle $\breve\theta_0$. By (5.1), propagation over the time $\Delta\theta_0/\breve\omega_0$ increases the first angle by $\Delta\theta_0$ and the second one by $\breve\omega_1\Delta\theta_0/\breve\omega_0$. The remaining part of the required increase $\Delta\theta_1$ is a rotation of the curve:

```math
(𝒬 \breve v)(\theta) = \varphi_{\Delta\theta_0/\breve\omega_0}\left( \breve v\left( \theta + \Delta\theta_1 - \frac{\breve\omega_1}{\breve\omega_0}\Delta\theta_0 \right) \right) .
\qquad\text{(5.21)}
```

This is equation 22 of [5], and it is implemented in `at_phase(circle, U, theta0, theta1)`. In the rest of this section $\breve v$ denotes the reference curve after this map.

**The phase conditions.** Both phases are fixed as in (5.17), with the partial derivatives of the reference torus in the two angles:

```math
\frac1N \sum_j (v_j - \breve v_j) \cdot \frac{\partial\breve u_j}{\partial\theta_q} = 0, \quad q = 0, 1,
\qquad
\frac{\partial\breve u}{\partial\theta_0} = \frac{1}{\breve\omega_0} \left( f(\breve v) - \breve\omega_1 \breve v' \right) .
\qquad\text{(5.22)}
```

The second equation is (5.3) solved for the derivative with respect to $\theta_0$ ([5], equations 19 to 25; [9], equation 3.33; [3], page 171).

**The derivative with respect to the frequency.** The derivative of the solution with respect to $\omega_1^\ast$ follows from the linear system of Newton's method. Let $y = (v_0, \dots, v_{N-1}, T, \rho)$ be the vector of the unknowns, and let $g(y, \omega_1^\ast) = 0$ denote (5.14), (5.20) and (5.22) together. Differentiation yields

```math
\frac{\partial g}{\partial y}\, \frac{dy}{d\omega_1^\ast} = -\frac{\partial g}{\partial\omega_1^\ast} .
\qquad\text{(5.23)}
```

The frequency occurs in the second equation of (5.20) only, so that the right side is 1 in this row and 0 in all others. The matrix is that of Newton's method, and one additional solution of the linear system is required. The corresponding derivatives in [5] are equations 38 to 42.

The function `phased_about(po, amplitude, theta=…)` applies this derivative to find the frequency that belongs to a prescribed size. Differentiating the first condition of (5.16), in which the change of $\bar r$ does not contribute because $\sum_j (r_j - \bar r) = 0$, yields

```math
\frac{d(s^2)}{d\omega_1} = \frac2N \sum_j (r_j - \bar r) \cdot \frac{dr_j}{d\omega_1} .
\qquad\text{(5.24)}
```

The reference torus is computed with `torus_about` for three quarters of the prescribed size, and Newton's method in $\omega_1$ is then applied to $s^2$. The iteration requires that the torus is a differentiable function of $\omega_1$ at constant $C_0$. This condition is violated where $\omega_1$ has an extremum along the family, and the size has to be prescribed there, as in `torus_about`.

## 5.9 The partial differential equation of the torus

The methods of the two preceding sections propagate trajectories from the invariant curve. Theorem 5.1 permits an alternative in which no trajectory is integrated: the whole surface is represented on a grid that covers both angles, and the partial differential equation (5.3) is imposed at the points of the grid. This method is implemented in the function `surface_about(po, amplitude)`. The method corresponds to PDE(DFT) of [3]; in [4] the derivatives are approximated by finite differences.

The surface is represented by its states at $N_0 \times N_1$ points $u_{ij} = u(2\pi i/N_0, 2\pi j/N_1)$, and both partial derivatives are products with the matrix $D$ of (5.13). Equation (5.3) at the grid points gives $6N_0N_1$ equations for the states and the two frequencies. The size and the Jacobi constant are prescribed on the curve $i = 0$ by the first two conditions of (5.16), and the phases are fixed by

```math
\sum_{ij} (u_{ij} - \breve u_{ij}) \cdot \frac{\partial\breve u_{ij}}{\partial\theta_q} = 0, \qquad q = 0, 1,
\qquad\text{(5.25)}
```

which is the discrete form of (5.17) for a mean over both angles ([3], equations 8a and 8b; [4], equation 7).

With these four conditions the system has two equations more than unknowns, as in section 5.6. To obtain a square system, two unfolding parameters $\kappa_0$ and $\kappa_1$ are introduced as in [7], section 2.2.2. There the vector field is augmented by multiples of the gradients of the two action variables (equation 2.11). On the torus the gradient that belongs to $\theta_q$ is $-\Lambda\thinspace \partial u/\partial\theta_q$, which follows from equation 2.17 of [7] with the matrix $\Lambda$ of (2.5), up to a factor $2\pi$ that stems from the unit of the angles. Substituting the augmented vector field into (5.3) yields

```math
\omega_0 \frac{\partial u}{\partial\theta_0} + \omega_1 \frac{\partial u}{\partial\theta_1} - f(u)
+ \kappa_0 \Lambda \frac{\partial u}{\partial\theta_0} + \kappa_1 \Lambda \frac{\partial u}{\partial\theta_1} = 0 .
\qquad\text{(5.26)}
```

According to Proposition 1 of [7], a quasi-periodic solution of the augmented system near a quasi-periodic solution of the original one has exponentially small unfolding parameters, provided that the neighbourhood can be transformed to a normal form with an exponentially small remainder. If this neighbourhood is completely filled with tori, the parameters are identically zero, and in both cases the solution can be checked afterwards ([7], page 28).

In `solve_surface` the two parameters are unknowns of the linear system of each Newton step, where their terms have the opposite sign, and their values are not retained. The convergence criterion is applied to the residual of (5.3) without the additional terms, so that an accepted solution satisfies the original equation within the tolerance.

The initial approximation is the surface of section 5.2, which also serves as the reference $\breve u$ of the first step, and the size is increased in steps as in section 5.7. The linear system has $6N_0N_1 + 4$ unknowns. The number of grid points is limited by the argument `most`, and an orbit that requires more points along $\theta_0$ is rejected with an error message. In the accuracy test of [3] for a family of quasi-periodic distant retrograde orbits in the planar Earth–Moon problem, GMOS was more accurate than PDE(DFT) at approximately the same computation time ([3], conclusions).

## 5.10 Linear stability of a torus

The linear stability of a torus is determined by the eigenvalues of the linearised stroboscopic map on the invariant curve. The corresponding eigenvectors approximate the stable and unstable manifolds near the torus.

By the linearisation of (5.10), a displacement $\delta v(\theta)$ from the curve $v$ is mapped to the displacement $\Phi(\theta)\thinspace \delta v(\theta)$ at the point $v(\theta + \rho)$, where $\Phi(\theta)$ is the state transition matrix of (5.15). A continuous field of directions $\delta v(\theta)$ that is not zero and satisfies

```math
\Phi(\theta)\, \delta v(\theta) = \lambda\, \delta v(\theta + \rho)
\qquad\text{(5.27)}
```

for every $\theta$ with one number $\lambda$ is called an invariant bundle ([5], equations 10 and 27; [6], equation 7 of the second work). At the $N$ points of section 5.5 this is the eigenvalue problem of the matrix $(Q(-\rho) \otimes I)\thinspace \mathrm{diag}(\Phi_0, \dots, \Phi_{N-1})$ with $6N$ rows ([7], section 2.4.2; [5], equations 28 to 30).

**Theorem 5.3.** *(a) If $`\delta v(\theta)`$ satisfies (5.27) with the number $`\lambda`$, then $`e^{ik\theta}\delta v(\theta)`$ satisfies it with the number $`\lambda e^{-ik\rho}`$ for every integer $`k`$. (b) Let $`\delta v_u`$ and $`\delta v_s`$ satisfy (5.27) with the numbers $`\lambda_u`$ and $`\lambda_s`$, and let $`\delta v_s \cdot \Lambda\thinspace \delta v_u`$ be different from zero at some point of the curve. Then $`\lvert\lambda_u\lambda_s\rvert = 1`$.*

*Proof.* (a) Multiplication of (5.27) by $e^{ik\theta}$ yields $\Phi(\theta) e^{ik\theta}\delta v(\theta) = \lambda e^{-ik\rho} \left[ e^{ik(\theta + \rho)}\delta v(\theta + \rho) \right]$. (b) Let $g(\theta) = \delta v_s(\theta) \cdot \Lambda\thinspace \delta v_u(\theta)$. By (5.27) and Theorem 2.3, $\lambda_s\lambda_u\thinspace g(\theta + \rho) = g(\theta)$. The maximum of $\lvert g \rvert$ over the curve is the same for $g(\theta)$ and $g(\theta + \rho)$, and it is not zero by assumption. ∎

Part (a) is stated in [7], section 2.4.2, for the operator of (5.27). Its eigenvalues therefore lie on circles about the origin of the complex plane, and all eigenvalues of one circle belong to the same direction at every point of the curve. The reciprocal moduli of the stable and unstable eigenvalues in part (b) are stated in [5], section 3.2, and in the second work of [6], section 2.3.

The function `hyperbolic_bundle(circle, stable)` returns the real eigenvalue with the largest or the smallest modulus and its direction field. The field is scaled such that the largest magnitude of its position part over the $N$ points is 1. For a small number $\varepsilon$, the states

```math
v(\theta) \pm \varepsilon\, \delta v(\theta)
\qquad\text{(5.28)}
```

are first-order approximations of points on the unstable or the stable manifold ([5], equation 9; [7], section 2.4.3). The function `torus_manifold` applies this displacement at all points of the torus. The direction at the time $\tau$ after the curve is $\Phi(\tau)\thinspace \delta v(\theta)$, as in equation 2.43 of [7] and as for periodic orbits in Theorem 4.1. There the direction is normalised such that the displacement in position has the magnitude $\varepsilon$ at every point, with the default value of $10^{-4}$ units of length. The unstable manifold is propagated forwards in time and the stable manifold backwards.

The initial states depend on two angles and the manifold also on the time of propagation, so that the stable and unstable manifolds of a two-dimensional torus are three-dimensional ([7], section 2.4.3). By the count of [section 4.4](04-manifolds.md#44-dimension-of-the-intersections-of-manifolds), a transversal intersection of two such manifolds in the five-dimensional energy level has the dimension 1 and thus consists of isolated trajectories ([10], Table 2.2).

The function `patched_connection` searches for a connection between two tori on a Poincaré section with constant $x$. The unknowns are $(\theta_a, s_a, \theta_b, s_b)$, that is, the angle $\theta$ and the time $\tau = sT$ on each torus. By default the magnitude of the velocity difference is minimised under the condition of equal position on the section. With `natural=True` the differences in position and velocity are both reduced by a least-squares method. Both searches are local and require an initial approximation.

## 5.11 Functions

| Name | Meaning |
| --- | --- |
| `tori.torus_about(po, amplitude, N=25, segments=8, mode="max")` | section 5.7; returns the invariant curve, the curves at the initial times of the arcs and the largest residual of every Newton step. `mode` is `"max"`, `"vertical"` or `"planar"` |
| `tori.phased_about(po, amplitude, theta=(0, 0))` | section 5.8 for a prescribed size; also returns the frequencies of the iteration and the derivatives with respect to the frequency |
| `tori.solve_phased(circle, U, w1, C=None, theta=(0, 0))` | section 5.8 for a prescribed frequency |
| `tori.at_phase(circle, U, theta0, theta1)` | equation (5.21) |
| `tori.surface_about(po, amplitude, N1=11)` | section 5.9; returns a `TorusSurface` |
| `tori.circle_guess(po, amplitude)`, `tori.solve_circle(model, U0, T0, rho0)` | the ellipse (5.4), and the correction without multiple shooting |
| `tori.torus_family(po, amplitudes)`, `tori.torus_continuation(circle, n=40)` | several tori: for a list of sizes, or by the pseudo-arclength method of section 3.3 at constant Jacobi constant |
| `tori.circle_stability(circle)`, `tori.hyperbolic_bundle(circle, stable)` | eigenvalues and invariant bundles, section 5.10 |
| `tori.torus_manifold(circle, stable=…, events=…)`, `tori.patched_connection(A, B, p0, events)` | manifolds of tori and connections between them |
| `tori.torus_picture(circle, U, revolutions=40)` | points of the surface and of one trajectory for a figure |

An `InvariantCircle` contains the states `U`, the stroboscopic time `T`, the rotation number `rho`, the Jacobi constant `jacobi` and the `amplitude`. Its methods are `frequencies()`, `evaluate(theta)` by (5.12), `surface()` and `invariance_error()`, which returns the invariance error, defined as the largest absolute component of the defect of (5.10) at angles between the points $\theta_j$. Lengths, velocities and times are in the units of the model.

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
8. A. Morbidelli, *Modern Celestial Mechanics: Aspects of Solar System Dynamics*. The numbers of equations and pages are those of the author's open version of November 2011.
9. B. P. McCarthy, *Cislunar trajectory design methodologies incorporating quasi-periodic structures with applications*, PhD dissertation, Purdue University (2022).
10. D. Owen, *Heteroclinic connections between quasi-periodic orbits in astrodynamics*, PhD thesis, University of Surrey (2026), doi 10.15126/thesis.902290.

Works marked † could not be opened. They are named for credit, and the equations are cited from another source.
