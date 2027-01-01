# 8. Low-thrust trajectories

Electric propulsion operates over weeks or months, so that its effect cannot be represented by a single impulsive manoeuvre. This chapter treats the variation of the mass during a thrust phase, the total Δv of a slow transfer between two circular orbits, and the transcription of an interplanetary leg with low thrust into a problem with finitely many variables. The module is [`lowthrust`](../../src/halo/lowthrust.py), and the transfer between circular orbits is evaluated by `orbit.edelbaum`. Numbers in square brackets refer to the sources at the end.

**Contents**

- [8.1 Thrust and propellant mass](#81-thrust-and-propellant-mass)
- [8.2 Transfers between circular orbits](#82-transfers-between-circular-orbits)
- [8.3 The Sims–Flanagan leg](#83-the-simsflanagan-leg)
- [8.4 Derivatives of the leg](#84-derivatives-of-the-leg)
- [8.5 Low-thrust trajectories with flybys](#85-low-thrust-trajectories-with-flybys)
- [8.6 Functions](#86-functions)
- [Sources](#sources)

## 8.1 Thrust and propellant mass

An engine that operates for a long time changes the velocity and, through the consumption of propellant, the mass of the spacecraft. The two changes are related by the conservation of momentum. Let $F$ be the thrust, $I_{sp}$ the specific impulse in seconds and $m$ the mass. The effective exhaust velocity is $c = I_{sp}\thinspace g_0$ with $g_0 = 9.80665$ m/s² ([1], equation 11.21). In the absence of external forces the conservation of momentum gives $m\thinspace dv = -c\thinspace dm$, and hence ([1], equations 11.19 and 11.26)

```math
F = c\, \lvert \dot m \rvert, \qquad m_1 = m_0\, e^{-\Delta v/c} ,
\qquad\text{(8.1)}
```

where $m_0$ and $m_1$ are the masses before and after a velocity change of the magnitude $\Delta v$. Let $r$ be the position and $g(r)$ the gravitational acceleration. The motion under gravitation and thrust satisfies ([1], equations 6.25 and 6.28; [2], section 4.1)

```math
\ddot r = g(r) + \frac{F}{m}\, u, \qquad \dot m = -\frac Fc \lvert u \rvert, \qquad \lvert u \rvert \le 1 .
\qquad\text{(8.2)}
```

Here $F$ is the maximum thrust, and the control $u$ is a vector whose direction is that of the thrust and whose magnitude, the throttle, is the ratio of the applied to the maximum thrust.

## 8.2 Transfers between circular orbits

With a small thrust acceleration a spacecraft can change from one circular orbit to another through a sequence of nearly circular orbits. The total Δv of such a transfer between orbits of different radius and inclination has a closed form, which is due to Edelbaum [3]. The assumptions are the following ([4], section 2.1; [5], pp. 1–2).

- The magnitude $f$ of the thrust acceleration is constant and small compared with the gravitational acceleration, so that the orbit remains approximately circular and its elements can be averaged over a revolution.
- The thrust is perpendicular to the radius vector and forms the angle $\beta$ with the orbital plane, the yaw angle.
- The magnitude of $\beta$ is constant over one revolution. Its sign changes at the two points at an angular distance of 90° from the line of nodes, the intersection of the initial and the final orbital plane, where the rate of change of the inclination due to a constant out-of-plane thrust changes its sign.

**Theorem 8.1 (Edelbaum).** *Let the assumptions above hold, let $`v_1`$ and $`v_2`$ be the magnitudes of the velocity on the initial and the final circular orbit, and let $`\Delta i`$ be the angle between the orbital planes in radians. The smallest total velocity change of such a transfer is*

```math
\Delta v = \sqrt{v_1^2 + v_2^2 - 2 v_1 v_2 \cos\left( \tfrac{\pi}{2} \Delta i \right)} \quad \text{for } \Delta i \le 2 \text{ rad}, \qquad \Delta v = v_1 + v_2 \quad \text{otherwise.}
\qquad\text{(8.3)}
```

See [5], equation 24, and [6], equation 6, with the limit of 2 rad.

*Proof.* The energy per unit mass of a circular orbit is $-v^2/2$ with $v^2 = \mu/a$, and the component of the thrust along the velocity changes it at the rate $v f \cos\beta$. This gives $\dot v = -f\cos\beta$. The component perpendicular to the plane changes the inclination at the rate $f\sin\beta \cos\lambda/v$, where $\lambda$ is the angle from the line of nodes. Since the sign of $\beta$ changes with that of $\cos\lambda$, the average over a revolution contains the mean $2/\pi$ of $\lvert\cos\lambda\rvert$, and $\dot i = (2/\pi) f\sin\beta/v$. These are the averaged rates of [4], equation 2. With $\vartheta = \frac\pi2 i$ they are

```math
dv = -\cos\beta\; f\,dt, \qquad v\, d\vartheta = \sin\beta\; f\,dt, \qquad
\text{so} \qquad (f\,dt)^2 = dv^2 + v^2\, d\vartheta^2 .
\qquad\text{(8.4)}
```

The right side is the square of the line element of a plane in the polar coordinates $(v, \vartheta)$. The total velocity change $\int f\thinspace dt$ is therefore the length of a curve in this plane from $(v_1, 0)$ to $(v_2, \frac\pi2\Delta i)$. For $\frac\pi2\Delta i \le \pi$ the shortest curve is the straight line, and the law of cosines gives (8.3). For larger angles the shortest curve consists of two radial segments through the origin with the length $v_1 + v_2$. The origin $v = 0$ corresponds to a circular orbit of infinite radius. The interpretation of (8.3) as a vector difference with the angle $\frac\pi2\Delta i$ is given in [5], p. 5. There the formula is derived from the first-order conditions of an optimal control problem. ∎

**Steering.** Along the straight line its distance from the origin, $v\sin\beta = v_1\sin\beta_0$, is constant ([5], equation 17), and by (8.4) $v\cos\beta = v_1\cos\beta_0 - ft$. The initial angle $\beta_0$ follows from the triangle with the sides $v_1$, $v_2$ and $\Delta v$ ([5], equation 22). This gives

```math
\tan\beta(t) = \frac{v_1\sin\beta_0}{v_1\cos\beta_0 - ft}, \qquad
\tan\beta_0 = \frac{v_2\sin(\frac\pi2\Delta i)}{v_1 - v_2\cos(\frac\pi2\Delta i)} .
\qquad\text{(8.5)}
```

**Implementation.** The function `orbit.edelbaum(r1, r2, di, mu)` computes (8.3). The result is the optimum for a constant magnitude of $\beta$ within each revolution and not for general steering. For a transfer from a low Earth orbit to the geostationary orbit with a change of inclination of 28.5°, [5], p. 5, gives 5903 m/s for (8.3) and 5768 m/s if $\beta$ also varies within a revolution.

## 8.3 The Sims–Flanagan leg

The direction and the magnitude of the thrust on an interplanetary leg are functions of time. For a numerical optimisation these functions have to be represented by a finite number of variables. The transcription of Sims and Flanagan [7], described in [2], section 2, and [8], p. 1, is implemented in the class `lowthrust.SimsFlanaganLeg` for the trajectory between two given states. The duration of the leg is divided into $N$ segments of equal length $\tau$. The thrust of each segment is replaced by one impulsive velocity change $\Delta v_i$ at its midpoint, and between these impulses the spacecraft moves on a two-body orbit ([section 2.4](02-propagation.md#24-two-body-propagation-in-closed-form)). The magnitude of an impulse is limited to the velocity change at full thrust during the time $\tau$ ([2], equations 1 and 2),

```math
\Delta v_i = \frac{F\tau}{\hat m_i}\, u_i, \qquad \lvert u_i \rvert \le 1, \qquad
m_i^+ = m_i^- \exp\left( -\frac{\lvert \Delta v_i \rvert}{c} \right),
\qquad\text{(8.6)}
```

where $m_i^-$ and $m_i^+$ are the masses before and after the impulse. The mass $\hat m_i$ is the one that is known when the impulse is computed: $\hat m_i = m_i^-$ in the first half of the segments, and $\hat m_i = m_i^+$ in the second half, which is propagated backwards.

From the initial state and mass the leg is propagated forwards over the first half of the segments, and from the final state and mass it is propagated backwards over the others. Let the superscripts $+$ and $-$ denote the results of the forward and of the backward propagation at the match point in the middle. The leg is a solution if the mismatch vanishes ([2], equation 3; [8], equation 1),

```math
\Psi = \begin{pmatrix} r^+ - r^- \\ v^+ - v^- \\ m^+ - m^- \end{pmatrix} = 0 .
\qquad\text{(8.7)}
```

These are seven equations for the $3N$ components of the vectors $u_i$ and the final mass. The method `solve()` maximises the final mass subject to (8.7) and $\lvert u_i \rvert \le 1$. The propagation from both ends reduces the sensitivity of the constraints to the controls compared with a propagation from one end ([8], p. 3).

The transcription approximates the solution of (8.2) with continuous thrust. Its error is examined in a test of the library, in which the controls of a leg with 10 and with 20 segments are applied as continuous thrust. The position error at the final time for 20 segments is less than 0.4 times that for 10 segments. This is numerical evidence for one example and not a general estimate of the error.

## 8.4 Derivatives of the leg

The controls are determined by an optimisation method that requires the derivatives of the constraints. The function `mismatch_jacobian` returns the derivatives of $\Psi$ with respect to both boundary states, both masses, all $u_i$ and $\tau$. They are obtained by applying the chain rule to (8.6) and to the two-body arcs in the order of the propagation. The same principle is described for a leg with piecewise constant thrust in [8], section III.A. Let $J_x$ and $J_m$ be the derivatives of the current state $x = (r, v)$ and of the current mass $m$ with respect to all variables.

A two-body arc of the duration $\pm\tau/2$ with the state transition matrix $\Phi$ of [section 2.4](02-propagation.md#24-two-body-propagation-in-closed-form) and the gravitational parameter $\mu$ changes $J_x$ according to

```math
J_x \leftarrow \Phi J_x \pm \tfrac12 F_x\, \frac{\partial \tau}{\partial(\cdot)}, \qquad F_x = \left( v, -\frac{\mu r}{\lvert r \rvert^3} \right) ,
\qquad\text{(8.8)}
```

where $F_x$ is the time derivative of the state at the end of the arc. The upper sign applies to the first half of the segments and the lower sign to the second half. An impulse changes $v$ by $\Delta v_i = F\tau u_i/m$ in the first half and by $-\Delta v_i$ in the second half. The differential of (8.6) is

```math
d(\Delta v_i) = \frac{F\tau}{m}\, du_i + \frac{\Delta v_i}{\tau}\, d\tau - \frac{\Delta v_i}{m}\, dm .
\qquad\text{(8.9)}
```

With $\sigma = \lvert\Delta v_i\rvert$ the mass on the other side of the impulse is $m' = m e^{\mp\sigma/c}$ from (8.6), and its differential is

```math
dm' = e^{\mp\sigma/c} \left( dm \mp \frac mc\, d\sigma \right), \qquad d\sigma = \frac{\Delta v_i \cdot d(\Delta v_i)}{\sigma} .
\qquad\text{(8.10)}
```

The magnitude $\sigma$ is not differentiable at $u_i = 0$. This case is relevant, because optimal solutions can contain segments without thrust. The class `MGALowThrust(smooth_mass=True)` therefore uses the form $u_i = w_i d_i$ with a unit vector $d_i$ and a throttle $0 \le w_i \le 1$. Then $\sigma = w_i F\tau/m$ is a smooth function of all variables. A parametrisation of this kind is described in [8], section III.B, with the condition $\lvert d_i \rvert \le 1$ instead of a unit vector.

## 8.5 Low-thrust trajectories with flybys

Several legs of the type of section 8.3 can be connected by flybys and optimised together. This problem is formulated by the class `lowthrust.MGALowThrust`. The variables are the launch epoch, the durations of the legs, the mass at the end of each leg, all controls $u_i$, and the hyperbolic excess velocities $v_\infty$ relative to the planets. The latter are taken at the launch, before and after every flyby and, for an arrival without rendezvous, at the target. A flyby is represented by an instantaneous rotation of the excess velocity: its magnitude is preserved and its turn angle is limited by the smallest admissible periapsis distance ([1], equations 8.52 to 8.54, pp. 426–427, and section 8.9, p. 433). The constraints are

```math
\Psi_k = 0, \qquad \lvert v_{\infty,k}^+ \rvert = \lvert v_{\infty,k}^- \rvert, \qquad
\frac{v_{\infty,k}^- \cdot v_{\infty,k}^+}{\lvert v_{\infty,k}^- \rvert \lvert v_{\infty,k}^+ \rvert} \ge \cos\delta_{\max,k}, \qquad
\lvert v_{\infty,0} \rvert \le v_{\infty,\max}, \qquad \lvert u_i \rvert \le 1 .
\qquad\text{(8.11)}
```

The first condition is (8.7) for the leg $k$. The superscripts $-$ and $+$ of $v_{\infty,k}$ denote the values before and after the flyby $k$, and the largest turn angle $\delta_{\max,k}$ follows from (6.16) at the smallest admissible distance. The fourth condition limits the excess velocity at the launch, and the last one is the limit of the thrust from (8.6), in the same form as in [9], equation 5. Constraints of these types for a trajectory with several legs are listed in [8], section II.C.

The final mass is maximised with the interior-point program IPOPT, which has to be installed separately, see the [installation guide](../INSTALL_GUIDE.md). The method `solve_certified` solves the problem twice: first with the controls $u_i$, and then, from this solution, with the smooth form of [section 8.4](#84-derivatives-of-the-leg). If IPOPT reports convergence in the second step, the result satisfies the first-order conditions for a local maximum within the tolerances of the program. Other local maxima with a larger final mass are not excluded.

## 8.6 Functions

| Name | Meaning |
| --- | --- |
| `orbit.edelbaum(r1, r2, di, mu)` | total Δv from (8.3) in km/s; radii in km, `di` in rad, `mu` in km³/s² |
| `lowthrust.Spacecraft(mass, thrust, isp)` | mass in kg, thrust in N, specific impulse in s; `veff` is $c$ in km/s |
| `lowthrust.SimsFlanaganLeg(t0, x0, m0, t1, x1, sc, nseg, mu)` | the leg of [section 8.3](#83-the-simsflanagan-leg); `mismatch(u, m1)`, `mismatch_jacobian(u, m1)`, `solve()`, `to_trajectory(u, m1)` |
| `lowthrust.MGALowThrust(sequence, t0, tof, sc, …)` | the problem of [section 8.5](#85-low-thrust-trajectories-with-flybys); `guess(t0, tofs)`, `guess_from_mga(problem, x)`, `solve(z0)`, `solve_certified(z0)` |

The example integrates the averaged rates (8.4) with the steering (8.5) and compares the final velocity and inclination with those prescribed in (8.3). It then compares the derivatives of [section 8.4](#84-derivatives-of-the-leg) with central differences and maximises the final mass of a leg from the Earth to Mars.

```python
import numpy as np
from halo import constants as C
from halo.lowthrust import SimsFlanaganLeg, Spacecraft
from halo.mga import jpl_lp_state
from halo.orbit import edelbaum

# Theorem 8.1: the averaged equations with the steering (8.5)
mu, r1, r2, di = C.GM["EARTH"], 7000.0, 42164.0, np.radians(28.5)
v1, v2, th = np.sqrt(mu / r1), np.sqrt(mu / r2), np.pi / 2 * di
b0 = np.arctan2(v2 * np.sin(th), v1 - v2 * np.cos(th))
dv = edelbaum(r1, r2, di, mu)
s = np.linspace(0, dv, 200001)                                  # f t
v = np.hypot(v1 * np.sin(b0), v1 * np.cos(b0) - s)
rate = (2 / np.pi) * v1 * np.sin(b0) / v**2                     # di/d(f t)
print("cost [km/s]", dv, " final speed", v[-1] - v2, " plane turned by", np.degrees(np.sum(rate[1:] + rate[:-1]) * s[1] / 2))

# a leg from the Earth to Mars, and the derivatives (8.8) to (8.10) against differences
t0, t1 = 1000.0, 1450.0
a, b = (np.concatenate(jpl_lp_state(p, t)) for p, t in (("earth", t0), ("mars", t1)))
leg = SimsFlanaganLeg(t0 * 86400, a, 1500.0, t1 * 86400, b, Spacecraft(1500.0, 0.5, 3000.0), nseg=10)
u = np.random.default_rng(0).uniform(-0.5, 0.5, (10, 3))
F, D = leg.mismatch_jacobian(u, 1300.0)
h = np.zeros((10, 3)); h[3, 1] = 1e-5
print("largest relative difference:", np.max(np.abs((leg.mismatch(u + h, 1300.0) - leg.mismatch(u - h, 1300.0)) / 2e-5 / D[:, 14 + 10] - 1)))
r = leg.solve()
print("final mass [kg]", round(r["m_final"], 2), " feasible:", r["success"])
```

## Sources

1. H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed., Butterworth-Heinemann (2014).
2. C. H. Yam, D. Izzo and F. Biscani, *Towards a high fidelity direct transcription method for optimisation of low-thrust trajectories*, arXiv:1004.4539 (2010).
3. T. N. Edelbaum, *Propulsion requirements for controllable satellites*, ARS Journal 31, 1079–1089 (1961).†
4. M. Cerf, *Low-thrust transfer between circular orbits using natural precession*, arXiv:1503.00644 (2015).
5. M. Martinez-Sanchez and P. Lozano, *Space Propulsion*, lecture notes of course 16.522, session 7: *Sub-optimal climb and plane change*, MIT OpenCourseWare (2015).
6. E. Choi and K. Ho, *Orbital depot location optimization for satellite constellation servicing with low-thrust transfers*, arXiv:2502.15914 (2025).
7. J. A. Sims and S. N. Flanagan, *Preliminary design of low-thrust interplanetary missions*, AAS Paper 99-338 (1999).†
8. D. Izzo, H. Holt, G. Acciarini, L. Beauregard and Y. Shimane, *A practical guide to implementing zero-order-hold interplanetary trajectory legs*, arXiv:2605.11043 (2026).
9. D. Izzo, D. Hennes, L. F. Simões and M. Märtens, *Designing complex interplanetary trajectories for the Global Trajectory Optimization Competitions*, arXiv:1511.00821 (2016).

Works marked † could not be opened. They are named for credit, and the equations are cited from another source.
