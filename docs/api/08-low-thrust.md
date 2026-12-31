# 8. Flights with low thrust

An electric engine thrusts for weeks or months, so its effect cannot be written as a single burn. This chapter derives the change of the mass, the cost of a slow spiral between two circular orbits, and the model of a leg with thrust that Halo uses for flights between planets. The module is [`lowthrust`](../../src/halo/lowthrust.py); the spiral is `orbit.edelbaum`. Numbers in square brackets refer to the sources at the end.

**Contents**

- [8.1 Thrust and mass](#81-thrust-and-mass)
- [8.2 Spiral between circular orbits](#82-spiral-between-circular-orbits)
- [8.3 A leg of small burns](#83-a-leg-of-small-burns)
- [8.4 Derivatives of the leg](#84-derivatives-of-the-leg)
- [8.5 A flight with flybys](#85-a-flight-with-flybys)
- [8.6 Functions](#86-functions)
- [Sources](#sources)

## 8.1 Thrust and mass

An engine with the thrust $F$ and the specific impulse $I_{sp}$ throws out propellant with the speed $c = I_{sp}\thinspace g_0$, where $g_0 = 9.80665$ m/s². Conservation of momentum gives $m\thinspace dv = -c\thinspace dm$, so

```math
F = c\, \lvert \dot m \rvert, \qquad m_1 = m_0\, e^{-\Delta v/c} .
\qquad\text{(8.1)}
```

In space the motion under gravity and thrust is

```math
\ddot r = g(r) + \frac{F}{m}\, u, \qquad \dot m = -\frac Fc \lvert u \rvert, \qquad \lvert u \rvert \le 1 ,
\qquad\text{(8.2)}
```

with the control $u$, whose direction is the direction of the thrust and whose length is the part of the full thrust that is used.

## 8.2 Spiral between circular orbits

Let the acceleration $f$ be constant and small, so that the orbit stays nearly circular. The thrust lies in the plane of the local horizon at the yaw angle $\beta$ out of the orbit plane. The size of $\beta$ is constant over one revolution, and its sign changes at the two points where the thrust out of the plane would otherwise turn the plane back.

**Theorem 8.1 (Edelbaum).** *Let $`v_1`$ and $`v_2`$ be the speeds of the two circular orbits and $`\Delta i`$ the angle between their planes. The smallest cost of a transfer of this kind is*

```math
\Delta v = \sqrt{v_1^2 + v_2^2 - 2 v_1 v_2 \cos\left( \tfrac{\pi}{2} \Delta i \right)} \quad \text{for } \Delta i \le 2 \text{ rad}, \qquad \Delta v = v_1 + v_2 \quad \text{otherwise.}
\qquad\text{(8.3)}
```

*Proof.* The energy of a circular orbit is $-v^2/2$ with $v^2 = \mu/a$, and the thrust along the velocity changes it at the rate $v f \cos\beta$. Hence $\dot v = -f\cos\beta$: the orbit becomes slower as it is raised. The thrust perpendicular to the plane turns it at the rate $f\sin\beta \cos\lambda/v$, where $\lambda$ is the angle from the line about which the plane is turned. The mean of $\lvert\cos\lambda\rvert$ over a revolution is $2/\pi$, so $\dot i = (2/\pi) f\sin\beta/v$. With $\vartheta = \frac\pi2 i$ both equations are

```math
dv = -\cos\beta\; f\,dt, \qquad v\, d\vartheta = \sin\beta\; f\,dt, \qquad
\text{so} \qquad (f\,dt)^2 = dv^2 + v^2\, d\vartheta^2 .
\qquad\text{(8.4)}
```

The right side is the square of the length element of a plane in the polar coordinates $(v, \vartheta)$. The cost $\int f\thinspace dt$ is therefore the length of a curve in this plane from $(v_1, 0)$ to $(v_2, \frac\pi2\Delta i)$. The shortest one is the straight line, and the cosine rule gives (8.3). If the angle reaches $\pi$, the shortest way leads through the origin, which corresponds to an orbit of infinite size. ∎

**Steering.** On the straight line the distance from the origin, $v\sin\beta = v_1\sin\beta_0$, is constant, and $v\cos\beta = v_1\cos\beta_0 - ft$. Therefore

```math
\tan\beta(t) = \frac{v_1\sin\beta_0}{v_1\cos\beta_0 - ft}, \qquad
\tan\beta_0 = \frac{v_2\sin(\frac\pi2\Delta i)}{v_1 - v_2\cos(\frac\pi2\Delta i)} .
\qquad\text{(8.5)}
```

The formula is due to Edelbaum [1]; the proof above is written for this guide. `orbit.edelbaum(r1, r2, di, mu)` computes (8.3).

## 8.3 A leg of small burns

`lowthrust.SimsFlanaganLeg` describes the flight between two given states with the method of Sims and Flanagan [2]. The parts, the burns in their middle and the bound on the burns are described in [3]; the calculation from both ends is derived below. The duration is divided into $N$ equal parts of length $\tau$. In the middle of each part there is one burn, and between the burns the spacecraft moves on a Kepler orbit ([section 2.4](02-propagation.md#24-two-bodies-in-closed-form)). The burn is limited by what the engine can do in the time $\tau$,

```math
\Delta v_i = \frac{F\tau}{\hat m_i}\, u_i, \qquad \lvert u_i \rvert \le 1, \qquad
m_i^+ = m_i^- \exp\left( -\frac{\lvert \Delta v_i \rvert}{c} \right),
\qquad\text{(8.6)}
```

with the masses $m_i^-$ before and $m_i^+$ after the burn. In the first half of the parts $\hat m_i = m_i^-$, and in the second half, which is computed from its end, $\hat m_i = m_i^+$.

The leg starts at the first state and is computed forwards over the first half of the parts, and from the last state it is computed backwards over the others. In the middle the two must agree:

```math
\Psi = \begin{pmatrix} r^+ - r^- \\ v^+ - v^- \\ m^+ - m^- \end{pmatrix} = 0 .
\qquad\text{(8.7)}
```

These are seven equations for the $3N$ components of the $u_i$ and the final mass. `solve()` maximises the final mass under (8.7) and $\lvert u_i \rvert \le 1$. Computing from both ends keeps the influence of every burn on the equations smaller than computing from one end would. As $N$ grows the leg approaches the solution of (8.2); a test of Halo compares the two for 10 and 20 parts.

## 8.4 Derivatives of the leg

`mismatch_jacobian` returns the derivatives of $\Psi$ with respect to both states, both masses, all $u_i$ and $\tau$. They follow from the chain rule. Let $J_x$ and $J_m$ be the derivatives of the current state $x$ and the mass $m$ with respect to all variables.

A Kepler orbit over the time $\pm\tau/2$ with the state transition matrix $\Phi$ (section 2.4) gives

```math
J_x \leftarrow \Phi J_x \pm \tfrac12 F_x\, \frac{\partial \tau}{\partial(\cdot)}, \qquad F_x = \left( v, -\frac{\mu r}{\lvert r \rvert^3} \right) .
\qquad\text{(8.8)}
```

A burn changes $v$ by $\Delta v_i = F\tau u_i/m$ in the first half and by $-\Delta v_i$ in the second, with

```math
d(\Delta v_i) = \frac{F\tau}{m}\, du_i + \frac{\Delta v_i}{\tau}\, d\tau - \frac{\Delta v_i}{m}\, dm ,
\qquad\text{(8.9)}
```

and the mass on the other side of the burn, $m' = m e^{\mp\sigma/c}$ with $\sigma = \lvert\Delta v_i\rvert$ and the upper sign in the first half, changes by

```math
dm' = e^{\mp\sigma/c} \left( dm \mp \frac mc\, d\sigma \right), \qquad d\sigma = \frac{\Delta v_i \cdot d(\Delta v_i)}{\sigma} .
\qquad\text{(8.10)}
```

At $u_i = 0$ the length $\sigma$ has no derivative. This matters, because the best solution often has parts without thrust. The class `MGALowThrust(smooth_mass=True)` therefore writes $u_i = w_i d_i$ with $\lvert d_i \rvert = 1$ and $0 \le w_i \le 1$. Then $\sigma = w_i F\tau/m$ is smooth in all variables.

## 8.5 A flight with flybys

`lowthrust.MGALowThrust` joins several legs. The unknowns are the launch date, the durations of the legs, the mass at the end of each leg, the velocities $v_\infty$ at the launch, before and after every flyby and, for an arrival without rendezvous, at the target, and all $u_i$. The conditions are

```math
\Psi_k = 0, \qquad \lvert v_{\infty,k}^+ \rvert = \lvert v_{\infty,k}^- \rvert, \qquad
\frac{v_{\infty,k}^- \cdot v_{\infty,k}^+}{\lvert v_{\infty,k}^- \rvert \lvert v_{\infty,k}^+ \rvert} \ge \cos\delta_{\max,k}, \qquad
\lvert v_{\infty,0} \rvert \le v_{\infty,\max}, \qquad \lvert u_i \rvert \le 1 ,
\qquad\text{(8.11)}
```

with $\delta_{\max}$ from (6.17) at the lowest distance allowed. The final mass is maximised with the interior-point program IPOPT, which has to be installed separately; the [installation guide](../INSTALL_GUIDE.md) describes this. `solve_certified` solves the problem twice, first with the $u_i$ and then, from that solution, with the smooth form of section 8.4. If IPOPT reports convergence in the second step, the result satisfies the first-order conditions for a local maximum. Other local maxima may exist.

## 8.6 Functions

| Name | Meaning |
| --- | --- |
| `orbit.edelbaum(r1, r2, di, mu)` | (8.3), km and km/s, `di` in rad |
| `lowthrust.Spacecraft(mass, thrust, isp)` | kg, N, s; `veff` is $c$ in km/s |
| `lowthrust.SimsFlanaganLeg(t0, x0, m0, t1, x1, sc, nseg, mu)` | section 8.3; `mismatch(u, m1)`, `mismatch_jacobian(u, m1)`, `solve()`, `to_trajectory(u, m1)` |
| `lowthrust.MGALowThrust(sequence, t0, tof, sc, …)` | section 8.5; `guess(t0, tofs)`, `guess_from_mga(problem, x)`, `solve(z0)`, `solve_certified(z0)` |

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

1. T. N. Edelbaum, *Propulsion requirements for controllable satellites*, ARS Journal 31, 1079–1089 (1961).†
2. J. A. Sims and S. N. Flanagan, *Preliminary design of low-thrust interplanetary missions*, AAS Paper 99-338 (1999).†
3. A. E. Petropoulos and J. M. Longuski, *Shape-based algorithm for the automated design of low-thrust, gravity-assist trajectories*, Journal of Spacecraft and Rockets 41, 787–796 (2004). Section on the optimisation procedure in GALLOP.

Works marked † were not available for the check; see the [introduction](README.md#sources).
