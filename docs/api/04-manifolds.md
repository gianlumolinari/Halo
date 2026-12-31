# 4. Invariant manifolds and connections

An unstable periodic orbit is left and reached along two families of trajectories, its unstable and its stable manifold. This chapter derives them, explains how two of them are joined, and shows the surfaces of zero velocity that limit where they can go. The modules are [`cr3bp`](../../src/halo/cr3bp.py), [`manifold_steps`](../../src/halo/manifold_steps.py), [`manifold_links`](../../src/halo/manifold_links.py) and [`oterma`](../../src/halo/oterma.py).

**Contents**

- [4.1 Surfaces of zero velocity](#41-surfaces-of-zero-velocity)
- [4.2 The manifolds of a periodic orbit](#42-the-manifolds-of-a-periodic-orbit)
- [4.3 Computing a manifold](#43-computing-a-manifold)
- [4.4 How often manifolds meet](#44-how-often-manifolds-meet)
- [4.5 Connections in one system](#45-connections-in-one-system)
- [4.6 Connections between two systems](#46-connections-between-two-systems)
- [4.7 Comet Oterma](#47-comet-oterma)

## 4.1 Surfaces of zero velocity

From (1.14) the speed in the turning axes is $\lvert v \rvert^2 = 2\Omega(r) - C$. It cannot be negative, so a spacecraft with the Jacobi constant $C$ stays where

```math
2\,\Omega(x, y, z) \ge C .
\qquad\text{(4.1)}
```

The surface $2\Omega = C$ is called the surface of zero velocity. Its shape changes only at values of $C$ where the gradient of $\Omega$ is zero on it, and those are the values at the five equilibrium points. With falling $C$ the region opens

1. at $C(L_1)$, between the two bodies,
2. at $C(L_2)$, from the smaller body to the outside,
3. at $C(L_3)$, from the larger body to the outside on the far side,
4. at $C(L_4) = C(L_5)$, where the forbidden part of the plane $z = 0$ disappears.

`cr3bp.zero_velocity_grid(m, C)` gives $2\Omega - C$ on a grid of the plane, `cr3bp.zero_velocity_surface(m, C)` a triangle mesh of the surface in space.

```python
import numpy as np
from halo import cr3bp
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
for name, C in sorted(((n, float(m.jacobi(np.r_[p, 0, 0, 0]))) for n, p in m.lagrange_points().items()), key=lambda q: -q[1]):
    print(name, round(C, 6))
s = cr3bp.zero_velocity_surface(m, 3.17)
print("mesh with", len(s["vertices"]), "points and", len(s["faces"]), "triangles")
```

## 4.2 The manifolds of a periodic orbit

Let the orbit $x(t)$ have the period $T$ and the monodromy matrix $M$ with a real eigenvalue $\lambda_u$, $\lvert\lambda_u\rvert > 1$. By Theorem 3.6 there is also $\lambda_s = 1/\lambda_u$. Let $w_u$ and $w_s$ be the eigenvectors.

**Theorem 4.1.** *The directions $`w_u(t) = \Phi(t, 0)\thinspace w_u`$ are the eigenvectors of the monodromy matrix that starts at $`x(t)`$, for the same eigenvalue, and $`w_u(t + T) = \lambda_u w_u(t)`$.*

*Proof.* The monodromy matrix from $x(t)$ is $M_t = \Phi(t + T, t) = \Phi(t + T, T)\thinspace \Phi(T, 0)\thinspace \Phi(t, 0)^{-1}$. As the orbit is periodic, $\Phi(t + T, T) = \Phi(t, 0)$, so $M_t = \Phi(t, 0)\thinspace M\thinspace \Phi(t, 0)^{-1}$ and $M_t w_u(t) = \Phi(t, 0) M w_u = \lambda_u w_u(t)$. For the second statement, $\Phi(t + T, 0) = \Phi(t, 0) M$. ∎

One eigenvector and the matrix $\Phi$ along one revolution therefore give the direction at every point of the orbit. A small error in this direction grows, without changing its direction relative to the orbit, by the factor $\lambda_u$ per revolution. The **unstable manifold** $W^u$ is the set of all states whose trajectories approach the orbit for $t \to -\infty$, and the **stable manifold** $W^s$ those that approach it for $t \to +\infty$. By the stable manifold theorem they are smooth surfaces, invariant under the flow, that touch the planes of $f$ and $w_u$, and of $f$ and $w_s$, at every point of the orbit. The theorem is Theorem 3.2.1 of S. Wiggins, *Introduction to Applied Nonlinear Dynamical Systems and Chaos*, 2nd edition (Springer, 2003), for a point of rest. The orbit is such a point for the map that follows every trajectory for the time $T$ back to a plane across the orbit, and the theorem holds for maps as well. The surfaces have two dimensions if there is one such pair of eigenvalues: one along the trajectories and one across.

**Theorem 4.2.** *All states on $`W^u`$ and $`W^s`$ have the Jacobi constant of the orbit, and $`\nabla C \cdot w_u = 0`$.*

*Proof.* $C$ is constant along a trajectory on $W^u$ and continuous, and the trajectory approaches the orbit, so the value is that of the orbit. For the second part, Theorem 3.6 gives $\nabla C^{\mathsf T} w_u = \nabla C^{\mathsf T} M w_u = \lambda_u \nabla C^{\mathsf T} w_u$, which is possible only for zero because $\lambda_u \ne 1$. ∎

**Symmetry.** If the orbit is its own mirror image under $G$ of Theorem 3.1, then $W^s = G\thinspace W^u$. *Proof.* If $x(t)$ approaches the orbit for $t \to -\infty$, then $Gx(-t)$ is a solution that approaches it for $t \to +\infty$. ∎

## 4.3 Computing a manifold

The starting states are taken at $n$ points of the orbit, a small distance $\varepsilon$ away along the unstable or the stable direction,

```math
x_0^{\pm}(t_i) = x(t_i) \pm \varepsilon\, \frac{w(t_i)}{\lvert w_r(t_i) \rvert},
\qquad\text{(4.2)}
```

where $w_r$ is the part of $w$ in the positions, so that $\varepsilon$ is a distance in space. The two signs are the two branches. Those of an L1 orbit lead towards the smaller and towards the larger body. The unstable manifold is flown forwards, the stable one backwards.

**The size of $\varepsilon$.** The straight line (4.2) misses the curved manifold by a distance of the order of $\varepsilon^2$, and the Jacobi constant of the start differs from that of the orbit by a term of the same order, because by Theorem 4.2 the first order is zero. A smaller $\varepsilon$ is more accurate and costs time near the orbit, where a revolution multiplies the distance only by $\lambda_u$. The default is 50 km in `cr3bp.manifold`, and in `manifold_links` the smaller of 50 km and $10^{-5}$ times the distance of the bodies. `manifold_steps.build` returns the error of (4.2) for several values of $\varepsilon$.

| Name | Meaning |
| --- | --- |
| `cr3bp.manifold(orbit, stable=…, branch=1, n=200, eps_km=50, t_max=10, events=None)` | the starting states, `phases`, `seeds`, and all trajectories, `result`, a `BatchResult` |
| `W.crossings(k)` | phase, time and state of the $k$-th crossing of the first event |
| `W.tubes(n_traj)` | trajectories for drawing |
| `cr3bp.manifold_directions(orbit)` | $\lambda_u$, $w_u$, $w_s$ at the start of the orbit |
| `manifold_links.branch_into(orbit, stable, realm)` | the sign of the branch that leads to `"secondary"`, `"primary"` or `"outside"` |
| `manifold_steps.build(orbit)` | every step from the monodromy matrix to the section with its numbers, for study |

The first crossings of a section by a manifold form a closed curve, the cut through the tube. For planar orbits the tube separates the states that pass through the neck from those that turn back, at the same energy.

```python
import numpy as np
from halo import cr3bp, manifold_links
from halo.models import CR3BP
from halo.propagate import section

m = CR3BP.system("earth-moon")
o = manifold_links.lyapunov(m, "L1", C=3.17)
lam, wu, ws = cr3bp.manifold_directions(o)
print("eigenvalue", lam, " gradient of C along the unstable direction", cr3bp._jacobi_grad(m, o.x0) @ wu / np.linalg.norm(wu))
W = cr3bp.manifold(o, stable=False, branch=manifold_links.branch_into(o, False, "secondary"), n=60, eps_km=1.0, events=[section(0, 1 - m.mu, terminal=1)])
phase, t, x = W.crossings(1)
print(len(t), "of 60 trajectories reach the Moon's x; largest difference of C from the orbit", abs(m.jacobi(x) - o.jacobi).max())
```

## 4.4 How often manifolds meet

A trajectory that lies on the unstable manifold of an orbit A and on the stable manifold of an orbit B leaves A and arrives at B without a burn. It is called **heteroclinic**, or **homoclinic** if A and B are the same. Whether such trajectories can be expected follows from counting dimensions.

Two surfaces of dimensions $p$ and $q$ in a space of dimension $n$ are called transversal at a common point if their tangent spaces together span the whole space. They then meet in a set of dimension $p + q - n$ (Wiggins 2003, Definition 12.2.1 and equation (12.2.2)), and a small change of the surfaces does not destroy the meeting. If the number is negative they miss each other, and any accidental meeting is destroyed by a small change. The meeting of two manifolds consists of trajectories, so the number has to be at least 1.

- **Planar orbits.** The states of one energy form a space of dimension $4 - 1 = 3$, and $2 + 2 - 3 = 1$. Connections between planar orbits with the same $C$ are to be expected. They persist when $C$ is changed a little.
- **Spatial orbits.** The energy level has dimension 5, and $2 + 2 - 5 = -1$. There is no connection in general. Choosing the energy adds one free number, which gives 0 and is still not enough.
- **Symmetric homoclinic trajectories** are the exception. By $W^s = G W^u$ it is enough that a trajectory of $W^u$ crosses the plane $y = 0$ at a right angle, since the second half is then its mirror image. The first crossings of the plane form a curve, and a right angle means two conditions, $\dot x = \dot z = 0$. The place on the curve and the energy are two free numbers. Such connections exist at isolated energies.
- **Tori.** The manifolds of the two-dimensional tori of [chapter 5](05-tori.md) have dimension 3, and $3 + 3 - 5 = 1$. Connections between tori are again to be expected, and they come in families.

If the orbits have different Jacobi constants a burn is needed in any case. At a common point the speeds are $\sqrt{2\Omega - C_A}$ and $\sqrt{2\Omega - C_B}$, and therefore

```math
\Delta v \ge \left\lvert \sqrt{2\Omega - C_A} - \sqrt{2\Omega - C_B} \right\rvert .
\qquad\text{(4.3)}
```

*Proof.* The difference of two vectors is at least as long as the difference of their lengths. ∎

## 4.5 Connections in one system

`manifold_links.connect(A, B)` finds the connections between two orbits of the same system. Both manifolds are followed to a section, $x = 1 - \mu$ for the region of the smaller body and $y = 0$ for the others, and compared there.

**Planar orbits with the same $C$.** On $x = 1 - \mu$ the state is fixed by $(y, \dot y)$, since $\dot x$ follows from $C$ up to its sign. Each manifold gives a closed curve in this plane, and every intersection of the two curves at which $\dot x$ has the same sign is a connection. The intersection of the two polygons is the first guess. It is corrected in the four unknowns phase and time on A, $(\tau_A, t_A)$, and on B, $(\tau_B, t_B)$, with the four equations

```math
x_A = 1 - \mu, \qquad x_B = 1 - \mu, \qquad y_A = y_B, \qquad \dot y_A = \dot y_B .
\qquad\text{(4.4)}
```

These are the heteroclinic connections of W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Heteroclinic connections between periodic orbits and resonance transitions in celestial mechanics*, Chaos 10, 427 (2000).

**Spatial orbits.** The curves of the two cuts are compared in the two coordinates of the position, $(y, z)$. An intersection there is a point that both manifolds pass, with different velocities. Equation (4.4) with $z_A = z_B$ in place of the last condition makes the positions equal, and the difference of the velocities is the burn. `scan_energy` repeats this for several values of $C$ and narrows down the lowest burn. `natural` adds $C$ to the unknowns and asks for the full state. According to section 4.4 it succeeds near a symmetric homoclinic trajectory and otherwise returns `None`.

**Planar orbits with different $C$.** Pairs of points at the same position on the section are compared and the smallest difference of the velocities is refined.

| Name | Meaning |
| --- | --- |
| `manifold_links.family(m, "L1", kind)` | the unstable members of a family with a monotonic Jacobi constant; `kind` from `manifold_links.FAMILIES` |
| `manifold_links.connect(A, B=None, realm="secondary", max_crossings=2, n=240)` | all connections found, as a dictionary with `connections`, both manifolds and the cuts; without `B` the homoclinic ones |
| `manifold_links.scan_energy(family_a, family_b, steps=10)` | the smallest burn against the Jacobi constant |
| `manifold_links.natural(family_a, family_b, start)` | a connection without a burn near a given one |
| `manifold_links.search(system, orbit_a, orbit_b, size)` | the complete task from names such as `"L2 halo (north)"` |

A `Connection` has the phases `tau_a`, `tau_b`, the times `t_a`, `t_b`, the two states where the parts meet, the burn `dv` in km/s, and `arcs()` with both parts.

```python
from halo import manifold_links

r = manifold_links.search("earth-moon", "L1 Lyapunov", "L2 Lyapunov", size=0.2, n=120)
m = r["po_a"].model
print("Jacobi constants", r["po_a"].jacobi, r["po_b"].jacobi)
for c in r["res"]["connections"][:3]:
    print(f"time {c.tof * m.tstar / 86400:6.2f} d, burn {c.dv * 1e3:.1e} m/s, gap in the full state {abs(c.x_patch_a - c.x_patch_b).max():.1e}")
```

## 4.6 Connections between two systems

The Sun–Earth and the Earth–Moon system share the Earth. A trajectory that leaves an orbit of the first system on its unstable manifold can be joined near the Earth to the stable manifold of an orbit of the second. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Low energy transfer to the Moon*, Celestial Mechanics and Dynamical Astronomy 81, 63–73 (2001), designed a transfer to the Moon with two coupled three-body systems in this way. Each part is computed in its own system, without the third body of the other.

`manifold_links.connect_systems(A, B)` describes both manifolds relative to the common body in axes that do not turn. In a turning frame with that body at $(x_b, 0, 0)$ the position is $(X, Y) = (x - x_b, y)$ and the velocity $(\dot x - Y, \dot y + X)$, by Lemma 1.1. The radial and the transverse part are

```math
v_r = \frac{X(\dot x - Y) + Y(\dot y + X)}{\varrho}, \qquad
v_t = \frac{X(\dot y + X) - Y(\dot x - Y)}{\varrho}, \qquad \varrho = \sqrt{X^2 + Y^2} .
\qquad\text{(4.5)}
```

The angle between the two pairs of bodies depends on the date and is free. A rotation about the common body changes neither $\varrho$ nor $v_r$ nor $v_t$, so two points can be joined if they have the same $\varrho$ and the same height $z$. The burn is

```math
\Delta v = \sqrt{(v_{r,B} - v_{r,A})^2 + (v_{t,B} - v_{t,A})^2 + (\dot z_B - \dot z_A)^2} .
\qquad\text{(4.6)}
```

The planes of the two systems are taken as one. The function compares all pairs of points, refines the best and returns the burn, the distance of the joint, the angle between the systems and both manifolds. `manifold_links.inertial_view` turns the result into one picture.

```python
import math
from halo import manifold_links

r = manifold_links.search_systems("sun-earth", "earth-moon", "L2 Lyapunov", "L2 Lyapunov", size=0.3, n=24)["res"]
print("shared body", r["body"], " burn [m/s]", round(r["dv"] * 1e3, 1), " distance of the joint [km]", round(r["r_patch"]))
print("angle between the two systems [deg]", round(math.degrees(r["phase"]), 1))
```

## 4.7 Comet Oterma

The comet 39P/Oterma passed Jupiter at 0.165 au in 1937 and moved from outside to inside the orbit of Jupiter. In 1963 it passed at 0.095 au and moved outside again. Between the two it made about three revolutions while Jupiter made two, and before and after it about two while Jupiter made three. Koon, Lo, Marsden and Ross (2000) explain such transitions with the manifolds of the orbits about L1 and L2. `oterma` compares the comet's ephemeris from JPL Horizons, stored with the library, with a trajectory of the circular problem.

| Name | Meaning |
| --- | --- |
| `oterma.model()` | the Sun–Jupiter system |
| `oterma.real(year)` | the comet's state in the turning axes, for one or many years |
| `oterma.three_body(year)` | the trajectory of the circular problem fitted to it |
| `oterma.period_ratio(x)`, `oterma.real_period_ratio(year)` | the comet's period divided by that of Jupiter, which is the number of revolutions of Jupiter per revolution of the comet |
| `oterma.gates()` | the Lyapunov orbits at the comet's Jacobi constant with their manifolds |
| `oterma.summary()` | the numbers used in the application |

```python
from halo import oterma

for name, d in ((k, oterma.summary()[k]) for k in ("real", "model")):
    dates = [round(year, 1) for year, _ in d["passages"]]
    print(f"{name:6s} passages {dates} at {[round(a, 3) for a in d['distance_au']]} au; revolutions of Jupiter per revolution of the comet {d['before']:.2f}, {d['between']:.2f}, {d['after']:.2f}")
```
