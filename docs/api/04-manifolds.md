# 4. Invariant manifolds and connections

The trajectories that asymptotically depart from or approach an unstable periodic orbit form its unstable and its stable manifold. This chapter describes the zero-velocity surfaces that bound the motion in the CR3BP, the definition and the numerical computation of the invariant manifolds, and the computation of connections between the manifolds of two orbits. The modules are [`cr3bp`](../../src/halo/cr3bp.py), [`manifold_steps`](../../src/halo/manifold_steps.py), [`manifold_links`](../../src/halo/manifold_links.py) and [`oterma`](../../src/halo/oterma.py). The numbers in square brackets refer to the sources at the end.

**Contents**

- [4.1 Zero-velocity surfaces](#41-zero-velocity-surfaces)
- [4.2 The manifolds of a periodic orbit](#42-the-manifolds-of-a-periodic-orbit)
- [4.3 Computation of a manifold](#43-computation-of-a-manifold)
- [4.4 Dimension of the intersections of manifolds](#44-dimension-of-the-intersections-of-manifolds)
- [4.5 Connections in one system](#45-connections-in-one-system)
- [4.6 Connections between two systems](#46-connections-between-two-systems)
- [4.7 Comet Oterma](#47-comet-oterma)
- [Sources](#sources)

## 4.1 Zero-velocity surfaces

The Jacobi constant $C$ restricts the region of space that a spacecraft can reach. From (1.14) the magnitude of the velocity $v$ in the rotating frame satisfies $\lvert v \rvert^2 = 2\Omega(r) - C$ at the position $r = (x, y, z)$, with the function $\Omega$ of (1.10). Since $\lvert v \rvert^2$ cannot be negative, a trajectory with the Jacobi constant $C$ remains in the region

```math
2\,\Omega(x, y, z) \ge C .
\qquad\text{(4.1)}
```

This region is called Hill's region ([1], section 2.4; [2], equations 2.6 to 2.8; [3], section 4.4). Its boundary $2\Omega = C$ is the zero-velocity surface, and the part of space with $2\Omega < C$ is the forbidden region. Condition (4.1) is necessary for a motion between two places but not sufficient: it excludes transfers through the forbidden region, whereas a passage that is open may still not be used by a given trajectory.

The topology of the region changes only at the values of $C$ for which the zero-velocity surface contains a critical point of $\Omega$. The critical points are the five equilibrium points. As $C$ decreases, the region changes as follows ([1], section 2.4, where the energy increases as $C$ decreases):

1. at $C(L_1)$ a passage opens between the neighbourhoods of the two primaries,
2. at $C(L_2)$ a passage opens from the neighbourhood of the smaller primary to the exterior region,
3. at $C(L_3)$ a passage opens from the neighbourhood of the larger primary to the exterior region, on the side opposite to the smaller primary,
4. at $C(L_4) = C(L_5)$ the forbidden region disappears from the plane $z = 0$.

**Implementation.** The function `cr3bp.zero_velocity_grid(m, C)` evaluates $2\Omega - C$ on a grid of the plane $z = 0$, and `cr3bp.zero_velocity_surface(m, C)` computes a triangular mesh of the surface in space.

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

A small deviation from an unstable periodic orbit has a component that grows and one that decays from one revolution to the next. The trajectories that leave or approach the orbit along these two directions form its invariant manifolds. Let $x(t)$ be a periodic orbit of the CR3BP with the period $T$, and let its monodromy matrix $M = \Phi(T, 0)$ have a real eigenvalue $\lambda_u$ with $\lvert\lambda_u\rvert > 1$. By Theorem 3.6, $\lambda_s = 1/\lambda_u$ is also an eigenvalue. The corresponding eigenvectors are denoted by $w_u$ and $w_s$.

**Theorem 4.1.** *Let $`w_u(t) = \Phi(t, 0)\thinspace w_u`$. Then $`w_u(t)`$ is an eigenvector, for the same eigenvalue $`\lambda_u`$, of the monodromy matrix $`M_t = \Phi(t + T, t)`$ of the orbit with the initial state $`x(t)`$, and $`w_u(t + T) = \lambda_u w_u(t)`$. The same holds for $`w_s`$ and $`\lambda_s`$.*

*Proof.* By the composition property of section 2.2 the monodromy matrix with the initial state $x(t)$ is $M_t = \Phi(t + T, T)\thinspace \Phi(T, 0)\thinspace \Phi(t, 0)^{-1}$. Since the orbit is periodic, $\Phi(t + T, T) = \Phi(t, 0)$. Hence $M_t = \Phi(t, 0)\thinspace M\thinspace \Phi(t, 0)^{-1}$, and therefore $M_t w_u(t) = \Phi(t, 0) M w_u = \lambda_u w_u(t)$. The second statement follows from $\Phi(t + T, 0) = \Phi(t, 0) M$. ∎ The use of $\Phi(t, 0)$ to transport the eigenvectors along the orbit is described in [1], equation 4.4.3, and [2], equations 2.62 and 2.63. The factor $\lambda_u$ after one period is also contained in [4], section 3.1.2.

One eigenvector and the state transition matrix along one period therefore determine the stable or unstable direction at every point of the orbit. In the linear approximation a displacement along $w_u(t)$ remains in this direction, and its magnitude is multiplied by $\lvert\lambda_u\rvert$ in each period.

**Definition.** The **unstable manifold** $W^u$ is the set of all states whose trajectories approach the orbit asymptotically for $t \to -\infty$, and the **stable manifold** $W^s$ is the set of all states whose trajectories approach it for $t \to +\infty$ ([2], section 2.6.10).

**Existence and tangency.** The local properties of these sets follow from the theorem on local stable and unstable manifolds ([5], theorem 3.2.1). It is stated for a fixed point of a smooth vector field and also holds for a fixed point of a smooth map ([5], section 3.3). The periodic orbit is a fixed point of the Poincaré map, which assigns to a state on a surface transversal to the orbit the next intersection of its trajectory with this surface. The eigenvalues of the linearised map are the eigenvalues of $M$ that remain after one eigenvalue 1, which belongs to the direction $f$ of the flow, has been removed ([1], section 4.3).

According to the theorem the manifolds are smooth surfaces in the neighbourhood of the orbit. They are invariant under the flow, and trajectories on them approach the orbit at an exponential rate. At every point of the orbit $W^u$ is tangent to the plane spanned by $f$ and $w_u$, and $W^s$ is tangent to the plane spanned by $f$ and $w_s$. If there is only one pair of eigenvalues with $\lvert\lambda\rvert \ne 1$, the manifolds have two dimensions ([2], section 2.6.10): the time along a trajectory and the phase of the point of the orbit to which the trajectory belongs.

**Theorem 4.2.** *All states on $`W^u`$ and $`W^s`$ have the Jacobi constant of the periodic orbit. Furthermore $`\nabla C \cdot w_u = 0`$ and $`\nabla C \cdot w_s = 0`$ at the initial state of the orbit.*

*Proof.* The Jacobi constant is a continuous function of the state and is constant along each trajectory by Theorem 1.2. A trajectory on $W^u$ or $W^s$ approaches the orbit arbitrarily closely, and its value of $C$ is therefore that of the orbit. For the second statement, Theorem 3.6 gives $\nabla C^{\mathsf T} w_u = \nabla C^{\mathsf T} M w_u = \lambda_u \nabla C^{\mathsf T} w_u$. Since $\lambda_u \ne 1$, this is possible only if $\nabla C^{\mathsf T} w_u = 0$. The same argument applies to $w_s$. ∎ That the manifolds lie in the level set of the Jacobi constant of the orbit is stated in [6], section 2.3. The gradient of an integral as a left eigenvector of $M$ is lemma 6.4.5 of [3].

**Symmetry.** Let the orbit be symmetric with respect to one of the time-reversing symmetries $G$ of Theorem 3.1, that is, let $G$ map the orbit onto itself. Then $W^s = G\thinspace W^u$. *Proof.* If the trajectory $x(t)$ approaches the orbit for $t \to -\infty$, then by Theorem 3.1 $Gx(-t)$ is a solution, and it approaches the orbit for $t \to +\infty$. The converse holds in the same way. ∎ For the reflection at the plane $y = 0$ this relation is given in [1], section 3.3, and [2], section 2.6.10.

## 4.3 Computation of a manifold

The manifolds are computed by numerical integration of trajectories whose initial states lie close to the orbit in the stable or unstable direction. The initial states are defined at $n$ points $x(t_i)$ of the orbit by a displacement along the eigenvector ([2], equations 2.64 to 2.66; [1], equation 4.4.2),

```math
x_0^{\pm}(t_i) = x(t_i) \pm \varepsilon\, \frac{w(t_i)}{\lvert w_r(t_i) \rvert},
\qquad\text{(4.2)}
```

where $w$ is $w_u$ or $w_s$, and $w_r$ denotes its three position components. The parameter $\varepsilon$ is therefore a distance in position space. The two signs correspond to the two branches of the manifold. The branches of an orbit about L1 initially lead towards the smaller and the larger primary, respectively. The initial states of the unstable manifold are propagated forwards in time and those of the stable manifold backwards.

**The size of $\varepsilon$.** The initial state (4.2) lies on the tangent plane of the manifold. Its distance from the manifold is therefore of the order of $\varepsilon^2$. Its Jacobi constant differs from that of the orbit by a term of the same order, because the term of first order vanishes by Theorem 4.2. A smaller value of $\varepsilon$ reduces this error. It increases the time that the trajectory spends near the orbit, since the distance is multiplied only by $\lvert\lambda_u\rvert$ in each period. The same compromise is described in [1], section 4.4, and [2], section 2.6.10.

The default value is 50 km in `cr3bp.manifold`. In `manifold_links` it is the smaller of 50 km and $10^{-5}$ times the distance between the primaries. For comparison, [2] uses 100 km in the Earth–Moon system and 1000 km in the Sun–Earth system. For displacements from 1 to 10,000 km, `manifold_steps.build` compares the propagation over one period with the full equations and the linear prediction.

| Name | Meaning |
| --- | --- |
| `cr3bp.manifold(orbit, stable=…, branch=1, n=200, eps_km=50, t_max=10, events=None)` | the `phases` $t_i$ between 0 and $T$, the initial states `seeds`, and all trajectories in `result`, a `BatchResult` |
| `W.crossings(k)` | phase, time and state of the $k$-th crossing of the first event |
| `W.tubes(n_traj)` | trajectories for graphical representation |
| `cr3bp.manifold_directions(orbit)` | $\lambda_u$, $w_u$ and $w_s$ at the initial state of the orbit |
| `manifold_links.branch_into(orbit, stable, realm)` | the sign of the branch that leads to the region `"secondary"`, `"primary"` or `"outside"` |
| `manifold_steps.build(orbit)` | all intermediate results from the monodromy matrix to the Poincaré section |

**Intersection with a Poincaré section.** The first intersections of a manifold with a Poincaré section form a closed curve, provided that all its trajectories reach the section transversally ([6], section 2.3). For planar Lyapunov orbits about L1 and L2 the manifold is a tube in the energy surface. The tube separates the transit trajectories, which pass through the neck of Hill's region at the equilibrium point, from the non-transit trajectories of the same energy, which return ([1], section 4.4; [7], section 2.7).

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

## 4.4 Dimension of the intersections of manifolds

The unstable manifold of one orbit can intersect the stable manifold of another, and every common point belongs to a trajectory that connects the two orbits. In which cases such connections can be expected follows from the dimensions of the manifolds. A trajectory that lies on the unstable manifold of an orbit A and on the stable manifold of an orbit B departs asymptotically from A and approaches B without a manoeuvre. It is called **heteroclinic**, or **homoclinic** if A and B are the same orbit ([1], section 3.2).

Two smooth surfaces of dimensions $p$ and $q$ in a space of dimension $n$ are transversal at a common point if their tangent spaces at this point together span the whole space ([5], definition 12.2.1). Their intersection then has the dimension $p + q - n$ ([5], equation 12.2.2), and it persists under sufficiently small perturbations. If this number is negative, the surfaces cannot intersect transversally, and a common point can be removed by an arbitrarily small perturbation. An intersection of two invariant manifolds consists of complete trajectories, so its dimension must be at least 1. The following counts for periodic orbits and tori agree with those of [8], section 1.

- **Planar orbits.** The states of the planar problem with a given Jacobi constant form a surface of dimension $4 - 1 = 3$, and $2 + 2 - 3 = 1$. Isolated connections between planar orbits with the same $C$ can therefore be expected. If they are transversal, they persist under a small change of $C$.
- **Spatial orbits.** The surface of constant $C$ has the dimension 5, and $2 + 2 - 5 = -1$. In general there is no connection. If $C$ is an additional free parameter, the number becomes 0, which is still less than 1.
- **Symmetric homoclinic trajectories** are an exception. Since $W^s = G W^u$, a trajectory of $W^u$ that crosses the plane $y = 0$ perpendicularly is homoclinic, because its second half is the mirror image of the first. This property is used for the planar problem in [1], sections 3.3 and 3.4. In the spatial problem the first intersections of $W^u$ with the plane form a curve, and a perpendicular crossing requires the two conditions $\dot x = \dot z = 0$. The two free parameters are the position on the curve and the Jacobi constant. By this count such connections can be expected only at isolated values of $C$.
- **Tori.** The manifolds of the two-dimensional tori of [chapter 5](05-tori.md) have the dimension 3, and $3 + 3 - 5 = 1$. Isolated connections between two given tori can therefore be expected. At a given Jacobi constant the tori themselves form families with one parameter, and the connections between two such families form a family with two parameters ([8], section 1).

If the two orbits have different Jacobi constants $C_A$ and $C_B$, an impulsive manoeuvre is necessary. According to (1.14) the magnitudes of the velocities at a common position are $\sqrt{2\Omega - C_A}$ and $\sqrt{2\Omega - C_B}$, and therefore

```math
\Delta v \ge \left\lvert \sqrt{2\Omega - C_A} - \sqrt{2\Omega - C_B} \right\rvert .
\qquad\text{(4.3)}
```

*Proof.* By the triangle inequality, the magnitude of the difference of two vectors is not smaller than the difference of their magnitudes. ∎

## 4.5 Connections in one system

To find the connections from an orbit A to an orbit B of the same system, it is sufficient to compare the two manifolds on a surface that both of them cross. The function `manifold_links.connect(A, B)` propagates the unstable manifold of A and the stable manifold of B to a common Poincaré section and determines their common points there. The section is $x = 1 - \mu$ for connections in the region of the smaller primary and $y = 0$ for the other regions.

**Planar orbits with the same $C$.** On the section $x = 1 - \mu$ the state is determined by $(y, \dot y)$, because $\dot x$ follows from $C$ up to its sign ([1], equation 4.4.4). Each manifold is represented by a closed curve in this plane. Every intersection of the two curves at which $\dot x$ has the same sign corresponds to a connection. The construction follows Koon, Lo, Marsden and Ross ([9], section 3.5; [1], section 3.5).

The curves are approximated by polygons, and their intersection serves as the initial approximation. It is refined by solving four equations for four unknowns, namely the phase $\tau$ on the orbit and the time $t$ along the trajectory for each of the two manifolds, $(\tau_A, t_A)$ and $(\tau_B, t_B)$:

```math
x_A = 1 - \mu, \qquad x_B = 1 - \mu, \qquad y_A = y_B, \qquad \dot y_A = \dot y_B .
\qquad\text{(4.4)}
```

**Spatial orbits.** The intersections of the two manifolds with the section are compared in the position coordinates $(y, z)$. An intersection of the two projected curves is a position that belongs to both manifolds, in general with different velocities. Equation (4.4) with $z_A = z_B$ in place of the last condition enforces equal positions, and the difference of the velocities is the impulsive manoeuvre $\Delta v$. `scan_energy` repeats this calculation for several values of $C$ and minimises $\Delta v$ with respect to $C$. `natural` adds $C$ to the unknowns and requires the full state to be continuous. In agreement with section 4.4 it converges near a symmetric homoclinic trajectory, and it returns `None` if no connection without a manoeuvre is found.

**Planar orbits with different $C$.** Pairs of points at the same position on the section are compared, and the smallest difference of the velocities is refined by a local minimisation.

| Name | Meaning |
| --- | --- |
| `manifold_links.family(m, "L1", kind)` | the unstable members of a family along which the Jacobi constant varies monotonically; `kind` from `manifold_links.FAMILIES` |
| `manifold_links.connect(po_a, po_b=None, realm="secondary", max_crossings=2, n=240)` | all connections found, as a dictionary with `connections`, both manifolds and their intersections with the section; without `po_b` the homoclinic connections of `po_a` |
| `manifold_links.scan_energy(family_a, family_b, steps=10)` | the smallest $\Delta v$ as a function of the Jacobi constant |
| `manifold_links.natural(family_a, family_b, start)` | a connection without a manoeuvre near a given connection |
| `manifold_links.search(system, orbit_a, orbit_b, size)` | the complete calculation from names such as `"L2 halo (north)"` |

A `Connection` contains the phases `tau_a` and `tau_b`, the times `t_a` and `t_b`, and the two states at the section. It also contains the manoeuvre `dv` in km/s and the method `arcs()`, which returns both arcs.

```python
from halo import manifold_links

r = manifold_links.search("earth-moon", "L1 Lyapunov", "L2 Lyapunov", size=0.2, n=120)
m = r["po_a"].model
print("Jacobi constants", r["po_a"].jacobi, r["po_b"].jacobi)
for c in r["res"]["connections"][:3]:
    print(f"time {c.tof * m.tstar / 86400:6.2f} d, manoeuvre {c.dv * 1e3:.1e} m/s, gap in the full state {abs(c.x_patch_a - c.x_patch_b).max():.1e}")
```

## 4.6 Connections between two systems

The Sun–Earth and the Earth–Moon system have the Earth in common. A trajectory on the unstable manifold of an orbit of one system can therefore be joined near the Earth to a trajectory on the stable manifold of an orbit of the other system. Each arc is computed in the CR3BP of its own system, without the attraction of the third body of the other system.

This approximation by two coupled three-body problems was used by Koon, Lo, Marsden and Ross [7] to design a transfer from the Earth to the Moon. They select a point on a Poincaré section through the Earth that lies inside the stable-manifold tube of an orbit about the Earth–Moon L2 point and outside the unstable-manifold tube of an orbit about the Sun–Earth L2 point. `manifold_links.connect_systems(A, B)` differs from this procedure in that it joins trajectories on the manifolds themselves.

**Coordinates.** Both manifolds are described relative to the common body in an inertial frame. Let the common body have the position $(x_b, 0, 0)$ in the rotating frame of its system. From (1.6) with constant $l$ and unit angular velocity, the position relative to this body is $(X, Y) = (x - x_b, y)$ and the velocity is $(\dot x - Y, \dot y + X)$, both in the directions of the rotating axes. The radial and the transverse component of the velocity are

```math
v_r = \frac{X(\dot x - Y) + Y(\dot y + X)}{\varrho}, \qquad
v_t = \frac{X(\dot y + X) - Y(\dot x - Y)}{\varrho}, \qquad \varrho = \sqrt{X^2 + Y^2} .
\qquad\text{(4.5)}
```

The results of both systems are converted to km and km/s before the comparison.

**Matching condition.** The angle between the lines that connect the primaries of the two systems depends on the date and is a free parameter. The orbital planes of the two systems are assumed to coincide. A rotation about the axis through the common body then changes neither $\varrho$, $v_r$ and $v_t$ nor the height $z$. Two points can therefore be brought to the same position if they have the same $\varrho$ and the same $z$. With (4.5) the required impulsive manoeuvre is

```math
\Delta v = \sqrt{(v_{r,B} - v_{r,A})^2 + (v_{t,B} - v_{t,A})^2 + (\dot z_B - \dot z_A)^2} .
\qquad\text{(4.6)}
```

The function compares the points of both manifolds that have nearly the same $\varrho$ and $z$, refines the pairs with the smallest $\Delta v$, and repeats this for all combinations of branches. It returns the manoeuvre, the distance of the patch point from the axis of the common body, the angle between the two systems, and both manifolds. `manifold_links.inertial_view` transforms the result to a common inertial frame for graphical representation.

```python
import math
from halo import manifold_links

r = manifold_links.search_systems("sun-earth", "earth-moon", "L2 Lyapunov", "L2 Lyapunov", size=0.3, n=24)["res"]
print("shared body", r["body"], " manoeuvre [m/s]", round(r["dv"] * 1e3, 1), " distance of the joint [km]", round(r["r_patch"]))
print("angle between the two systems [deg]", round(math.degrees(r["phase"]), 1))
```

## 4.7 Comet Oterma

The comet 39P/Oterma is an example of a natural transition between the exterior and the interior region of the Sun–Jupiter system. The following values are computed from the ephemeris of the comet from JPL Horizons, which is stored with the library. In 1937 the comet passed Jupiter at a distance of 0.165 au and moved from an orbit outside that of Jupiter to an orbit inside it. In 1963 it passed Jupiter at 0.095 au and returned to an exterior orbit.

The orbital period of the comet divided by that of Jupiter was about 1.53 before the first close approach, 0.67 between the two, and 1.64 after the second. The first two values are close to resonances. Before 1937 the comet completed about two revolutions while Jupiter completed three, and between the close approaches about three while Jupiter completed two. Koon, Lo, Marsden and Ross [9] describe such transitions between the exterior 2:3 and the interior 3:2 resonance. They explain them by the invariant manifolds of the periodic orbits about L1 and L2 and by a heteroclinic connection between these orbits.

The module `oterma` compares the ephemeris of the comet with a trajectory of the Sun–Jupiter CR3BP, whose initial state was fitted to the positions of the comet by least squares.

| Name | Meaning |
| --- | --- |
| `oterma.model()` | the CR3BP of the Sun–Jupiter system |
| `oterma.real(year)` | the state of the comet from its ephemeris in the rotating frame, for one or several epochs |
| `oterma.three_body(year)` | the fitted trajectory of the CR3BP |
| `oterma.period_ratio(x)`, `oterma.real_period_ratio(year)` | the orbital period of the comet divided by that of Jupiter, which is the number of revolutions of Jupiter per revolution of the comet |
| `oterma.gates()` | the Lyapunov orbits about L1 and L2 at the Jacobi constant of the fitted trajectory, with their manifolds |
| `oterma.summary()` | the numerical values shown in the application |

```python
from halo import oterma

for name, d in ((k, oterma.summary()[k]) for k in ("real", "model")):
    dates = [round(year, 1) for year, _ in d["passages"]]
    print(f"{name:6s} passages {dates} at {[round(a, 3) for a in d['distance_au']]} au; revolutions of Jupiter per revolution of the comet {d['before']:.2f}, {d['between']:.2f}, {d['after']:.2f}")
```

## Sources

1. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Dynamical Systems, the Three-Body Problem and Space Mission Design*, online edition, version 1.3 (2022).
2. J. S. Parker and R. L. Anderson, *Low-Energy Lunar Trajectory Design*, JPL Deep Space Communications and Navigation Series (2013).
3. K. R. Meyer and D. C. Offin, *Introduction to Hamiltonian Dynamical Systems and the N-Body Problem*, 3rd ed., Springer (2017).
4. G. Gómez, J. Llibre, R. Martínez and C. Simó, *Dynamics and Mission Design Near Libration Points*, Vol. I, World Scientific (2001).
5. S. Wiggins, *Introduction to Applied Nonlinear Dynamical Systems and Chaos*, 2nd ed., Springer (2003).
6. E. Canalias and J. J. Masdemont, *Homoclinic and heteroclinic transfer trajectories between Lyapunov orbits in the Sun–Earth and Earth–Moon systems*, version of December 2004.
7. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Low energy transfer to the Moon*, Celestial Mechanics and Dynamical Astronomy 81, 63–73 (2001).
8. D. B. Henry and D. J. Scheeres, *Fully numerical computation of heteroclinic connection families in the spatial three-body problem*, Communications in Nonlinear Science and Numerical Simulation 130, 107780 (2024).
9. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Heteroclinic connections between periodic orbits and resonance transitions in celestial mechanics*, Chaos 10, 427–469 (2000).
