"""The text of the page Building a manifold: seven steps, in symbols and with the numbers of halo.manifold_steps.build."""
from __future__ import annotations

import numpy as np

from ..rotations import matrix_tex
from .frames_text import Text, dot, number, numbers, power

STEPS = ("The periodic orbit", "The monodromy matrix", "The stable and unstable eigenvectors", "The eigenvector along the orbit", "Displacement along the eigenvector",
         "Propagation of the manifold", "The Poincaré section")
SOURCES = ("Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design, version 1.3 (2022), chapter 4. "
           "Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), sections 2.5.1, 2.6.8 and 2.6.10.")
COMPONENTS = (r"\delta x", r"\delta y", r"\delta z", r"\delta\dot{x}", r"\delta\dot{y}", r"\delta\dot{z}")


def _sci(v, digits=4):
    """Plain digits where they fit, otherwise mantissa and power of ten."""
    v = float(v)
    return "0" if v == 0 else number(v, digits) if 0.01 <= abs(v) < 1e4 else power(v, 2)


def _day(b):
    return b["orbit"].model.tstar / 86400.0


def _orbit(T, b):
    o = b["orbit"]
    T.par(r"An unstable periodic orbit has two invariant manifolds. The <b>unstable manifold</b> is the set of all trajectories that depart asymptotically from the orbit, and the <b>stable manifold</b> is the "
          "set of all trajectories that approach it asymptotically (Parker and Anderson 2013, Sect. 2.6.10). A spacecraft on the stable manifold therefore reaches the orbit without an impulsive manoeuvre. "
          f"This page constructs the {'stable' if b['stable'] else 'unstable'} manifold of the selected orbit in seven steps.")
    T.par(rf"The computation uses the circular restricted three-body problem (CR3BP) in the rotating frame and nondimensional units. The unit of length is {o.model.lstar:,.0f} km, the distance between the primaries, and the unit of velocity is "
          rf"{number(o.model.vstar, 5)} km/s. The orbit is given by its initial state $\mathbf{{x}}_0$, to which it returns after the period $T$, and it has the Jacobi constant $C$:")
    T.eq(rf"\mathbf{{x}}_0=\begin{{bmatrix}}x\\y\\z\\\dot{{x}}\\\dot{{y}}\\\dot{{z}}\end{{bmatrix}}={numbers(o.x0)}\,,\qquad T={number(o.period, 5)}={number(o.period * _day(b), 3)}\ \mathrm{{days}}\,,"
         rf"\qquad C={number(o.jacobi, 6)}")


def _monodromy(T, b):
    M = b["monodromy"]
    T.par(r"Let $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x})$ be the equations of motion, and consider a trajectory with the initial state $\mathbf{x}_0+\delta\mathbf{x}_0$. To first order, its deviation $\delta\mathbf{x}$ from the orbit satisfies the variational equations "
          "(Koon et al. 2022, Eq. 4.2.4)")
    T.eq(r"\delta\dot{\mathbf{x}}=A(t)\,\delta\mathbf{x}\,,\qquad A=\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\quad\text{on the orbit}")
    T.par(r"Their solution is $\delta\mathbf{x}(t)=\Phi(t)\,\delta\mathbf{x}_0$. The state transition matrix $\Phi$ satisfies $\dot\Phi=A\,\Phi$ with $\Phi(0)=I$ (Koon et al. 2022, Eqs. 4.2.3 and 4.2.5), and its derivation is given on the page "
          r"Differential correction. The matrix after one period is the <b>monodromy matrix</b> (Eq. 4.3.1 there). For this orbit it is")
    M = np.where(np.abs(M) < 1e-12 * np.abs(M).max(), 0.0, M)        # what is left of a zero after rounding
    T.eq(rf"\Phi(T)={matrix_tex([[_sci(q, 2) for q in row] for row in M])}")
    u = M[:3, 0]
    T.par(r"Each column is the deviation after one period that results from a unit deviation in one component. The first three elements of the first column are the deviation in position that results from an initial deviation of 1 km in $x$:")
    T.eq(rf"\delta\mathbf{{r}}(T)={numbers(u, 1)}\ \mathrm{{km}}\,,\qquad|\delta\mathbf{{r}}(T)|={number(np.linalg.norm(u), 1)}\ \mathrm{{km}}")
    T.par(r"Because $A$ has the period $T$, every further period multiplies the deviation by the same matrix, and after $k$ periods $\delta\mathbf{x}=\Phi(T)^k\,\delta\mathbf{x}_0$ to first order (Koon et al. 2022, Sect. 4.3). The plot shows the magnitude of three deviations "
          "in linear approximation over three periods, each with an initial magnitude of 1 km in a random direction. After some time all three grow at the same rate, because the component in the most unstable direction dominates (Parker and Anderson 2013, Sect. 2.6.8.3).")


def _eigen(T, b):
    lam, v, M = b["eigenvalues"], b["v"], b["monodromy"]
    T.par(r"In general, the monodromy matrix changes both the magnitude and the direction of a deviation. An eigenvector $\mathbf{v}$ keeps its direction and is multiplied by its eigenvalue $\lambda$ in every period:")
    T.eq(r"\Phi(T)\,\mathbf{v}=\lambda\,\mathbf{v}\qquad\Rightarrow\qquad\Phi(T)^k\,\mathbf{v}=\lambda^k\,\mathbf{v}")
    T.par(r"The eigenvalues are the roots of $\det(\Phi(T)-\lambda I)=0$ and are called Floquet multipliers (Koon et al. 2022, Sect. 4.3). For this orbit the six values are")
    small = 1e-4                                                  # a double eigenvalue comes out split by about the root of the rounding error
    real = [q for q in lam if abs(q.imag) < small * max(1.0, abs(q))]
    cplx = [q for q in lam if q.imag >= small * max(1.0, abs(q))]
    parts = [_sci(q.real, 5) for q in real] + [rf"{number(q.real, 5)}\pm{number(abs(q.imag), 5)}\,i" for q in cplx]
    T.eq(r"\lambda:\quad" + r"\,,\quad".join(parts))
    lu = b["multiplier"]
    T.par(r"For every periodic orbit of the CR3BP two multipliers are equal to 1, here up to rounding errors. One of them has the tangent of the orbit as its eigenvector, and the second follows from the conservation of the Jacobi "
          r"constant (Koon et al. 2022, Sect. 4.3). The others occur in pairs $\lambda$ and $1/\lambda$, because the monodromy matrix of a Hamiltonian system is symplectic (Koon et al. 2022, Sect. 4.3; Parker and Anderson 2013, Eq. 2.45).")
    T.par(r"A pair $a\pm b\,i$ on the unit circle, $a^2+b^2=1$, corresponds to deviations that oscillate and do not grow (Parker and Anderson 2013, Table 2-5). The manifolds constructed here belong to the real pair with the largest $|\lambda|$, which is")
    T.eq(rf"\lambda_u={_sci(lu, 3)}\,,\qquad\lambda_s=\frac{{1}}{{\lambda_u}}={power(1.0 / lu, 4)}")
    T.par(rf"To first order, the magnitude of a deviation along $\mathbf{{v}}_u$ is multiplied by {format(abs(lu), ',.0f')} in one period, and that of a deviation along $\mathbf{{v}}_s$ is divided by the same factor. The {'stable' if b['stable'] else 'unstable'} manifold "
          f"requires the {'second' if b['stable'] else 'first'} of the two eigenvectors. Normalised to a position part of unit length, it is")
    name = "s" if b["stable"] else "u"
    T.eq(rf"\mathbf{{v}}_{name}={numbers(v, 5)}")
    A = np.linalg.inv(M) if b["stable"] else M
    i = int(np.argmax(np.abs(v)))
    T.head("Numerical verification of one row of the product")
    if b["stable"]:
        T.par(r"The stable eigenvector is verified with the inverse matrix $\Phi(-T)=\Phi(T)^{-1}$, that is, for propagation backwards in time, which multiplies it by $1/\lambda_s=\lambda_u$. With $\Phi(T)$ itself, terms of the magnitude of "
              rf"$\lambda_u$ would cancel almost completely, and rounding errors would dominate. Row {i + 1} of the product is")
    else:
        T.par(rf"Row {i + 1} of the product $\Phi(T)\,\mathbf{{v}}_u$ is compared with $\lambda_u$ times the same component of $\mathbf{{v}}_u$:")
    k = [j for j in range(6) if abs(v[j]) > 1e-12]
    rest = dot(A[i, k[3:]], v[k[3:]], 3, 5)
    T.lines([rf"\left(\Phi({'-' if b['stable'] else ''}T)\,\mathbf{{v}}_{name}\right)_{i + 1}&={dot(A[i, k[:3]], v[k[:3]], 3, 5)}",
             rf"&\quad{'' if rest.startswith('-') else '+'}{rest}",
             rf"&={number(A[i] @ v, 2)}\,,\qquad\lambda_u\,v_{i + 1}={number(lu, 3)}\cdot{'(' if v[i] < 0 else ''}{number(v[i], 5)}{')' if v[i] < 0 else ''}={number(lu * v[i], 2)}"])


def _directions(T, b):
    n = "s" if b["stable"] else "u"
    at, tau = b["at"], b["phases"][b["at"]]
    T.par(rf"The eigenvector $\mathbf{{v}}_{n}$ belongs to the initial state $\mathbf{{x}}_0$. The corresponding direction at any other point of the orbit is obtained with the state transition matrix from $\mathbf{{x}}_0$ to that point "
          "(Parker and Anderson 2013, Eqs. 2.62 and 2.63; Koon et al. 2022, Eq. 4.4.3). At the time $t$ along the orbit it is")
    T.eq(rf"\mathbf{{v}}_{n}(t)=\Phi(t)\,\mathbf{{v}}_{n}\,,\qquad\mathbf{{d}}(t)=\frac{{\mathbf{{v}}_{n}(t)}}{{|\mathbf{{v}}_{{{n},r}}(t)|}}")
    T.par(r"where the index $r$ denotes the position part. The state transition matrix does not preserve the length of a vector, so that $\mathbf{v}(t)$ is normalised. With this normalisation $\mathbf{d}$ corresponds to a displacement by one unit of length.")
    T.head("Eigenvector of the monodromy matrix at another point")
    T.par(r"The vector $\Phi(t)\,\mathbf{v}$ is an eigenvector of the monodromy matrix for the period that begins at $t$. Since $A$ is periodic, this matrix is the product of the state transition matrices from $t$ back to the initial time, over one period, and from the initial time to $t$. "
          "Applied to the transported vector it gives")
    T.eq(rf"\Phi(t)\,\Phi(T)\,\Phi(t)^{{-1}}\;\Phi(t)\,\mathbf{{v}}_{n}=\Phi(t)\,\Phi(T)\,\mathbf{{v}}_{n}=\lambda\,\Phi(t)\,\mathbf{{v}}_{n}")
    T.par(r"The eigenvalue is therefore the same at every point of the orbit.")
    T.head("Values at the marked point")
    c = b["carried"]
    T.par(rf"The point marked in the figure is at $t={number(tau, 3)}\,T$, where")
    T.eq(rf"\Phi(t)\,\mathbf{{v}}_{n}={numbers(c, 5)}\,,\qquad|\mathbf{{v}}_{{{n},r}}|={number(np.linalg.norm(c[:3]), 5)}\,,\qquad\mathbf{{d}}={numbers(c / np.linalg.norm(c[:3]), 5)}")
    T.head("Variation of the growth along the orbit")
    g = np.log(b["growth"]["stable" if b["stable"] else "unstable"][:len(b["growth_days"]) // 3])
    t = np.linspace(0.0, 1.0, len(g))
    rate = np.gradient(g, t) / g[-1]
    k = int(np.argmax(rate))
    T.par(rf"The plot shows the length of the position part before the normalisation on a logarithmic scale. Growth at a constant rate would give a straight line of slope $\ln|\lambda|/T$. For this orbit the slope is largest at $t={number(t[k], 2)}\,T$, where it is "
          rf"{number(rate[k], 2)} times the mean, and smallest at $t={number(t[int(np.argmin(rate))], 2)}\,T$, where it is {number(rate.min(), 2)} times the mean.")


def _offset(T, b):
    m, at = b["orbit"].model, b["at"]
    e = b["eps_km"] / m.lstar
    d = b["directions"][at]
    s = "+" if b["sign"] > 0 else "-"
    where = {"secondary": f"towards {_the(m.primaries[1])}", "primary": f"towards {_the(m.primaries[0])}", "outside": "away from both primaries"}[b["realm"]]
    T.par(rf"The eigenvectors give a linear approximation of the manifold close to the orbit. The initial state of each trajectory is displaced from the orbit by a small distance $\varepsilon$ along $\mathbf{{d}}$ (Koon et al. 2022, Eq. 4.4.2; Parker and Anderson 2013, Eqs. 2.64 and 2.65). "
          f"The two signs give the two branches of the manifold. The branch selected here leads {where}.")
    T.eq(rf"\mathbf{{x}}(t)=\mathbf{{x}}_{{\mathrm{{orbit}}}}(t){s}\varepsilon\,\mathbf{{d}}(t)\,,\qquad\varepsilon=\frac{{{number(b['eps_km'], 3)}\ \mathrm{{km}}}}{{{number(m.lstar, 0)}\ \mathrm{{km}}}}={power(e, 4)}")
    T.head("Values at the marked point")
    T.eq(rf"{numbers(b['points'][at], 7)}{s}{power(e, 4)}\,{numbers(d, 4)}={numbers(b['seed'], 7)}")
    T.head("Choice of the displacement", False)
    T.par(r"The displacement has to be small enough for the linear approximation, but a very small value increases the time needed to depart from the orbit (Koon et al. 2022, Sect. 4.4). For practical computations, Parker and Anderson (2013, Sect. 2.6.10) use values of the order of 100 km in the "
          "Earth–Moon system and of 1,000 km in the Sun–Earth system.")
    T.par(r"The error of the linear approximation is evaluated as follows. An initial state displaced by $\varepsilon/|\lambda_u|$ is propagated with the full equations over "
          rf"one period, {'backwards' if b['stable'] else 'forwards'} in time. In linear approximation, the final displacement would be $\varepsilon\,\mathbf{{d}}$. The magnitude of the difference, divided by $\varepsilon$, is")
    rows = [[rf"{number(k, 0)}\ \mathrm{{km}}", power(q, 1)] for k, q in zip(b["offsets_km"], b["offset_error"])]
    T.eq(r"\begin{aligned}" + r"\\".join(rf"\varepsilon={a}:&\quad{c}" for a, c in rows) + r"\end{aligned}")
    T.par("For large displacements the error is dominated by the terms of higher order. For very small displacements the error of the periodic orbit itself, which is corrected to about ten digits, can dominate. If both effects are present, the curve in the plot has a minimum between them.")
    T.head("Jacobi constant of the displaced state")
    g = b["gradient"]
    T.par(rf"To first order in $\varepsilon$, the displaced state has the Jacobi constant of the orbit. Since $C$ is conserved, its gradient is a left eigenvector of the monodromy matrix with the eigenvalue 1 (Koon et al. 2022, Sect. 4.3), so that $\nabla C\cdot\Phi(T)\,\mathbf{{v}}=\nabla C\cdot\mathbf{{v}}$. Inserting "
          rf"$\Phi(T)\,\mathbf{{v}}=\lambda\mathbf{{v}}$ yields $(\lambda-1)\,\nabla C\cdot\mathbf{{v}}=0$. Because $\lambda\neq1$, the product is zero:")
    k = [j for j in range(6) if abs(d[j]) > 1e-12]
    T.eq(rf"\nabla C\cdot\mathbf{{d}}={dot(g[k], d[k], 5, 5)}={number(g @ d, 4)}\,,\qquad\Delta C=O(\varepsilon^2)={power(b['dC'], 1)}")


def _grow(T, b):
    day, lu = _day(b), abs(b["multiplier"])
    Td = b["orbit"].period * day
    T.par(rf"The displaced states at {len(b['seeds'])} points of the orbit are propagated {'backwards' if b['stable'] else 'forwards'} in time with the full equations of motion (<code>halo.manifold_steps.build</code>). "
          + ("The stable manifold is propagated backwards, because its trajectories approach the orbit forwards in time." if b["stable"] else
             "The trajectories remain close to the orbit at first and then depart from it at different times.") + " This procedure is called the globalisation of the manifold (Koon et al. 2022, Sect. 4.4).")
    T.par(r"As long as the deviation is small, it is multiplied by $|\lambda_u|$ in every period. With the mean exponential rate $\ln|\lambda_u|/T$ (Parker and Anderson 2013, Eqs. 2.56 and 2.57), the magnitude after the time $t$ and the time needed to reach the distance $D$ are approximately")
    T.eq(r"|\delta\mathbf{r}|\approx\varepsilon\,\lambda_u^{t/T}\qquad\Rightarrow\qquad t\approx T\,\frac{\ln(D/\varepsilon)}{\ln\lambda_u}")
    r = b["leave_km"] / b["eps_km"]
    T.eq(rf"t\approx{number(Td, 3)}\cdot\frac{{\ln({number(b['leave_km'], 0)}/{number(b['eps_km'], 3)})}}{{\ln{number(lu, 1)}}}={number(Td, 3)}\cdot\frac{{{number(np.log(r), 3)}}}{{{number(np.log(lu), 3)}}}"
         rf"={number(Td * np.log(r) / np.log(lu), 1)}\ \mathrm{{days}}")
    T.par(rf"for $D={number(b['leave_km'], 0)}$ km, which is a tenth of the distance from the orbit to the smaller primary. A reduction of $\varepsilon$ by a factor of 100 increases this time by $T\,\ln100/\ln\lambda_u={number(Td * np.log(100) / np.log(lu), 1)}$ days.")
    T.par("Every point of the manifold is determined by two parameters, the point of the orbit at which the trajectory was displaced and the time since then. The manifold is therefore a two-dimensional surface, and it has the form of a tube (Parker and Anderson 2013, Sect. 2.6.10). "
          "In the plot the dashed line shows the approximation above, and the other lines show the computed distances to the nearest point of the orbit.")
    if b["planar"]:
        T.head("Transit and non-transit trajectories")
        T.par(r"For planar motion the state has four components, and a fixed value of $C$ restricts it to a set of three dimensions. In this set the tube, a surface of two dimensions, separates an interior from an exterior. Trajectories in the interior "
              f"pass through the neck region around {b['point']} from one side to the other, and trajectories in the exterior return to the side from which they came (Koon et al. 2022, Sect. 4.4).")


def _cut(T, b):
    o = b["orbit"]
    m = o.model
    x = b["crossing"]
    ok = np.nonzero(np.isfinite(x[:, 0]))[0]
    i = int(ok[np.argmin(np.abs(ok - b["at"]))]) if len(ok) else None
    first = r"x=1-\mu" if b["realm"] == "secondary" else "y=0"
    T.par(rf"The manifolds of two orbits are compared on a <b>Poincaré section</b>, a surface that the trajectories cross transversally (Koon et al. 2022, Sects. 4.3 and 4.4). The section used here is the plane ${first}$. Every trajectory is represented by its first crossing" +
          (" of this plane." if b["realm"] == "secondary" else f" of this plane on the far side of {_the(m.primaries[0])}."))
    if i is None:
        T.par("None of these trajectories reaches the section within the propagation time.")
        return
    q = x[i]
    gone, lab = (3, r"(y,\dot{y})") if b["realm"] == "secondary" else (4, r"(x,\dot{x})")
    names = (r"x", r"y", r"z", r"\dot{x}", r"\dot{y}", r"\dot{z}")
    if b["planar"]:
        T.par(rf"For planar motion the state has four components. The section determines one of them and the Jacobi constant another, so that a point ${lab}$ of the plot represents the complete state. The remaining velocity component follows from $C$.")
    else:
        T.par("For motion in three dimensions the state has six components. The section determines one of them and the Jacobi constant another, so that four remain, of which the plot shows two. An intersection of two curves in the plot is therefore not "
              "necessarily an intersection of the manifolds. The remaining velocity component follows from $C$.")
    T.head("Velocity component from the Jacobi constant")
    r1 = float(np.linalg.norm(q[:3] + [m.mu, 0, 0]))
    r2 = float(np.linalg.norm(q[:3] - [1 - m.mu, 0, 0]))
    two = q[0] ** 2 + q[1] ** 2 + 2 * (1 - m.mu) / r1 + 2 * m.mu / r2
    others = [k for k in (3, 4, 5) if k != gone and not (k == 5 and b["planar"])]
    T.eq(r"C=2\Omega-\left(\dot{x}^2+\dot{y}^2+\dot{z}^2\right)\,,\qquad2\Omega=x^2+y^2+\frac{2(1-\mu)}{r_1}+\frac{2\mu}{r_2}")
    T.par(rf"These are Eqs. 2.6 to 2.8 of Parker and Anderson (2013), where $r_1$ and $r_2$ are the distances to the larger and the smaller primary. The trajectory whose initial state is closest to the marked point crosses the section after {number(b['crossing_days'][i], 2)} days, at $r_1={number(r1, 6)}$ and $r_2={number(r2, 6)}$:")
    T.eq(rf"2\Omega=({number(q[0], 6)})^2+({number(q[1], 6)})^2+\frac{{2\cdot{number(1 - m.mu, 6)}}}{{{number(r1, 6)}}}+\frac{{2\cdot{number(m.mu, 9)}}}{{{number(r2, 6)}}}={number(two, 5)}")
    C = float(m.jacobi(q))
    rest = two - C - sum(q[k] ** 2 for k in others)
    T.eq(rf"{names[gone]}={'-' if q[gone] < 0 else ''}\sqrt{{2\Omega-C" + "".join(rf"-{names[k]}^2" for k in others) + "}"
         + rf"={'-' if q[gone] < 0 else ''}\sqrt{{{number(two, 5)}-{number(C, 5)}" + "".join(rf"-({number(q[k], 5)})^2" for k in others)
         + rf"}}={'-' if q[gone] < 0 else ''}{number(np.sqrt(max(rest, 0.0)), 4)}")
    T.head("Interpretation of the section", False)
    if b["planar"]:
        T.par("The crossings for all points of the orbit form a closed curve, the intersection of the tube with the section. A state in the interior of this curve with the same $C$ belongs to a trajectory that "
              f"{'will pass' if b['stable'] else 'has passed'} through the neck region around {b['point']} from one side to the other, and a state in the exterior does not (Koon et al. 2022, Sect. 4.4).")
    T.par("Let the unstable manifold of one planar orbit and the stable manifold of another orbit with the same $C$ be represented on the same section. An intersection of the two curves at which the remaining velocity component has the same sign is a state that belongs to both manifolds. "
          "For motion in three dimensions the other two components have to agree as well. The trajectory through such a state departs from the first "
          "orbit and arrives on the second without an impulsive manoeuvre. These states are computed on the page Manifolds & connections.")
    T.par(f"<b>Sources.</b> {SOURCES}")


def _the(name):
    n = name.replace("_BARYCENTER", "").title()
    return f"the {n}" if n in ("Sun", "Moon", "Earth") else n


def step_html(b, k, theme="dark"):
    """Step k (0 to 6) for the result `b` of halo.manifold_steps.build."""
    T = Text(theme)
    T.title(f"{STEPS[k]}")
    (_orbit, _monodromy, _eigen, _directions, _offset, _grow, _cut)[k](T, b)
    return T.html()
