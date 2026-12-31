"""The text of the page Building a manifold: seven steps, in symbols and with the numbers of halo.manifold_steps.build."""
from __future__ import annotations

import numpy as np

from ..rotations import matrix_tex
from .frames_text import Text, dot, number, numbers, power

STEPS = ("The orbit", "One period later", "The directions that only grow or shrink", "The direction at every point", "A small step off the orbit",
         "Fly them all", "Cut the tube")
SOURCES = ("Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design (2011), chapters 3 and 4. "
           "Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), section 2.6.10.")
COMPONENTS = (r"\delta x", r"\delta y", r"\delta z", r"\delta\dot{x}", r"\delta\dot{y}", r"\delta\dot{z}")


def _sci(v, digits=4):
    """Plain digits where they fit, otherwise mantissa and power of ten."""
    v = float(v)
    return "0" if v == 0 else number(v, digits) if 0.01 <= abs(v) < 1e4 else power(v, 2)


def _day(b):
    return b["orbit"].model.tstar / 86400.0


def _orbit(T, b):
    o = b["orbit"]
    T.par(r"A spacecraft follows a periodic orbit only if its state is exactly on it. What happens when it is a few kilometres off? And from where can it arrive on "
          "the orbit without a burn? Both answers are surfaces made of trajectories, the <b>unstable</b> and the <b>stable manifold</b>. This page builds the "
          f"{'stable' if b['stable'] else 'unstable'} one of the orbit on the left.")
    T.par(rf"Lengths are in units of {o.model.lstar:,.0f} km and speeds in units of {number(o.model.vstar, 5)} km/s, in axes that turn with the two bodies. "
          rf"The orbit starts at $\mathbf{{x}}_0$ and comes back to it after the period $T$, with the Jacobi constant $C$:")
    T.eq(rf"\mathbf{{x}}_0=\begin{{bmatrix}}x\\y\\z\\\dot{{x}}\\\dot{{y}}\\\dot{{z}}\end{{bmatrix}}={numbers(o.x0)}\,,\qquad T={number(o.period, 5)}={number(o.period * _day(b), 3)}\ \mathrm{{days}}\,,"
         rf"\qquad C={number(o.jacobi, 6)}")


def _monodromy(T, b):
    M = b["monodromy"]
    T.par(r"Start a little off the orbit, at $\mathbf{x}_0+\delta\mathbf{x}_0$. While the deviation is small, it follows the linear equation")
    T.eq(r"\delta\dot{\mathbf{x}}=A(t)\,\delta\mathbf{x}\,,\qquad A=\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\quad\text{on the orbit}")
    T.par(r"Its solution is a matrix times the first deviation, $\delta\mathbf{x}(t)=\Phi(t)\,\delta\mathbf{x}_0$, where $\dot\Phi=A\,\Phi$ and $\Phi(0)=I$. The page "
          r"Differential correction derives this. After one whole period the matrix is called the <b>monodromy matrix</b>:")
    M = np.where(np.abs(M) < 1e-12 * np.abs(M).max(), 0.0, M)        # what is left of a zero after rounding
    T.eq(rf"\Phi(T)={matrix_tex([[_sci(q, 2) for q in row] for row in M])}")
    u = M[:3, 0]
    T.par(r"Each column says where a unit of one component ends. The first column, for example, is what 1 km in $x$ becomes. Its first three numbers are the new position:")
    T.eq(rf"\delta\mathbf{{r}}(T)={numbers(u, 1)}\ \mathrm{{km}}\,,\qquad|\delta\mathbf{{r}}(T)|={number(np.linalg.norm(u), 1)}\ \mathrm{{km}}")
    T.par(r"The orbit repeats, so the next period multiplies by the same matrix again: after $k$ periods $\delta\mathbf{x}=\Phi(T)^k\,\delta\mathbf{x}_0$. The plot shows how far "
          "deviations of 1 km in three directions taken at random go in three periods. After a while all three grow at the same rate.")


def _eigen(T, b):
    lam, v, M = b["eigenvalues"], b["v"], b["monodromy"]
    T.par(r"A matrix multiplies most vectors and turns them. Its eigenvectors it only multiplies:")
    T.eq(r"\Phi(T)\,\mathbf{v}=\lambda\,\mathbf{v}\qquad\Rightarrow\qquad\Phi(T)^k\,\mathbf{v}=\lambda^k\,\mathbf{v}")
    T.par(r"The numbers $\lambda$ solve $\det(\Phi(T)-\lambda I)=0$. There are six:")
    small = 1e-4                                                  # a double eigenvalue comes out split by about the root of the rounding error
    real = [q for q in lam if abs(q.imag) < small * max(1.0, abs(q))]
    cplx = [q for q in lam if q.imag >= small * max(1.0, abs(q))]
    parts = [_sci(q.real, 5) for q in real] + [rf"{number(q.real, 5)}\pm{number(abs(q.imag), 5)}\,i" for q in cplx]
    T.eq(r"\lambda:\quad" + r"\,,\quad".join(parts))
    lu = b["multiplier"]
    T.par(r"Their pattern is the same for every periodic orbit of this problem. Two are 1 (up to rounding): a step along the orbit stays a step along the orbit, and the Jacobi "
          r"constant does not change. The others come in pairs $\lambda$ and $1/\lambda$, because this is a Hamiltonian system: what grows in one direction shrinks in another. A pair of size 1, "
          r"$a\pm b\,i$ with $a^2+b^2=1$, only turns the deviation. The pair that matters here is")
    T.eq(rf"\lambda_u={_sci(lu, 3)}\,,\qquad\lambda_s=\frac{{1}}{{\lambda_u}}={power(1.0 / lu, 4)}")
    T.par(rf"Along $\mathbf{{v}}_u$ a deviation grows {'%s times' % format(abs(lu), ',.0f')} in one period; along $\mathbf{{v}}_s$ it shrinks as much. Here the "
          f"{'second' if b['stable'] else 'first'} is used, with the position part scaled to length 1:")
    name = "s" if b["stable"] else "u"
    T.eq(rf"\mathbf{{v}}_{name}={numbers(v, 5)}")
    A = np.linalg.inv(M) if b["stable"] else M
    i = int(np.argmax(np.abs(v)))
    T.head("Check with one row of the product")
    if b["stable"]:
        T.par(r"To check it, fly backwards in time: $\Phi(-T)=\Phi(T)^{-1}$, and the same vector is multiplied by $1/\lambda_s=\lambda_u$. Forwards, terms of the size of "
              rf"$\lambda_u$ would have to cancel almost completely. Row {i + 1} of the product:")
    else:
        T.par(rf"Check, with row {i + 1} of the product:")
    k = [j for j in range(6) if abs(v[j]) > 1e-12]
    rest = dot(A[i, k[3:]], v[k[3:]], 3, 5)
    T.lines([rf"\left(\Phi({'-' if b['stable'] else ''}T)\,\mathbf{{v}}_{name}\right)_{i + 1}&={dot(A[i, k[:3]], v[k[:3]], 3, 5)}",
             rf"&\quad{'' if rest.startswith('-') else '+'}{rest}",
             rf"&={number(A[i] @ v, 2)}\,,\qquad\lambda_u\,v_{i + 1}={number(lu, 3)}\cdot{'(' if v[i] < 0 else ''}{number(v[i], 5)}{')' if v[i] < 0 else ''}={number(lu * v[i], 2)}"])


def _directions(T, b):
    n = "s" if b["stable"] else "u"
    at, tau = b["at"], b["phases"][b["at"]]
    T.par(rf"$\mathbf{{v}}_{n}$ belongs to the point $\mathbf{{x}}_0$. Every other point of the orbit has its own direction. A deviation at the start is carried along by $\Phi$, so at "
          r"the time $t$ after the start")
    T.eq(rf"\mathbf{{v}}_{n}(t)=\Phi(t)\,\mathbf{{v}}_{n}\,,\qquad\mathbf{{d}}(t)=\frac{{\mathbf{{v}}_{n}(t)}}{{|\mathbf{{v}}_{{{n},r}}(t)|}}")
    T.par(r"where $\mathbf{v}_r$ is the position part, so that $\mathbf{d}$ moves the spacecraft by one unit of length.")
    T.head("Why this is an eigenvector too")
    T.par(r"It is an eigenvector, now of the matrix for the period that "
          r"starts at $t$. That matrix goes back to the start, once around, and forward to $t$:")
    T.eq(rf"\Phi(t)\,\Phi(T)\,\Phi(t)^{{-1}}\;\Phi(t)\,\mathbf{{v}}_{n}=\Phi(t)\,\Phi(T)\,\mathbf{{v}}_{n}=\lambda\,\Phi(t)\,\mathbf{{v}}_{n}")
    T.head("At the marked point")
    c = b["carried"]
    T.par(rf"For the point marked in the picture, $t={number(tau, 3)}\,T$:")
    T.eq(rf"\Phi(t)\,\mathbf{{v}}_{n}={numbers(c, 5)}\,,\qquad|\mathbf{{v}}_{{{n},r}}|={number(np.linalg.norm(c[:3]), 5)}\,,\qquad\mathbf{{d}}={numbers(c / np.linalg.norm(c[:3]), 5)}")
    T.head("How evenly it grows")
    g = np.log(b["growth"]["stable" if b["stable"] else "unstable"][:len(b["growth_days"]) // 3])
    t = np.linspace(0.0, 1.0, len(g))
    rate = np.gradient(g, t) / g[-1]
    k = int(np.argmax(rate))
    T.par(rf"The plot shows the length before it is scaled, on a logarithmic scale. With even growth it would be a straight line of slope $\ln|\lambda|/T$. Here the slope is largest at $t={number(t[k], 2)}\,T$, "
          rf"{number(rate[k], 2)} times the mean, and smallest at $t={number(t[int(np.argmin(rate))], 2)}\,T$, {number(rate.min(), 2)} times the mean.")


def _offset(T, b):
    m, at = b["orbit"].model, b["at"]
    e = b["eps_km"] / m.lstar
    d = b["directions"][at]
    s = "+" if b["sign"] > 0 else "-"
    where = {"secondary": f"towards {_the(m.primaries[1])}", "primary": f"towards {_the(m.primaries[0])}", "outside": "away from both bodies"}[b["realm"]]
    T.par(rf"On the orbit itself nothing ever happens, so each trajectory starts a small distance $\varepsilon$ from it, along $\mathbf{{d}}$. The other sign gives the other half of "
          f"the manifold; this one leads {where}.")
    T.eq(rf"\mathbf{{x}}(t)=\mathbf{{x}}_{{\mathrm{{orbit}}}}(t){s}\varepsilon\,\mathbf{{d}}(t)\,,\qquad\varepsilon=\frac{{{number(b['eps_km'], 3)}\ \mathrm{{km}}}}{{{number(m.lstar, 0)}\ \mathrm{{km}}}}={power(e, 4)}")
    T.head("At the marked point")
    T.eq(rf"{numbers(b['points'][at], 7)}{s}{power(e, 4)}\,{numbers(d, 4)}={numbers(b['seed'], 7)}")
    T.head("How large may the step be?", False)
    T.par(r"The true manifold is curved and $\mathbf{d}$ is only its tangent. The test: start at the distance $\varepsilon/|\lambda_u|$ and follow the full equations over "
          rf"one period, {'backwards' if b['stable'] else 'forwards'}. A straight manifold would end exactly at $\varepsilon\,\mathbf{{d}}$. The difference, divided by $\varepsilon$:")
    rows = [[rf"{number(k, 0)}\ \mathrm{{km}}", power(q, 1)] for k, q in zip(b["offsets_km"], b["offset_error"])]
    T.eq(r"\begin{aligned}" + r"\\".join(rf"\varepsilon={a}:&\quad{c}" for a, c in rows) + r"\end{aligned}")
    T.par("Large offsets leave the straight line. Very small ones can be disturbed by the error of the orbit itself, which is known to about ten digits. Where both effects show, the plot is lowest in between.")
    T.head("Why the Jacobi constant stays the same")
    g = b["gradient"]
    T.par(rf"To first order in $\varepsilon$ the Jacobi constant stays that of the orbit. The reason: $C$ is the same before and after a period, so $\nabla C\cdot\Phi(T)\,\mathbf{{v}}=\nabla C\cdot\mathbf{{v}}$. With "
          rf"$\Phi(T)\,\mathbf{{v}}=\lambda\mathbf{{v}}$ this reads $(\lambda-1)\,\nabla C\cdot\mathbf{{v}}=0$, and $\lambda\neq1$ leaves")
    k = [j for j in range(6) if abs(d[j]) > 1e-12]
    T.eq(rf"\nabla C\cdot\mathbf{{d}}={dot(g[k], d[k], 5, 5)}={number(g @ d, 4)}\,,\qquad\Delta C=O(\varepsilon^2)={power(b['dC'], 1)}")


def _grow(T, b):
    day, lu = _day(b), abs(b["multiplier"])
    Td = b["orbit"].period * day
    T.par(rf"From {len(b['seeds'])} points of the orbit the full equations of motion are followed {'backwards' if b['stable'] else 'forwards'} in time. "
          + ("The stable manifold is found backwards: forwards, these trajectories come closer and closer to the orbit." if b["stable"] else
             "At first the trajectories stay with the orbit, then they leave it one after the other."))
    T.par(r"While the deviation is small it grows by $\lambda_u$ in each period, so its size after the time $t$ and the time to reach the distance $D$ are about")
    T.eq(r"|\delta\mathbf{r}|\approx\varepsilon\,\lambda_u^{t/T}\qquad\Rightarrow\qquad t\approx T\,\frac{\ln(D/\varepsilon)}{\ln\lambda_u}")
    r = b["leave_km"] / b["eps_km"]
    T.eq(rf"t\approx{number(Td, 3)}\cdot\frac{{\ln({number(b['leave_km'], 0)}/{number(b['eps_km'], 3)})}}{{\ln{number(lu, 1)}}}={number(Td, 3)}\cdot\frac{{{number(np.log(r), 3)}}}{{{number(np.log(lu), 3)}}}"
         rf"={number(Td * np.log(r) / np.log(lu), 1)}\ \mathrm{{days}}")
    T.par(rf"for $D={number(b['leave_km'], 0)}$ km, a tenth of the way to the smaller body. A hundred times smaller $\varepsilon$ adds only $T\,\ln100/\ln\lambda_u={number(Td * np.log(100) / np.log(lu), 1)}$ days.")
    T.par("Two numbers name every point of this surface: the point of the orbit where the trajectory starts, and the time since then. It is a tube. The dashed line in the plot is the formula, the others are "
          "distances measured to the nearest point of the orbit.")
    if b["planar"]:
        T.head("Why a tube decides who gets through")
        T.par(r"The orbit is planar, so four numbers describe a state, and one value of $C$ leaves three. A surface in three dimensions has an inside and an outside: trajectories inside the tube "
              f"go through the gap at {b['point']}, those outside turn back. This is why the tubes decide who gets through.")


def _cut(T, b):
    o = b["orbit"]
    m = o.model
    x = b["crossing"]
    ok = np.nonzero(np.isfinite(x[:, 0]))[0]
    i = int(ok[np.argmin(np.abs(ok - b["at"]))]) if len(ok) else None
    first = r"x=1-\mu" if b["realm"] == "secondary" else "y=0"
    T.par(rf"A tube is hard to compare with another one. A cut is easier: the plane ${first}$, the <b>Poincaré section</b>. Every trajectory gives one point when it first arrives there" +
          ("." if b["realm"] == "secondary" else f", on the far side of {_the(m.primaries[0])}."))
    if i is None:
        T.par("None of these trajectories arrives in the time followed.")
        return
    q = x[i]
    gone, lab = (3, r"(y,\dot{y})") if b["realm"] == "secondary" else (4, r"(x,\dot{x})")
    names = (r"x", r"y", r"z", r"\dot{x}", r"\dot{y}", r"\dot{z}")
    if b["planar"]:
        T.par(rf"In the plane a state has four numbers. The section fixes one and the Jacobi constant another, so a point of the plot, ${lab}$, is the whole state. The missing speed follows from $C$:")
    else:
        T.par("In space a state has six numbers. The section fixes one and the Jacobi constant another: four are left, and the plot shows only two of them. Curves that cross in the plot "
              "need not meet. The missing speed follows from $C$:")
    T.head("The missing speed in numbers")
    r1 = float(np.linalg.norm(q[:3] + [m.mu, 0, 0]))
    r2 = float(np.linalg.norm(q[:3] - [1 - m.mu, 0, 0]))
    two = q[0] ** 2 + q[1] ** 2 + 2 * (1 - m.mu) / r1 + 2 * m.mu / r2
    others = [k for k in (3, 4, 5) if k != gone and not (k == 5 and b["planar"])]
    T.eq(r"C=2\Omega-\left(\dot{x}^2+\dot{y}^2+\dot{z}^2\right)\,,\qquad2\Omega=x^2+y^2+\frac{2(1-\mu)}{r_1}+\frac{2\mu}{r_2}")
    T.par(rf"For the trajectory that starts closest to the marked point, on day {number(b['crossing_days'][i], 2)}, $r_1={number(r1, 6)}$ and $r_2={number(r2, 6)}$:")
    T.eq(rf"2\Omega={number(q[0], 6)}^2+({number(q[1], 6)})^2+\frac{{2\cdot{number(1 - m.mu, 6)}}}{{{number(r1, 6)}}}+\frac{{2\cdot{number(m.mu, 9)}}}{{{number(r2, 6)}}}={number(two, 5)}")
    C = float(m.jacobi(q))
    rest = two - C - sum(q[k] ** 2 for k in others)
    T.eq(rf"{names[gone]}={'-' if q[gone] < 0 else ''}\sqrt{{2\Omega-C" + "".join(rf"-{names[k]}^2" for k in others) + "}"
         + rf"={'-' if q[gone] < 0 else ''}\sqrt{{{number(two, 5)}-{number(C, 5)}" + "".join(rf"-({number(q[k], 5)})^2" for k in others)
         + rf"}}={'-' if q[gone] < 0 else ''}{number(np.sqrt(max(rest, 0.0)), 4)}")
    T.head("What the curve tells", False)
    if b["planar"]:
        T.par("All phases together draw a closed curve, the cut through the tube. A state inside it, with the same $C$, belongs to a trajectory that "
              f"{'will go' if b['stable'] else 'has come'} through the gap at {b['point']} from one side to the other; a state outside does not.")
    T.par("Draw the unstable manifold of one planar orbit and the stable manifold of another with the same $C$ on the same section: where the two curves cross, and the missing speed has the same sign, "
          "the state belongs to both. In space the other two numbers must agree too. That trajectory leaves the first "
          "orbit and arrives on the second without a burn. The page Manifolds & connections looks for these points.")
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
