"""Tab of the Differential correction page: multiple shooting with the orbit divided into arcs, compared with single shooting."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import constants as K
from .. import cr3bp_advanced as CA
from .common import _ispin, _spin
from .frames_text import Text, number, numbers, power
from .theme import current_theme
from .views import pen

ARCS = [(78, 196, 255), (255, 205, 86), (74, 222, 128), (185, 130, 255), (255, 165, 95), (240, 130, 190), (120, 220, 215), (200, 210, 120)]
GAP, SLATE = (255, 95, 85), (148, 163, 184)


class ShootingTab(QtWidgets.QWidget):
    def __init__(self, page, view):
        """`view` is one of the page's views with scene, slider, plot and text."""
        super().__init__(page)
        self.page, self.view, self.runs, self._key = page, view, None, None
        self.arcs, self.error = _ispin(5, 2, 8), _spin(600.0, 0.0, 1e7, 100.0, 0, "km")
        self.arcs.setToolTip("Number of arcs of equal duration into which the period is divided")
        self.error.setToolTip("Displacement of each point of the initial approximation from the orbit, in a random direction; the velocity is displaced by the same number of nondimensional units")
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(8, 6, 8, 0)
        for label, w in (("Arcs", self.arcs), ("Error of the initial guess", self.error)):
            bar.addWidget(QtWidgets.QLabel(label))
            bar.addWidget(w)
            bar.addSpacing(12)
        bar.addStretch(1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(bar)
        lay.addWidget(view["widget"], 1)
        self._soon = QtCore.QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.setInterval(200)
        self._soon.timeout.connect(self.compute)
        for w in (self.arcs, self.error):
            w.valueChanged.connect(lambda *_: self._soon.start())

    def suggest(self):
        """An error of 1 % of the Hill radius, to one digit."""
        m = CA._seed_for_dc(*self._orbit())[0]
        e = 0.01 * CA.hill_radius(m) * m.lstar
        d = 10.0 ** np.floor(np.log10(e))
        self.error.blockSignals(True)
        self.error.setSingleStep(d)
        self.error.setValue(round(e / d) * d)
        self.error.blockSignals(False)

    def _orbit(self):
        return self.page.system.currentData(), self.page.family.currentData()

    def update_for_page(self):
        """When the tab is opened or another orbit chosen."""
        if self._key != self._orbit():
            self._key = self._orbit()
            self.suggest()
            self.compute()

    def compute(self):
        self._soon.stop()
        self._key = self._orbit()
        self.runs = [CA.multiple_shooting_steps(*self._key, arcs=n, error_km=self.error.value()) for n in (self.arcs.value(), 1)]
        s = self.view["slider"]
        s.blockSignals(True)
        s.setRange(0, len(self.runs[0]["iterations"]) - 1)
        s.setValue(0)
        s.blockSignals(False)
        self.draw()

    def draw(self, *_):
        if self.runs is None:
            return
        many, one = self.runs
        its, k = many["iterations"], self.view["slider"].value()
        it, m, sc, n = its[k], many["model"], self.view["scene"], many["arcs"]
        self.view["label"].setText(f"Iteration {k} of {len(its) - 1}")
        sc.begin(extent=0.45, grid=False)
        ref = many["reference"]
        self.page._moon(sc, m, ref)
        sc.line(ref[:, :3], SLATE, 1.2, 0.5)
        for j, a in enumerate(it["arcs"]):
            sc.line(a, ARCS[j % len(ARCS)], 3.0)
            sc.points(a[:1], (255, 255, 255), 9)
            sc.line(np.vstack([a[-1], it["X"][(j + 1) % n, :3]]), GAP, 3.0)
        mid = 0.5 * (ref[:, :3].min(0) + ref[:, :3].max(0))
        sc.fit(mid + 1.35 * (ref[:, :3] - mid))
        sc.set_legend([(ARCS[0], f"The {n} arcs, each from its own initial state"), ((255, 255, 255), "Initial states"), (GAP, "Defects"), (SLATE, "Orbit used for the initial guess")])
        p = self.view["plot"]
        p.clear()
        p.addLegend(offset=(10, 10))
        for run, color, name in ((one, GAP, "1 arc, same first point"), (many, ARCS[0], f"{n} arcs")):
            r = np.log10(np.maximum([q["residual"] for q in run["iterations"]], 1e-17))
            p.plot(np.arange(len(r)), r, pen=pen(color, 2.0), symbol="o", symbolSize=8, symbolBrush=color, name=name)
        p.plot([k], [np.log10(max(it["residual"], 1e-17))], pen=None, symbol="o", symbolSize=14, symbolBrush=(255, 205, 86))
        p.getPlotItem().getAxis("bottom").setTicks([[(j, str(j)) for j in range(0, 16)]])
        self.view["text"].set_math(shooting_html(many, one, k, current_theme()))


def _km(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.2g}" if v >= 1e-3 else f"{power(v)}"


def shooting_html(run, one, k, theme):
    its, it, m, n = run["iterations"], run["iterations"][k], run["model"], run["arcs"]
    T, last = Text(theme), k == len(run["iterations"]) - 1
    T.title(f"Multiple shooting, iteration {k} of {len(its) - 1}")
    T.head("Purpose of the division into arcs", False)
    a, b = one["iterations"][0], its[0]
    T.par("Multiple shooting avoids the integration of a strongly unstable orbit over a long time (Gómez and Mondelo 2001, Sect. 2.1). To first order, a deviation in the initial state is multiplied by at most the largest singular value of the state transition matrix. "
          f"In this example the factor is ${number(a['growth'], 0)}$ over the whole period and at most ${number(b['growth'], 1)}$ over one of {n} arcs. "
          f"With a displacement of {run['error_km']:,.0f} km in the initial approximation, the final position after one period differs from the initial position by {_km(a['gap_km'][0])} km, whereas the largest defect in position between consecutive arcs is {_km(b['gap_km'].max())} km. "
          "Newton's method uses a linearisation of the constraints, which is accurate only for small defects.")
    if not one["converged"]:
        T.par(f"The plot compares the norm of the constraints in both computations. The iteration with one arc does not converge, and the iteration with {n} arcs " + ("converges." if run["converged"] else "does not reach the tolerance either."))
    else:
        T.par("The plot compares the norm of the constraints in both computations. For this orbit and this error, the iteration with one arc converges as well. The difference between the methods appears for a more unstable orbit, such as a halo orbit, or for a larger error.")
    T.head("Unknowns and conditions", False)
    T.par(rf"The unknowns are the initial states $\mathbf{{x}}_i$ of the $n={n}$ arcs and the period $T$, in total ${6 * n}+1={6 * n + 1}$ scalars. Each arc is integrated over the time $T/{n}$. Its final state must coincide with the initial state of the next arc, and the final state of the last arc must coincide with $\mathbf{{x}}_1$ (Pavlak 2013, Eq. 3.63 and Sect. 3.3.2; Gómez and Mondelo 2001, Eq. 2):")
    T.eq(r"X=(\mathbf{x}_1,\dots,\mathbf{x}_n,T)\,,\qquad \mathbf{F}_i=\varphi_{T/n}(\mathbf{x}_i)-\mathbf{x}_{i+1}=0\,,\qquad \mathbf{x}_{n+1}=\mathbf{x}_1")
    T.par(r"Here $\varphi_t(\mathbf{x})$ is the flow of the equations of motion, that is, the state at the time $t$ for the initial state $\mathbf{x}$ at $t=0$. The defects $\mathbf{F}_i$ of the current iteration have the following magnitudes in position [km] and velocity [m/s]:")
    v = 1e3 * m.lstar / m.tstar
    T.out.append("<table cellpadding='3'><tr><th align='left'>Arc</th>" + "".join(f"<td align='right'>{j + 1}</td>" for j in range(n)) + "</tr><tr><th align='left'>Position</th>"
                 + "".join(f"<td align='right'>{_plain(g)}</td>" for g in it["gap_km"]) + "</tr><tr><th align='left'>Velocity</th>"
                 + "".join(f"<td align='right'>{_plain(np.linalg.norm(g[3:]) * v)}</td>" for g in it["gaps"]) + "</tr></table>")
    if last:
        T.head("Converged solution" if run["converged"] else "No convergence", False)
        if run["converged"]:
            T.par(rf"With $\|F\|={power(it['residual'])}$, the {n} arcs form one closed orbit within the tolerance $10^{{-9}}$. The period changed from {run['period0'] * m.tstar / K.DAY:.5f} to {it['T'] * m.tstar / K.DAY:.5f} days. The solution is a member of the family "
                  "near the initial approximation and in general not the orbit from which this approximation was generated.")
        else:
            T.par("No admissible fraction of the step reduces the norm of the defects, or the maximum number of iterations is reached. A larger number of arcs or a more accurate initial approximation is required.")
        T.head("Application in the ephemeris model")
        T.par("In an ephemeris model the equations of motion depend on time. The epochs of the patch points and the durations of the arcs are then additional unknowns, and continuity in time is an additional constraint (Pavlak 2013, Eqs. 3.46 to 3.49). "
              "For transfers, discontinuities in velocity are permitted at selected points, where they represent impulsive manoeuvres (Sect. 5.4 there). In the program, the tab Ephemeris model of the page Periodic orbits applies this form of the method.")
        _sources(T)
        return T.html()
    T.head("Jacobian matrix of the constraints")
    T.par(r"The derivative of $\mathbf{F}_i$ with respect to $\mathbf{x}_i$ is the state transition matrix $\Phi_i$ of arc $i$, and the derivative with respect to $\mathbf{x}_{i+1}$ is $-I$. "
          r"The derivative with respect to the period is $\mathbf{f}_i/n$, where $\mathbf{f}_i$ is the right-hand side of the equations of motion at the end of arc $i$. For $n>1$ the Jacobian matrix is (compare Pavlak 2013, Eq. 3.49, for arcs with separate durations)")
    T.eq(r"DF=\begin{bmatrix}\Phi_1&-I&0&\cdots&\mathbf{f}_1/n\\0&\Phi_2&-I&\cdots&\mathbf{f}_2/n\\\vdots&&\ddots&\ddots&\vdots\\-I&0&\cdots&\Phi_n&\mathbf{f}_n/n\end{bmatrix}")
    T.par("The matrix is sparse, because each defect depends only on the initial states of two consecutive arcs and on the period. The first state transition matrix and the first defect are, in nondimensional units,")
    T.eq(rf"\Phi_1={numbers(it['phi'][0], 3)}")
    T.eq(rf"\mathbf{{F}}_1={numbers(it['gaps'][0], 6)}")
    T.head("Newton step of minimum norm", False)
    T.par(rf"Linearisation of the constraints yields the {6 * n} equations $DF\,\Delta X=-F$ for {6 * n + 1} unknowns (Pavlak 2013, Eq. 3.6). The solution is not unique, because the other members of the family and the same orbit with shifted initial points also satisfy the constraints. "
          r"Among all solutions of the linear system, the one of minimum Euclidean norm is selected, as in Gómez and Mondelo (2001, Sect. 2.1). "
          r"This $\Delta X$ has no component in the null space of $DF$ and is therefore a linear combination of the rows of $DF$:")
    T.lines([r"\Delta X&=DF^{T}\lambda", r"DF\,DF^{T}\lambda&=-F", r"\Delta X&=-DF^{+}F"])
    T.par(r"Here $DF^{+}$ is the pseudo-inverse. If the rows of $DF$ are linearly independent, it is equal to $DF^{T}(DF\,DF^{T})^{-1}$ (Pavlak 2013, Eq. 3.12). At a solution the rows are linearly dependent: the Jacobi constant has the same value at both ends of an arc, so that one of the constraints is implied by the others (p. 53 there). "
          r"The inverse does not exist in this case, and the program computes the step by a least-squares method based on the singular value decomposition.")
    s, d = it["step"], its[k + 1]
    T.par("The corrections of the first initial state and of the period are")
    T.eq(rf"\Delta\mathbf{{x}}_1={numbers(s[:6], 6)}\,,\qquad\Delta T={number(s[-1], 6)}")
    if it["taken"] < 1:
        T.par(f"The full step would increase the norm of the defects. The step is therefore multiplied by ${it['taken']:g}$.")
    T.par(rf"The norm $\|F\|$ changes from ${power(it['residual'])}$ to ${power(d['residual'])}$" + (". Near a solution, quadratic convergence is expected: the new norm is approximately proportional to the square of the previous one (Pavlak 2013, p. 32), until the error of the numerical integration is reached." if it["residual"] < 1e-2 else "."))
    _sources(T)
    return T.html()


def _sources(T):
    T.par("<i>Sources: Pavlak, Trajectory Design and Orbit Maintenance Strategies in Multi-Body Dynamical Regimes, PhD thesis, Purdue University (2013), sections 3.1, 3.2.5, 3.3.2 and 5.4. "
          "Gómez and Mondelo, The dynamics around the collinear equilibrium points of the RTBP, Physica D 157 (2001), section 2.1.</i>")


def _plain(v):
    if v >= 0.01:
        return f"{v:,.2f}" if v < 100 else f"{v:,.0f}"
    if v == 0:
        return "0"
    m, e = f"{v:.0e}".split("e")
    return f"{m}·10<sup>{int(e)}</sup>"
