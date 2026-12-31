"""Tab of the Differential correction page: the same correction with the orbit cut into arcs, next to the one with a single arc."""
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
        self.arcs.setToolTip("Into how many pieces of the same duration the period is cut")
        self.error.setToolTip("How far each point of the guess is moved away from the orbit, in a random direction; its velocity by the same number of units")
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(8, 6, 8, 0)
        for label, w in (("Arcs", self.arcs), ("Error of the guess", self.error)):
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
        sc.set_legend([(ARCS[0], f"The {n} arcs, each from its own start"), ((255, 255, 255), "Starts"), (GAP, "Gaps"), (SLATE, "Orbit that the guess was made from")])
        p = self.view["plot"]
        p.clear()
        p.addLegend(offset=(10, 10))
        for run, color, name in ((one, GAP, "1 arc, from the same first point"), (many, ARCS[0], f"{n} arcs")):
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
    T.head("Why cut the orbit", False)
    a, b = one["iterations"][0], its[0]
    T.par(f"An error at the start grows along the orbit. Over a whole period it can grow ${number(a['growth'], 0)}$ times here, over one of {n} arcs only ${number(b['growth'], 1)}$ times. "
          f"So a guess that is {run['error_km']:,.0f} km wrong misses its start by {_km(a['gap_km'][0])} km after one period, but no arc misses the next one by more than {_km(b['gap_km'].max())} km. "
          "Newton's method follows the tangent, and the tangent is only good for small misses.")
    if not one["converged"]:
        T.par(f"In the plot: with one arc the correction gets stuck, with {n} arcs " + ("it converges." if run["converged"] else "it gets further, but this guess is too bad for them too."))
    else:
        T.par("In the plot: this orbit and this error are kind enough for one arc too. Try a halo orbit or a larger error.")
    T.head("Unknowns and conditions", False)
    T.par(f"The unknowns are the {n} starting states and the period, ${6 * n}+1={6 * n + 1}$ numbers. Each arc is flown for $T/{n}$, and it must end where the next one starts; the last one ends at the first point:")
    T.eq(r"X=(\mathbf{x}_1,\dots,\mathbf{x}_n,T)\,,\qquad \mathbf{F}_i=\varphi_{T/n}(\mathbf{x}_i)-\mathbf{x}_{i+1}=0\,,\qquad \mathbf{x}_{n+1}=\mathbf{x}_1")
    T.par(r"$\varphi_t(\mathbf{x})$ is the state after flying from $\mathbf{x}$ for the time $t$. The gaps now, in km and m/s:")
    v = 1e3 * m.lstar / m.tstar
    T.out.append("<table cellpadding='3'><tr><th align='left'>Arc</th>" + "".join(f"<td align='right'>{j + 1}</td>" for j in range(n)) + "</tr><tr><th align='left'>Position</th>"
                 + "".join(f"<td align='right'>{_plain(g)}</td>" for g in it["gap_km"]) + "</tr><tr><th align='left'>Velocity</th>"
                 + "".join(f"<td align='right'>{_plain(np.linalg.norm(g[3:]) * v)}</td>" for g in it["gaps"]) + "</tr></table>")
    if last:
        T.head("Done" if run["converged"] else "No way on", False)
        if run["converged"]:
            T.par(rf"$\|F\|={power(it['residual'])}$: the {n} arcs are one closed orbit. The period changed from {run['period0'] * m.tstar / K.DAY:.5f} to {it['T'] * m.tstar / K.DAY:.5f} days: the method found "
                  "a periodic orbit near the guess, not the one that the guess was made from.")
        else:
            T.par("No part of the step makes the gaps smaller, or the largest number of iterations is reached. Take more arcs or a better guess.")
        T.head("Where it is used")
        T.par("For orbits in the ephemeris model, which have no symmetry to use, and for long transfers. There the times of the points are unknowns too, and jumps in velocity can be allowed at some of them: "
              "these are the burns. In Halo: the tab Ephemeris of the page Periodic orbits.")
        _sources(T)
        return T.html()
    T.head("How the gaps depend on the unknowns")
    T.par(r"Moving the start $\mathbf{x}_i$ moves the end of its own arc by the state transition matrix $\Phi_i$; moving $\mathbf{x}_{i+1}$ moves the place where arc $i$ should end. "
          r"A longer period moves each end along the flight, by $\mathbf{f}/n$:")
    T.eq(r"DF=\begin{bmatrix}\Phi_1&-I&0&\cdots&\mathbf{f}_1/n\\0&\Phi_2&-I&\cdots&\mathbf{f}_2/n\\\vdots&&\ddots&\ddots&\vdots\\-I&0&\cdots&\Phi_n&\mathbf{f}_n/n\end{bmatrix}")
    T.par("Most of it is zero: an arc knows only its own start and the next one. The first of the matrices, and the first gap:")
    T.eq(rf"\Phi_1={numbers(it['phi'][0], 3)}")
    T.eq(rf"\mathbf{{F}}_1={numbers(it['gaps'][0], 6)}")
    T.head("The step", False)
    T.par(rf"There are {6 * n + 1} unknowns and {6 * n} equations $DF\,\Delta X=-F$. Every orbit of the family and every shift along the orbit is a solution, so at a solution one equation follows from the others: "
          r"the Jacobi constant is the same at both ends of an arc. Of all steps the shortest is taken. "
          r"The shortest $\Delta X$ has no part that $DF$ does not see, so it is a combination of the rows of $DF$:")
    T.lines([r"\Delta X&=DF^{T}\lambda", r"DF\,DF^{T}\lambda&=-F", r"\Delta X&=-DF^{+}F"])
    T.par(r"$DF^{+}$ is the pseudo-inverse. Where the rows of $DF$ are independent it is $DF^{T}(DF\,DF^{T})^{-1}$. At a solution that inverse does not exist, so the step is computed by least squares.")
    s, d = it["step"], its[k + 1]
    T.par("In numbers, for the first start and the period:")
    T.eq(rf"\Delta\mathbf{{x}}_1={numbers(s[:6], 6)}\,,\qquad\Delta T={number(s[-1], 6)}")
    if it["taken"] < 1:
        T.par(f"The whole step would make the gaps larger, so only ${it['taken']:g}$ of it is taken.")
    T.par(rf"$\|F\|$ goes from ${power(it['residual'])}$ to ${power(d['residual'])}$" + (", about its square times a constant: the number of correct digits doubles." if it["residual"] < 1e-2 else "."))
    _sources(T)
    return T.html()


def _sources(T):
    T.par("<i>Sources: Stoer and Bulirsch, Introduction to Numerical Analysis, Sec. 7.3.5 (multiple shooting). Pavlak, Trajectory Design and Orbit Maintenance Strategies in Multi-Body Dynamical Regimes, "
          "PhD thesis, Purdue University (2013).</i>")


def _plain(v):
    if v >= 0.01:
        return f"{v:,.2f}" if v < 100 else f"{v:,.0f}"
    if v == 0:
        return "0"
    m, e = f"{v:.0e}".split("e")
    return f"{m}·10<sup>{int(e)}</sup>"
