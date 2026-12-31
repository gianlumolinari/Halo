"""Page: numerical integrators compared on the same orbit, symplectic ones included."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import steppers as S
from .common import Page, _group, _ispin, _spin
from .frames_text import Text, number, numbers, power
from .theme import current_theme
from .views import Table, pen, plot2d

COLORS = {"euler": (148, 163, 184), "symplectic_euler": (200, 120, 235), "leapfrog": (90, 180, 255), "rk4": (255, 110, 100), "yoshida4": (95, 225, 150),
          "yoshida6": (255, 215, 90), "kahan_li8": (255, 150, 60), "wisdom_holman": (240, 130, 190), "dop853": (235, 235, 245)}
START = ("leapfrog", "rk4", "yoshida4", "kahan_li8", "dop853")
CHOICES = (("Asteroid, 3:2 to Jupiter", "hilda", 1000), ("Two bodies", "kepler", 1000), ("Distant retrograde orbit", "dro", 1000), ("L2 halo orbit", "halo", 6))
SOURCES = ("Hairer, Lubich and Wanner, Geometric Numerical Integration (2006), chapters II, VI and IX. Yoshida, Physics Letters A 150 (1990), 262. Kahan and Li, Mathematics of Computation 66 "
           "(1997), 1089. Wisdom and Holman, Astronomical Journal 102 (1991), 1528.")


class IntegratorsPage(Page):
    FLOATING = False
    title = "Numerical integrators"
    summary = "The same orbit computed by different integrators: which ones keep the energy, how fast the error grows, and what it costs."

    def __init__(self, win):
        super().__init__(win, controls_width=(290, 340))
        self.problem, self.runs = None, {}
        self.which = QtWidgets.QComboBox()
        for name, key, _ in CHOICES:
            self.which.addItem(name, key)
        self.ecc = _spin(0.5, 0.0, 0.95, 0.05, 2)
        self.revs = _ispin(1000, 1, 20000, 100)
        self.cost = _ispin(500, 30, 20000, 100)
        self.cost.setToolTip("How often the force is computed in one revolution. A method that needs four evaluations for a step gets steps four times as long, "
                             "so that all methods with a fixed step do the same work. DOP853 follows its tolerance.")
        self.tol = QtWidgets.QComboBox()
        for k in (6, 8, 10, 12, 13):
            self.tol.addItem(f"1e-{k}", 10.0**-k)
        self.tol.setCurrentIndex(3)
        self.tol.setToolTip("DOP853 chooses its steps itself, so that the error of each stays below this")
        self.form.addWidget(_group("Orbit", [("Orbit", self.which), ("Eccentricity", self.ecc), ("Revolutions", self.revs)]))
        self.form.addWidget(_group("Work", [("Force evaluations per revolution", self.cost), ("Tolerance of DOP853", self.tol)]))
        self.boxes = {}
        rows = []
        for k, m in S.METHODS.items():
            b = QtWidgets.QCheckBox(m.name)
            b.setChecked(k in START)
            b.setStyleSheet(f"QCheckBox {{ color: rgb{COLORS[k]}; }}" if current_theme() == "dark" else "")
            b.toggled.connect(self.draw)
            self.boxes[k] = b
            rows.append(b)
        self.form.addWidget(_group("Methods", rows))
        self.finish()

        self.energy = plot2d("Largest error of the energy so far", "revolutions", "|H − H₀| / |H₀|", logx=True)
        self.position = plot2d("Error of the position", "revolutions", "distance / unit of length", logx=True)
        self.path = plot2d("Path in the last revolution", "x", "y", equal=True)
        self.work = plot2d("What an accuracy costs", "force evaluations per revolution", "error of the position")
        for p in (self.energy, self.position, self.work):
            p.setLogMode(x=True, y=True)
        ticks = (50, 100, 200, 500, 1000, 2000, 5000)
        self.work.getAxis("bottom").setTicks([[(np.log10(k), f"{k:,}") for k in ticks]])
        errors = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        errors.addWidget(self.energy)
        errors.addWidget(self.position)
        self.views = QtWidgets.QTabWidget()
        self.views.addTab(errors, "Errors")
        self.views.addTab(self.path, "Path")
        self.views.addTab(self.work, "Cost")
        self.views.currentChanged.connect(self.draw)
        self.text = self.live_text(lesson=True)
        self.tabs.addTab(self.views, "Comparison")
        self.tabs.tabBar().hide()
        self.table = Table(["Method", "Order", "Symplectic", "Steps per revolution", "Evaluations per revolution", "Largest energy error", "Position error at the end", "Time [ms]"])
        self.add_bottom("Every method over all the revolutions", self.table, 200)
        self.which.currentIndexChanged.connect(self._other)
        self._later = QtCore.QTimer(self)
        self._later.setSingleShot(True)
        self._later.setInterval(150)
        self._later.timeout.connect(self.compute)
        for w in (self.ecc, self.revs, self.cost):
            w.valueChanged.connect(lambda *_: self._later.start())
        self.tol.currentIndexChanged.connect(lambda *_: self._later.start())
        self.ecc.setEnabled(False)

    def showEvent(self, e):
        super().showEvent(e)
        if self.problem is None:
            self.compute()

    def theme_changed(self):
        if self.problem is not None:
            self.compute()

    def _other(self, *_):
        key = self.which.currentData()
        self.ecc.setEnabled(key == "kepler")
        self.revs.blockSignals(True)
        self.revs.setValue({k: n for _, k, n in CHOICES}[key])
        self.revs.blockSignals(False)
        self.compute()

    # ---- computing
    def compute(self):
        self._later.stop()
        key = self.which.currentData()
        self.problem = p = S.kepler(self.ecc.value()) if key == "kepler" else S.PROBLEMS[key]()
        n, c = self.revs.value(), self.cost.value()
        self.runs = {k: S.run(p, k, n, c, tol=self.tol.currentData()) for k in S.METHODS}
        self.errors = {k: S.position_error(p, r) if len(r.x) else np.array([]) for k, r in self.runs.items()}
        self.precisions = None
        rows = []
        for k, r in self.runs.items():
            m = r.method
            lost = r.failed or not len(r.x)
            rows.append([m.name, str(m.order), "yes" if m.symplectic else "no", f"{1 / r.step:,.0f}", f"{r.evaluations:,.0f}",
                         "failed" if lost else f"{r.energy_error.max():.1e}", "failed" if lost else f"{self.errors[k][-1]:.1e}", f"{1e3 * r.seconds:.1f}"])
        self.table.fill(rows)
        self.note(f"{p.name}, {n:,} revolutions")
        self.draw()
        runs, errors = self.runs, self.errors
        self.text.set_math(lambda: text_html(p, runs, errors, n, c, current_theme()))

    def shown(self):
        return [k for k, b in self.boxes.items() if b.isChecked()]

    def draw(self, *_):
        if self.problem is None:
            return
        view = self.views.currentIndex()
        tiny = 1e-17
        if view == 0:
            for p in (self.energy, self.position):
                p.clear()
                p.addLegend(offset=(10, 10))
            for k in self.shown():
                r = self.runs[k]
                if len(r.x):
                    self.energy.plot(r.revolutions, np.maximum(np.maximum.accumulate(r.energy_error), tiny), pen=pen(COLORS[k], 2.0), name=r.method.name)
                    self.position.plot(r.revolutions, np.maximum(self.errors[k], tiny), pen=pen(COLORS[k], 2.0), name=r.method.name)
            self.energy.setYRange(-16, 0.5)
            self.position.setYRange(-16, 1)
        elif view == 1:
            p, q = self.path, self.problem
            p.clear()
            p.addLegend(offset=(10, 10))
            t = np.linspace(0, 1, 400)
            ref = S.reference(q, t)
            p.plot(ref[:, 0], ref[:, 1], pen=pen((148, 163, 184), 4.0), name="Exact path")
            n = self.revs.value()
            for k in self.shown():
                x = self._last_revolution(k)
                if x is not None:
                    p.plot(x[:, 0], x[:, 1], pen=pen(COLORS[k], 1.6), name=S.METHODS[k].name)
            p.plot([0.0] + ([1.0] if q.gm2 else []), [0.0] + ([0.0] if q.gm2 else []), pen=None, symbol="o", symbolSize=9, symbolBrush=(255, 214, 96))
            p.getPlotItem().setTitle(f"Path in revolution {n:,}" + (", in the turning frame" if q.w else ""))
            lim = 1.6 * np.abs(ref[:, :2]).max()
            p.setXRange(-lim, lim)
            p.setYRange(-lim, lim)
        else:
            if self.precisions is None:
                n = min(20, self.revs.value())
                self.precisions = n, {k: S.precision(self.problem, k, n) for k in S.METHODS}
            p, (n, out) = self.work, self.precisions
            p.clear()
            p.addLegend(offset=(10, 10))
            for k in self.shown():
                if out[k]:
                    a = np.array(out[k])
                    p.plot(a[:, 0], np.maximum(a[:, 1], tiny), pen=pen(COLORS[k], 2.0), symbol="o", symbolSize=6, symbolBrush=COLORS[k], name=S.METHODS[k].name)
            p.getPlotItem().setTitle(f"What an accuracy costs, over {n} revolutions")
            p.setYRange(-14, 1)

    def _last_revolution(self, k):
        """The path of one revolution, continued from the last stored state with the same method."""
        r = self.runs[k]
        if r.failed or not len(r.x):
            return None
        q = S.Problem(**{**self.problem.__dict__, "x0": r.x[-1]})
        return S.run(q, k, 1, max(self.cost.value(), 200 * r.method.evaluations) if k != "dop853" else 500, records=300, tol=self.tol.currentData()).x

    def run_primary(self):
        self.compute()


def text_html(p, runs, errors, n, cost, theme):
    T = Text(theme)
    T.title("How an integrator works, and which one to take")
    T.head("Small steps", False)
    T.par("The orbit has no formula once a third body pulls. A computer therefore goes from one point to the next in small steps $h$. Every step makes a small error, "
          "and what matters after many revolutions is how the errors add up.")
    T.head("Two motions that are known exactly")
    T.par("Let $\\mathbf{q}$ be the position and $\\mathbf{p}$ the velocity" + (", both along axes that turn; $\\mathbf{p}$ is the velocity relative to the larger body, seen from axes that do not turn" if p.w else "")
          + ". The energy is a sum of two parts:")
    if p.gm2:
        T.eq(r"H=H_{\mathrm{drift}}+H_{\mathrm{kick}}\,,\qquad H_{\mathrm{drift}}=\frac{\mathbf{p}^2}{2}-(x\,p_y-y\,p_x)")
        T.eq(r"H_{\mathrm{kick}}=-\frac{1-\mu}{|\mathbf{q}|}-\frac{\mu}{|\mathbf{q}-\hat{\mathbf{x}}|}+\mu\,x")
        T.par(f"The larger body is at the origin, the smaller one at $\\hat{{\\mathbf{{x}}}}=(1,0,0)$, and $\\mu={number(p.gm2, 7)}$. With the drift alone the body flies straight on while the axes turn. "
              "With the kick alone it stays where it is and only $\\mathbf{p}$ changes. Each of the two can be written down:")
        T.eq(r"\mathrm{drift:}\ \ \mathbf{q}\rightarrow R(h)\,(\mathbf{q}+h\,\mathbf{p})\,,\ \ \mathbf{p}\rightarrow R(h)\,\mathbf{p}\qquad\ \mathrm{kick:}\ \ \mathbf{p}\rightarrow\mathbf{p}+h\,\mathbf{F}(\mathbf{q})")
        T.par("$R(h)$ turns the components by the angle $-h$ about $z$, because the axes turn by $+h$.")
    else:
        T.eq(r"H=H_{\mathrm{drift}}+H_{\mathrm{kick}}\,,\qquad H_{\mathrm{drift}}=\frac{\mathbf{p}^2}{2}\,,\qquad H_{\mathrm{kick}}=-\frac{\mu}{|\mathbf{q}|}")
        T.par("With the drift alone the body flies straight on. With the kick alone it stays where it is and only $\\mathbf{p}$ changes. Each of the two can be written down:")
        T.eq(r"\mathrm{drift:}\ \ \mathbf{q}\rightarrow\mathbf{q}+h\,\mathbf{p}\qquad\qquad\mathrm{kick:}\ \ \mathbf{p}\rightarrow\mathbf{p}+h\,\mathbf{F}(\mathbf{q})")
    T.head("Leapfrog: half a drift, a kick, half a drift")
    h, q0, p0 = _first_step(p, runs["leapfrog"])
    a = _drift(p.w, h / 2, q0, p0)
    F = _force(p, a[0])
    p1 = a[1] + h * F
    b = _drift(p.w, h / 2, a[0], p1)
    T.par(f"The first step of this page, $h=T/{round(1 / runs['leapfrog'].step)}={number(h, 6)}$:")
    d = 6
    T.eq(rf"\mathbf{{q}}_0={numbers(q0[:2], d)},\ \ \mathbf{{p}}_0={numbers(p0[:2], d)}\ \ \rightarrow\ \ \mathbf{{q}}_{{1/2}}={numbers(a[0][:2], d)}")
    T.eq(rf"\mathbf{{F}}(\mathbf{{q}}_{{1/2}})={numbers(F[:2], d)}\ \ \rightarrow\ \ \mathbf{{p}}_{{1}}={numbers(b[1][:2], d)},\ \ \mathbf{{q}}_{{1}}={numbers(b[0][:2], d)}")
    T.par("Only $x$ and $y$ are written." if not np.any(q0[2:]) else "The components $x$ and $y$ are written; $z$ goes the same way.")
    T.head("Why the energy stays", False)
    T.par("A step made of exact motions of energies is <b>symplectic</b>: it keeps the sum of the areas in the planes of $q_i$ and $p_i$, as the true motion does. Such a method follows, almost exactly, "
          "the motion of a slightly different energy. For leapfrog")
    T.eq(r"\tilde{H}=H+h^2H_2+h^4H_4+\dots")
    T.par("If the step is small enough, $\\tilde{H}$ is kept almost exactly, so $H$ stays within a narrow band and does not drift away. With too few steps in a revolution this is lost. Classical Runge–Kutta has no such energy: the small losses or gains of the steps add up.")
    lf, rk = runs["leapfrog"], runs["rk4"]
    if not (lf.failed or rk.failed) and len(lf.x) > 20 and len(rk.x) > 20:
        i = lambda r, f: r.energy_error[: max(1, int(f * len(r.energy_error)))].max()                      # noqa: E731
        T.par(f"Here, after a tenth of the revolutions and after all {n:,}, the largest error of the energy is")
        T.lines([rf"\mathrm{{leapfrog:}}\quad&{power(i(lf, 0.1))}\ \rightarrow\ {power(i(lf, 1.0))}", rf"\mathrm{{Runge\!-\!Kutta\ 4:}}\quad&{power(i(rk, 0.1))}\ \rightarrow\ {power(i(rk, 1.0))}"])
    T.head("Higher order from the same pieces")
    w1 = S.METHODS["yoshida4"].weights[0]
    w0 = S.METHODS["yoshida4"].weights[1]
    T.par("Three leapfrog steps of length $w_1h,\\ w_0h,\\ w_1h$ make one step $h$. The error of third order in $h$ is cancelled if the lengths add up to one step and their cubes to zero:")
    T.eq(r"2w_1+w_0=1\,,\quad 2w_1^3+w_0^3=0\quad\Rightarrow\quad w_1=\frac{1}{2-2^{1/3}}" + rf"={number(w1, 6)}\,,\quad w_0={number(w0, 6)}")
    T.par("The middle step goes backwards in time. This is Yoshida's method of order 4. In the same way 7 stages give order 6, and 17 stages give order 8 (Kahan and Li).")
    T.head("Wisdom and Holman: start from the ellipse")
    if p.gm2:
        T.par("Near one heavy body the orbit is almost an ellipse. So the drift can be the whole motion about that body, which is known exactly, and the kick only the pull of the other one. The error is then "
              f"smaller by about $\\mu={power(p.gm2)}$." + (" At this orbit it does not help: near the Moon the pull of the Moon is not a small disturbance of an ellipse about the Earth." if p.system == "earth-moon" else
                                                          " This is the method used for the planets over millions of years."))
    else:
        T.par("Near one heavy body the orbit is almost an ellipse. So the drift can be the whole motion about that body, which is known exactly, and the kick only the pull of the others. With two bodies there "
              "are no others: the method gives the exact orbit, whatever the step. Choose the asteroid to see it at work.")
    T.head("Which one to take", False)
    if p.name.startswith("Halo"):
        T.par("This orbit is <b>unstable</b>: a small error grows by a large factor in each revolution, whoever made it. No integrator can follow it for long, and keeping the energy does not help. The error of the "
              "first steps decides, so a method of high order with small steps is best.")
    best = min((k for k in runs if not runs[k].failed and len(errors[k])), key=lambda k: errors[k][-1])
    if errors[best][-1] > 0.05:
        T.par(f"After {n:,} revolutions none of the positions can be trusted any more: the smallest error is {errors[best][-1]:.1g} units of length. Take fewer revolutions or more evaluations. In general:")
    else:
        T.par(f"With {cost:,} evaluations per revolution the position after {n:,} revolutions is best with <b>{S.METHODS[best].name}</b> (error {errors[best][-1]:.1e})" + (
        ", where the tolerance set the number of evaluations" if best == "dop853" else "") + ". In general:")
    T.out.append("<ul style='margin-top:0;'><li>For one flight, from hours to years: a method of high order that chooses its steps, such as DOP853. Halo uses it wherever it integrates an orbit, "
                 "because the step must become short near a planet.</li><li>For very many revolutions of an orbit that keeps away from the bodies: a symplectic method with a fixed step.</li>"
                 "<li>A symplectic method loses its advantage when the step is changed along the way.</li></ul>")
    T.par("The view <b>Cost</b> shows the error against the work. The steeper the line, the higher the order. At the bottom the lines end where the rounding of the numbers begins.")
    T.par(f"<i>Sources: {SOURCES}</i>")
    return T.html()


def _first_step(p, run):
    q = np.array(p.x0[:3])
    return p.period * run.step, q, p.x0[3:] + p.w * np.array([-q[1], q[0], 0.0])


def _drift(w, h, q, p):
    c, s = np.cos(w * h), np.sin(w * h)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return R @ (q + h * p), R @ p


def _force(p, q):
    f = -p.gm1 * q / np.linalg.norm(q) ** 3
    if p.gm2:
        d = q - [1.0, 0, 0]
        f = f - p.gm2 * d / np.linalg.norm(d) ** 3 - [p.gm2, 0, 0]
    return f
