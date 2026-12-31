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
SOURCES = ("Boudad, PhD thesis, Purdue University (2022). Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design. Meyer and Offin, Introduction to Hamiltonian Dynamical "
           "Systems and the N-Body Problem, 3rd ed. (2017). Laskar and Robutel, Celestial Mechanics and Dynamical Astronomy 80 (2001), 39. Bravetti, Seri, Vermeeren and Zadra, arXiv:1909.02613 (2019). Wisdom "
           "and Holman, Astronomical Journal 102 (1991), 1528. Rein and Spiegel, Monthly Notices of the Royal Astronomical Society 446 (2015), 1424. Netlib, ode/composition.txt. Original works on the methods: "
           "Yoshida, Physics Letters A 150 (1990), 262; Kahan and Li, Mathematics of Computation 66 (1997), 1089; Hairer, Lubich and Wanner, Geometric Numerical Integration (2006), chapters II, VI and IX.")


class IntegratorsPage(Page):
    FLOATING = False
    title = "Numerical integrators"
    summary = "The same orbit computed with different integrators: conservation of the energy, growth of the position error, and computational cost."

    def __init__(self, win):
        super().__init__(win, controls_width=(290, 340))
        self.problem, self.runs = None, {}
        self.which = QtWidgets.QComboBox()
        for name, key, _ in CHOICES:
            self.which.addItem(name, key)
        self.ecc = _spin(0.5, 0.0, 0.95, 0.05, 2)
        self.revs = _ispin(1000, 1, 20000, 100)
        self.cost = _ispin(500, 30, 20000, 100)
        self.cost.setToolTip("Number of evaluations of the acceleration per revolution. A method with four evaluations per step uses a step four times as long, "
                             "so that all methods with a fixed step require the same number of evaluations. DOP853 selects its step from the tolerance.")
        self.tol = QtWidgets.QComboBox()
        for k in (6, 8, 10, 12, 13):
            self.tol.addItem(f"1e-{k}", 10.0**-k)
        self.tol.setCurrentIndex(3)
        self.tol.setToolTip("DOP853 selects each step such that its estimated error remains below this value")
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

        self.energy = plot2d("Largest energy error up to each revolution", "revolutions", "|H − H₀| / |H₀|", logx=True)
        self.position = plot2d("Position error", "revolutions", "distance / unit of length", logx=True)
        self.path = plot2d("Trajectory in the last revolution", "x", "y", equal=True)
        self.work = plot2d("Position error and number of evaluations", "evaluations per revolution", "position error")
        for p in (self.energy, self.position, self.work):
            p.setLogMode(x=True, y=True)
        ticks = (50, 100, 200, 500, 1000, 2000, 5000)
        self.work.getAxis("bottom").setTicks([[(np.log10(k), f"{k:,}") for k in ticks]])
        errors = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        errors.addWidget(self.energy)
        errors.addWidget(self.position)
        self.views = QtWidgets.QTabWidget()
        self.views.addTab(errors, "Errors")
        self.views.addTab(self.path, "Trajectory")
        self.views.addTab(self.work, "Computational cost")
        self.views.currentChanged.connect(self.draw)
        self.text = self.live_text(lesson=True)
        self.tabs.addTab(self.views, "Comparison")
        self.tabs.tabBar().hide()
        self.table = Table(["Method", "Order", "Symplectic", "Steps per revolution", "Evaluations per revolution", "Largest energy error", "Final position error", "Time [ms]"])
        self.add_bottom("All methods over the whole number of revolutions", self.table, 200)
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
            p.plot(ref[:, 0], ref[:, 1], pen=pen((148, 163, 184), 4.0), name="Reference orbit")
            n = self.revs.value()
            for k in self.shown():
                x = self._last_revolution(k)
                if x is not None:
                    p.plot(x[:, 0], x[:, 1], pen=pen(COLORS[k], 1.6), name=S.METHODS[k].name)
            p.plot([0.0] + ([1.0] if q.gm2 else []), [0.0] + ([0.0] if q.gm2 else []), pen=None, symbol="o", symbolSize=9, symbolBrush=(255, 214, 96))
            p.getPlotItem().setTitle(f"Trajectory in revolution {n:,}" + (", in the rotating frame" if q.w else ""))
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
            p.getPlotItem().setTitle(f"Position error and number of evaluations, over {n} revolutions")
            p.setYRange(-14, 1)

    def _last_revolution(self, k):
        """The trajectory over one revolution, continued from the last stored state with the same method."""
        r = self.runs[k]
        if r.failed or not len(r.x):
            return None
        q = S.Problem(**{**self.problem.__dict__, "x0": r.x[-1]})
        return S.run(q, k, 1, max(self.cost.value(), 200 * r.method.evaluations) if k != "dop853" else 500, records=300, tol=self.tol.currentData()).x

    def run_primary(self):
        self.compute()


def text_html(p, runs, errors, n, cost, theme):
    T = Text(theme)
    T.title("Comparison of numerical integrators for orbits")
    T.head("Time steps and the accumulation of errors", False)
    T.par("The equations of motion of the circular restricted three-body problem (CR3BP) have no solution in closed form (Boudad, p. 34). A trajectory is therefore computed at discrete times separated by a step $h$. "
          "Each step introduces a small truncation error, and the accuracy after many revolutions depends on the accumulation of these errors. This accumulation is compared here for integrators of different type and "
          "order. The position error is the distance from a reference solution, which is obtained from Kepler's equation for two bodies and from Taylor series of high order for three bodies.")
    T.head("Splitting of the Hamiltonian into two solvable parts")
    T.par("Let $\\mathbf{q}$ be the position and $\\mathbf{p}$ the momentum per unit mass" + (", both expressed along the rotating axes. The momentum $\\mathbf{p}$ is the velocity relative to the larger primary with respect to inertial "
          "axes" if p.w else ", which here equals the velocity") + ". The Hamiltonian, the energy per unit mass, is the sum of two parts:")
    if p.gm2:
        T.eq(r"H=H_{\mathrm{drift}}+H_{\mathrm{kick}}\,,\qquad H_{\mathrm{drift}}=\frac{\mathbf{p}^2}{2}-(x\,p_y-y\,p_x)")
        T.eq(r"H_{\mathrm{kick}}=-\frac{1-\mu}{|\mathbf{q}|}-\frac{\mu}{|\mathbf{q}-\hat{\mathbf{x}}|}+\mu\,x")
        T.par(f"This is the Hamiltonian of the CR3BP (Koon et al., eq. (2.3.11)) without an additive constant. The origin is moved from the barycentre to the larger primary, which yields the last term of $H_{{\\mathrm{{kick}}}}$. "
              f"The smaller primary is at $\\hat{{\\mathbf{{x}}}}=(1,0,0)$, and $\\mu={number(p.gm2, 7)}$. Under $H_{{\\mathrm{{drift}}}}$ alone, the motion is uniform and rectilinear with respect to inertial axes, while the "
              "coordinate axes rotate. Under $H_{\\mathrm{kick}}$ alone, the position is constant and only $\\mathbf{p}$ changes. Both motions over a step $h$ are known in closed form, with "
              "$\\mathbf{F}=-\\partial H_{\\mathrm{kick}}/\\partial\\mathbf{q}$:")
        T.eq(r"\mathrm{drift:}\ \ \mathbf{q}\rightarrow R(h)\,(\mathbf{q}+h\,\mathbf{p})\,,\ \ \mathbf{p}\rightarrow R(h)\,\mathbf{p}\qquad\ \mathrm{kick:}\ \ \mathbf{p}\rightarrow\mathbf{p}+h\,\mathbf{F}(\mathbf{q})")
        T.par("The matrix $R(h)$ rotates the components by the angle $-h$ about the $z$-axis, because the axes rotate by $+h$ during the step.")
    else:
        T.eq(r"H=H_{\mathrm{drift}}+H_{\mathrm{kick}}\,,\qquad H_{\mathrm{drift}}=\frac{\mathbf{p}^2}{2}\,,\qquad H_{\mathrm{kick}}=-\frac{\mu}{|\mathbf{q}|}")
        T.par("Under $H_{\\mathrm{drift}}$ alone, the motion is uniform and rectilinear. Under $H_{\\mathrm{kick}}$ alone, the position is constant and only $\\mathbf{p}$ changes. Both motions over a step $h$ are known in closed "
              "form, with $\\mathbf{F}=-\\partial H_{\\mathrm{kick}}/\\partial\\mathbf{q}$:")
        T.eq(r"\mathrm{drift:}\ \ \mathbf{q}\rightarrow\mathbf{q}+h\,\mathbf{p}\qquad\qquad\mathrm{kick:}\ \ \mathbf{p}\rightarrow\mathbf{p}+h\,\mathbf{F}(\mathbf{q})")
    T.head("The leapfrog method: half a drift, a kick, half a drift")
    h, q0, p0 = _first_step(p, runs["leapfrog"])
    a = _drift(p.w, h / 2, q0, p0)
    F = _force(p, a[0])
    p1 = a[1] + h * F
    b = _drift(p.w, h / 2, a[0], p1)
    T.par("The leapfrog method approximates the motion over a step $h$ by a drift over $h/2$, a kick over $h$ and a second drift over $h/2$. This symmetric composition is of second order in $h$ (Bravetti et al., "
          f"Proposition 6; Laskar and Robutel, p. 42). The first step on this page, with $h=T/{round(1 / runs['leapfrog'].step)}={number(h, 6)}$ and the period $T$, is")
    d = 6
    T.eq(rf"\mathbf{{q}}_0={numbers(q0[:2], d)},\ \ \mathbf{{p}}_0={numbers(p0[:2], d)}\ \ \rightarrow\ \ \mathbf{{q}}_{{1/2}}={numbers(a[0][:2], d)}")
    T.eq(rf"\mathbf{{F}}(\mathbf{{q}}_{{1/2}})={numbers(F[:2], d)}\ \ \rightarrow\ \ \mathbf{{p}}_{{1}}={numbers(b[1][:2], d)},\ \ \mathbf{{q}}_{{1}}={numbers(b[0][:2], d)}")
    T.par("The motion is planar, and only the components $x$ and $y$ are given." if not np.any(q0[2:]) else "Only the components $x$ and $y$ are given; $z$ is computed in the same way.")
    T.head("Conservation of the energy by symplectic methods", False)
    T.par("A map is <b>symplectic</b> if it conserves the sum of the oriented areas of the projections onto the planes of $q_i$ and $p_i$. The exact solution of a Hamiltonian system over a fixed time is a symplectic map (Meyer "
          "and Offin, Theorem 2.6.2), and a composition of symplectic maps is symplectic (Theorem 2.1.2). A step composed of exact solutions of the parts of $H$ is therefore symplectic. Formally, it is the exact solution "
          "for a modified Hamiltonian $\\tilde{H}$, which contains only even powers of the step if the composition is symmetric (Laskar and Robutel, eqs. (8) and (10)). For the leapfrog method")
    T.eq(r"\tilde{H}=H+h^2H_2+h^4H_4+\dots")
    T.par("For a sufficiently small step, $\\tilde{H}$ is conserved almost exactly, and the error of $H$ remains bounded in many situations instead of growing with time (Rein and Spiegel, p. 1424). This property is not "
          "guaranteed if the number of steps per revolution is too small. The classical Runge–Kutta method is not symplectic, and the energy error of such methods typically grows linearly with time (Rein and Spiegel, p. 1429).")
    lf, rk = runs["leapfrog"], runs["rk4"]
    if not (lf.failed or rk.failed) and len(lf.x) > 20 and len(rk.x) > 20:
        i = lambda r, f: r.energy_error[: max(1, int(f * len(r.energy_error)))].max()                      # noqa: E731
        T.par(f"On this page, the largest relative energy error after one tenth of the revolutions and after all {n:,} revolutions is")
        T.lines([rf"\mathrm{{leapfrog:}}\quad&{power(i(lf, 0.1))}\ \rightarrow\ {power(i(lf, 1.0))}", rf"\mathrm{{Runge\!-\!Kutta\ 4:}}\quad&{power(i(rk, 0.1))}\ \rightarrow\ {power(i(rk, 1.0))}"])
    T.head("Composition methods of higher order")
    w1 = S.METHODS["yoshida4"].weights[0]
    w0 = S.METHODS["yoshida4"].weights[1]
    T.par("One step $h$ is composed of three leapfrog steps of the lengths $w_1h,\\ w_0h,\\ w_1h$. The error term of third order in $h$ vanishes if the sum of the lengths is one step and the sum of their cubes is zero "
          "(Bravetti et al., Proposition 7 and eq. (14)):")
    T.eq(r"2w_1+w_0=1\,,\quad 2w_1^3+w_0^3=0\quad\Rightarrow\quad w_1=\frac{1}{2-2^{1/3}}" + rf"={number(w1, 6)}\,,\quad w_0={number(w0, 6)}")
    T.par("The middle step is negative. This is Yoshida's method of order 4. Negative steps cannot be avoided in compositions of drifts and kicks of an order higher than 2 (Laskar and Robutel, p. 42). Symmetric compositions of 7 "
          "leapfrog steps have order 6 (Bravetti et al., Table 1, column A), and a composition of 17 steps by Kahan and Li has order 8 (Netlib, scheme s17odr8a).")
    T.head("The Wisdom–Holman method: splitting into two-body motion and perturbation")
    if p.gm2:
        T.par("In the vicinity of one dominant body the trajectory is close to a Keplerian ellipse. In the method of Wisdom and Holman the first part of the Hamiltonian is therefore the complete two-body motion about this body, "
              "which is solved exactly, and the second part contains only the attraction of the other body (Wisdom and Holman, eqs. (4), (5) and (18)). The leading error term is proportional to the second part, and it is "
              f"smaller than that of the leapfrog method by a factor of about $\\mu={power(p.gm2)}$ (Laskar and Robutel, p. 42)." + (
                  " For the present orbit this advantage is lost, because the attraction of the Moon in its vicinity is not a small perturbation of a two-body orbit about the Earth." if p.system == "earth-moon" else
                  " Wisdom and Holman applied the method to the motion of the outer planets over a billion years."))
    else:
        T.par("In the vicinity of one dominant body the trajectory is close to a Keplerian ellipse. In the method of Wisdom and Holman the first part of the Hamiltonian is therefore the complete two-body motion about this body, "
              "which is solved exactly, and the second part contains only the attraction of the other bodies (Wisdom and Holman, eqs. (4), (5) and (18)). In the two-body problem the second part is zero, and the method yields "
              "the exact orbit for every step. The asteroid under Orbit is an example with a perturbing body.")
    T.head("Selection of an integrator", False)
    if p.name.startswith("Halo"):
        T.par("This orbit is <b>unstable</b>: an error of the state is amplified by a large factor in each revolution, irrespective of its origin. The computed trajectory therefore departs from the periodic orbit after a limited "
              "number of revolutions with every integrator, and the conservation of the energy does not prevent this. The errors of the first steps are amplified most, so that a method of high order with small steps is the most suitable.")
    best = min((k for k in runs if not runs[k].failed and len(errors[k])), key=lambda k: errors[k][-1])
    if errors[best][-1] > 0.05:
        T.par(f"After {n:,} revolutions none of the computed positions is accurate: the smallest error is {errors[best][-1]:.1g} units of length. Fewer revolutions or more evaluations are required. In general, the following applies:")
    else:
        T.par(f"With {cost:,} evaluations per revolution, the smallest position error after {n:,} revolutions is {errors[best][-1]:.1e}, obtained with <b>{S.METHODS[best].name}</b>" + (
        ", for which the tolerance determined the number of evaluations" if best == "dop853" else "") + ". In general, the following applies:")
    T.out.append("<ul style='margin-top:0;'><li>For a single trajectory over hours to years, a method of high order with an adaptive step, such as DOP853, is suitable, because the step has to be reduced near a planet. The other "
                 "pages use DOP853 for the integration of orbits.</li><li>For a very large number of revolutions without close approaches to the bodies, a symplectic method with a fixed step is suitable.</li>"
                 "<li>It is difficult to vary the step of a symplectic method without losing the symplectic property (Rein and Spiegel, p. 1424), on which the advantage in the energy error is based.</li></ul>")
    T.par("The view <b>Computational cost</b> shows the position error as a function of the number of evaluations. The magnitude of the slope increases with the order of the method. For large numbers of evaluations the curves "
          "end at the level of the rounding errors.")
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
