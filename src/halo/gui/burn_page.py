"""Page: an introductory trajectory optimisation: time and direction of an impulsive manoeuvre that raises an orbit with minimum delta-v."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import burn_search as B
from .common import Page, SideOrStack, _button, _group, _spin
from .frames_text import Text, number
from .theme import current_theme
from .views import Table, heatmap, pen, plot2d

R_EARTH = 6378.137
FIRST, AFTER, BURN, PATH, SWARM = (110, 160, 235), (90, 215, 140), (255, 110, 90), (255, 205, 70), (225, 130, 240)
SOURCE = "GODOT tutorials, “Burn epoch and delta-v trade”, European Space Agency (ESOC), godot.io.esa.int"


class BurnSearchPage(Page):
    FLOATING = False
    title = "Optimising a manoeuvre"
    summary = "The time and the direction of an impulsive manoeuvre that raises an orbit with minimum Δv: an initial guess is chosen and improved iteratively by an optimiser."

    def __init__(self, win):
        super().__init__(win, controls_width=(290, 340))
        self.steps, self.k, self._map = [], 0, None
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Fixed (ESA's case)", False)
        self.mode.addItem("Free in the plane", True)
        self.mode.setToolTip("Fixed: along the x axis of the inertial frame, in the positive or negative direction, so that the time is the only unknown. Free: the time and the angle from the velocity are the unknowns")
        self.a, self.e = _spin(7000, 6700, 60000, 100, 0, "km"), _spin(0.02, 0.0, 0.8, 0.01, 3)
        self.target = _spin(7200, 6710, 80000, 50, 0, "km")
        self.target.setToolTip("Semi-major axis after the manoeuvre")
        self.form.addWidget(_group("Task", [("Semi-major axis", self.a), ("Eccentricity", self.e), ("Raise it to", self.target), ("Direction", self.mode)]))
        self.t0 = _spin(0.45, 0.0, 1.0, 0.01, 3, "periods")
        self.al0 = _spin(35.0, -90.0, 90.0, 5.0, 1, "°")
        self.al0.setToolTip("Angle between the manoeuvre and the velocity, positive away from the Earth")
        self.form.addWidget(_group("Initial guess", [("Manoeuvre after", self.t0), ("Angle", self.al0)]))
        self.method = QtWidgets.QComboBox()
        for k, name in B.METHODS.items():
            self.method.addItem(name, k)
        self.b_run = _button("Optimise", True)
        self.b_step = _button("One step")
        self.b_back = _button("Back to the initial guess")
        self.form.addWidget(_group("Method", [self.method, self.b_run, self.b_step, self.b_back]))
        self.finish()

        self.orbit = plot2d("Drag the spacecraft along its orbit", "in the orbital plane [thousand km]", "[thousand km]", equal=True)
        self.costs = plot2d("Click to choose an initial guess", "time of the manoeuvre [periods]", "Δv [m/s]")
        both = SideOrStack(self.orbit, self.costs, [560, 560])
        self.tabs.addTab(both, "Search")
        self.tabs.tabBar().hide()
        self.ship = pg.TargetItem(pos=(0, 0), size=15, symbol="o", movable=True, pen=pg.mkPen(255, 255, 255, width=1.5), brush=pg.mkBrush(*PATH), hoverBrush=pg.mkBrush(255, 235, 160))
        self.ship.sigPositionChanged.connect(self._dragged)
        self.table = Table(["Step", "Time [periods]", "Time [min]", "Angle [°]", "Δv [m/s]", "Gradient norm"])
        self.table.setToolTip("Select a row to see this step")
        self.add_bottom("Iterations of the search", self.table, 170)
        self.text = self.live_text(lesson=True)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(380)
        self.timer.timeout.connect(self._tick)
        self.b_run.clicked.connect(self.optimise)
        self.b_step.clicked.connect(self.one_step)
        self.b_back.clicked.connect(self.restart)
        for w in (self.a, self.e, self.target):
            w.valueChanged.connect(self._task)
        self.mode.currentIndexChanged.connect(self._task)
        for w in (self.t0, self.al0):
            w.valueChanged.connect(self.restart)
        self.method.currentIndexChanged.connect(self.restart)
        self.table.itemSelectionChanged.connect(self._row)
        self.costs.scene().sigMouseClicked.connect(self._clicked)

    # ---- the task
    def problem(self):
        return B.Problem(a=self.a.value(), e=self.e.value(), a_target=self.target.value(), free=self.mode.currentData())

    def problems(self):
        out = []
        if self.target.value() <= self.a.value():
            out.append("The semi-major axis after the manoeuvre must be larger than the initial one")
        if self.a.value() * (1 - self.e.value()) < R_EARTH + 100:
            out.append(f"The periapsis altitude of the initial orbit is {self.a.value() * (1 - self.e.value()) - R_EARTH:,.0f} km")
        return out

    def showEvent(self, e):
        super().showEvent(e)
        if not self.steps:
            self._task()

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

    def theme_changed(self):
        if self.steps:
            self._task()

    def run_primary(self):
        self.optimise()

    def _task(self, *_):
        self.al0.setEnabled(bool(self.mode.currentData()))
        self.timer.stop()
        if self.problems():
            return
        self.p = p = self.problem()
        self.best = p.best()
        t = np.linspace(0, 1, 401)
        if p.free:
            al = np.linspace(-1, 1, 181)
            self._map = t[::4], al, p.cost(np.stack(np.meshgrid(t[::4], al, indexing="ij"), -1)) * 1e3
        else:
            self._map = t, p.delta_v(t) * 1e3
        self.restart()

    def restart(self, *_):
        """The search from the initial guess, at its first step."""
        self.timer.stop()
        if not hasattr(self, "p") or self.problems():
            return
        self.steps = self.p.search(self.method.currentData(), (self.t0.value(), self.al0.value() / 90.0), steps=60)
        self.k = 0
        self.b_run.setText("Optimise")
        self.draw()

    # ---- moving through the steps
    def optimise(self):
        if not self.steps:
            self._task()
        if self.timer.isActive():
            self.timer.stop()
            self.b_run.setText("Go on")
            return
        if self.k >= len(self.steps) - 1:
            self.k = 0
        self.b_run.setText("Pause")
        self.timer.start()

    def _tick(self):
        if self.k < len(self.steps) - 1:
            self.k += 1
            self.draw()
        if self.k >= len(self.steps) - 1:
            self.timer.stop()
            self.b_run.setText("Optimise")

    def one_step(self):
        self.timer.stop()
        self.b_run.setText("Go on")
        self._tick()

    def _row(self):
        i = self.table.currentRow()
        if self.table.selectedItems() and 0 <= i < len(self.steps) and i != self.k and not self.timer.isActive():
            self.k = i
            self.draw()

    def _guess(self, tau, alpha=None):
        for w, v in ((self.t0, tau), (self.al0, alpha)):
            if v is not None:
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
        self.restart()

    def _clicked(self, e):
        if e.button() != QtCore.Qt.LeftButton or not self.costs.sceneBoundingRect().contains(e.scenePos()):
            return
        q = self.costs.getPlotItem().getViewBox().mapSceneToView(e.scenePos())
        if 0 <= q.x() <= 1:
            self._guess(q.x(), float(np.clip(q.y(), -90, 90)) if self.p.free else None)

    def _dragged(self, *_):
        if getattr(self, "_placing", False) or not self.steps:
            return
        p, q = self.p, self.ship.pos() * 1e3
        E = np.arctan2(q.y() / np.sqrt(1 - p.e**2), q.x() + p.a * p.e)
        M0 = p.anomaly(0.0) - p.e * np.sin(p.anomaly(0.0))
        self._guess(float(((E - p.e * np.sin(E) - M0) / (2 * np.pi)) % 1.0))

    # ---- drawing
    def draw(self):
        s = self.steps[self.k]
        self._draw_orbit(s)
        self._draw_cost(s)
        rows = []
        for i, q in enumerate(self.steps[: self.k + 1]):
            x = q["x"]
            rows.append([str(i), f"{x[0]:.4f}", f"{x[0] * self.p.period / 60:.2f}", f"{90 * x[1]:.2f}" if self.p.free else "–", f"{1e3 * q['cost']:.3f}",
                         "–" if np.isnan(q["slope"]) else f"{q['slope']:.1e}"])
        self.table.blockSignals(True)
        self.table.fill(rows)
        self.table.selectRow(self.k)
        self.table.scrollToBottom()
        self.table.blockSignals(False)
        c, best = 1e3 * s["cost"], 1e3 * self.best["cost"]
        if self.k < len(self.steps) - 1:
            self.note(f"Step {self.k}: {c:.2f} m/s")
        elif c > best * 1.0005:
            self.note(f"The search ends at {c:.2f} m/s, a local minimum. The smallest value found on the domain is {best:.2f} m/s")
        else:
            self.note(f"The search ends at {c:.2f} m/s, the smallest value found on the domain")
        p, steps, k, b = self.p, self.steps, self.k, self.best
        self.text.set_math(lambda: text_html(p, steps, k, b, self.method.currentData(), current_theme()))

    def _plane(self, r):
        P, Q = self.p.axes()
        return np.column_stack([r @ P, r @ Q]) / 1e3

    def _draw_orbit(self, s):
        q, p = self.orbit, self.p
        q.clear()
        q.addLegend(offset=(10, 10))
        a = np.linspace(0, 2 * np.pi, 200)
        q.plot(R_EARTH / 1e3 * np.cos(a), R_EARTH / 1e3 * np.sin(a), pen=pen((80, 130, 190), 1.0), fillLevel=0, brush=pg.mkBrush(45, 90, 150, 90))
        first = self._plane(p.state(np.linspace(0, 1, 400))[0])
        q.plot(first[:, 0], first[:, 1], pen=pen(FIRST, 1.8), name="Initial orbit")
        tau, alpha = s["x"][0], s["x"][1] * np.pi / 2 if p.free else 0.0
        r, v, dv = p.after(tau, alpha)
        new = self._plane(ellipse(r, v, p.mu))
        q.plot(new[:, 0], new[:, 1], pen=pen(AFTER, 1.8), name=f"After the manoeuvre, a = {p.a_target:,.0f} km")
        at = self._plane(r[None])[0]
        d = self._plane(dv[None])[0]
        size = np.hypot(*d) + 1e-12
        length = p.a / 1e3 * 0.34 * min(2.0, np.linalg.norm(dv) / self.best["cost"]) * size / (np.linalg.norm(dv) / 1e3 + 1e-12)
        tip = at + d / size * length
        q.plot([at[0], tip[0]], [at[1], tip[1]], pen=pen(BURN, 3.0), name=f"Manoeuvre, {1e3 * s['cost']:.1f} m/s")
        head = pg.ArrowItem(angle=180 - np.degrees(np.arctan2(d[1], d[0])), headLen=15, pen=None, brush=pg.mkBrush(*BURN))
        head.setPos(*tip)
        q.addItem(head)
        self._placing = True
        q.addItem(self.ship)
        self.ship.setPos(*at)
        self._placing = False
        lim = 1.3 * max(np.abs(first).max(), min(np.abs(new).max(), 2 * np.abs(first).max()))
        q.setXRange(-lim, lim, padding=0)
        q.setYRange(-lim, lim, padding=0)

    def _draw_cost(self, s):
        q, p, done = self.costs, self.p, self.steps[: self.k + 1]
        X = np.array([d["x"] for d in done])
        F = np.array([d["cost"] for d in done]) * 1e3
        if p.free:
            t, al, Z = self._map
            lo = float(Z.min())
            heatmap(q, Z, t, 90 * al, cmap="viridis", label="Δv [m/s]", levels=(lo, 2.5 * lo))
            import contourpy
            gen = contourpy.contour_generator(t, 90 * al, Z.T)
            for level in lo * np.array([1.003, 1.01, 1.02, 1.04, 1.08, 1.16, 1.32, 1.64, 2.3]):
                for line in gen.lines(level):
                    q.plot(line[:, 0], line[:, 1], pen=pen((235, 240, 248, 120), 0.8))
            q.setLabel("left", "angle of the manoeuvre from the velocity [°]")
            x, y = X[:, 0], 90 * X[:, 1]
            q.setYRange(-90, 90, padding=0)
        else:
            if getattr(q, "_bar", None) is not None:
                q.getPlotItem().layout.removeItem(q._bar)
                q._bar.setParentItem(None)
                q._bar = None
            q.clear()
            t, dv = self._map
            q.plot(t, np.abs(dv), pen=pen(FIRST, 2.2), name="Required Δv")
            q.setLabel("left", "Δv [m/s]")
            x, y = X[:, 0], F
            q.setYRange(0, min(1.05 * np.abs(dv).max(), 6 * np.abs(dv).min()), padding=0)
        q.addLegend(offset=(10, 10))
        q.setXRange(0, 1, padding=0.01)
        if done[-1]["members"] is not None:
            m = done[-1]["members"]
            q.plot(m[:, 0], 90 * m[:, 1] if p.free else 1e3 * p.cost(m), pen=None, symbol="o", symbolSize=7, symbolPen=pen((20, 24, 32), 0.6), symbolBrush=pg.mkBrush(*SWARM), name="Population")
            q.plot(x[-1:], y[-1:], pen=None, symbol="star", symbolSize=17, symbolPen=pen((20, 24, 32), 0.8), symbolBrush=pg.mkBrush(*PATH), name="Best member")
            return
        gap = np.r_[np.abs(np.diff(x)) < 0.5, True]                # a step over the end of the period is not a line across the picture
        q.plot(x, y, pen=pen(PATH, 2.0), connect=gap.astype(np.int32), symbol="o", symbolSize=6, symbolPen=None, symbolBrush=pg.mkBrush(*PATH), name="Iterations")
        q.plot(x[-1:], y[-1:], pen=None, symbol="o", symbolSize=13, symbolPen=pen((20, 24, 32), 1.0), symbolBrush=pg.mkBrush(*PATH))


def ellipse(r, v, mu, n=400):
    """Points of the Kepler orbit through a state."""
    h = np.cross(r, v)
    ev = np.cross(v, h) / mu - r / np.linalg.norm(r)
    e = np.linalg.norm(ev)
    P = ev / e if e > 1e-9 else r / np.linalg.norm(r)
    Q = np.cross(h / np.linalg.norm(h), P)
    f = np.linspace(0, 2 * np.pi, n)
    rho = (h @ h / mu) / (1 + e * np.cos(f))
    return rho[:, None] * (np.cos(f)[:, None] * P + np.sin(f)[:, None] * Q)


def text_html(p, steps, k, best, method, theme):
    T = Text(theme)
    s = steps[k]
    x = s["x"]
    tau, alpha = float(x[0]), float(x[1]) * np.pi / 2 if p.free else 0.0
    r, v = p.state(tau)
    u = p.direction(r, v, alpha)
    R, V, vu = float(np.linalg.norm(r)), float(np.linalg.norm(v)), float(v @ u)
    v2 = float(np.sqrt(p.mu * (2 / R - 1 / p.a_target)))
    dv = float(p.delta_v(tau, alpha))
    T.title("Impulsive manoeuvre with minimum $\\Delta v$")
    T.head("Statement of the problem", False)
    T.par(f"Consider a spacecraft on a Keplerian orbit about the Earth with the semi-major axis $a_1={number(p.a, 0)}$ km. A single impulsive manoeuvre changes the semi-major axis to $a_2={number(p.a_target, 0)}$ km. The unknown of the "
          "problem is " + ("the <b>time</b> of the manoeuvre and its <b>angle</b> from the velocity in the orbital plane." if p.free else "the <b>time</b> of the manoeuvre; its direction is parallel or antiparallel to the $x$ axis of the inertial frame.")
          + " The cost function is the magnitude of the manoeuvre, $|\\Delta v|$.")
    T.head("Required manoeuvre at a given time", False)
    T.par(f"At iteration {k} the manoeuvre is applied after {tau:.4f} periods, at the distance $r={number(R, 3)}$ km and with the speed $v_1={number(V, 6)}$ km/s. The semi-major axis is a function of the distance and the speed only "
          "(Curtis, eq. 2.81), so that the speed after the manoeuvre is")
    T.eq(rf"v_2=\sqrt{{GM\left(\frac{{2}}{{r}}-\frac{{1}}{{a_2}}\right)}}=\sqrt{{398600.4418\left(\frac{{2}}{{{number(R, 3)}}}-\frac{{1}}{{{number(p.a_target, 0)}}}\right)}}={number(v2, 6)}\ \mathrm{{km/s}}")
    T.par("The component $\\Delta v$ along the unit vector $\\mathbf{u}$ follows from the condition that the velocity after the manoeuvre has this magnitude:")
    T.eq(r"|\mathbf{v}_1+\Delta v\,\mathbf{u}|^2=v_2^2\quad\Rightarrow\quad\Delta v^2+2\,(\mathbf{v}_1\cdot\mathbf{u})\,\Delta v-(v_2^2-v_1^2)=0")
    T.eq(rf"\mathbf{{v}}_1\cdot\mathbf{{u}}={number(vu, 6)}\,,\qquad v_2^2-v_1^2={number(v2 * v2 - V * V, 6)}")
    T.par("This quadratic equation has two roots. The root of smaller magnitude is")
    T.eq(rf"\Delta v=-\mathbf{{v}}_1\cdot\mathbf{{u}}{'+' if vu >= 0 else '-'}\sqrt{{(\mathbf{{v}}_1\cdot\mathbf{{u}})^2+v_2^2-v_1^2}}={number(dv, 6)}\ \mathrm{{km/s}}")
    if dv < 0:
        T.par("The negative sign indicates that the manoeuvre is directed opposite to $\\mathbf{u}$.")
    T.par("The cost is therefore a function of the time" + (" and the angle" if p.free else "") + " only. The plot displays this function over its whole domain.")
    T.head({"descent": "Steepest descent", "newton": "Newton's method", "population": "Differential evolution"}[method], False)
    names = r"(\tau,\ \beta)" if p.free else r"(\tau)"
    if method == "population":
        T.par("Differential evolution does not use derivatives of the cost function (Storn and Price). An initial population is distributed over the whole domain. In every generation, each member $\\mathbf{x}_i$ is compared with a combination of "
              "three other members,")
        T.eq(r"\mathbf{y}=\mathbf{x}_a+0.6\,(\mathbf{x}_b-\mathbf{x}_c)")
        T.par("and is replaced if the cost of the combination is smaller. Each component of the old member is retained with a probability of 0.1. As the population contracts, the differences and hence the steps decrease. The method requires "
              f"more evaluations of the cost function, here {len(s['members'])} in every generation, but its initial population samples the whole domain and is not restricted to the neighbourhood of one local minimum.")
    else:
        f, g, H = p.slope(x)
        T.par("Let $J" + names + "$ be the cost function, " + ("where $\\tau$ is the time in periods and $\\beta$ the angle in units of $90^\\circ$." if p.free else "where $\\tau$ is the time in periods.") + " The gradient is approximated by central "
              "differences with the step $h$:")
        T.eq(rf"\frac{{\partial J}}{{\partial\tau}}\approx\frac{{J(\tau+h)-J(\tau-h)}}{{2h}}={number(g[0], 6)}" + (rf"\,,\qquad\frac{{\partial J}}{{\partial\beta}}\approx{number(g[1], 6)}" if p.free else ""))
        if method == "descent":
            T.par("The search direction is the negative normalised gradient, along which the cost function decreases most rapidly. The step length $s$ is halved until the decrease of the cost is sufficient, and doubled after a successful step:")
            T.eq(r"\mathbf{x}_{k+1}=\mathbf{x}_k-s\,\frac{\nabla J}{|\nabla J|}")
        else:
            h = rf"\begin{{bmatrix}}{number(H[0, 0], 4)}&{number(H[0, 1], 4)}\\{number(H[1, 0], 4)}&{number(H[1, 1], 4)}\end{{bmatrix}}" if p.free else number(H[0, 0], 5)
            T.par("Newton's method uses the second derivatives in addition. The cost function is approximated by its second-order Taylor polynomial at the current point, and the next iterate is the stationary point of this polynomial (Betts, eqs. 11, 12 and 16):")
            T.eq(rf"\mathbf{{x}}_{{k+1}}=\mathbf{{x}}_k-\left(\nabla^2J\right)^{{-1}}\nabla J\,,\qquad\nabla^2J={h}")
            if np.any(np.linalg.eigvalsh(H) <= 0):
                T.par("At this point the Hessian matrix is not positive definite, and the polynomial has no strict minimum. A step of steepest descent is applied instead.")
            else:
                T.par("Near a minimum with a positive definite Hessian matrix the convergence is quadratic: the number of correct digits approximately doubles in every iteration (Betts, p. 194).")
        if k + 1 < len(steps):
            n = steps[k + 1]
            T.eq(rf"\tau:\ {number(tau, 5)}\rightarrow{number(n['x'][0], 5)}\,,\qquad J:\ {number(1e3 * s['cost'], 3)}\rightarrow{number(1e3 * n['cost'], 3)}\ \mathrm{{m/s}}")
        else:
            T.par("The norm of the gradient is below the tolerance, and the iteration has converged." if s["slope"] < 1e-6 else f"The iteration is terminated after {k} steps. The norm of the gradient is {s['slope']:.1e} and exceeds the tolerance.")
    T.head("Comparison with the global minimum", False)
    if p.free and p.e == 0:
        T.par("On a circular orbit the distance and the speed are constant, and the cost does not depend on the time. It depends on the angle only and is minimal for a manoeuvre parallel to the velocity.")
    elif p.free:
        rp = p.a * (1 - p.e)
        v1p, v2p = (float(np.sqrt(p.mu * (2 / rp - 1 / q))) for q in (p.a, p.a_target))
        T.par("If the direction is free, the solution can be verified analytically. The change of the specific energy is prescribed by $a_1$ and $a_2$. For a manoeuvre at the angle $\\varphi$ from the velocity it is (Curtis, eq. 6.11)")
        T.eq(r"\Delta\varepsilon=v\,\Delta v\cos\varphi+\frac{\Delta v^2}{2}")
        T.par("For a prescribed $\\Delta\\varepsilon>0$ the required $\\Delta v$ is minimal for a manoeuvre <b>parallel to the velocity</b>, $\\varphi=0$, and at the point of largest speed, which is the <b>periapsis</b>. With the periapsis "
              "radius $r_p$ the minimum is")
        T.eq(rf"\Delta v_{{\min}}=\sqrt{{GM\left(\frac{{2}}{{r_p}}-\frac{{1}}{{a_2}}\right)}}-\sqrt{{GM\left(\frac{{2}}{{r_p}}-\frac{{1}}{{a_1}}\right)}}={number(v2p, 6)}-{number(v1p, 6)}={number(1e3 * (v2p - v1p), 3)}\ \mathrm{{m/s}}")
        T.par(f"The numerical optimisation from the best point of a grid yields {number(1e3 * best['cost'], 3)} m/s.")
    else:
        t = np.linspace(0, 1, 2001)
        c = p.cost(t[:, None])
        low = [i for i in range(len(t) - 1) if c[i] <= c[i - 1] and c[i] < c[i + 1]]
        T.par("The direction of the velocity rotates by $360^\\circ$ in every revolution. The angle between the velocity and the fixed axis is therefore small twice per revolution, once for the positive and once for the negative direction of the axis. The "
              "cost function has the following local minima on a grid of 2,001 points:")
        T.lines([rf"\tau={number(t[i], 3)}:\quad&{number(1e3 * c[i], 2)}\ \mathrm{{m/s}}" for i in low])
        T.par("Steepest descent and Newton's method use local information and usually converge to the local minimum in whose neighbourhood they are started. On an orbit of large eccentricity a long step can lead to the neighbourhood of another "
              "minimum. An initial guess on the opposite side of the orbit, or differential evolution, can be used to find the other minimum.")
        if abs(p.a - 7000) < 1e-9 and abs(p.e - 0.02) < 1e-9 and abs(p.a_target - 7200) < 1e-9:
            T.par(f"The GODOT tutorial of ESA evaluates nine times from 0.1 to 0.9 periods and finds the smallest $\\Delta v$ at 0.2 periods. The value computed here for this time, {1e3 * p.cost([0.2]):.2f} m/s, agrees with the tutorial. Between the points of that "
                  f"grid the cost decreases further, to {number(1e3 * best['cost'], 2)} m/s at {best['x'][0]:.4f} periods.")
    T.par(f"<i>Sources: {SOURCE}, for the example. Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), eqs. (2.81) and (6.11). Betts, Journal of Guidance, Control, and Dynamics 21 (1998) 193, section II, for Newton's method. "
          "Storn and Price, J. Global Optimization 11 (1997) 341, for differential evolution.</i>")
    return T.html()
