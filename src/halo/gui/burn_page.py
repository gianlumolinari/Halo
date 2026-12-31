"""Page: a trajectory optimisation to follow by hand: when to burn, and in which direction, to raise an orbit with the least fuel."""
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
    summary = "When and in which direction to burn so that raising an orbit costs least: choose a first guess and watch an optimiser improve it."

    def __init__(self, win):
        super().__init__(win, controls_width=(290, 340))
        self.steps, self.k, self._map = [], 0, None
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Fixed (ESA's case)", False)
        self.mode.addItem("Free in the plane", True)
        self.mode.setToolTip("Fixed: along the x axis of the inertial frame, forwards or backwards, so only the time is searched. Free: the time and the angle from the velocity are searched")
        self.a, self.e = _spin(7000, 6700, 60000, 100, 0, "km"), _spin(0.02, 0.0, 0.8, 0.01, 3)
        self.target = _spin(7200, 6710, 80000, 50, 0, "km")
        self.target.setToolTip("Semi-major axis after the burn")
        self.form.addWidget(_group("Task", [("Semi-major axis", self.a), ("Eccentricity", self.e), ("Raise it to", self.target), ("Direction", self.mode)]))
        self.t0 = _spin(0.45, 0.0, 1.0, 0.01, 3, "periods")
        self.al0 = _spin(35.0, -90.0, 90.0, 5.0, 1, "°")
        self.al0.setToolTip("Angle between the burn and the velocity, positive away from the Earth")
        self.form.addWidget(_group("First guess", [("Burn after", self.t0), ("Angle", self.al0)]))
        self.method = QtWidgets.QComboBox()
        for k, name in B.METHODS.items():
            self.method.addItem(name, k)
        self.b_run = _button("Optimise", True)
        self.b_step = _button("One step")
        self.b_back = _button("Back to the first guess")
        self.form.addWidget(_group("Method", [self.method, self.b_run, self.b_step, self.b_back]))
        self.finish()

        self.orbit = plot2d("Drag the spacecraft along its orbit", "in the orbit plane [thousand km]", "[thousand km]", equal=True)
        self.costs = plot2d("Click to choose a first guess", "time of the burn [periods]", "Δv [m/s]")
        both = SideOrStack(self.orbit, self.costs, [560, 560])
        self.tabs.addTab(both, "Search")
        self.tabs.tabBar().hide()
        self.ship = pg.TargetItem(pos=(0, 0), size=15, symbol="o", movable=True, pen=pg.mkPen(255, 255, 255, width=1.5), brush=pg.mkBrush(*PATH), hoverBrush=pg.mkBrush(255, 235, 160))
        self.ship.sigPositionChanged.connect(self._dragged)
        self.table = Table(["Step", "Burn after [periods]", "Burn after [min]", "Angle [°]", "Δv [m/s]", "Slope of the cost"])
        self.table.setToolTip("Select a row to see this step")
        self.add_bottom("Steps of the search", self.table, 170)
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
            out.append("The orbit after the burn must be larger than the first one")
        if self.a.value() * (1 - self.e.value()) < R_EARTH + 100:
            out.append(f"The first orbit comes down to {self.a.value() * (1 - self.e.value()) - R_EARTH:,.0f} km altitude")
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
        """The search from the first guess, at its first step."""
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
            self.note(f"The search ends at {c:.2f} m/s. This is a valley, but not the deepest: {best:.2f} m/s is possible")
        else:
            self.note(f"The search ends at {c:.2f} m/s, the least possible")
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
        q.plot(first[:, 0], first[:, 1], pen=pen(FIRST, 1.8), name="First orbit")
        tau, alpha = s["x"][0], s["x"][1] * np.pi / 2 if p.free else 0.0
        r, v, dv = p.after(tau, alpha)
        new = self._plane(ellipse(r, v, p.mu))
        q.plot(new[:, 0], new[:, 1], pen=pen(AFTER, 1.8), name=f"After the burn, a = {p.a_target:,.0f} km")
        at = self._plane(r[None])[0]
        d = self._plane(dv[None])[0]
        size = np.hypot(*d) + 1e-12
        length = p.a / 1e3 * 0.34 * min(2.0, np.linalg.norm(dv) / self.best["cost"]) * size / (np.linalg.norm(dv) / 1e3 + 1e-12)
        tip = at + d / size * length
        q.plot([at[0], tip[0]], [at[1], tip[1]], pen=pen(BURN, 3.0), name=f"Burn, {1e3 * s['cost']:.1f} m/s")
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
            q.setLabel("left", "angle of the burn from the velocity [°]")
            x, y = X[:, 0], 90 * X[:, 1]
            q.setYRange(-90, 90, padding=0)
        else:
            if getattr(q, "_bar", None) is not None:
                q.getPlotItem().layout.removeItem(q._bar)
                q._bar.setParentItem(None)
                q._bar = None
            q.clear()
            t, dv = self._map
            q.plot(t, np.abs(dv), pen=pen(FIRST, 2.2), name="Δv needed")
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
        q.plot(x, y, pen=pen(PATH, 2.0), connect=gap.astype(np.int32), symbol="o", symbolSize=6, symbolPen=None, symbolBrush=pg.mkBrush(*PATH), name="Steps")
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
    T.title("The cheapest burn")
    T.head("The task", False)
    T.par(f"One burn takes the spacecraft from an orbit with semi-major axis {p.a:,.0f} km to one with {p.a_target:,.0f} km. What can be chosen is the <b>time</b> of the burn"
          + (" and its <b>angle</b> from the velocity" if p.free else "; its direction is fixed in space, forwards or backwards along the $x$ axis") + ". The cost is the size of the burn, $\\Delta v$.")
    T.head("How much, for a given time", False)
    T.par(f"At step {k} the burn comes after {tau:.4f} periods. There, $r={number(R, 3)}$ km and $v_1={number(V, 6)}$ km/s. The semi-major axis depends only on distance and speed, so the speed after the burn is known:")
    T.eq(rf"v_2=\sqrt{{GM\left(\frac{{2}}{{r}}-\frac{{1}}{{a_2}}\right)}}=\sqrt{{398600.4418\left(\frac{{2}}{{{number(R, 3)}}}-\frac{{1}}{{{number(p.a_target, 0)}}}\right)}}={number(v2, 6)}\ \mathrm{{km/s}}")
    T.par("The burn $\\Delta v$ along the unit vector $\\mathbf{u}$ must give this speed:")
    T.eq(r"|\mathbf{v}_1+\Delta v\,\mathbf{u}|^2=v_2^2\quad\Rightarrow\quad\Delta v^2+2\,(\mathbf{v}_1\cdot\mathbf{u})\,\Delta v-(v_2^2-v_1^2)=0")
    T.eq(rf"\mathbf{{v}}_1\cdot\mathbf{{u}}={number(vu, 6)}\,,\qquad v_2^2-v_1^2={number(v2 * v2 - V * V, 6)}")
    T.par("The equation has two roots, and the smaller one is taken:")
    T.eq(rf"\Delta v=-\mathbf{{v}}_1\cdot\mathbf{{u}}{'+' if vu >= 0 else '-'}\sqrt{{(\mathbf{{v}}_1\cdot\mathbf{{u}})^2+v_2^2-v_1^2}}={number(dv, 6)}\ \mathrm{{km/s}}")
    if dv < 0:
        T.par("The minus sign means that the burn points against $\\mathbf{u}$.")
    T.par("The time" + (" and the angle are" if p.free else " is") + " all that is left to search. The picture of the cost shows every choice.")
    T.head({"descent": "Steepest descent", "newton": "Newton's method", "population": "Differential evolution"}[method], False)
    names = r"(\tau,\ \beta)" if p.free else r"(\tau)"
    if method == "population":
        T.par("No slope is used. A population of trial burns covers the whole picture. In each round every member $\\mathbf{x}_i$ is compared with a mixture of three others,")
        T.eq(r"\mathbf{y}=\mathbf{x}_a+0.6\,(\mathbf{x}_b-\mathbf{x}_c)")
        T.par("and replaced if the mixture costs less. Each component of the old member is kept with a probability of 0.1. The differences shrink as the population gathers, so the steps become finer by themselves. It needs many more evaluations, "
              f"here {len(s['members'])} in each round, but it looks into every valley.")
    else:
        f, g, H = p.slope(x)
        T.par("Let $J" + names + "$ be the cost, " + ("with $\\tau$ the time in periods and $\\beta$ the angle in quarter turns." if p.free else "with $\\tau$ the time in periods.") + " Its slope comes from two nearby burns:")
        T.eq(rf"\frac{{\partial J}}{{\partial\tau}}\approx\frac{{J(\tau+h)-J(\tau-h)}}{{2h}}={number(g[0], 6)}" + (rf"\,,\qquad\frac{{\partial J}}{{\partial\beta}}\approx{number(g[1], 6)}" if p.free else ""))
        if method == "descent":
            T.par("The method goes downhill, against the slope. The step $s$ is halved until the cost falls enough, and doubled after a success:")
            T.eq(r"\mathbf{x}_{k+1}=\mathbf{x}_k-s\,\frac{\nabla J}{|\nabla J|}")
        else:
            h = rf"\begin{{bmatrix}}{number(H[0, 0], 4)}&{number(H[0, 1], 4)}\\{number(H[1, 0], 4)}&{number(H[1, 1], 4)}\end{{bmatrix}}" if p.free else number(H[0, 0], 5)
            T.par("The method also uses the curvature. It replaces the cost by the parabola that fits at this point and goes to the bottom of it:")
            T.eq(rf"\mathbf{{x}}_{{k+1}}=\mathbf{{x}}_k-\left(\nabla^2J\right)^{{-1}}\nabla J\,,\qquad\nabla^2J={h}")
            if np.any(np.linalg.eigvalsh(H) <= 0):
                T.par("Here the curvature is not positive, so the parabola has no bottom, and one step of steepest descent is made instead.")
            else:
                T.par("Near the minimum the number of correct digits about doubles in each step.")
        if k + 1 < len(steps):
            n = steps[k + 1]
            T.eq(rf"\tau:\ {number(tau, 5)}\rightarrow{number(n['x'][0], 5)}\,,\qquad J:\ {number(1e3 * s['cost'], 3)}\rightarrow{number(1e3 * n['cost'], 3)}\ \mathrm{{m/s}}")
        else:
            T.par("The slope is zero to the accuracy asked for, and the search ends." if s["slope"] < 1e-6 else f"The search stops here, after {k} steps. The slope is {s['slope']:.1e}, not yet zero to the accuracy asked for.")
    T.head("Is it the best?", False)
    if p.free and p.e == 0:
        T.par("On a circle every time costs the same: the speed and the distance do not change. Only the angle matters, and the burn is best along the velocity.")
    elif p.free:
        rp = p.a * (1 - p.e)
        v1p, v2p = (float(np.sqrt(p.mu * (2 / rp - 1 / q))) for q in (p.a, p.a_target))
        T.par("With the direction free there is one valley. Its bottom can be checked by hand: the burn is best <b>along the velocity</b>, because then no part of it is lost in turning the path, and at the "
              "<b>closest point</b>, because the same $\\Delta v$ adds more energy where the speed is higher:")
        T.eq(r"\mathrm{d}\left(\frac{v^2}{2}\right)=v\,\mathrm{d}v")
        T.eq(rf"\Delta v_{{\min}}=\sqrt{{GM\left(\frac{{2}}{{r_p}}-\frac{{1}}{{a_2}}\right)}}-\sqrt{{GM\left(\frac{{2}}{{r_p}}-\frac{{1}}{{a_1}}\right)}}={number(v2p, 6)}-{number(v1p, 6)}={number(1e3 * (v2p - v1p), 3)}\ \mathrm{{m/s}}")
        T.par(f"The search from the best grid point gives {number(1e3 * best['cost'], 3)} m/s.")
    else:
        t = np.linspace(0, 1, 2001)
        c = p.cost(t[:, None])
        low = [i for i in range(len(t) - 1) if c[i] <= c[i - 1] and c[i] < c[i + 1]]
        T.par("The velocity turns once around in each revolution, so it lies closest to the fixed direction twice: once forwards and once backwards. The cost has a valley at both places:")
        T.lines([rf"\tau={number(t[i], 3)}:\quad&{number(1e3 * c[i], 2)}\ \mathrm{{m/s}}" for i in low])
        T.par("Steepest descent and Newton's method usually end in the valley where they start; they cannot see the other one. On a very eccentric orbit a long step can jump into it. Drag the spacecraft to the other side of its orbit and try again, or use the population.")
        if abs(p.a - 7000) < 1e-9 and abs(p.e - 0.02) < 1e-9 and abs(p.a_target - 7200) < 1e-9:
            T.par(f"ESA's tutorial compares nine times, from 0.1 to 0.9 periods, and finds the least burn at 0.2: {1e3 * p.cost([0.2]):.2f} m/s. Halo gives the same number there. Between the grid points the cost still falls, to "
                  f"{number(1e3 * best['cost'], 2)} m/s at {best['x'][0]:.4f} periods.")
    T.par(f"<i>Source of the example: {SOURCE}</i>")
    return T.html()
