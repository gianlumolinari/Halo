"""Page: Poincaré map of the planar three-body problem, with the resonant orbits and their manifolds on it."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import poincare as P
from .. import workflows as W
from .common import SYSTEMS, Page, SideOrStack, _button, _group, _ispin, _spin
from .frames_text import Text, number
from .theme import current_theme
from .views import Table, pen, plot2d, polylines, zero_velocity_lines

ORDERED, CHAOS = (96, 150, 225), (140, 146, 160)
UNSTABLE, STABLE, CHOSEN = (255, 96, 84), (70, 205, 130), (255, 205, 70)
AXES = {"periapsis": ("longitude of the periapsis [°]", "osculating semi-major axis [LU]"),
        "up": ("x [LU]", "velocity along x [LU/TU]"), "down": ("x [LU]", "velocity along x [LU/TU]")}
SHOWN = 16                                                 # crossings of the trajectory that are drawn


def dots(plot, u, v, color, size=2.2, alpha=230, name=None):
    it = pg.ScatterPlotItem(x=np.asarray(u, float), y=np.asarray(v, float), size=size, pen=None, brush=pg.mkBrush(*color, alpha), symbol="s")
    plot.addItem(it)
    if name:                                              # a larger sign in the legend than on the map
        sign = pg.PlotDataItem([0], [0], pen=None, symbol="s", symbolSize=9, symbolPen=None, symbolBrush=pg.mkBrush(*color))
        plot.getPlotItem().legend.addItem(sign, name)
        it.sign = sign
    return it


class PoincarePage(Page):
    title = "Poincaré map"
    summary = "Intersections of planar orbits of the same Jacobi constant with a surface of section: ordered orbits appear as curves, chaotic orbits as scattered points, and resonant periodic orbits as isolated points."

    HEAD = ("Orbit", "Kind", "Period [days]", "Stability index ν", "Points on the map")

    def __init__(self, win):
        super().__init__(win, controls_width=(290, 340))
        self.map, self.res, self.chosen = None, None, None
        self.system = QtWidgets.QComboBox()
        self.system.addItems(SYSTEMS)
        self.C = _spin(3.15, 2.0, 4.0, 0.01, 5)
        self.C.setToolTip("Common to all orbits of the map. A smaller Jacobi constant corresponds to a higher energy")
        self.gates = QtWidgets.QLabel()
        self.gates.setObjectName("hint")
        self.gates.setWordWrap(True)
        self.section = QtWidgets.QComboBox()
        for k, name in P.SECTIONS.items():
            self.section.addItem(name, k)
        self.section.setToolTip("Surface of section: the periapsis passages with respect to the larger primary, or the crossings of the x axis in one direction")
        self.form.addWidget(_group("Motion", [("System", self.system), ("Jacobi constant", self.C), self.gates, ("Section", self.section)]))
        self.which = QtWidgets.QComboBox()
        for p, q in P.RESONANCES:
            self.which.addItem(f"{p}:{q}", (p, q))
        self.which.addItem("None", None)
        self.which.setCurrentIndex(1)
        self.which.setToolTip("3:1 denotes three revolutions of the spacecraft during one revolution of the smaller primary")
        self.tubes = QtWidgets.QCheckBox("Manifolds of the unstable orbit")
        self.tubes.setChecked(True)
        self.form.addWidget(_group("Resonant orbit", [("Resonance", self.which), self.tubes]))
        self.orbits = _ispin(90, 10, 600, 10)
        self.crossings = _ispin(300, 60, 3000, 50)
        self.map_colour=QtWidgets.QComboBox()
        self.map_colour.addItems(["Orbit type","Time of flight","Orbit number"])
        self.map_colour.currentIndexChanged.connect(lambda *_: self.draw())
        self.b_map = _button("Compute the map", True)
        self.b_zoom = _button("Refine the visible region")
        self.b_zoom.setToolTip("Zoom in on the map first. The initial states of the new orbits are then restricted to the visible region")
        self.form.addWidget(_group("Map", [("Colour by",self.map_colour), ("Orbits", self.orbits), ("Points of each", self.crossings), self.b_map, self.b_zoom]))
        self.finish()

        self.plot = plot2d("", *AXES["periapsis"])
        self.plot.setToolTip("Click to propagate the orbit from this point. The longitude of the periapsis is measured from the direction of the smaller primary")
        self.turning = plot2d("Rotating frame", "x, rotating frame [LU]", "y [LU]", equal=True)
        self.fixed = plot2d("Inertial frame", "X, inertial frame [LU]", "Y [LU]", equal=True)
        paths = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        paths.addWidget(self.turning)
        paths.addWidget(self.fixed)
        both = SideOrStack(self.plot, paths, [640, 380], inner=paths)
        self.tabs.addTab(both, "Map")
        self.tabs.tabBar().hide()
        self.table = Table([*self.HEAD, "Minimum distance to Earth [km]", "Minimum distance to Moon [km]"])
        self.table.setToolTip("Select a row to display this orbit")
        self.add_bottom("Resonant orbits at this Jacobi constant", self.table, 120)
        self.text = self.live_text()

        self.b_map.clicked.connect(lambda: self.compute())
        self.b_zoom.clicked.connect(lambda: self.compute(box=self.visible_box()))
        self.system.currentTextChanged.connect(self._system)
        self.C.valueChanged.connect(lambda *_: (self._gates(), self._later.start()))
        self.section.currentIndexChanged.connect(lambda *_: self.compute())
        self.which.currentIndexChanged.connect(lambda *_: self.find_resonant())
        self.tubes.toggled.connect(lambda *_: self.find_resonant())
        self.table.itemSelectionChanged.connect(self._row)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        self._later = QtCore.QTimer(self)
        self._later.setSingleShot(True)
        self._later.setInterval(500)
        self._later.timeout.connect(self.compute)
        self._gates()

    # ---- inputs
    def model(self):
        return W.cr3bp_model(self.system.currentText())

    def names(self):
        return tuple(n.replace("_BARYCENTER", "").title() for n in self.model().primaries)

    def showEvent(self, e):
        super().showEvent(e)
        if self.map is None and not self._later.isActive():
            self.compute()

    def theme_changed(self):
        self.draw()
        if self.chosen:
            self.draw_path()

    def run_primary(self):
        self.compute()

    def _gate_values(self):
        m = self.model()
        L = m.lagrange_points()
        return tuple(float(m.jacobi(np.r_[np.asarray(L[k], float)[:3], 0, 0, 0])) for k in ("L1", "L2", "L3"))

    def _system(self, *_):
        c1 = self._gate_values()[0]
        self.C.blockSignals(True)
        self.C.setValue(3.15 if self.system.currentText() == "earth-moon" else round(c1 - 0.2 * (c1 - 3.0), 5))
        self.C.blockSignals(False)
        self._gates()
        self.compute()

    def _gates(self):
        c, (c1, c2, c3) = self.C.value(), self._gate_values()
        way = ("Closed at L1, no transit between the primaries" if c >= c1 else "Open at L1, closed at L2" if c >= c2 else
               "Open at L1 and L2" if c >= c3 else "Open at L1, L2 and L3")
        self.gates.setText(f"{way}. L1 opens below {c1:.5f}, L2 below {c2:.5f}.")

    def key(self):
        return self.system.currentText(), round(self.C.value(), 9), self.section.currentData()

    def visible_box(self):
        (u0, u1), (v0, v1) = self.plot.getPlotItem().getViewBox().viewRange()
        if self.section.currentData() == "periapsis":
            u0, u1, v0, v1 = max(u0, -180.0), min(u1, 180.0), max(v0, 0.05), min(v1, 0.98)
        return ((u0, u1), (v0, v1)) if u1 > u0 and v1 > v0 else None

    # ---- jobs
    def compute(self, box=None):
        self._later.stop()
        system, C, section = self.key()
        self.keep_view = box is not None
        self.run("poincare_map_job", self.show_map, guard=self.key, system=system, C=C, section=section, orbits=self.orbits.value(),
                 crossings=self.crossings.value(), box=box)
        if box is None:
            self.find_resonant()

    def show_map(self, r):
        self.map = r
        if self.chosen and self.chosen["key"] != self.key():
            self.chosen = None
        self.draw()
        if not self.keep_view:
            self._frame()
        n, k = int(r["regular"].sum()), len(r["regular"])
        self.note(f"{n} of {k} orbits are ordered")

    def find_resonant(self):
        pq = self.which.currentData()
        if pq is None:
            self.res = None
            self.table.fill([])
            self.draw()
            return
        system, C, section = self.key()
        self.run("resonant_orbits_job", self.show_resonant, guard=lambda: (*self.key(), self.which.currentData(), self.tubes.isChecked()),
                 system=system, C=C, section=section, p=pq[0], q=pq[1], tubes=self.tubes.isChecked())

    def show_resonant(self, r):
        self.res = r
        m, rows = self.model(), []
        for o in r["orbits"]:
            from ..cr3bp import PeriodicOrbit
            a = PeriodicOrbit(m, o["x0"], o["period"]).states(1500).x
            rows.append([f"{r['p']}:{r['q']}", "stable" if abs(o["nu"]) < 1 else "unstable", f"{o['period'] * m.tstar / 86400:.3f}", f"{o['nu']:.4f}", str(len(o["points"])),
                         f"{np.hypot(a[:, 0] + m.mu, a[:, 1]).min() * m.lstar:,.0f}", f"{np.hypot(a[:, 0] - 1 + m.mu, a[:, 1]).min() * m.lstar:,.0f}"])
        big, small = self.names()
        self.table.setHorizontalHeaderLabels([*self.HEAD, f"Minimum distance to {big} [km]", f"Minimum distance to {small} [km]"])
        self.table.blockSignals(True)
        self.table.fill(rows)
        self.table.clearSelection()
        self.table.blockSignals(False)
        self.draw()
        if r["orbits"] and (self.chosen is None or self.chosen.get("resonant")):
            self.fly(r["orbits"][-1]["x0"], r["orbits"][-1]["period"], resonant=(r["p"], r["q"]), nu=r["orbits"][-1]["nu"])
        elif not r["orbits"]:
            self.note(f"No symmetric {r['p']}:{r['q']} orbit at this Jacobi constant")
        self._text()

    # ---- one orbit
    def _clicked(self, e):
        if e.button() != QtCore.Qt.LeftButton or not self.plot.sceneBoundingRect().contains(e.scenePos()):
            return
        q = self.plot.getPlotItem().getViewBox().mapSceneToView(e.scenePos())
        r=self.map
        if r is not None and (r["system"],r["C"],r["section"])==self.key() and len(r["u"]):
            dx,dy=self.plot.getViewBox().viewPixelSize()
            dist=np.hypot((r["u"]-q.x())/dx,(r["v"]-q.y())/dy)
            if np.min(dist)<5:
                j=np.searchsorted(r["start"],np.argmin(dist),side="right")-1
                self.fly(r["seeds"][j])
                return
        self.choose(q.x(), q.y())

    def choose(self, u, v):
        x0 = P.state_at(self.model(), self.section.currentData(), u, v, self.C.value())[0]
        if not np.isfinite(x0[0]):
            self.note("No motion with this Jacobi constant exists at this point")
            return
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.blockSignals(False)
        self.fly(x0)

    def _row(self):
        i = self.table.currentRow()
        if self.res and self.table.selectedItems() and 0 <= i < len(self.res["orbits"]):
            o = self.res["orbits"][i]
            self.fly(o["x0"], o["period"], resonant=(self.res["p"], self.res["q"]), nu=o["nu"])

    def fly(self, x0, period=None, resonant=None, nu=None):
        m, kind = self.model(), self.section.currentData()
        x0 = np.asarray(x0, float)
        n = self.crossings.value()
        U, V, T, end, growth = P.follow(m, kind, x0[None], n, growth=True)
        if period is not None:
            t_end = period
        else:
            t_end = float(T[0][min(SHOWN, len(T[0])) - 1]) if len(T[0]) else 20.0
        from ..propagate import propagate
        s = propagate(m, x0, 0.0, t_end, t_eval=np.linspace(0, t_end, int(min(8000, 400 + 120 * t_end))))
        self.chosen = dict(key=self.key(), at=T[0][T[0] <= t_end * (1 + 1e-6)], x0=x0, period=period, resonant=resonant, nu=nu, u=U[0], v=V[0], end=int(end[0]), growth=float(growth[0]), t=s.t, x=s.x)
        self.draw_marks()
        self.draw_path()
        if resonant is None:
            what = {1: "reaches the surface of a primary", 2: "does not intersect the section again", 3: f"exceeds the distance of {P.FAR:g} LU"}.get(int(end[0]))
            self.note(f"This orbit {what} after {len(U[0])} points" if what else "This orbit is ordered" if growth[0] <= P.ORDERED else "This orbit is chaotic")
        self._text()

    # ---- drawing
    def draw(self):
        p, r = self.plot, self.map
        p.clear()
        p.addLegend(offset=(10, 10))
        p.getPlotItem().legend.clear()
        self._marks = []
        kind = self.section.currentData()
        for side, name in zip(("bottom", "left"), AXES[kind]):
            p.getAxis(side)._unit_orig = None                 # the label for the switch between LU and km
            p.getPlotItem().setLabel(side, name)
        if r is not None and r["section"] == kind:
            order = np.repeat(r["regular"], np.diff(r["start"]))
            u, v = r["u"], r["v"]
            if self.map_colour.currentIndex() and len(u) and "times" in r:
                times=self.map_colour.currentIndex()==1
                values=r["times"]*self.model().tstar/86400 if times else np.repeat(np.arange(len(r["regular"])),np.diff(r["start"]))
                bins=np.rint(15*(values-values.min())/(np.ptp(values) or 1)).astype(int)
                cm=pg.colormap.get("turbo")
                for j in np.unique(bins):
                    color=tuple(int(i) for i in cm.map(float(j)/15)[:3])
                    group=bins==j
                    label=f"{values[group].mean():.2f} d" if times else f"Orbit {values[group].min()}–{values[group].max()}"
                    dots(p,u[group],v[group],color,2.6,225,label if j in (0,5,10,15) else None)
            else:
                dots(p, u[~order], v[~order], CHAOS, 2.0, 170, "chaotic orbits")
                dots(p, u[order], v[order], ORDERED, 2.0, 230, "ordered orbits")
        q = self.res
        if q is not None and (q["system"], q["C"], q["section"]) == self.key():
            for o in q["orbits"]:
                if o["manifold"] is not None:
                    a = o["manifold"]
                    dots(p, *P.mirror(kind, a[:, 0], a[:, 1]), STABLE, 1.8, 200, "stable manifold")
                    dots(p, a[:, 0], a[:, 1], UNSTABLE, 1.8, 200, "unstable manifold")
            ink = (20, 24, 32) if current_theme() == "light" else (245, 247, 252)
            for o in q["orbits"]:
                w, good = o["points"], abs(o["nu"]) < 1
                if len(w):
                    p.plot(w[:, 0], w[:, 1], pen=None, symbol="o" if good else "x", symbolSize=11, symbolBrush=None if good else pg.mkBrush(*ink), symbolPen=pen(ink, 2.0),
                           name=f"{q['p']}:{q['q']} orbit, {'stable' if good else 'unstable'}")
        if kind == "periapsis":
            m = self.model()
            for a, b in P.RESONANCES:
                line = pg.InfiniteLine(pos=P.resonant_axis(m, a, b), angle=0, pen=pg.mkPen(150, 158, 175, 90, width=1, style=QtCore.Qt.DashLine))
                line.setZValue(-5)
                p.addItem(line)
            p.getAxis("right").setTicks([[(P.resonant_axis(m, a, b), f"{a}:{b}") for a, b in P.RESONANCES]])
        p.showAxis("right", kind == "periapsis")
        self.draw_marks()

    def draw_marks(self):
        for it in getattr(self, "_marks", []):
            self.plot.removeItem(it)
            self.plot.getPlotItem().legend.removeItem(it.sign)
        self._marks = []
        c = self.chosen
        if c is None or c["key"] != self.key():
            return
        n = len(c["at"])
        if not c["resonant"]:
            self._marks.append(dots(self.plot, c["u"][n:], c["v"][n:], CHOSEN, 4.0, 255, "selected orbit, later crossings"))
        colors, edge = path_colors(n), pen((20, 24, 32), 1.0)
        for k in range(n):                                        # the same colour at the same crossing of the trajectory
            it = self.plot.plot([c["u"][k]], [c["v"][k]], pen=None, symbol="o", symbolSize=13, symbolBrush=pg.mkBrush(*colors[k]), symbolPen=edge,
                                **({"name": "crossings of the trajectory shown, first to last"} if k == n // 2 else {}))
            it.setZValue(20)
            it.sign = it
            self._marks.append(it)

    def _frame(self):
        kind, r = self.section.currentData(), self.map
        if kind == "periapsis":
            self.plot.setXRange(-180, 180, padding=0.01)
            v = r["v"][np.repeat(r["ended"] == 0, np.diff(r["start"]))]
            lo, hi = (np.percentile(v, 0.2), np.percentile(v, 99.8)) if len(v) else (0.3, 0.7)
            self.plot.setYRange(lo - 0.02, min(hi + 0.03, 1.0), padding=0)
        else:
            (u0, u1), _ = P.limits(self.model(), self.C.value(), kind)
            self.plot.setXRange(u0, u1, padding=0.03)
            self.plot.setYRange(-2.2, 2.2, padding=0)

    def draw_path(self):
        c, m = self.chosen, self.model()
        x, t = c["x"], c["t"]
        big, small = self.names()
        R1, R2 = m.primary_radii_lu()
        X = np.column_stack([x[:, 0] * np.cos(t) - x[:, 1] * np.sin(t), x[:, 0] * np.sin(t) + x[:, 1] * np.cos(t)])
        lim = 1.2 * max(1.0, min(1.6, np.abs(x[:, :2]).max()))
        name = f"{c['resonant'][0]}:{c['resonant'][1]} resonant orbit" if c["resonant"] else "Selected orbit"
        days = t[-1] * m.tstar / 86400
        for p, y, title in ((self.turning, x[:, :2], f"{name}, {days:,.1f} days"), (self.fixed, X, "The same trajectory, inertial frame")):
            p.clear()
            p.getPlotItem().setTitle(title)
            if p is self.turning:
                polylines(p, [a[:, :2] for a in zero_velocity_lines(m.mu, self.C.value(), (-1.6, 1.6), (-1.6, 1.6))], (130, 138, 155), 1.0)
                p.plot([1 - m.mu], [0.0], pen=None, symbol="o", symbolSize=max(7, 600 * R2), symbolBrush=(190, 194, 204), symbolPen=None)
            else:
                a = np.linspace(0, 2 * np.pi, 200)
                p.plot((1 - m.mu) * np.cos(a), (1 - m.mu) * np.sin(a), pen=pen((150, 158, 175), 1.0, "dash"))
            p.plot([-m.mu if p is self.turning else 0.0], [0.0], pen=None, symbol="o", symbolSize=11, symbolBrush=(90, 160, 255), symbolPen=None)
            p.plot(y[:, 0], y[:, 1], pen=pen(CHOSEN if current_theme() == "dark" else (205, 130, 0), 1.6))
            for tc, col in zip(c["at"], path_colors(len(c["at"]))):
                p.plot([np.interp(tc, t, y[:, 0])], [np.interp(tc, t, y[:, 1])], pen=None, symbol="o", symbolSize=10, symbolBrush=pg.mkBrush(*col), symbolPen=pen((20, 24, 32), 1.0))
            p.setXRange(-lim, lim, padding=0)
            p.setYRange(-lim, lim, padding=0)
        self.turning.setToolTip(f"{big} on the left, {small} on the right. The grey curves are the zero-velocity curves")

    def _text(self):
        c, r, kind = self.chosen, self.res, self.section.currentData()
        if c is None:
            return
        m, C = self.model(), self.C.value()
        self.text.set_math(lambda: text_html(m, C, kind, c, r, current_theme()))


def path_colors(n):
    """Colours from the first crossing (yellow) to the last (violet)."""
    q = np.linspace(0, 3, max(n, 1))
    return [tuple(int(np.interp(a, range(4), ch)) for ch in zip((255, 226, 90), (255, 140, 60), (235, 70, 140), (150, 100, 255))) for a in q]


def text_html(m, C, kind, c, res, theme):
    T = Text(theme)
    x0 = c["x0"]
    om2 = float(P._omega2(m.mu, x0[0], x0[1]))
    v2 = float(x0[3] ** 2 + x0[4] ** 2)
    T.head("Reduction to a two-dimensional map", False)
    T.par("A Poincaré map records the successive intersections of trajectories with a surface of section. The state of planar motion in the circular restricted three-body problem has four components, $x$, $y$, $\\dot{x}$ and $\\dot{y}$. "
          "At a fixed Jacobi constant $C$, trajectories remain on a three-dimensional energy surface, and the condition of the section reduces the dimension to two (Murray and Dermott 2000, Sect. 9.3.1; Kumar et al. 2025, Sect. 3.1). A point of the map therefore determines the state, "
          "if the direction in which the section is crossed is specified.")
    T.par("In the rotating frame and in nondimensional units, the initial state of the orbit shown beside the map has the components")
    T.eq(rf"x={number(x0[0])}\,,\quad y={number(x0[1])}\,,\quad \dot{{x}}={number(x0[3])}")
    T.par(r"The Jacobi constant determines the magnitude of the velocity (Murray and Dermott 2000, Eq. 9.5), with $2\Omega=x^2+y^2+2(1-\mu)/r_1+2\mu/r_2$, the mass ratio $\mu$, and the distances $r_1$ and $r_2$ from the larger and the smaller primary. It follows that")
    T.eq(rf"\dot{{x}}^2+\dot{{y}}^2=2\Omega-C={number(om2)}-{number(C, 5)}={number(v2)}")
    T.eq(rf"|\dot{{y}}|=\sqrt{{{number(v2)}-({number(x0[3])})^2}}={number(abs(x0[4]))}")
    if kind == "periapsis":
        T.head("Coordinates of the periapsis map")
        X, Y = x0[0] + m.mu, x0[1]
        r = float(np.hypot(X, Y))
        a, b = x0[3] - Y, x0[4] + X
        th, sma = P.coordinates(m, kind, x0)
        T.par("A point is recorded at each periapsis passage with respect to the larger primary, where the distance $r$ from this primary has a local minimum. The coordinates of the map are the angle $\\theta$ of the periapsis from the $x$ axis of the rotating frame and the osculating semi-major axis $a$ "
              "(Kumar et al. 2025, Sects. 2.1.1 and 3.1).")
        T.par("The position relative to the larger primary is $\\mathbf{r}=(x+\\mu,\\ y)$. The velocity relative to this primary in non-rotating axes is the velocity in the rotating frame plus $\\hat{\\mathbf{z}}\\times\\mathbf{r}$. "
              "The vis-viva equation (Murray and Dermott 2000, Eq. 2.34) for the gravitational parameter $1-\\mu$ of the larger primary yields $a$, which is Eq. 9.9 there for $y=0$:")
        T.eq(rf"r=\sqrt{{({number(X)})^2+({number(Y)})^2}}={number(r)}")
        T.eq(rf"v^2=(\dot{{x}}-y)^2+(\dot{{y}}+x+\mu)^2=({number(a)})^2+({number(b)})^2={number(a * a + b * b)}")
        T.eq(rf"\frac{{1}}{{a}}=\frac{{2}}{{r}}-\frac{{v^2}}{{1-\mu}}=\frac{{2}}{{{number(r)}}}-\frac{{{number(a * a + b * b)}}}{{{number(1 - m.mu)}}}\ \Rightarrow\ a={number(float(sma))}")
        T.eq(rf"\theta=\arctan\frac{{y}}{{x+\mu}}={number(float(th), 3)}^\circ")
    if c["resonant"]:
        p, q = c["resonant"]
        nu = next((o["nu"] for o in (res or {}).get("orbits", []) if np.allclose(o["x0"], x0)), None)
        T.head(f"The {p}:{q} resonance")
        T.par(f"In a {p}:{q} mean-motion resonance, the spacecraft completes approximately {p} revolutions about the larger primary during {q} revolution{'s' if q > 1 else ''} of the smaller primary (Kumar et al. 2025, Sect. 2.2). "
              r"The period of the smaller primary is $2\pi$. With the period $2\pi q/p$ of the spacecraft and the gravitational parameter $1-\mu$, Kepler's third law (Murray and Dermott 2000, Eq. 2.22) yields the nominal semi-major axis")
        T.eq(rf"a=\left[(1-\mu)\,\frac{{q^2}}{{p^2}}\right]^{{1/3}}={number(P.resonant_axis(m, p, q))}")
        T.par(rf"This value neglects the gravitational attraction of the smaller primary. In the three-body problem, the period of the resonant orbit in the rotating frame is approximately but not exactly equal to $2\pi\cdot{q}$ (Kumar et al. 2025, Sect. 2.2). For the orbit shown it is")
        T.eq(rf"T={number(c['period'])}=2\pi\cdot{number(c['period'] / 2 / np.pi)}\ \rightarrow\ {number(c['period'] * m.tstar / 86400, 3)}\ \mathrm{{days}}")
        if nu is not None:
            T.head("Linear stability")
            T.par("The monodromy matrix of the planar problem has the eigenvalues 1, 1, $\\lambda$ and $1/\\lambda$ (Parker and Anderson 2013, Eqs. 2.45 and 2.46, for the spatial problem). The pair of unit eigenvalues belongs to the direction along the orbit and to the variation of the Jacobi constant. "
                  "The linearised return map $M$ on the section at fixed Jacobi constant has the remaining two eigenvalues, so that $\\det M=1$ and $\\mathrm{tr}\\,M=\\lambda+1/\\lambda$. The trace therefore determines the stability:")
            T.eq(rf"\nu=\frac{{\mathrm{{tr}}\,M}}{{2}}={number(nu, 4)}\,,\qquad\lambda=\nu\pm\sqrt{{\nu^2-1}}")
            if abs(nu) < 1:
                T.par("Since $|\\nu|<1$, the eigenvalues are complex conjugates of magnitude 1, and a small deviation rotates about the periodic point in the linear approximation. "
                      "On the map, such a point is in general the centre of an island of closed curves, which correspond to quasi-periodic orbits (Murray and Dermott 2000, p. 423).")
            else:
                L = abs(nu) + np.sqrt(nu * nu - 1)
                T.par(f"Since $|\\nu|>1$, the eigenvalues are real, and a deviation along the unstable eigenvector is multiplied by $|\\lambda|={number(L, 3)}$ in each period. The unstable and the stable manifold of the orbit are tangent to the two eigenvectors at the periodic point. "
                      "The stable manifold is computed as the image of the unstable manifold under the symmetry $y\\rightarrow-y$, $t\\rightarrow-t$ of the equations of motion (Koon et al. 2022, Eq. 3.3.1).")
                T.par("An intersection of the two manifolds is a homoclinic point. The orbit through this point approaches the resonant orbit for $t\\rightarrow-\\infty$ and for $t\\rightarrow+\\infty$. If the intersection is transverse, an iterate of the map has an invariant Cantor set on which it is "
                      "topologically conjugate to a full shift on $N$ symbols (Smale–Birkhoff homoclinic theorem; Wiggins 2003, Theorem 26.0.6). This implies chaotic dynamics near the intersection. The transversality is not verified by the program.")
    else:
        T.head("Classification as ordered or chaotic")
        T.par("In a Hamiltonian system, the distance between neighbouring orbits grows linearly with time in regions of ordered motion and exponentially in chaotic regions (Froeschlé et al. 1997, p. 41). The state transition matrix $\\Phi(t)$ describes this growth to first order in the initial deviation. "
              rf"The program (<code>halo.poincare.follow</code>) evaluates the norm of the planar part of $\Phi$ at {P.STRETCHES} times along the orbit and fits a power of the time by linear regression of $\ln|\Phi|$ on $\ln t$:")
        T.eq(r"|\Phi(t)|\sim t^{\,p}" + (rf"\,,\qquad p={number(c['growth'], 2)}" if np.isfinite(c["growth"]) else ""))
        T.par({1: "This orbit reaches the surface of one of the primaries and is not classified.", 2: "This orbit does not intersect the section again and is not classified.", 3: f"This orbit exceeds the distance of {P.FAR:g} LU from the barycentre. The propagation is terminated there, and the orbit is not classified."}.get(
            c["end"], f"An exponent near 0 corresponds to bounded deviations, an exponent near 1 to linear growth, and a large exponent to exponential growth. The program classifies the orbit as ordered if $p\\leq{P.ORDERED:g}$; this threshold is a numerical criterion, not a proof. "
                       "A chaotic orbit can resemble an ordered one over a long time (Murray and Dermott 2000, p. 418), so that the classification near the threshold can change if more points are computed."))
    T.par("<i>Sources: Murray and Dermott, Solar System Dynamics (2000), sections 2.3, 9.3 and 9.4. Kumar, Rawat, Rosengren and Ross, Cislunar resonant transport and heteroclinic pathways: from 3:1 to 2:1 to L1 (2025), sections 2 and 3. "
          "Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), section 2.6.8. Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design (2022), section 3.3. "
          "Wiggins, Introduction to Applied Nonlinear Dynamical Systems and Chaos (2003), chapter 26. Froeschlé, Lega and Gonczi, Fast Lyapunov indicators, Celest. Mech. Dyn. Astron. 67 (1997) 41.</i>")
    return T.html()
