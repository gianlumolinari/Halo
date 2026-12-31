"""Transfers from a parking orbit to a periodic orbit of the three-body problem (halo.orbit_transfer)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import orbit_transfer as OT
from .common import Page, _button, _collapsible_group, _group, _spin, system_label
from .cr3bp_pages import draw_system
from .tex import MathView
from .theme import KpiStrip, current_theme
from .transfer_text import names_of, transfer_html
from .views import Scene3D, Table, pen, plot2d

DAY = 86400.0
FROM_PAGE = "Orbit shown in Periodic orbits"
ROUTES = (("Direct transfer", "direct"), ("Manoeuvre near the Moon", "flyby"))
COLORS = {"from the parking orbit": (88, 166, 255), "after the flyby": (255, 170, 70), "on the stable manifold": (74, 208, 160)}
ORBIT, GOLD, DOTS = (200, 120, 235), (240, 180, 50), (140, 150, 170)
LONGEST = {("earth-moon", "direct"): 20.0, ("earth-moon", "flyby"): 8.0, ("sun-earth", "direct"): 220.0}


class OrbitTransferPage(Page):
    title = "Reaching an orbit"
    summary = ("From a circular parking orbit to a halo, Lyapunov or distant retrograde orbit: direct, along the stable manifold, or with a "
               "manoeuvre near the Moon. Total Δv as a function of the time of flight.")

    def __init__(self, win):
        super().__init__(win, controls_width=(340, 420))
        self._r, self.result = None, None
        self.system = QtWidgets.QComboBox()
        for key in OT.TARGETS:
            self.system.addItem(system_label(key), key)
        self.target = QtWidgets.QComboBox()
        self.size = _spin(30_000.0, 1_000.0, 2_000_000.0, 5_000.0, 0, "km")
        self.size_label = QtWidgets.QLabel()
        self.route = QtWidgets.QComboBox()
        for label, key in ROUTES:
            self.route.addItem(label, key)
        self.h = _spin(185.0, 150.0, 40_000.0, 10.0, 0, "km")
        self.days = _spin(20.0, 2.0, 400.0, 1.0, 1, "d")
        self.b_run = _button("Find transfers", primary=True)
        self.b_run.clicked.connect(self.compute)
        g = _group("Target orbit", [("System", self.system), ("Orbit", self.target), (self.size_label, self.size)])
        self._size_row = (self.size_label, self.size)
        self.form.addWidget(g)
        self.form.addWidget(_group("Transfer", [("Type", self.route), ("Parking orbit, altitude", self.h), ("Maximum time of flight", self.days), self.b_run]))
        self.inc = _spin(-1.0, -1.0, 180.0, 5.0, 1, "°")
        self.inc.setSpecialValueText("any")
        self.inc.setToolTip("Angle between the parking orbit and the plane in which the Earth and the Moon move")
        self.h_flyby = _spin(100.0, 20.0, 10_000.0, 50.0, 0, "km")
        self.more = _collapsible_group("Manoeuvre near the Moon", [("Inclination of the parking orbit", self.inc), ("Lowest altitude at the Moon", self.h_flyby)])
        self.form.addWidget(self.more)
        self.info = MathView(margin=4)
        self.info.setMinimumHeight(130)
        self.form.addWidget(self.info, 1)
        self.finish()

        self.kpis = KpiStrip()
        self.right.insertWidget(0, self.kpis)
        self._kpis(None)
        self.cost = plot2d("Total Δv as a function of the time of flight", "time of flight [days]", "total Δv [m/s]")
        self.tabs.addTab(self.cost, "Δv and time of flight")
        both = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.turning = plot2d("Rotating frame", "x [km]", "y [km]", equal=True)
        self.still = plot2d("Axes that do not turn", "x [km]", "y [km]", equal=True)
        both.addWidget(self.turning)
        both.addWidget(self.still)
        both.setSizes([500, 500])
        self.tabs.addTab(both, "Trajectory")
        self.scene = Scene3D()
        self.tabs.addTab(self.scene, "3D")
        self.maths = self.live_text()
        self.table = Table(["Time of flight [d]", "Departure [m/s]", "Near the Moon [m/s]", "Arrival [m/s]", "After departure [m/s]", "Total Δv [m/s]",
                            "On the manifold [d]", "Inclination [°]", "Phase of arrival", "Closest to the Moon [km]"])
        self.table.itemSelectionChanged.connect(self._row)
        self.add_bottom("Transfers found: each has a smaller Δv than all faster ones (select one to display it)", self.table, 185)
        self.tabs.currentChanged.connect(self._tab)

        self.system.currentIndexChanged.connect(self._system)
        self.target.currentIndexChanged.connect(self._target)
        self.route.currentIndexChanged.connect(self._route)
        for w, sig in ((self.system, "currentIndexChanged"), (self.target, "currentIndexChanged"), (self.route, "currentIndexChanged"),
                       (self.size, "valueChanged"), (self.h, "valueChanged"), (self.days, "valueChanged"), (self.inc, "valueChanged"),
                       (self.h_flyby, "valueChanged")):
            getattr(w, sig).connect(self._stale)
        self._system()
        self.info.set_math("The parking orbit is a circle. Its plane minimises the total Δv unless an inclination is specified.")

    # ---- inputs
    def _system(self, *_):
        key = self.system.currentData()
        self.target.blockSignals(True)
        self.target.clear()
        self.target.addItems([*OT.TARGETS[key], FROM_PAGE])
        self.target.blockSignals(False)
        moon = key == "earth-moon"
        if not moon:
            self.route.setCurrentIndex(0)
        self.route.setEnabled(moon)
        self._target()
        self._route()

    def _target(self, *_):
        entry = OT.TARGETS[self.system.currentData()].get(self.target.currentText())
        sized = bool(entry and entry[3])
        for w in self._size_row:
            w.setVisible(sized)
        if sized:
            label, tip = OT.SIZES[entry[0]]
            self.size_label.setText(label)
            self.size.setToolTip(tip[0].upper() + tip[1:])
            self.size.setValue(entry[3])

    def _route(self, *_):
        self.more.setVisible(self.route.currentData() == "flyby")
        self.days.setValue(LONGEST[self.system.currentData(), self.route.currentData()])

    def _stale(self, *_):
        if self._r is not None:
            self.note("The inputs have changed since", "warn")

    def _given_orbit(self):
        """The orbit of the page Periodic orbits when it belongs to the system chosen here."""
        page = self.win.page["CR3BPPage"]
        po = page.orbit()
        return po if po is not None and page.system.currentData() == self.system.currentData() else None

    def problems(self):
        out = []
        if self.target.currentText() == FROM_PAGE and self._given_orbit() is None:
            out.append(f"The page Periodic orbits shows no {self.system.currentText()} orbit: compute one there first.")
        if self.route.currentData() == "flyby" and self.days.value() > 12:
            out.append("With a manoeuvre near the Moon the search covers flights of up to 12 days.")
        return out

    def unit_model(self):
        return None

    def use_orbit(self, system):
        """Take the orbit of the page Periodic orbits as the target."""
        self.system.setCurrentIndex(self.system.findData(system))
        self.target.setCurrentText(FROM_PAGE)

    def compute(self):
        if self.problems():
            return
        kw = dict(system=self.system.currentData(), route=self.route.currentData(), h_km=self.h.value(), t_max_days=self.days.value())
        if self.target.currentText() == FROM_PAGE:
            po = self._given_orbit()
            kw.update(x0=[float(v) for v in po.x0], period=float(po.period))
        else:
            kw.update(target=self.target.currentText())
            if self.size.isVisibleTo(self):
                kw.update(size_km=self.size.value())
        if kw["route"] == "flyby":
            kw.update(h_flyby_km=self.h_flyby.value(), inclination=None if self.inc.value() < 0 else self.inc.value())
        self.note("Searching…")
        self.run("orbit_transfer_job", self._found, **kw)

    # ---- results
    def _found(self, r):
        self._r = r
        found = r["transfers"]
        self._draw_cost()
        two = r["route"] == "flyby"
        rows = []
        for t in found:
            s = {b["name"]: 1e3 * np.linalg.norm(b["dv"]) for b in t.burns}
            rows.append([f"{t.days:.2f}", f"{t.dv_departure:.1f}", f"{s['Flyby']:.1f}" if two else "—",
                         f"{1e3 * np.linalg.norm(t.burns[-1]['dv']):.1f}", f"{t.dv_after:.1f}", f"{t.total_ms:.1f}",
                         f"{t.coast_days:.2f}" if t.side else "—", f"{t.inclination:.1f}", f"{t.phase:.3f}",
                         f"{t.closest:,.0f}" if r["system"] == "earth-moon" else "—"])
        self.table.fill(rows)
        for k, used in ((2, two), (6, not two), (9, r["system"] == "earth-moon")):
            self.table.setColumnHidden(k, not used)
        o = r["orbit"]
        m = o.model
        nu = max(abs(np.linalg.eigvals(o.monodromy)))
        text = (f"<b>{r['target']}</b>: period {o.period * m.tstar / DAY:.3f} days, $C={o.jacobi:.5f}$. " +
                (rf"The largest eigenvalue of the monodromy matrix has the magnitude $\lambda={nu:,.1f}$, and the orbit therefore has a stable manifold." if nu > 1.05 else
                 "No eigenvalue of the monodromy matrix exceeds 1.05 in magnitude, and no stable manifold is computed."))
        if r["system"] == "earth-moon":
            text += (f"<br>The model uses the units of JPL's orbit catalogue: the distance between the primaries is {m.lstar:,.0f} km, and the period of the Moon is {2 * np.pi * m.tstar / DAY:.2f} days. "
                     f"With the mean sidereal month of 27.32 days, the period of the orbit is {o.period / (2 * np.pi) * 27.321661:.2f} days.")
        if not found:
            text += " <b>No transfer found</b>: allow a longer flight."
        self.info.set_math(text)
        self.note(f"{len(found)} transfer{'s' if len(found) > 1 else ''}" if found else "No transfer found", "ok" if found else "warn")
        self.result = dict(target=r["target"], route=r["route"], days=[t.days for t in found], total_ms=[t.total_ms for t in found],
                           after_departure_ms=[t.dv_after for t in found])
        if found:
            self.table.selectRow(int(np.argmin([t.total_ms for t in found])))
        else:
            self._show(None)

    def _chosen(self):
        rows = self.table.selectionModel().selectedRows()
        found = (self._r or {}).get("transfers") or []
        return found[rows[0].row()] if rows and rows[0].row() < len(found) else None

    def _row(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.table.scrollTo(rows[0])
        self._show(self._chosen())

    def _show(self, t):
        self._kpis(t)
        self._draw_cost(t)
        self._draw_paths(t)
        self._tab()

    def _kpis(self, t):
        names = ("Time of flight", "Departure", "Near the Moon", "Arrival", "Total Δv")
        if t is None:
            self.kpis.set_metrics([(n, "—") for n in names])
            return
        s = [1e3 * np.linalg.norm(b["dv"]) for b in t.burns]
        mid = [("Near the Moon", f"{s[1]:.1f} m/s")] if len(s) == 3 else []
        self.kpis.set_metrics([("Time of flight", f"{t.days:.2f} d"), ("Departure", f"{s[0]:,.1f} m/s"), *mid, ("Arrival", f"{s[-1]:.1f} m/s"),
                               ("Total Δv", f"{t.total_ms:,.1f} m/s")])

    def _tab(self, *_):
        w, t = self.tabs.shown(), self._chosen()
        if t is not None:
            k = self._r["transfers"].index(t)
            key = (id(self._r), k, current_theme())
            if key != getattr(self, "_maths_key", None):
                self._maths_key = key
                name = f"{self._r['target']}, transfer {k + 1} of {len(self._r['transfers'])}: {t.days:.2f} days"
                self.maths.set_math(lambda: transfer_html(t, current_theme(), name))
        if w is self.scene and t is not None:
            self._draw_scene(t)

    def theme_changed(self):
        self._maths_key = None
        if self._r is not None:
            self._draw_cost(self._chosen())
            self._draw_paths(self._chosen())
            self._tab()

    # ---- pictures
    def _draw_cost(self, chosen=None):
        p, r = self.cost, self._r
        p.clear()
        p.addLegend(offset=(-12, 12))
        found = r["transfers"]
        g = r["scan"]
        if g is not None and len(g["total"]):
            top = max(min(g["total"]) * 1.0 + 800.0, max((t.total_ms for t in found), default=0.0) + 100.0)
            ok = g["total"] < top
            p.plot(g["days"][ok], g["total"][ok], pen=None, symbol="o", symbolSize=3, symbolBrush=(*DOTS, 130), symbolPen=None, name="manoeuvre along the velocity")
        if found:
            d, c = np.array([t.days for t in found]), np.array([t.total_ms for t in found])
            it = p.plot(d, c, pen=pen(GOLD, 1.4), symbol="o", symbolSize=10, symbolBrush=GOLD, symbolPen=(60, 60, 60), name="best transfers (click one)")
            it.sigPointsClicked.connect(lambda _i, pts, *_: len(pts) and self.table.selectRow(int(pts[0].index())))
        if chosen is not None:
            p.plot([chosen.days], [chosen.total_ms], pen=None, symbol="star", symbolSize=20, symbolBrush=(255, 90, 90), symbolPen=(60, 60, 60), name="shown")
        p.getPlotItem().setTitle(f"{r['target']}: total Δv as a function of the time of flight")

    def _draw_paths(self, t):
        for p in (self.turning, self.still):
            p.clear()
        if t is None:
            return
        m = t.orbit.model
        home, names = OT.Home(m), names_of(m)
        L, unit = (m.lstar / 1e6, "million km") if home.index else (m.lstar, "km")
        p = self.turning
        p.addLegend(offset=(-10, 10))
        x0 = home.center[0]
        for q in (self.turning, self.still):
            q.getPlotItem().setLabel("bottom", f"x from {names['the_home']} [{unit}]")
            q.getPlotItem().setLabel("left", f"y [{unit}]")
        S = (t.orbit.states(500).x[:, :3] - home.center) * L
        p.plot(S[:, 0], S[:, 1], pen=pen(ORBIT, 2.0), name="orbit to reach")
        for leg, X in zip(t.notes["legs"], t.arcs):
            p.plot((X[:, 0] - x0) * L, X[:, 1] * L, pen=pen(COLORS[leg], 2.2), name=leg)
        for (x, *_), name, size in zip(m.primary_positions(), m.primaries, (13, 9)):
            if home.index and name == "SUN":
                continue
            p.plot([(x - x0) * L], [0.0], pen=None, symbol="o", symbolSize=size, symbolBrush=(90, 150, 235) if name == "EARTH" else (150, 155, 165), symbolPen=None, name=name.title())
        q = self.still
        q.addLegend(offset=(-10, 10))
        other = m.primary_positions()[1 - home.index]
        end = t.days * DAY / m.tstar

        def turned(x, days):
            a = days * DAY / m.tstar - end
            r = x[:, :3] - home.center
            return np.stack([r[:, 0] * np.cos(a) - r[:, 1] * np.sin(a), r[:, 0] * np.sin(a) + r[:, 1] * np.cos(a)]) * L
        for leg, X, d in zip(t.notes["legs"], t.arcs, t.times):
            q.plot(*turned(X, d), pen=pen(COLORS[leg], 2.2), name=leg)
        days = np.linspace(0.0, t.days, 300)
        if home.index == 0:
            q.plot(*turned(np.tile(other, (300, 1)), days), pen=pen(DOTS, 1.2, "dash"), name=f"{names['other']} during the flight")
        q.plot([0.0], [0.0], pen=None, symbol="o", symbolSize=13, symbolBrush=(90, 150, 235), symbolPen=None, name=names["home"])
        for b in t.burns:
            p.plot([(b["x"][0] - x0) * L], [b["x"][1] * L], pen=None, symbol="star", symbolSize=13, symbolBrush=(255, 90, 90), symbolPen=(60, 60, 60),
                   name="burn" if b is t.burns[0] else None)
            q.plot(*turned(b["x"][None], np.array([b["day"]])), pen=None, symbol="star", symbolSize=13, symbolBrush=(255, 90, 90), symbolPen=(60, 60, 60))

    def _draw_scene(self, t):
        key = (id(t), current_theme())
        if key == getattr(self, "_scene_key", None):
            return
        self._scene_key = key
        m, home = t.orbit.model, OT.Home(t.orbit.model)
        curves = [t.orbit.states(500).x, *t.arcs]
        pts = np.vstack(curves)[:, :3]
        ext = float(np.ptp(pts, axis=0).max()) / 2
        s = self.scene
        s.begin(ext)
        if home.index == 0:
            draw_system(s, None, m, ext, curves=curves)
        else:
            s.body(home.name, home.center, 0.02 * ext, (90, 150, 235))
            s.label(home.center + np.array([0, 0, 0.05 * ext]), home.name.title())
            for k, (x, y, *_) in m.lagrange_points().items():
                if k in ("L1", "L2"):
                    s.points([x, y, 0], (255, 90, 200), 6)
                    s.label([x, y, 0.03 * ext], k, (255, 150, 220))
        s.line(curves[0], ORBIT, 2.4)
        for leg, X in zip(t.notes["legs"], t.arcs):
            s.line(X, COLORS[leg], 2.4)
        for b in t.burns:
            s.points(b["x"][:3], (255, 90, 90), 9)
            s.label(b["x"][:3] - np.array([0, 0, 0.05 * ext]), f"{b['name']}, {1e3 * np.linalg.norm(b['dv']):,.0f} m/s", (255, 170, 170))
        s.set_legend([(ORBIT, "orbit to reach"), *((COLORS[k], k) for k in t.notes["legs"])])
        s.fit(pts)

    # ---- sessions
    def selection(self):
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def restore_selection(self, value):
        if isinstance(value, int) and value < self.table.rowCount():
            self.table.selectRow(value)

