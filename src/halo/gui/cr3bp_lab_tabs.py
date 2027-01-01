"""Two tabs of the periodic-orbit page: the families that are stored with Halo, and orbits side by side."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import constants as C
from .. import special_orbits as SO
from .common import _button, _spin
from .theme import FlowLayout, KpiStrip
from .views import Scene3D, Table, pen, plot2d

GOLD = (255, 205, 86)
CYAN = (78, 196, 255)
EMERALD = (74, 222, 128)
CORAL = (255, 110, 100)
SLATE = (148, 163, 184)


def _pair(lbl: str, w: QtWidgets.QWidget) -> QtWidgets.QWidget:
    box = QtWidgets.QWidget()
    hl = QtWidgets.QHBoxLayout(box)
    hl.setContentsMargins(0, 0, 6, 0)
    hl.setSpacing(4)
    l = QtWidgets.QLabel(lbl)
    l.setObjectName("hint")
    hl.addWidget(l)
    hl.addWidget(w)
    return box


# ==============================================================================
# 1. Families stored with Halo
# ==============================================================================
def along(n, stops=((72, 209, 255), (150, 120, 255), (255, 110, 190), (255, 190, 90))):
    """Colours that follow the motion: n rows (r, g, b), back to the first colour at the end."""
    c = np.array(stops + stops[:1], float)
    u = np.linspace(0, len(c) - 1, n)
    return np.column_stack([np.interp(u, np.arange(len(c)), c[:, k]) for k in range(3)])


class SpecialOrbitsTab(QtWidgets.QWidget):
    """Families of the Earth-Moon problem that are stored with their initial states, and quasi-periodic orbits."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.result, self._cache, self._mark = None, {}, None
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        bar = QtWidgets.QWidget()
        fl = FlowLayout(bar, margin=2, hspacing=8, vspacing=4)
        self.fam_cb = QtWidgets.QComboBox()
        groups = [(f"About {'the ' if p == 'Moon' else ''}{p}", SO.names(p, periodic=True)) for p in SO.PLACES]
        for group, keys in groups + [("Quasi-periodic orbits", [k for k, e in SO.load().items() if e["kind"] == "torus"])]:
            self.fam_cb.addItem(group)
            self.fam_cb.model().item(self.fam_cb.count() - 1).setEnabled(False)
            for key in keys:
                self.fam_cb.addItem("   " + SO.title(key), key)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setMinimumWidth(240)
        self.slider.setToolTip("Another orbit of the same family")
        self.b_play = _button("▶ Play")
        self.b_play.setCheckable(True)
        fl.addWidget(_pair("Family", self.fam_cb))
        self.member = _pair("Member", self.slider)
        fl.addWidget(self.member)
        fl.addWidget(self.b_play)
        self.b_open = _button("Work with this orbit", primary=True)
        self.b_open.setToolTip("Makes it the selected orbit of the page: stability, manifolds, comparison and ephemeris model")
        self.b_copy = _button("Copy state")
        self.b_copy.setToolTip("Initial state and period, in units of the problem, as text")
        fl.addWidget(self.b_open)
        fl.addWidget(self.b_copy)
        bar.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        root.addWidget(bar)

        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        root.addWidget(self.info)
        self.kpis = KpiStrip()
        root.addWidget(self.kpis)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.scene = Scene3D()
        rcol = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.p_xz = plot2d("Side view", "x [LU]", "z [LU]", equal=True)
        self.p_fam = plot2d("The family: click a point to see that orbit", "Jacobi constant C", "period [days]")
        rcol.addWidget(self.p_xz)
        rcol.addWidget(self.p_fam)
        split.addWidget(self.scene)
        split.addWidget(rcol)
        split.setSizes([680, 360])
        root.addWidget(split, 1)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self.fam_cb.currentIndexChanged.connect(self._family)
        self.slider.valueChanged.connect(self.show_member)
        self.b_play.toggled.connect(self._play)
        self.b_copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.state_text()))
        self.fam_cb.setCurrentIndex(self.fam_cb.findData("butterfly"))

    def key(self):
        return self.fam_cb.currentData()

    def show_family(self, key, member=None):
        self.fam_cb.setCurrentIndex(self.fam_cb.findData(key))
        if member is not None:
            self.slider.setValue(member)

    def _family(self, *_):
        e = SO.load()[self.key()]
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(e["members"]) - 1)
        self.slider.setValue(e["show"])
        self.slider.blockSignals(False)
        self._curve = SO.family_curve(self.key())
        self.result = None
        if self.isVisible():
            self.show_member()

    def showEvent(self, ev):
        super().showEvent(ev)
        if self.result is None:
            self.show_member()

    def show_member(self, *_):
        key, k = self.key(), self.slider.value()
        if (key, k) not in self._cache:
            self._cache[key, k] = SO.orbit(key, k)
        r = self.result = self._cache[key, k]
        m, X = r["model"], r["states"][:, :3]
        self.scene.begin(extent=1.2, grid=False, stars=True)
        size = float(np.ptp(X, axis=0).max())
        near = []
        for body, c in zip(m.primaries, m.primary_positions()):
            if np.all(c > X.min(0) - 0.6 * size) and np.all(c < X.max(0) + 0.6 * size):
                radius = C.RADIUS[body] / m.lstar                       # true size, larger where it would be a dot
                d = float(np.linalg.norm(X - c, axis=1).min())
                self.scene.body(body, c, max(radius, min(0.02 * size, 0.6 * d)))
                near.append(c)
        self.scene.line(X, along(len(X)), 2.4 if not r["quasi_periodic"] else 1.4, 1.0)
        self._dot = self.scene.points(X[:1], (255, 255, 255), 11)
        self.scene.fit(np.vstack([X] + near), margin=1.05)

        planar = float(np.abs(X[:, 2]).max()) < 1e-9
        self.p_xz.setTitle("Top view" if planar else "Side view")
        self.p_xz.setLabel("left", "y [LU]" if planar else "z [LU]")
        self.p_xz.clear()
        self.p_xz.plot(X[:, 0], X[:, 1 if planar else 2], pen=pen(CYAN, 1.6))
        for c, col in zip(m.primary_positions(), ((80, 150, 255), (205, 209, 218))):
            if any(c is q for q in near):
                self.p_xz.plot([c[0]], [0.0], pen=None, symbol="o", symbolSize=9, symbolBrush=col, symbolPen=None)
        self.p_fam.clear()
        cs, ts = self._curve
        dots = pg.PlotDataItem(cs, ts, pen=pen(CYAN, 1.4), symbol="o", symbolSize=8, symbolBrush=CYAN, symbolPen=None)
        dots.sigPointsClicked.connect(lambda _i, pts, *_: self.slider.setValue(int(pts[0].index())))
        self.p_fam.addItem(dots)
        self.p_fam.plot([cs[k]], [ts[k]], pen=None, symbol="o", symbolSize=14, symbolBrush=GOLD)

        quasi = r["quasi_periodic"]
        moon = r["min_alt_secondary_km"]
        self.kpis.set_metrics([
            ("Jacobi constant", f"{r['C_J']:.5f}"),
            ("Time of one revolution" if quasi else "Period", f"{r['period_days']:.2f} d"),
            ("Stability index", "—" if quasi else f"{r['nu']:.3g}"),
            ("Maximum |z|", f"{r['max_z_km']:,.0f} km"),
            ("Minimum altitude, Moon", f"{moon:,.0f} km"),
        ])
        self.b_open.setEnabled(not quasi)
        x = ", ".join(f"{v:.8f}".rstrip("0").rstrip(".") if abs(v) > 5e-9 else "0" for v in r["x0"])
        self.info.setText(f"{r['note']} Member {k + 1} of {r['n_members']}, {SO.load()[key]['source']}.\n"
                          f"x₀ = ({x}) LU and LU/TU, {'one turn' if quasi else 'T'} = {r['period_tu']:.8f} TU, μ = {m.mu:.10f}")

    def state_text(self):
        r = self.result
        return (f"# {r['name']}, Earth-Moon CR3BP, mu = {r['model'].mu!r}\n"
                f"x0 = {[float(v) for v in r['x0']]}\nT = {float(r['period_tu'])!r}\n")

    def _play(self, on):
        self.b_play.setText("❚❚ Pause" if on else "▶ Play")
        self._timer.start() if on else self._timer.stop()
        self._clock = 0.0

    def _tick(self):
        if not self.isVisible() or self.result is None:
            return
        X = self.result["states"]
        turns = 4.0 if self.result["quasi_periodic"] else 1.0            # a period in 12 s, a torus in 48 s
        self._clock = (self._clock + 0.033 / (12.0 * turns)) % 1.0
        self._dot.setData(pos=X[int(self._clock * (len(X) - 1))][None, :3])
        self.scene.update()


# ==============================================================================
# 2. Orbits side by side
# ==============================================================================
COMPARE = [
    ("Orbit", "", None),
    ("C", "Jacobi constant", "jacobi"),
    ("Period [d]", "", "period_days"),
    ("Stability", "Stability index: 1 or less is stable", "stability"),
    ("Doubles in [d]", "Time in which a small deviation doubles; longer means less station-keeping", "doubling_days"),
    ("Lowest [km]", "Minimum altitude above the smaller primary", "lowest_km"),
    ("Highest [km]", "Maximum altitude above the smaller primary", "highest_km"),
    ("N pole [%]", "Fraction of the time above 10° elevation at the north pole of the smaller primary, axis normal to the plane of the "
                   "two bodies", "north_pole_percent"),
    ("S pole [%]", "Fraction of the time above 10° elevation at the south pole of the smaller primary, axis normal to the plane of the "
                   "two bodies", "south_pole_percent"),
    ("Larger primary visible [%]", "Fraction of the time in which the larger primary is not occulted by the smaller one", "primary_visible_percent"),
]
KEPT = ((255, 205, 86), (78, 196, 255), (255, 110, 190), (74, 222, 128), (190, 150, 255), (255, 140, 80), (120, 230, 220), (230, 230, 235))


class CompareTab(QtWidgets.QWidget):
    """The orbits kept by the user, drawn together, with the numbers that decide between them."""

    def __init__(self, page):
        super().__init__(page)
        self.page, self.rows = page, []
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        bar = QtWidgets.QHBoxLayout()
        self.b_add = _button("Add the selected orbit", primary=True)
        self.b_del = _button("Remove")
        self.b_copy = _button("Copy table")
        self.b_csv = _button("Save CSV…")
        for b in (self.b_add, self.b_del, self.b_copy, self.b_csv):
            bar.addWidget(b)
        self.state = QtWidgets.QLabel("Select an orbit, add it, then select another one.")
        self.state.setObjectName("hint")
        bar.addWidget(self.state, 1)
        v.addLayout(bar)
        self.C = _spin(3.,0.,10.,.0001,12)
        self.C.valueChanged.connect(self.branches)
        self.branch_boxes=[QtWidgets.QComboBox(),QtWidgets.QComboBox()]
        self.go_match=_button("Match first pair")
        self.go_match.clicked.connect(self.match)
        self.sections=_button("Trace manifolds")
        self.sections.clicked.connect(self.connect_pair)
        self.range=QtWidgets.QLabel("Add two families to match their energy")
        self.range.setWordWrap(True)
        row=QtWidgets.QWidget()
        flow=FlowLayout(row,margin=0,hspacing=6,vspacing=4)
        for widget in (QtWidgets.QLabel("C"),self.C,*self.branch_boxes,self.go_match,self.sections):
            flow.addWidget(widget)
        for box in self.branch_boxes:
            box.currentIndexChanged.connect(self.invalidate)
        v.addWidget(row)
        v.addWidget(self.range)
        self.update_range()
        self.scene = Scene3D()
        self.table = Table([c[0] for c in COMPARE])
        for j, (_h, tip, _k) in enumerate(COMPARE):
            if tip:
                self.table.horizontalHeaderItem(j).setToolTip(tip)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.scene)
        split.addWidget(self.table)
        split.setSizes([430, 220])
        v.addWidget(split, 1)
        self.b_add.clicked.connect(self.add)
        self.b_del.clicked.connect(self.remove)
        self.b_copy.clicked.connect(self.table.copy_all)
        self.b_csv.clicked.connect(lambda: self.table.export_csv())
        self.table.itemSelectionChanged.connect(self.draw)

    def invalidate(self,*_):
        self.pair=None
        self.sections.setEnabled(False)

    def update_range(self):
        self.invalidate()
        fam=[q.get("family_ref") for q in self.rows[:2]]
        lo,hi=1.,0.
        if len(fam)==2 and all(fam):
            lo=max(f.jacobi.min() for f in fam)
            hi=min(f.jacobi.max() for f in fam)
        for widget in [self.C,*self.branch_boxes,self.go_match]:
            widget.setEnabled(bool(lo<=hi))
        if lo>hi:
            self.range.setText("Add two orbits from families with overlapping C." if len(fam)<2 else "No sampled overlap in Jacobi constant.")
            for box in self.branch_boxes:
                box.clear()
            return
        self.C.setRange(lo,hi)
        self.C.setValue((lo+hi)/2)
        self.range.setText(f"Common C interval   {lo:.10g}  —  {hi:.10g}")
        self.branches()

    def branches(self,*_):
        self.invalidate()
        for box,q in zip(self.branch_boxes,self.rows[:2]):
            box.clear()
            f=q["family_ref"]
            for i in f.jacobi_candidates(self.C.value()):
                box.addItem(f"#{i}  {f[i].period*f.model.tstar/86400:.4f} d",i)

    def match(self):
        self.page.run("match_families",self.show_pair,guard=self.match_key,
                      families=[q["family_ref"] for q in self.rows[:2]],Cj=self.C.value(),
                      seeds=[b.currentData() for b in self.branch_boxes])

    def match_key(self):
        return tuple(id(q) for q in self.rows[:2]),self.C.value(),tuple(b.currentData() for b in self.branch_boxes)

    def show_pair(self,pair):
        self.fill_pair(pair)
        self.fill(reset=False)
        self.pair=pair
        self.sections.setEnabled(all(o.stability>1+1e-6 for o in pair))
        self.state.setText(f"Matched   |ΔC| = {abs(pair[0].jacobi-pair[1].jacobi):.2e}")

    def fill_pair(self,pair):
        from ..orbit_metrics import metrics
        for q,po in zip(self.rows,pair):
            q.update(po=po,X=po.states(1500).x[:,:3],**metrics(po))

    def connect_pair(self):
        if self.pair is None:
            return
        page=self.page.win.page["ConnectionsPage"]
        system=self.rows[0]["system_key"]
        page.kind.setCurrentIndex(0)
        page.system.setCurrentIndex(page.system.findData(system))
        self.page.win.show_page(page)
        page.run("matched_sections",page._found, pair=self.pair,system=system,
                 realm=page.region.currentData(),max_crossings=page.crossings.value(),n=page.n_arcs.value())

    def add(self):
        po = self.page.orbit()
        if po is None:
            self.state.setText("Compute a family first, then add its selected orbit.")
            return
        if self.rows and self.rows[0]["po"].model.primaries != po.model.primaries:
            self.state.setText("These orbits belong to another system. Remove them first.")
            return
        from ..orbit_metrics import metrics
        if any(q["po"].x0.tolist() == po.x0.tolist() for q in self.rows):
            self.state.setText("This orbit is in the table already.")
            return
        name = (po.family or "periodic orbit").strip()
        self.rows.append(dict(po=po, family_ref=self.page.fam, system_key=self.page.system.currentText(), name=name, X=po.states(1500).x[:, :3], **metrics(po)))
        self.fill()
        self.table.selectRow(len(self.rows) - 1)

    def remove(self):
        i = self.table.currentRow()
        if 0 <= i < len(self.rows):
            del self.rows[i]
            self.fill()

    def fill(self,reset=True):
        if reset:
            self.update_range()
        def text(q, k):
            x = q[k]
            if k == "doubling_days":
                return "stable" if np.isinf(x) else f"{x:.2f}"
            return {"jacobi": f"{x:.5f}", "stability": f"{x:.4g}"}.get(k) or (f"{x:,.0f}" if k.endswith("_km") else f"{x:.1f}")
        self.table.fill([[q["name"]] + [text(q, k) for _h, _t, k in COMPARE[1:]] for q in self.rows])
        for i in range(len(self.rows)):
            self.table.item(i, 0).setForeground(pg.mkBrush(*KEPT[i % len(KEPT)]))
        n = len(self.rows)
        self.state.setText(f"{n} orbit{'s' if n != 1 else ''}. Units and definitions are in the tooltips of the headings." if n else
                           "Select an orbit, add it, then select another one.")
        self.draw()

    def draw(self):
        self.scene.begin(extent=1.0, grid=False)
        if not self.rows:
            return
        m, pick = self.rows[0]["po"].model, self.table.currentRow()
        every = np.vstack([q["X"] for q in self.rows])
        size = float(np.ptp(every, axis=0).max())
        near = [c for c in m.primary_positions() if np.all(c > every.min(0) - 0.3 * size) and np.all(c < every.max(0) + 0.3 * size)]
        for body, c in zip(m.primaries, m.primary_positions()):
            if any(c is q for q in near) or np.any([np.allclose(c, q) for q in near]):
                d = float(np.linalg.norm(every - c, axis=1).min())
                self.scene.body(body, c, max(C.RADIUS[body] / m.lstar, min(0.015 * size, 0.6 * d)))
        for i, q in enumerate(self.rows):
            self.scene.line(q["X"], KEPT[i % len(KEPT)], 3.2 if i == pick else 1.7, 1.0)
        self.scene.set_legend([(KEPT[i % len(KEPT)], f"{q['name']}, C = {q['jacobi']:.4f}") for i, q in enumerate(self.rows)][:8])
        self.scene.fit(np.vstack([every] + [c[None] for c in near]))
