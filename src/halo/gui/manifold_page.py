"""Page: how the stable and the unstable manifold of a periodic orbit are built, one step at a time."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import constants as K
from .. import manifold_links as ML
from .. import manifold_steps as MS
from ..models import CR3BP
from .common import SYSTEMS, Page, _button, _group, _spin, system_label
from .manifold_text import STEPS, step_html
from .theme import current_theme
from .views import Scene3D, pen, plot2d

KINDS = ("Lyapunov", "halo (north)", "halo (south)")
ORBITS = tuple(f"{L} {k}" for L in ("L1", "L2") for k in KINDS)
WAYS = {"L1": (("Towards the smaller primary", "secondary"), ("Towards the larger primary", "primary")),
        "L2": (("Towards the smaller primary", "secondary"), ("Away from both", "outside"))}
RED, BLUE, GOLD, SLATE, VIOLET, MARK = (255, 110, 100), (78, 170, 255), (245, 185, 60), (148, 163, 184), (200, 120, 235), (74, 222, 128)
FRAMES = 30                                                    # pictures of the growing tube


class ManifoldStepsPage(Page):
    FLOATING = False
    title = "Building a manifold"
    summary = "From a periodic orbit to its stable or unstable manifold in seven steps, from the monodromy matrix to the Poincaré section."

    def __init__(self, win):
        super().__init__(win, controls_width=(290, 340))
        self._b, self._key = None, None
        self.system, self.orbit = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for k in SYSTEMS:
            self.system.addItem(system_label(k), k)
        self.orbit.addItems(ORBITS)
        self.size = _spin(15.0, 0.0, 100.0, 5.0, 0, "%")
        self.size.setToolTip("0 %: the smallest orbit of the family, 100 %: the largest")
        self.form.addWidget(_group("Orbit", [("System", self.system), ("Orbit", self.orbit), ("Size in its family", self.size)]))
        self.kind, self.way = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.kind.addItem("Unstable: leaves the orbit", False)
        self.kind.addItem("Stable: arrives on it", True)
        self.eps = _spin(10.0, 0.1, 10_000.0, 10.0, 1, "km")
        self.eps.setToolTip("Distance of the first point from the orbit")
        self.form.addWidget(_group("Manifold", [("Kind", self.kind), ("Side", self.way), ("Offset ε", self.eps)]))
        self.b_open = _button("Look for connections")
        self.b_open.setToolTip("Opens Manifolds & connections with this orbit")
        self.b_open.clicked.connect(self.open_connections)
        self.form.addWidget(self.b_open)
        self.finish()

        self.scene = Scene3D()
        self.text = self.live_text(lesson=True)
        self.plot = plot2d("", "", "")
        self.slider, self.label, self.play = QtWidgets.QSlider(QtCore.Qt.Horizontal), QtWidgets.QLabel(), _button("▶ Play")
        self.slider.setRange(0, len(STEPS) - 1 + FRAMES - 1)
        self.slider.setPageStep(1)
        self.slider.valueChanged.connect(self.draw)
        self.play.setCheckable(True)
        self.play.toggled.connect(self._play)
        steps = QtWidgets.QWidget()                             # the seven steps as buttons
        h = QtWidgets.QHBoxLayout(steps)
        h.setContentsMargins(6, 4, 6, 0)
        h.setSpacing(4)
        self.buttons = QtWidgets.QButtonGroup(self)
        for k, name in enumerate(STEPS):
            b = QtWidgets.QToolButton()
            b.setText(str(k + 1))
            b.setObjectName("step")
            b.setCheckable(True)
            b.setToolTip(name)
            b.setMinimumSize(30, 26)
            self.buttons.addButton(b, k)
            h.addWidget(b)
        self.buttons.idClicked.connect(lambda k: self.slider.setValue(self.frame_of(k)))
        h.addWidget(self.label, 1)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(6, 0, 10, 0)
        row.addWidget(self.play)
        row.addWidget(self.slider, 1)
        top = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(top)
        v.setContentsMargins(0, 0, 0, 4)
        v.addWidget(steps)
        v.addWidget(self.scene, 1)
        v.addLayout(row)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(top)
        left.addWidget(self.plot)
        left.setSizes([480, 260])
        self.tabs.addTab(left, "The manifold")
        self.tabs.tabBar().hide()
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._soon = QtCore.QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.setInterval(200)
        self._soon.timeout.connect(self.compute)
        self._ways()
        self.system.currentIndexChanged.connect(self._new_system)
        self.orbit.currentIndexChanged.connect(self._ways)
        for w, sig in ((self.system, "currentIndexChanged"), (self.orbit, "currentIndexChanged"), (self.size, "valueChanged"), (self.kind, "currentIndexChanged"),
                       (self.way, "currentIndexChanged"), (self.eps, "valueChanged")):
            getattr(w, sig).connect(lambda *_: self._soon.start() if self.isVisible() else None)

    # ---- inputs
    def _ways(self, *_):
        old = self.way.currentData()
        self.way.blockSignals(True)
        self.way.clear()
        for name, key in WAYS[self.orbit.currentText()[:2]]:
            self.way.addItem(name, key)
        self.way.setCurrentIndex(max(0, self.way.findData(old)))
        self.way.blockSignals(False)

    def _new_system(self, *_):
        L = CR3BP.system(self.system.currentData()).lstar
        self.eps.setValue(float(f"{min(100.0, 2.5e-5 * L):.1g}"))

    def inputs(self):
        return (self.system.currentData(), self.orbit.currentText(), self.size.value(), self.kind.currentData(), self.way.currentData(), self.eps.value())

    def unit_model(self):
        return None

    def compute(self):
        """Orbit and manifold for the inputs: a third of a second at most, so it runs here."""
        self._soon.stop()
        system, orbit, size, stable, realm, eps = self.inputs()
        try:
            m = CR3BP.system(system)
            po = ML.member(ML.family(m, *ML.split_name(orbit)), size / 100.0)
            self._b = MS.build(po, stable=stable, realm=realm, eps_km=eps)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
            self._b = None
            self.text.set_math(f"<p>No manifold for this orbit: {e}.</p>")
            self.note("Not computed", "warn")
            return
        self._key = self.inputs()
        self.note(f"λ = {self._b['multiplier']:,.1f}")
        self._shown = None
        self.draw()

    def showEvent(self, e):
        super().showEvent(e)
        if self._key != self.inputs():
            self.compute()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.play.setChecked(False)

    def theme_changed(self):
        self._shown = None
        if self._b is not None:
            self.draw()

    def open_connections(self):
        p = self.win.page["ConnectionsPage"]
        p.kind.setCurrentIndex(0)
        p.system.setCurrentIndex(p.system.findData(self.system.currentData()))
        p.orbit.setCurrentText(self.orbit.currentText())
        p.orbit_b.setCurrentText(self.orbit.currentText().replace("L1", "L0").replace("L2", "L1").replace("L0", "L2"))
        p.size.setValue(self.size.value())
        p.region.setCurrentIndex(0)
        self.win.show_page(p)

    # ---- steps
    @staticmethod
    def frame_of(step):
        """First position of the slider that belongs to a step (0 to 6)."""
        return step if step < 6 else 5 + FRAMES

    @staticmethod
    def step_at(frame):
        """(step, part of the growth shown)."""
        return (frame, 0.0) if frame < 5 else (5, (frame - 4) / FRAMES) if frame < 5 + FRAMES else (6, 1.0)

    def _play(self, on):
        self.play.setText("❚❚ Stop" if on else "▶ Play")
        if on:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self._timer.start(2500 if self.slider.value() < 5 else 120)
        else:
            self._timer.stop()

    def _tick(self):
        if self.slider.value() == self.slider.maximum():
            self.play.setChecked(False)
            return
        self.slider.setValue(self.slider.value() + 1)
        self._timer.setInterval(2500 if self.slider.value() < 5 else 120)

    # ---- drawing
    def draw(self, *_):
        b = self._b
        if b is None:
            return
        k, part = self.step_at(self.slider.value())
        self.buttons.button(k).setChecked(True)
        day = part * b["times_days"][-1]
        self.label.setText(STEPS[k] + (f": day {'-' if b['stable'] else ''}{day:.1f}" if k == 5 else ""))
        self._draw_scene(b, k, part)
        self._draw_plot(b, k, day)
        if (k, current_theme()) != getattr(self, "_shown", None):
            self._shown = (k, current_theme())
            self.text.set_math(step_html(b, k, current_theme()))

    def _draw_scene(self, b, k, part):
        s, o, m = self.scene, b["orbit"], b["orbit"].model
        color = BLUE if b["stable"] else RED
        X = o.states(500).x[:, :3]
        L = np.r_[np.asarray(m.lagrange_points()[self.orbit.currentText()[:2]], float)[:2], 0.0]
        size = float(np.ptp(X, axis=0).max())
        keep = self.slider.value() > 5 and getattr(self, "_camera_step", None) in (5, 6) and k in (5, 6)
        camera = dict(s.opts) if keep else None
        s.begin(size, grid=False)
        s.line(X, VIOLET, 3.0)
        s.points(L, (255, 90, 200), 7)
        s.label(L, self.orbit.currentText()[:2], (255, 150, 220))
        view = [X]
        at = b["points"][b["at"], :3]
        legend = [(VIOLET, "Orbit")]
        d = b["sign"] * b["directions"]
        if k <= 2:
            s.points(o.x0[:3], MARK, 11)
            legend.append((MARK, "Start of the period"))
            if k == 2:
                v = b["v"][:3] * b["sign"]
                s.line(np.array([o.x0[:3], o.x0[:3] + 0.35 * size * v]), color, 3.5)
                legend.append((color, "Position part of the eigenvector"))
                view.append(o.x0[None, :3] + 0.35 * size * v)
        elif k in (3, 4):
            arrows = [np.array([p[:3], p[:3] + 0.22 * size * q[:3]]) for p, q in zip(b["points"], d)]
            s.lines(arrows, color, 1.6, 0.9)
            s.points(at, MARK, 11)
            s.line(arrows[b["at"]], MARK, 3.0)
            legend += [(color, "Direction at each point" + (" (ε enlarged)" if k == 4 else "")), (MARK, "Point of the text")]
            view.append(np.vstack(arrows))
        else:
            n = b["arcs"].shape[1]
            last = max(2, int(round(part * (n - 1))) + 1)
            arcs = b["arcs"][:, :last, :3]
            s.lines([a[np.isfinite(a[:, 0])] for a in arcs], color, 1.2, 0.55)
            ends = np.array([a[np.isfinite(a[:, 0])][-1] for a in arcs])
            if k == 5:
                s.points(ends, GOLD, 5)
                legend.append((GOLD, "Where they are now"))
            else:
                hit = b["crossing"][np.isfinite(b["crossing"][:, 0])]
                s.points(hit[:, :3], GOLD, 6)
                legend.append((GOLD, "On the section"))
            legend.insert(1, (color, "Trajectories of the manifold"))
            body, i = (m.primaries[1], 1) if b["realm"] == "secondary" else (m.primaries[0], 0)
            center = m.primary_positions()[i]
            A = b["arcs"][..., :3]
            near = float(np.nanmin(np.linalg.norm(A - center, axis=2)))
            true = K.RADIUS.get(body, 1737.0) / m.lstar
            r = max(true, min(0.045 * size + 0.02, 0.7 * near))
            if b["realm"] != "outside":
                s.body(body, center, r)
                s.label(center + [0, 0, 1.3 * r], body.replace("_BARYCENTER", "").title())
                view.append(center + 0.3 * size * np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]]))   # room for the name
            view.append(A[np.isfinite(A[..., 0])])
        s.set_legend(legend)
        s.fit(np.vstack(view))
        if keep:
            s.opts["center"] = camera["center"]
            s.setCameraPosition(distance=camera["distance"], elevation=camera["elevation"], azimuth=camera["azimuth"])
        self._camera_step = k

    def _draw_plot(self, b, k, day):
        p = self.plot
        p.clear()
        p.addLegend(offset=(-10, 10))
        it = p.getPlotItem()
        color = BLUE if b["stable"] else RED
        o, m = b["orbit"], b["orbit"].model
        it.setLogMode(x=False, y=False)
        p.setAspectLocked(False)
        it.getAxis("bottom").setTicks(None)

        def names(title, x, y):
            it.setTitle(title)
            it.setLabel("bottom", x)
            it.setLabel("left", y)
        if k == 0:
            names("The orbit from above", "x [LU]", "y [LU]")
            p.setAspectLocked(True)
            X = o.states(400).x
            p.plot(X[:, 0], X[:, 1], pen=pen(VIOLET, 2.2), name="Orbit")
            p.plot([o.x0[0]], [o.x0[1]], pen=None, symbol="o", symbolSize=10, symbolBrush=MARK, name="Initial state")
        elif k in (1, 2):
            names("Where a deviation of 1 km goes", "time [days]", "log₁₀ of its size [km]")
            t = b["growth_days"]
            for j, (name, g) in enumerate(b["growth"].items()):
                if name.startswith("any"):
                    p.plot(t, np.log10(g), pen=pen(SLATE, 1.6), name="Directions at random" if name == "any 1" else None)
                elif k == 2:
                    p.plot(t, np.log10(g), pen=pen(RED if name == "unstable" else BLUE, 2.4), name=f"Along the {name} direction")
            if k == 2:
                T = o.period * m.tstar / 86400.0
                y = np.log10(abs(b["multiplier"])) * np.arange(4)
                p.plot(np.arange(4) * T, y, pen=None, symbol="o", symbolSize=9, symbolBrush=GOLD, name="λ, λ², λ³")
                p.plot(np.arange(4) * T, -y, pen=None, symbol="o", symbolSize=9, symbolBrush=GOLD)
        elif k == 3:
            names("Growth along the orbit, before scaling", "time / period", "log₁₀ of the length")
            n = len(b["growth_days"]) // 3
            g = np.log10(b["growth"]["stable" if b["stable"] else "unstable"][:n])
            p.plot(np.linspace(0, 1, n), g, pen=pen(color, 2.4), name="Length of the position part")
            p.plot([b["phases"][b["at"]]], [np.log10(np.linalg.norm(b["carried"][:3]))], pen=None, symbol="o", symbolSize=10, symbolBrush=MARK, name="Point of the text")
        elif k == 4:
            names("Error of the straight line", "log₁₀ of the offset [km]", "log₁₀ of error / offset")
            p.plot(np.log10(b["offsets_km"]), np.log10(b["offset_error"]), pen=pen(color, 2.0), symbol="o", symbolSize=9, symbolBrush=color, name="After one period")
            p.plot([np.log10(b["eps_km"])] * 2, [np.log10(b["offset_error"].min()), 0.0], pen=pen(GOLD, 1.6, "dash"), name="Offset used")
        elif k == 5:
            names("Distance from the orbit", "time [days]", "log₁₀ of the distance [km]")
            t = b["times_days"]
            first = True
            for a in b["away_km"]:
                ok = np.isfinite(a) & (a > 0)
                if ok.any():
                    p.plot(t[ok], np.log10(a[ok]), pen=pen(color, 1.0), name="Some of the trajectories" if first else None)
                    first = False
            T = o.period * m.tstar / 86400.0
            top = np.log10(np.nanmax(b["away_km"]))
            line = np.log10(b["eps_km"]) + t / T * np.log10(abs(b["multiplier"]))
            p.plot(t[line < top], line[line < top], pen=pen(GOLD, 2.0, "dash"), name="ε λ^(t/T)")
            p.plot([day, day], [np.log10(b["eps_km"]) - 0.5, top], pen=pen(MARK, 1.4), name="Now")
        else:
            planar, x = b["planar"], b["crossing"]
            c = ((1, 4) if planar else (1, 2)) if b["realm"] == "secondary" else ((0, 3) if planar else (0, 2))
            lab = ("x [LU]", "y [LU]", "z [LU]", "ẋ [LU/TU]", "ẏ [LU/TU]")
            names(f"On the section {b['section'].replace('mu', 'μ').replace('-', '−')}", lab[c[0]], lab[c[1]])
            ok = np.isfinite(x[:, 0])
            if ok.any():
                q = np.vstack([x[ok], x[ok][:1]])
                p.plot(q[:, c[0]], q[:, c[1]], pen=pen(color, 1.4), symbol="o", symbolSize=5, symbolBrush=GOLD, symbolPen=None, name="One point per trajectory")
        p.autoRange()
