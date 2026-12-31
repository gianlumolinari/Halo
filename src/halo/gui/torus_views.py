"""The four views of the Tori tab: one trajectory on a torus in space, in phase space, by its two angles and in a Poincaré section.

They share one clock, the time in units of T. The views are those of the other pages (Scene3D and plot2d), with the same colours.
"""
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import constants as K
from .common import _button
from .theme import FlowLayout
from .views import Scene3D, pen, plot2d

GOLD, CYAN, SLATE, WHITE, CORAL = (255, 205, 86), (78, 196, 255), (148, 163, 184), (255, 255, 255), (255, 110, 100)
TAU = 2 * np.pi
NAMES = ("x", "y", "z", "ẋ", "ẏ", "ż")
SECTIONS = ("Every T", "y = 0, upwards", "Mean y, upwards")
SPEEDS = (("0.1 T/s", 0.1), ("0.5 T/s", 0.5), ("1 T/s", 1.0), ("4 T/s", 4.0))


def donut(a, b):
    """The point with the angles a (along) and b (around) on a torus of revolution."""
    a, b = np.broadcast_arrays(a, b)
    r = 1 + 0.39 * np.cos(b)
    return np.stack([r * np.cos(a), r * np.sin(a), 0.39 * np.sin(b)], axis=-1)


class _View(QtWidgets.QWidget):
    """A title, some controls beside it and the picture below."""

    def __init__(self, title, picture, controls=()):
        super().__init__()
        label, self.numbers = QtWidgets.QLabel(title), QtWidgets.QLabel()
        label.setObjectName("section")
        self.head = QtWidgets.QWidget()
        self.head.setFixedHeight(40)                            # the same with and without controls
        row = QtWidgets.QHBoxLayout(self.head)
        row.setContentsMargins(8, 2, 6, 2)
        row.setSpacing(4)
        row.addWidget(label)
        row.addSpacing(10)
        row.addWidget(self.numbers)
        row.addStretch(1)
        for w in controls:
            row.addWidget(w)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.head)
        lay.addWidget(picture, 1)


class SpaceView(_View):
    """The torus in 3D. kind: 0 positions, 1 three coordinates of the state, 2 the two angles on a torus of revolution."""

    def __init__(self, lab, kind):
        self.lab, self.kind, self.scene = lab, kind, Scene3D()
        self.scene.setMinimumSize(240, 190)
        self.axes, self.chosen, self.boxes, controls = [0, 1, 2], False, [], []
        if kind == 1:
            for i in range(3):
                w = QtWidgets.QComboBox()
                w.addItems(NAMES)
                w.setToolTip("Coordinate in the rotating frame; each axis has its own scale")
                w.currentIndexChanged.connect(lambda k, j=i: self._axis_chosen(j, k))
                self.boxes.append(w)
            controls = list(self.boxes)
        if kind:
            self.scene.setBackgroundColor((0, 0, 0))            # as behind the stars
            self.scene.set_view_bar_visible(False)              # its planes are those of x, y and z
            b = _button("Reset")
            b.setToolTip("The first direction of view")
            b.clicked.connect(self.reset)
            controls.append(b)
        super().__init__(("In space, rotating frame", "In phase space", "By its two angles")[kind], self.scene, controls)
        self.clear()

    def clear(self):
        self.path = None
        self.scene.begin(extent=1.0, grid=False, stars=self.kind == 0)

    def reset(self):
        if self.path is not None:
            self.scene.setCameraPosition(elevation=32, azimuth=-62)
            self.scene.fit(self._all)

    # ---- the axes of the phase space
    def _axis_chosen(self, j, k):
        self.chosen = True
        if k in self.axes:                                      # the coordinate was on another axis: they change places
            self.axes[self.axes.index(k)] = self.axes[j]
        self.axes[j] = k
        self.set_axes(self.axes)

    def set_axes(self, axes):
        self.axes = list(axes)
        for w, k in zip(self.boxes, self.axes):
            with QtCore.QSignalBlocker(w):
                w.setCurrentIndex(k)
        if self.lab.result is not None:
            self.prepare()
            self.refresh()

    # ---- drawing
    def place(self, states, time):
        if self.kind == 2:
            return donut(self.lab.theta[0] + TAU * time, self.lab.theta[1] + self.lab.rho * time)
        x = np.asarray(states)[..., self.axes]
        return x if self.kind == 0 else (x - self.middle) / self.scale

    def prepare(self):
        """What does not change with the time."""
        lab, s = self.lab, self.scene
        r, m = lab.result, lab.result["orbit"].model
        if self.kind == 2:
            t = np.linspace(0, TAU, 97)
            rings, flow = [donut(a, t) for a in np.arange(32) * TAU / 32], [donut(t, b) for b in np.arange(16) * TAU / 16]
        else:
            q = r["mesh6"][..., self.axes]
            self.middle = (q.max((0, 1)) + q.min((0, 1))) / 2
            self.scale = np.maximum(np.ptp(q, axis=(0, 1)) / 2, 1e-11)
            q = self.place(r["mesh6"], 0.0)
            rings, flow = [np.vstack([c, c[:1]]) for c in q[::max(1, len(q) // 32)]], list(np.swapaxes(q, 0, 1)[::3])
        self.clear()
        self.path = self.place(lab.path, np.arange(len(lab.path)) / lab.steps)
        self.mesh = [s.lines(rings, CYAN, 1.4, 0.45), s.lines(flow, CYAN, 1.2, 0.35)]
        self.parent = None
        self._all = np.vstack(rings)
        if self.kind == 0:
            self.parent = s.line(lab.parent, GOLD, 2.4)
            body = m.primaries[1]
            s.body(body, np.array([1.0 - m.mu, 0.0, 0.0]), K.RADIUS.get(body, 1737.0) / m.lstar)
        elif self.kind == 1:
            corner = np.full(3, -1.2)
            for j in range(3):
                end = corner + 0.55 * np.eye(3)[j]
                s.line(np.array([corner, end]), SLATE, 1.6)
                s.label(corner + 0.72 * np.eye(3)[j], NAMES[self.axes[j]], SLATE)
            self._all = np.vstack([self._all, corner, corner + 0.8 * np.eye(3)])
        two = self.path[:2]
        self.early, self.late = s.line(two, WHITE, 1.2, 0.35), s.line(two, WHITE, 2.4)
        self.marks, self.mark, self.head_dot = s.points(two[:1], CORAL, 6), s.points(two[:1], CORAL, 11), s.points(two[:1], WHITE, 9)
        for it in (self.marks, self.mark, self.head_dot):       # in their own colour, over the lines
            it.setGLOptions("translucent")
            it.setDepthValue(900)
        self.reset()

    def refresh(self):
        lab = self.lab
        if self.path is None:
            return
        for it in self.mesh:
            it.setVisible(lab.wire.isChecked())
        if self.parent is not None:
            self.parent.setVisible(lab.reference.isChecked())
        now = self.place(lab.state, lab.t)
        i = int(lab.t * lab.steps)
        j = max(0, i - lab.steps)
        self.late.setData(pos=np.vstack([self.path[j:i + 1], now]))
        self.early.setVisible(lab.history.isChecked() and j > 0)
        if j > 0:
            self.early.setData(pos=self.path[:j + 1])
        some = lab.marks.isChecked() and lab.index > 0
        for it in (self.marks, self.mark):
            it.setVisible(some)
        if some:
            hits = lab.samples[:lab.index]
            p = self.place(hits[:, 1:], hits[:, 0])
            self.marks.setData(pos=p)
            self.mark.setData(pos=p[-1:])
        self.head_dot.setData(pos=now[None])
        if self.kind == 2:
            a, b = np.degrees([lab.theta[0] + TAU * lab.t, lab.theta[1] + lab.rho * lab.t]) % 360
            self.numbers.setText(f"θ₀ {a:.0f}°   θ₁ {b:.0f}°")


class SectionView(_View):
    """The Poincaré section: the state after every T, or where the trajectory passes a plane upwards."""

    def __init__(self, lab):
        self.lab = lab
        self.plot = plot2d()
        self.plot.setMinimumSize(240, 190)
        self.plot.setToolTip("Click a point to go to its time")
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(SECTIONS)
        self.mode.setToolTip("At the times 0, T, 2T …, or where y grows through zero or through the mean y of the first curve")
        self.mode.currentIndexChanged.connect(lab.section_chosen)
        self.prev, self.next = _button("‹"), _button("›")
        for b, step, tip in ((self.prev, -1, "The point before"), (self.next, 1, "The next point")):
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, d=step: lab.visit(d))
        super().__init__("Poincaré section", self.plot, (self.mode, self.prev, self.next))
        self.clear()

    def clear(self):
        self.xy = None
        self.plot.clear()

    def _orbit_point(self, y, near):
        """Where the periodic orbit passes the plane upwards, the point nearest to the samples."""
        X = self.lab.result["orbit"].states(4001).x[:, :6]
        k = np.flatnonzero((X[:-1, 1] <= y) & (X[1:, 1] > y))
        if not len(k):
            return None
        P = X[k] + ((y - X[k, 1]) / (X[k + 1, 1] - X[k, 1]))[:, None] * (X[k + 1] - X[k])
        return P[np.argmin(np.linalg.norm(P - near, axis=1))]

    def flat(self, states):
        q = (np.atleast_2d(states)[:, self.axes] - self.zero[self.axes]) * self.unit[self.axes]
        return q[:, 0], q[:, 1]

    def prepare(self):
        lab, p = self.lab, self.plot
        self.clear()
        s, r = lab.samples[:, 1:], lab.result
        if not len(s):
            p.getPlotItem().setTitle("No upward crossings here: choose another section", color=(210, 215, 225), size="10pt")
            return
        p.getPlotItem().setTitle(None)
        m, every = r["orbit"].model, self.mode.currentIndex() == 0
        self.unit = np.r_[[m.lstar] * 3, [1000.0 * m.vstar] * 3]
        point = r.get("centre", r["orbit"].x0) if every else self._orbit_point(float(s[0, 1]), s.mean(0))
        self.zero = np.asarray(s.mean(0) if point is None else point, float)
        width = np.ptp(s, axis=0)
        curve = r["circle"].evaluate(np.linspace(0, TAU, 201)) if every else None
        if every:
            width = np.ptp(curve, axis=0)
            axes = sorted(np.argsort(width[:3])[-2:])
        else:
            axes = [2, 5] if width[2] > 1e-10 else [0, 3]      # a coordinate and its velocity: a closed curve
        if width[axes].min() < 1e-11:
            axes = sorted(np.argsort(width)[-2:])
        self.axes = [int(k) for k in axes]
        for side, k in zip(("bottom", "left"), self.axes):
            p.setLabel(side, f"{NAMES[k]} from the orbit [{'km' if k < 3 else 'm/s'}]")
        p.setAspectLocked(max(self.axes) < 3)
        self.xy = self.flat(s)
        seen = [self.xy]
        if every:
            seen += [self.flat(curve), self.flat(np.vstack([r["linear"], r["linear"][:1]]))]
            p.plot(*seen[2], pen=pen(SLATE, 1.2, "dash"))
            p.plot(*seen[1], pen=pen(CYAN, 2.0))
        dots = dict(pen=None, symbol="o", symbolPen=None)
        if point is not None:
            seen.append(self.flat(point))
            p.plot(*seen[-1], symbolSize=9, symbolBrush=GOLD, **dots)
        p.plot(*self.xy, symbolSize=4, symbolBrush=(*SLATE, 130), **dots)
        self.past, self.now = p.plot(symbolSize=6, symbolBrush=CORAL, **dots), p.plot(symbolSize=12, symbolBrush=CORAL, **dots)
        x, y = (np.concatenate(q) for q in zip(*seen))
        p.setRange(xRange=(x.min(), x.max()), yRange=(y.min(), y.max()), padding=0.08)

    def refresh(self):
        if self.xy is not None:
            k = self.lab.index
            self.past.setData(self.xy[0][:k], self.xy[1][:k])
            self.now.setData(self.xy[0][max(k - 1, 0):k], self.xy[1][max(k - 1, 0):k])

    def _clicked(self, e):
        q = self.plot.getViewBox().mapSceneToView(e.scenePos())
        self.pick(q.x(), q.y())

    def pick(self, x, y):
        """Go to the time of the point at (x, y), at most 15 pixels away."""
        if self.xy is not None:
            dx, dy = self.plot.getViewBox().viewPixelSize()
            far = np.hypot((self.xy[0] - x) / dx, (self.xy[1] - y) / dy)
            if far.min() < 15:
                self.lab.jump(self.lab.samples[far.argmin(), 0])


class TorusLab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(320)
        self.columns = 0
        self.result, self.t, self.steps, self.limit, self.index, self.at_sample = None, 0.0, 1, 0, 0, False
        self.play = _button("▶ Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._play)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(lambda v: self.jump(v / self.steps))
        self.speed = QtWidgets.QComboBox()
        for name, v in SPEEDS:
            self.speed.addItem(name, v)
        self.speed.setCurrentIndex(1)
        self.label = QtWidgets.QLabel()
        self.label.setMinimumWidth(150)
        self.wire, self.reference, self.history, self.marks = (QtWidgets.QCheckBox(s) for s in ("Torus", "Periodic orbit", "Earlier revolutions", "Section points"))
        self.panels, self.cut = [SpaceView(self, k) for k in range(3)], SectionView(self)
        self.grid = QtWidgets.QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
        self.bar = QtWidgets.QWidget()
        rows = QtWidgets.QVBoxLayout(self.bar)
        rows.setContentsMargins(6, 0, 10, 2)
        rows.setSpacing(4)
        first, second = QtWidgets.QHBoxLayout(), FlowLayout(hspacing=8, vspacing=4)
        first.addWidget(self.slider, 1)
        first.addWidget(self.label)
        back, on = _button("− T"), _button("+ T")
        back.clicked.connect(lambda: self.jump(self.t - 1))
        on.clicked.connect(lambda: self.jump(self.t + 1))
        for w in (self.play, back, on, self.speed):
            second.addWidget(w)
        for w, colour in ((self.wire, CYAN), (self.reference, GOLD), (self.history, WHITE), (self.marks, CORAL)):
            square = QtGui.QPixmap(10, 10)                      # the colours, as in the legends of the other views
            square.fill(QtGui.QColor(*colour))
            painter = QtGui.QPainter(square)
            painter.setPen(QtGui.QColor(128, 140, 160))              # an outline, so that white is seen on a light background
            painter.drawRect(0, 0, 9, 9)
            painter.end()
            w.setIcon(QtGui.QIcon(square))
            w.setChecked(True)
            w.toggled.connect(self.refresh)
            second.addWidget(w)
        rows.addLayout(first)
        rows.addLayout(second)
        self._arrange(2)
        self.timer, self.clock = QtCore.QTimer(self), QtCore.QElapsedTimer()
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)
        self.clear()

    def _arrange(self, columns):
        """Two views side by side, or all below each other with the controls under the first one."""
        if columns == self.columns:
            return
        self.columns = columns
        places = [(0, 0), (0, 1), (1, 0), (1, 1)] if columns == 2 else [(0, 0), (2, 0), (3, 0), (4, 0)]
        for v, (i, j) in zip((*self.panels, self.cut), places):
            self.grid.addWidget(v, i, j)
            v.setMinimumHeight(0 if columns == 2 else 300)
        self.grid.addWidget(self.bar, 2 if columns == 2 else 1, 0, 1, columns)
        for i in range(5):
            self.grid.setRowStretch(i, int((i, 0) in places))
        for j in range(2):
            self.grid.setColumnStretch(j, int(j < columns))
        self.setMinimumHeight(520 if columns == 2 else 1330)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._arrange(2 if self.width() >= 640 else 1)

    def clear(self):
        self.play.setChecked(False)
        self.result = None
        self.label.clear()
        self.setEnabled(False)
        for v in (*self.panels, self.cut):
            v.clear()

    def load(self, r):
        self.play.setChecked(False)
        self.result, self.rho, self.theta = r, r["circle"].rho, r.get("theta", (0.0, 0.0))
        self.days = r["circle"].T * r["orbit"].model.tstar / K.DAY
        self.limit, self.steps = r["track6"].shape[:2]
        self.path = np.vstack([r["track6"].reshape(-1, 6), r["crossings"][-1]])
        self.parent = r["orbit"].states(401).x[:, :3]
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setRange(0, self.limit * self.steps)
            self.slider.setPageStep(self.steps)
        self.setEnabled(True)
        self.t = min(6.0, float(self.limit))
        if not self.panels[1].chosen:                           # a planar orbit has no ż
            self.panels[1].axes = [0, 1, 3] if np.ptp(self.path[:, 5]) < 1e-10 else [0, 3, 5]
            for w, k in zip(self.panels[1].boxes, self.panels[1].axes):
                with QtCore.QSignalBlocker(w):
                    w.setCurrentIndex(k)
        for v in self.panels:
            v.prepare()
        self.section_chosen()

    def theme_changed(self):
        if self.result is not None:
            self.cut.prepare()
            self.cut.refresh()

    # ---- the clock
    def section_chosen(self, *_):
        if self.result is None:
            return
        self.play.setChecked(False)
        r = self.result
        self.samples = (np.column_stack((np.arange(self.limit + 1), r["crossings"])), r["plane_hits"], r["local_hits"])[self.cut.mode.currentIndex()]
        self.cut.prepare()
        self.seek(self.t)

    def visit(self, step):
        """To the next point of the section, or to the one before."""
        i = self.index if step > 0 else self.index - 1 - int(self.at_sample)
        if 0 <= i < len(self.samples):
            self.jump(self.samples[i, 0])

    def jump(self, t):
        self.play.setChecked(False)
        self.seek(t)

    def seek(self, t):
        if self.result is None:
            return
        self.t = float(np.clip(t, 0, self.limit))
        self.index = int(np.searchsorted(self.samples[:, 0], self.t + 1e-10, side="right"))
        self.at_sample = bool(self.index and abs(self.t - self.samples[self.index - 1, 0]) < 1e-10)
        self.cut.next.setEnabled(self.index < len(self.samples))
        self.cut.prev.setEnabled(self.index > int(self.at_sample))
        u = self.t * self.steps
        i = int(u)
        if self.at_sample:
            self.state = self.samples[self.index - 1, 1:]
        else:
            self.state = self.path[i] + (u - i) * (self.path[min(i + 1, len(self.path) - 1)] - self.path[i])
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setValue(round(u))
        self.label.setText(f"{self.t:.3f} T   {self.t * self.days:.2f} days")
        self.refresh()

    def refresh(self, *_):
        if self.result is not None:
            for v in (*self.panels, self.cut):
                v.refresh()

    def _play(self, on):
        self.play.setText("❚❚ Stop" if on else "▶ Play")
        if on:
            if self.t >= self.limit:
                self.seek(0)
            self.clock.start()
            self.timer.start()
        else:
            self.timer.stop()

    def _tick(self):
        self.seek(self.t + min(self.clock.restart(), 150) * self.speed.currentData() / 1000)
        if self.t >= self.limit:
            self.play.setChecked(False)
