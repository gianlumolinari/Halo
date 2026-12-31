"""Page: from one set of axes to another, one rotation at a time, with every step in symbols and in numbers.

The derivations are in frames_text.py."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import rotations as R
from .. import spice, synodic
from .common import Page, _button, _date_edit, _group, _spin
from .frames_text import date_html, inverse_html, lesson_html, number, numbers, read_matrix  # noqa: F401  (number, numbers: other pages)
from .tex import MathView
from .theme import current_theme
from .views import Scene3D

AXES = ((255, 110, 100), (74, 222, 128), (90, 170, 255))                  # x, y, z of the turning axes
OLD, ARC, VECTOR = (150, 162, 184), (255, 205, 86), (240, 244, 252)


DATE = R.Case("date", "Synodic frames, on a date", "", [R.Turn(3, "Ω"), R.Turn(1, "i"), R.Turn(3, "u")], [0, 0, 0], [(0, 360), (0, 180), (0, 360)],
              ("", ""), (1.12, 0.03, -0.05), "LU", (0.01, 0.17, 0.02))
PLANET = {"MARS_BARYCENTER": "MARS", "JUPITER_BARYCENTER": "JUPITER"}


# ------------------------------------------------------------------ page
class FramesPage(Page):
    FLOATING = False
    title = "Frames and rotations"
    summary = "Direction cosine matrices as products of elementary rotations, in symbolic form and with numerical values."

    def __init__(self, win):
        super().__init__(win, controls_width=(280, 340))
        self.which = QtWidgets.QComboBox()
        for c in R.CASES:
            if c.key == "euler":
                self.which.addItem(DATE.title, DATE.key)
            self.which.addItem(c.title, c.key)
        self.order = QtWidgets.QComboBox()
        for axes in R.EULER_SEQUENCES:
            self.order.addItem("-".join(axes), axes)
        self.order.setCurrentIndex(self.order.findData("321"))
        self.old, self.new = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for box, start in ((self.old, "EM"), (self.new, "SE")):
            for f in synodic.FRAMES.values():
                box.addItem(f.name, f.key)
            box.setCurrentIndex(box.findData(start))
        self.date = _date_edit("2028-03-01")
        self.swap = _button("⇄ Swap")
        self.swap.setToolTip("Inverse transformation: the result becomes the initial state")
        group = _group("Change of axes", [self.which, ("Order", self.order), ("From", self.old), ("To", self.new), ("Date", self.date), self.swap])
        self.rows = group.layout()
        self.form.addWidget(group)
        self._from, self._exact, self._conv = "EM", None, None

        self.angle_rows = []
        box = QtWidgets.QGroupBox("Angles")
        grid = QtWidgets.QGridLayout(box)
        for k in range(3):
            lab, sl, sp = QtWidgets.QLabel(), QtWidgets.QSlider(QtCore.Qt.Horizontal), _spin(0, -360, 360, 1.0, 4, "°")
            sl.setRange(-3600, 3600)
            sl.valueChanged.connect(lambda v, k=k: self._slid(k, v))
            sp.valueChanged.connect(lambda v, k=k: self._typed(k, v))
            for j, w in enumerate((lab, sl, sp)):
                grid.addWidget(w, k, j)
            self.angle_rows.append((lab, sl, sp))
        grid.setColumnStretch(1, 1)
        self.form.addWidget(box)
        self.angle_box = box
        self.vec = [_spin(0, -1e9, 1e9, 1.0, 6) for _ in range(3)]
        self.vel = [_spin(0, -1e3, 1e3, 0.1, 6) for _ in range(3)]
        self.vec_box = _group("Position", [(q, w) for q, w in zip("xyz", self.vec)])
        self.vel_box = _group("Velocity", [(f"v{q}", w) for q, w in zip("xyz", self.vel)])
        self.form.addWidget(self.vec_box)
        self.form.addWidget(self.vel_box)
        for w in self.vec + self.vel:
            w.valueChanged.connect(self.refresh)
        self.finish()

        self.scene = Scene3D()
        self.text = self.live_text(self.scene, lesson=True)
        self.play = _button("▶ Rotate the axes", primary=True)
        self.play.setCheckable(True)
        self.play.toggled.connect(self._play)
        self.time = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.time.valueChanged.connect(self.draw)
        self.now = QtWidgets.QLabel()
        self.now.setMinimumWidth(190)
        row = QtWidgets.QHBoxLayout()
        for w, s in ((self.play, 0), (self.time, 1), (self.now, 0)):
            row.addWidget(w, s)
        left = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(left)
        v.setContentsMargins(0, 0, 0, 4)
        v.addWidget(self.scene, 1)
        v.addLayout(row)
        body = self.lesson_tab = left
        self.tabs.addTab(body, "Change of axes")

        inv = QtWidgets.QWidget()
        g = QtWidgets.QVBoxLayout(inv)
        g.addWidget(QtWidgets.QLabel("Paste a direction cosine matrix, nine numbers row by row (NumPy and MATLAB text both work):"))
        self.paste = QtWidgets.QPlainTextEdit()
        self.paste.setMaximumHeight(92)
        self.paste.textChanged.connect(self._read)
        bar = QtWidgets.QHBoxLayout()
        take = _button("Take the matrix of the first tab")
        take.clicked.connect(self.take)
        bar.addWidget(take)
        bar.addStretch(1)
        self.answer = MathView()
        g.addWidget(self.paste)
        g.addLayout(bar)
        g.addWidget(self.answer, 1)
        self.tabs.addTab(inv, "Angles from a matrix")
        self.tabs.currentChanged.connect(lambda *_: self.controls_scroll.setVisible(self.tabs.shown() is body))

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self.which.currentIndexChanged.connect(self._case_changed)
        self.order.currentIndexChanged.connect(self._order_changed)
        self.old.currentIndexChanged.connect(self._from_changed)
        self.new.currentIndexChanged.connect(self._to_changed)
        self.date.dateChanged.connect(self._to_changed)
        self.swap.clicked.connect(self._swap)
        self._case_changed()

    # ---- inputs
    def case(self):
        key = self.which.currentData()
        return DATE if key == "date" else R.case(key)

    def sequence(self):
        c = self.case()
        if c.key == "date":
            return R.Sequence([t for t, _a in self._turns()])
        return R.Sequence.of(self.order.currentData(), "αβγ") if c.key == "euler" else R.Sequence(c.turns)

    def angles(self):
        if self.case().key == "date":
            return np.array([a for _t, a in self._turns()])
        return np.radians([sp.value() for _l, _s, sp in self.angle_rows[:len(self.sequence().turns)]])

    # ---- synodic and inertial frames on a date
    def et(self):
        return spice.utc2et(self.date.date().toString("yyyy-MM-dd"))

    def state(self):
        """The state in the boxes. After a change of frame, the full digits of what they show."""
        shown = np.r_[self.vector(), self.velocity()]
        return self._exact[1] if self._exact is not None and np.array_equal(shown, self._exact[0]) else shown

    def conversion(self):
        x, key = self.state(), (self.date.date().toString("yyyy-MM-dd"), self.old.currentData(), self.new.currentData())
        if self._conv is None or self._conv[0] != key or not np.array_equal(self._conv[1], x):
            self._conv = key, x, synodic.conversion(x, self.et(), key[1], key[2])
        return self._conv[2]

    def _turns(self):
        """[(turn, angle)] from the old to the new axes; turns by nothing are left out."""
        c = self.conversion()
        if not (c.old.synodic or c.new.synodic) and c.old.axes != c.new.axes:                 # equator and ecliptic: one turn
            return [(R.Turn(1, "ε", sign=1 if c.new.axes == "ECLIPJ2000" else -1), R.OBLIQUITY)]
        a = np.array(R.euler_angles(c.C, "313")[:3])
        a[[0, 2]] %= 2 * np.pi
        some = [(t, q) for t, q in zip(DATE.turns, a) if 1e-9 < q < 2 * np.pi - 1e-9]
        return some or [(DATE.turns[0], 0.0)]

    def _units(self, synodic_units):
        """Digits, steps and titles of the boxes of the state."""
        dist, vel = ("LU", "LU/TU") if synodic_units else ("km", "km/s")
        for w in self.vec + self.vel:
            w.setDecimals(9 if synodic_units or w in self.vel else 6)
            w.setSingleStep(0.01 if synodic_units else 0.1 if w in self.vel else 1000.0)
        self.vec_box.setTitle(f"Position in the first frame [{dist}]")
        self.vel_box.setTitle(f"Velocity in the first frame [{vel}]")

    def _put(self, x):
        for w in self.vec + self.vel:
            w.blockSignals(True)
        self._units(synodic.frame(self._from).synodic)
        for w, q in zip(self.vec + self.vel, x):
            w.setValue(q)
            w.blockSignals(False)
        self._exact = np.r_[self.vector(), self.velocity()], np.array(x, float)

    def _from_changed(self, *_):
        """Another first frame: the spacecraft stays where it is, its numbers change."""
        if self.case().key == "date":
            x = synodic.convert(self.state(), self.et(), self._from, self.old.currentData())
            self._from = self.old.currentData()
            self._put(x)
            self._to_changed()

    def _to_changed(self, *_):
        if self.case().key == "date":
            self._rewind()
            self.refresh()

    def _swap(self):
        x, old, new = self.conversion().result, self.old.currentData(), self.new.currentData()
        for box, key in ((self.old, new), (self.new, old)):
            box.blockSignals(True)
            box.setCurrentIndex(box.findData(key))
            box.blockSignals(False)
        self._from = new
        self._put(x)
        self._to_changed()

    def _rewind(self):
        self.time.blockSignals(True)
        self.time.setRange(0, 100 * len(self.sequence().turns))
        self.time.setValue(self.time.maximum())
        self.time.blockSignals(False)

    def vector(self):
        return np.array([w.value() for w in self.vec])

    def velocity(self):
        return np.array([w.value() for w in self.vel])

    def matrix(self):
        return self.sequence().matrix(self.angles())

    def _case_changed(self, *_):
        c, date = self.case(), self.case().key == "date"
        self.rows.setRowVisible(self.order, c.key == "euler")
        for w in (self.old, self.new, self.date, self.swap):
            self.rows.setRowVisible(w, date)
        self.angle_box.setVisible(not date)
        s = R.Sequence(DATE.turns) if date else self.sequence()
        for k, (lab, sl, sp) in enumerate(self.angle_rows):
            on = k < len(s.turns)
            for w in (lab, sl, sp):
                w.setVisible(on)
            if on:
                lo, hi = c.ranges[k]
                lab.setText(s.turns[k].name)
                for w in (sl, sp):
                    w.blockSignals(True)
                sl.setRange(int(lo * 10), int(hi * 10))
                sp.setRange(lo, hi)
                sp.setValue(c.angles[k])
                sl.setValue(int(round(c.angles[k] * 10)))
                for w in (sl, sp):
                    w.blockSignals(False)
        for boxes, values in ((self.vec, c.vector), (self.vel, c.velocity or (0, 0, 0))):
            for w, x in zip(boxes, values):
                w.blockSignals(True)
                w.setDecimals(6)
                w.setSingleStep(1.0 if boxes is self.vec else 0.1)
                w.setValue(x)
                w.blockSignals(False)
        self._exact = None
        if date:
            self._from = self.old.currentData()
            self._put(c.vector + c.velocity if self._from == "EM" else synodic.convert(c.vector + c.velocity, self.et(), "EM", self._from))
        elif c.unit == "LU":
            self._units(True)
        else:
            self.vec_box.setTitle(("Position" if c.velocity else "A vector") + " in the old axes" + (f" [{c.unit}]" if c.unit else ""))
            self.vel_box.setTitle("Velocity in the old axes [km/s]")
        self.vel_box.setVisible(c.velocity is not None)
        self._rewind()
        self.scene.setCameraPosition(elevation=24, azimuth=28 if c.key != "euler" else 38)
        self.refresh()

    def _order_changed(self, *_):
        self.refresh()

    def _slid(self, k, v):
        self.angle_rows[k][2].setValue(v / 10)

    def _typed(self, k, v):
        sl = self.angle_rows[k][1]
        sl.blockSignals(True)
        sl.setValue(int(round(v * 10)))
        sl.blockSignals(False)
        self.refresh()

    def _play(self, on):
        self.play.setText("❚❚ Pause" if on else "▶ Rotate the axes")
        if on:
            if self.time.value() >= self.time.maximum():
                self.time.setValue(0)
            self._timer.start()
        else:
            self._timer.stop()

    def _tick(self):
        if not self.isVisible():
            return
        self.time.setValue(self.time.value() + 1)
        if self.time.value() >= self.time.maximum():
            self.play.setChecked(False)

    # ---- output
    def theme_changed(self):
        self.refresh()
        self._read()

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()

    def refresh(self, *_):
        c = self.case()
        day, seq, ang, r, v = self.date.date().toString("yyyy-MM-dd"), self.sequence(), self.angles(), self.vector(), self.velocity()
        conv = self.conversion() if c.key == "date" else None
        self.text.set_math(lambda: date_html(conv, day, current_theme()) if conv is not None else lesson_html(c, seq, ang, r, v, current_theme()))
        self.draw()

    def _state(self):
        """(turn being made, its part in 0…1, the axes now as rows in the old axes, the axes before this turn)."""
        s, a = self.sequence(), self.angles()
        t = self.time.value() / 100.0
        k = min(int(t), len(s.turns) - 1)
        part = t - k
        before = s.steps(a)[k - 1][2] if k else np.eye(3)
        return k, part, R.elementary(s.turns[k].axis, part * s.turns[k].full(a[k])) @ before, before

    def draw(self, *_):
        c, s = self.case(), self.sequence()
        k, part, now, before = self._state()
        sc = self.scene
        camera = {q: sc.opts[q] for q in ("elevation", "azimuth")}
        sc.begin(extent=1.0, grid=False, stars=False)
        sc.setCameraPosition(**camera)
        at = self._context(c)
        old, new = ("X", "Y", "Z"), ("x", "y", "z")
        if c.key in ("perifocal", "rsw", "enu") and k == len(s.turns) - 1 and part > 0.999:
            new = {"perifocal": "PQW", "rsw": "RSW", "enu": "ENU"}[c.key]
        for j in range(3):
            e = np.eye(3)[j]
            sc.line([at, at + 1.15 * e], OLD, 1.4, 0.75)
            sc.label(at + 1.24 * e, old[j], OLD)
            sc.line([at, at + 0.95 * now[j]], AXES[j], 4.0)
            sc.points([at + 0.95 * now[j]], AXES[j], 9)
            sc.label(at + 1.06 * now[j], new[j], AXES[j])
        # the arc of this turn, drawn by an axis perpendicular to the one that stands still
        turn, full = s.turns[k], s.turns[k].full(self.angles()[k])
        j = {3: 0, 1: 1, 2: 2}[turn.axis]
        sweep = np.array([at + 0.62 * (R.elementary(turn.axis, u * full) @ before)[j] for u in np.linspace(0, 1, 80)])
        sc.line(sweep, ARC, 1.4, 0.45)
        n = max(2, int(80 * part))
        sc.line(sweep[:n], ARC, 3.0)
        name = turn.label()[turn.label().index("(") + 1:-1]
        sc.label(at + 1.16 * (sweep[40] - at), name, ARC)
        sc.line([at - 1.1 * now[turn.axis - 1], at + 1.1 * now[turn.axis - 1]], AXES[turn.axis - 1], 1.2, 0.5)
        r = self.vector()
        if c.key in ("perifocal", "earthfixed", "enu", "euler") and np.linalg.norm(r) > 0:
            tip = at + 0.8 * r / np.linalg.norm(r)
            sc.line([at, tip], VECTOR, 2.4)
            sc.points([tip], VECTOR, 8)
            sc.label(tip + 0.06, "r", VECTOR)
        size = 1.3
        corners = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float) * 0.72 * size
        sc.fit(corners + 0.5 * at, margin=0.95)
        self.now.setText(f"{turn.label()}: {np.degrees(part * full):.1f}° of {np.degrees(full):.1f}°")

    def _context(self, c):
        """What the axes belong to; returns the point where they are drawn."""
        sc, a, zero = self.scene, self.angles(), np.zeros(3)
        u = np.linspace(0, 2 * np.pi, 181)
        circle = np.column_stack([np.cos(u), np.sin(u), 0 * u])
        C = self.matrix()
        if c.key in ("perifocal", "rsw"):
            sc.body("EARTH", zero, 0.2)
            sc.line(0.9 * circle, OLD, 1.0, 0.35)
            if c.key == "perifocal":                               # an ellipse with its perigee on the new x-axis
                e = 0.4
                ell = (0.75 * (1 - e * e) / (1 + e * np.cos(u)))[:, None] * circle
                sc.line(ell @ C, (72, 209, 255), 2.0, 0.8)
                sc.label((ell @ C)[0] * 1.12, "perigee", (150, 215, 255), 10)
            else:
                sc.line(0.75 * circle @ C, (72, 209, 255), 2.0, 0.8)
                sc.points([0.75 * C[0]], (255, 255, 255), 12)
            node = np.array([np.cos(a[0]), np.sin(a[0]), 0.0])
            sc.line([-0.9 * node, 0.9 * node], OLD, 1.2, 0.6)
            sc.label(0.98 * node, "ascending node", OLD, 10)
        elif c.key == "ecliptic":
            sc.line(0.9 * circle, OLD, 1.6, 0.7)
            sc.label([0, -0.98, 0], "equator", OLD, 10)
            sc.line(0.9 * circle @ C, (255, 205, 86), 1.8, 0.9)
            sc.label(-0.98 * C[1], "ecliptic", (255, 205, 86), 10)
        elif c.key in ("earthfixed", "enu"):
            sc.body("EARTH", zero, 0.5, spin_deg=np.degrees(a[0]) if c.key == "earthfixed" else 0.0)
            sc.line(0.502 * circle, OLD, 1.0, 0.5)
            if c.key == "earthfixed":
                half = np.linspace(-np.pi / 2, np.pi / 2, 60)
                sc.line(0.503 * np.column_stack([np.cos(half), 0 * half, np.sin(half)]) @ C, (255, 205, 86), 1.6, 0.9)
                sc.label(0.56 * C[0], "Greenwich", (255, 205, 86), 10)
            else:
                site = 0.5 * C[2]
                sc.points([site], (255, 255, 255), 10)
                sc.label(site * 1.08, "station", (240, 244, 252), 10)
                return site
        elif c.key == "rotating":
            sc.body("EARTH", zero, 0.12)
            sc.line(0.8 * circle, OLD, 1.2, 0.5)
            sc.body("MOON", 0.8 * C[0], 0.05)
            r = self.vector() / 389703.264829278 * 0.8
            sc.line([zero, r], VECTOR, 2.4)
            sc.points([r], VECTOR, 9)
        elif c.key == "em_se":
            self._draw_frame(synodic.frame("EM"), np.eye(3), "EARTH", OLD, self.vector())
            self._draw_frame(synodic.frame("SE"), C, "EARTH", ARC)
            sc.body("EARTH", zero, 0.12)
        elif c.key == "date":
            v = self.conversion()
            near = any(f.centre == "EARTH" or "EARTH" in " ".join(f.pair) for f in (v.old, v.new))
            sc.body("EARTH" if near else "SUN", zero, 0.12)
            self._draw_frame(v.old, np.eye(3), "EARTH" if near else "SUN", OLD, v.state[:3])
            self._draw_frame(v.new, v.C, "EARTH" if near else "SUN", ARC, v.result[:3] if v.old.key != "EM" else None)
        elif c.key == "euler":
            _k, _p, now, _b = self._state()
            sc.spacecraft(zero, scale=0.22, dcm=now.T, show_axes=False)
        return zero

    def _draw_frame(self, f, D, middle, color, craft=None):
        """The plane of a frame and its bodies; D has its axes as rows. Directions are true, distances are not."""
        sc = self.scene
        u = np.linspace(0, 2 * np.pi, 181)
        sc.line(0.8 * np.column_stack([np.cos(u), np.sin(u), 0 * u]) @ D, color, 1.4, 0.6)
        if f.key == "EM":
            sc.body("MOON", 0.8 * D[0], 0.05)
            if craft is not None and np.linalg.norm(craft) < 1.8:
                at = 0.8 * (craft + [synodic.pair_mu("EM"), 0, 0]) @ D
                sc.points([at], VECTOR, 9)
                sc.label(at - [0, 0, 0.35], "spacecraft", VECTOR, 10)
        elif f.synodic and middle == "EARTH":                      # the Earth is in the middle, the Sun on the other side of the x-axis
            if f.pair[1].startswith("EARTH"):
                sc.body("SUN", -0.95 * D[0], 0.09)
                sc.label(-1.12 * D[0], "Sun", (255, 205, 86), 10)
        elif f.synodic:
            sc.body(PLANET[f.pair[1]], 0.8 * D[0], 0.05)
        else:
            sc.label(-0.88 * D[1], "ecliptic" if f.axes == "ECLIPJ2000" else "equator", color, 10)

    # ---- the other way round
    def take(self):
        self.paste.setPlainText("\n".join("  ".join(f"{q:.12f}" for q in row) for row in self.matrix()))

    def _read(self):
        text = self.paste.toPlainText()
        if not text.strip():
            self.answer.set_math("")
            return
        try:
            self.answer.set_math(inverse_html(read_matrix(text), current_theme()))
        except ValueError as e:
            self.answer.set_math(f"<p>{e}</p>")
