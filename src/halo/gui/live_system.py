"""The Solar System at a date: where the planets are now or on any day of the DE440 ephemeris, in motion."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import constants as C
from .. import spice
from .stage import SceneWithBar
from .theme import BODY_COLORS
from .views import Scene3D

AU = C.AU
FIRST, LAST = -54420.0, 54420.0                           # days from J2000 kept inside the DE440 file (1851 to 2148)
PLANETS = ("MERCURY", "VENUS", "EARTH", "MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE")
YEARS = dict(MERCURY=0.2408, VENUS=0.6152, EARTH=1.0, MARS=1.8809, JUPITER=11.862, SATURN=29.457, URANUS=84.02, NEPTUNE=164.8)
VIEWS = ("Inner planets", "All planets", "Earth and Moon")
SPEEDS = (("real time", 1 / 86400), ("1 hour/s", 1 / 24), ("1 day/s", 1.0), ("10 days/s", 10.0), ("100 days/s", 100.0),
          ("1 year/s", 365.25))
# radii on the screen [AU]; the planets would be too small to see at their true size
SIZES = {0: dict(SUN=0.075, MERCURY=0.022, VENUS=0.034, EARTH=0.036, MARS=0.028),
         1: dict(SUN=0.28, MERCURY=0.05, VENUS=0.07, EARTH=0.07, MARS=0.06, JUPITER=0.95, SATURN=0.8, URANUS=0.62, NEPTUNE=0.6)}
EXTENT = (1.75, 31.0, 450.0)                              # AU, AU, thousand km


def now_mjd():
    return spice.et_to_mjd2000(float(spice.epoch(QtCore.QDateTime.currentDateTimeUtc().toString("yyyy-MM-ddTHH:mm:ss"))))


def helio(name, mjd):
    """Position [km] and velocity [km/s] from the Sun, ecliptic axes of J2000; a planet, or the elements of a small body."""
    et = spice.mjd2000_to_et(np.clip(mjd, FIRST, LAST))
    if isinstance(name, dict):
        from ..smallbody import SmallBody
        return SmallBody(name["name"], "", name["elements"]).state(et)
    target = name if name in ("MERCURY", "VENUS", "EARTH", "MOON", "SUN") else name + " BARYCENTER"
    return np.atleast_2d(spice.state(target, np.atleast_1d(et), "SUN", "ECLIPJ2000"))


class LiveSystem(SceneWithBar):
    moved = QtCore.Signal()

    def __init__(self):
        self.play = QtWidgets.QPushButton("▶")
        self.play.setFixedWidth(40)
        self.play.setToolTip("Let the time run")
        self.b_now = QtWidgets.QPushButton("Now")
        self.date = QtWidgets.QDateTimeEdit()
        self.date.setDisplayFormat("yyyy-MM-dd HH:mm")
        self.date.setTimeZone(QtCore.QTimeZone.utc())
        self.date.setDateTimeRange(QtCore.QDateTime(QtCore.QDate(1852, 1, 1), QtCore.QTime(0, 0), QtCore.QTimeZone.utc()),
                                   QtCore.QDateTime(QtCore.QDate(2147, 12, 31), QtCore.QTime(0, 0), QtCore.QTimeZone.utc()))
        self.date.setKeyboardTracking(False)
        self.date.setToolTip("Date and time, UTC")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 3652)
        self.slider.setToolTip("Day of the year")
        self.speed = QtWidgets.QComboBox()
        for n, v in SPEEDS:
            self.speed.addItem(n, v)
        self.speed.setCurrentIndex(3)
        self.what = QtWidgets.QComboBox()
        self.what.addItems(VIEWS)
        super().__init__(Scene3D(), [(self.what, 0), (self.play, 0), (self.b_now, 0), (self.date, 0), (self.slider, 1),
                                     (self.speed, 0)])
        self.mjd = None
        self.chosen, self.small = "EARTH", None
        self._items = {}
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.play.clicked.connect(self.toggle)
        self.b_now.clicked.connect(lambda: self.go(now_mjd()))
        self.what.currentIndexChanged.connect(lambda *_: self.build())
        self.date.dateTimeChanged.connect(self._typed)
        self.slider.valueChanged.connect(self._slid)

    # ---- time
    def toggle(self):
        if self.timer.isActive():
            self.stop()
        else:
            self._clock = QtCore.QElapsedTimer()
            self._clock.start()
            self.timer.start()
            self.play.setText("❚❚")

    def stop(self):
        self.timer.stop()
        self.play.setText("▶")

    def _tick(self):
        self.go(self.mjd + self._clock.restart() / 1000.0 * self.speed.currentData())
        if not FIRST < self.mjd < LAST:
            self.stop()

    def _typed(self, d):
        self.go(spice.et_to_mjd2000(float(spice.epoch(d.toUTC().toString("yyyy-MM-ddTHH:mm:ss")))))

    def _slid(self, v):
        y = self.date.date().year()
        self.go(spice.et_to_mjd2000(float(spice.epoch(f"{y}-01-01"))) + v / 10.0)

    def go(self, mjd):
        self.mjd = float(np.clip(mjd, FIRST, LAST))
        text = spice.et2utc(float(spice.mjd2000_to_et(self.mjd)), "ISOC", 0)
        d = QtCore.QDateTime.fromString(text, "yyyy-MM-ddTHH:mm:ss")
        d.setTimeZone(QtCore.QTimeZone.utc())
        for w, set_ in ((self.date, lambda: self.date.setDateTime(d)),
                        (self.slider, lambda: self.slider.setValue(int(10 * (d.date().dayOfYear() - 1) + d.time().hour() / 2.4)))):
            w.blockSignals(True)
            set_()
            w.blockSignals(False)
        self._move()

    # ---- the scene
    def names(self):
        k = self.what.currentIndex()
        out = list(PLANETS[:4] if k == 0 else PLANETS if k == 1 else ("EARTH", "MOON"))
        return out + (["small"] if self.small is not None and k < 2 else [])

    def choose(self, name, small=None):
        """Mark a planet, or show the orbit of a small body given by its elements."""
        self.chosen, self.small = name, small
        if small is not None:
            far = small["elements"]["a"] * (1 + small["elements"]["e"])
            self.what.blockSignals(True)
            self.what.setCurrentIndex(1 if far > 3.2 else 0)
            self.what.blockSignals(False)
        elif name in PLANETS[4:]:
            self.what.blockSignals(True)
            self.what.setCurrentIndex(1)
            self.what.blockSignals(False)
        elif name == "MOON":
            self.what.blockSignals(True)
            self.what.setCurrentIndex(2)
            self.what.blockSignals(False)
        if self.isVisible() or self._items:
            self.build()

    def showEvent(self, e):
        super().showEvent(e)
        if self.mjd is None:
            self.mjd = now_mjd()
        self.build()
        self.go(self.mjd)

    def hideEvent(self, e):
        self.stop()
        super().hideEvent(e)

    def _positions(self, name, mjd):
        """In the units of the view."""
        if self.what.currentIndex() == 2:
            if name == "EARTH":
                return np.zeros((np.size(mjd), 3))
            et = np.atleast_1d(spice.mjd2000_to_et(np.clip(mjd, FIRST, LAST)))
            return np.atleast_2d(spice.state("MOON", et, "EARTH", "ECLIPJ2000"))[:, :3] / 1e3
        return helio(self.small if name == "small" else name, mjd)[:, :3] / AU

    def build(self):
        if self.mjd is None:
            return
        k, s = self.what.currentIndex(), self.scene
        s.begin(EXTENT[k], grid=False)
        s.set_legend(None)
        self._items = {}
        if k < 2:
            s.body("sun", [0, 0, 0], SIZES[k]["SUN"])
        far = []
        for n in self.names():
            on = n == self.chosen or n == "small"
            days = 27.4 if n == "MOON" else (min(self.small["elements"]["a"] ** 1.5, 280.0) if n == "small" else YEARS[n]) * 365.25
            colour = (255, 200, 90) if on else BODY_COLORS.get(n, (170, 170, 180))
            if not (k == 2 and n == "EARTH"):
                centre = np.clip(self.mjd, FIRST + days / 2, LAST - days / 2)
                path = self._positions(n, np.linspace(centre - days / 2, centre + days / 2, 500))
                s.line(path, colour, 2.0 if on else 1.3, 0.95 if on else 0.55)
                if n != "small" or np.abs(path).max() < 1.6 * EXTENT[k]:
                    far.append(path)
            size = (C.RADIUS[n] / 1e3) if k == 2 else 0.02 * EXTENT[k] if n == "small" else SIZES[k][n]
            if n == "small":
                item = s.points([0, 0, 0], (255, 200, 90), 9)
            else:
                item = s.body(n.lower(), [0, 0, 0], size, colour)
            text = self.small["name"] if n == "small" else n.title()
            lab = None if k == 1 and n in PLANETS[:4] and not on else s.label([0, 0, 0], text, (255, 214, 120) if on else (225, 230, 240))
            self._items[n] = (item, lab, size, n == "small")
        s.fit(np.vstack(far), 1.04)
        s.set_hud("True distances and sizes" if k == 2 else "True distances; Sun and planets enlarged")
        self._move()

    def _move(self):
        for n, (item, lab, size, dot) in self._items.items():
            p = self._positions(n, self.mjd)[0]
            if dot:
                item.setData(pos=p[None, :])
            else:
                item.resetTransform()
                item.translate(*p)
                if hasattr(item, "set_sun_dir"):
                    to_sun = -p if self.what.currentIndex() < 2 else -helio("EARTH", self.mjd)[0, :3]
                    item.set_sun_dir(to_sun)
            if lab is not None:
                lab.setData(pos=p + [0, 0, 1.5 * size + 0.02 * self.scene.extent])
        self.scene.update()
        self.moved.emit()

    # ---- the results card
    def rows(self):
        if self.mjd is None:
            return []
        n = "small" if self.small is not None else self.chosen
        if n is None:
            return []
        x = helio(self.small if n == "small" else n, self.mjd)[0]
        e = helio("EARTH", self.mjd)[0]
        r = float(np.linalg.norm(x[:3]))
        out = [("Body", self.small["name"] if n == "small" else n.title()), ("From the Sun", f"{r / AU:.4f} au"),
               ("Speed about the Sun", f"{np.linalg.norm(x[3:]):.2f} km/s")]
        if n != "EARTH":
            d = float(np.linalg.norm(x[:3] - e[:3]))
            elong = np.degrees(np.arccos(np.clip(np.dot(x[:3] - e[:3], -e[:3]) / d / np.linalg.norm(e[:3]), -1, 1)))
            t = d / C.C_LIGHT
            out += [("From the Earth", f"{d:,.0f} km" if n == "MOON" else f"{d / AU:.4f} au"),
                    ("Light takes", f"{t:.2f} s" if t < 60 else f"{t / 60:.1f} min"),
                    ("Angle from the Sun", f"{elong:.1f}°")]
        return out
