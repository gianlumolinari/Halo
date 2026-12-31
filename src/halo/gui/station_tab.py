"""Tab of the periodic-orbit page: what it costs to stay on the selected orbit."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import station_keeping as SK
from .common import _button, _ispin, _spin
from .station_text import station_html
from .theme import FlowLayout, KpiStrip, current_theme
from .views import pen, plot2d

GOLD, CYAN, SLATE, CORAL = (245, 185, 60), (78, 170, 255), (148, 163, 184), (255, 110, 100)


class StationKeepingTab(QtWidgets.QWidget):
    """Simulated flights with navigation and burn errors along the selected orbit of the page."""

    def __init__(self, page):
        super().__init__(page)
        from .cr3bp_lab_tabs import _pair
        self.page, self._r, self._for = page, None, None
        self.burns = _ispin(2, 1, 12)
        self.burns.setToolTip("Equally spaced in time; the first manoeuvre is at the crossing of the xz plane far from the smaller primary")
        self.ahead = _spin(1.0, 0.5, 9.5, 0.5, 1, "rev")
        self.ahead.setToolTip("Target of a manoeuvre: it nulls the x component of the velocity at this crossing of the xz plane")
        self.pos, self.vel = _spin(1.0, 0.0, 1000.0, 0.5, 2, "km"), _spin(1.0, 0.0, 1000.0, 0.5, 2, "cm/s")
        self.pos.setToolTip("Navigation error of each component of the position, one standard deviation")
        self.vel.setToolTip("Navigation error of each component of the velocity, one standard deviation")
        self.exe = _spin(1.0, 0.0, 50.0, 0.5, 1, "%")
        self.exe.setToolTip("Execution error relative to the magnitude of the manoeuvre, one standard deviation per component")
        self.b_go = _button("Compute the cost", primary=True)
        self.b_go.clicked.connect(self.compute)
        bar = QtWidgets.QWidget()
        flow = FlowLayout(bar, margin=4, hspacing=8, vspacing=4)
        for label, w in (("Manoeuvres per revolution", self.burns), ("Aim ahead", self.ahead), ("Position error", self.pos), ("Velocity error", self.vel), ("Manoeuvre error", self.exe)):
            flow.addWidget(_pair(label, w))
        flow.addWidget(self.b_go)
        bar.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        self.kpi = KpiStrip()
        self.total = plot2d("Cumulative Δv", "time [days]", "cumulative Δv [m/s]")
        self.looks = plot2d("Annual Δv for other target crossings", "revolutions to the target crossing", "annual Δv [m/s]")
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(self.total)
        left.addWidget(self.looks)
        self.text = page.live_text(self, lesson=True, diagram="")
        self.text.set_math("<p>The annual Δv for station-keeping on the selected orbit is estimated by a Monte Carlo simulation with navigation and execution errors. "
                           "Press Compute the cost.</p>")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        v.addWidget(bar)
        v.addWidget(self.kpi)
        v.addWidget(left, 1)

    def showEvent(self, e):
        super().showEvent(e)
        self.orbit_changed()

    def orbit_changed(self):
        """Sensible burns for a new orbit; the numbers stay when the user has typed them for this one."""
        po = self.page.orbit()
        key = None if po is None else tuple(po.x0)
        self.b_go.setEnabled(po is not None)
        if key != self._for and po is not None:
            self._for = key
            self.burns.setValue(SK.suggested_burns(po))
            self.ahead.setValue(SK.suggested_look_ahead(po))

    def inputs(self):
        return dict(burns_per_rev=self.burns.value(), look_ahead=self.ahead.value(), position_km=self.pos.value(), velocity_cms=self.vel.value(), burn_percent=self.exe.value())

    def compute(self):
        po = self.page.orbit()
        if po is None:
            return
        self.orbit_changed()
        try:
            SK.start(po)
        except ValueError as e:
            self.page.note(f"not for this orbit: {e}")
            self.text.set_math(f"<p>Not for this orbit: {e}.</p>")
            return
        self.page.run("station_keeping_job", self.show_result, guard=lambda: (self._key(), tuple(self.inputs().values())), po=po, **self.inputs())

    def _key(self):
        po = self.page.orbit()
        return None if po is None else tuple(po.x0)

    def show_result(self, r):
        self._r = r
        good = r["kept"] > 0
        self.kpi.set_metrics([("Mean", f"{r['mean']:.2f} m/s per year" if good else "–"), ("95 % need less than", f"{r['p95']:.2f} m/s per year" if good else "–"),
                            ("Average manoeuvre", f"{100 * r['burn_ms']:.2f} cm/s" if good else "–"), ("Manoeuvres per year", f"{len(r['times_days']) / r['years']:.0f}"),
                            ("Trials that stayed", f"{r['kept']} of {r['trials']}")])
        self.draw()

    def theme_changed(self):
        if self._r is not None:
            self.draw()

    def draw(self):
        r = self._r
        self.text.set_math(station_html(r, current_theme()))
        p = self.total
        p.clear()
        p.addLegend(offset=(10, 10))
        t = np.append(r["times_days"], r["years"] * 365.25)
        S = np.vstack([np.zeros(r["trials"]), np.cumsum(r["burns"], axis=0)])
        kept = np.nonzero(r["alive"])[0]
        for j, i in enumerate(kept[:40]):
            p.addItem(pg.PlotDataItem(t, S[:, i], stepMode=None, pen=pen(SLATE, 0.8), name="Single trials" if j == 0 else None))
        if len(kept):
            p.plot(t, S[:, kept].mean(axis=1), pen=pen(GOLD, 2.6), name="Mean")
            p.plot(t, np.percentile(S[:, kept], 95, axis=1), pen=pen(CYAN, 1.8, "dash"), name="95 % are below")
        p.autoRange()
        q = self.looks
        q.clear()
        q.addLegend(offset=(10, 10))
        w = [s for s in r.get("sweep", []) if np.isfinite(s[1])]
        full = [s for s in w if s[3] > 0.5]
        if full:
            h, c, e = (np.array([s[k] for s in full], float) for k in (0, 1, 2))
            q.addItem(pg.ErrorBarItem(x=h, y=c, height=2 * np.nan_to_num(e), beam=0.08, pen=pen(SLATE, 1.2)))
            q.plot(h, c, pen=pen(CYAN, 1.8), symbol="o", symbolSize=8, symbolBrush=CYAN, symbolPen=None, name="Mean and its 95 % interval, fewer trials")
            lost = [s for s in full if s[3] < 1.0]
            if lost:
                q.plot([s[0] for s in lost], [s[1] for s in lost], pen=None, symbol="o", symbolSize=11, symbolBrush=CORAL, symbolPen=None, name="Some trials are lost")
            if r["kept"]:
                q.plot([r["look_ahead"]], [r["mean"]], pen=None, symbol="o", symbolSize=13, symbolBrush=GOLD, symbolPen=None, name="The computation above")
        gone = [f"{s[0]:g}" for s in r.get("sweep", []) if s[3] <= 0.5]
        places = " and ".join([", ".join(gone[:-1]), gone[-1]] if len(gone) > 1 else gone)
        q.setTitle("Cost for other look-ahead times" + (f" (half the trials or more are lost at {places})" if gone else ""))
        q.autoRange()
