"""A trajectory from a file, seen in any frame and compared with Halo's models (halo.own_trajectory)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import own_trajectory as OWN
from .. import model_change, spice
from ..constants import RADIUS
from .common import Page, _button, _date_edit, _group
from .own_text import SHORT, own_html, point_html
from .theme import KpiStrip, current_theme
from .views import LogAxis, Scene3D, Table, pen, plot2d

DAY = 86400.0
EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "example_flight.oem"
FILE = (88, 166, 255)
MODEL = {"two": (190, 130, 235), "circular": (255, 170, 70), "nbody": (74, 208, 160), "nbody+j2": (74, 208, 160)}
BURN = (255, 90, 90)
REFINED = (240, 100, 205)
BODY_COLOR = {"SUN": (255, 200, 70), "EARTH": (90, 150, 235), "MOON": (150, 155, 165), "MARS": (215, 110, 70), "JUPITER": (205, 170, 130)}
BRIEF = {"two": "two bodies", "circular": "circular problem", "nbody": "Sun, Moon, planets", "nbody+j2": "Sun, planets, J₂"}
STEPS = 400


class OwnTrajectoryPage(Page):
    title = "Your own trajectory"
    summary = ("A trajectory from a file, in any frame: which model it follows, where its engine fires, and how far Halo's models "
               "take the same start. It can be refined: turned into a trajectory of another model.")

    def __init__(self, win):
        super().__init__(win, controls_width=(320, 400))
        self.path, self.own, self._r, self.result = None, None, None, None
        self._table, self._data = None, None
        self._good, self._refined = None, {}                 # the last settings that could be read; the refined trajectories
        self.b_open = _button("Open a file…")
        self.b_open.setToolTip("A CCSDS OEM (text form), a GMAT report, or a table (.csv, .txt) with a time, x, y, z and vx, vy, vz in each line")
        self.b_open.clicked.connect(lambda: self.open())
        self.b_example = _button("Example")
        self.b_example.setToolTip("A flight from low Earth orbit past the Moon with one burn, written by NASA's GMAT")
        self.b_example.clicked.connect(lambda: self.open(EXAMPLE))
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.b_open, 2)
        row.addWidget(self.b_example, 1)
        both = QtWidgets.QWidget()
        both.setLayout(row)
        self.what = QtWidgets.QLabel("")
        self.what.setWordWrap(True)
        self.what.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.b_run = _button("Compare with Halo's models")
        self.b_run.clicked.connect(self.compute)
        self.b_run.setEnabled(False)
        self.form.addWidget(_group("File", [both, self.what, self.b_run]))

        self.view, self.also = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for key, f in OWN.VIEWS.items():
            self.view.addItem(f.name, key)
        self.also.addItem("the file alone", "")
        self.b_save = _button("Save in this frame…")
        self.b_save.setToolTip("All states as a table (.csv) or, in axes that do not turn, as a CCSDS OEM")
        self.b_save.clicked.connect(lambda: self.save())
        self.form.addWidget(_group("Show", [("In the frame", self.view), ("Together with", self.also), self.b_save]))
        self.target = QtWidgets.QComboBox()
        for key, name in model_change.NAMES.items():
            self.target.addItem(name[0].upper() + name[1:], key)
        self.target.setCurrentIndex(self.target.findData("elliptic"))
        self.b_refine = _button("Refine", primary=True)
        self.b_refine.setToolTip("Find the trajectory of this model that is nearest to the one of the file")
        self.b_refine.clicked.connect(self.refine)
        self.b_refine.setEnabled(False)
        self.form.addWidget(_group("Refine in another model", [("Model", self.target), self.b_refine]))

        self.frame, self.times, self.length, self.scale = (QtWidgets.QComboBox() for _ in range(4))
        for box, items in ((self.frame, {k: f.name for k, f in OWN.VIEWS.items()}), (self.times, OWN.TIMES), (self.length, OWN.LENGTHS),
                           (self.scale, {k: k for k in ("UTC", "TDB", "TT", "TAI", "GPS", "A1")})):
            for key, name in items.items():
                box.addItem(name, key)
        self.frame.setToolTip("The frame in which the numbers of the file are given. To look at the trajectory in another frame, use Show.")
        self.epoch = _date_edit("2028-03-01")
        self.epoch.setToolTip("The date of the time 0 in the file")
        self.epoch_label, self.scale_label = QtWidgets.QLabel("Time zero"), QtWidgets.QLabel("Time scale")
        self.table_box = _group("How the file is written", [("Frame", self.frame), ("Lengths", self.length), ("Times", self.times),
                                                         (self.epoch_label, self.epoch), (self.scale_label, self.scale)])
        self.table_box.setVisible(False)
        self.form.addWidget(self.table_box)

        self.finish()

        self.kpis = KpiStrip()
        self.right.insertWidget(0, self.kpis)
        self.scene = Scene3D()
        self.play = _button("▶ Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._play)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, STEPS)
        self.slider.valueChanged.connect(self._move)
        self.now = QtWidgets.QLabel()
        self.now.setMinimumWidth(250)
        line = QtWidgets.QHBoxLayout()
        for w, s in ((self.play, 0), (self.slider, 1), (self.now, 0)):
            line.addWidget(w, s)
        three = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(three)
        v.setContentsMargins(0, 0, 0, 4)
        v.addWidget(self.scene, 1)
        v.addLayout(line)
        self.tabs.addTab(three, "3D")
        flat = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.top, self.side = plot2d("From above", "x", "y", equal=True), plot2d("From the side", "x", "z", equal=True)
        flat.addWidget(self.top)
        flat.addWidget(self.side)
        flat.setSizes([500, 500])
        self.tabs.addTab(flat, "Projections")
        errors = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.whole = plot2d("The same start flown with each model: distance from the file", "time [days]", "distance [km]")
        self.piece = plot2d("From each state to the next: velocity that the model does not explain", "time [days]", "velocity [m/s]")
        for p in (self.whole, self.piece):
            p.setAxisItems({"left": LogAxis("left")})
            p.setLogMode(x=False, y=True)
            p.showGrid(x=True, y=True, alpha=0.15)
            errors.addWidget(p)
        self.whole.getPlotItem().setLabel("left", "distance [km]")
        self.piece.getPlotItem().setLabel("left", "velocity [m/s]")
        self.tabs.addTab(errors, "Halo's models")
        self.maths = self.live_text(errors)
        self.states = Table(["Date (UTC)", "Day", *("" for _ in range(6))])
        self.tabs.addTab(self.states, "States")
        self.convert = self.live_text()                      # on the other tabs: the state shown, taken to the frame of the picture
        self.tabs.currentChanged.connect(self._tab)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        for box in (self.frame, self.times, self.length, self.scale):
            box.currentIndexChanged.connect(self._table_changed)
        self.epoch.dateChanged.connect(self._table_changed)
        self.view.currentIndexChanged.connect(self._view_changed)
        self.also.currentIndexChanged.connect(self._also_changed)
        self._kpis()

    def showEvent(self, e):
        super().showEvent(e)
        if self.path is None:
            self.open(EXAMPLE)

    def unit_model(self):
        return None

    # ---- the file
    def open(self, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a trajectory", "", "Trajectories (*.oem *.csv *.txt *.dat *.asc *.eph);;All files (*)")
            if not path:
                return
        self.play.setChecked(False)
        self.path = Path(path)
        self._table = self._good = None
        try:
            if OWN.is_oem(self.path):
                own = OWN.read_oem(self.path)
            else:
                self._table = t = OWN.look(self.path)
                for box, key in ((self.frame, t.frame), (self.times, t.time), (self.length, t.length), (self.scale, t.scale)):
                    box.blockSignals(True)
                    box.setCurrentIndex(max(box.findData(key), 0))
                    box.blockSignals(False)
                own = None
        except (ValueError, OSError) as e:
            self._refuse(e)
            return
        self.table_box.setVisible(self._table is not None)
        if own is None:
            self._table_changed(first=True)
        else:
            self._take(own, first=True)

    def _refuse(self, e):
        self.own = self._r = self._data = None
        self._refined = {}
        self.b_run.setEnabled(False)
        self.b_refine.setEnabled(False)
        self.table_box.setVisible(self._table is not None)
        self.what.setText(f"<b>{self.path.name}</b> cannot be read: {e}.")
        self.note("The file cannot be read", "warn")
        self._kpis()
        self.scene.begin(1.0)
        for p in (self.top, self.side, self.whole, self.piece):
            p.clear()
        self.states.setRowCount(0)
        self.maths.set_math("")
        self.convert.set_math("")
        self._maths_key = self._convert_key = None

    def _table_changed(self, *_, first=False):
        count = self.times.currentData() in ("s", "h", "d", "TU")
        for w in (self.epoch, self.epoch_label):
            w.setVisible(count)
        for w in (self.scale, self.scale_label):
            w.setVisible(self.times.currentData() in ("date", "MJD"))
        if self._table is None:
            return
        self._offer()
        boxes = (self.frame, self.times, self.length, self.scale)
        try:
            own = OWN.read_table(self._table, frame=self.frame.currentData(), time=self.times.currentData(), length=self.length.currentData(),
                                 epoch=self.epoch.date().toString("yyyy-MM-dd"), scale=self.scale.currentData())
        except ValueError as e:
            if self._good is None:
                self._refuse(e)
                return
            for box, k in zip(boxes, self._good[0]):                    # the trajectory stays, with the settings that belong to it
                box.blockSignals(True)
                box.setCurrentIndex(k)
                box.blockSignals(False)
            self.epoch.blockSignals(True)
            self.epoch.setDate(self._good[1])
            self.epoch.blockSignals(False)
            self._offer()
            self.note(f"The setting was taken back: {e}", "warn")
            return
        self._good = [b.currentIndex() for b in boxes], self.epoch.date()
        self._take(own, first)

    def _offer(self):
        """Grey out what does not go together: units of the frame exist only in a synodic one."""
        turning = OWN.VIEWS[self.frame.currentData()].synodic
        in_units = "LU" in (self.length.currentData(), "LU" if self.times.currentData() == "TU" else "")
        for box, key in ((self.length, "LU"), (self.times, "TU")):
            box.model().item(box.findData(key)).setEnabled(turning)
        for k in range(self.frame.count()):
            self.frame.model().item(k).setEnabled(OWN.VIEWS[self.frame.itemData(k)].synodic or not in_units)

    def _take(self, own, first=False):
        self.own, self._r, self._refined = own, None, {}
        self.b_run.setEnabled(True)
        self.b_refine.setEnabled(True)
        for key, why in model_change.choices(own).items():
            item = self.target.model().item(self.target.findData(key))
            item.setEnabled(not why)
            item.setToolTip(why)
        if not self.target.model().item(self.target.currentIndex()).isEnabled():
            self.target.setCurrentIndex(self.target.findData("ephemeris"))
        a, b = (spice.et2utc(float(t), "ISOC", 0).replace("T", " ") for t in own.et[[0, -1]])
        example = " (example written by NASA's GMAT)" if self.path == EXAMPLE else ""
        self.what.setText(f"<b>{own.name}</b>{example}<br>{len(own):,} states, {a} to {b} UTC, in the frame {own.source.name}."
                          + "".join(f"<br>{n}" for n in own.notes))
        if first:
            self.view.blockSignals(True)
            self.view.setCurrentIndex(max(self.view.findData(own.source.key if own.source.synodic else own.frame.key), 0))
            self.view.blockSignals(False)
        self.also.blockSignals(True)
        self.also.clear()
        self.also.addItem("the file alone", "")
        self.also.blockSignals(False)
        self._kpis()
        self._view_changed()
        self.compute()

    def compute(self):
        if self.own is None:
            return
        self.note("Comparing…")
        own = self.own
        self.run("own_trajectory_job", self._compared, guard=lambda: id(self.own), own=own)

    def _compared(self, r):
        self._r = r
        r["own"] = self.own
        iv = r["intervals"]
        self._list()
        q = iv["models"][iv["best"]]["unexplained"]
        good = q < OWN.WRONG
        self.result = dict(file=self.own.name, follows=iv["best"] if good else None, unexplained={k: m["unexplained"] for k, m in iv["models"].items()},
                           burns_ms=[b.dv.tolist() for b in iv["burns"]], burns_day=[(b.et - self.own.et[0]) / DAY for b in iv["burns"]],
                           distance_at_the_end_km={f.key: float(f.km[-1]) for f in r["flights"]})
        n = len(iv["burns"])
        near = f"Closest: {SHORT[iv['best']]}, but {100 * q:.1g} % of the bending is not explained; check the axes and the time scale"
        self.note((near if q > OWN.DOUBTFUL else f"Follows: {SHORT[iv['best']]}" + (f", {n} velocity change{'s' if n > 1 else ''}" if n else "")) if good else
                  "No model explains this path: check the frame, the units and the times", "ok" if q <= OWN.DOUBTFUL else "warn")
        self._kpis()
        self.draw()
        self._draw_errors()
        self._tab()

    def _list(self, choose=None):
        """What can be shown together with the file: its start flown with Halo's models, and the refined trajectories."""
        keep = choose or self.also.currentData()
        self.also.blockSignals(True)
        self.also.clear()
        self.also.addItem("the file alone", "")
        for f in self._r["flights"] if self._r else []:
            self.also.addItem(f"same start: {SHORT[f.key]}", f.key)
        for key in self._refined:
            self.also.addItem(f"refined: {model_change.NAMES[key]}", f"refined {key}")
        self.also.setCurrentIndex(max(self.also.findData(keep), 0))
        self.also.blockSignals(False)

    def refined(self):
        """The refined trajectory that is shown, or None."""
        return self._refined.get(str(self.also.currentData()).removeprefix("refined "))

    def refine(self):
        if self.own is None:
            return
        key, iv = self.target.currentData(), self._r["intervals"] if self._r else None
        self.note("Refining…")
        self.run("refine_trajectory_job", self._have_refined, guard=lambda: id(self.own), own=self.own, key=key, burns=iv and iv["burns"], follows=iv and iv["best"])

    def _have_refined(self, r):
        if not r.converged:
            self.note(f"No trajectory of the {model_change.NAMES[r.key]} was found near this one: {r.gap_km:,.0f} km are left open", "warn")
            return
        self._refined[r.key] = r
        self.result = {**(self.result or {}), "refined": {k: dict(at_most_km=float(np.nanmax(q.km)), mean_km=float(np.nanmean(q.km)), gap_km=q.gap_km,
                                                                    burns_ms=[b.dv.tolist() for b in q.burns]) for k, q in self._refined.items()}}
        self._list(f"refined {r.key}")
        self.note(f"Refined: {model_change.NAMES[r.key]}, at most {np.nanmax(r.km):,.0f} km from the file", "ok")
        self._also_changed()

    def _also_changed(self, *_):
        self.b_save.setText("Save the refined one in this frame…" if self.refined() else "Save in this frame…")
        self._kpis()
        self.draw()
        if self._r is not None:
            self._draw_errors()
        self._tab()

    def _kpis(self):
        o, r = self.own, self._r
        if o is None:
            self.kpis.set_metrics([(k, "—") for k in ("Duration", "Follows", "Not explained", "Velocity changes")])
            return
        items = [("Duration", f"{o.days[-1]:,.3f} d"), ("Follows", "—"), ("Not explained", "—"), ("Velocity changes", "—")]
        if r is not None:
            iv = r["intervals"]
            q = iv["models"][iv["best"]]["unexplained"]
            B = iv["burns"]
            items[1] = ("Follows", BRIEF[iv["best"]] if q < OWN.WRONG else "no model")
            items[2] = ("Not explained", (f"{100 * q:.2g}" if q > 1e-4 else "less than 0.01") + " % of the bending")
            if self.refined():
                q, B = self.refined(), self.refined().burns
                items[2:3] = [("Refined, average", f"{np.nanmean(q.km):,.0f} km away"), ("Refined, at most", f"{np.nanmax(q.km):,.0f} km away")]
            items[-1] = ("Velocity changes", ", ".join(f"{b.size:.3g} m/s" for b in B[:3]) + (f" and {len(B) - 3} more" if len(B) > 3 else "") if B else "none")
        self.kpis.set_metrics(items)

    # ---- pictures
    def _view_changed(self, *_):
        if self.own is None:
            return
        key = self.view.currentData()
        thin = self.own.thin()
        self._data = dict(own=thin, X=thin.view(key), bodies=OWN.bodies_near(thin, key), unit=OWN.length_unit(thin, key), synodic=OWN.VIEWS[key].synodic)
        self.draw()
        self._tab()

    def _model(self):
        """The states of the model chosen under Together with, in the frame shown."""
        key, d = self.also.currentData(), self._data
        f = self.refined() or next((f for f in self._r["flights"] if f.key == key), None) if key and self._r else self.refined()
        if f is None:
            return None
        k = np.searchsorted(self.own.et, d["own"].et)
        x = f.x[np.minimum(k, len(f.x) - 1)]
        ok = np.isfinite(x[:, 0])
        out = np.full_like(x, np.nan)
        if ok.any():
            out[ok] = OWN.synodic.convert_many(x[ok], d["own"].et[ok], self.own.frame, OWN.VIEWS[self.view.currentData()])
        return (REFINED, f"refined: {f.name}", out) if self.refined() else (MODEL[key], SHORT[key], out)

    def draw(self):
        if self._data is None:
            return
        self._draw_scene()
        self._draw_flat()

    def _burn_points(self):
        """(number, position in the frame shown) of the velocity changes."""
        if self._r is None:
            return []
        d = self._data
        t = d["own"].et
        return [(b, np.array([np.interp(b.et, t, d["X"][:, j]) for j in range(3)])) for b in self._r["intervals"]["burns"]]

    def _draw_scene(self):
        d, s = self._data, self.scene
        X = d["X"][:, :3]
        lo, hi = X.min(axis=0), X.max(axis=0)
        ext = float((hi - lo).max()) / 2
        c = (lo + hi) / 2
        self._place = lambda p: (np.asarray(p, float) - c) / ext
        s.begin(1.0)
        legend, seen = [(FILE, "the file")], [self._place(X)]
        self._moving = []
        for name, P in d["bodies"].items():
            Q = self._place(P)
            color = BODY_COLOR.get(name, (190, 190, 200))
            near = float(np.linalg.norm(P - X, axis=1).min()) / ext
            real = RADIUS.get(name, 0.0) / d["unit"] / ext
            moves = np.ptp(Q, axis=0).max() > 0.05                    # then it is near the line only for a moment
            size = max(real, min(0.03 if name in ("EARTH", "SUN") else 0.022, np.inf if moves else 0.78 * near))
            it = s.body(name, [0, 0, 0], size, color)
            label = s.label([0, 0, 0], name.title())
            self._moving.append((it, label, Q, size, np.zeros(3)))
            if moves:
                s.line(Q, color, 1.2, 0.7)
                legend.append((color, f"path of the {name.title()}" if name in ("SUN", "MOON", "EARTH") else f"path of {name.title()}"))
            seen.append(Q[[0, len(Q) // 2, -1]])
        if d["synodic"]:
            m = OWN._circular(OWN.VIEWS[self.view.currentData()])
            for k, (x, y, *_) in m.lagrange_points().items():
                q = self._place([x, y, 0.0])
                if np.abs(q).max() < 1.6:
                    s.points(q, (255, 90, 200), 6)
                    s.label(q + [0, 0, 0.03], k, (255, 150, 220))
        m = self._model()
        if m is not None:
            color, name, Y = m
            Y = Y[np.isfinite(Y[:, 0]), :3]
            Q = self._place(Y)
            Q = Q[np.abs(Q).max(axis=1) < 4.0]
            s.line(Q, color, 2.0, 0.9)
            if self.refined():
                seen.append(Q)
            legend.append((color, name))
        s.line(self._place(X), FILE, 2.4)
        for b, p in self._burn_points():
            s.points(self._place(p), BURN, 9)
            s.label(self._place(p) - [0, 0, 0.05], f"{b.size:.3g} m/s", (255, 170, 170))
        self._craft = s.points(self._place(X[0]), (255, 235, 130), 10)
        s.set_legend(legend)
        s.fit(np.vstack(seen))
        self._move()

    def _move(self, *_):
        """The spacecraft and the bodies at the moment of the slider."""
        d = self._data
        if d is None:
            return
        o = d["own"]
        et = o.et[0] + (o.et[-1] - o.et[0]) * self.slider.value() / STEPS
        at = lambda A: np.array([np.interp(et, o.et, A[:, j]) for j in range(A.shape[1])])  # noqa: E731
        x = at(d["X"])
        self._craft.setData(pos=self._place(x[:3])[None])
        for k, (it, label, Q, size, old) in enumerate(self._moving):
            p = at(Q)
            it.translate(*(p - old))
            label.setData(pos=p + [0, 0, size + 0.03])
            self._moving[k] = (it, label, Q, size, p)
        day = (et - o.et[0]) / DAY
        near = min(((np.linalg.norm(at(P) - x[:3]) * d["unit"], b) for b, P in d["bodies"].items()), default=None)
        self.now.setText(f"{spice.et2utc(float(et), 'ISOC', 0).replace('T', ' ')} UTC, day {day:.2f}" + (f"\n{near[0]:,.0f} km from {_named(near[1])}" if near else ""))
        if not self._timer.isActive():
            self._write_theory()

    def _play(self, on):
        self.play.setText("❚❚ Stop" if on else "▶ Play")
        if on:
            if self.slider.value() == STEPS:
                self.slider.setValue(0)
            self._timer.start()
        else:
            self._timer.stop()

    def _tick(self):
        if self.slider.value() == STEPS:
            self.play.setChecked(False)
        else:
            self.slider.setValue(self.slider.value() + 1)

    def _draw_flat(self):
        d = self._data
        u = "" if d["synodic"] else " [km]"
        m = self._model()
        for p, j, name in ((self.top, 1, "y"), (self.side, 2, "z")):
            p.clear()
            p.addLegend(offset=(10, 10))
            p.getPlotItem().setLabel("bottom", f"x{u}")
            p.getPlotItem().setLabel("left", f"{name}{u}")
            for b, P in d["bodies"].items():
                color = BODY_COLOR.get(b, (190, 190, 200))
                if np.ptp(P, axis=0).max() > 0.02 * np.ptp(d["X"][:, :3], axis=0).max():
                    p.plot(P[:, 0], P[:, j], pen=pen(color, 1.2, "dash"))
                p.plot([P[-1, 0]], [P[-1, j]], pen=None, symbol="o", symbolSize=12 if b in ("EARTH", "SUN") else 9, symbolBrush=color, symbolPen=None, name=b.title())
            if m is not None:
                color, label, Y = m
                near = np.abs(Y[:, :3] - np.nanmean(d["X"][:, :3], axis=0)).max(axis=1) < 3 * np.ptp(d["X"][:, :3], axis=0).max()
                p.plot(np.where(near, Y[:, 0], np.nan), np.where(near, Y[:, j], np.nan), pen=pen(color, 1.8), connect="finite", name=label)
            p.plot(d["X"][:, 0], d["X"][:, j], pen=pen(FILE, 2.2), name="the file")
            B = self._burn_points()
            if B:
                p.plot([q[0] for _b, q in B], [q[j] for _b, q in B], pen=None, symbol="star", symbolSize=13, symbolBrush=BURN, symbolPen=(60, 60, 60), name="velocity change")
            p.autoRange()

    def _draw_errors(self):
        r, o = self._r, self.own
        iv = r["intervals"]
        self.whole.getPlotItem().setTitle("The same start flown with each model" + (", with the velocity changes found" if iv["burns"] else "") + ": distance from the file")
        for p in (self.whole, self.piece):
            p.clear()
            p.addLegend(offset=(10, 10))
        for f in r["flights"]:
            ok = np.isfinite(f.km) & (f.km > 1e-6)                          # 1 mm: below is rounding
            self.whole.plot(o.days[ok], f.km[ok], pen=pen(MODEL[f.key], 1.8), name=SHORT[f.key])
        for q in [self.refined()] if self.refined() else []:
            ok = np.isfinite(q.km) & (q.km > 1e-6)
            self.whole.plot(o.days[ok], q.km[ok], pen=pen(REFINED, 1.6, "dash"), name=f"refined: {q.name}")
        mid = (o.days[1:] + o.days[:-1]) / 2
        for key, m in iv["models"].items():
            ok = np.isfinite(m["ms"]) & (m["ms"] > 1e-7)
            self.piece.plot(mid[ok], m["ms"][ok], pen=pen(MODEL[key], 1.4), name=SHORT[key])
        if iv["burns"]:
            self.piece.plot([(b.et - o.et[0]) / DAY for b in iv["burns"]], [b.size for b in iv["burns"]], pen=None, symbol="star", symbolSize=15, symbolBrush=BURN,
                            symbolPen=(60, 60, 60), name="velocity change")
        for p in (self.whole, self.piece):
            p.autoRange()

    # ---- the tabs that are written only when they are looked at
    def _tab(self, *_):
        w = self.tabs.shown()
        if self.own is None:
            return
        self._write_theory()
        if w is self.states:
            self._fill_states()

    def _write_theory(self):
        """What the Theory panel shows for this file and for the moment on the slider."""
        own, r = self.own, self._r
        if own is None:
            return
        if r is not None:
            q = self.refined()
            key = (id(r), id(q), current_theme())
            if key != getattr(self, "_maths_key", None):
                self._maths_key = key
                self.maths.set_math(lambda: own_html(r, current_theme(), q))
        et, view = own.et[0] + (own.et[-1] - own.et[0]) * self.slider.value() / STEPS, self.view.currentData()
        key = (id(own), et, view, current_theme())
        if key != getattr(self, "_convert_key", None):
            self._convert_key = key
            self.convert.set_math(lambda: point_html(own, et, view, current_theme()))

    def _fill_states(self):
        key = (id(self.own), self.view.currentData())
        if key == getattr(self, "_states_key", None):
            return
        self._states_key = key
        o = self.own.thin(300)
        X = o.view(self.view.currentData())
        u = ("LU", "LU/TU") if self._data["synodic"] else ("km", "km/s")
        self.states.setHorizontalHeaderLabels(["Date (UTC)", "Day", *(f"{q} [{u[0]}]" for q in "xyz"), *(f"v{q} [{u[1]}]" for q in "xyz")])
        digits = (9, 9) if self._data["synodic"] else (3, 6)
        self.states.fill([[d.replace("T", " "), f"{t:.5f}", *(f"{v:.{digits[0]}f}" for v in x[:3]), *(f"{v:.{digits[1]}f}" for v in x[3:])]
                          for d, t, x in zip(spice.et2utc(o.et, "ISOC", 3), o.days, X)])

    def theme_changed(self):
        self._maths_key = None
        if self._data is not None:
            self._draw_flat()
        if self._r is not None:
            self._draw_errors()
        self._tab()

    # ---- files and sessions
    def save(self, path=None):
        if self.own is None:
            return None
        key = self.view.currentData()
        if path is None:
            kinds = "Table (*.csv)" + ("" if OWN.VIEWS[key].synodic else ";;CCSDS OEM (*.oem)")
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the trajectory", f"{Path(self.own.name).stem}_{key.replace('/', '_').replace('*', '')}.csv", kinds)
            if not path:
                return None
        try:
            OWN.write(self.refined().trajectory() if self.refined() else self.own, path, key)
        except (ValueError, OSError) as e:
            self.win.log(f"not saved: {e}")
            self.note("Not saved", "warn")
            return None
        self.win.log(f"saved {path}")
        self.note(f"Saved {Path(path).name}", "ok")
        return path

    def selection(self):
        return None if self.path in (None, EXAMPLE) else str(self.path)

    def restore_selection(self, value):
        if isinstance(value, str) and Path(value).is_file():
            keep = {box: box.currentData() for box in (self.frame, self.times, self.length, self.scale, self.view)}
            self.open(value)
            for box, key in keep.items():                               # together: one by one they may not fit each other
                box.blockSignals(True)
                box.setCurrentIndex(max(box.findData(key), 0))
                box.blockSignals(False)
            self._table_changed()
            self._view_changed()


def _named(body):
    return f"the {body.title()}" if body in ("SUN", "MOON", "EARTH") else body.title()
