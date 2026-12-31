"""Interplanetary transfer: planets, moons' planets, asteroids and comets; and the direct transfer to the Moon."""
from __future__ import annotations

import html
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import workflows as S
from .flyby_tab import GravityAssistTab
from .theme import BODY_COLORS, tokens
from .views import Animation, Scene3D, Table, pen, plot2d

from .common import AU, LEG_COLORS, NAMES, Page, _button, _date_edit, _group, _ispin, _mjd, _spin, col, nm

# =================================================================== MGA
MISSIONS = ["One way", "Sample return (back to Earth)"]


def _hms(sec):
    s = abs(sec)
    return f"T{'−' if sec < 0 else '+'}{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"


class TransferPage(Page):
    title = "Interplanetary"
    MAIN_TABS = ("Trajectory (3D)", "Animation", "Flybys", "Δv budget", "Gravity assist")
    MORE_INPUTS = ("Time of flight", "Details", "Optimisation", "Full-ephemeris refinement", "Flyby sequence")

    RESULT_COLUMNS = ["#", "Mission", "Departure", "Launch", "C3 [km²/s²]", "Elapsed [d]", "Onboard Δv [km/s]",
                      "Arr./entry v∞", "Target ephemeris", "Encounter", "Check"]

    SOLUTIONS = "Solutions (select one to show it, two to compare them)"
    SEARCH = (dict(gens=1200, restarts=4, hops=60), dict(gens=1200, restarts=8, hops=240))        # normal, thorough

    def __init__(self, win):
        super().__init__(win)
        self._guess = None                  # (sequence, decision vector) of the solution stored with a body
        self.result = None
        self.spec = None
        self._fb = []
        # route
        self.mission = QtWidgets.QComboBox()
        self.mission.addItems(MISSIONS)
        self.mission.currentIndexChanged.connect(self._mission_changed)
        self.dep = QtWidgets.QComboBox()
        self.dep.addItems([p.capitalize() for p in S.PLANETS])
        self.dep.setCurrentText("Earth")
        self.dep.currentTextChanged.connect(lambda *_: (self._lunar_enable(), self.suggest()))
        self.flybys = QtWidgets.QListWidget()
        self.flybys.setMaximumHeight(96)
        self.fb_pick = QtWidgets.QComboBox()
        self.fb_pick.addItems([p.capitalize() for p in S.PLANETS])
        self.fb_pick.setCurrentText("Venus")
        row = QtWidgets.QHBoxLayout()
        for txt, tip, fn in (("+", "add the body at the end", self._fb_add), ("−", "remove the selected flyby", self._fb_del),
                             ("▲", "move up", lambda: self._fb_move(-1)), ("▼", "move down", lambda: self._fb_move(1))):
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(tip)
            b.setFixedWidth(34)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.fbw = QtWidgets.QWidget()
        fl = QtWidgets.QVBoxLayout(self.fbw)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.addWidget(self.flybys)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.fb_pick, 1)
        top.addLayout(row)
        fl.addLayout(top)
        self.b_star = _button("Find the flybys")
        self.b_star.setToolTip("Evaluates every flyby sequence in the launch window and lists those with the smallest Δv. The planets that may be "
                               "used, their number and the maximum time of flight are under More options.")
        self.b_star.clicked.connect(self.find_flybys)
        fl.addWidget(self.b_star)
        self.target = QtWidgets.QLineEdit("Mars")
        self.target.setPlaceholderText("planet, or asteroid/comet (e.g. Bennu, Apophis, 2000 SG344)")
        self.target.editingFinished.connect(self._lunar_enable)
        look = _button("Look up")
        look.clicked.connect(lambda: self.resolve())
        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(self.target, 1)
        trow.addWidget(look)
        tw = QtWidgets.QWidget()
        tw.setLayout(trow)
        trow.setContentsMargins(0, 0, 0, 0)
        self.target_info = QtWidgets.QLabel("")
        self.target_info.setWordWrap(True)
        self.target_info.setObjectName("hint")
        self.tsource = QtWidgets.QComboBox()
        self.tsource.addItems(["JPL Horizons (bundled kernel, or downloaded)", "SBDB elements (two-body, screening)"])
        self.tsource.setToolTip("ephemeris of a small-body target; planets always come from DE440")
        self.tsource.currentIndexChanged.connect(self._source_changed)
        self.lga_dep = QtWidgets.QCheckBox("Lunar flyby at Earth departure")
        self.lga_dep.setToolTip("Moon gravity assist between the departure manoeuvre from LEO and the escape (patched conics)")
        self.lga_ret = QtWidgets.QCheckBox("Lunar flyby before Earth capture (return)")
        self.lga_ret.setToolTip("Moon gravity assist on the way in, then capture into LEO (time-reversed departure)")
        self.route_group = _group("Route", [("Target", tw), self.target_info, ("Flybys (in order)", self.fbw)])
        self.form.addWidget(self.route_group)
        self.target.textChanged.connect(self._moon_or_planet)
        # sample return
        self.stay0 = _spin(30.0, 1.0, 2000.0, 10.0, 0, "d")
        self.stay1 = _spin(500.0, 5.0, 3000.0, 10.0, 0, "d")
        self.vdep_ret = _spin(3.0, 0.0, 8.0, 0.25, 2, "km/s")
        self.ventry = _spin(6.0, 0.5, 12.0, 0.25, 2, "km/s")
        self.srgroup = _group("Sample return", [("Stay at the target, min", self.stay0), ("Stay, max", self.stay1),
                                                ("Departure v∞ from the target, max", self.vdep_ret),
                                                ("Earth arrival v∞, max (entry)", self.ventry)])
        self.form.addWidget(self.srgroup)
        # timing
        self.l0, self.l1 = _date_edit("2030-01-01"), _date_edit("2032-12-31")
        self.tof = QtWidgets.QTableWidget(0, 3)
        self.tof.setHorizontalHeaderLabels(["Leg", "Min TOF [d]", "Max TOF [d]"])
        self.tof.verticalHeader().setVisible(False)
        self.tof.horizontalHeader().setStretchLastSection(True)
        self.tof.setMinimumHeight(120)
        self.tof.setMaximumHeight(170)
        sug = _button("Suggest leg times")
        sug.clicked.connect(self.suggest)

        # model
        self.model = QtWidgets.QComboBox()
        self.model.addItems(["Unpowered flybys + deep-space manoeuvres", "Powered flybys (manoeuvre at periapsis)"])
        self.arrival = QtWidgets.QComboBox()
        self.arrival.addItems(["Rendezvous", "Flyby", "Orbit insertion"])
        self.rp = _spin(3700.0, 100.0, 5e6, 100.0, 0, "km")
        self.ecc = _spin(0.0, 0.0, 0.99, 0.05, 2)
        self.vinf = _spin(4.0, 0.0, 12.0, 0.25, 2, "km/s")
        self.effort = QtWidgets.QComboBox()
        self.effort.addItems(["Normal", "Thorough (5 times longer)"])
        self.effort.setToolTip("Thorough: twice as many independent searches, each with four times as many steps in its second part")
        self.arrival.currentTextChanged.connect(self._arrival_changed)
        self.launch_group = _group("Launch and arrival", [
            ("Launch from", self.l0), ("Launch to", self.l1), ("Launch v∞, at most", self.vinf), ("Arrival", self.arrival),
            ("Periapsis of the orbit", self.rp), ("Its eccentricity", self.ecc)])
        self.form.addWidget(self.launch_group)
        go = _button("Design trajectory", primary=True)
        go.clicked.connect(self.design)
        self.form.addWidget(go)
        self.b_rocket = _button("Choose a rocket for it")
        self.b_rocket.setToolTip("Takes the launch energy of the selected solution to the Rockets page")
        self.b_rocket.setEnabled(False)
        self.b_rocket.clicked.connect(self.to_rockets)
        self.form.addWidget(self.b_rocket)
        self.form.addWidget(_group("Time of flight", [self.tof, sug]))
        self.form.addWidget(_group("Details", [
            ("Mission", self.mission), ("Departure", self.dep), ("Target ephemeris", self.tsource), ("Flyby model", self.model),
            ("Search", self.effort), self.lga_dep, self.lga_ret]))
        self.objective = QtWidgets.QComboBox()
        self.objective.addItems(["Minimum Δv over the launch window", "Launch window: best Δv per launch date",
                                 "Δv versus time of flight (trade-off)"])
        self.objective.currentIndexChanged.connect(self._objective_changed)
        self.bin = _spin(15.0, 3.0, 120.0, 1.0, 0, "d")
        self.bin.setToolTip("launch-date step of the scan: the problem is optimised once per step")
        self.ncaps = _ispin(8, 3, 25)
        self.ncaps.setToolTip("number of time-of-flight caps between the shortest and longest total TOF")
        self.c3_price = _spin(60.0, 0.0, 500.0, 10.0, 0, "m/s")
        self.c3_price.setToolTip("Onboard Δv that is worth 1 km²/s² of launch energy. Large rockets lose about 2 % of their payload "
                                 "per km²/s², as much as 60 m/s of propellant at 320 s. 0: launch energy is free up to the limit.")
        self.form.addWidget(_group("Optimisation", [("Optimise for", self.objective), ("Launch-date step", self.bin),
                                                    ("Trade-off points", self.ncaps), ("1 km²/s² of C3 is worth", self.c3_price)]))
        self.ref_mode = QtWidgets.QComboBox()
        self.ref_mode.addItems(["Continuity (patched-conic impulses as the initial guess)",
                                "Minimum Δv (NLP, then continuity)"])
        self.ref_pts = _ispin(8, 2, 16)
        self.fb_alt = _spin(0.0, 0.0, 1e6, 100.0, 0, "km")
        self.fb_alt.setSpecialValueText("minimum (safe altitude)")
        self.fb_alt.setToolTip("terminal flyby: aimed periapsis altitude")
        self.fb_beta = _spin(-1.0, -1.0, 360.0, 5.0, 1, "°")
        self.fb_beta.setSpecialValueText("natural approach plane")
        self.fb_beta.setToolTip("terminal flyby: aimed B-plane angle (from T towards R)")
        self.entry_gamma = _spin(-8.2, -30.0, -0.5, 0.1, 2, "°")
        self.entry_gamma.setToolTip("Earth return: flight-path angle at the 125 km entry interface")
        self.ref_iter = _ispin(60, 10, 1000, 10)
        self.ref_iter.setToolTip("iteration limit of the Newton correction and of the minimum-Δv search")
        ref = _button("Multiple shooting in DE440 (selected solution)")
        ref.clicked.connect(self.refine)
        cmpb = _button("Compare target ephemerides (screening vs Horizons)")
        cmpb.clicked.connect(self.compare_sources)
        self.form.addWidget(_group("Full-ephemeris refinement", [
            ("Mode", self.ref_mode), ("Patch points per leg", self.ref_pts), ("Iterations", self.ref_iter),
            ("Flyby arrival: aim altitude", self.fb_alt), ("Flyby arrival: B-plane angle", self.fb_beta),
            ("Earth entry: flight-path angle", self.entry_gamma), ref, cmpb]))
        # sequence search
        self.cands = {}
        cw = QtWidgets.QWidget()
        cl = QtWidgets.QHBoxLayout(cw)
        cl.setContentsMargins(0, 0, 0, 0)
        for p in ("Venus", "Earth", "Mars", "Jupiter"):
            c = QtWidgets.QCheckBox(p)
            c.setChecked(p != "Jupiter")
            self.cands[p.upper()] = c
            cl.addWidget(c)
        self.maxfb = _ispin(3, 1, 5)
        self.max_years = _spin(0.0, 0.0, 30.0, 0.5, 1, "years")
        self.max_years.setSpecialValueText("automatic")
        self.form.addWidget(_group("Flyby sequence", [("May be used", cw), ("At most", self.maxfb),
                                                          ("Maximum time of flight", self.max_years)]))
        self.results = Table(self.RESULT_COLUMNS)
        self.results.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.results.itemSelectionChanged.connect(self.show_selected)
        self.solutions_label = self.add_bottom(self.SOLUTIONS, self.results).findChild(QtWidgets.QLabel)
        self.solutions_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)     # never widens the page
        self.solutions_label.linkActivated.connect(self.search_longer)
        self._longer = False                                  # the next search is a thorough one, whatever the box says
        self.finish()
        # views
        self.scene = Scene3D()
        self.tabs.addTab(self.scene, "Trajectory (3D)")
        self.anim_view = QtWidgets.QComboBox()
        self.anim_view.currentIndexChanged.connect(self.load_animation)
        self.anim_view.setToolTip("Frame of the animation")
        self.anim_view.setMaximumWidth(170)
        self.anim = Animation()
        self.anim.time_bar.layout().insertWidget(0, self.anim_view)
        self.tabs.addTab(self.anim, "Animation")
        fbtab = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(fbtab)
        self.fbtable = Table(["Body", "Date", "v∞ in", "v∞ out", "Altitude [km]", "Turn [°]", "Δv [km/s]", "B-plane θ [°]",
                              "Status"])
        self.fbtable.itemSelectionChanged.connect(self.show_flyby)
        self.fbtable.setMaximumHeight(140)
        self.fbanim = Animation()
        self.fbplot = plot2d("Flyby geometry (planet-centred, flyby plane)", "x [planet radii]", "y [planet radii]",
                             equal=True)
        # 3D Hyperbolic Flyby Geometry & B-Plane Targeter sub-tab
        bp_w = QtWidgets.QWidget()
        bp_v = QtWidgets.QVBoxLayout(bp_w)
        bp_v.setContentsMargins(2, 2, 2, 2)
        bp_v.setSpacing(4)
        self.fb_bplane_lbl = QtWidgets.QLabel("Select a flyby row above to inspect its 3D hyperbolic geometry & B-plane.")
        self.fb_bplane_lbl.setWordWrap(True)
        self.fb_bplane_lbl.setStyleSheet(
            "background:#111827; color:#dce7f8; border:1px solid #24334d; border-radius:6px; "
            "padding:6px 10px; font-family:Menlo,Consolas,monospace; font-size:11px;"
        )
        self.fb_bplane_lbl.setMinimumHeight(66)              # three lines
        bp_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.fb_bplane_scene = Scene3D()
        self.fb_bplane_2d = plot2d("Aiming point in the B-plane", "B·T [km]", "B·R [km]", equal=True)
        self.fb_bplane_2d.invertY(True)                      # R points down, as in navigation and in the tab Gravity assist
        bp_split.addWidget(self.fb_bplane_scene)
        bp_split.addWidget(self.fb_bplane_2d)
        bp_split.setSizes([600, 420])
        bp_v.addWidget(self.fb_bplane_lbl)
        bp_v.addWidget(bp_split, 1)

        sub = QtWidgets.QTabWidget()
        sub.addTab(bp_w, "3D Geometry && B-Plane")
        sub.addTab(self.fbanim, "3D, animated")
        sub.addTab(self.fbplot, "Flyby plane")
        self.fbtable.setMinimumHeight(84)
        fv.addWidget(self.fbtable)
        fv.addWidget(sub, 1)
        self.tabs.addTab(fbtab, "Flybys")
        self.b_lesson = _button("Explain this flyby")
        self.b_lesson.setToolTip("Opens the tab Gravity assist with the numbers of this flyby")
        self.b_lesson.clicked.connect(self.explain_flyby)
        sub.setCornerWidget(self.b_lesson)
        self.budget = QtWidgets.QTextBrowser()
        self.tabs.addTab(self.budget, "Δv budget")
        self.lesson = GravityAssistTab(self)
        self.tabs.addTab(self.lesson, "Gravity assist")
        self.tabs.currentChanged.connect(self._lesson_open)
        ot = QtWidgets.QWidget()
        ov = QtWidgets.QVBoxLayout(ot)
        self.opt1 = plot2d("Best Δv per launch date (click a point to show that solution)", "launch", "Δv [km/s]",
                           dates=True)
        self.opt2 = plot2d("Launch C3", "launch", "C3 [km²/s²]", dates=True)
        self.opt3 = plot2d("Δv versus total time of flight (click a point to show that solution)", "time of flight [d]",
                           "Δv [km/s]")
        for w_ in (self.opt1, self.opt2, self.opt3):
            ov.addWidget(w_)
        self.opt3.hide()
        self.tabs.addTab(ot, "Optimisation")
        self._opt_tab = ot
        et = QtWidgets.QSplitter()
        self.eph_text = QtWidgets.QTextBrowser()
        self.eph_res = plot2d("Newton residual", "iteration", "|F|")
        self.eph_res.getPlotItem().setLogMode(y=True)
        et.addWidget(self.eph_text)
        et.addWidget(self.eph_res)
        et.setSizes([700, 400])
        self.tabs.addTab(et, "Ephemeris model")
        self._eph_tab = et
        self.compare = QtWidgets.QTextBrowser()
        self.tabs.addTab(self.compare, "Compare / details")
        self._arrival_changed(self.arrival.currentText())
        self._mission_changed()
        self._objective_changed()
        from .. import route
        self.open_target(route.to_body("mars"))
        self.draw_empty()

    def _objective_changed(self, *_):
        k = self.objective.currentIndex()
        self.bin.setEnabled(k == 1)
        self.ncaps.setEnabled(k == 2)

    # ---- form state
    def sample_return(self):
        return self.mission.currentIndex() == 1

    def _mission_changed(self, *_):
        sr = self.sample_return()
        self.srgroup.setVisible(sr)
        if hasattr(self, "objective"):
            if sr:
                self.objective.setCurrentIndex(0)
            self.objective.setEnabled(not sr)
        self.fbw.setEnabled(not sr)
        self.arrival.setEnabled(not sr)
        if sr:
            self.dep.setCurrentText("Earth")
            self.arrival.setCurrentText("Rendezvous")
        self.dep.setEnabled(not sr)
        self._lunar_enable()
        self.suggest()

    def screening(self):
        return self.tsource.currentIndex() == 1

    def _source_changed(self, *_):
        t = self.target.text().strip().lower()
        if t in self.win.targets and self.win.targets[t].small is not None:
            self.win.targets.pop(t)                       # re-resolved with the chosen ephemeris on the next use
            self.target_info.setText("ephemeris changed: press Look up or Design")

    def _lunar_enable(self):
        self.lga_dep.setEnabled(self.dep.currentText() == "Earth")
        self.lga_ret.setEnabled(self.sample_return() or self.target.text().strip().upper() == "EARTH")
        for c in (self.lga_dep, self.lga_ret):
            if not c.isEnabled():
                c.setChecked(False)

    def _arrival_changed(self, t):
        f = self.launch_group.layout()
        for w in (self.rp, self.ecc):
            f.setRowVisible(w, t == "Orbit insertion")

    # ---- a target chosen in the atlas (halo.route)
    def open_target(self, r):
        """Fill the form for a body of the atlas: its route, launch window and arrival."""
        p = r.preset
        if r.target.upper() != "MOON" and r.target.upper() not in S.PLANETS:
            tg = S.resolve_target(r.target)
            tg.name = r.name
            self.win.add_target(r.name, tg)
        planet = r.target.upper() in S.PLANETS
        if p.get("rp"):
            self.rp.setValue(p["rp"])
            self.ecc.setValue(p["ecc"])
        self.objective.setCurrentIndex(0)
        self.configure(r.name, flybys=p.get("flybys", ()), launch=p.get("launch"), tof=p.get("tof"),
                       arrival=p.get("arrival", "Orbit insertion" if planet else "Rendezvous"))
        if p.get("vinf_max"):
            self.vinf.setValue(p["vinf_max"])
        x = p.get("x")
        self._guess = (tuple(self.sequence()), tuple(x)) if x else None
        self.suggest()
        note = r.note or p.get("note", "")
        if note:
            self.target_info.setText((self.target_info.text() + "\n" + note).strip())

    def _moon_or_planet(self, *_):
        """A transfer to the Moon has no flybys and no launch v∞."""
        self.route_group.layout().setRowVisible(self.fbw, not self.moon_target())

    def moon_target(self):
        return self.target.text().strip().upper() == "MOON"

    def to_rockets(self):
        """Launch energy of the selected solution, for the rockets page."""
        sol = self.selected()
        from .mission_card import picture
        self.tabs.setCurrentIndex(0)
        self.win.mission["pictures"] = dict(trajectory=picture(self.scene, labels=True))
        page = self.win.page["LaunchVehiclePage"]
        page.receive(self.win.mission["card"])
        self.win.show_page(page)
        return sol

    # ---- route editing
    def _fb_add(self):
        self.flybys.addItem(self.fb_pick.currentText())
        self.suggest()

    def _fb_del(self):
        for it in self.flybys.selectedItems():
            self.flybys.takeItem(self.flybys.row(it))
        self.suggest()

    def _fb_move(self, d):
        r = self.flybys.currentRow()
        if r < 0 or not 0 <= r + d < self.flybys.count():
            return
        it = self.flybys.takeItem(r)
        self.flybys.insertItem(r + d, it)
        self.flybys.setCurrentRow(r + d)
        self.suggest()

    def sequence(self):
        if self.sample_return():
            return ["EARTH", self.target_key()]
        return [self.dep.currentText().upper()] + [self.flybys.item(i).text().upper()
                                                   for i in range(self.flybys.count())] + [self.target_key()]

    def target_key(self):
        t = self.target.text().strip()
        if t.upper() in S.PLANETS or t.upper() == "MOON":
            return t.upper()
        return self.win.targets.get(t.lower(), S.Target("?", t)).key

    def configure(self, target, *, mission=0, flybys=(), launch=None, tof=None, arrival="Rendezvous"):
        """Set the form (used by the NEO catalogue presets)."""
        self.mission.setCurrentIndex(mission)
        self.dep.setCurrentText("Earth")
        self.flybys.clear()
        for f in flybys:
            self.flybys.addItem(f)
        self.target.setText(target)
        if not self.sample_return():
            self.arrival.setCurrentText(arrival)
        if launch:
            self.l0.setDate(QtCore.QDate.fromString(S.mjd2000_to_date(launch[0]), "yyyy-MM-dd"))
            self.l1.setDate(QtCore.QDate.fromString(S.mjd2000_to_date(launch[1]), "yyyy-MM-dd"))
        self._lunar_enable()
        self._tof_override = tof
        tg = self.win.targets.get(target.strip().lower())
        if tg is not None:
            self._show_target_info(tg)
        elif target.strip().upper() in S.PLANETS:
            self.target_info.setText("")
        elif target.strip().upper() == "MOON":
            self.target_info.setText("Direct transfer from a low Earth orbit of 185 km to a circular orbit about the Moon")

    def resolve(self, then=None):
        t = self.target.text().strip()
        if t.upper() in S.PLANETS or t.upper() == "MOON":
            self.target_info.setText("")
            self._lunar_enable()
            if then:
                then()
            return
        if t.lower() in self.win.targets:
            self._show_target_info(self.win.targets[t.lower()])
            if then:
                then()
            return

        def done(tg):
            if self.screening():
                tg = S.screening_target(tg)
            elif tg.small is not None and not tg.small.use_spk:
                # outside the catalogue: Horizons over the span the design can evaluate (needs the network)
                lo, hi = _mjd(self.l0) - 30, _mjd(self.l1) + sum(b for _, b in (self.tof_bounds() or [(0, 1500)])) + 60
                if self.sample_return():
                    lo, hi = lo, hi + self.stay1.value() + 1500

                def got(tg2, t=t):
                    self.win.add_target(t, tg2)
                    self._show_target_info(tg2)
                    self.suggest()
                    if then:
                        then()
                self.win.add_target(t, tg)
                self._show_target_info(tg)
                self.win.log(f"{tg.small.name}: requesting a Horizons ephemeris (screening elements kept if it fails)")
                self._pending_then = then
                self.run("horizons_target", got, target=tg, mjd0=lo, mjd1=hi)
                return
            self.win.add_target(t, tg)
            self._show_target_info(tg)
            self.suggest()
            if then:
                then()
        self.run("resolve_target", done, text=t)

    def _show_target_info(self, tg):
        if tg.small is None:
            self.target_info.setText("")
            return
        el = tg.small.elements
        info = tg.small.source_info()
        if tg.small.use_spk:
            sol = info.get("solution") or {}
            cov = info.get("coverage")
            src = (f"ephemeris: {info['source']}, orbit solution {sol.get('orbit_id', '?')} ({str(sol.get('soln_date', ''))[:10]}), "
                   f"coverage {S.spice.et2utc(cov[0], 'ISOC', 0)[:10]} to {S.spice.et2utc(cov[1], 'ISOC', 0)[:10]}"
                   if cov else f"ephemeris: {info['source']}")
        else:
            src = "ephemeris: SBDB osculating elements, two-body (screening only)"
        self.target_info.setText(f"{tg.small.name}: a = {el['a']:.3f} AU, e = {el['e']:.3f}, i = {el['i']:.2f}°\n{src}")

    def suggest(self):
        seq = self.sequence()
        if "?" in seq or "MOON" in seq:
            return
        legs = list(zip(seq[:-1], seq[1:]))
        if self.sample_return():
            legs.append((seq[-1], "EARTH"))
        try:
            tofs = [S.suggest_tof(self.win.bodies, [a, b])[0] for a, b in legs]
        except Exception:  # noqa: BLE001
            return
        ov = getattr(self, "_tof_override", None)
        if ov:
            for i, v in enumerate(ov[: len(tofs)]):
                tofs[i] = tuple(v)
            self._tof_override = None
        self._tof_seq = (tuple(seq), self.sample_return())
        self.tof.setRowCount(0)
        for i, (a, b) in enumerate(legs):
            self.tof.insertRow(i)
            lab = f"{nm(a)} → {nm(b)}" + (" (return)" if self.sample_return() and i == len(legs) - 1 else "")
            it = QtWidgets.QTableWidgetItem(lab)
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            self.tof.setItem(i, 0, it)
            self.tof.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{tofs[i][0]:.0f}"))
            self.tof.setItem(i, 2, QtWidgets.QTableWidgetItem(f"{tofs[i][1]:.0f}"))

    def tof_bounds(self):
        return [(float(self.tof.item(i, 1).text()), float(self.tof.item(i, 2).text())) for i in range(self.tof.rowCount())]

    def make_spec(self):
        seq = self.sequence()
        if getattr(self, "_tof_seq", None) != (tuple(seq), self.sample_return()):
            self.suggest()
        tofs = self.tof_bounds()
        arr = {"Rendezvous": "rendezvous", "Flyby": "flyby", "Orbit insertion": "orbit"}[self.arrival.currentText()]
        return S.MGASpec(seq[0], seq[1:-1], seq[-1], (_mjd(self.l0), _mjd(self.l1)), tofs[: len(seq) - 1],
                         encoding="mga-1dsm" if self.model.currentIndex() == 0 else "mga", arrival=arr,
                         vinf_max=self.vinf.value(), rp_target=self.rp.value() if arr == "orbit" else 0.0,
                         e_target=self.ecc.value() if arr == "orbit" else 0.0,
                         c3_price=self.c3_price.value() / 1000.0,
                         guess=self._guess[1] if self._guess and self._guess[0] == tuple(seq) and self.model.currentIndex() == 0 else ())

    # ---- design
    def design(self):
        self.resolve(then=self._design)

    def _design(self):
        if self.moon_target():
            a = _mjd(self.l0)
            self.run("moon_transfer_job", self._designed, mjd0=a, mjd1=min(_mjd(self.l1), a + 60.0),
                     h_moon=max(self.rp.value() - 1737.4, 50.0))
            return
        spec = replace(self.make_spec(), **self.effort_kw())
        self.spec = spec
        if self.sample_return():
            tofs = self.tof_bounds()
            self.run("design_sample_return", self._designed, target=spec.target, bodies=self.win.bodies,
                     launch=spec.launch, tof_out=tofs[0], tof_ret=tofs[-1], stay=(self.stay0.value(), self.stay1.value()),
                     vinf_launch=self.vinf.value(), vinf_dep_max=self.vdep_ret.value(),
                     vinf_entry_max=self.ventry.value(), gens=spec.gens, restarts=spec.restarts, hops=spec.hops)
        elif self.objective.currentIndex() == 1:
            self.run("launch_window_scan", self._designed, spec=spec, bodies=self.win.bodies, bin_days=self.bin.value())
        elif self.objective.currentIndex() == 2:
            self.run("dv_tof_tradeoff", self._designed, spec=spec, bodies=self.win.bodies, n=self.ncaps.value())
        else:
            self.run("design_mga", self._designed, spec=spec, bodies=self.win.bodies)

    DESIGN_JOBS = ("design_mga", "design_sample_return", "launch_window_scan", "dv_tof_tradeoff", "moon_transfer_job", "star_search_job")

    def session_payload(self, job):
        """The design result with what was added to its solutions since
        (DE440 refinement, lunar flybys, target-source comparison) and the spec."""
        if job in self.DESIGN_JOBS and self.result is not None:
            return dict(self.result, spec=self.spec)
        return None

    def _designed(self, r):
        if r.get("spec") is not None:
            self.spec = r["spec"]                         # a result reopened with a session
        self.result = r
        sols = r["solutions"]
        self.fill_results(keep=False)
        self.show_agreement(r.get("agreement"))
        if r.get("mode") == "star":
            self.solutions_label.setText(f"Sequences found, in order of Δv ({r['tried']} of the grid refined). Select one to take it "
                                         "into the form")
        if r.get("mode") not in ("moon", "star"):
            self.draw_optimisation(r)
        if sols:
            k = int(np.argmin([q["dv_total"] + self.c3_price.value() / 1000.0 * q["c3"] for q in sols])) if r.get("mode") in ("window", "tradeoff") else 0
            self.results.blockSignals(True)
            self.results.clearSelection()
            self.results.selectRow(k)
            self.results.blockSignals(False)
            self.show_selected()

    def show_agreement(self, a):
        """How many of the independent searches found the best solution, in the title of the table."""
        text, tip = self.SOLUTIONS, ""
        if a and a["of"] > 1:
            text += f" · {a['agree']} of {a['of']} searches found the best one"
            if a["of"] < self.SEARCH[1]["restarts"]:
                text += f" · <a href='longer' style='color:{tokens()['accent']}'>Search longer</a>"
            tip = (f"Halo ran {a['of']} independent searches; {a['agree']} ended within 10 m/s of the best solution. "
                   "Agreement does not prove global optimality.")
        self.solutions_label.setText(text)
        self.solutions_label.setToolTip(tip)

    def search_longer(self, *_):
        self._longer = True
        self.design()

    def effort_kw(self):
        k = 1 if self._longer else self.effort.currentIndex()
        self._longer = False
        return self.SEARCH[k]

    def candidate_row(self, i, sol):
        """One row of the solutions table, from the candidate's current state (lunar options, refinement)."""
        low = [n for n in sol["nodes"] if n["kind"] == "flyby" and not n["safe"]]
        check = "ok" if sol["ok"] else ("flyby below minimum altitude" if low else "check")
        if sol.get("mission") == "sample return" and sol["entry_vinf"] > self.ventry.value() + 1e-3:
            check = "entry v∞ above the limit"
        L = sol.get("lunar", {}).get("departure")
        dep = ("LEO + lunar flyby" if L and L.get("ok") and L["saving"] > 0 else "LEO, direct") \
            if sol["sequence"][0] == "EARTH" else nm(sol["sequence"][0])
        small = [k for k in dict.fromkeys(sol["sequence"]) if k in self.win.bodies.small]
        teph = ", ".join("Horizons" if self.win.bodies.small[k].use_spk else "SBDB elements" for k in small) or "DE440"
        R = sol.get("refined")
        enc = ("patched only" if not R else
               "accepted (DE440)" if all(p.get("accepted") for p in R["parts"]) else "refined, not accepted")
        return [i + 1, "-".join(nm(s) for s in sol["sequence"]), dep, sol["launch_date"], f"{sol['c3']:.2f}",
                f"{sol['tof_days']:.0f}", f"{sol['dv_total']:.3f}", f"{sol['arrival_vinf']:.2f}", teph, enc,
                check], (None if check == "ok" else (255, 120, 100))

    def fill_results(self, keep=True):
        if self.result is None:
            return
        cur = self.results.currentRow() if keep else -1
        if self.result.get("mode") == "moon":
            self.results.setHorizontalHeaderLabels(["#", "Mission", "Departure", "Launch", "C3 [km²/s²]", "Elapsed [d]",
                                                    "Injection + insertion Δv", "v∞ at the Moon", "Inclination [°]", "Model", "Check"])
            self.results.blockSignals(True)
            self.results.fill([[i + 1, "Earth–Moon", "LEO, 185 km", q["launch"], f"{q['best']['c3']:.2f}",
                                f"{q['best']['tof'] / 86400:.2f}", f"{q['best']['total']:.3f}", f"{q['best']['vinf']:.2f}",
                                f"{q['inc_deg']:.1f}", "integrated, DE440" if q["integrated"] else "patched conic", "ok"]
                               for i, q in enumerate(self.result["solutions"])])
            self.results.blockSignals(False)
            return
        self.results.setHorizontalHeaderLabels(self.RESULT_COLUMNS)
        out = [self.candidate_row(i, q) for i, q in enumerate(self.result["solutions"])]
        self.results.blockSignals(True)
        self.results.fill([o[0] for o in out], colors=[o[1] for o in out])
        if 0 <= cur < len(out):
            self.results.selectRow(cur)
        self.results.blockSignals(False)

    def comparison_html(self, a, b):
        """Two candidates side by side: where their Δv differs, manoeuvre by manoeuvre."""
        from .. import mission as M
        trs = [M.build_trajectory(q, lambda k, et: self.win.bodies.state(k, et), names=NAMES) for q in (a, b)]

        def cat(item):
            for key in ("injection", "deep-space", "rendezvous", "departure burn", "flyby", "arrival", "launch v∞",
                        "capture", "entry"):
                if key in item:
                    return key
            return item
        groups = {}
        for j, tr in enumerate(trs):
            for it in tr.meta["budget"]["items"]:
                g = groups.setdefault(cat(it["item"]), [0.0, 0.0, it["onboard"]])
                g[j] += it["dv"]
        rows = "".join(f"<tr><td>{html.escape(k)}{'' if v[2] else ' (launcher)'}</td><td align=right>{v[0] * 1e3:,.1f}</td>"
                       f"<td align=right>{v[1] * 1e3:,.1f}</td><td align=right>{(v[1] - v[0]) * 1e3:+,.1f}</td></tr>"
                       for k, v in groups.items())
        ob = [tr.meta["budget"]["onboard_total"] for tr in trs]
        hdr = [f"{q['launch_date']} → {q['arrival_date']} ({q['tof_days']:.0f} d)" for q in (a, b)]
        big = max(groups.items(), key=lambda kv: abs(kv[1][1] - kv[1][0]) if kv[1][2] else 0.0)
        return (f"<h3>Comparison: {'-'.join(nm(s) for s in a['sequence'])}</h3><table cellpadding=4>"
                f"<tr><th align=left>Manoeuvre</th><th>A: {hdr[0]}</th><th>B: {hdr[1]}</th><th>B − A</th></tr>"
                f"<tr><td>(m/s)</td><td></td><td></td><td></td></tr>{rows}"
                f"<tr><td><b>onboard total</b></td><td align=right><b>{ob[0] * 1e3:,.1f}</b></td><td align=right><b>"
                f"{ob[1] * 1e3:,.1f}</b></td><td align=right><b>{(ob[1] - ob[0]) * 1e3:+,.1f}</b></td></tr></table>"
                f"<p>Largest onboard difference: {html.escape(big[0])} ({(big[1][1] - big[1][0]) * 1e3:+,.1f} m/s). "
                f"Launch C3: {a['c3']:.2f} vs {b['c3']:.2f} km²/s²; arrival v∞ {a['arrival_vinf']:.3f} vs "
                f"{b['arrival_vinf']:.3f} km/s.</p>")

    def details_html(self, sol):
        """Drill-down: identity, provenance and solver diagnostics of the selected candidate."""
        from .. import mission as M
        src = "".join(f"<li>{nm(k)}: {html.escape(str(self.win.bodies.source_info(k).get('source')))}"
                      + (f", solution {self.win.bodies.source_info(k)['solution'].get('orbit_id')}"
                         if isinstance(self.win.bodies.source_info(k).get("solution"), dict) else "") + "</li>"
                      for k in dict.fromkeys(sol["sequence"]))
        R = sol.get("refined")
        ref = "<p>Not refined.</p>" if not R else "".join(
            f"<p>{p['part']}: residuals {', '.join(f'{v:.1e}' for v in p.get('residuals', [])) or '–'}; "
            f"accepted {p.get('accepted')}; mode {p.get('mode')}.</p>" for p in R["parts"])
        asym = ""
        n0 = sol["nodes"][0] if sol.get("nodes") else None
        if n0 is not None and n0.get("body") == "EARTH" and n0.get("vinf_vec_out") is not None:
            from .. import orbit as O
            a = O.launch_asymptote(n0["vinf_vec_out"])
            sites = [("Cape Canaveral", 28.562), ("Kourou", 5.236)]
            reach = "; ".join(f"from {nme} ({lat:.1f}°) the parking orbit needs i ≥ {max(abs(a['dla']), lat):.1f}°"
                              for nme, lat in sites)
            asym = (f"<h4>Launch asymptote</h4><p>C3 {a['c3']:.3f} km²/s², DLA {a['dla']:+.3f}°, RLA {a['rla']:.3f}° "
                    f"(EME2000). A direct launch reaches it only from a parking orbit with inclination of at least "
                    f"|DLA|: {reach}.</p>")
        return (f"<h3>Candidate <code>{M.candidate_id(sol)}</code></h3>"
                f"<p>Encoding {sol.get('encoding')}; decision vector {np.array2string(np.asarray(sol['x']), precision=6, max_line_width=110)}"
                + (f"; return {np.array2string(np.asarray(sol['x_return']), precision=6, max_line_width=110)}"
                   if sol.get("x_return") is not None else "") + ".</p>"
                f"<p>Ephemerides:</p><ul>{src}</ul><p>Spacecraft model (patched): Sun point mass between planetary "
                f"spheres of influence; flybys {'unpowered with DSMs' if sol.get('encoding') == 'mga-1dsm' else 'powered at periapsis'}.</p>"
                f"<h4>Refinement</h4>{ref}" + asym)

    def draw_optimisation(self, r):
        mode = r.get("mode")
        sols = r["solutions"]
        for p_ in (self.opt1, self.opt2, self.opt3):
            p_.clear()
        if mode not in ("window", "tradeoff") or not sols:
            return
        dv = np.array([q["dv_total"] for q in sols])

        def clicked(_, pts):
            if pts:
                self.results.selectRow(int(pts[0].data()))
        if mode == "window":
            self.opt1.show()
            self.opt2.show()
            self.opt3.hide()
            x = S.mjd2000_to_unix([q["launch_mjd"] for q in sols])
            c3 = np.array([q["c3"] for q in sols])
            for k_, e in enumerate(r["edges"]):
                self.opt1.addItem(pg.InfiniteLine(S.mjd2000_to_unix(e), angle=90, pen=pen((70, 80, 100), 1)))
            self.opt1.plot(x, dv, pen=pen((255, 150, 80), 1.5))
            sp = pg.ScatterPlotItem(x, dv, size=10, brush=(255, 150, 80), pen=None, data=list(range(len(sols))))
            sp.sigClicked.connect(clicked)
            self.opt1.addItem(sp)
            self.opt2.plot(x, c3, pen=pen((90, 200, 255), 1.5), symbol="o", symbolSize=7, symbolBrush=(90, 200, 255))
            self.opt2.setXLink(self.opt1)
            self.opt1.setXRange(*S.mjd2000_to_unix([r["edges"][0], r["edges"][-1]]), padding=0.02)
            self._opt_mark = (self.opt1, x, dv)
        else:
            self.opt1.hide()
            self.opt2.hide()
            self.opt3.show()
            allp = r.get("all_points")
            if allp is not None and len(allp):
                self.opt3.plot(allp[:, 0], allp[:, 1], pen=None, symbol="o", symbolSize=6, symbolBrush=(110, 115, 130))
            x = np.array([q["tof_days"] for q in sols])
            self.opt3.plot(x, dv, pen=pen((255, 150, 80), 1.5))
            sp = pg.ScatterPlotItem(x, dv, size=11, brush=(255, 150, 80), pen=None, data=list(range(len(sols))))
            sp.sigClicked.connect(clicked)
            self.opt3.addItem(sp)
            self._opt_mark = (self.opt3, x, dv)
        self.tabs.setCurrentWidget(self._opt_tab)

    def refine(self):
        sol = self.selected()
        if sol is None or self.spec is None:
            self.win.log("design a transfer and select a solution first")
            return
        kw = dict(spec=self.spec, bodies=self.win.bodies, x=sol["x"], per_leg=self.ref_pts.value(),
                  mode="min-dv" if self.ref_mode.currentIndex() == 1 else "feasibility", maxiter=self.ref_iter.value(),
                  flyby_altitude=None if self.fb_alt.value() == self.fb_alt.minimum() else self.fb_alt.value(),
                  flyby_beta_deg=None if self.fb_beta.value() < 0 else self.fb_beta.value(),
                  entry_gamma_deg=self.entry_gamma.value())
        if sol.get("mission") == "sample return":
            kw["sample_return"] = sol["return_problem"]

        def done(r, sol=sol):
            sol["refined"] = r
            self.fill_results()
            if self.selected() is sol:
                self.show_selected()
                self.tabs.setCurrentWidget(self._eph_tab)
        self.run("refine_transfer", done, **kw)

    def compare_sources(self):
        sol = self.selected()
        if sol is None or self.spec is None:
            self.win.log("design a transfer and select a solution first")
            return

        def done(c, sol=sol):
            sol["source_comparison"] = c
            if self.selected() is sol:
                self.show_refined(sol)
                self.tabs.setCurrentWidget(self._eph_tab)
        self.run("compare_target_sources", done, spec=self.spec, bodies=self.win.bodies, x=sol["x"])

    def _comparison_html(self, sol):
        c = sol.get("source_comparison")
        if not c:
            return ""
        if not c.get("ok"):
            return f"<h3>Target ephemeris comparison</h3><p>{html.escape(c.get('reason', ''))}</p>"
        rows = "".join(f"<tr><td>{nm(r['body'])} {r['kind']}</td><td>{r['date']}</td>"
                       f"<td align=right>{r['target_offset_km']:,.0f}</td><td align=right>{r['vinf_screening']:.4f}</td>"
                       f"<td align=right>{r['vinf_horizons']:.4f}</td></tr>" for r in c["rows"])
        src = lambda L: "; ".join(f"{q['source']}" + (f", solution {q['solution'].get('orbit_id')}"  # noqa: E731
                                                       if q.get("solution") else "") for q in L)
        return (f"<h3>Target ephemeris comparison (same decision vector)</h3>"
                f"<p>Screening: {html.escape(src(c['screening']))}.<br>Horizons: {html.escape(src(c['horizons']))}.</p>"
                f"<table cellpadding=4><tr><th align=left>Encounter</th><th>Date</th><th>Target offset [km]</th>"
                f"<th>v∞ screening [km/s]</th><th>v∞ Horizons [km/s]</th></tr>{rows}</table>"
                f"<p>Δv: {c['dv_screening']:.4f} km/s on the screening orbit, {c['dv_horizons_same_x']:.4f} km/s with the same "
                f"dates on the Horizons ephemeris, {c['dv_horizons_polished']:.4f} km/s after a local re-optimisation on it "
                f"(launch {c['solution']['launch_date']}, arrival {c['solution']['arrival_date']}).</p>")

    def show_refined(self, sol):
        R = sol.get("refined")
        self.eph_res.clear()
        if not R:
            self.eph_text.setHtml(self._comparison_html(sol) + "<p>Select a solution and press <b>Multiple shooting in DE440</b>: the patched-conic "
                                  "transfer is moved to the Sun-centred DE440 point-mass model (Sun, the planets of the "
                                  "sequence, Jupiter, Saturn, and the Moon when the Earth is in the sequence) by "
                                  "multiple shooting with free epochs; flybys are integrated, not patched.</p>")
            return
        html_ = []
        for k, p in enumerate(R["parts"]):
            title = {"transfer": "Transfer", "outbound": "Outbound leg", "return": "Return leg"}[p["part"]]
            if not p["ok"] and "error" in p:
                html_.append(f"<h3>{title}: not refined</h3><p>{html.escape(p['error'])}</p>")
                continue
            pc = p["patched_conic"]
            rows = [("Launch v∞ [km/s]", pc["vinf_dep"], p["vinf_dep"]),
                    ("Deep-space impulses [km/s]", pc["dsm_total"], p["dsm_total"]),
                    ("Arrival v∞ [km/s]", pc["vinf_arr"], p["vinf_arr"]),
                    ("Arrival Δv [km/s]", None, p["dv_arr"]),
                    ("Total Δv [km/s]", pc["total"], p["total"])]
            body = "".join(f"<tr><td>{a}</td><td align=right>{'' if b is None else f'{b:.4f}'}</td>"
                           f"<td align=right>{c:.4f}</td></tr>" for a, b, c in rows)
            pc_alt = {}
            for n_ in sol["nodes"]:
                if n_["kind"] == "flyby":
                    pc_alt.setdefault(n_["body"], n_["altitude"])
            fb = "".join(f"<tr><td>{nm(k_)} flyby altitude [km]</td><td align=right>"
                         f"{pc_alt[k_]:,.0f}</td><td align=right>{v:,.0f}</td></tr>" if k_ in pc_alt else
                         f"<tr><td>{nm(k_)} closest approach [km]</td><td></td><td align=right>{v:,.0f}</td></tr>"
                         for k_, v in p["flyby_altitudes"].items())
            status = (f"converged in {p['iterations']} iterations, final residual {p['residuals'][-1]:.1e}"
                      if p["ok"] else f"<b>not converged</b> after {p['iterations']} iterations")
            nlp = ""
            if p["mode"] == "min-dv":
                if p.get("min_dv_rejected"):
                    nlp = (f"<p>Minimum Δv: no better route accepted "
                           f"({html.escape(str(p['min_dv_rejected'].get('nlp_message', '')))}); the continuity "
                           "solution is shown. Raise the iteration limit to search further.</p>")
                else:
                    nlp = ("<p>Minimum Δv: " + ("local minimum, conditions of optimality met." if p.get("kkt") else
                                                 "lower Δv found, but not confirmed as a local minimum.") + "</p>")
            imp = ", ".join(f"{S.mjd2000_to_date(t)}: {d * 1000:.1f} m/s" for t, d in p["impulses"]) or "none"
            T, Cn, Op = p.get("terminal", {}), p.get("continuity", {}), p.get("optimizer", {})
            ts = p.get("terminal_spec") or {}
            if T.get("kind") == "flyby":
                term = (f"flyby periapsis {T.get('rp_km', float('nan')):,.1f} km (aim {T.get('rp_aim_km', float('nan')):,.1f}, "
                        f"error {T.get('rp_error_km', float('nan')):+.3f} km, tolerance {ts.get('tol_rp_km', 0):.1f}); B-plane angle "
                        f"{T.get('beta_deg', float('nan')):.3f}° (aim {T.get('beta_aim_deg', float('nan')):.3f}°, tolerance "
                        f"{ts.get('tol_beta_deg', 0):.2f}°); altitude {T.get('altitude_km', float('nan')):,.1f} km")
            elif T.get("kind") == "entry":
                term = ("entry interface not reached" if "altitude_km" not in T else
                        f"entry crossing at {T['altitude_km']:.3f} km altitude ({'inbound' if T.get('inbound') else 'OUTBOUND'}), "
                        f"speed {T.get('speed', 0):.3f} km/s, flight-path angle {T.get('gamma_deg', 0):.3f}° (declared "
                        f"{T.get('gamma_aim_deg', 0):.2f}° ± {ts.get('tol_gamma_deg', 0):.2f}°), "
                        f"{S.spice.et2utc(T.get('epoch', 0), 'ISOC', 0)} UTC")
            elif T.get("kind") == "rendezvous":
                term = (f"rendezvous miss {T.get('position_error_km', float('nan')):.3f} km (tolerance "
                        f"{ts.get('tol_pos_km', 1.0):.1f} km), velocity-matching manoeuvre {T.get('matching_burn_ms', float('nan')):.1f} m/s")
            elif T.get("kind") == "orbit":
                term = f"capture periapsis {T.get('periapsis_radius_km', float('nan')):,.1f} km (aim {T.get('rp_aim_km', 0):,.1f})"
            else:
                term = html.escape(str(T.get("note", "no terminal condition")))
            checks = (f"<p><b>{'Accepted' if p.get('accepted') else 'Not accepted'}</b>. "
                      f"Continuity: solver residual {Cn.get('residual', float('nan')):.1e}; independent re-propagation with "
                      f"the recorded impulses: {Cn.get('reprop_position_km', float('nan')):.4f} km, "
                      f"{Cn.get('reprop_velocity_ms', float('nan')):.4f} m/s.<br>"
                      f"Terminal condition ({'met' if T.get('ok') else 'not met'}): {term}.<br>"
                      f"Optimizer: {'converged' if Op.get('converged') else 'not converged'}, "
                      f"{int(Op.get('iterations', 0))} iterations"
                      + (f"; NLP: {html.escape(str(Op.get('nlp_message')))}" if Op.get("nlp_message") else "") + ".</p>")
            teph = "; ".join(f"{nm(q['body'])}: {q['source']}" for q in p.get("target_ephemeris", []))
            html_.append(
                f"<h3>{title}: DE440 point masses ({', '.join(nm(b) for b in p['perturbers'])} and the Sun)</h3>"
                f"<p>Spacecraft force model: {html.escape(p.get('force_model', ''))}.<br>"
                f"Target ephemerides: {html.escape(teph)}.</p>"
                f"<p>{p['n_patch']} patch points, free epochs; {status}. Initial continuity defect |F| = "
                f"{p['residuals'][0]:.1e} (AU and AU per time unit).</p>{nlp}"
                + (f"<p>{html.escape(p['note'])}</p>" if p.get("note") else "") + checks +
                f"<table cellpadding=4><tr><th align=left></th><th>Patched conics</th><th>Ephemeris model</th></tr>"
                f"{body}{fb}</table><p>Impulses in the ephemeris solution: {imp}.</p>")
            c = LEG_COLORS[k % len(LEG_COLORS)]
            self.eph_res.plot(np.arange(len(p["residuals"])), np.maximum(p["residuals"], 1e-16), pen=pen(c, 2),
                              symbol="o", symbolSize=6, symbolBrush=c)
        self.eph_text.setHtml(self._comparison_html(sol) + "".join(html_))

    def find_flybys(self):
        self.resolve(then=self._find_flybys)

    def _longest_flight(self):
        """Years allowed when the user leaves the box on automatic: the Hohmann time and room for the inner planets."""
        a = S.BodySet.sma_au(self.win.bodies, self.target_key())
        return 1.2 * 0.5 * ((1.0 + a) / 2.0) ** 1.5 + (4.0 if a > 2.5 else 6.0 if a < 0.5 else 1.8)

    def _find_flybys(self):
        """Star search: the route is not given (halo.star)."""
        if self.moon_target() or self.sample_return():
            self.win.log("the search for flybys is for one-way flights to a planet, an asteroid or a comet")
            return
        from ..star import StarSpec
        k = self.target_key()
        use = tuple(b for b, c in self.cands.items() if c.isChecked() and b != k)
        years = self.max_years.value() or self._longest_flight()
        arr = {"Rendezvous": "rendezvous", "Flyby": "flyby", "Orbit insertion": "orbit"}[self.arrival.currentText()]
        span = (_mjd(self.l1) - _mjd(self.l0)) / 365.25 + years
        star = StarSpec(self.dep.currentText().upper(), k, (_mjd(self.l0), _mjd(self.l1)), use, self.maxfb.value(),
                        tof_max=365.25 * years, vinf_max=self.vinf.value(), dv_max=2.0, arrival=arr,
                        rp_target=self.rp.value() if arr == "orbit" else 0.0, e_target=self.ecc.value() if arr == "orbit" else 0.0,
                        c3_price=self.c3_price.value() / 1000.0, fine=2.0 if span < 8 else 1.4 if span < 14 else 1.0)
        self.run("star_search_job", self._designed, star=star, bodies=self.win.bodies)

    def _take_route(self, sol):
        """The route of a solution of the star search goes into the form, where Design trajectory can go on from it."""
        self.spec = sol["spec"]
        seq = sol["sequence"]
        if self.sequence() != list(seq):
            self.flybys.clear()
            for b in seq[1:-1]:
                self.flybys.addItem(b.capitalize())
        self._tof_override = self.spec.tof
        self.suggest()
        self._guess = (tuple(self.sequence()), tuple(self.spec.guess))

    # ---- views
    def draw_empty(self):
        self.scene.begin(1.6)
        self.scene.body("SUN", [0, 0, 0], self.scene.extent * 0.055, (255, 210, 60))
        mjd = _mjd(self.l0)
        for p in ("MERCURY", "VENUS", "EARTH", "MARS"):
            self.scene.line(S.orbit_polyline(self.win.bodies, p, mjd) / AU, BODY_COLORS[p], 1.0, 0.5)
            r = self.win.bodies.state(p, S.spice.mjd2000_to_et(mjd))[0, :3] / AU
            self.scene.points(r, BODY_COLORS[p], 9)
            self.scene.label(r, p.capitalize())

    def selected(self):
        """The candidate that drives the views: the current row of the selection."""
        rows = self.results.selectionModel().selectedRows()
        if not rows or self.result is None:
            return None
        cur = self.results.currentRow()
        r = cur if cur in [q.row() for q in rows] else rows[0].row()
        return self.result["solutions"][r]

    def selected_pair(self):
        rows = sorted(q.row() for q in self.results.selectionModel().selectedRows())
        if len(rows) != 2 or self.result is None:
            return None
        return [self.result["solutions"][i] for i in rows]

    def show_selected(self):
        sol = self.selected()
        self.b_rocket.setEnabled(sol is not None and (self.result.get("mode") == "moon" or sol["sequence"][0] == "EARTH"))
        if sol is None:
            return
        if self.result.get("mode") == "moon":
            self.show_moon(sol)
            return
        pair = self.selected_pair()
        if self.result.get("mode") == "star" and not pair:
            self._take_route(sol)
        try:
            self.compare.setHtml(self.comparison_html(*pair) + "<hr>" + self.details_html(sol) if pair
                                 else self.details_html(sol))
        except Exception as ex:  # noqa: BLE001
            self.compare.setHtml(f"<p>{html.escape(str(ex))}</p>")
        self.win.mission["mga"] = dict(solution=sol, spec=self.spec)
        self.win.mission["card"] = dict(
            target=nm(sol["sequence"][1] if sol.get("mission") == "sample return" else sol["sequence"][-1]),
            route=" – ".join(nm(b) for b in sol["sequence"]), launch=sol["launch_date"], arrival=sol["arrival_date"],
            tof_days=sol["tof_days"], c3=sol["c3"], vinf=sol["launch_vinf"],
            dv=sol["dv_total"],
            arrival_text=f"v∞ {sol['arrival_vinf']:.2f} km/s, {self.arrival.currentText().lower()}", model="Patched conics, DE440")
        seq = sol["sequence"]
        orbits = {key: S.orbit_polyline(self.win.bodies, key, sol["launch_mjd"]) / AU for key in dict.fromkeys(seq)}
        ends = [self.win.bodies.state(nd["body"], S.spice.mjd2000_to_et(nd["mjd"]))[0, :3] / AU for nd in sol["nodes"]]
        # the whole path and the places it visits stay in view, with room for the labels
        ext = 1.1 * max(1.1, np.linalg.norm(np.vstack(sol["legs"]) / AU, axis=1).max(), np.linalg.norm(ends, axis=1).max())
        self.scene.begin(ext)
        self.scene.body("SUN", [0, 0, 0], self.scene.extent * 0.05, (255, 210, 60))
        for key, o in orbits.items():
            self.scene.line(o, col(key), 1.2, 0.75)
        legend = []
        legs_seq = list(zip(seq[:-1], seq[1:]))
        for k, leg in enumerate(sol["legs"]):
            c = LEG_COLORS[k % len(LEG_COLORS)]
            self.scene.line(leg / AU, c, 2.5)
            a, b = legs_seq[k] if k < len(legs_seq) else ("", "")
            legend.append((c, f"{nm(a)} → {nm(b)}"))
        legend += [(col(k), f"orbit of {nm(k)}") for k in dict.fromkeys(seq)]
        if any(d["dv"] > 1e-3 for d in sol["dsm"]):
            legend.append(((255, 170, 0), "deep-space manoeuvre"))
        self.scene.set_legend(legend)
        for nd in sol["nodes"]:
            r = self.win.bodies.state(nd["body"], S.spice.mjd2000_to_et(nd["mjd"]))[0, :3] / AU
            self.scene.points(r, col(nd["body"]), 11)
            self.scene.label(r + [0, 0, 0.04 * ext], f"{nm(nd['body'])} {nd['date']}")
        for d in sol["dsm"]:
            if d["dv"] > 1e-3:
                self.scene.points(d["r"] / AU, (255, 170, 0), 9)
                self.scene.label(d["r"] / AU, f"DSM {d['dv'] * 1000:.0f} m/s", (255, 190, 90))
        R = sol.get("refined")
        if R:
            for p in R["parts"]:
                if p.get("arcs"):
                    self.scene.lines([a / AU for a in p["arcs"]], (255, 255, 255), 1.5, 0.9)
                    self.scene.points(p["patch"] / AU, (255, 255, 255), 5)
            legend.append(((255, 255, 255), "ephemeris model (DE440), patch points"))
            self.scene.set_legend(legend)
        mk = getattr(self, "_opt_mark", None)
        if mk is not None and self.result and self.result.get("mode") in ("window", "tradeoff"):
            plot, xs, ys = mk
            i = next(j for j, q in enumerate(self.result["solutions"]) if q is sol)
            if getattr(self, "_opt_sel", None) is not None:
                try:
                    plot.removeItem(self._opt_sel)
                except Exception:  # noqa: BLE001
                    pass
            self._opt_sel = pg.ScatterPlotItem([xs[i]], [ys[i]], size=18, brush=None, pen=pen((255, 255, 255), 2))
            plot.addItem(self._opt_sel)
        self.show_refined(sol)
        self.refresh_details(sol)
        self.lunar_jobs(sol)

    # ---- the direct transfer to the Moon
    def show_moon(self, q):
        b, u = q["best"], 1000.0
        self.win.mission["card"] = dict(
            target="Moon", route="Earth – Moon", launch=q["launch"], arrival=q["arrival"], tof_days=b["tof"] / 86400, c3=b["c3"],
            vinf=0.0, dv=b["dv_loi"], arrival_text=f"insertion into a circular orbit at {b['h_moon']:.0f} km",
            model="Earth, Moon and Sun point masses, DE440" if q["integrated"] else "Patched conics, DE440")
        self.win.mission["path"] = dict(et=q["path_et"], states=q["states"])
        path, moon = q["path"] / u, q["moon"] / u
        leo = 6.563
        w = q["h"]
        e1 = q["path"][0] / np.linalg.norm(q["path"][0])
        th = np.linspace(0, 2 * np.pi, 200)
        ring = leo * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), np.cross(w, e1)))
        rm = q["moon_orbit"] / u

        def static(s):
            s.line(rm, col("MOON"), 1.0, 0.4)
            s.line(ring, (120, 160, 255), 1.0, 0.7)
            s.line(path, (255, 200, 90), 2.0, 0.9)
            s.set_legend([((255, 200, 90), "transfer"), (col("MOON"), "Moon and its orbit"), ((120, 160, 255), "parking orbit, 185 km")])
        self.scene.begin(480.0)
        self.scene.body("EARTH", [0, 0, 0], 6.378 * 2, (80, 150, 255))
        self.scene.body("MOON", moon[-1], 1.737 * 4, col("MOON"))
        self.scene.label([0, 0, 22], "Earth")
        self.scene.label(moon[-1] + [0, 0, 18], f"Moon, {q['arrival'][:10]}")
        static(self.scene)
        self.fbtable.setRowCount(0)
        self.fbanim.scene.begin(1.0)
        self.budget.setHtml(
            "<h3>Earth – Moon</h3><table cellpadding=4><tr><th align=left>Event</th><th align=left>Date (UTC)</th>"
            "<th align=left>Value</th></tr>"
            f"<tr><td>Injection from the 185 km orbit</td><td>{q['launch']}</td><td>{b['dv_tli'] * 1000:.0f} m/s, C3 {b['c3']:.2f} km²/s²</td></tr>"
            f"<tr><td>Insertion at {b['h_moon']:.0f} km</td><td>{q['arrival']}</td><td>{b['dv_loi'] * 1000:.0f} m/s</td></tr></table>"
            f"<p>Time of flight {b['tof'] / 86400:.2f} days, inclination of the transfer {q['inc_deg']:.1f}°, "
            f"v∞ at the Moon {b['vinf']:.3f} km/s.</p>"
            + ("<p>Integrated with the Earth, the Moon and the Sun as point masses (DE440). The patched conic it started from gives "
               f"{q['dv_tli'] * 1000:.0f} + {q['dv_loi'] * 1000:.0f} m/s.</p>" if q["integrated"] else
               "<p>Patched conic: the correction in the ephemeris model did not converge for this date.</p>"))
        self.compare.setHtml(self.budget.toHtml())
        self.anim_view.blockSignals(True)
        self.anim_view.clear()
        self.anim_view.addItems(["Geocentric"])
        self.anim_view.blockSignals(False)
        T = q["path_mjd"]
        dE, dM = np.linalg.norm(q["path"], axis=1), np.linalg.norm(q["path"] - q["moon"], axis=1)

        def info(i):
            return (f"{S.mjd2000_to_date(T[i])} {_hm(T[i])}\nEarth distance {dE[i]:10,.0f} km\nMoon distance  {dM[i]:10,.0f} km")
        self.anim.load(T, path, [dict(name="Earth", body="EARTH", pos=np.zeros(3), color=(80, 150, 255), sphere=6.378),
                                 dict(name="Moon", body="MOON", pos=moon, color=col("MOON"), sphere=3.4, label_offset=10.0)],
                       static=static, extent=420.0, info=info, grid=False, fmt_time=lambda t: f"{S.mjd2000_to_date(t)} {_hm(t)}",
                       speeds=(("6 h/s", 0.25), ("1 d/s", 1.0), ("1 h/s", 1 / 24)), speed_index=0, fit=np.vstack([path, moon]))

    def refresh_details(self, sol):
        """Flyby table (planet flybys and computed lunar flybys), budget, animation views."""
        lunar = sol.get("lunar", {})
        fb = [n for n in sol["nodes"] if n["kind"] == "flyby"]
        status = {}
        for mode, pos in (("departure", 0), ("return", None)):
            L = lunar.get(mode, {})
            if L.get("ok"):
                n = L["node"]
                fb.insert(0, n) if pos == 0 else fb.append(n)
                status[id(n)] = (f"saves {L['saving'] * 1000:.0f} m/s vs direct" if L["saving"] > 0 else
                                 f"costs {-L['saving'] * 1000:.0f} m/s more than direct")
        rows, colors = [], []
        for n in fb:
            st = "ok" if n["safe"] else "below minimum altitude"
            if id(n) in status:
                st = status[id(n)] if n["safe"] else st
            rows.append([nm(n["body"]), n["date"], f"{n['vinf_in']:.3f}", f"{n['vinf_out']:.3f}", f"{n['altitude']:.0f}",
                         f"{n['turn_deg']:.1f}", f"{n['dv']:.3f}",
                         f"{np.degrees(np.arctan2(n['bplane']['BR'], n['bplane']['BT'])):.1f}" if n.get("bplane") else "–", st])
            colors.append(None if (n["safe"] and not st.startswith("costs")) else (255, 150, 100))
        self.fbtable.fill(rows, colors=colors)
        self._fb = fb
        if fb:
            self.fbtable.selectRow(0)
        else:
            self.fbplot.clear()
            self.fbanim.scene.begin(1.0)
        self.budget.setHtml(budget_html(sol))
        views = ["Heliocentric"]
        if sol.get("refined") and all(p.get("ok") for p in sol["refined"]["parts"]):
            views.append("Heliocentric, ephemeris model (multiple shooting)")
        if lunar.get("departure", {}).get("ok"):
            views.append("Earth departure with lunar flyby (geocentric)")
        if lunar.get("return", {}).get("ok"):
            views.append("Earth return with lunar flyby (geocentric)")
        self.anim_view.blockSignals(True)
        self.anim_view.clear()
        self.anim_view.addItems(views)
        self.anim_view.blockSignals(False)
        self.load_animation()

    def lunar_jobs(self, sol):
        modes = [m for m, c in (("departure", self.lga_dep), ("return", self.lga_ret))
                 if c.isChecked() and m not in sol.get("lunar", {})]
        if modes and sol["sequence"][0 if modes[0] == "departure" else -1] != "EARTH":
            return
        if not modes:
            return
        mode = modes[0]

        def done(r, sol=sol):
            sol.setdefault("lunar", {})[mode] = r
            self.fill_results()
            if not r.get("ok"):
                self.win.log(f"lunar flyby ({mode}): no solution found")
            elif r["saving"] < 0:
                self.win.log(f"lunar flyby ({mode}): {r['total_dv']:.3f} km/s against {r['direct_dv']:.3f} km/s direct "
                             f"(no saving at this v∞)")
            if self.selected() is sol:
                self.refresh_details(sol)
                self.lunar_jobs(sol)
        self.run("lunar_flyby", done, sol=sol, mode=mode)

    def load_animation(self, *_):
        sol = self.selected()
        if sol is None or self.result.get("mode") == "moon":
            return
        v = self.anim_view.currentText()
        if v.startswith("Earth departure"):
            self._anim_geo(sol["lunar"]["departure"])
        elif v.startswith("Earth return"):
            self._anim_geo(sol["lunar"]["return"])
        elif "ephemeris" in v:
            R = sol["refined"]
            legs = [a for p in R["parts"] for a in p["arcs"]]
            leg_t = [t for p in R["parts"] for t in p["arc_t"]]
            dsm = [dict(mjd=t, dv=d, date=S.mjd2000_to_date(t), r=None) for p in R["parts"] for t, d in p["impulses"]]
            self._anim_helio(dict(sol, legs=legs, leg_t=leg_t, dsm=dsm), ephemeris=True)
        else:
            self._anim_helio(sol)

    def _anim_helio(self, sol, ephemeris=False):
        a = S.transfer_animation(sol, self.win.bodies)
        T, sc = a["t"], a["sc"] / AU
        # the path and the arrival body, with room for the labels
        ends = [p[-1] / AU for p in a["bodies"].values() if np.ndim(p) == 2]
        ext = 1.1 * max(1.1, np.linalg.norm(sc, axis=1).max(), *(np.linalg.norm(e) for e in ends))
        seq = sol["sequence"]
        speed = np.r_[0, np.linalg.norm(np.diff(a["sc"], axis=0), axis=1) / (np.diff(T) * 86400.0)]
        speed[0] = speed[1]
        events = a["events"]

        def static(s):
            s.body("SUN", [0, 0, 0], 0.055 * ext, (255, 210, 60))
            s.label([0, 0, 0.075 * ext], "Sun", (255, 220, 120))
            for key in a["bodies"]:
                s.line(S.orbit_polyline(self.win.bodies, key, sol["launch_mjd"]) / AU, col(key), 1.0, 0.35)
            for k, leg in enumerate(sol["legs"]):
                s.line(leg / AU, (255, 255, 255) if ephemeris else LEG_COLORS[k % len(LEG_COLORS)], 1.2, 0.3)
            for d in sol["dsm"]:
                if d["dv"] > 1e-3 and d.get("r") is not None:
                    s.points(d["r"] / AU, (255, 170, 0), 8)
            s.set_legend([((255, 200, 90), "spacecraft (trajectory up to this time)")] +
                         [(col(k), nm(k)) for k in a["bodies"]])

        def info(i):
            t = T[i]
            nxt = next(((e, n, k) for e, n, k in events if e > t + 1e-6), None)
            near = min(((np.linalg.norm(a["sc"][i] - p[i]), key) for key, p in a["bodies"].items()))
            lines = [f"{S.mjd2000_to_date(t)}   day {t - T[0]:6.0f} of {T[-1] - T[0]:.0f}",
                     f"Sun distance   {np.linalg.norm(sc[i]):.3f} AU",
                     f"speed (Sun)    {speed[i]:.2f} km/s",
                     f"nearest body   {nm(near[1])}, {near[0] / 1e6:.2f} million km"]
            if nxt:
                kind = {"earth return": "return", "target departure": "departure", "rendezvous": "rendezvous"}
                what = "DSM " + nxt[2] if nxt[1] == "DSM" else f"{nm(nxt[1])} {kind.get(nxt[2], nxt[2])}"
                lines.append(f"next: {what} in {nxt[0] - t:.0f} d")
            return "\n".join(lines)
        bodies = [dict(name=nm(k), body=k, pos=p / AU, color=col(k),
                       sphere=0.028 * ext if k in ("JUPITER", "SATURN") else 0.020 * ext,
                       label_offset=0.042 * ext)
                  for k, p in a["bodies"].items()]
        self.anim.load(T, sc, bodies, static=static, extent=ext, info=info, fmt_time=S.mjd2000_to_date,
                       speeds=(("10 d/s", 10.0), ("30 d/s", 30.0), ("100 d/s", 100.0), ("3 d/s", 3.0)), speed_index=1)

    def _anim_geo(self, L):
        u = 1000.0                                          # display unit: 1000 km
        T, sc, moon = np.asarray(L["path_t"]), L["path"] / u, L["moon_path"] / u
        n = L["node"]
        sp_ = np.r_[0, np.linalg.norm(np.diff(L["path"], axis=0), axis=1) / (np.diff(T) * 86400.0)]
        sp_[0] = sp_[1]
        ext = max(np.abs(sc).max(), 420.0) * 0.6

        def static(s):
            th = np.linspace(0, 2 * np.pi, 200)
            s.line(moon, col("MOON"), 1.0, 0.4)
            s.line(sc, (255, 200, 90), 1.0, 0.25)
            leo = L["r_leo"] / u
            s.line(np.c_[leo * np.cos(th), leo * np.sin(th), 0 * th], (120, 160, 255), 1.0, 0.6)
            k = int(np.argmin(abs(T - n["mjd"])))
            s.label(moon[k] + [0, 0, 12], f"lunar flyby {n['date']}, {n['altitude']:.0f} km", (220, 220, 220))
            s.set_legend([((255, 200, 90), "spacecraft"), (col("MOON"), "Moon"), ((80, 150, 255), "Earth"),
                          ((120, 160, 255), f"LEO ({L['r_leo'] - 6378.1:.0f} km)")])

        def info(i):
            dE = np.linalg.norm(L["path"][i])
            dM = np.linalg.norm(L["path"][i] - L["moon_path"][i])
            return "\n".join([f"{S.mjd2000_to_date(T[i])} {_hm(T[i])}",
                              f"Earth distance {dE:10,.0f} km", f"Moon distance  {dM:10,.0f} km",
                              f"speed (Earth)  {sp_[i]:.3f} km/s",
                              f"Δv from LEO: {L['total_dv']:.3f} km/s with the Moon, {L['direct_dv']:.3f} direct"])
        bodies = [dict(name="Earth", body="EARTH", pos=np.zeros(3), color=(80, 150, 255), sphere=6.378),
                  dict(name="Moon", body="MOON", pos=moon, color=col("MOON"), sphere=3.4, label_offset=10.0)]
        near = np.linalg.norm(sc, axis=1) < 700.0
        self.anim.load(T, sc, bodies, static=static, extent=ext, info=info, grid=False,
                       fmt_time=lambda t: f"{S.mjd2000_to_date(t)} {_hm(t)}",
                       speeds=(("6 h/s", 0.25), ("1 d/s", 1.0), ("1 h/s", 1 / 24)), speed_index=0,
                       fit=np.vstack([sc[near], moon, [[450, 450, 0], [-450, -450, 0]]]))

    def _lesson_open(self, *_):
        """The lesson has its own controls: put those of the mission away while it is open."""
        lesson = self.tabs.currentWidget() is self.lesson
        self.controls_scroll.setVisible(not lesson)
        self.results.parentWidget().setVisible(not lesson)

    def explain_flyby(self):
        rows = self.fbtable.selectionModel().selectedRows()
        if rows:
            self.lesson.show_node(self._fb[rows[0].row()])
            self.tabs.setCurrentWidget(self.lesson)

    def show_flyby(self):
        rows = self.fbtable.selectionModel().selectedRows()
        if not rows:
            return
        n = self._fb[rows[0].row()]
        R = n["radius"]
        p = self.fbplot
        p.clear()
        t = np.linspace(0, 2 * np.pi, 200)
        p.plot(np.cos(t), np.sin(t), pen=pen(col(n["body"]), 2), fillLevel=0, brush=(*col(n["body"]), 120))
        rmin = n["rp"] - n["altitude"]
        p.plot(1.1 * np.cos(t) * rmin / R, 1.1 * np.sin(t) * rmin / R, pen=pen((150, 150, 150), 1, "dash"))
        a, b = S.flyby_hyperbola(n)
        p.plot(a[:, 0] / R, a[:, 1] / R, pen=pen((255, 140, 90), 2.5), name="inbound")
        p.plot(b[:, 0] / R, b[:, 1] / R, pen=pen((90, 200, 255), 2.5), name="outbound")
        p.plot([n["rp"] / R], [0], pen=None, symbol="o", symbolBrush=(255, 255, 255), symbolSize=7)
        lim = max(6.0, 3 * n["rp"] / R)
        p.setXRange(-lim, lim)
        p.setYRange(-lim, lim)
        p.getPlotItem().setTitle(f"{nm(n['body'])} flyby {n['date']}: altitude {n['altitude']:.0f} km, "
                                 f"v∞ {n['vinf_in']:.2f}→{n['vinf_out']:.2f} km/s, turn {n['turn_deg']:.1f}°, "
                                 f"Δv {n['dv'] * 1000:.0f} m/s", color=(210, 215, 225), size="10pt")
        self._anim_flyby(n)
        self._draw_flyby_bplane(n)

    def _draw_flyby_bplane(self, n: dict):
        """Compute & render full 3D hyperbolic flyby geometry and B-plane (S, T, R) frame."""
        from .. import constants as C_
        f = S.flyby_path(n)
        R = float(n["radius"])
        body_k = str(n["body"]).upper()
        mu_p = float(C_.GM.get(body_k, n.get("mu", 398600.4418)))
        rp = float(n["rp"])
        vinf_in = np.asarray(n.get("v_in_rel", n.get("vinf_vec_in", [n["vinf_in"], 0.0, 0.0])), float)
        vinf_out = np.asarray(n.get("v_out_rel", n.get("vinf_vec_out", [n["vinf_out"], 0.0, 0.0])), float)
        v_in = float(np.linalg.norm(vinf_in))
        if v_in < 1e-9:
            return
        # Standard B-plane right-handed orthonormal triad (S_hat, T_hat, R_hat)
        S_hat = vinf_in / v_in
        k_ref = np.array([0.0, 0.0, 1.0])
        T_raw = np.cross(S_hat, k_ref)
        if np.linalg.norm(T_raw) < 1e-6:
            T_raw = np.cross(S_hat, np.array([0.0, 1.0, 0.0]))
        T_hat = T_raw / np.linalg.norm(T_raw)
        R_hat = np.cross(S_hat, T_hat)
        R_hat /= np.linalg.norm(R_hat)

        # Hyperbolic orbit geometry & impact parameter b = |B|
        e_hyp = 1.0 + rp * (v_in ** 2) / max(mu_p, 1e-9)
        b_mag = rp * np.sqrt(1.0 + 2.0 * mu_p / max(rp * v_in ** 2, 1e-9))
        b_impact = R * np.sqrt(1.0 + 2.0 * mu_p / max(R * v_in ** 2, 1e-9))
        vp = np.sqrt(v_in ** 2 + 2.0 * mu_p / max(rp, 1.0))
        turn_deg = float(np.degrees(2.0 * np.arcsin(np.clip(1.0 / max(e_hyp, 1.0), -1.0, 1.0))))

        # Aim-point vector B lies strictly in the B-plane (perpendicular to S_hat)
        h_vec = np.cross(vinf_in, vinf_out)
        if np.linalg.norm(h_vec) > 1e-9:
            h_hat = h_vec / np.linalg.norm(h_vec)
            b_hat = np.cross(S_hat, h_hat)              # from h = B x v: on the side where the spacecraft comes in
            b_hat /= max(float(np.linalg.norm(b_hat)), 1e-9)
        else:
            p_vec = np.asarray(f["periapsis"], float)
            b_proj = p_vec - float(np.dot(p_vec, S_hat)) * S_hat
            b_hat = b_proj / max(float(np.linalg.norm(b_proj)), 1e-9)
        B_vec = b_mag * b_hat
        BT = float(np.dot(B_vec, T_hat))
        BR = float(np.dot(B_vec, R_hat))
        theta_B = float(np.degrees(np.arctan2(BR, BT)))

        self.fb_bplane_lbl.setText(
            f"3D FLYBY & B-PLANE ({nm(body_k)}, {n['date']})\n"
            f"|B| = {b_mag:,.1f} km ({b_mag/R:.2f} R_p)   B·T = {BT:+,.1f} km   B·R = {BR:+,.1f} km   "
            f"θ_B = {theta_B:+.2f}°   b_impact = {b_impact:,.1f} km\n"
            f"r_p = {rp:,.1f} km (alt {n['altitude']:,.0f} km)   v_∞ = {v_in:.3f} → {n['vinf_out']:.3f} km/s   "
            f"v_p = {vp:.3f} km/s   e = {e_hyp:.4f}   δ = {turn_deg:.2f}°   Δv = {n['dv']*1000:.1f} m/s"
        )

        # ---- 1. 3D Scene: Textured Planet, Hyperbolic Encounter, B-Plane Disc, (S,T,R) Triad & B-Vector
        sc = self.fb_bplane_scene
        r_rp = f["r"] / R
        near = np.linalg.norm(r_rp, axis=1) <= max(7.0, 2.8 * b_mag / R)
        r_vis = r_rp[near] if np.sum(near) > 5 else r_rp
        L_ax = max(3.5, 1.45 * b_mag / R)
        sc.begin(extent=max(5.0, L_ax * 1.3), grid=False, stars=True)
        sc.body(body_k, [0.0, 0.0, 0.0], 1.0, col(body_k))
        # Hyperbolic flyby trajectory
        sc.line(r_vis, (255, 200, 90), 2.8, 1.0)
        # Translucent B-Plane circle & spokes in (T, R) plane
        th = np.linspace(0.0, 2.0 * np.pi, 96)
        b_ring = (np.cos(th)[:, None] * T_hat[None, :] + np.sin(th)[:, None] * R_hat[None, :]) * (b_mag / R)
        imp_ring = (np.cos(th)[:, None] * T_hat[None, :] + np.sin(th)[:, None] * R_hat[None, :]) * (b_impact / R)
        outer_ring = (np.cos(th)[:, None] * T_hat[None, :] + np.sin(th)[:, None] * R_hat[None, :]) * L_ax
        sc.line(outer_ring, (95, 165, 235), 1.3, 0.55)
        sc.line(imp_ring, (255, 105, 105), 1.6, 0.78)
        sc.line(b_ring, (80, 235, 160), 1.4, 0.65)
        # B-Plane orthonormal triad (S, T, R)
        sc.line(np.vstack([-S_hat * L_ax, S_hat * L_ax]), (120, 205, 255), 1.8, 0.75)
        sc.line(np.vstack([np.zeros(3), T_hat * L_ax]), (95, 235, 155), 2.0, 0.90)
        sc.line(np.vstack([np.zeros(3), R_hat * L_ax]), (255, 130, 175), 2.0, 0.90)
        sc.label(S_hat * (L_ax * 1.06), "Ŝ (v∞ in)", (130, 215, 255), font_size=11)
        sc.label(T_hat * (L_ax * 1.06), "T̂ (ecliptic)", (110, 240, 165), font_size=11)
        sc.label(R_hat * (L_ax * 1.06), "R̂ (Ŝ × T̂)", (255, 145, 185), font_size=11)
        # B-vector & incoming asymptote line to aim-point!
        B_rp = B_vec / R
        sc.line(np.vstack([np.zeros(3), B_rp]), (255, 230, 85), 3.0, 1.0)
        sc.line(np.vstack([B_rp - S_hat * L_ax, B_rp + S_hat * (L_ax * 0.4)]), (255, 140, 90), 1.5, 0.75)
        sc.points(B_rp, (255, 230, 85), 11)
        sc.label(B_rp * 1.12, f"B ({b_mag:,.0f} km)", (255, 235, 110), font_size=11)
        pp_rp = np.asarray(f["periapsis"], float) / R
        sc.points(pp_rp, (255, 255, 255), 9)
        sc.label(pp_rp * 1.15, f"r_p ({n['altitude']:,.0f} km alt)", (240, 245, 255), font_size=10)
        sc.fit(np.vstack([r_vis, outer_ring, [S_hat * L_ax, -S_hat * L_ax]]))
        sc.set_legend([
            ((255, 200, 90), "3D hyperbolic flyby"),
            ((255, 230, 85), "B-vector aim point"),
            ((255, 105, 105), "Impact capture circle b_imp"),
            ((95, 165, 235), "B-plane (T̂–R̂)"),
        ])

        # ---- 2. 2D B-Plane Bullseye Plot (B·T vs B·R, convention +R downward or standard mathematical)
        p2 = self.fb_bplane_2d
        p2.clear()
        p2.addLegend(offset=(10, 10))
        p2.plot(R * np.cos(th), R * np.sin(th), pen=pen(col(body_k), 2.0), brush=(*col(body_k), 120), fillLevel=0,
                name=f"{nm(body_k)} (R = {R:,.0f} km)")
        p2.plot(b_impact * np.cos(th), b_impact * np.sin(th), pen=pen((255, 105, 105), 1.8, "dash"),
                name=f"Impact radius ({b_impact:,.0f} km)")
        p2.plot([0.0, BT], [0.0, BR], pen=pen((255, 230, 85), 2.8), name=f"|B| = {b_mag:,.0f} km")
        p2.plot([BT], [BR], pen=None, symbol="star", symbolSize=14, symbolBrush=(255, 230, 85),
                name=f"Aim ({BT:+,.0f}, {BR:+,.0f}) km")
        p2.addLine(x=0, pen=pen((85, 105, 135), 0.9, "dash"))
        p2.addLine(y=0, pen=pen((85, 105, 135), 0.9, "dash"))
        lim2 = max(b_mag * 1.45, b_impact * 1.45, R * 3.0)
        p2.setXRange(-lim2, lim2)
        p2.setYRange(-lim2, lim2)
        p2.getPlotItem().setTitle(f"{nm(body_k)} B-Plane (θ_B = {theta_B:+.1f}°, δ = {turn_deg:.1f}°)",
                                  color=(215, 222, 234), size="10pt")

    def _anim_flyby(self, n):
        """The flyby in 3D at true scale (planet radii) and true timing."""
        f = S.flyby_path(n)
        R = n["radius"]
        r = f["r"] / R
        near = np.linalg.norm(r, axis=1) <= max(6.0, 2.5 * n["rp"] / R)
        c = col(n["body"])

        def static(s):
            s.line(r, (255, 200, 90), 1.0, 0.3)
            th = np.linspace(0, 2 * np.pi, 200)
            rmin = n.get("safe_radius", R) / R
            s.line(np.outer(np.cos(th), f["ex"]) * rmin + np.outer(np.sin(th), f["ey"]) * rmin, (150, 150, 150), 1.0, 0.5)
            pp = f["periapsis"] / R
            s.points(pp, (255, 255, 255), 7)
            s.label(pp * 1.15, f"periapsis {n['altitude']:,.0f} km", (235, 235, 235))
            L = max(6.0, 2.5 * n["rp"] / R)
            if f["sun_dir"] is not None:
                s.line(np.vstack([np.zeros(3), f["sun_dir"] * L]), (255, 210, 60), 2.0, 0.9)
                s.label(f["sun_dir"] * L, "to the Sun", (255, 220, 120))
            if f["planet_vel_dir"] is not None:
                s.line(np.vstack([np.zeros(3), f["planet_vel_dir"] * L]), (150, 220, 255), 2.0, 0.9)
                s.label(f["planet_vel_dir"] * L, f"{nm(n['body'])}'s orbital velocity", (170, 225, 255))
            s.set_legend([((255, 200, 90), "spacecraft"), (c, f"{nm(n['body'])} (true size)"),
                          ((150, 150, 150), "minimum altitude"), ((255, 210, 60), "Sun direction")])

        def info(i):
            return "\n".join([f"{_hms(f['t'][i])} from periapsis",
                              f"altitude  {f['altitude'][i]:12,.0f} km",
                              f"speed     {f['speed'][i]:12.3f} km/s",
                              f"v∞ in/out {n['vinf_in']:.3f} / {n['vinf_out']:.3f} km/s",
                              f"turn {n['turn_deg']:.1f}°, Δv {n['dv'] * 1000:.0f} m/s"])
        sp = (("10 min/s", 600.0), ("50 min/s", 3000.0), ("2 min/s", 120.0))
        k0 = int(np.argmin(np.abs(f["t"] + min(6 * 3600.0, 0.4 * abs(f["t"][0])))))
        self.fbanim.load(f["t"], r, [dict(name=nm(n["body"]), pos=np.zeros(3), color=c, sphere=1.0)], static=static,
                         extent=max(6.0, 3 * n["rp"] / R), info=info, fmt_time=_hms, speeds=sp, speed_index=0,
                         grid=False, fit=r[near], start=k0)

    def problems(self):
        from .checks import date_order, range_rows
        out = []
        if not self.target.text().strip():
            out.append("enter a target (planet or small-body name)")
        out += date_order(self.l0, self.l1, "launch window")
        out += range_rows(self.tof, 1, 2, "time of flight")
        if self.sample_return() and self.stay0.value() >= self.stay1.value():
            out.append("stay at the target: the shortest stay must be below the longest")
        return out


def _hm(t):
    f = (t % 1.0) * 24.0
    return f"{int(f):02d}:{int((f % 1) * 60):02d} TDB"


def budget_html(sol):
    rows = [("Launch", sol["launch_date"], f"v∞ {sol['launch_vinf']:.3f} km/s, C3 {sol['c3']:.2f} km²/s² (launcher)")]
    if sol["nodes"][0]["dv"] > 1e-4:
        rows.append(("Launch v∞ above the limit", sol["launch_date"],
                     f"{sol['nodes'][0]['dv'] * 1000:.1f} m/s (paid by the spacecraft)"))
    lunar = sol.get("lunar", {})
    ev = []
    for d in sol["dsm"]:
        if d["dv"] > 1e-4:
            ev.append((d["mjd"], "Deep-space manoeuvre", d["date"], f"{d['dv'] * 1000:.1f} m/s"))
    for n in sol["nodes"][1:]:
        k = n["kind"]
        if k == "flyby":
            ev.append((n["mjd"], f"{nm(n['body'])} flyby", n["date"], f"altitude {n['altitude']:.0f} km, Δv {n['dv'] * 1000:.1f} m/s"))
        elif k == "rendezvous":
            ev.append((n["mjd"], f"Rendezvous with {nm(n['body'])}", n["date"],
                       f"v∞ {n['vinf_in']:.3f} km/s, Δv {n['dv'] * 1000:.1f} m/s"))
        elif k == "target departure":
            ev.append((n["mjd"], f"Departure from {nm(n['body'])}", n["date"],
                       f"v∞ {n['vinf_out']:.3f} km/s, Δv {n['dv'] * 1000:.1f} m/s"))
        elif k == "earth return":
            ev.append((n["mjd"], "Earth arrival (direct entry)", n["date"],
                       f"v∞ {n['vinf_in']:.3f} km/s, entry speed {sol.get('entry_speed', 0):.2f} km/s at 125 km"))
        elif k == "arrival":
            ev.append((n["mjd"], "Arrival", n["date"], f"v∞ {n['vinf_in']:.3f} km/s, Δv {n['dv'] * 1000:.1f} m/s"))
    rows += [r[1:] for r in sorted(ev, key=lambda e: e[0])]
    notes = []
    for mode, what in (("departure", "Departure from LEO (200 km)"), ("return", "Capture into LEO (200 km)")):
        L = lunar.get(mode)
        if L and L.get("ok"):
            tl = L.get("timeline", {})
            notes.append((f"<p>Timeline: manoeuvre at perigee {tl.get('perigee_date')}, lunar flyby {L['node']['date']}, "
                          f"geocentric leg {tl.get('geocentric_days', 0):.1f} d, heliocentric node "
                          f"{sol['launch_date'] if mode == 'departure' else sol['arrival_date']}.</p>" if tl else "")
                         + f"<p>{what}: <b>{L['total_dv']:.3f} km/s</b> with the lunar flyby on {L['node']['date']} "
                         f"(manoeuvre at perigee {L['dv_leo']:.3f} km/s, flyby at {L['node']['altitude']:.0f} km with "
                         f"{L['node']['dv'] * 1000:.0f} m/s), against <b>{L['direct_dv']:.3f} km/s</b> direct: "
                         f"{'saves' if L['saving'] > 0 else 'costs'} {abs(L['saving']) * 1000:.0f} m/s.</p>")
        elif L is not None:
            notes.append(f"<p>{what}: no lunar flyby candidate passed the reachability and two-body reconstruction "
                         f"checks; direct {L['direct_dv']:.3f} km/s.</p>")
    if sol.get("mission") == "sample return":
        notes.append(f"<p>Stay at {nm(sol['sequence'][1])}: {sol['stay_days']:.0f} days. Mission duration "
                     f"{sol['tof_days']:.0f} days.</p>")
    body = "".join(f"<tr><td>{html.escape(r[0])}</td><td>{r[1]}</td><td>{html.escape(r[2])}</td></tr>" for r in rows)
    return (f"<h3>{'-'.join(nm(s) for s in sol['sequence'])}</h3>"
            f"<p>Time of flight {sol['tof_days']:.0f} days. Spacecraft Δv (excluding launch): "
            f"<b>{sol['dv_total']:.3f} km/s</b>.</p><table cellpadding=4>"
            f"<tr><th align=left>Event</th><th align=left>Date</th><th align=left>Value</th></tr>{body}</table>"
            + "".join(notes))








