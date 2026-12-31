"""Moon tours page: classical tour design about a planet (halo.tours)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import tours, tours3b, tours_eph
from .common import Page, _button, _date_edit, _group, _spin
from .theme import KpiStrip
from .views import Scene3D, Table, pen, plot2d

DAY = 86400.0
METHODS = ["Resonance hopping", "Cranking", "Non-resonant returns", "Multi-moon tour",
           "Planet capture with flyby", "Endgame (leveraging)",
           "Distant flyby kick (3-body)", "Ballistic capture (3-body)", "Manifold transfer (3-body)"]
# inputs each method reads; the others are greyed out
USES = {
    "Resonance hopping": ("vinf", "p_start", "p_target", "alt_min"),
    "Cranking": ("vinf", "p_start", "alt_min"),
    "Non-resonant returns": ("vinf",),
    "Multi-moon tour": ("vinf", "p_start", "alt_min", "moon2"),
    "Planet capture with flyby": ("vinf", "p_target", "alt_min"),
    "Endgame (leveraging)": ("vinf", "alt_min"),
    "Distant flyby kick (3-body)": ("p_start", "jacobi"),
    "Ballistic capture (3-body)": ("jacobi", "alt_min"),
    "Manifold transfer (3-body)": ("moon2", "jacobi", "tb_aligned"),
}
MOON_COLORS = [(90, 170, 255), (120, 220, 130), (255, 120, 110), (255, 200, 90), (200, 140, 255),
               (110, 220, 220), (240, 150, 200)]


class MoonToursPage(Page):
    title = "Moon tours"
    summary = (
        "Design a tour of a planet's moons in the patched-conic approximation: the moons move on "
        "circular coplanar orbits, and each flyby rotates the hyperbolic excess velocity (v∞) relative to the moon "
        "and preserves its magnitude. Resonance hopping determines the sequence of same-moon resonant "
        "orbits with the shortest total time between two orbital periods, subject to a minimum flyby altitude. Cranking rotates the orbit "
        "plane at constant period to change the inclination. Non-resonant returns are the inclined orbits "
        "that encounter the moon again at the opposite node. A multi-moon tour changes the period at each moon until one flyby "
        "reaches the next moon's orbit, from the chosen moon to the 'To moon' through the moons between "
        "them. Planet capture interprets v∞ as the arrival speed at the planet and computes the insertion manoeuvre "
        "into the target period with a flyby of the moon before the insertion. The endgame reduces v∞ by small manoeuvres at the far apsis "
        "(leveraging) and compares a hyperbolic arrival with a ballistic capture. Three methods use the "
        "planet–moon three-body model instead: the energy kick of a flyby that stays outside the moon's "
        "Hill sphere, the set of low periapses reached by ballistic capture at a given Jacobi constant, "
        "and a moon-to-moon transfer along the L1 and L2 manifold tubes. The Tisserand graph shows every moon's "
        "constant-v∞ curves in periapsis and apoapsis radius; the Tisserand–Poincaré tab adds the "
        "curves above T = 3, where the moon is accessible only through the L1 and L2 necks. The results "
        "are initial solutions for a refinement in an ephemeris model."
    )

    def __init__(self, win):
        super().__init__(win, controls_width=(340, 420))
        self.planet = QtWidgets.QComboBox(); self.planet.addItems([p.title() for p in tours.systems()])
        self.planet.setCurrentText("Jupiter")
        self.moon = QtWidgets.QComboBox()
        self.method = QtWidgets.QComboBox(); self.method.addItems(METHODS)
        self.vinf = _spin(6.0, 0.1, 30.0, 0.1, 2, "km/s")
        self.p_start = _spin(200.0, 0.1, 2000.0, 5.0, 2, "d")
        self.p_target = _spin(14.4, 0.1, 2000.0, 1.0, 2, "d")
        self.alt_min = _spin(300.0, 0.0, 50000.0, 50.0, 0, "km")
        self.moon2 = QtWidgets.QComboBox()
        self.jacobi = _spin(3.0035, 2.9, 3.1, 0.0001, 5, "")
        self.tb_aligned = QtWidgets.QCheckBox("Aligned inertial patched-Δv transfer")
        self.tb_aligned.setChecked(True)
        self.tb_aligned.setToolTip("Rotate the arrival moon's manifold tube by Δφ so the patched-Δv transfer connects both moons continuously in the planet-centred inertial frame.")
        self.b_run = _button("Compute tour", primary=True)
        self.b_run.clicked.connect(self.run)
        self.start_date = _date_edit("2032-03-01")
        self.b_refine = _button("Refine in the ephemeris model")
        self.b_refine.clicked.connect(self.refine)
        self.b_refine.setToolTip("Re-solve the resonance chain with the moon where the satellite ephemeris "
                                 "puts it (Kepler arcs about the planet, flybys at the moon's centre).")
        g = _group("Tour", [
            ("Planet", self.planet), ("Moon", self.moon), ("Method", self.method),
            ("Excess speed v∞", self.vinf), ("Initial period", self.p_start),
            ("Target period", self.p_target), ("Min. flyby altitude", self.alt_min),
            ("To moon", self.moon2), ("Jacobi constant", self.jacobi), self.tb_aligned, self.b_run,
            ("First flyby date", self.start_date), self.b_refine,
        ])
        self.tour_form = g.layout()
        self.form.addWidget(g)
        self.out_txt = QtWidgets.QTextBrowser()
        self.form.addWidget(self.out_txt, 1)
        self.finish()

        top = QtWidgets.QWidget(); tv = QtWidgets.QVBoxLayout(top); tv.setContentsMargins(0, 0, 0, 0)
        self.kpis = KpiStrip()
        tv.addWidget(self.kpis)
        self.right.insertWidget(0, top)

        self.graph = plot2d("Tisserand graph", "Apoapsis radius [planet radii]", "Periapsis radius [planet radii]", logx=True)
        self.tp_graph = plot2d("Tisserand–Poincaré graph", "Apoapsis radius [planet radii]",
                               "Periapsis radius [planet radii]", logx=True)
        self.tabs.addTab(self.graph, "Tisserand graph")
        self.tabs.addTab(self.tp_graph, "Tisserand–Poincaré")
        self.tb_plot = plot2d("Three-body result", "", "")
        self.tabs.addTab(self.tb_plot, "Three-body")
        self.view3d = Scene3D()
        self.tabs.addTab(self.view3d, "3D")
        self.table = Table(["Leg", "Orbit", "Period [d]", "rp [R]", "ra [R]", "Inc [deg]", "Turn [deg]",
                            "Flyby alt [km]", "Time [d]"])
        self.add_bottom("Legs", self.table, 200)
        self.planet.currentIndexChanged.connect(self._planet_changed)
        self.moon.currentIndexChanged.connect(self._moon_changed)
        self.method.currentIndexChanged.connect(self._method_changed)
        self._planet_changed()
        self.moon.setCurrentText("Ganymede")
        self.moon2.setCurrentText("Europa")
        self._method_changed()
        self.result = None
        from .encounter_tab import EncounterTab
        self.encounters = EncounterTab(self)
        self.tabs.addTab(self.encounters, "Mission flybys")
        self.tabs.currentChanged.connect(self._switch_view)

    def result_rows(self):
        return [] if self.tabs.shown() is self.encounters else None     # that tab shows a flown or planned tour, with its own values

    def _switch_view(self, *_):
        if not hasattr(self, "encounters"):
            return
        selected = self.tabs.shown() is self.encounters
        if selected and not getattr(self, "_inspecting", False):
            self._restore_panel = not self.controls_scroll.isHidden()
            self.controls_scroll.hide()
        elif not selected and getattr(self, "_inspecting", False):
            self.controls_scroll.setVisible(self._restore_panel)
        self._inspecting = selected
        self.right.widget(self.right.count()-1).setVisible(not selected and self.table.rowCount()>0)
        self.stage._soon.start()

    def open_target(self, r):
        """A moon chosen in the atlas (halo.route): resonance hopping at that moon."""
        self.planet.setCurrentText(r.planet)
        self.moon.setCurrentText(r.target.title())
        s = self.system()
        self.method.setCurrentText("Resonance hopping")
        m = s[r.target]
        q = tours.first_tour(m, alt_min=self.alt_min.value(), planet_radius=s.radius)
        if not q["flybys"]:                       # too light to turn v∞ from one resonance to the next: approach by leveraging
            self.method.setCurrentText("Endgame (leveraging)")
            q["vinf"] = next((V for f in (0.06, 0.07, 0.08, 0.1, 0.12) if tours.endgame_steps(m, V := round(f * m.speed, 2), alt_min=self.alt_min.value())), q["vinf"])
        self.vinf.setValue(q["vinf"])
        self.p_start.setValue(q["period_start"] / DAY)
        self.p_target.setValue(q["period_target"] / DAY)

    # ------------------------------------------------------------ inputs
    def system(self):
        return tours.MoonSystem.system(self.planet.currentText())

    def _planet_changed(self, *_):
        self.moon.blockSignals(True)
        self.moon.clear()
        self.moon.addItems([n.title() for n in self.system().names()])
        self.moon.blockSignals(False)
        self.moon2.clear()
        self.moon2.addItems([n.title() for n in self.system().names()])
        self._moon_changed()
        self.result = None               # a result for another planet's moons no longer applies
        self._refine_state()
        if hasattr(self, "banner"):
            self.check_inputs()

    def _moon_changed(self, *_):
        """Default Jacobi constant: the capture band just below the moon's L2 energy; for the manifold
        transfer a lower value, whose Lyapunov orbits are large enough for the tubes to have visible width."""
        if self.moon.currentText():
            lv = tours3b.jacobi_levels(self.system()[self.moon.currentText()])
            frac = 0.8 if self.method.currentText() == "Manifold transfer (3-body)" else 0.97
            self.jacobi.setValue(3.0 + frac * (lv["C_L1"] - 3.0))

    def _method_changed(self, *_):
        used = USES[self.method.currentText()]
        self._moon_changed()
        for name in ("vinf", "p_start", "p_target", "alt_min", "moon2", "jacobi", "tb_aligned"):
            getattr(self, name).setEnabled(name in used)
            self.tour_form.setRowVisible(getattr(self, name), name in used)
        hop = self.method.currentText() == "Resonance hopping"
        for w in (self.start_date, self.b_refine):
            self.tour_form.setRowVisible(w, hop)
        self._refine_state()

    def _refine_state(self):
        """Refinement needs a computed resonance chain and the planet's satellite ephemeris."""
        res = getattr(self, "result", None)
        ok = (self.method.currentText() == "Resonance hopping" and bool(res) and res.get("seq") is not None
              and tours_eph.default_kernels(self.planet.currentText()) is not None)
        self.b_refine.setEnabled(ok)
        self.start_date.setEnabled(self.method.currentText() == "Resonance hopping")

    def problems(self):
        out = []
        method = self.method.currentText()
        if not self.moon.currentText():
            return out
        if method == "Manifold transfer (3-body)" and self.moon2.currentText() == self.moon.currentText():
            return ["Choose a different moon to transfer to."]
        if method == "Multi-moon tour" and self.moon2.currentText() == self.moon.currentText():
            return ["Choose a different moon to end the tour at."]
        if method not in ("Resonance hopping", "Cranking", "Multi-moon tour"):
            return out
        moon = self.system()[self.moon.currentText()]
        if tours.pump_for_period(moon, self.vinf.value(), self.p_start.value() * DAY) is None:
            lo, hi = self._period_range(moon)
            out.append(f"The start period is not reachable at this v∞ (range {lo:.1f} to {hi} d).")
        return out

    def _period_range(self, moon):
        o = tours.vinf_to_orbit(moon, self.vinf.value(), np.array([0.0, np.pi]))
        hi = o["period"][0] / DAY
        return o["period"][1] / DAY, (f"{hi:.1f}" if np.isfinite(hi) else "escape")

    # ------------------------------------------------------------ compute
    def run(self):
        sysm = self.system()
        moon = sysm[self.moon.currentText()]
        V, alt = self.vinf.value(), self.alt_min.value()
        R = sysm.radius
        method = self.method.currentText()
        rows, path, note = [], [], ""
        orbits = []                     # (a, e, inc, encounter radius) for the 3D view
        dmax = tours.max_turn(moon, V, alt)
        if method == "Resonance hopping":
            res = tours.pump_sequence(moon, V, self.p_start.value() * DAY, self.p_target.value() * DAY,
                                      alt_min=alt, planet_radius=R)
            o0 = tours.vinf_to_orbit(moon, V, tours.pump_for_period(moon, V, self.p_start.value() * DAY))
            path.append((o0["ra"], o0["rp"]))
            for i, l in enumerate(res["legs"], 1):
                rows.append([str(i), f"{l['n']}:{l['m']}", f"{l['period'] / DAY:.2f}", f"{l['rp'] / R:.2f}",
                             f"{l['ra'] / R:.2f}", "0.0", f"{np.degrees(l['turn']):.2f}",
                             f"{l['flyby_altitude']:.0f}", f"{l['t_cumulative'] / DAY:.1f}"])
                path.append((l["ra"], l["rp"]))
                orbits.append((l["a"], l["e"], 0.0, moon.sma))
            total, n = res["total_time"], res["flybys"]
            if not res["found"]:
                note = ("No chain of resonances reaches the target period: one flyby turns v∞ by at most "
                        f"{np.degrees(dmax):.2f}°, less than the difference between neighbouring resonances. "
                        "Lower the altitude limit or v∞, or try the endgame with leveraging.")
        elif method == "Cranking":
            nm = tours.nearest_resonance(self.p_start.value() * DAY, moon.period, tol=0.5) or (1, 1)
            res = tours.crank_sequence(moon, V, nm[0], nm[1], 0.0, np.pi, alt_min=alt)
            for i, l in enumerate(res["legs"], 1):
                o = tours.vinf_to_orbit(moon, V, res["pump"], l["crank"])
                rows.append([str(i), f"{nm[0]}:{nm[1]} crank {np.degrees(l['crank']):.0f}°", f"{o['period'] / DAY:.2f}",
                             f"{o['rp'] / R:.2f}", f"{o['ra'] / R:.2f}", f"{np.degrees(l['inc']):.2f}",
                             f"{np.degrees(l['turn']):.2f}", f"{l['flyby_altitude']:.0f}",
                             f"{l['t_cumulative'] / DAY:.1f}"])
                orbits.append((o["a"], o["e"], l["inc"], moon.sma))
            o = tours.vinf_to_orbit(moon, V, res["pump"])
            path.append((o["ra"], o["rp"]))
            total, n = res["total_time"], res["flybys"]
            note = (f"Crank angle 0° to 180° on the {nm[0]}:{nm[1]} resonance (the resonance nearest the start "
                    f"period). Largest inclination to the moon's orbit plane: {np.degrees(res['inc_max']):.1f}°.")
        elif method == "Multi-moon tour":
            seq = self._sequence(sysm)
            res = tours.multi_moon_tour(sysm, seq, V, self.p_start.value() * DAY, alt_min=alt)
            for i, l in enumerate(res["legs"], 1):
                rows.append([str(i), f"{l['label']}  (v∞ {l['vinf']:.2f} km/s)", f"{l['period'] / DAY:.2f}",
                             f"{l['rp'] / R:.2f}", f"{l['ra'] / R:.2f}", "0.0", f"{np.degrees(l['turn']):.2f}",
                             f"{l['flyby_altitude']:.0f}" if np.isfinite(l["flyby_altitude"]) else "—",
                             f"{l['t_cumulative'] / DAY:.1f}"])
                path.append((l["ra"], l["rp"]))
                orbits.append((l["a"], l["e"], 0.0, sysm[l["moon"]].sma))
            total, n = res["total_time"], res["flybys"]
            last = sysm[seq[-1]]
            note = ("Moons visited: " + ", ".join(s.title() for s in seq) + ". ")
            if res["found"]:
                note += (f"Arrival at {last.name.title()} with v∞ = <b>{res['vinf_final']:.2f} km/s</b>; insertion "
                         f"into a circular orbit at {alt:.0f} km from there: "
                         f"{tours.insertion_dv(last, res['vinf_final'], alt) * 1e3:.0f} m/s. ")
            else:
                note += f"<b>The tour stops early:</b> {res['reason']}. "
            note += ("Each hand-over arrives tangent to the next moon's orbit. The phases of the moons are not "
                     "solved, so the times are lower bounds.")
        elif method == "Planet capture with flyby":
            rps = np.linspace(1.05 * R, 0.98 * moon.sma, 14)
            best = None
            for i, rp in enumerate(rps, 1):
                try:
                    c = tours.capture(moon, V, rp, self.p_target.value() * DAY, alt_min=alt, rp_min=1.05 * R)
                except ValueError:
                    continue
                if not np.isfinite(c["dv"]):
                    continue
                rows.append([str(len(rows) + 1), f"arrival periapsis {rp / R:.2f} R: manoeuvre {c['dv'] * 1e3:.0f} m/s "
                             f"({c['dv_no_flyby'] * 1e3:.0f} without the flyby)", f"{self.p_target.value():.2f}",
                             f"{c['rp'] / R:.2f}", "—", "0.0", f"{np.degrees(c['turn']):.2f}",
                             f"{c['flyby_altitude']:.0f}" if np.isfinite(c["flyby_altitude"]) else "—", "—"])
                if best is None or c["dv"] < best[1]["dv"]:
                    best = (rp, c)
            if best is None:
                self.table.fill([])
                self.out_txt.setHtml("No arrival hyperbola at this v∞ gives a capture into the target period.")
                return
            rp, c = best
            a_t = (sysm.gm * (self.p_target.value() * DAY / (2 * np.pi)) ** 2) ** (1.0 / 3.0)
            orbits.append((a_t, 1.0 - c["rp"] / a_t, 0.0, None))
            helps = bool(np.isfinite(c["flyby_altitude"]))
            total, n = np.nan, int(helps)
            dmax = tours.max_turn(moon, c["vinf_moon"], alt)
            flyby = (f"after a {moon.name.title()} flyby at {c['flyby_altitude']:.0f} km "
                     f"(v∞ at the moon {c['vinf_moon']:.2f} km/s), against {c['dv_no_flyby'] * 1e3:.0f} m/s without "
                     f"the flyby: <b>{c['saving'] * 1e3:.0f} m/s saved</b>" if helps else
                     f"without a flyby. At the other periapses in the table a {moon.name.title()} flyby can reduce "
                     "the insertion Δv, but not below this value")
            note = (f"v∞ is the arrival speed at {sysm.planet.title()}. "
                    f"Best arrival periapsis {rp / R:.2f} R: insertion manoeuvre <b>{c['dv'] * 1e3:.0f} m/s</b> at "
                    f"{c['rp'] / R:.2f} R {flyby}. Each row is one arrival periapsis; the "
                    "periapsis is kept above 1.05 planet radii and radiation is not considered.")
        elif method == "Endgame (leveraging)":
            steps = tours.endgame_steps(moon, V, alt_min=alt)
            if not steps:
                self.table.fill([])
                self.out_txt.setHtml("No exterior resonance reduces v∞ from this value with a manoeuvre of 40 m/s. "
                                     "Start from a higher v∞ or a larger moon.")
                return
            res = tours3b.low_energy_endgame(moon, V, steps, altitude=alt)
            for i, l in enumerate(res["classical"]["legs"], 1):
                o = l["orbit2"]
                rows.append([str(i), f"{l['n']}:{l['m']}  manoeuvre {l['dv'] * 1e3:.0f} m/s  v∞ → {l['vinf_out']:.3f}",
                             f"{o['period'] / DAY:.2f}", f"{o['rp'] / R:.2f}", f"{o['ra'] / R:.2f}", "0.0",
                             f"{np.degrees(l['turn']):.2f}" if "turn" in l else "—",
                             f"{l['flyby_altitude']:.0f}" if "flyby_altitude" in l else "—",
                             f"{l['t_cumulative'] / DAY:.1f}"])
                path.append((o["ra"], o["rp"]))
                orbits.append((o["a"], o["e"], 0.0, moon.sma))
            total, n = res["total_time"], len(steps)
            note = (f"Insertion at {alt:.0f} km altitude, circular. Direct from v∞ = {V:.2f} km/s: "
                    f"<b>{res['dv_direct'] * 1e3:.0f} m/s</b>. Leveraging then hyperbolic arrival: "
                    f"<b>{res['dv_classical'] * 1e3:.0f} m/s</b>. Leveraging, one additional manoeuvre to the capture "
                    f"energy ({res['dv_to_capture'] * 1e3:.0f} m/s) and insertion from a ballistic capture: "
                    f"<b>{res['dv_total'] * 1e3:.0f} m/s</b>. The chain is greedy, not optimal, and the "
                    "capture is an energy budget, not a targeted trajectory.")
        elif method in ("Distant flyby kick (3-body)", "Ballistic capture (3-body)", "Manifold transfer (3-body)"):
            self._three_body(sysm, moon, method, alt)
            return
        else:
            sols = tours.pi_transfers(moon, V)
            for i, s in enumerate(sols, 1):
                rows.append([str(i), f"via {s['via']}", f"{s['period'] / DAY:.2f}", f"{s['rp'] / R:.2f}",
                             f"{s['ra'] / R:.2f}", f"{np.degrees(s['inc']):.2f}", "—", "—", f"{s['tof'] / DAY:.1f}"])
                path.append((s["ra"], s["rp"]))
                orbits.append((s["a"], s["e"], s["inc"], moon.sma))
            total, n = np.nan, len(sols)
            note = ("Each row is one inclined orbit that leaves the moon and meets it again half a moon "
                    "revolution (plus whole revolutions) later, at the opposite node. Time is the time of flight.")
        self.table.fill(rows)
        self.kpis.set_metrics([
            ("Flybys" if method != "Non-resonant returns" else "Solutions", str(n)),
            ("Total time", f"{total / DAY:.1f} d" if np.isfinite(total) else "—"),
            ("Max turn per flyby", f"{np.degrees(dmax):.2f}°"),
            ("Moon period", f"{moon.period / DAY:.3f} d"),
        ])
        self.out_txt.setHtml(
            f"<b>{method}</b> at {moon.name.title()}, v∞ = {V:.2f} km/s, flyby altitude ≥ {alt:.0f} km.<br>{note}"
            "<br><br>Model: circular coplanar moons, instantaneous flybys. Against a three-body propagation at "
            "Ganymede the patched v∞ is 30–50 m/s high; below about 2 km/s the model is not adequate.")
        self._draw(sysm, moon, V, path,
                   connect=(method in ("Resonance hopping", "Endgame (leveraging)", "Multi-moon tour")))
        self._draw3d(sysm, orbits)
        self.tabs.setCurrentWidget(self.graph)
        self.result = dict(method=method, inputs=self.inputs(), rows=rows, total_time=total,
                           seq=res if method == "Resonance hopping" and res["found"] else None, moon=moon.name)
        self._refine_state()

    def refine(self):
        """Resonance chain on the ephemeris (Kepler arcs); the result is listed under the summary."""
        res = self.result
        kernels = tours_eph.default_kernels(self.planet.currentText())
        if not res or res.get("seq") is None or kernels is None:
            return
        sysm = self.system()
        moon = sysm[res["moon"]]
        et0 = (self.start_date.date().toJulianDay() - 2451545.0) * DAY - 0.5 * DAY + 69.184    # 00:00 UTC of that day (TDB - UTC = 69.184 s)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            eph = tours_eph.Ephemeris(kernels, sysm.planet, et0 - 2 * DAY, et0 + res["seq"]["total_time"] + 5 * DAY)
            g = tours_eph.guess_from_pump_sequence(eph, moon, et0, res["seq"])
            out = tours_eph.refine(eph, g, alt_min=self.alt_min.value())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        rows = "".join(
            f"<tr><td>{f['utc'].replace('T', ' ')}</td><td align=right>{f['time_shift'] / 3600.0:+.2f}</td>"
            f"<td align=right>{f['vinf_out'] if np.isfinite(f['vinf_out']) else f['vinf_in']:.3f}</td>"
            f"<td align=right>{'—' if not np.isfinite(f['altitude']) else format(f['altitude'], '.0f')}</td></tr>"
            for f in out["flybys"])
        low = [f for f in out["flybys"] if not f["feasible"]]
        self.out_txt.setHtml(
            f"<b>Resonance chain on the ephemeris</b> at {moon.name.title()}, first flyby {out['flybys'][0]['utc'][:10]}."
            "<table cellspacing=6><tr><th>Flyby (UTC)</th><th>Shift [h]</th><th>v∞ [km/s]</th><th>Altitude [km]</th></tr>"
            f"{rows}</table>"
            f"Largest miss at a flyby: {out['position_error']:.1f} km; v∞ mismatch {out['vinf_mismatch'] * 1e3:.2f} m/s. "
            + (f"<b>{len(low)} flyby(s) below the minimum altitude.</b> " if low else "")
            + "Shift is against the circular-moon design. Kepler arcs about the planet, flybys at the moon's centre; "
              "the solution nearest the design is kept, and a miss of a few km normal to the moon's orbit plane "
              "remains because a resonant return cannot correct it. Planet J2, the Sun and the other moons: "
              "halo.tours_eph.refine(model='perturbed').")
        self.result["refined"] = out

    def _sequence(self, sysm):
        """Moons from 'Moon' to 'To moon' in order of orbit radius, both included."""
        names = sorted(sysm.names(), key=lambda k: sysm[k].sma)
        i, j = names.index(self.moon.currentText().upper()), names.index(self.moon2.currentText().upper())
        return names[i:j + 1] if i <= j else names[j:i + 1][::-1]

    def _draw3d(self, sysm, orbits, tubes=(), patched=None):
        """Planet, moon orbits and the tour's orbits, in planet radii. When
        ``patched`` is provided (three-body manifold transfer), renders both
        aligned manifold tubes and the continuous golden patched-Δv transfer
        trajectory with labeled burn markers."""
        R = sysm.radius
        v = self.view3d
        names = sysm.names()
        shown = [o for o in orbits if np.isfinite(o[0]) and o[0] > 0 and o[1] < 1]
        ext = max([sysm[k].sma for k in names] + [min(o[0] * (1 + o[1]), 2.5 * max(sysm[k].sma for k in names))
                                                  for o in shown]) / R
        v.begin(extent=ext, grid=False)
        v.setCameraPosition(distance=1.7 * ext)      # the view is flat: the system can fill the frame
        v.sphere((0, 0, 0), 1.0, body=self.planet.currentText().lower())
        th = np.linspace(0, 2 * np.pi, 361)
        legend = []
        for i, k in enumerate(names):
            c = MOON_COLORS[i % len(MOON_COLORS)]
            r = sysm[k].sma / R
            v.line(np.c_[r * np.cos(th), r * np.sin(th), 0 * th], c, 1.0, 0.55)
            pos_m = (r, 0.0, 0.0)
            if patched is not None:
                if k.upper() == self.moon.currentText().upper():
                    pos_m = (patched["moon1_xy"][0] / R, patched["moon1_xy"][1] / R, 0.0)
                elif k.upper() == self.moon2.currentText().upper():
                    pos_m = (patched["moon2_xy"][0] / R, patched["moon2_xy"][1] / R, 0.0)
            v.sphere(pos_m, max(sysm[k].radius / R, 0.014 * ext), color=c, body=k)
            legend.append((c, k.title()))
        for a, e, inc, r_enc in shown:
            p = a * (1 - e * e)
            th0 = 0.0 if r_enc is None or e < 1e-9 else float(np.arccos(np.clip((p / r_enc - 1) / e, -1, 1)))
            rr = p / (1 + e * np.cos(th))
            x, y = rr * np.cos(th - th0), rr * np.sin(th - th0)
            v.line(np.c_[x, y * np.cos(inc), y * np.sin(inc)] / R, (255, 255, 255), 1.4, 0.85)
        if shown:
            legend.append(((255, 255, 255), "Tour orbits"))
        for idx_t, (tb, c, nm_) in enumerate(tubes):
            xy = tb["inertial"] / R
            if patched is not None and idx_t == 1:
                phi = patched["delta_phi"]
                cp, sp = float(np.cos(phi)), float(np.sin(phi))
                xy = np.stack([cp * xy[:, :, 0] - sp * xy[:, :, 1], sp * xy[:, :, 0] + cp * xy[:, :, 1]], axis=2)
            v.lines([np.c_[row, np.zeros(len(row))] for row in xy if np.all(np.isfinite(row))], c, 1.0, 0.42)
            legend.append((c, nm_))
        if patched is not None:
            gold = (255, 218, 70)
            amber = (255, 145, 55)
            v.line(np.c_[patched["from_xy"] / R, np.zeros(len(patched["from_xy"]))], gold, 3.2, 1.0)
            if len(patched["bridge_xy"]) > 1:
                v.line(np.c_[patched["bridge_xy"] / R, np.zeros(len(patched["bridge_xy"]))], amber, 3.2, 1.0)
            v.line(np.c_[patched["to_xy"] / R, np.zeros(len(patched["to_xy"]))], gold, 3.2, 1.0)
            b1 = np.array([patched["burn1_xy"][0] / R, patched["burn1_xy"][1] / R, 0.0])
            v.points(b1, (255, 240, 120), 12.0)
            v.label(b1 + [0, 0, 0.04 * ext], f"Δv₁ {patched['dv1_kms'] * 1e3:.0f} m/s", (255, 235, 120))
            if patched["burn2_xy"] is not None:
                b2 = np.array([patched["burn2_xy"][0] / R, patched["burn2_xy"][1] / R, 0.0])
                v.points(b2, (255, 165, 80), 12.0)
                v.label(b2 + [0, 0, 0.04 * ext], f"Δv₂ {patched['dv2_kms'] * 1e3:.0f} m/s", (255, 185, 95))
            legend.insert(0, (gold, f"Patched transfer ({(patched['dv1_kms'] + patched['dv2_kms']) * 1e3:.0f} m/s)"))
        v.set_legend(legend)

    def inputs(self):
        return dict(method=self.method.currentText(), planet=self.planet.currentText(), moon=self.moon.currentText(), moon2=self.moon2.currentText(),
                    vinf=self.vinf.value(), alt=self.alt_min.value(), start=self.p_start.value(), target=self.p_target.value(), jacobi=self.jacobi.value(),
                    sequence=self._sequence(self.system()) if self.method.currentText() == "Multi-moon tour" else None)

    def library_code(self):
        """The computation of the result with the Halo library, from the inputs it was made with."""
        q = self.result["inputs"] if self.result else self.inputs()
        m, pl = q["moon"].lower(), q["planet"].lower()
        V, alt, start, target, D = q["vinf"], q["alt"], q["start"], q["target"], "86400.0"
        calls = {
            "Resonance hopping": f"res = tours.pump_sequence(moon, {V!r}, {start!r} * {D}, "
                                 f"{target!r} * {D}, alt_min={alt!r}, planet_radius=system.radius)",
            "Cranking": f"n, m = tours.nearest_resonance({start!r} * {D}, moon.period, tol=0.5) or (1, 1)\n"
                        f"res = tours.crank_sequence(moon, {V!r}, n, m, 0.0, np.pi, alt_min={alt!r})",
            "Non-resonant returns": f"res = tours.pi_transfers(moon, {V!r})",
            "Multi-moon tour": f"res = tours.multi_moon_tour(system, {q['sequence']!r}, {V!r}, "
                               f"{start!r} * {D}, alt_min={alt!r})",
            "Planet capture with flyby": f"res = tours.capture(moon, {V!r}, 0.5 * moon.sma, {target!r} * {D}, "
                                         f"alt_min={alt!r}, rp_min=1.05 * system.radius)   # scan the arrival periapsis",
            "Endgame (leveraging)": f"steps = tours.endgame_steps(moon, {V!r}, alt_min={alt!r})\n"
                                    f"res = tours3b.low_energy_endgame(moon, {V!r}, steps, altitude={alt!r})",
            "Distant flyby kick (3-body)": f"a = ({start!r} * {D} / moon.period) ** (2.0 / 3.0)\n"
                                           f"res = tours3b.kick_function(moon, a, tisserand={q['jacobi']!r})",
            "Ballistic capture (3-body)": f"res = tours3b.capture_map(moon, {q['jacobi']!r}, alt_min={alt!r})",
            "Manifold transfer (3-body)": f"res = tours3b.tube_transfer(system, {m!r}, {q['moon2'].lower()!r})",
        }
        return "\n".join([f"# {q['method']}, with the Halo library", "import numpy as np",
                          "from halo import tours, tours3b", "", f"system = tours.MoonSystem.system({pl!r})",
                          f"moon = system[{m!r}]", calls[q["method"]], "print(res)"]) + "\n"

    def _three_body(self, sysm, moon, method, alt):
        R, C = sysm.radius, self.jacobi.value()
        lv = tours3b.jacobi_levels(moon)
        p = self.tb_plot
        p.clear()
        pi = p.getPlotItem()
        rows = []
        if method == "Distant flyby kick (3-body)":
            a = (self.p_start.value() * DAY / moon.period) ** (2.0 / 3.0)
            kf = tours3b.kick_function(moon, a, tisserand=C, n=241)
            pi.setTitle(f"Change of semi-major axis in one flyby of {moon.name.title()}")
            pi.setLabel("bottom", "Angle from the moon to the near apsis [deg]"); pi.setLabel("left", "Δa [km]")
            p.plot(np.degrees(kf["omega"]), kf["da"], pen=pen((90, 210, 255), 2.0))
            rows.append(["1", f"a = {a:.4f} a_moon, e = {kf['e']:.4f}", f"{self.p_start.value():.2f}",
                         f"{a * (1 - kf['e']) * moon.sma / R:.2f}", f"{a * (1 + kf['e']) * moon.sma / R:.2f}", "0.0",
                         "—", "—", "—"])
            ok = np.isfinite(kf["e"])
            note = ("Not a valid orbit: no planar orbit has this period at this Jacobi constant." if not ok else
                    f"Largest change of semi-major axis per flyby: ±{kf['da_max']:.0f} km, at "
                    f"{np.degrees(kf['omega_max']):.0f}° and {np.degrees(kf['omega_min']):.0f}°. The near apsis is "
                    f"{kf['apsis_hill']:.1f} Hill radii from the moon's orbit; the first-order formula is good to "
                    "about 1 % above 3.5 Hill radii and degrades closer in.")
            kp = [("Max Δa per flyby", f"{kf['da_max']:.0f} km" if ok else "—"), ("Eccentricity", f"{kf['e']:.4f}"),
                  ("Apsis distance", f"{kf['apsis_hill']:.1f} Hill radii"), ("Jacobi constant", f"{C:.5f}")]
        elif method == "Ballistic capture (3-body)":
            m = tours3b.capture_map(moon, C, alt_min=alt, n_r=36, n_theta=90)
            x, y = m["r"] * np.cos(m["theta"]), m["r"] * np.sin(m["theta"])
            pi.setTitle(f"Periapses about {moon.name.title()} at C = {C:.5f} (planet to the left)")
            pi.setLabel("bottom", "x from the moon [km]"); pi.setLabel("left", "y [km]")
            p.setAspectLocked(True)
            fo, cap = m["from_outside"] & ~m["captured"], m["captured"]
            p.plot(x[~m["from_outside"]], y[~m["from_outside"]], pen=None, symbol="o", symbolSize=3,
                   symbolBrush=(90, 95, 110), symbolPen=None, name="never left")
            p.plot(x[fo], y[fo], pen=None, symbol="o", symbolSize=3, symbolBrush=(90, 170, 255), symbolPen=None)
            p.plot(x[cap], y[cap], pen=None, symbol="o", symbolSize=6, symbolBrush=(255, 200, 90), symbolPen=None)
            ins = tours3b.capture_insertion_dv(moon, C, alt)
            for i in np.nonzero(cap)[0][:200]:
                rows.append([str(len(rows) + 1), "L2 side" if m["side"][i] > 0 else "L1 side",
                             f"{2 * np.pi * np.sqrt(m['a_in'][i] ** 3 / sysm.gm) / DAY:.3f}",
                             f"{m['a_in'][i] * (1 - m['e_in'][i]) / R:.2f}", f"{m['a_in'][i] * (1 + m['e_in'][i]) / R:.2f}",
                             "0.0", "—", f"{m['r'][i] - moon.radius:.0f}", "—"])
            note = (f"Yellow: periapses reached from outside that then stay for at least 3 more revolutions "
                    f"({100 * m['fraction_captured']:.1f} % of the grid). Blue: came from outside and left again. "
                    f"Grey: never left the moon. L1 energy C = {lv['C_L1']:.5f}, L2 energy C = {lv['C_L2']:.5f}; "
                    f"above the L1 value nothing can enter. Insertion to a circular orbit at {alt:.0f} km from this "
                    f"energy: {ins['dv'] * 1e3:.0f} m/s (from a parabola: {ins['dv_parabola'] * 1e3:.0f} m/s). "
                    "Each row is one capture: the planet-centred orbit it arrives on and its periapsis altitude.")
            kp = [("Captured", f"{100 * m['fraction_captured']:.1f} %"), ("From outside", f"{100 * m['fraction_from_outside']:.0f} %"),
                  ("Insertion Δv", f"{ins['dv'] * 1e3:.0f} m/s"), ("C(L2)", f"{lv['C_L2']:.5f}")]
        else:
            other = sysm[self.moon2.currentText()]
            # same fraction of the way from 3 to the L1 energy at both moons
            frac = (C - 3.0) / (lv["C_L1"] - 3.0)
            C_to = 3.0 + frac * (tours3b.jacobi_levels(other)["C_L1"] - 3.0)
            t = tours3b.tube_transfer(sysm, moon.name, other.name, C_from=C, C_to=C_to)
            inward = other.sma < moon.sma
            tubes = [tours3b.tube_paths(moon, "L1" if inward else "L2", C=C, stable=False,
                                        branch=t["tube_from"]["branch"], apses=3),
                     tours3b.tube_paths(other, "L2" if inward else "L1", C=C_to, stable=True,
                                        branch=t["tube_to"]["branch"], apses=3)]
            p.setAspectLocked(True)
            p.addLegend(offset=(-10, 10))
            aligned = self.tb_aligned.isChecked()
            patched = t.get("patched")
            pi.setTitle(
                f"Patched-Δv Manifold Transfer: {moon.name.title()} → {other.name.title()} "
                f"({'aligned planet-centred inertial' if aligned else 'individual moon rotating frames'}, "
                f"Δv = {t['dv'] * 1e3:.0f} m/s)"
            )
            pi.setLabel("bottom", "x [planet radii]"); pi.setLabel("left", "y [planet radii]")
            th = np.linspace(0, 2 * np.pi, 361)
            for mm in (moon, other):
                p.plot(mm.sma / R * np.cos(th), mm.sma / R * np.sin(th), pen=pen((150, 155, 170), 1.0, "dash"))
            tube_cols = ((255, 110, 105), (90, 205, 255))
            names_ = (f"Wᵘ unstable tube ({moon.name.title()})", f"Wˢ stable tube ({other.name.title()})")
            phi_rot = patched["delta_phi"] if (aligned and patched is not None) else 0.0
            cp, sp = float(np.cos(phi_rot)), float(np.sin(phi_rot))
            for idx_t, (tb, c, nm_) in enumerate(zip(tubes, tube_cols, names_)):
                xy = (tb["inertial"] if aligned else tb["rotating"]) / R
                orb = tb["orbit"] / R
                if aligned and idx_t == 1 and patched is not None:
                    xy = np.stack([cp * xy[:, :, 0] - sp * xy[:, :, 1], sp * xy[:, :, 0] + cp * xy[:, :, 1]], axis=2)
                    orb = np.column_stack([cp * orb[:, 0] - sp * orb[:, 1], sp * orb[:, 0] + cp * orb[:, 1]])
                x = np.concatenate([np.r_[row[:, 0], np.nan] for row in xy])
                y = np.concatenate([np.r_[row[:, 1], np.nan] for row in xy])
                tube_alpha_col = (c[0], c[1], c[2], 125 if aligned else 220)
                p.plot(x, y, pen=pg.mkPen(tube_alpha_col, width=0.9), connect="finite", name=nm_)
                p.plot(orb[:, 0], orb[:, 1], pen=pen((255, 255, 255), 2.0))
            # Draw the continuous patched-Δv transfer trajectory + burn markers clearly on top!
            if patched is not None:
                fxy = patched["from_xy"] / R
                txy = patched["to_xy"] / R
                bxy = patched["bridge_xy"] / R
                p.plot(fxy[:, 0], fxy[:, 1], pen=pen((255, 218, 70), 3.0),
                       name=f"Patched-Δv transfer ({t['dv'] * 1e3:.0f} m/s, {t['link']})")
                if len(bxy) > 1:
                    p.plot(bxy[:, 0], bxy[:, 1], pen=pen((255, 145, 55), 3.0, "dash"),
                           name=f"Hohmann bridge ({t['tof_bridge'] / DAY:.1f} d)")
                p.plot(txy[:, 0], txy[:, 1], pen=pen((255, 218, 70), 3.0))
                b1 = patched["burn1_xy"] / R
                p.plot([b1[0]], [b1[1]], pen=None, symbol="star", symbolSize=15,
                       symbolBrush=(255, 235, 100), symbolPen=(35, 25, 10),
                       name=f"Manoeuvre Δv₁ ({patched['dv1_kms'] * 1e3:.0f} m/s)")
                txt1 = pg.TextItem(f"Δv₁ = {patched['dv1_kms'] * 1e3:.0f} m/s", color=pg.getConfigOption("foreground"), anchor=(0.0, 1.1))
                txt1.setPos(float(b1[0]), float(b1[1]))
                p.addItem(txt1)
                if patched["burn2_xy"] is not None:
                    b2 = patched["burn2_xy"] / R
                    p.plot([b2[0]], [b2[1]], pen=None, symbol="star", symbolSize=15,
                           symbolBrush=(255, 155, 70), symbolPen=(35, 20, 10),
                           name=f"Manoeuvre Δv₂ ({patched['dv2_kms'] * 1e3:.0f} m/s)")
                    txt2 = pg.TextItem(f"Δv₂ = {patched['dv2_kms'] * 1e3:.0f} m/s", color=pg.getConfigOption("foreground"), anchor=(0.0, 1.1))
                    txt2.setPos(float(b2[0]), float(b2[1]))
                    p.addItem(txt2)
            m1_xy = (patched["moon1_xy"] / R) if (aligned and patched is not None) else np.array([moon.sma / R, 0.0])
            m2_xy = (patched["moon2_xy"] / R) if (aligned and patched is not None) else np.array([other.sma / R, 0.0])
            p.plot([m1_xy[0]], [m1_xy[1]], pen=None, symbol="o", symbolSize=11, symbolBrush=tube_cols[0], symbolPen=(255, 255, 255))
            p.plot([m2_xy[0]], [m2_xy[1]], pen=None, symbol="o", symbolSize=11, symbolBrush=tube_cols[1], symbolPen=(255, 255, 255))
            p.plot([0.0], [0.0], pen=None, symbol="o", symbolSize=14, symbolBrush=(230, 200, 150), symbolPen=None)
            self._draw3d(sysm, [], tubes=list(zip(tubes, tube_cols, names_)), patched=patched)
            for key in ("orbit_from", "orbit_to"):
                o = t[key]
                rows.append([str(len(rows) + 1), "leaves " + moon.name.title() if key == "orbit_from" else
                             "arrives " + self.moon2.currentText(), f"{o['period'] / DAY:.3f}", f"{o['rp'] / R:.2f}",
                             f"{o['ra'] / R:.2f}", "0.0", "—", "—", "—"])
            note = (f"Leave on the unstable manifold of a Lyapunov orbit of {moon.name.title()} and arrive on the "
                    f"stable manifold of one of {self.moon2.currentText()}. Minimum-Δv connection between the two tubes: "
                    f"<b>{t['dv'] * 1e3:.0f} m/s</b> ({t['link']}; {t['dv_first'] * 1e3:.0f} + {t['dv_second'] * 1e3:.0f} m/s, "
                    f"{t['tof_bridge'] / DAY:.1f} d between the manoeuvres). For reference, the Hohmann transfer between the two "
                    f"orbits meets the moons with excess speeds that sum to {t['hohmann_vinf_sum'] * 1e3:.0f} m/s. "
                    "The plot shows each tube in the rotating frame of its own moon (moons fixed on the +x axis, "
                    "Lyapunov orbits in white): the red tube leaves the first moon, the blue one ends at the second. "
                    "Where the two bands overlap in radius, a manoeuvre moves the spacecraft from one to the other. "
                    "The rows give the two ellipses of the cheapest link. The 3D tab shows the same trajectories in "
                    "the inertial frame. A lower Jacobi constant gives larger Lyapunov orbits, wider tubes and a "
                    "cheaper link; the second moon uses the same fraction of its L1 energy. Planar, circular moons; "
                    "the phase of the moons is not solved, so the relative rotation of the two tubes is free.")
            kp = [("Link Δv", f"{t['dv'] * 1e3:.0f} m/s"), ("Hohmann v∞ sum", f"{t['hohmann_vinf_sum'] * 1e3:.0f} m/s"),
                  ("C from", f"{t['jacobi_from']:.5f}"), ("C to", f"{t['jacobi_to']:.5f}")]
        if method == "Distant flyby kick (3-body)":
            p.setAspectLocked(False)
        self.table.fill(rows)
        self.kpis.set_metrics(kp)
        self.out_txt.setHtml(f"<b>{method}</b> at {moon.name.title()}.<br>{note}")
        self.tabs.setCurrentWidget(p)
        self.result = dict(method=method, inputs=self.inputs(), rows=rows, total_time=float("nan"))

    def _draw(self, sysm, moon, V, path, connect):
        R = sysm.radius
        self.graph.clear(); self.tp_graph.clear()
        self.graph.addLegend(offset=(-10, 10)); self.tp_graph.addLegend(offset=(-10, 10))
        names = sysm.names()
        levels = sorted({round(V * f, 3) for f in (0.5, 0.75, 1.0, 1.25)})
        tg = tours.tisserand_graph(sysm, levels)
        tp = tours.tisserand_poincare_graph(sysm, n=600)
        for i, name in enumerate(names):
            c = MOON_COLORS[i % len(MOON_COLORS)]
            for k, cur in enumerate(tg[name]):
                ok = np.isfinite(cur["ra"]) & (cur["rp"] > R) & (cur["ra"] < 400.0 * R)
                own = name == moon.name and abs(cur["vinf"] - V) < 1e-6
                self.graph.plot(cur["ra"][ok] / R, cur["rp"][ok] / R, pen=pen(c, 2.6 if own else 1.2),
                                name=name.title() if k == 0 else None)
            for k, cur in enumerate(tp[name]["curves"]):
                ok = np.isfinite(cur["ra"]) & (cur["rp"] > R)           # the gap between the two branches stays a gap
                self.tp_graph.plot(np.where(ok, cur["ra"], np.nan) / R, np.where(ok, cur["rp"], np.nan) / R, connect="finite",
                                   pen=pen(c, 2.0 if cur["T"] > 3.0 else 0.8, None if cur["T"] > 3.0 else "dash"),
                                   name=name.title() if k == 0 else None)
        pts = np.array([p for p in path if np.all(np.isfinite(p))], float).reshape(-1, 2)
        if len(pts):
            self.graph.plot(pts[:, 0] / R, pts[:, 1] / R, pen=pen((255, 255, 255), 1.6) if connect else None,
                            symbol="o", symbolSize=8, symbolBrush=(255, 255, 255), name="Tour")
