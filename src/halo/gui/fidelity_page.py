"""The same trajectory in models of increasing detail (halo.fidelity)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import constants as C
from .. import fidelity as F
from .common import Page, _button, _date_edit, _group, _ispin, _spin, system_label
from .theme import KpiStrip
from .views import Scene3D, Table, pen, plot2d

FIDELITY_SYSTEMS = [
    "earth-moon", "sun-mars", "sun-earth", "jupiter-europa",
    "saturn-titan", "sun-jupiter", "sun-venus", "pluto-charon",
]

SWEEP_MODES = [
    ("True anomaly at the start (ER3BP)", "nu0"),
    ("Eccentricity (ER3BP)", "e"),
    ("Sun angle at the start (BCR4BP)", "theta_s0"),
    ("Fraction of the Sun's mass (BCR4BP)", "eps"),
]


class ModelFidelityPage(Page):
    title = "Model fidelity"
    summary = ("The same orbit in models of increasing detail, from two bodies to the DE440 ephemeris: how far apart the "
               "trajectories get, and when.")
    MORE_INPUTS = ("Comparison", "Model parameters", "Sweep of one parameter")

    def __init__(self, win):
        super().__init__(win, controls_width=(410, 500))
        self._last: dict | None = None
        self._seed_x0: np.ndarray | None = None
        self._kepler_center: str = "secondary"

        # ---- the orbit
        self.arch_cb = QtWidgets.QComboBox()
        for name in F.MISSION_ARCHETYPES:
            self.arch_cb.addItem(name)
        self.arch_cb.currentTextChanged.connect(self._on_arch_changed)
        self.arch_hint = QtWidgets.QLabel("")
        self.arch_hint.setObjectName("hint")
        self.arch_hint.setWordWrap(True)
        self.epoch_ed = _date_edit("2028-10-01")
        self.dur_sp = _spin(19.7, 0.2, 1500.0, 1.0, 2, "d")
        self.form.addWidget(_group("Orbit", [
            ("Start from", self.arch_cb), self.arch_hint, ("Epoch", self.epoch_ed), ("Duration", self.dur_sp)]))

        # ---- the models
        mod_w = QtWidgets.QWidget()
        mg = QtWidgets.QGridLayout(mod_w)
        mg.setContentsMargins(0, 0, 0, 0)
        mg.setSpacing(4)
        self.model_checks: dict[str, QtWidgets.QCheckBox] = {}
        for i, key in enumerate(F.MODEL_ORDER):
            meta = F.MODEL_META[key]
            cb = QtWidgets.QCheckBox(meta["short"])
            cb.setToolTip(meta["desc"])
            cb.setChecked(key in ("cr3bp", "er3bp", "bcr4bp", "de440"))
            mg.addWidget(cb, i // 2, i % 2)
            self.model_checks[key] = cb
        self.btn_run = _button("Compare the models", primary=True)
        self.btn_run.clicked.connect(self.compute)
        self.form.addWidget(_group("Models", [mod_w, self.btn_run]))

        # ---- folded under More options
        self.mode_cb = QtWidgets.QComboBox()
        self.mode_cb.addItem("Same initial state in every model", "open_loop")
        self.mode_cb.addItem("Corrected in each model", "transition")
        self.mode_cb.setToolTip("The second choice corrects the orbit in each model by multiple shooting, with small manoeuvres "
                                "at the patch points if they are needed")
        self.ref_cb = QtWidgets.QComboBox()
        self.ref_cb.addItem("CR3BP", "cr3bp")
        self.ref_cb.addItem("DE440", "de440")
        self.system_cb = QtWidgets.QComboBox()
        for key in FIDELITY_SYSTEMS:
            self.system_cb.addItem(system_label(key), key)
        self.system_cb.currentIndexChanged.connect(self._on_system_changed)
        self.state_ed = QtWidgets.QLineEdit("")
        self.state_ed.setToolTip("x, y, z, vx, vy, vz in the rotating frame, in the length and time units of the CR3BP")
        self.form.addWidget(_group("Comparison", [("Fly", self.mode_cb), ("Distances from", self.ref_cb),
                                                  ("System", self.system_cb), ("Initial state", self.state_ed)]))
        self.sync_chk = QtWidgets.QCheckBox("Angles from DE440 at the epoch")
        self.sync_chk.setChecked(True)
        self.sync_chk.toggled.connect(self._sync_toggled)
        self.ecc_sp = _spin(0.05490, 0.0, 0.5, 0.005, 5)
        self.nu0_sp = _spin(0.0, 0.0, 360.0, 15.0, 1, "deg")
        self.ths0_sp = _spin(0.0, 0.0, 360.0, 15.0, 1, "deg")
        self.eps_sp = _spin(1.0, 0.0, 1.5, 0.1, 2)
        self.eps_sp.setToolTip("1: the real mass of the fourth body; 0: no fourth body")
        self.srp_sp = _spin(0.020, 0.0, 2.0, 0.005, 3, "m²/kg")
        self.form.addWidget(_group("Model parameters", [
            self.sync_chk, ("Eccentricity (ER3BP)", self.ecc_sp), ("True anomaly at the start (ER3BP)", self.nu0_sp),
            ("Sun angle at the start (BCR4BP)", self.ths0_sp), ("Fraction of the Sun's mass (BCR4BP)", self.eps_sp),
            ("Area over mass, sunlight pressure", self.srp_sp)]))
        self.sweep_cb = QtWidgets.QComboBox()
        for lbl, key in SWEEP_MODES:
            self.sweep_cb.addItem(lbl, key)
        self.sweep_n = _ispin(19, 7, 49, 2)
        self.btn_sweep = _button("Compute the sweep")
        self.btn_sweep.clicked.connect(self.run_sweep)
        self.form.addWidget(_group("Sweep of one parameter", [("Parameter", self.sweep_cb), ("Points", self.sweep_n),
                                                              self.btn_sweep]))
        self.summary_box = QtWidgets.QTextBrowser()
        self.summary_box.setMinimumHeight(170)
        self.form.addWidget(self.summary_box, 1)
        self.finish()

        # ---- Right pane: Header + Guide + KPI Strip + 4 Tabs + Scorecard Table
        top = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(2)
        self.kpis = KpiStrip()
        self.kpis.set_metrics([(f"{k}, at most", "—") for k in ("ER3BP", "BCR4BP", "DE440")])
        tv.addWidget(self.kpis)
        self.right.insertWidget(0, top)

        # Tab 1: 2D Synodic Overlay
        self.plot2d_view = plot2d(
            "Rotating frame",
            "x [km]", "y [km]", equal=True,
        )
        self.plot2d_view.addLegend(offset=(-12, 12))
        self.tabs.addTab(self.plot2d_view, "Top view")

        # Tab 2: 3D OpenGL Scene
        self.scene3d = Scene3D()
        self.tabs.addTab(self.scene3d, "3D")

        # Tab 3: Divergence & Energy History
        div_w = QtWidgets.QWidget()
        dv = QtWidgets.QVBoxLayout(div_w)
        dv.setContentsMargins(4, 4, 4, 4)
        self.dr_plot = plot2d("Distance from the reference trajectory", "time [days]", "distance [km]")
        self.dr_plot.addLegend(offset=(-12, 12))
        self.dv_plot = plot2d("Difference in velocity", "time [days]", "Δv [m/s]")
        self.dc_plot = plot2d("Change of the Jacobi constant (constant only in the CR3BP)", "time [days]", "ΔC")
        dv.addWidget(self.dr_plot, 5)
        dv.addWidget(self.dv_plot, 4)
        dv.addWidget(self.dc_plot, 4)
        self.tabs.addTab(div_w, "Distance over time")

        # Tab 4: Phase & Homotopy Sweep
        sw_w = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(sw_w)
        sv.setContentsMargins(4, 4, 4, 4)
        self.sw_drift = plot2d("Distance from the CR3BP trajectory", "parameter", "distance [km]")
        self.sw_drift.addLegend(offset=(-12, 12))
        self.sw_alt = plot2d("Lowest altitude over the smaller body", "parameter", "altitude [km]")
        sv.addWidget(self.sw_drift, 1)
        sv.addWidget(self.sw_alt, 1)
        self.tabs.addTab(sw_w, "Sweep")

        self.table = Table(["Model", "Furthest apart [km]", "Apart at the end [km]", "1,000 km apart after [d]",
                            "Velocity difference, largest [m/s]", "Change of C, largest", "Lowest altitude, smaller body [km]",
                            "Corrections Δv [m/s]"])
        self.add_bottom("Distances from the reference trajectory", self.table, 185)

        self._sync_toggled(self.sync_chk.isChecked())
        self._on_arch_changed(self.arch_cb.currentText())

    # ---- form sync
    def _sync_toggled(self, on: bool):
        self.nu0_sp.setEnabled(not on)
        self.ths0_sp.setEnabled(not on)

    def _on_system_changed(self, *_):
        key = self.system_cb.currentData()
        if not key:
            return
        self.ecc_sp.blockSignals(True)
        self.ecc_sp.setValue(C.SYSTEM_ECCENTRICITY.get(key, 0.01))
        self.ecc_sp.blockSignals(False)
        has_eph = key in ("earth-moon", "sun-mars", "sun-earth", "sun-jupiter", "sun-venus")
        for k in ("de440", "de440_hifi"):
            self.model_checks[k].setEnabled(has_eph)
            if not has_eph:
                self.model_checks[k].setChecked(False)

    def _on_arch_changed(self, name: str):
        arch = F.MISSION_ARCHETYPES.get(name)
        if arch is None:
            return
        self._kepler_center = arch.kepler_center
        self.arch_hint.setText(arch.description)
        idx = self.system_cb.findData(arch.system)
        if idx >= 0:
            self.system_cb.setCurrentIndex(idx)
        self.dur_sp.setValue(arch.duration_days)
        self.epoch_ed.setDate(QtCore.QDate.fromString(arch.epoch_utc[:10], "yyyy-MM-dd"))
        for k, cb in self.model_checks.items():
            cb.setChecked(k in arch.default_models and cb.isEnabled())
        try:
            seed = F.get_archetype_seed(name)
            self._seed_x0 = seed["x0_syn"]
            self.state_ed.setText(", ".join(f"{v:.7f}" for v in self._seed_x0))
        except Exception as exc:  # noqa: BLE001
            self.arch_hint.setText(f"{arch.description} (seed error: {exc})")

    def _parse_state(self) -> np.ndarray:
        txt = self.state_ed.text().strip()
        if txt:
            vals = [float(v) for v in txt.replace(";", ",").split(",")]
            if len(vals) == 6:
                return np.array(vals, float)
        if self._seed_x0 is not None:
            return self._seed_x0.copy()
        return F.get_archetype_seed(self.arch_cb.currentText())["x0_syn"]

    def _selected_models(self) -> tuple[str, ...]:
        return tuple(k for k in F.MODEL_ORDER if self.model_checks[k].isChecked() and self.model_checks[k].isEnabled())

    def compute(self):
        mods = self._selected_models()
        if not mods:
            self.win.log("Model fidelity: tick at least one model")
            return
        x0 = self._parse_state()
        epoch_utc = self.epoch_ed.date().toString("yyyy-MM-dd") + "T00:00:00"
        self.summary_box.setHtml("<p>Computing…</p>")
        self.run(
            "fidelity_compare_job",
            self._done,
            system=self.system_cb.currentData(),
            x0_syn=x0.tolist(),
            duration_days=self.dur_sp.value(),
            models=mods,
            epoch_utc=epoch_utc,
            mode=self.mode_cb.currentData(),
            sync_epoch=self.sync_chk.isChecked(),
            e=self.ecc_sp.value(),
            nu0_deg=self.nu0_sp.value(),
            theta_s0_deg=self.ths0_sp.value(),
            eps_bcr4bp=self.eps_sp.value(),
            srp_am=self.srp_sp.value(),
            kepler_center=self._kepler_center,
            reference=self.ref_cb.currentData(),
        )

    def _done(self, r: dict):
        self._last = r
        m = r["model"]
        t_days = r["t_days"]
        res = r["results"]
        ref_key = r["reference"]
        ang = r["angles"]
        p1_name, p2_name = (p.title() for p in m.primaries)

        # Sync displayed angles if epoch-synced
        if self.sync_chk.isChecked():
            self.nu0_sp.blockSignals(True); self.nu0_sp.setValue(ang["nu0_deg"]); self.nu0_sp.blockSignals(False)
            self.ths0_sp.blockSignals(True); self.ths0_sp.setValue(ang["theta_s0_deg"]); self.ths0_sp.blockSignals(False)

        # ---- 2D Rotating Overlay (km from secondary if near secondary, else barycenter)
        p2 = self.plot2d_view
        p2.clear()
        p2.addLegend(offset=(-12, 12))
        cr = res.get("cr3bp")
        origin_lu = np.array([1.0 - m.mu, 0.0, 0.0]) if (cr and cr["ok"] and np.mean(np.abs(cr["syn_lu"][:, 0] - (1 - m.mu))) < 0.45) else np.zeros(3)
        centered_on_p2 = origin_lu[0] > 0.5
        p2.getPlotItem().setTitle(
            f"{p1_name}–{p2_name}, rotating frame centred on {'the ' + p2_name if centered_on_p2 else 'the barycentre'}"
        )
        # Draw bodies in view
        b1_km = (np.array([-m.mu, 0.0]) - origin_lu[:2]) * m.lstar
        b2_km = (np.array([1.0 - m.mu, 0.0]) - origin_lu[:2]) * m.lstar
        p2.plot([b2_km[0]], [b2_km[1]], pen=None, symbol="o", symbolSize=12,
                symbolBrush=(210, 215, 225), symbolPen=(255, 255, 255), name=p2_name)
        if not centered_on_p2:
            p2.plot([b1_km[0]], [b1_km[1]], pen=None, symbol="o", symbolSize=16,
                    symbolBrush=(90, 155, 240), symbolPen=(255, 255, 255), name=p1_name)

        # Divergence plots
        self.dr_plot.clear(); self.dr_plot.addLegend(offset=(-12, 12))
        self.dv_plot.clear()                                       # the colours are those of the first plot
        self.dc_plot.clear()

        # 3D OpenGL view
        ok_curves = [q["syn_km"][:, :3] - origin_lu * m.lstar for q in res.values() if q.get("ok")]
        all_pts = np.vstack(ok_curves) if ok_curves else np.zeros((2, 3))
        span = max(float(np.max(np.ptp(all_pts, axis=0))), 2000.0)
        scale3 = span * 0.5
        self.scene3d.begin(extent=1.25, grid=True)
        legend3 = []
        r2_vis = max(C.RADIUS.get(m.primaries[1], 1737.4) / scale3, 0.045)
        self.scene3d.body(m.primaries[1], (b2_km[0] / scale3, b2_km[1] / scale3, 0.0), r2_vis, (205, 210, 218))
        if not centered_on_p2:
            r1_vis = max(C.RADIUS.get(m.primaries[0], 6378.0) / scale3, 0.07)
            self.scene3d.body(m.primaries[0], (b1_km[0] / scale3, b1_km[1] / scale3, 0.0), r1_vis, (82, 148, 232))

        rows, n_ok = [], 0
        for key, q in res.items():
            if not q.get("ok"):
                rows.append([q["label"], f"not computed: {q['error'][:60]}"] + [""] * 6)
                continue
            n_ok += 1
            col = q["color"]
            w2 = 2.6 if key == ref_key else 1.8
            xy = q["syn_km"][:, :2] - origin_lu[:2] * m.lstar
            p2.plot(xy[:, 0], xy[:, 1], pen=pen(col, w2), name=q["short"])
            # Mark start/end
            p2.plot([xy[-1, 0]], [xy[-1, 1]], pen=None, symbol="s", symbolSize=6, symbolBrush=col)

            pts3 = (q["syn_km"][:, :3] - origin_lu * m.lstar) / scale3
            self.scene3d.line(pts3, color=col, width=3.0 if key == ref_key else 2.0, alpha=0.95)
            legend3.append((col, f"{q['short']} ({q['max_dr_km']:,.0f} km apart at most)"))

            if key != ref_key:
                self.dr_plot.plot(t_days, q["dr_km"], pen=pen(col, 2.0), name=q["short"])
                self.dv_plot.plot(t_days, q["dv_ms"], pen=pen(col, 1.8))
            self.dc_plot.plot(t_days, q["dC"], pen=pen(col, 1.8))

            far = np.flatnonzero(q["dr_km"] > 1000.0)
            is_ref = key == ref_key
            rows.append([
                q["label"],
                "reference" if is_ref else f"{q['max_dr_km']:,.0f}",
                "" if is_ref else f"{q['end_dr_km']:,.0f}",
                "" if is_ref else (f"{t_days[far[0]]:.2f}" if len(far) else "never"),
                "" if is_ref else f"{q['max_dv_ms']:,.1f}",
                f"{q['max_dC']:.1e}",
                f"{q['min_alt2_km']:,.0f}",
                f"{q['transition_dv_ms']:.2f}" if r["mode"] == "transition" else "none",
            ])

        # Starting state star
        if cr and cr["ok"]:
            s0 = (cr["syn_km"][0, :2] - origin_lu[:2] * m.lstar)
            p2.plot([s0[0]], [s0[1]], pen=None, symbol="star", symbolSize=13,
                    symbolBrush=(255, 225, 90), symbolPen=(30, 30, 30), name="Initial state")
        self.scene3d.set_legend(legend3)
        self.table.fill(rows)

        # KPI strip
        def _fmt(k):
            q = res.get(k)
            return f"{q['max_dr_km']:,.0f} km" if (q and q.get("ok")) else "—"
        self.kpis.set_metrics([(f"{F.MODEL_META[k]['short']}, at most", _fmt(k)) for k in ("er3bp", "bcr4bp", "de440") if k != ref_key])

        er_dr = res["er3bp"]["max_dr_km"] if ("er3bp" in res and res["er3bp"].get("ok")) else None
        bc_dr = res["bcr4bp"]["max_dr_km"] if ("bcr4bp" in res and res["bcr4bp"].get("ok")) else None
        driver, body4 = "", ang["fourth_body"].title()
        if er_dr is not None and bc_dr is not None and ref_key == "cr3bp":
            if er_dr > 1.5 * bc_dr:
                driver = f"The eccentricity of the {p2_name}'s orbit matters more here than the {body4}'s gravity."
            elif bc_dr > 1.5 * er_dr:
                driver = f"The {body4}'s gravity matters more here than the eccentricity of the {p2_name}'s orbit."
            else:
                driver = f"The eccentricity of the {p2_name}'s orbit and the {body4}'s gravity matter about equally here."
        self.summary_box.setHtml(
            f"<b>{p1_name}–{p2_name}</b>, {r['duration_days']:.1f} days from {r['epoch_utc'][:10]}.<br>"
            f"Eccentricity {ang['e_used']:.5f}, true anomaly at the start {ang['nu0_deg']:.1f}°, {body4} angle at the start "
            f"{ang['theta_s0_deg']:.1f}° ({'from DE440' if ang['from_spice'] else 'typed'}).<br>{driver}"
        )
        self.note(f"{n_ok} models compared")

    def run_sweep(self):
        x0 = self._parse_state()
        self.summary_box.setHtml("<p>Computing…</p>")
        self.run(
            "fidelity_sweep_job",
            self._sweep_done,
            system=self.system_cb.currentData(),
            x0_syn=x0.tolist(),
            duration_days=self.dur_sp.value(),
            sweep_kind=self.sweep_cb.currentData(),
            n_points=self.sweep_n.value(),
            e=self.ecc_sp.value(),
            nu0_deg=self.nu0_sp.value(),
            theta_s0_deg=self.ths0_sp.value(),
            eps_bcr4bp=self.eps_sp.value(),
        )

    def _sweep_done(self, r: dict):
        vals = r["values"]
        self.sw_drift.clear(); self.sw_drift.addLegend(offset=(-12, 12))
        self.sw_drift.getPlotItem().setTitle(r["title"])
        self.sw_drift.getPlotItem().setLabel("bottom", r["xlabel"])
        self.sw_drift.plot(vals, r["max_drift_km"], pen=pen((88, 208, 255), 2.4), symbol="o", symbolSize=6,
                           symbolBrush=(88, 208, 255), name="furthest apart")
        self.sw_drift.plot(vals, r["end_drift_km"], pen=pen((255, 198, 72), 1.8, "dash"), symbol="s", symbolSize=5,
                           symbolBrush=(255, 198, 72), name="at the end")
        if r["sweep_kind"] == "e":
            self.sw_drift.addItem(pg.InfiniteLine(r["nominal_e"], angle=90, pen=pen((120, 230, 145), 1.2, "dash")))

        self.sw_alt.clear()
        self.sw_alt.getPlotItem().setLabel("bottom", r["xlabel"])
        self.sw_alt.plot(vals, r["min_alt2_km"], pen=pen((110, 232, 150), 2.2), symbol="o", symbolSize=6,
                         symbolBrush=(110, 232, 150))

        best_i = int(np.nanargmin(r["max_drift_km"]))
        worst_i = int(np.nanargmax(r["max_drift_km"]))
        self.summary_box.setHtml(
            f"<b>{r['title']}</b><br>"
            f"Closest to the CR3BP: {r['max_drift_km'][best_i]:,.0f} km, at {vals[best_i]:.4g}.<br>"
            f"Furthest from it: {r['max_drift_km'][worst_i]:,.0f} km, at {vals[worst_i]:.4g}.<br>"
            f"Lowest altitude over the smaller body: {np.nanmin(r['min_alt2_km']):,.0f} km."
        )
        self.tabs.setCurrentIndex(3)
