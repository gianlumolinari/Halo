"""Manifolds & connections page: flagship linked Poincaré section, heteroclinic and
homoclinic connections of Lyapunov, halo, vertical and axial orbits in any CR3BP
system, patched connections between two systems that share a body, and the
one-click Koon–Lo–Marsden–Ross (2000) Sun–Jupiter C = 3.037 benchmark."""
from __future__ import annotations

import json

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import constants as K
from .. import manifold_links as ML
from ..models import CR3BP
from .common import SYSTEMS, Page, _button, _collapsible_group, _group, _ispin, _spin, system_label
from .tex import MathView
from .theme import FlowLayout, KpiStrip
from .views import Scene3D, Table, pen, plot2d

DAY = 86400.0
KINDS = ["Heteroclinic (A to B)", "Homoclinic (A to A)", "Between two systems"]
ORBITS = [f"{L} {fam}" for L in ("L1", "L2") for fam in ML.FAMILIES]
REGIONS = [
    ("Around the smaller body", "secondary"),
    ("Around the larger body", "primary"),
    ("Outside both bodies", "outside"),
]
USES = {
    0: ("system", "orbit", "size", "region", "orbit_b", "size_b", "scan", "n_arcs", "crossings"),
    1: ("system", "orbit", "size", "region", "scan", "n_arcs", "crossings"),
    2: ("system", "orbit", "size", "system_b", "orbit_b", "size_b", "n_arcs", "revs"),
}
RED, BLUE, GOLD, WHITE, CYAN = (255, 110, 100), (90, 190, 255), (255, 215, 90), (240, 240, 245), (90, 240, 210)


def _bundle(arcs, ix=0, iy=1, scale=1.0):
    """Many arcs as one curve with NaN breaks (drawn in one call)."""
    x = np.concatenate([np.r_[a[:, ix], np.nan] for a in arcs]) if arcs else np.array([])
    y = np.concatenate([np.r_[a[:, iy], np.nan] for a in arcs]) if arcs else np.array([])
    return x * scale, y * scale


class ConnectionsPage(Page):
    title = "Manifolds & connections"
    summary = ("Invariant manifolds of two periodic orbits followed to a Poincaré section. Where they meet, a spacecraft "
               "goes from one orbit to the other, with no manoeuvre or a small one.")

    def __init__(self, win):
        super().__init__(win, controls_width=(340, 420))
        self._stale = False
        self._pinned = None
        self._selected_id = None
        self._last_res, self._asked = None, None              # the result shown, and the search asked for (its job and arguments)
        self._show_klmr_ref = True
        self.result = None

        # Primary decisive inputs (always visible)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(KINDS)
        self.system = QtWidgets.QComboBox()
        self.system_b = QtWidgets.QComboBox()
        for cb in (self.system, self.system_b):
            for key in SYSTEMS:
                cb.addItem(system_label(key), key)
        self.system_b.setCurrentIndex(SYSTEMS.index("sun-earth"))
        self.orbit = QtWidgets.QComboBox()
        self.orbit.addItems(ORBITS)
        self.orbit_b = QtWidgets.QComboBox()
        self.orbit_b.addItems(ORBITS)
        self.orbit_b.setCurrentIndex(ORBITS.index("L2 Lyapunov"))
        self.size = _spin(15.0, 0.0, 100.0, 5.0, 0, "%")
        self.size.setToolTip("Position in orbit A's family: 0% smallest, 100% largest.")
        self.region = QtWidgets.QComboBox()
        for label, key in REGIONS:
            self.region.addItem(label, key)
        self.crossings = _ispin(2, 1, 3, 1)
        self.crossings.setToolTip("How many times each manifold may cross the section")

        # Secondary / Advanced inputs (collapsible)
        self.size_b = _spin(-5.0, -5.0, 100.0, 5.0, 0, "%")
        self.size_b.setSpecialValueText("as orbit A")
        self.size_b.setMinimumWidth(110)
        self.size_b.setToolTip(
            "Size of arrival orbit B. 'as orbit A' matches orbit A's Jacobi constant (two planar orbits can then be linked without a manoeuvre)."
        )
        self.scan = QtWidgets.QCheckBox("Scan for lowest Δv across energy")
        self.scan.setToolTip("Repeat the search across shared energies to locate the minimum-Δv connection.")
        self.n_arcs = _ispin(160, 40, 400, 20)
        self.n_arcs.setToolTip("Number of manifold trajectories sampled around each periodic orbit.")
        self.revs = _spin(1.6, 0.5, 6.0, 0.2, 1, "rev")
        self.revs.setToolTip("Tube propagation length (in orbital revolutions) for two-system patching.")

        # Action buttons
        self.b_run = _button("Find connections", primary=True)
        self.b_run.clicked.connect(self.compute)
        self.b_klmr = _button("Example: Koon et al. (2000)")
        self.b_klmr.setToolTip(
            "Sun–Jupiter, L1 to L2, C = 3.037 (Koon, Lo, Marsden and Ross, 2000, Fig. 22b), with the points read from "
            "the printed figure. The window Checks compares them."
        )
        self.b_klmr.clicked.connect(self.run_klmr_preset)

        brow = QtWidgets.QWidget()
        bl = FlowLayout(brow, hspacing=4, vspacing=4)
        bl.addWidget(self.b_run)
        bl.addWidget(self.b_klmr)

        self.form.addWidget(_group("Connection", [
            ("Type", self.kind),
            ("System", self.system),
            ("Orbit A", self.orbit),
            ("Orbit A size", self.size),
            ("Arrival orbit B", self.orbit_b),
            ("Region", self.region),
            ("Section crossings", self.crossings),
            brow,
        ]))
        self.adv_group = _collapsible_group("More options", [
            ("Arrival size", self.size_b),
            ("Energy scan", self.scan),
            ("Second system", self.system_b),
            ("Manifold arcs", self.n_arcs),
            ("Tube length", self.revs),
        ], expanded=False)
        self.form.addWidget(self.adv_group)

        self.info = MathView(margin=4)
        self.info.setMinimumHeight(140)
        self.form.addWidget(self.info, 1)
        self.finish()

        # Right side: Header + KPI strip + Context bar
        top = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(2)
        self.kpis = KpiStrip()
        self.kpis.set_metrics([
            ("Found", "—"),
            ("Shortest", "—"),
            ("Lowest Δv", "—"),
            ("Jacobi constant", "—"),
        ])
        tv.addWidget(self.kpis)
        top.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        self.right.insertWidget(0, top)
        self.right.setStretchFactor(0, 0)

        # Tab 1: Flagship side-by-side Linked Section (Config Space + Clickable Poincaré Section)
        linked_w = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(linked_w)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(4)
        self.linked_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.xy_plot = plot2d("Configuration space — rotating frame [LU]", "x [LU]", "y [LU]", equal=True)
        self.sec_plot = plot2d("Poincaré section (click a gold marker)", "y [LU]", "ẏ [LU/TU]")
        self.linked_split.addWidget(self.xy_plot)
        self.linked_split.addWidget(self.sec_plot)
        self.linked_split.setSizes([560, 520])
        lv.addWidget(self.linked_split, 1)

        # Selected solution action strip
        sel_bar = QtWidgets.QHBoxLayout()
        sel_bar.setContentsMargins(4, 2, 4, 2)
        sel_bar.setSpacing(6)
        self.lbl_sel = QtWidgets.QLabel("Select a connection in the table or click a gold intersection on the section.")
        self.lbl_sel.setObjectName("hint")
        self.b_pin = _button("Keep for comparison")
        self.b_pin.setToolTip("Pin the current selected connection to overlay against your next run.")
        self.b_pin.clicked.connect(self.toggle_pin)
        self.b_copy_state = _button("Copy the states")
        self.b_copy_state.setToolTip("Copy full double-precision patch states (Wᵘ and Wˢ) and residuals as JSON.")
        self.b_copy_state.clicked.connect(self.copy_exact_state)
        self.chk_klmr_pts = QtWidgets.QCheckBox("Points from the paper")
        self.chk_klmr_pts.setChecked(True)
        self.chk_klmr_pts.setVisible(False)
        self.chk_klmr_pts.toggled.connect(self._toggle_klmr_ref)
        sel_bar.addWidget(self.lbl_sel, 1)
        sel_bar.addWidget(self.chk_klmr_pts)
        sel_bar.addWidget(self.b_pin)
        sel_bar.addWidget(self.b_copy_state)
        lv.addLayout(sel_bar)

        # Tabs (at most 4 clean primary tabs!)
        self.scene = Scene3D()
        self.scan_plot = plot2d("Smallest manoeuvre against Jacobi constant", "Jacobi constant", "Δv [m/s]")
        self.patch_text = QtWidgets.QTextBrowser()
        self.patch_text.setStyleSheet("font-family: Menlo, Consolas, monospace; font-size: 12px;")
        self.patch_text.setHtml("<i>Run a search and select a connection to inspect its full 6-component patch state.</i>")

        self.tabs.addTab(linked_w, "Section")
        self.tabs.addTab(self.scene, "3D")
        self.tabs.addTab(self.scan_plot, "Energy scan")
        self.tabs.addTab(self.patch_text, "Where they meet")

        self.table = Table([
            "No.", "Type", "Crossings (unstable, stable)", "Time of flight [d]", "Δv [m/s]", "Position gap [km]", "Result",
        ])
        self.table.itemSelectionChanged.connect(self._row_selected)
        self.add_bottom("Connections found (click one to see it)", self.table, 155)

        # Connect inputs to stale-result guard + enable logic
        self.kind.currentIndexChanged.connect(self._kind_changed)
        for w, sig in (
            (self.kind, "currentIndexChanged"),
            (self.system, "currentIndexChanged"),
            (self.system_b, "currentIndexChanged"),
            (self.orbit, "currentIndexChanged"),
            (self.orbit_b, "currentIndexChanged"),
            (self.region, "currentIndexChanged"),
            (self.size, "valueChanged"),
            (self.size_b, "valueChanged"),
            (self.n_arcs, "valueChanged"),
            (self.crossings, "valueChanged"),
            (self.revs, "valueChanged"),
            (self.scan, "toggled"),
        ):
            getattr(w, sig).connect(self._mark_stale)
        self._kind_changed()

    # ------------------------------------------------------------ inputs & guards
    def _mark_stale(self, *_):
        if self._last_res is not None and not self._stale:
            self._stale = True
            self.note("Stale — inputs changed", "warn")

    def _kind_changed(self, *_):
        k = self.kind.currentIndex()
        used = USES[k]
        for name in ("system", "orbit", "size", "region", "system_b", "orbit_b", "size_b", "scan", "n_arcs",
                     "crossings", "revs"):
            getattr(self, name).setEnabled(name in used)
        if k == 2:
            self.adv_group.set_expanded(True)

    def problems(self):
        k = self.kind.currentIndex()
        L = self.orbit.currentText()[:2]
        if k in (0, 1):
            realm = self.region.currentData()
            points = {L} | ({self.orbit_b.currentText()[:2]} if k == 0 else set())
            if "L1" in points and realm == "outside":
                return ["The manifolds of an L1 orbit do not start towards the outside: choose an L2 orbit or another region."]
            if "L2" in points and realm == "primary":
                return ["The manifolds of an L2 orbit do not start towards the larger body: choose an L1 orbit or another region."]
            if k == 0 and self.orbit.currentText() == self.orbit_b.currentText():
                return ["Orbit A and the arrival orbit are the same: choose the homoclinic type."]
        if k == 2:
            a, b = CR3BP.system(self.system.currentData()), CR3BP.system(self.system_b.currentData())
            if self.system.currentData() == self.system_b.currentData():
                return ["Choose two different systems, or use the heteroclinic type for one system."]
            if ML.shared_body(a, b) is None:
                return [
                    f"{self.system.currentText()} and {self.system_b.currentText()} share no body, so their "
                    "manifolds cannot be patched about one."
                ]
        return []

    def unit_model(self):
        return None

    def _frac_b(self):
        return None if self.size_b.value() < 0 else self.size_b.value() / 100.0

    def _job(self):
        k = self.kind.currentIndex()
        frac = self.size.value() / 100.0
        if k == 2:
            return "connections_two_systems", dict(
                system_a=self.system.currentData(), system_b=self.system_b.currentData(),
                orbit_a=self.orbit.currentText(), orbit_b=self.orbit_b.currentText(), size=frac,
                size_b=self._frac_b(), n=max(24, self.n_arcs.value() // 3), revolutions=self.revs.value(),
            )
        return "connections_search", dict(
            system=self.system.currentData(), orbit_a=self.orbit.currentText(),
            orbit_b=None if k == 1 else self.orbit_b.currentText(), size=frac, size_b=self._frac_b(),
            realm=self.region.currentData(), scan=self.scan.isChecked(), n=self.n_arcs.value(),
            max_crossings=self.crossings.value(),
        )

    # ----------------------------------------------------------- compute & KLMR
    def compute(self):
        if self.problems():
            return
        name, kw = self._asked = self._job()
        self.note("Searching…", "info")
        self.run(name, self._found_two if name == "connections_two_systems" else self._found, **kw)

    def run_klmr_preset(self):
        """One-click guided Koon–Lo–Marsden–Ross (2000) Sun–Jupiter C = 3.037 benchmark."""
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex(0)
        self.kind.blockSignals(False)
        idx_sj = self.system.findData("sun-jupiter")
        if idx_sj >= 0:
            self.system.blockSignals(True)
            self.system.setCurrentIndex(idx_sj)
            self.system.blockSignals(False)
        self.orbit.blockSignals(True)
        self.orbit.setCurrentText("L1 Lyapunov")
        self.orbit.blockSignals(False)
        self.orbit_b.blockSignals(True)
        self.orbit_b.setCurrentText("L2 Lyapunov")
        self.orbit_b.blockSignals(False)
        self.region.blockSignals(True)
        self.region.setCurrentIndex(0)
        self.region.blockSignals(False)
        self._kind_changed()
        self.note("Running the published example…", "info")
        name, kw = self._asked = "connections_klmr_benchmark", dict(max_crossings=self.crossings.value(), n=max(160, self.n_arcs.value()))
        self.run(name, self._found, **kw)

    def _fail(self, exc):
        self.table.fill([])
        self._selected_id = None
        self.note("Not computed", "warn")
        self.info.set_math(f"<b>Could not compute:</b> {exc}")

    def _found(self, out):
        try:
            self._show_one_system(out)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def _found_two(self, out):
        try:
            self._show_two_systems(out)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def _candidate_status(self, c, res):
        if c.dv < ML.NATURAL_DV and not res.get("spatial") and not res.get("unequal"):
            return "no manoeuvre"
        if c.dv < ML.NATURAL_DV:
            return "no manoeuvre (corrected)"
        return "with a manoeuvre"

    def _update_kpis_one(self, sel_idx: int | None):
        lr = self._last_res
        if not lr or lr["kind"] == "two systems":
            return
        conns = lr["res"]["connections"]
        m = lr["model"]
        po_a = lr["po_a"]
        klmr = lr.get("klmr")
        dv_txt = lambda dv_kms: "0 m/s" if dv_kms < ML.NATURAL_DV else f"{dv_kms * 1e3:.1f} m/s"
        if conns:
            # C1: compute shortest TOF and lowest Δv independently!
            i_fast = int(np.argmin([c.tof for c in conns]))
            i_cheap = int(np.argmin([c.dv for c in conns]))
            tof_min_d = conns[i_fast].tof * m.tstar / DAY
            dv_min = conns[i_cheap].dv
            s_idx = 0 if sel_idx is None else int(np.clip(sel_idx, 0, len(conns) - 1))
            cs = conns[s_idx]
            sel_txt = f"C{s_idx + 1:02d} · {cs.tof * m.tstar / DAY:.1f} d · {dv_txt(cs.dv)}"
        else:
            tof_min_d = None
            dv_min = None
            sel_txt = "—"
        c_str = f"{po_a.jacobi:.6f}"
        if klmr:
            c_str = f"{klmr['C_halo']:.6f} ({klmr['C_klmr']:.3f} in the paper)"
        self.kpis.set_metrics([
            ("Found", str(len(conns))),
            ("Shortest", f"{tof_min_d:.1f} d (C{i_fast + 1:02d})" if conns else "—"),
            ("Lowest Δv", f"{dv_txt(dv_min)} (C{i_cheap + 1:02d})" if conns else "—"),
            ("Jacobi constant", c_str),
        ])

    def _show_one_system(self, out):
        res, po_a, scan = out["res"], out["po_a"], out["scan"]
        name_a, name_b = out["names"]
        homo = res["kind"] == "homoclinic"
        po_b = None if homo else out["po_b"]
        m = po_a.model
        sys_label = system_label(out["system"])
        region = dict((key, label) for label, key in REGIONS)[res["realm"]]
        klmr = out.get("klmr")
        self._stale = False
        self._draw_scan(scan)
        conns = res["connections"]
        ids = [f"C{i + 1:02d}" for i in range(len(conns))]
        self._last_res = dict(
            kind=res["kind"], model=m, res=res, po_a=po_a, po_b=po_b or po_a,
            names=(name_a, name_b), system=out["system"], sys_label=sys_label,
            klmr=klmr, ids=ids, job=self._asked,
        )
        self.chk_klmr_pts.setVisible(bool(klmr and klmr.get("digitized")))
        rows = []
        for i, c in enumerate(conns):
            pos_gap_km = float(np.linalg.norm(c.x_patch_a[:3] - c.x_patch_b[:3]) * m.lstar)
            rows.append([
                ids[i],
                res["kind"],
                f"({c.k_u}, {c.k_s})",
                f"{c.tof * m.tstar / DAY:.2f}",
                f"{c.dv * 1e3:.4f}",
                f"{pos_gap_km:.2e}",
                self._candidate_status(c, res),
            ])
        self.table.fill(rows)
        self._update_kpis_one(0 if conns else None)
        badge_txt = f"{len(conns)} {res['kind']}" if conns else "No connection"
        if klmr:
            badge_txt = f"example of Koon et al.: {len(conns)} connections"
        self.note(badge_txt, "ok" if conns else "warn")

        amp = lambda po: np.ptp(po.states(200).x[:, 0]) / 2 * m.lstar
        zamp = lambda po: np.abs(po.states(200).x[:, 2]).max() * m.lstar
        sec = res["section"]
        b = self._last_res["po_b"]
        klmr_html = ""
        if klmr:
            klmr_html = (
                f"<div style='margin-bottom:6px;'>"
                f"<b>Koon, Lo, Marsden and Ross (2000), Fig. 22(b).</b> $\\mu={klmr['mu']:.7g}$; the paper's $C="
                f"{klmr['C_klmr']:.4f}$ is larger than the one used here by $\\mu(1-\\mu)$: "
                f"<b>{klmr['C_halo']:.7f}</b>. Section $x=1-\\mu$.<br>"
                + (
                    "The first crossings do not intersect. Allow 2 section crossings to find the two connections of the figure."
                    if not conns else
                    "Cyan crosses: points read from the printed figure, $\\pm4\\times10^{-4}$ in $y$ and $\\pm8\\times10^{-3}$ in $\\dot y$."
                )
                + "</div>"
            )
        self.info.set_math(
            klmr_html
            + f"<b>{res['kind'].title()} connections</b> in {sys_label} ({region.lower()}).<br>"
            f"Orbit A: {name_a} (Ax={amp(po_a):,.0f} km, Az={zamp(po_a):,.0f} km, T={po_a.period * m.tstar / DAY:.2f} d)."
            + ("" if homo else f" Orbit B: {name_b} (Ax={amp(b):,.0f} km, Az={zamp(b):,.0f} km).")
            + f"<br>Jacobi constant {po_a.jacobi:.6f}"
            + (f" (A), {b.jacobi:.6f} (B)" if res["unequal"] else "")
            + ".<br>"
            + "Red: unstable Wᵘ of A (forward). Blue: stable Wˢ of "
            + ("A" if homo else "B")
            + f" (backward to section {sec['name']}). Gold: selected connection."
            + (f"<br><b>None found:</b> {res['message']}. Allow more section crossings, or change the size of the orbit." if not conns else "")
        )
        self._draw_one_system(0 if conns else None)
        self.result = dict(
            kind=res["kind"], n=len(conns),
            ids=ids,
            tof_days=[c.tof * m.tstar / DAY for c in conns],
            dv_ms=[c.dv * 1e3 for c in conns],
            jacobi=po_a.jacobi,
            jacobi_klmr=m.halo_to_klmr_jacobi(po_a.jacobi),
            spatial=res["spatial"], unequal=res["unequal"],
            selected_id=ids[0] if ids else None,
        )
        if conns:
            self.table.selectRow(0)

    def _draw_scan(self, scan):
        q = self.scan_plot
        q.clear()
        if scan is None:
            q.getPlotItem().setTitle("Tick “Scan for lowest Δv across energy” under More options")
            return
        q.getPlotItem().setTitle("Smallest manoeuvre at each energy")
        ok = np.isfinite(scan["dv"])
        q.plot(scan["jacobi"][ok], scan["dv"][ok] * 1e3, pen=pen(BLUE, 1.6), symbol="o", symbolSize=7,
               symbolBrush=BLUE, symbolPen=None)
        i = int(np.nanargmin(scan["dv"]))
        q.plot([scan["jacobi"][i]], [scan["dv"][i] * 1e3], pen=None, symbol="star", symbolSize=18, symbolBrush=GOLD,
               symbolPen=(40, 40, 40))

    def _toggle_klmr_ref(self, checked: bool):
        self._show_klmr_ref = bool(checked)
        self._row_selected()

    def _row_selected(self):
        lr = self._last_res
        if not lr or lr["kind"] == "two systems":
            return
        rows = self.table.selectionModel().selectedRows()
        idx = rows[0].row() if rows else 0
        conns = lr["res"]["connections"]
        if conns and 0 <= idx < len(conns):
            self._selected_id = lr["ids"][idx]
            if self.result is not None:
                self.result["selected_id"] = self._selected_id
            self._update_kpis_one(idx)
            self._draw_one_system(idx)

    def _on_section_clicked(self, _plot_item, pts):
        if not pts:
            return
        idx = pts[0].data()
        if isinstance(idx, int) and 0 <= idx < self.table.rowCount():
            self.table.selectRow(idx)

    def _update_patch_inspector(self, sel: int | None):
        lr = self._last_res
        if not lr or sel is None or not lr["res"]["connections"]:
            self.patch_text.setHtml("<i>No connection selected.</i>")
            self.lbl_sel.setText("No connection selected.")
            return
        m = lr["model"]
        res = lr["res"]
        c = res["connections"][sel]
        cid = lr["ids"][sel]
        xa = np.asarray(c.x_patch_a, float)
        xb = np.asarray(c.x_patch_b, float)
        dx = xb - xa
        dr_lu = float(np.linalg.norm(dx[:3]))
        dv_nd = float(np.linalg.norm(dx[3:6]))
        dr_km = dr_lu * m.lstar
        dv_ms = dv_nd * m.vstar * 1e3
        c_a = float(m.jacobi(xa))
        c_b = float(m.jacobi(xb))
        status = self._candidate_status(c, res)
        self.lbl_sel.setText(
            f"Selected {cid} ({status}) · crossings ({c.k_u}, {c.k_s}) · {c.tof * m.tstar / DAY:.2f} d · "
            f"Δv {c.dv * 1e3:.3f} m/s · |Δr| {dr_km:.2e} km"
        )
        klmr_cmp = ""
        klmr = lr.get("klmr")
        if klmr and klmr.get("digitized"):
            dig = klmr["digitized"]["digitised"]
            dpts = np.asarray(dig["points"], float)
            unc = dig["uncertainty"]
            dists = np.hypot((dpts[:, 0] - xa[1]) / unc["y"], (dpts[:, 1] - xa[4]) / unc["ydot"])
            j = int(np.argmin(dists))
            dy = xa[1] - dpts[j, 0]
            dyd = xa[4] - dpts[j, 1]
            klmr_cmp = (
                f"<br><b>Nearest point read from the printed figure:</b><br>"
                f"  paper (y, ẏ) = ({dpts[j, 0]:.5f} ± {unc['y']:.1e}, {dpts[j, 1]:.4f} ± {unc['ydot']:.1e})<br>"
                f"  here  (y, ẏ) = ({xa[1]:.6f}, {xa[4]:.6f})<br>"
                f"  difference   = ({dy:+.2e}, {dyd:+.2e})<br>"
            )
        rows_html = ""
        labels = ("x [LU]", "y [LU]", "z [LU]", "vx [LU/TU]", "vy [LU/TU]", "vz [LU/TU]")
        for k, nm in enumerate(labels):
            rows_html += (
                f"<tr><td>{nm}</td><td>{xa[k]:+.14e}</td><td>{xb[k]:+.14e}</td><td>{dx[k]:+.3e}</td></tr>"
            )
        self.patch_text.setHtml(
            f"<h3>{cid}, {status}: the two states at the section</h3>"
            f"<b>System:</b> {lr['sys_label']} (μ = {m.mu:.12g}, L* = {m.lstar:,.3f} km, T* = {m.tstar:,.3f} s)<br>"
            f"<b>Section:</b> {res['section']['name']} | <b>Crossings:</b> (k_u={c.k_u}, k_s={c.k_s}) | "
            f"<b>Phases:</b> τ_A = {c.tau_a:.6f}, τ_B = {c.tau_b:.6f}<br>"
            f"<b>TOF:</b> {c.tof * m.tstar / DAY:.6f} d (t_u = {c.t_a * m.tstar / DAY:.4f} d, t_s = {abs(c.t_b) * m.tstar / DAY:.4f} d)<br>"
            f"<b>Gaps:</b> |Δr| = {dr_lu:.3e} LU ({dr_km:.3e} km), |Δv| = {dv_nd:.3e} LU/TU ({dv_ms:.4f} m/s)<br>"
            f"<b>Jacobi constants:</b> {c_a:.10f} (unstable), {c_b:.10f} (stable)"
            f"{klmr_cmp}"
            f"<table border='1' cellspacing='0' cellpadding='4' style='margin-top:8px;border-collapse:collapse;'>"
            f"<tr><th>Component</th><th>Unstable manifold</th><th>Stable manifold</th><th>Difference</th></tr>"
            f"{rows_html}</table>"
        )

    def _draw_one_system(self, sel):
        lr = self._last_res
        m, res, po_a, po_b = lr["model"], lr["res"], lr["po_a"], lr["po_b"]
        sec = res["section"]
        p = self.xy_plot
        p.clear()
        p.addLegend(offset=(-10, 10))
        pi = p.getPlotItem()
        pi.setTitle(f"{lr['sys_label']}, rotating frame, C = {po_a.jacobi:.6f}")
        pi.setLabel("bottom", "x [LU]")
        pi.setLabel("left", "y [LU]")
        tu = ML.tube_arcs(res["Wu"], 48, 220, cut=res["cuts"][(1, "u")])
        ts = ML.tube_arcs(res["Ws"], 48, 220, cut=res["cuts"][(1, "s")])
        p.plot(*_bundle(tu), pen=pen(RED, 0.9), connect="finite", name="Wᵘ (Orbit A)")
        p.plot(*_bundle(ts), pen=pen(BLUE, 0.9), connect="finite",
               name="Wˢ (" + ("Orbit A" if po_b is po_a else "Orbit B") + ")")
        sa, sb = po_a.states(300).x, po_b.states(300).x
        p.plot(sa[:, 0], sa[:, 1], pen=pen(WHITE, 2.3), name="Orbit A")
        if po_b is not po_a:
            p.plot(sb[:, 0], sb[:, 1], pen=pen(WHITE, 2.3, "dash"), name="Orbit B")
        pts = np.vstack([a[:, :2] for a in tu + ts] + [sa[:, :2], sb[:, :2]])
        lo, hi = np.nanmin(pts, axis=0), np.nanmax(pts, axis=0)
        if sec["index"] == 0:
            p.plot([sec["value"]] * 2, [lo[1], hi[1]], pen=pen((175, 185, 205), 1.3, "dash"), name=f"Section {sec['name']}")
        else:
            p.plot([lo[0], -m.mu], [0.0, 0.0], pen=pen((175, 185, 205), 1.3, "dash"), name=f"Section {sec['name']}")
        Lp = m.lagrange_points()
        p.plot([Lp["L1"][0], Lp["L2"][0]], [0.0, 0.0], pen=None, symbol="x", symbolSize=9, symbolPen=(220, 140, 215))
        p.plot([1.0 - m.mu], [0.0], pen=None, symbol="o", symbolSize=9, symbolBrush=(200, 205, 215), symbolPen=None)
        if lo[0] < -m.mu:
            p.plot([-m.mu], [0.0], pen=None, symbol="o", symbolSize=13, symbolBrush=(230, 200, 150), symbolPen=None)

        # Pinned comparison overlay (D7)
        if self._pinned is not None and self._pinned.get("system") == lr["system"]:
            pa, pb = self._pinned["arcs"]
            p.plot(pa[:, 0], pa[:, 1], pen=pen(CYAN, 1.8, "dash"), name=f"Pinned ({self._pinned['label']})")
            p.plot(pb[:, 0], pb[:, 1], pen=pen(CYAN, 1.8, "dash"))

        arcs = None
        if sel is not None and res["connections"]:
            A, B = res["connections"][sel].arcs(500)
            arcs = (A.x, B.x)
            p.plot(A.x[:, 0], A.x[:, 1], pen=pen(GOLD, 2.8), name=f"Selected {lr['ids'][sel]}")
            p.plot(B.x[:, 0], B.x[:, 1], pen=pen(GOLD, 2.8))
            p.plot([A.x[-1, 0]], [A.x[-1, 1]], pen=None, symbol="star", symbolSize=14, symbolBrush=GOLD, symbolPen=(30, 30, 30))

        # Linked Poincaré Section (clickable!)
        q = self.sec_plot
        q.clear()
        q.addLegend(offset=(-10, 10))
        c0, c1 = sec["comp"]
        names = {0: "x [LU]", 1: "y [LU]", 2: "z [LU]", 3: "ẋ [LU/TU]", 4: "ẏ [LU/TU]"}
        q.getPlotItem().setTitle(f"Poincaré section {sec['name']} (click a gold marker)")
        q.getPlotItem().setLabel("bottom", names[c0])
        q.getPlotItem().setLabel("left", names[c1])
        sym_map = {1: "o", 2: "t", 3: "s"}
        for (k, which), (t, x) in sorted(res["cuts"].items()):
            ok = np.isfinite(t)
            if not ok.any():
                continue
            col = RED if which == "u" else BLUE
            shade = tuple(int(v * (1.0 - 0.24 * (k - 1))) for v in col)
            q.plot(
                x[ok, c0], x[ok, c1], pen=None, symbol=sym_map.get(k, "o"), symbolSize=4.5,
                symbolBrush=shade, symbolPen=None,
                name=f"{'Wᵘ' if which == 'u' else 'Wˢ'} crossing {k}",
            )

        # KLMR digitized reference points + uncertainty bars (G1 / D9)
        klmr = lr.get("klmr")
        if klmr and klmr.get("digitized") and self._show_klmr_ref and (c0, c1) == (1, 4):
            dig = klmr["digitized"]["digitised"]
            dpts = np.asarray(dig["points"], float)
            uy = float(dig["uncertainty"]["y"])
            uyd = float(dig["uncertainty"]["ydot"])
            q.plot(
                dpts[:, 0], dpts[:, 1], pen=None, symbol="+", symbolSize=15,
                symbolPen=pen(CYAN, 2.2), name="read from the paper",
            )
            for y0, yd0 in dpts:
                q.plot([y0 - uy, y0 + uy], [yd0, yd0], pen=pen(CYAN, 1.3))
                q.plot([y0, y0], [yd0 - uyd, yd0 + uyd], pen=pen(CYAN, 1.3))

        if res["connections"]:
            spots = []
            for i, c in enumerate(res["connections"]):
                spots.append(dict(
                    pos=(float(c.x_patch_a[c0]), float(c.x_patch_a[c1])),
                    size=17 if i == sel else 10,
                    symbol="star" if i == sel else "o",
                    brush=pg.mkBrush(GOLD),
                    pen=pg.mkPen((30, 30, 30), width=1.2),
                    data=i,
                ))
            sp = pg.ScatterPlotItem(spots=spots)
            sp.sigClicked.connect(self._on_section_clicked)
            q.addItem(sp)

        used = {(c.k_u, "u") for c in res["connections"]} | {(c.k_s, "s") for c in res["connections"]} or {
            (1, "u"), (1, "s"),
        }
        if res.get("spatial") or res.get("unequal"):
            used = {(1, "u"), (1, "s")}
        pts_s = [res["cuts"][key][1][np.isfinite(res["cuts"][key][0])][:, [c0, c1]] for key in used]
        pts_s = np.vstack([a for a in pts_s if len(a)] or [np.zeros((1, 2))])
        # arcs that pass close to the body have very large velocities: they are left outside the frame
        lo_, hi_ = np.percentile(pts_s, [3, 12], axis=0).diagonal(), np.percentile(pts_s, [97, 88], axis=0).diagonal()
        for c in (res["connections"][:1] if (res.get("spatial") or res.get("unequal")) else res["connections"]):
            lo_ = np.minimum(lo_, c.x_patch_a[[c0, c1]])
            hi_ = np.maximum(hi_, c.x_patch_a[[c0, c1]])
        span = np.maximum(hi_ - lo_, 1e-9)
        q.setXRange(lo_[0] - 0.15 * span[0], hi_[0] + 0.15 * span[0], padding=0)
        q.setYRange(lo_[1] - 0.15 * span[1], hi_[1] + 0.15 * span[1], padding=0)

        self._update_patch_inspector(sel)

        # 3D Scene
        v = self.scene
        ext = float(max(hi[0] - lo[0], hi[1] - lo[1])) / 2 or 0.2
        ctr = 0.5 * (lo + hi)
        v.begin(extent=ext, grid=False)
        shift = lambda a: np.c_[a[:, 0] - ctr[0], a[:, 1] - ctr[1], a[:, 2] if a.shape[1] > 2 else 0 * a[:, 0]]
        v.lines([shift(a) for a in tu], RED, 1.0, 0.7)
        v.lines([shift(a) for a in ts], BLUE, 1.0, 0.7)
        v.line(shift(sa), WHITE, 2.5)
        v.line(shift(sb), WHITE, 2.5)
        names_ = m.primaries
        rad = lambda nm_: max(K.RADIUS.get(nm_, 0.0) / m.lstar, 0.012 * ext)
        v.body(names_[1].lower(), [1.0 - m.mu - ctr[0], -ctr[1], 0.0], rad(names_[1]), (200, 205, 215))
        if lo[0] < -m.mu:
            v.body(names_[0].lower(), [-m.mu - ctr[0], -ctr[1], 0.0], rad(names_[0]), (230, 200, 150))
        legend = [
            (RED, "Unstable manifold Wᵘ (A)"),
            (BLUE, "Stable manifold Wˢ (" + ("A" if po_b is po_a else "B") + ")"),
            (WHITE, "Periodic orbits"),
        ]
        if arcs is not None:
            v.line(shift(arcs[0]), GOLD, 3.0)
            v.line(shift(arcs[1]), GOLD, 3.0)
            legend.append((GOLD, f"Selected {lr['ids'][sel]}"))
        v.set_legend(legend)

    def toggle_pin(self):
        lr = self._last_res
        if self._pinned is not None and (not lr or lr["kind"] == "two systems"):
            self._pinned = None
            self.b_pin.setText("Pin run (A/B)")
            return
        if not lr or lr["kind"] == "two systems" or not lr["res"]["connections"]:
            return
        rows = self.table.selectionModel().selectedRows()
        sel = rows[0].row() if rows else 0
        c = lr["res"]["connections"][sel]
        A, B = c.arcs(350)
        self._pinned = dict(
            system=lr["system"],
            label=f"{lr['ids'][sel]} C={lr['po_a'].jacobi:.5f}",
            arcs=(A.x.copy(), B.x.copy()),
        )
        self.b_pin.setText(f"Pinned: {lr['ids'][sel]} (re-pin)")
        self._draw_one_system(sel)

    def copy_exact_state(self):
        lr = self._last_res
        if not lr:
            return
        if lr["kind"] == "two systems":
            res = lr["res"]
            if not res.get("found"):
                return
            payload = dict(
                kind="two_systems_patch",
                systems=list(lr["labels"]),
                shared_body=res["body"],
                dv_ms=float(res["dv"] * 1e3),
                r_patch_km=float(res["r_patch"]),
                phase_deg=float(np.degrees(res["phase"])),
                tof_days=float((res["tof_a"] + res["tof_b"]) / DAY),
            )
        else:
            conns = lr["res"]["connections"]
            if not conns:
                return
            rows = self.table.selectionModel().selectedRows()
            sel = rows[0].row() if rows else 0
            c = conns[sel]
            m = lr["model"]
            payload = dict(
                candidate_id=lr["ids"][sel],
                system=lr["system"],
                mu=float(m.mu),
                lstar_km=float(m.lstar),
                tstar_s=float(m.tstar),
                jacobi_halo=float(lr["po_a"].jacobi),
                jacobi_klmr=float(m.halo_to_klmr_jacobi(lr["po_a"].jacobi)),
                cuts=[int(c.k_u), int(c.k_s)],
                tof_days=float(c.tof * m.tstar / DAY),
                dv_ms=float(c.dv * 1e3),
                x_patch_u_nd=[float(v) for v in c.x_patch_a],
                x_patch_s_nd=[float(v) for v in c.x_patch_b],
                pos_gap_km=float(np.linalg.norm(c.x_patch_a[:3] - c.x_patch_b[:3]) * m.lstar),
            )
        QtWidgets.QApplication.clipboard().setText(json.dumps(payload, indent=2))
        self.lbl_sel.setText("Copied full-precision 6-state JSON to clipboard.")

    # ------------------------------------------------------ two systems
    def _show_two_systems(self, out):
        res, po_a, po_b = out["res"], out["po_a"], out["po_b"]
        la, lb = (system_label(k) for k in out["systems"])
        na, nb = out["names"]
        self._stale = False
        self._last_res = dict(kind="two systems", res=res, po_a=po_a, po_b=po_b, names=(na, nb), labels=(la, lb), job=self._asked)
        self.chk_klmr_pts.setVisible(False)
        if not res["found"]:
            self.table.fill([])
            self.note("No patch", "warn")
            self.kpis.set_metrics([
                ("Found", "0"), ("Shortest", "—"), ("Lowest Δv", "—"), ("Jacobi constant", "—"),
            ])
            self.info.set_math(f"<b>No patch found:</b> {res['message']}. Try a longer tube.")
            return
        tof = (res["tof_a"] + res["tof_b"]) / DAY
        self.table.fill([["P01", "patched", "—", f"{tof:.2f}", f"{res['dv'] * 1e3:.2f}", "0.00e+00", "Patched 2-sys"]])
        self.kpis.set_metrics([
            ("Found", "1 patch"),
            ("Shortest TOF", f"{tof:.1f} d"),
            ("Lowest Δv", f"{res['dv'] * 1e3:.1f} m/s"),
            ("Selected", f"P01 · {tof:.1f} d"),
            ("Jacobi constants", f"{po_a.jacobi:.5f} / {po_b.jacobi:.5f}"),
        ])
        self.note("Patched connection", "ok")
        body = res["body"].title()
        self.info.set_math(
            f"<b>Patched connection</b> from {na} ({la}) to {nb} ({lb}) about {body}.<br>"
            f"Manoeuvre: <b>{res['dv'] * 1e3:.1f} m/s</b> at {res['r_patch']:,.0f} km from {body}; "
            f"TOF = {tof:.1f} d; relative phase {np.degrees(res['phase']):+.1f}°.<br>"
            "<i>Note: Two-system Builder handoff is disabled until explicit cross-system frame/epoch transforms are "
            "selected; use Copy exact 6-state (JSON) to export the patch.</i>"
        )
        self._draw_two_systems()
        self.result = dict(kind="two systems", dv_ms=res["dv"] * 1e3, tof_days=tof)
        self.table.selectRow(0)

    def _draw_two_systems(self):
        res = self._last_res["res"]
        view = ML.inertial_view(res)
        S = 1e-3
        la, lb = self._last_res["labels"]
        body = res["body"]
        p = self.xy_plot
        p.clear()
        p.addLegend(offset=(-10, 10))
        pi = p.getPlotItem()
        pi.setTitle(f"{la} to {lb} · Inertial frame centred on {body.title()} [10³ km]")
        pi.setLabel("bottom", "x [thousand km]")
        pi.setLabel("left", "y [thousand km]")

        def part(tube, T, t_patch, every):
            n = int(np.searchsorted(np.abs(T["t"]), 1.15 * abs(t_patch))) + 1
            return [a[:n] for a in tube[::every] if np.isfinite(a[:n]).any()]

        every = max(1, len(view["tube_a"]) // 36)
        ta = part(view["tube_a"], res["tube_a"], res["patch_a"]["t"], every)
        tb = part(view["tube_b"], res["tube_b"], res["patch_b"]["t"], every)
        p.plot(*_bundle(ta, scale=S), pen=pen(RED, 1.0), connect="finite", name=f"Wᵘ ({la})")
        p.plot(*_bundle(tb, scale=S), pen=pen(BLUE, 1.0), connect="finite", name=f"Wˢ ({lb})")
        p.plot(view["orbit_a"][:, 0] * S, view["orbit_a"][:, 1] * S, pen=pen(WHITE, 2.2), name="Orbit A")
        p.plot(view["orbit_b"][:, 0] * S, view["orbit_b"][:, 1] * S, pen=pen(WHITE, 2.2, "dash"), name="Orbit B")
        p.plot(view["arc_a"][:, 0] * S, view["arc_a"][:, 1] * S, pen=pen(GOLD, 2.8), name="Transfer")
        p.plot(view["arc_b"][:, 0] * S, view["arc_b"][:, 1] * S, pen=pen(GOLD, 2.8))
        p.plot([view["patch"][0] * S], [view["patch"][1] * S], pen=None, symbol="star", symbolSize=18,
               symbolBrush=GOLD, symbolPen=(40, 40, 40), name="Patch")
        p.plot([0.0], [0.0], pen=None, symbol="o", symbolSize=12, symbolBrush=(230, 200, 150), symbolPen=None)
        arc = np.vstack([view["arc_a"], view["arc_b"], view["orbit_a"], view["orbit_b"], [[0.0, 0.0, 0.0]]]) * S
        lo, hi = arc.min(axis=0)[:2], arc.max(axis=0)[:2]
        pad = 0.25 * max(hi - lo)
        p.setXRange(lo[0] - pad, hi[0] + pad, padding=0)
        p.setYRange(lo[1] - pad, hi[1] + pad, padding=0)

        q = self.sec_plot
        q.clear()
        q.addLegend(offset=(-10, 10))
        q.getPlotItem().setTitle(f"Tubes about {body.title()} (r vs radial speed)")
        q.getPlotItem().setLabel("bottom", f"Distance from {body.title()} [thousand km]")
        q.getPlotItem().setLabel("left", "Inertial radial speed [km/s]")
        r_p = res["r_patch"] * S
        for T, col, nm_ in ((res["tube_a"], RED, f"Wᵘ ({la})"), (res["tube_b"], BLUE, f"Wˢ ({lb})")):
            r, vr = T["r"].ravel() * S, T["vr"].ravel()
            ok = np.isfinite(r) & (r < 4.0 * r_p)
            step = max(1, int(ok.sum() // 6000))
            q.plot(r[ok][::step], vr[ok][::step], pen=None, symbol="o", symbolSize=3, symbolBrush=col, symbolPen=None,
                   name=nm_)
        q.plot([r_p, r_p], [res["patch_a"]["vr"], res["patch_b"]["vr"]], pen=pen(GOLD, 2.0), symbol="o",
               symbolSize=9, symbolBrush=GOLD, symbolPen=(40, 40, 40), name="Patch")

        v = self.scene
        ext = float(max(hi - lo)) / 2 + pad
        ctr = 0.5 * (lo + hi)
        v.begin(extent=ext, grid=False)
        z = lambda a: np.c_[a[:, 0] * S - ctr[0], a[:, 1] * S - ctr[1], a[:, 2] * S]
        lim = 3.0 * ext
        clip = lambda a: np.where((np.abs(a[:, :2]) < lim).all(axis=1)[:, None], a, np.nan)
        for arcs, col in ((ta, RED), (tb, BLUE)):
            segs = []
            for a in arcs:
                c = clip(z(a))
                ok = np.isfinite(c[:, 0])
                edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
                segs += [c[i0:i1] for i0, i1 in zip(edges[::2], edges[1::2]) if i1 - i0 > 1]
            v.lines(segs, col, 1.0, 0.7)
        v.line(z(view["orbit_a"]), WHITE, 2.5)
        v.line(z(view["orbit_b"]), WHITE, 2.5)
        v.line(z(view["arc_a"]), GOLD, 3.0)
        v.line(z(view["arc_b"]), GOLD, 3.0)
        v.points(z(view["patch"][None, :]), GOLD, 12.0)
        v.body(body.lower(), [-ctr[0], -ctr[1], 0.0], max(K.RADIUS.get(body, 0.0) * S, 0.012 * ext), (230, 200, 150))
        v.set_legend([(RED, f"Wᵘ ({la})"), (BLUE, f"Wˢ ({lb})"), (WHITE, "Orbits"), (GOLD, "Transfer & patch")])

    # ---------------------------------------------------------- outputs
    def python_snippet(self):
        lr = self._last_res
        if lr and lr.get("klmr"):
            klmr = lr["klmr"]
            return (
                "# Halo — Koon–Lo–Marsden–Ross (2000) Fig. 22(b) Sun–Jupiter Benchmark\n"
                "# C_KLMR = 3.037  <=>  C_Halo = C_KLMR - mu*(1 - mu)\n"
                "from halo import manifold_links as ML\n"
                "from halo.models import CR3BP\n\n"
                "m_ref = CR3BP.system('sun-jupiter')\n"
                f"m = CR3BP(mu={klmr['mu']!r}, lstar=m_ref.lstar, tstar=m_ref.tstar, primaries=m_ref.primaries)\n"
                f"C_halo = m.klmr_to_halo_jacobi({klmr['C_klmr']!r})\n"
                "po_a = ML.lyapunov(m, 'L1', C=C_halo)\n"
                "po_b = ML.lyapunov(m, 'L2', C=C_halo)\n"
                f"res = ML.connect(po_a, po_b, realm='secondary', n=160, max_crossings={self.crossings.value()})\n"
                "for i, c in enumerate(res['connections'], 1):\n"
                "    print(f'C{i:02d}: cuts=({c.k_u},{c.k_s}), y={c.x_patch_a[1]:.5f}, ydot={c.x_patch_a[4]:.4f}, dv={c.dv*1e3:.3e} m/s')\n"
            )
        name, kw = self._job()
        args = ", ".join(f"{k}={v!r}" for k, v in kw.items())
        head = ["# Halo — Manifolds & connections (public API: halo.manifold_links)", "from halo import manifold_links as ML", ""]
        if name == "connections_two_systems":
            body = [
                f"out = ML.search_systems({args})",
                "res = out['res']",
                "print(res['found'], res.get('dv'), 'km/s')",
            ]
        else:
            body = [
                f"out = ML.search({args})",
                "res = out['res']",
                "m = out['po_a'].model",
                "for i, c in enumerate(res['connections'], 1):\n"
                "    print(f'C{i:02d}: ({c.k_u},{c.k_s}) TOF={c.tof * m.tstar / 86400.0:.2f} d, dV={c.dv * 1e3:.3f} m/s')",
            ]
        return "\n".join(head + body) + "\n"
