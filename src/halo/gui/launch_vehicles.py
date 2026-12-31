"""Rockets: which launcher takes the spacecraft to the launch energy a trajectory needs."""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import launch_vehicles as lv
from .. import launch_window as lw
from .common import Page, _button, _date_edit, _group, _spin
from .cr3bp_lab_tabs import _pair
from .rockets import GLEarthLaunchPadItem, GLLaunchPadItem, GLLaunchVehicleItem
from .theme import FlowLayout, tokens
from .views import Scene3D, Table, pen, plot2d

G0 = 9.80665e-3                              # km/s²


class LaunchVehiclePage(Page):
    title = "Rockets"
    MORE_INPUTS = ("Size and choice",)

    def __init__(self, win):
        super().__init__(win)
        self._rows: list[dict] = []
        self._selected: str | None = None
        self.card = None

        self.mission_lbl = QtWidgets.QLabel("No trajectory yet: choose a destination, or design one and press “Choose a rocket for it”.")
        self.mission_lbl.setWordWrap(True)
        self.mission_lbl.setObjectName("hint")
        self.dest_cb = QtWidgets.QComboBox()
        self.dest_cb.addItem("Trajectory or own value")
        self.dest_cb.addItems(list(lv.DESTINATION_C3))
        self.dest_cb.currentTextChanged.connect(self._on_dest_changed)
        self.c3_sp = _spin(12.0, -60.0, 200.0, 1.0, 2, "km²/s²")
        self.c3_sp.setToolTip("Launch energy C3 = v∞² (negative: a bound orbit about the Earth)")
        self.dry = _spin(1000.0, 1.0, 150000.0, 100.0, 0, "kg")
        self.dry.setToolTip("Mass of the spacecraft without its propellant")
        self.dv = _spin(1.0, 0.0, 15.0, 0.1, 3, "km/s")
        self.dv.setToolTip("Δv the spacecraft provides itself after launch")
        self.isp = _spin(320.0, 50.0, 5000.0, 10.0, 0, "s")
        self.isp.setToolTip("Specific impulse of its engine: 320 s for a bipropellant, about 3000 s for an ion engine")
        self.wet_lbl = QtWidgets.QLabel()
        self.wet_lbl.setObjectName("h2")
        self.form.addWidget(_group("What to launch", [
            self.mission_lbl, ("Destination", self.dest_cb), ("Launch energy C3", self.c3_sp), ("Dry mass", self.dry),
            ("Onboard Δv", self.dv), ("Specific impulse", self.isp), ("Launch mass", self.wet_lbl)]))
        self.b_card = _button("Mission card", primary=True)
        self.b_card.setToolTip("One page with the target, the dates, the Δv, the rocket and pictures; saves it, and the trajectory as OEM or SPK")
        self.b_card.clicked.connect(self.show_card)
        self.form.addWidget(self.b_card)
        self.sc_diam = _spin(2.6, 0.2, 10.0, 0.2, 2, "m")
        self.sc_h = _spin(4.2, 0.2, 25.0, 0.2, 2, "m")
        self.chk_retired = QtWidgets.QCheckBox("Include retired rockets")
        self.chk_dev = QtWidgets.QCheckBox("Include rockets in development")
        self.form.addWidget(_group("Size and choice", [("Stowed diameter", self.sc_diam), ("Stowed height", self.sc_h),
                                                       self.chk_retired, self.chk_dev]))
        self.info_box = QtWidgets.QTextBrowser()
        self.info_box.setOpenExternalLinks(True)
        self.info_box.setMinimumHeight(180)
        self.form.addWidget(self.info_box, 1)
        self.finish()

        self.table = Table(["Rocket", "Payload at this C3 [kg]", "Margin [kg]", "Margin [%]", "Fairing", "Status", "Source"])
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.add_bottom("Rockets that can launch it, the tightest fit first", self.table, 230)

        studio_w = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(studio_w)
        sv.setContentsMargins(0, 4, 0, 0)
        sv.setSpacing(4)
        sbar = QtWidgets.QHBoxLayout()
        sbar.setSpacing(10)
        self.chk_cutaway = QtWidgets.QCheckBox("Open fairing")
        self.chk_cutaway.setChecked(True)
        self.chk_lineup = QtWidgets.QCheckBox("Side by side")
        self.chk_spin3d = QtWidgets.QCheckBox("Spin")
        self.chk_cutaway.toggled.connect(self._refresh_3d)
        self.chk_lineup.toggled.connect(self._refresh_3d)
        self.chk_spin3d.toggled.connect(self._toggle_spin3d)
        for w in (self.chk_cutaway, self.chk_lineup, self.chk_spin3d):
            sbar.addWidget(w)
        sbar.addStretch(1)
        sv.addLayout(sbar)
        self.scene3d = Scene3D()
        sv.addWidget(self.scene3d, 1)
        self._rocket_items: list[GLLaunchVehicleItem] = []
        self._spin_angle = 18.0
        self._spin_timer = QtCore.QTimer(self)
        self._spin_timer.setInterval(40)
        self._spin_timer.timeout.connect(self._step_spin3d)
        self.c3_plot = plot2d("Published payload mass as a function of launch energy", "launch energy C3 [km²/s²]", "payload [kg]")
        self.fairing_plot = plot2d("Spacecraft in the fairing", "radius [m]", "height [m]", equal=True)
        self.tabs.addTab(studio_w, "Rocket")
        self.tabs.addTab(self.c3_plot, "Payload and launch energy")
        self.tabs.addTab(self.fairing_plot, "Fairing")
        self.lw_tab = self._build_launch_window_tab()
        self.tabs.addTab(self.lw_tab, "Launch to orbit")
        self.tabs.currentChanged.connect(self._tab_changed)

        for w in (self.c3_sp, self.dry, self.dv, self.isp, self.sc_diam, self.sc_h):
            w.valueChanged.connect(self.recompute)
        for cb in (self.chk_retired, self.chk_dev):
            cb.toggled.connect(self.recompute)
        self.recompute()
        self.compute_launch_window()

    def _tab_changed(self, *_):
        """The launch has its own inputs; it takes the room of the rocket table and of the spacecraft."""
        ascent = self.tabs.shown() is self.lw_tab
        self.controls_scroll.setVisible(not ascent)
        self.table.parentWidget().setVisible(not ascent)
        if ascent and self._selected:                       # launch the rocket chosen in the table
            self.lw_vehicle.setCurrentIndex(max(self.lw_vehicle.findText(self._selected), 0))

    # ---- inputs
    def wet_mass(self):
        """Launch mass [kg] from the rocket equation."""
        return self.dry.value() * math.exp(self.dv.value() / (G0 * self.isp.value()))

    def receive(self, card):
        """A trajectory from the Interplanetary page: its launch energy and onboard Δv."""
        self.card = card
        for w, v in ((self.c3_sp, card["c3"]), (self.dv, card["dv"])):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.dest_cb.blockSignals(True)
        self.dest_cb.setCurrentIndex(0)
        self.dest_cb.blockSignals(False)
        self.mission_lbl.setText(f"{card['route']}, launch {card['launch'][:10]}, arrival {card['arrival'][:10]}")
        self._selected = None
        self.recompute()

    def _on_dest_changed(self, text: str):
        if text in lv.DESTINATION_C3:
            self.card = None
            self.mission_lbl.setText(lv.DESTINATION_C3[text][1])
            self.c3_sp.setValue(lv.DESTINATION_C3[text][0])

    def _on_row_selected(self):
        r = self.table.currentRow()
        if 0 <= r < len(self._rows) and self.table.selectionModel().selectedRows():
            self._selected = self._rows[r]["name"]
            self._show(self._rows[r])

    def selected_row(self):
        return next((r for r in self._rows if r["name"] == self._selected), None)

    def _show(self, r):
        self._draw_fairing(r)
        self._draw_c3()
        self._update_info(r)
        self._draw_3d_rocket(r)

    def _refresh_3d(self):
        r = self.selected_row()
        if r:
            self._draw_3d_rocket(r)

    def _toggle_spin3d(self, on: bool):
        if on:
            self._spin_timer.start()
        else:
            self._spin_timer.stop()

    def _step_spin3d(self):
        if not self.isVisible() or self.tabs.shown_name() != "Rocket":
            return
        self._spin_angle = (self._spin_angle + 1.1) % 360.0
        for item in self._rocket_items:
            item.spin_deg = self._spin_angle
        self.scene3d.update()

    def _draw_3d_rocket(self, r: dict):
        sp = r["spec"]
        sc_d = self.sc_diam.value()
        sc_h = self.sc_h.value()
        cutaway = self.chk_cutaway.isChecked()
        lineup = self.chk_lineup.isChecked()
        self._rocket_items = []

        if lineup:
            # Real-meter side-by-side lineup of 6 iconic launch vehicles (18 m .. 121 m)
            names = ["Electron", "Vega C", "Falcon Heavy", "Ariane 64", "SLS Block 1", "Starship"]
            if sp.name not in names:
                names[3] = sp.name
            specs = [lv.LAUNCH_VEHICLE_SPECS[n] for n in names if n in lv.LAUNCH_VEHICLE_SPECS]
            spacing = 21.0
            half_span = 0.5 * (len(specs) - 1) * spacing
            max_h = max(v.height_m for v in specs)
            self.scene3d.begin(extent=max(105.0, half_span + 22.0), grid=False, stars=True)
            pad = GLLaunchPadItem(width_m=half_span + 22.0, max_h_m=max_h + 10.0, show_tower=False)
            self.scene3d.addItem(pad)
            for z in (20, 40, 60, 80, 100, 120):
                self.scene3d.label([-half_span - 16.0, 14.0, float(z)], f"{z} m", (130, 165, 210))
            for idx, v in enumerate(specs):
                ox = -half_span + idx * spacing
                fits, _ = v.fairing_fits(sc_d, sc_h)
                item = GLLaunchVehicleItem(
                    v.name,
                    height_m=v.height_m,
                    fairing_diam_m=v.fairing_diam_m,
                    fairing_total_h_m=v.fairing_total_h_m,
                    fairing_cyl_h_m=v.fairing_cyl_h_m,
                    cutaway=cutaway,
                    payload_diam_m=sc_d,
                    payload_height_m=sc_h,
                    payload_fits=fits,
                    spin_deg=self._spin_angle,
                    offset_x=ox,
                )
                self.scene3d.addItem(item)
                self._rocket_items.append(item)
                short = v.name.split(" (")[0]
                col = (255, 224, 110) if v.name == sp.name else (210, 222, 240)
                self.scene3d.label([ox, 0.0, v.height_m + 5.0], f"{short} ({v.height_m:.0f}m)", col)
            self.scene3d.opts["center"] = pg.Vector(0.0, 0.0, 0.50 * max_h)
            self.scene3d.setCameraPosition(distance=2.65 * max(max_h, 1.65 * half_span), elevation=10, azimuth=-90)
            self.scene3d.set_hud(
                f"Rockets at the same scale. Selected: {sp.name}, {sp.height_m:.0f} m\n"
                f"Spacecraft: Ø {sc_d:.2f} m × {sc_h:.2f} m"
            )
        else:
            H = max(sp.height_m, 18.0)
            self.scene3d.begin(extent=max(H * 0.85, 24.0), grid=False, stars=True)
            pad = GLLaunchPadItem(width_m=max(26.0, H * 0.38), max_h_m=H + 10.0)
            self.scene3d.addItem(pad)
            step = 10 if H <= 45 else 20
            x_ruler = -max(14.0, H * 0.24)
            for z in range(step, int(H) + step, step):
                if z <= H + 12:
                    self.scene3d.label([x_ruler, 14.0, float(z)], f"{z} m", (130, 165, 210))
            item = GLLaunchVehicleItem(
                sp.name,
                height_m=sp.height_m,
                fairing_diam_m=sp.fairing_diam_m,
                fairing_total_h_m=sp.fairing_total_h_m,
                fairing_cyl_h_m=sp.fairing_cyl_h_m,
                cutaway=cutaway,
                payload_diam_m=sc_d,
                payload_height_m=sc_h,
                payload_fits=r["fits_fairing"],
                spin_deg=self._spin_angle,
            )
            self.scene3d.addItem(item)
            self._rocket_items.append(item)
            self.scene3d.opts["center"] = pg.Vector(0.0, 0.0, 0.48 * H)
            self.scene3d.setCameraPosition(distance=2.35 * H, elevation=11, azimuth=-62)
            fit_s = f"FITS (+{r['clearance_m']:.2f} m)" if r["fits_fairing"] else f"CLASH ({r['clearance_m']:+.2f} m)"
            self.scene3d.set_hud(
                f"{sp.name}  ·  {sp.provider}  ·  Height {sp.height_m:.1f} m  ({sp.stages} stages, {sp.propellants})\n"
                f"Usable fairing: Ø {sp.fairing_diam_m:.2f} m × {sp.fairing_total_h_m:.1f} m  |  "
                f"Payload Ø {sc_d:.2f} m × {sc_h:.2f} m → {fit_s}"
            )

    def recompute(self):
        m = self.wet_mass()
        self.wet_lbl.setText(f"{m:,.0f} kg")
        status = {"Operational"} | ({"Retired", "Sold out"} if self.chk_retired.isChecked() else set()) | (
            {"In development"} if self.chk_dev.isChecked() else set())
        self._rows = lv.rank_vehicles(self.c3_sp.value(), m, sc_diam_m=self.sc_diam.value(), sc_height_m=self.sc_h.value(), status=status)
        rows, cols = [], []
        for r in self._rows:
            sp, cap = r["spec"], r["capacity_kg"]
            rows.append([sp.name, (f"{cap:,.0f}" + (f" ({r['why']})" if r["why"] else "")) if math.isfinite(cap) else r["why"],
                         f"{r['margin_kg']:+,.0f}" if math.isfinite(cap) else "", f"{r['margin_pct']:+.0f}" if math.isfinite(cap) else "",
                         "fits" if r["fits_fairing"] else "too large", sp.status, sp.source_short])
            cols.append((105, 225, 145) if r["qualifies"] else (150, 158, 172))
        self.table.blockSignals(True)
        self.table.fill(rows, colors=cols)
        pick = self.selected_row() or (self._rows[0] if self._rows else None)
        if pick:
            self._selected = pick["name"]
            self.table.selectRow(self._rows.index(pick))
        self.table.blockSignals(False)
        n = sum(r["qualifies"] for r in self._rows)
        self.note(f"{n} of {len(self._rows)} rockets can launch it" if n else "no rocket of this list can launch it")
        if pick:
            self._show(pick)

    def _draw_c3(self):
        self.c3_plot.clear()
        c3, m = self.c3_sp.value(), self.wet_mass()
        lo = -5.0 if c3 >= -5.0 else -62.0
        self.c3_plot.setLogMode(y=True)
        shown = [r for r in self._rows if r["spec"].curve and r["spec"].curve[-1][0] >= lo]
        ends = {}                                                          # label heights, moved apart where the curves end together
        for r in sorted(shown, key=lambda r: -r["spec"].curve[-1][1]):
            xe, h = r["spec"].curve[-1][0], float(np.log10(r["spec"].curve[-1][1]))
            for xo, ho in sorted(ends.values(), key=lambda e: -e[1]):
                if abs(xo - xe) < 38.0 and abs(ho - h) < 0.075:
                    h = ho - 0.075
            ends[r["name"]] = (xe, h)
        for r in sorted(shown, key=lambda r: r["name"] == self._selected):               # the selected one on top
            x, y = np.asarray(r["spec"].c3_km2s2, float), np.asarray(r["spec"].mass_kg, float)
            k = x >= lo
            if k.sum() < 1:
                continue
            sel = r["name"] == self._selected
            colr = (90, 170, 255) if sel else (105, 200, 140) if r["qualifies"] else (120, 130, 148)
            self.c3_plot.plot(x[k], y[k], pen=pen(colr, 3.0 if sel else 1.3), symbol="o" if sel else None, symbolSize=6,
                              symbolBrush=colr, symbolPen=None)
            lab = pg.TextItem(r["name"], color=colr if sel else (150, 162, 180), anchor=(0.0, 0.5))
            lab.setPos(x[k][-1] + 1.0, ends[r["name"]][1])
            self.c3_plot.addItem(lab)
        self.c3_plot.addItem(pg.InfiniteLine(pos=c3, angle=90, pen=pen((245, 185, 81), 1.2, "dash")))
        self.c3_plot.plot([c3], [m], pen=None, symbol="star", symbolSize=16, symbolBrush=(255, 220, 95), symbolPen=(255, 255, 255))
        here = pg.TextItem("this spacecraft", color=pg.getConfigOption("foreground"), anchor=(-0.12, 0.5))
        here.setPos(c3, np.log10(max(m, 1.0)))
        self.c3_plot.addItem(here)
        self.c3_plot.getPlotItem().setTitle("Published payload mass as a function of launch energy (green: can launch it)")
        ticks = [v * 10**e for e in range(2, 6) for v in (1, 2, 5)]
        self.c3_plot.getPlotItem().getAxis("left").setTicks([[(float(np.log10(v)), f"{v:,}") for v in ticks]])
        xs = [r["spec"].curve[-1][0] for r in shown] + [c3]
        self.c3_plot.setXRange(min(lo, c3) - 2.0, max(xs) + 26.0, padding=0.0)
        ys = [m] + [v for r in shown for c, v in r["spec"].curve if c >= lo]
        self.c3_plot.setYRange(np.log10(min(ys)) - 0.1, np.log10(max(ys)) + 0.08, padding=0.0)

    def _draw_fairing(self, r: dict):
        self.fairing_plot.clear()
        sp = r["spec"]
        zs = np.linspace(0.0, sp.fairing_total_h_m, 80)
        rs = np.array([sp.fairing_radius_at_z(float(z)) for z in zs])
        # Mirrored fairing outline
        fx = np.concatenate([rs, rs[::-1] * -1.0, [rs[0]]])
        fz = np.concatenate([zs, zs[::-1], [zs[0]]])
        self.fairing_plot.plot(fx, fz, pen=pen((120, 185, 255), 2.5))
        # Subtle cylinder/nose split line
        r0 = 0.5 * sp.fairing_diam_m
        self.fairing_plot.plot([-r0, r0], [sp.fairing_cyl_h_m, sp.fairing_cyl_h_m],
                               pen=pen((120, 150, 195), 1.1, "dash"))
        # Stowed spacecraft rectangle
        sr = 0.5 * self.sc_diam.value()
        sh = self.sc_h.value()
        col = (68, 208, 123) if r["fits_fairing"] else (255, 100, 92)
        sx = [-sr, sr, sr, -sr, -sr]
        sz = [0.0, 0.0, sh, sh, 0.0]
        self.fairing_plot.plot(sx, sz, pen=pen(col, 2.8))
        self.fairing_plot.getPlotItem().setTitle(
            f"{sp.name} — usable Ø {sp.fairing_diam_m:.2f} m × {sp.fairing_total_h_m:.1f} m  "
            f"({'FITS' if r['fits_fairing'] else 'CLASH'})",
            color=col, size="10pt",
        )
        self.fairing_plot.getViewBox().autoRange(padding=0.14)

    def _update_info(self, r: dict):
        sp = r["spec"]
        ref = ", ".join(f"{n} {v:,.0f} kg" for n, v in (("LEO", sp.leo_kg), ("GTO", sp.gto_kg)) if v)
        self.info_box.setHtml(
            f"<h3 style='margin:0 0 4px 0;'>{sp.name}</h3>{sp.provider}, {sp.status.lower()}. {sp.stages} stages, "
            f"{sp.propellants}, {sp.height_m:.0f} m high.<br>" + (f"Published payload: {ref}.<br>" if ref else "")
            + (f"<p>{sp.notes}</p>" if sp.notes else "")
            + f"<p>Source: <a style='color:{tokens()['accent']}' href='{sp.url}'>{sp.source}</a></p>")

    # ---- the mission on one page
    def show_card(self):
        from .mission_card import MissionCard
        dlg = MissionCard(self.win, self)
        dlg.exec()

    # ============================================== Launch Windows & 3D Ascent
    def _build_launch_window_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        # Compact flow control bar
        bar_w = QtWidgets.QWidget()
        bar = FlowLayout(bar_w, margin=0, hspacing=6, vspacing=4)
        self.lw_site = QtWidgets.QComboBox()
        for sname in lw.LAUNCH_SITES:
            self.lw_site.addItem(sname)
        self.lw_preset = QtWidgets.QComboBox()
        for pname in lw.TARGET_ORBIT_PRESETS:
            self.lw_preset.addItem(pname)
        self.lw_preset.currentTextChanged.connect(self._on_lw_preset_changed)

        self.lw_vehicle = QtWidgets.QComboBox()
        self.lw_vehicle.addItems(list(lv.LAUNCH_VEHICLE_SPECS.keys()))
        f9_idx = next((i for i, k in enumerate(lv.LAUNCH_VEHICLE_SPECS) if k.startswith("Falcon 9")), 0)
        self.lw_vehicle.setCurrentIndex(f9_idx)
        self.lw_vehicle.currentTextChanged.connect(lambda *_: self.compute_launch_window())

        self.lw_hp = _spin(420.0, 120.0, 50000.0, 20.0, 0, "km")
        self.lw_ha = _spin(420.0, 120.0, 400000.0, 50.0, 0, "km")
        self.lw_inc = _spin(51.64, 0.1, 179.9, 1.0, 2, "°")
        self.lw_raan = _spin(115.0, 0.0, 360.0, 5.0, 1, "°")
        self.lw_date = _date_edit("2028-10-01")
        self.lw_node = QtWidgets.QComboBox()
        self.lw_node.addItems(["Ascending", "Descending"])
        self.lw_btn = _button("Compute the launch window", primary=True)
        self.lw_btn.clicked.connect(self.compute_launch_window)

        for item in (
            _pair("Rocket", self.lw_vehicle), _pair("Site", self.lw_site), _pair("Orbit", self.lw_preset),
            _pair("Perigee", self.lw_hp), _pair("Apogee", self.lw_ha), _pair("Inclination", self.lw_inc),
            _pair("Node Ω", self.lw_raan), _pair("Date", self.lw_date), _pair("Pass", self.lw_node), self.lw_btn,
        ):
            bar.addWidget(item)
        lay.addWidget(bar_w)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)

        scene_box = QtWidgets.QWidget()
        sbv = QtWidgets.QVBoxLayout(scene_box)
        sbv.setContentsMargins(0, 0, 0, 0)
        sbv.setSpacing(3)
        self.ascent_scene = Scene3D()
        self.ascent_scene.setMinimumHeight(290)
        sbv.addWidget(self.ascent_scene, 1)

        # Playback controls bar
        pbar = QtWidgets.QHBoxLayout()
        pbar.setContentsMargins(2, 0, 2, 0)
        self.lw_play = _button("▶ Play")
        self.lw_play.setCheckable(True)
        self.lw_play.toggled.connect(self._toggle_ascent_play)
        self.lw_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.lw_slider.setRange(0, 319)
        self.lw_slider.valueChanged.connect(self._set_ascent_frame)
        self.lw_speed = QtWidgets.QComboBox()
        for lbl, step in (("Slow", 1), ("Medium", 3), ("Fast", 7)):
            self.lw_speed.addItem(lbl, step)
        self.lw_speed.setCurrentIndex(1)
        self.lw_cam = QtWidgets.QComboBox()
        self.lw_cam.addItems(["Beside the rocket", "From the pad", "Whole Earth"])
        self.lw_cam.currentIndexChanged.connect(lambda *_: self._set_ascent_frame(self.lw_slider.value()))
        self.lw_time_lbl = QtWidgets.QLabel("T+00:00")
        self.lw_time_lbl.setMinimumWidth(72)
        for ww in (self.lw_play, self.lw_slider, self.lw_time_lbl, QtWidgets.QLabel("Speed:"), self.lw_speed,
                   QtWidgets.QLabel("Camera:"), self.lw_cam):
            pbar.addWidget(ww)
        sbv.addLayout(pbar)
        split.addWidget(scene_box)

        sub = QtWidgets.QTabWidget()
        self.lw_table = Table(["Launch time (UTC)", "Pass", "Azimuth, inertial [°]", "Azimuth, from the ground [°]",
                               "Plane change [m/s]", "Speed at perigee [km/s]", "Range of the site"])
        self.lw_table.itemSelectionChanged.connect(self._on_lw_row_selected)
        sub.addTab(self.lw_table, "Launch times, five days")
        plt_w = QtWidgets.QWidget()
        ph = QtWidgets.QHBoxLayout(plt_w)
        ph.setContentsMargins(2, 2, 2, 2)
        self.lw_azel_plot = plot2d("", "time from liftoff [s]", "angle [°]")
        self.lw_altv_plot = plot2d("", "time from liftoff [s]", "km")
        ph.addWidget(self.lw_azel_plot, 1)
        ph.addWidget(self.lw_altv_plot, 1)
        sub.addTab(plt_w, "The climb seen from the pad (illustration)")

        split.addWidget(sub)
        split.setSizes([400, 250])
        lay.addWidget(split, 1)

        self._lw_windows: list[dict] = []
        self._ascent_data: dict | None = None
        self._ascent_rocket: GLLaunchVehicleItem | None = None
        self._ascent_sight_line = None
        self._ascent_pad_dot = None
        self._ascent_timer = QtCore.QTimer(self)
        self._ascent_timer.setInterval(40)
        self._ascent_timer.timeout.connect(self._tick_ascent)
        return w

    def _on_lw_preset_changed(self, name: str):
        p = lw.TARGET_ORBIT_PRESETS.get(name)
        if not p:
            return
        for sp, key in ((self.lw_hp, "hp_km"), (self.lw_ha, "ha_km"),
                        (self.lw_inc, "inc_deg"), (self.lw_raan, "raan_deg")):
            sp.blockSignals(True); sp.setValue(float(p[key])); sp.blockSignals(False)

    def _on_lw_row_selected(self):
        rows = self.lw_table.selectionModel().selectedRows()
        if not rows or not self._lw_windows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._lw_windows):
            w = self._lw_windows[idx]
            self.lw_node.blockSignals(True)
            self.lw_node.setCurrentText("Ascending" if w["node"] == "ascending" else "Descending")
            self.lw_node.blockSignals(False)
            self._run_ascent_for_window(w)

    def compute_launch_window(self):
        site = lw.LAUNCH_SITES[self.lw_site.currentText()]
        start_utc = self.lw_date.date().toString("yyyy-MM-dd") + "T00:00:00"
        wins = lw.compute_launch_windows(
            site.lat_deg, site.lon_deg, self.lw_inc.value(), self.lw_raan.value(),
            start_utc=start_utc, n_days=5,
            target_hp_km=self.lw_hp.value(), target_ha_km=self.lw_ha.value(),
            az_range_deg=site.az_range_deg,
        )
        self._lw_windows = wins
        rows, cols = [], []
        for w in wins:
            corr = "inside" if w["in_corridor"] else f"outside {site.az_range_deg[0]:.0f}–{site.az_range_deg[1]:.0f}°"
            if not w["in_plane"]:
                corr = "latitude above the inclination"
            rows.append([
                w["utc"], w["node"].capitalize(), f"{w['az_inertial_deg']:.2f}", f"{w['az_rot_deg']:.2f}",
                f"{w['dogleg_dv_ms']:.1f}", f"{w['v_orb_kms']:.3f}", corr,
            ])
            cols.append((105, 225, 145) if (w["in_corridor"] and w["in_plane"]) else (255, 195, 90))
        self.lw_table.fill(rows, cols)
        want_node = self.lw_node.currentText().lower()
        pick = next((w for w in wins if w["node"] == want_node), wins[0])
        self._run_ascent_for_window(pick)

    def _run_ascent_for_window(self, win_rec: dict):
        site = lw.LAUNCH_SITES[self.lw_site.currentText()]
        veh_name = (
            self.lw_vehicle.currentText()
            if hasattr(self, "lw_vehicle") and self.lw_vehicle.currentText()
            else (self._selected or "Falcon 9")
        )
        data = lw.illustrate_ascent(
            veh_name, site.lat_deg, site.lon_deg, site.alt_km,
            win_rec["utc"].replace(" UTC", ""),
            self.lw_hp.value(), self.lw_ha.value(), self.lw_inc.value(), self.lw_raan.value(),
            node=win_rec["node"], n_samples=320, coast_s=240.0,
        )
        self._ascent_data = data
        self.lw_slider.blockSignals(True)
        self.lw_slider.setRange(0, len(data["t_s"]) - 1)
        self.lw_slider.setValue(min(85, len(data["t_s"]) - 1))  # show dynamic mid-ascent frame initially!
        self.lw_slider.blockSignals(False)
        self._build_ascent_scene(data)
        self._plot_ascent_telemetry(data)
        self._set_ascent_frame(self.lw_slider.value())

    def _build_ascent_scene(self, d: dict):
        R_E = lw.R_EARTH
        sc = self.ascent_scene
        sc.begin(extent=1.65, grid=False, stars=True)
        # Textured Earth rotated by GMST so the launch site sits on its true continent!
        gmst_deg = math.degrees(d["gmst0_rad"])
        self._ascent_gmst0_deg = gmst_deg
        self._ascent_earth = sc.body("EARTH", [0, 0, 0], 1.0, (76, 138, 222), spin_deg=gmst_deg)

        # Target orbital plane ring (in Earth radii)
        orb_re = d["target_orbit_eci_km"] / R_E
        # Clip distant apogee for GTO/TLI so globe & ascent remain clear
        orb_norm = np.linalg.norm(orb_re, axis=1)
        vis_orb = orb_re[orb_norm <= 4.5]
        if len(vis_orb) > 2:
            sc.line(vis_orb, (72, 220, 155), 1.6, 0.72)

        # Powered ascent trajectory: Stage 1 (fiery amber) + Stage 2 (electric cyan) + Coast (emerald)
        r_re = d["r_eci_km"] / R_E
        i_meco = int(np.argmin(np.abs(d["t_s"] - d["t_meco"])))
        i_seco = d["n_pow"] - 1
        sc.line(r_re[: i_meco + 1], (255, 165, 55), 3.4, 1.0)
        sc.line(r_re[i_meco: i_seco + 1], (88, 215, 255), 3.2, 1.0)
        if i_seco < len(r_re) - 1:
            sc.line(r_re[i_seco:], (95, 238, 155), 2.8, 0.95)

        for ev in d["events"]:
            if ev["name"] in ("First stage ends", "Orbit"):
                pos = ev["r_eci_km"] / R_E
                col = (95, 240, 165) if ev["name"] == "Orbit" else (255, 185, 70)
                sc.points(pos, col, 9.0)
                sc.label(pos * 1.03, ev["name"], col)

        # Local horizon compass ring at the launch pad (t=0)
        p0 = d["pad_eci_km"][0] / R_E
        u0 = p0 / np.linalg.norm(p0)
        e_e = np.cross(np.array([0.0, 0.0, 1.0]), u0)
        e_e = e_e / max(float(np.linalg.norm(e_e)), 1e-9)
        e_n = np.cross(u0, e_e)
        th_c = np.linspace(0.0, 2.0 * np.pi, 73)
        ring = p0[None, :] * 1.003 + 0.085 * (np.cos(th_c)[:, None] * e_e + np.sin(th_c)[:, None] * e_n)
        sc.line(ring, (255, 220, 95), 1.4, 0.75)
        sc.label(p0 * 1.005 + 0.105 * e_n, "N", (255, 225, 110))
        sc.label(p0 * 1.005 + 0.105 * e_e, "E", (255, 225, 110))

        # Proper 3D Launch Pad & NASA Mobile Launcher Tower anchored flush on Earth's surface!
        self._ascent_pad_3d = GLEarthLaunchPadItem(scale_re=0.028)
        self._ascent_pad_3d.set_pad_pose(p0, u0, e_e, e_n)
        sc.addItem(self._ascent_pad_3d)
        self._ascent_pad_dot = sc.points(p0 * 1.002, (255, 230, 80), 8.0)
        self._ascent_sight_line = sc.line(np.vstack([p0 * 1.003, r_re[1]]), (255, 110, 215), 2.0, 0.85)

        # Selected 3D Launch Vehicle model!
        sp = lv.LAUNCH_VEHICLE_SPECS.get(d["vehicle_name"]) or next(iter(lv.LAUNCH_VEHICLE_SPECS.values()))
        self._ascent_rocket = GLLaunchVehicleItem(
            sp.name, height_m=sp.height_m, fairing_diam_m=sp.fairing_diam_m,
            fairing_total_h_m=sp.fairing_total_h_m, fairing_cyl_h_m=sp.fairing_cyl_h_m,
            cutaway=False,
        )
        sc.addItem(self._ascent_rocket)
        sc.set_legend([
            ((255, 165, 55), "First stage"), ((88, 215, 255), "Second stage"),
            ((72, 220, 155), f"Target orbit, {d['target_inc_deg']:.1f}°, Ω = {d['target_raan_deg']:.0f}°"),
            ((255, 110, 215), "Line of sight from the pad"),
        ])

    def _plot_ascent_telemetry(self, d: dict):
        t = d["t_s"]
        for p, rows in ((self.lw_azel_plot, (("az_deg", "azimuth", (88, 210, 255)), ("el_deg", "elevation from the pad", (255, 190, 72)))),
                        (self.lw_altv_plot, (("alt_km", "altitude", (95, 235, 155)), ("range_km", "distance from the pad", (255, 130, 140))))):
            p.clear()
            p.setTitle(" and ".join(f"<span style='color:rgb{c}'>{name}</span>" for _k, name, c in rows))      # in place of a legend
            for key, _name, color in rows:
                p.plot(t, d[key], pen=pen(color, 2.2))
            for at, color in ((d["t_meco"], (255, 140, 80)), (d["t_seco"], (95, 235, 155))):
                p.addItem(pg.InfiniteLine(at, angle=90, pen=pen(color, 1.0, "dash")))

    def _set_ascent_frame(self, idx: int):
        d = self._ascent_data
        if d is None or self._ascent_rocket is None:
            return
        idx = int(np.clip(idx, 0, len(d["t_s"]) - 1))
        R_E = lw.R_EARTH
        pos = d["r_eci_km"][idx] / R_E
        pad = d["pad_eci_km"][idx] / R_E
        u_dir = d["u_nose_eci"][idx]
        tk = float(d["t_s"][idx])
        alt_km = float(d["alt_km"][idx])
        el_deg = float(d["el_deg"][idx])
        powered = tk <= d["t_seco"] and not (d["t_meco"] <= tk <= d["t_meco"] + 4.0)
        # Smoothly ramp exhaust plume from tiny flame-trench ignition -> full supersonic plume once clear of pad!
        plume_ramp = float(np.clip((tk - 2.0) / 14.0, 0.04, 1.0)) if tk > 1.0 else 0.02
        plume = ((1.05 if tk < d["t_meco"] else 0.68) * plume_ramp) if powered else 0.0
        # Visual scale so the 3D rocket is crisp and recognizable next to Earth & the Mobile Launcher
        sp = lv.LAUNCH_VEHICLE_SPECS.get(d["vehicle_name"])
        h_m = sp.height_m if sp else 70.0
        vis_scale = 0.068 / max(h_m, 15.0)
        # Rotate Earth accurately underneath the ascending trajectory (sidereal rate ω_E)
        if getattr(self, "_ascent_earth", None) is not None:
            self._ascent_earth.spin_deg = getattr(self, "_ascent_gmst0_deg", 0.0) + math.degrees(7.2921159e-5 * tk)
        # Exact oblate Earth surface radius beneath rocket & pad so neither rocket nor pad ever clips underground!
        u_rad = pos / max(float(np.linalg.norm(pos)), 1e-9)
        sin_lat = float(np.clip(u_rad[2], -1.0, 1.0))
        cos_lat = math.sqrt(max(0.0, 1.0 - sin_lat * sin_lat))
        r_surf_re = 1.0 / math.sqrt(cos_lat * cos_lat + (sin_lat / (1.0 - 0.0033528)) ** 2)
        # Keep rocket tail strictly ON TOP of launch pad deck at liftoff, rising cleanly into space
        pad_deck_h = 0.0038
        r_vis = max(float(np.linalg.norm(pos)), r_surf_re) + pad_deck_h
        pos_vis = u_rad * r_vis

        # Update 3D Launch Pad & Mobile Launcher Tower on Earth's rotating surface
        u_pad = pad / max(float(np.linalg.norm(pad)), 1e-9)
        sp_lat = float(np.clip(u_pad[2], -1.0, 1.0))
        cp_lat = math.sqrt(max(0.0, 1.0 - sp_lat * sp_lat))
        r_pad_surf = 1.0 / math.sqrt(cp_lat * cp_lat + (sp_lat / (1.0 - 0.0033528)) ** 2)
        pad_surf = u_pad * r_pad_surf
        if getattr(self, "_ascent_pad_3d", None) is not None:
            self._ascent_pad_3d.set_pad_pose(pad_surf, u_pad)

        # the spacecraft shows once the fairing is off
        self._ascent_rocket.cutaway = bool(tk > d["t_meco"] + 35.0)
        self._ascent_rocket.set_flight_pose(pos_vis, u_dir, scale=vis_scale, plume=plume)
        if self._ascent_pad_dot is not None:
            self._ascent_pad_dot.setData(pos=(pad_surf * 1.003)[None])
        if self._ascent_sight_line is not None:
            # Only draw Pad -> Rocket sight-line when strictly above horizon (never slices through Earth!)
            if el_deg > 2.0 and tk > 3.0:
                self._ascent_sight_line.setVisible(True)
                self._ascent_sight_line.setData(pos=np.vstack([pad_surf + u_pad * 0.005, pos_vis]))
            else:
                self._ascent_sight_line.setVisible(False)

        # Camera modes — cinematic side-horizon view strictly OUTSIDE Earth looking across the pad & curved limb!
        cam = self.lw_cam.currentIndex()
        az_out = math.degrees(math.atan2(u_rad[1], u_rad[0])) + 52.0
        el_out = float(np.clip(math.degrees(math.asin(sin_lat)) + 6.0, -68.0, 68.0))
        if cam == 0:  # Chase Rocket (side-horizon view strictly outside Earth!)
            self.ascent_scene.opts["center"] = pg.Vector(float(pos_vis[0]), float(pos_vis[1]), float(pos_vis[2]))
            self.ascent_scene.setCameraPosition(distance=0.34 if alt_km < 25.0 else 0.48, elevation=el_out, azimuth=az_out)
        elif cam == 1:  # Launch Pad View
            mid = 0.5 * (pad_surf + pos_vis)
            self.ascent_scene.opts["center"] = pg.Vector(float(mid[0]), float(mid[1]), float(mid[2]))
            self.ascent_scene.setCameraPosition(
                distance=max(0.28, float(np.linalg.norm(pos_vis - pad_surf)) * 1.9),
                elevation=el_out,
                azimuth=az_out,
            )
        else:  # Orbital Globe
            self.ascent_scene.opts["center"] = pg.Vector(0.0, 0.0, 0.0)
            self.ascent_scene.setCameraPosition(distance=3.3, elevation=el_out, azimuth=az_out)

        mm, ss = divmod(int(round(tk)), 60)
        self.lw_time_lbl.setText(f"T+{mm:02d}:{ss:02d}")
        self.ascent_scene.set_hud(
            f"{d['vehicle_name'].split('(')[0].strip()}, {d['phases'][idx].lower()}, T+{mm:02d}:{ss:02d}\n"
            f"altitude {d['alt_km'][idx]:.0f} km; from the pad: azimuth {d['az_deg'][idx]:.1f}°, elevation {d['el_deg'][idx]:.1f}°, {d['range_km'][idx]:,.0f} km\n"
            "The climb is an illustration with assumed stage times, not a simulation of this rocket.")
        self.ascent_scene.update()

    def _toggle_ascent_play(self, on: bool):
        if on:
            self.lw_play.setText("❚❚ Pause")
            self._ascent_timer.start()
        else:
            self.lw_play.setText("▶ Play")
            self._ascent_timer.stop()

    def _tick_ascent(self):
        if not self.isVisible() or self._ascent_data is None:
            return
        nxt = self.lw_slider.value() + int(self.lw_speed.currentData() or 3)
        if nxt > self.lw_slider.maximum():
            nxt = 0
        self.lw_slider.setValue(nxt)
