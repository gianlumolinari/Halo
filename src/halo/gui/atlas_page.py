"""Solar System atlas: a body in 3D, its orbit and data, and the way to a design page or to the missions that went there."""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .. import constants as C
from ..atlas_data import (
    _AU, _PARENT_COLOR, _PARENT_GM, _PARENT_RADIUS, ATLAS_BODIES, ATLAS_BY_KEY, ATLAS_CATEGORIES, AtlasBody, _kepler_orbit_points,
)
from .common import Page, _button
from .live_system import YEARS, LiveSystem
from .missions_page import at_body
from .oterma_tab import OtermaTab
from .planets import GLMinorBodyItem, GLPlanetItem
from .stage import SceneWithBar
from .theme import KpiStrip, tokens
from .views import Scene3D, Table, pen, plot2d


class SolarSystemAtlasPage(Page):
    title = "Solar System atlas"
    summary = (
        "Planets, moons, asteroids and comets in 3D with their orbits and data. "
        "Design a mission to any of them."
    )

    def __init__(self, win):
        super().__init__(win, controls_width=(300, 380))
        self._current: AtlasBody = ATLAS_BY_KEY["earth"]
        self._model_item = None
        self._companion_item = None
        self._spin_deg = 22.0
        self._filtered: list[AtlasBody] = list(ATLAS_BODIES)

        # ---- Left Navigator ----
        self.search_ed = QtWidgets.QLineEdit()
        self.search_ed.setPlaceholderText("Find a body")
        self.search_ed.textChanged.connect(self._rebuild_list)

        self.cat_cb = QtWidgets.QComboBox()
        self.cat_cb.addItems(ATLAS_CATEGORIES)
        self.cat_cb.currentIndexChanged.connect(self._rebuild_list)

        self.body_list = QtWidgets.QListWidget()
        self.body_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.body_list.setAlternatingRowColors(True)
        self.body_list.setMinimumHeight(340)
        self.body_list.currentRowChanged.connect(self._on_list_row)

        self.btn_mission = _button("Design a mission to this body", primary=True)
        self.btn_mission.clicked.connect(self.open_in_designer)
        self.btn_flown = _button("Missions that went there")
        self.btn_flown.clicked.connect(self.open_missions)
        self.btn_copy = _button("Copy orbital elements")
        self.btn_copy.clicked.connect(self.copy_elements)

        self.form.addWidget(self.search_ed)
        self.form.addWidget(self.cat_cb)
        self.form.addWidget(self.body_list, 50)
        self.form.addWidget(self.btn_mission)
        self.form.addWidget(self.btn_flown)
        self.form.addWidget(self.btn_copy)
        self.finish()

        # ---- Right Pane: Header + KPIs + 3 rich tabs ----
        top = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(2)
        self.kpis = KpiStrip()
        self.kpis.set_metrics([
            ("Mean radius", "—"),
            ("Surface gravity", "—"),
            ("Escape speed", "—"),
            ("Orbital period", "—"),
            ("Rotation", "—"),
            ("Density", "—"),
        ])
        tv.addWidget(self.kpis)
        self.right.insertWidget(0, top)

        # Tab 1: 3D Studio Model
        self.phase_sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.phase_sl.setRange(0, 180)
        self.phase_sl.setValue(32)
        self.phase_sl.setFixedWidth(130)
        self.phase_sl.valueChanged.connect(self._on_phase_changed)
        self.phase_lbl = QtWidgets.QLabel("32°")
        self.phase_lbl.setFixedWidth(34)
        self.chk_spin = QtWidgets.QCheckBox("Auto-spin")
        self.chk_spin.setChecked(True)
        self.chk_spin.toggled.connect(self._toggle_spin)
        self.chk_scale = QtWidgets.QCheckBox("Compare scale")
        self.chk_scale.toggled.connect(self._draw_3d)
        self.chk_extra = QtWidgets.QCheckBox("Coma / rings / companion")
        self.chk_extra.setChecked(True)
        self.chk_extra.toggled.connect(self._draw_3d)
        self.scene3d = Scene3D()
        tab_3d = SceneWithBar(self.scene3d, [(w, 0) for w in (QtWidgets.QLabel("Sun phase"), self.phase_sl, self.phase_lbl,
                                                             self.chk_spin, self.chk_scale, self.chk_extra)])

        self._spin_timer = QtCore.QTimer(self)
        self._spin_timer.setInterval(40)
        self._spin_timer.timeout.connect(self._step_spin)

        # Tab 2: Orbit & Classical Elements
        tab_orb = QtWidgets.QWidget()
        vo = QtWidgets.QVBoxLayout(tab_orb)
        vo.setContentsMargins(0, 4, 0, 0)
        vo.setSpacing(4)
        obar = QtWidgets.QHBoxLayout()
        obar.addWidget(QtWidgets.QLabel("Orbit projection:"))
        self.orb_proj_cb = QtWidgets.QComboBox()
        self.orb_proj_cb.addItems(["Top-down (X–Y)", "Edge-on (X–Z, inclination)"])
        self.orb_proj_cb.currentIndexChanged.connect(self._draw_orbit)
        obar.addWidget(self.orb_proj_cb)
        obar.addStretch(1)
        vo.addLayout(obar)

        orb_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        orb_top = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.orbit_scene3d = Scene3D()
        self.orbit_plot = plot2d("Orbit projection", "x", "y", equal=True)
        self.orbit_plot.addLegend(offset=(-12, 12))
        orb_top.addWidget(self.orbit_scene3d)
        orb_top.addWidget(self.orbit_plot)
        orb_top.setSizes([640, 360])

        bot_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.vel_plot = plot2d("Orbital speed vs true anomaly (vis-viva)", "True anomaly ν [deg]", "Speed [km/s]")
        self.elem_table = Table(["Orbital / Physical Parameter", "Value", "Notes"])
        bot_split.addWidget(self.vel_plot)
        bot_split.addWidget(self.elem_table)
        bot_split.setSizes([420, 440])

        orb_split.addWidget(orb_top)
        orb_split.addWidget(bot_split)
        orb_split.setSizes([440, 220])
        vo.addWidget(orb_split, 1)

        # Tab 3: Composition, Missions & Fun Facts
        tab_info = QtWidgets.QWidget()
        vi = QtWidgets.QHBoxLayout(tab_info)
        vi.setContentsMargins(0, 4, 0, 0)
        vi.setSpacing(8)
        self.comp_plot = plot2d("Composition Breakdown", "Share [%]", "")
        self.comp_plot.setMinimumWidth(340)
        self.dossier = QtWidgets.QTextBrowser()
        self.dossier.setOpenExternalLinks(True)
        info_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        info_split.addWidget(self.comp_plot)
        info_split.addWidget(self.dossier)
        info_split.setSizes([380, 560])
        vi.addWidget(info_split, 1)

        self.tabs.addTab(tab_3d, "Body")
        self.sky = LiveSystem()
        self.sky.moved.connect(self._live_moved)
        self.tabs.addTab(self.sky, "Where it is now")
        self.tabs.addTab(tab_orb, "Orbit")
        self.tabs.addTab(tab_info, "Facts")
        self.past_jupiter = OtermaTab(self)                    # only for this comet
        self.tabs.addTab(self.past_jupiter, "Past Jupiter")

        self.tabs.currentChanged.connect(lambda *_: self._live_body() if self.tabs.shown() is self.sky and self._small() else None)
        self._rebuild_list()
        self.select_body("saturn")

    def showEvent(self, e):
        super().showEvent(e)
        if self.chk_spin.isChecked():
            self._spin_timer.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self._spin_timer.stop()

    def _toggle_spin(self, on: bool):
        if on and self.isVisible():
            self._spin_timer.start()
        else:
            self._spin_timer.stop()

    def _step_spin(self):
        if not self.isVisible() or self.tabs.currentIndex() != 0:
            return
        b = self._current
        step = -0.65 if b.rot_hr < 0 else 0.65
        self._spin_deg = (self._spin_deg + step) % 360.0
        if self._model_item is not None and hasattr(self._model_item, "spin_deg"):
            self._model_item.spin_deg = self._spin_deg
            self.scene3d.update()

    def _rebuild_list(self):
        q = self.search_ed.text().strip().lower()
        cat = self.cat_cb.currentText()
        self._filtered = []
        self.body_list.blockSignals(True)
        self.body_list.clear()
        for b in ATLAS_BODIES:
            if cat != "All bodies" and b.category != cat:
                continue
            if q and q not in b.name.lower() and q not in b.kind.lower() and q not in b.parent.lower() and q not in b.key:
                continue
            self._filtered.append(b)
            item = QtWidgets.QListWidgetItem(b.name)
            item.setToolTip(b.kind)
            item.setData(QtCore.Qt.UserRole, b.key)
            self.body_list.addItem(item)
        self.body_list.blockSignals(False)
        # Re-select current if still visible
        for idx, b in enumerate(self._filtered):
            if b.key == self._current.key:
                self.body_list.blockSignals(True)
                self.body_list.setCurrentRow(idx)
                self.body_list.blockSignals(False)
                break

    def _on_list_row(self, row: int):
        if 0 <= row < len(self._filtered):
            self.select_body(self._filtered[row].key)

    def open_missions(self):
        p = self.win.page["MissionsPage"]
        self.win.show_page(p)
        p.show_body(self._current.key)

    def _small(self):
        return self._current.parent == "Sun" and self._current.key.upper() not in YEARS

    def result_rows(self):
        return self.sky.rows() if self.tabs.shown() is self.sky else None

    def _live_moved(self):
        if self.tabs.shown() is self.sky:
            self.stage.facts.set_rows(self.sky.rows())

    def _live_body(self):
        """The body chosen in the list, in the view of the whole system. A moon is marked by its planet."""
        b = self._current
        if b.key == "sun":
            self.sky.choose(None)
        elif b.key == "moon":
            self.sky.choose("MOON")
        elif b.key.upper() in YEARS:
            self.sky.choose(b.key.upper())
        elif b.parent != "Sun":
            self.sky.choose(b.parent.upper() if b.parent.upper() in YEARS else None)
        elif self.sky.isVisible():
            from .. import route
            des = route.to_body(b.key).target
            if not des or b.e >= 1.0:
                self.sky.choose(None)
                self.win.status.setText(f"{b.name}: its elements do not give a closed orbit, so it is not shown")
                return

            def done(r, key=b.key):
                if self._current.key == key:
                    self.sky.choose(None, r)
            self.run("small_body_elements", done, guard=lambda: self._current.key, designation=des, label=b.name)

    def selection(self):
        return self._current.key if self._current else None

    def restore_selection(self, value):
        if value in ATLAS_BY_KEY:
            self.select_body(value)

    def select_body(self, key: str):
        b = ATLAS_BY_KEY.get(key.lower())
        if b is None:
            return
        self._current = b
        # Sync selection in list widget
        for idx, cand in enumerate(self._filtered):
            if cand.key == b.key:
                self.body_list.blockSignals(True)
                self.body_list.setCurrentRow(idx)
                self.body_list.blockSignals(False)
                break
        # Update Header & KPIs
        r_m = b.radius_km * 1000.0
        g_ms2 = (b.gm_km3s2 * 1e9) / max(r_m * r_m, 1.0)
        v_esc_kms = math.sqrt(max(2.0 * b.gm_km3s2 / max(b.radius_km, 1e-6), 0.0))
        if b.radius_km >= 100.0:
            rad_s = f"{b.radius_km:,.1f} km"
        elif b.radius_km >= 1.0:
            rad_s = f"{b.radius_km:.2f} km"
        else:
            rad_s = f"{b.radius_km * 1000.0:,.0f} m"
        if g_ms2 >= 0.01:
            g_s = f"{g_ms2:.2f} m/s²"
        elif g_ms2 >= 1e-5:
            g_s = f"{g_ms2 * 1e3:.2f} mm/s²"
        else:
            g_s = f"{g_ms2 * 1e6:.1f} µm/s²"
        if v_esc_kms >= 0.1:
            vesc_s = f"{v_esc_kms:.2f} km/s"
        elif v_esc_kms >= 1e-4:
            vesc_s = f"{v_esc_kms * 1e3:.2f} m/s"
        else:
            vesc_s = f"{v_esc_kms * 1e5:.1f} cm/s"
        if b.e >= 1.0:
            per_s = "Unbound (Hyperbolic)"
        elif b.period_days <= 0.0:
            per_s = "~230 Myr (Galactic)"
        elif b.period_days >= 730.0:
            per_s = f"{b.period_days / 365.25:.2f} yr"
        elif b.period_days >= 2.0:
            per_s = f"{b.period_days:.2f} d"
        else:
            per_s = f"{b.period_days * 24.0:.2f} h"
        rot_s = f"{abs(b.rot_hr):.2f} h" + (" (retro)" if b.rot_hr < 0 else "")
        if b.rot_hr == 0.0:
            rot_s = "unknown"
        elif abs(b.rot_hr) >= 120.0:
            rot_s = f"{abs(b.rot_hr) / 24.0:.1f} d" + (" (retro)" if b.rot_hr < 0 else "")

        self.note(f"{b.name} · {b.kind}")
        self.kpis.set_metrics([
            ("Equatorial radius" if b.key in ("jupiter", "saturn", "uranus", "neptune") else "Mean radius", rad_s),
            ("Surface gravity", g_s),
            ("Escape speed", vesc_s),
            ("Orbital period", per_s),
            ("Rotation", rot_s),
            ("Density", f"{b.density_gcm3:.2f} g/cm³"),
        ])

        # Context-aware extra toggle text
        if b.key == "67p":
            self.chk_extra.setText("Show coma && dual tails")
            self.chk_extra.setEnabled(True)
        elif b.key == "didymos":
            self.chk_extra.setText("Show Dimorphos moonlet")
            self.chk_extra.setEnabled(True)
        elif b.key == "saturn":
            self.chk_extra.setText("Show Saturn rings")
            self.chk_extra.setEnabled(True)
        else:
            self.chk_extra.setText("Extra features (rings/tails)")
            self.chk_extra.setEnabled(False)

        i, comet = self.tabs.indexOf(self.past_jupiter), b.key == "oterma"
        if i >= 0:
            if not comet and self.tabs.currentIndex() == i:
                self.tabs.setCurrentIndex(0)
            self.tabs.setTabVisible(i, comet)
        self._draw_3d()
        self._draw_orbit()
        self._draw_composition_and_dossier()
        self._live_body()
        n = len(at_body(b.key))
        self.btn_flown.setEnabled(n > 0)
        self.btn_flown.setText("No missions here yet" if n == 0 else "The mission that went there" if n == 1 else f"The {n} missions that went there")

    def _sun_dir(self) -> tuple[float, float, float]:
        ang = math.radians(self.phase_sl.value())
        # Phase 0° = full front-lit along camera view (-Y -> +Y); 90° = quarter; 180° = crescent backlit
        return (math.sin(ang), -math.cos(ang), 0.24)

    def _on_phase_changed(self, val: int):
        self.phase_lbl.setText(f"{val}°")
        sd = self._sun_dir()
        for it in (self._model_item, self._companion_item):
            if it is not None and hasattr(it, "sun_dir"):
                it.sun_dir = np.asarray(sd, float)
                it.sun_dir /= max(float(np.linalg.norm(it.sun_dir)), 1e-9)
        self.scene3d.update()

    def _draw_3d(self):
        b = self._current
        sd = self._sun_dir()
        self._model_item = None
        self._companion_item = None
        extent = 2.6 if (b.key == "saturn" and self.chk_extra.isChecked()) else 1.8
        self.scene3d.begin(extent=extent, grid=False, stars=True, sun_dir=sd)

        if b.render_kind == "planet":
            rings = True if (b.key == "saturn" and self.chk_extra.isChecked()) else (False if b.key == "saturn" else None)
            it = GLPlanetItem(
                body=b.key, radius=1.0, sun_dir=sd, spin_deg=self._spin_deg,
                rows=52, cols=84, rings=rings,
            )
            self.scene3d.addItem(it)
            self._model_item = it
        else:
            is_comet = (b.category == "Comets") or b.key in ("67p", "chiron", "29p", "borisov", "3i_atlas")
            show_coma = is_comet and self.chk_extra.isChecked()
            it = GLMinorBodyItem(
                name=b.key, radius=1.0, sun_dir=sd, spin_deg=self._spin_deg,
                show_coma=show_coma,
            )
            self.scene3d.addItem(it)
            self._model_item = it
            # Ringed minor bodies: 10199 Chariklo (twin rings), 2060 Chiron, Haumea, Quaoar!
            if b.key in ("chariklo", "chiron", "haumea", "quaoar") and self.chk_extra.isChecked():
                th = np.linspace(0.0, 2.0 * math.pi, 140)
                ring_specs = {
                    "chariklo": [(2.65, (195, 224, 255), "Oiapoque Ring (391 km)"), (2.92, (165, 204, 245), "Chuí Ring (405 km)")],
                    "chiron": [(2.55, (175, 212, 248), "Chiron Ring Arc (~324 km)")],
                    "haumea": [(2.75, (185, 228, 255), "Haumea 3:1 Ring (2,287 km)")],
                    "quaoar": [(3.20, (170, 220, 255), "Beyond-Roche Ring (7.4 R)")],
                }[b.key]
                for rr, rcol, rlbl in ring_specs:
                    r_pts = np.column_stack([rr * np.cos(th), rr * np.sin(th), 0.14 * rr * np.sin(th)])
                    self.scene3d.line(r_pts, rcol, width=2.4, alpha=0.82)
                self.scene3d.label([ring_specs[0][0], 0.0, 0.35], ring_specs[0][2], (195, 232, 255), font_size=10)
                extent = max(extent, ring_specs[-1][0] + 0.5)
            # Binary companions: Didymos-Dimorphos, Patroclus-Menoetius, Eurybates-Queta!
            if b.key in ("didymos", "patroclus", "eurybates") and self.chk_extra.isChecked():
                comp_cfg = {
                    "didymos": ("dimorphos", 0.205, 2.55, "Dimorphos\n(Ø 160 m)"),
                    "patroclus": ("patroclus", 0.90, 2.95, "Menoetius\n(Ø 105 km)"),
                    "eurybates": ("eurybates", 0.14, 2.45, "Queta\n(Ø 1 km)"),
                }[b.key]
                comp = GLMinorBodyItem(
                    name=comp_cfg[0], radius=comp_cfg[1], sun_dir=sd, spin_deg=self._spin_deg * 0.5,
                )
                comp.translate(comp_cfg[2], 0.35, 0.08)
                self.scene3d.addItem(comp)
                self._companion_item = comp
                th = np.linspace(0, 2 * math.pi, 96)
                ring = np.column_stack([comp_cfg[2] * np.cos(th), comp_cfg[2] * np.sin(th), np.zeros_like(th)])
                self.scene3d.line(ring, (110, 195, 255), 1.4, alpha=0.55)
                self.scene3d.label([comp_cfg[2], 0.35, comp_cfg[1] + 0.32], comp_cfg[3], (140, 215, 255))

        # Optional scale comparison (compare body radius against Earth, Moon, or 1 km reference)
        if self.chk_scale.isChecked() and b.key not in ("sun",):
            if b.radius_km >= 1800.0:
                ref_key, ref_name, ref_r = "earth", "Earth (R=6,378 km)", C.RADIUS["EARTH"]
            elif b.radius_km >= 120.0:
                ref_key, ref_name, ref_r = "moon", "Moon (R=1,737 km)", C.RADIUS["MOON"]
            else:
                ref_key, ref_name, ref_r = None, None, None
            if ref_key is not None and ref_key != b.key:
                ratio = float(np.clip(ref_r / max(b.radius_km, 1e-3), 0.08, 2.4))
                sep = 1.45 + ratio + (1.1 if b.key == "saturn" else 0.0)
                ref_it = GLPlanetItem(body=ref_key, radius=ratio, sun_dir=sd, spin_deg=15.0, rows=36, cols=56)
                ref_it.translate(sep, 0.0, 0.0)
                self.scene3d.addItem(ref_it)
                self.scene3d.label([sep, 0.0, ratio + 0.25], f"Scale ref:\n{ref_name}", (175, 215, 255))
                extent = max(extent, sep + ratio + 0.6)

        cam_dist = 6.4 if (b.key in ("saturn", "chariklo", "chiron", "haumea", "quaoar") and self.chk_extra.isChecked()) else (
            5.4 if (b.key in ("didymos", "patroclus", "eurybates") and self.chk_extra.isChecked()) else (
                4.6 if ((b.category == "Comets" or b.key in ("67p", "borisov", "3i_atlas", "29p")) and self.chk_extra.isChecked()) else 3.55
            )
        )
        if self.chk_scale.isChecked():
            cam_dist = max(cam_dist, extent * 1.95)
        self.scene3d.opts["center"] = pg.Vector(0.0, 0.0, 0.0)
        elev = 23 if b.key == "saturn" else 18
        self.scene3d.setCameraPosition(distance=cam_dist, elevation=elev, azimuth=-62)

        diam_s = f"{2 * b.radius_km:,.1f} km" if b.radius_km >= 1.0 else f"{2 * b.radius_km * 1000.0:,.0f} m"
        self.scene3d.set_hud(
            f"{b.name}  ·  Ø {diam_s}  ·  Obliquity {b.obliquity_deg:.1f}°  ·  Albedo {b.albedo:.2f}\n"
            f"3D Source: {b.provenance}  |  Sun phase: {self.phase_sl.value()}°"
        )

    def _draw_orbit(self):
        b = self._current
        self.orbit_plot.clear()
        self.vel_plot.clear()
        is_xz = (self.orb_proj_cb.currentIndex() == 1)
        ax_x, ax_y = (0, 2) if is_xz else (0, 1)
        ax_lbl = ("x", "z") if is_xz else ("x", "y")

        if b.a_km == 0.0 or b.parent not in _PARENT_GM:
            self.orbit_scene3d.begin(extent=2.0, grid=True, stars=True)
            self.orbit_scene3d.sphere((0.0, 0.0, 0.0), 0.32, body="sun")
            self.orbit_scene3d.set_hud("Sun — Orbits Milky Way Galactic Center (~26,000 ly, ~230 Myr)")
            self.orbit_plot.getPlotItem().setTitle("Sun — Orbits the Milky Way Galactic Center (~26,000 ly, 230 Myr)")
            self.orbit_plot.plot([0], [0], pen=None, symbol="o", symbolSize=24, symbolBrush=(255, 212, 96))
            self.vel_plot.getPlotItem().setTitle("Galactic orbital speed ≈ 220 km/s around Sagittarius A*")
            self.elem_table.fill([
                ["Central body", "Milky Way Galaxy", "Orion–Cygnus Arm (~8.1 kpc from center)"],
                ["Galactic orbital speed", "~220 km/s", "Period ~225–250 million years"],
                ["Gravitational parameter μ", f"{b.gm_km3s2:,.3f} km³/s²", "DE440 standard"],
                ["Equatorial radius", f"{b.radius_km:,.1f} km", "109 × Earth radius"],
                ["Mean bulk density", f"{b.density_gcm3:.3f} g/cm³", "Plasma (H / He)"],
                ["Surface escape speed", "617.5 km/s", "At photosphere"],
            ])
            return

        mu_p = _PARENT_GM[b.parent]
        mu = mu_p + b.gm_km3s2                                # the relative motion has the mass of both bodies
        use_au = (b.parent == "Sun")
        unit = "AU" if use_au else ("km" if b.a_km < 5000.0 else "10³ km")
        times = "× " if unit.startswith("10") else ""
        scale = _AU if use_au else (1.0 if b.a_km < 5000.0 else 1000.0)

        pi = self.orbit_plot.getPlotItem()
        pi.setLabel("bottom", f"{ax_lbl[0]} [{unit}]")
        pi.setLabel("left", f"{ax_lbl[1]} [{unit}]")
        pi.setTitle(f"Orbit about {b.parent}", color=(215, 222, 234), size="10pt")

        is_hyp = (b.e >= 1.0) or (b.a_km < 0.0)
        if is_hyp:
            a_abs_km = abs(b.a_km)
            r_p_km = a_abs_km * (b.e - 1.0)
            r_a_km = max(10.0 * _AU, 6.0 * r_p_km)
        else:
            r_a_km = b.a_km * (1.0 + b.e)
            r_p_km = b.a_km * (1.0 - b.e)
        siblings = [s for s in ATLAS_BODIES if s.parent == b.parent and s.key != b.key and s.a_km > 0.0 and s.e < 1.0]
        shown_refs = 0
        for s in siblings:
            if s.category not in ("Sun & Planets", "Planetary Moons") and b.category != s.category:
                continue
            if s.category in ("Asteroids & NEOs", "Comets", "Trojans & Co-Orbitals", "Centaurs", "Interstellar Objects"):
                continue
            if 0.14 * r_a_km <= s.a_km <= 1.65 * r_a_km or (b.parent == "Sun" and s.key in ("earth", "mars", "jupiter") and s.a_km <= 1.75 * r_a_km):
                pts_s, _, _ = _kepler_orbit_points(s.a_km / scale, s.e, s.inc_deg, s.raan_deg, s.argp_deg, n=140)
                self.orbit_plot.plot(
                    pts_s[:, ax_x], pts_s[:, ax_y],
                    pen=pen((105, 122, 148), 1.1, "dash"),
                    name=f"{s.name} (ref)" if shown_refs < 4 else None,
                )
                shown_refs += 1

        # Draw this body's true conic orbit (elliptic OR hyperbolic interstellar!)
        pts, nu, r_vals = _kepler_orbit_points(b.a_km / scale, b.e, b.inc_deg, b.raan_deg, b.argp_deg, n=260)
        orb_col = (255, 118, 224) if is_hyp else (86, 212, 255)
        self.orbit_plot.plot(pts[:, ax_x], pts[:, ax_y], pen=pen(orb_col, 2.8), name=b.name)

        # For Trojans & Co-Orbitals: highlight the equilateral L4 (+60°) & L5 (−60°) tadpole zones!
        if b.category == "Trojans & Co-Orbitals":
            host_a = 5.2034 if b.a_km / _AU > 3.0 and b.a_km / _AU < 10.0 else (30.07 if b.a_km / _AU > 15.0 else (1.5237 if b.a_km / _AU > 1.2 else 1.0))
            for ang_d, lbl_l in ((60.0, "L4 (+60°)"), (-60.0, "L5 (−60°)")):
                lx, ly = host_a * math.cos(math.radians(ang_d)), host_a * math.sin(math.radians(ang_d))
                if not is_xz:
                    self.orbit_plot.plot([lx], [ly], pen=None, symbol="+", symbolSize=12, symbolPen=pen((255, 130, 210), 2.0), name=lbl_l)

        # ---- Interactive 3D Orbit Scene
        max_r = float(np.max(np.linalg.norm(pts, axis=1)))
        self.orbit_scene3d.begin(extent=max(max_r * 1.15, 0.5), grid=True, stars=True)
        parent_key = b.parent.lower()
        r_parent_vis = max_r * (0.095 if parent_key == "sun" else 0.12)
        if b.parent != "Sun" and _PARENT_RADIUS.get(b.parent, 0.0) > 0:
            r_true = _PARENT_RADIUS[b.parent] / scale
            r_parent_vis = float(np.clip(r_true, max_r * 0.06, max_r * 0.24))
        self.orbit_scene3d.sphere((0.0, 0.0, 0.0), r_parent_vis, body=parent_key, rings=(parent_key == "saturn"))
        self.orbit_scene3d.label([0.0, 0.0, r_parent_vis * 1.45], b.parent, (255, 226, 130), font_size=11)
        for s in siblings:
            if s.category not in ("Sun & Planets", "Planetary Moons"):
                continue
            if 0.14 * r_a_km <= s.a_km <= 1.65 * r_a_km or (b.parent == "Sun" and s.key in ("earth", "mars", "jupiter") and s.a_km <= 1.75 * r_a_km):
                pts_s3, _, _ = _kepler_orbit_points(s.a_km / scale, s.e, s.inc_deg, s.raan_deg, s.argp_deg, n=120)
                self.orbit_scene3d.line(pts_s3, (115, 145, 185), width=1.1, alpha=0.45)
                self.orbit_scene3d.label(pts_s3[len(pts_s3) // 4], s.name.split(" (")[0], (160, 185, 218), font_size=10)
        self.orbit_scene3d.line(pts, orb_col, width=2.8, alpha=0.98)
        idx_peri = int(np.argmin(r_vals))
        p_peri3 = pts[idx_peri]
        self.orbit_scene3d.points(p_peri3, (80, 232, 148), size=9)
        self.orbit_scene3d.label(p_peri3 + np.array([0, 0, max_r * 0.07]), "Periapsis", (110, 240, 165), font_size=10)
        if not is_hyp:
            p_apo3 = pts[len(pts) // 2]
            self.orbit_scene3d.line(np.vstack([p_peri3, p_apo3]), (255, 200, 95), width=1.1, alpha=0.55)
            self.orbit_scene3d.points(p_apo3, (255, 118, 96), size=9)
            self.orbit_scene3d.label(p_apo3 + np.array([0, 0, max_r * 0.07]), "Apoapsis", (255, 145, 125), font_size=10)
        idx_now = min(len(pts) - 1, idx_peri + len(pts) // 8)
        p_now = pts[idx_now]
        self.orbit_scene3d.sphere(p_now, max(max_r * 0.042, r_parent_vis * 0.28), body=b.key)
        self.orbit_scene3d.label(p_now + np.array([0, 0, max_r * 0.09]), b.name.split(" (")[0], (255, 238, 150), font_size=11)
        self.orbit_scene3d.fit(pts)
        self.orbit_scene3d.setCameraPosition(distance=max_r * 2.55, elevation=26, azimuth=38)
        self.orbit_scene3d.set_hud(
            f"3D Orbit: {b.name} around {b.parent}  |  a = {b.a_km / scale:,.4g} {times}{unit} · e = {b.e:.4f} · i = {b.inc_deg:.2f}°"
            + (" (HYPERBOLIC)" if is_hyp else "")
        )

        pcol = _PARENT_COLOR.get(b.parent, (240, 210, 100))
        self.orbit_plot.plot([0.0], [0.0], pen=None, symbol="o", symbolSize=13, symbolBrush=pcol, name=b.parent)
        p_peri = pts[idx_peri]
        self.orbit_plot.plot(
            [p_peri[ax_x]], [p_peri[ax_y]], pen=None, symbol="t", symbolSize=12,
            symbolBrush=(80, 232, 148), name=f"Periapsis ({r_p_km / scale:,.4g} {times}{unit})",
        )
        if not is_hyp:
            p_apo = pts[len(pts) // 2]
            self.orbit_plot.plot(
                [p_peri[ax_x], p_apo[ax_x]], [p_peri[ax_y], p_apo[ax_y]],
                pen=pen((255, 200, 95), 1.0, "dash"),
            )
            self.orbit_plot.plot(
                [p_apo[ax_x]], [p_apo[ax_y]], pen=None, symbol="s", symbolSize=10,
                symbolBrush=(255, 118, 96), name=f"Apoapsis ({r_a_km / scale:,.4g} {times}{unit})",
            )
        self.orbit_plot.getViewBox().autoRange(padding=0.14)

        # Vis-viva velocity profile v(ν) [km/s] — works identically for elliptic (a > 0) AND hyperbolic (a < 0)!
        r_km = r_vals * scale
        a_signed = -abs(b.a_km) if is_hyp else b.a_km
        v_kms = np.sqrt(np.maximum(mu * (2.0 / r_km - 1.0 / a_signed), 0.0))
        nu_deg = np.degrees(nu)
        self.vel_plot.plot(nu_deg, v_kms, pen=pen((255, 198, 86), 2.4))
        v_p = float(v_kms[idx_peri])
        v_inf = math.sqrt(mu / abs(a_signed)) if is_hyp else float(v_kms[len(v_kms) // 2])
        v_mean = v_inf if is_hyp else math.sqrt(mu / b.a_km)
        self.vel_plot.getPlotItem().setTitle(
            f"Hyperbolic speed v(ν): v_p = {v_p:.2f} km/s · v_∞ = {v_inf:.2f} km/s" if is_hyp
            else f"Orbital speed v(ν):  v_p = {v_p:.3f} km/s  ·  v_a = {v_inf:.3f} km/s",
            color=(215, 222, 234), size="9.5pt",
        )
        self.vel_plot.getViewBox().autoRange(padding=0.10)

        r_hill_km = abs(b.a_km) * abs(1.0 - b.e) * ((b.gm_km3s2 / max(3.0 * mu_p, 1e-18)) ** (1.0 / 3.0))
        r_p_alt = r_p_km - _PARENT_RADIUS.get(b.parent, 0.0)
        synodic_note = "Unbound interstellar hyperbola (never returns)" if is_hyp else ""
        if (not is_hyp) and b.parent == "Sun" and b.key != "earth" and abs(b.period_days - 365.256) > 1.0 and b.period_days > 0:
            t_syn = abs(1.0 / (1.0 / 365.256 - 1.0 / b.period_days))
            synodic_note = f"Synodic period w/ Earth: {t_syn:,.1f} d ({t_syn / 365.25:.2f} yr)"

        a_str = f"{a_signed / _AU:.6f} AU ({a_signed:,.0f} km)" if use_au else f"{a_signed:,.1f} km"
        rp_str = f"{r_p_km / _AU:.5f} AU" if use_au else f"{r_p_km:,.1f} km (alt {r_p_alt:,.0f} km)"
        ra_str = "∞ (Unbound Hyperbola)" if is_hyp else (f"{r_a_km / _AU:.5f} AU" if use_au else f"{r_a_km:,.1f} km")
        hill_str = f"{r_hill_km:,.0f} km ({r_hill_km / max(b.radius_km, 1e-3):.1f} R)" if r_hill_km >= 10.0 else f"{r_hill_km * 1000.0:,.1f} m"

        self.elem_table.fill([
            ["Parent body", b.parent, synodic_note or f"Central μ = {mu_p:,.4g} km³/s²"],
            ["Semi-major axis (a)", a_str, "Negative for hyperbolic e > 1" if is_hyp else "Mean orbital radius"],
            ["Eccentricity (e)", f"{b.e:.6f}", "Hyperbolic (unbound!)" if is_hyp else "0 = circular, <1 = elliptical"],
            ["Inclination (i)", f"{b.inc_deg:.3f}°", "Retrograde (> 90°)" if b.inc_deg > 90.0 else "vs Ecliptic / parent equator"],
            ["Ascending node (Ω)", f"{b.raan_deg:.3f}°", "J2000 reference"],
            ["Arg. of periapsis (ω)", f"{b.argp_deg:.3f}°", "Periapsis orientation"],
            ["Periapsis (q / r_p)", rp_str, f"v_p = {v_p:.3f} km/s"],
            ["Apoapsis (Q / r_a)", ra_str, f"v_∞ = {v_inf:.3f} km/s" if is_hyp else f"v_a = {v_inf:.3f} km/s"],
            ["Speed / Period", f"v_∞ = {v_inf:.2f} km/s" if is_hyp else f"{v_mean:.3f} km/s", "Unbound (e ≥ 1)" if is_hyp else f"Period = {b.period_days:,.2f} d"],
            ["Gravitational μ (GM)", f"{b.gm_km3s2:,.6g} km³/s²", f"Hill sphere ≈ {hill_str}"],
        ])

    def _draw_composition_and_dossier(self):
        b = self._current
        self.comp_plot.clear()
        pi = self.comp_plot.getPlotItem()
        pi.setTitle(b.comp_title, color=(215, 222, 234), size="10pt")
        pi.setLabel("bottom", "Share [%]")
        pi.setLabel("left", "")

        items = list(b.composition)
        n = len(items)
        ys = np.arange(n)[::-1]  # top-to-bottom
        ticks = []
        for idx, (label, pct, col) in enumerate(items):
            y = float(ys[idx])
            bar = pg.BarGraphItem(x0=[0.0], y=[y], height=0.56, width=[pct],
                                  brush=QtGui.QBrush(QtGui.QColor(*col, 220)),
                                  pen=pg.mkPen((220, 230, 245, 110), width=1))
            self.comp_plot.addItem(bar)
            if pct >= 48.0:
                txt = pg.TextItem(f"{pct:.1f}%", color=(15, 20, 30), anchor=(1.0, 0.5))
                txt.setPos(pct - 2.0, y)
            else:
                txt = pg.TextItem(f" {pct:.1f}%", color=pg.getConfigOption("foreground"), anchor=(0.0, 0.5))
                txt.setPos(pct + 1.0, y)
            self.comp_plot.addItem(txt)
            # Wrap long labels gently onto 2 lines so bars keep wide horizontal breathing room
            if len(label) > 20 and " " in label:
                mid = len(label) // 2
                sp = min((i for i, ch in enumerate(label) if ch == " "), key=lambda i: abs(i - mid))
                short_lbl = label[:sp] + "\n" + label[sp + 1:]
            else:
                short_lbl = label
            ticks.append((y, short_lbl))
        pi.getAxis("left").setTicks([ticks])
        self.comp_plot.setXRange(0.0, 105.0)
        self.comp_plot.setYRange(-0.7, max(n - 0.3, 1.0))

        self._write_dossier()

    def _write_dossier(self):
        """The Facts tab, in the colours of the theme."""
        b, t = self._current, tokens()
        facts_li = "".join(f"<li style='margin-bottom:6px;'>{f}</li>" for f in b.fun_facts)
        diam_s = f"{2 * b.radius_km:,.1f} km" if b.radius_km >= 1.0 else f"{2 * b.radius_km * 1000.0:,.0f} m"
        head = f"<h4 style='color:{t['accent']}; margin:10px 0 4px 0;'>{{}}</h4>".format
        self.dossier.setHtml(
            f"<h2 style='margin:0 0 2px 0;'>{b.name}</h2>"
            f"<p style='color:{t['accent']}; margin:0 0 10px 0;'><b>{b.kind}</b> · Orbiting <b>{b.parent}</b></p>"
            f"<table cellspacing='4' style='margin-bottom:8px;'>"
            f"<tr><td><b>Diameter:</b></td><td>{diam_s}</td><td>&nbsp;&nbsp;<b>Temperature:</b></td><td>{b.temp_k}</td></tr>"
            f"<tr><td><b>Obliquity:</b></td><td>{b.obliquity_deg:.2f}°</td><td>&nbsp;&nbsp;<b>Albedo:</b></td><td>{b.albedo:.3f}</td></tr>"
            f"</table>"
            + head("Structure") + f"<p style='line-height:1.45;'>{b.structure}</p>"
            + head("Spacecraft") + f"<p style='line-height:1.45;'>{b.missions}</p>"
            + head("Facts") + f"<ul style='line-height:1.45; padding-left:18px;'>{facts_li}</ul>"
            + f"<p style='color:{t['text_dim']}; font-size:11px; margin-top:10px;'><i>Shape and map: {b.provenance}</i></p>")

    def theme_changed(self):
        if getattr(self, "_current", None) is not None:
            self._write_dossier()
            self.past_jupiter.theme_changed()

    def copy_elements(self):
        b = self._current
        txt = (
            f"{b.name} ({b.kind}, parent={b.parent})\n"
            f"a = {b.a_km:.3f} km ({b.a_km / _AU:.6f} AU), e = {b.e:.6f}, i = {b.inc_deg:.3f} deg, "
            f"RAAN = {b.raan_deg:.3f} deg, argp = {b.argp_deg:.3f} deg, T = {b.period_days:.3f} d\n"
            f"R = {b.radius_km:.3f} km, GM = {b.gm_km3s2:.6g} km^3/s^2, rho = {b.density_gcm3:.3f} g/cm^3"
        )
        QtWidgets.QApplication.clipboard().setText(txt)
        self.win.log(f"Copied orbital & physical elements for {b.name}")

    def open_in_designer(self):
        """Open the page that designs a mission to this body, with the body set (see `halo.route`)."""
        from .. import route
        b = self._current
        r = route.to_body(b.key)
        if r.page is None:
            self.win.status.setText(r.note)
            return
        p = self.win.page[r.page]
        self.win.show_page(p)
        p.open_target(r)
        if r.note:
            self.win.status.setText(r.note)
