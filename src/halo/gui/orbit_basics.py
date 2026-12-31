"""Orbit basics: a Keplerian orbit from its elements, secular J2 drift, eclipses
and the Moon's nodal and apsidal cycles. Everything except the numerical
comparison, the eclipse timeline and the eclipse search updates as the
inputs change (no Compute button)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import constants as C
from .. import orbit as O
from .. import spice
from .common import Page, _button, _date_edit, _group, _ispin, _spin
from .tex import MathLabel, MathView
from .theme import tokens
from .views import Scene3D, Table, pen, plot2d

DEG = np.pi / 180.0
ET_TO_UNIX = 946727935.816          # unix time of J2000 (2000-01-01 12:00 TT); TT-UTC drift ignored on plots

BODY_NAMES = ["Earth", "Moon", "Mars", "Venus", "Mercury", "Jupiter", "Sun"]
SIZE_MODES = ["Perigee and apogee altitude", "Semi-major axis and eccentricity", "Period and eccentricity"]

# name: (body, (hp, ha) km, i, Ω, ω, ν) ; hp/ha are altitudes above the mean equatorial radius
PRESETS = {
    "Custom": None,
    "ISS-like LEO (420 km, 51.64°)": ("Earth", (415.0, 425.0), 51.64, 0.0, 0.0, 0.0),
    "Sun-synchronous 700 km": ("Earth", (700.0, 700.0), "sso", 0.0, 90.0, 0.0),
    "Molniya (half sidereal day, 63.4°)": ("Earth", "molniya", 63.4349, 0.0, 270.0, 0.0),
    "GTO (250 × 35,786 km, 27°)": ("Earth", (250.0, 35786.0), 27.0, 0.0, 178.0, 0.0),
    "GEO": ("Earth", (35786.0, 35786.0), 0.05, 0.0, 0.0, 0.0),
    "Low lunar orbit (100 km, polar)": ("Moon", (100.0, 100.0), 90.0, 0.0, 0.0, 0.0),
    "Lunar elliptical (700 × 7,000 km, 57.7°)": ("Moon", (700.0, 7000.0), 57.7, 0.0, 90.0, 0.0),
    "Low Mars orbit (400 km, 93°)": ("Mars", (400.0, 400.0), 93.0, 0.0, 0.0, 0.0),
    "Areostationary (Mars)": ("Mars", "sync", 0.0, 0.0, 0.0, 0.0),
    "Mars Sun-synchronous (300 km)": ("Mars", (300.0, 300.0), "sso", 0.0, 0.0, 0.0),
    "Low Venus orbit (300 km, polar)": ("Venus", (300.0, 300.0), 90.0, 0.0, 0.0, 0.0),
    "Jupiter polar (4,000 × 1,000,000 km)": ("Jupiter", (4000.0, 1.0e6), 90.0, 0.0, 90.0, 0.0),
    "Heliocentric: Earth's orbit (1 AU, ecliptic)": ("Sun", ("au", 1.00000261, 0.01671123), 0.0, 0.0, 102.9377, 0.0),
    "Heliocentric: Mars's orbit (1.524 AU, 1.85°)": ("Sun", ("au", 1.52371034, 0.09339410), 1.84969142, 49.5596,
                                                     286.5016, 0.0),
}

C_ORBIT, C_SEC, C_NUM, C_SUN, C_MOON = (255, 200, 90), (120, 200, 255), (255, 120, 80), (255, 225, 120), (190, 190, 210)
PIN_COLORS = [(110, 220, 200), (200, 150, 255), (150, 200, 120), (230, 150, 170)]


def _unix(et):
    return np.asarray(et, float) + ET_TO_UNIX


class OrbitBasicsPage(Page):
    title = "Orbit basics"
    MAIN_TABS = ("Orbit", "J2 drift", "Eclipses", "Manoeuvres")
    MORE_INPUTS = ("Analysis", "Design helpers (change the inputs above)", "Moon cycles", "Export (span above, 60 s steps)")
    summary = "Keplerian orbit from elements, J2 drift, eclipses and β angle, the Moon's nodal and apsidal cycles"

    def __init__(self, win):
        super().__init__(win)
        self._busy = False
        # ---------------- inputs
        self.body = QtWidgets.QComboBox()
        self.body.addItems(BODY_NAMES)
        self.date = _date_edit("2027-03-20")
        self.hour = _spin(0.0, 0.0, 23.999999, 1.0, 6, "h UTC")
        self.preset = QtWidgets.QComboBox()
        self.preset.addItems(list(PRESETS))
        g0 = _group("Central body and epoch", [("Body", self.body), ("Epoch", self.date),
                                               ("", self.hour), ("Preset", self.preset)])
        self._first_group_layout = g0.layout()
        self.form.addWidget(g0)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(SIZE_MODES)
        self.p1 = _spin(500.0, 0.0, 1e11, 10.0, 3)          # up to heliocentric distances
        self.p2 = _spin(500.0, 0.0, 1e11, 10.0, 3)
        self.p1_lab, self.p2_lab = QtWidgets.QLabel(), QtWidgets.QLabel()
        self.form.addWidget(_group("Size and shape", [self.mode, (self.p1_lab, self.p1), (self.p2_lab, self.p2)]))
        self.inc = _spin(51.6, 0.0, 180.0, 1.0, 4, "°")
        self.raan = _spin(0.0, 0.0, 360.0, 5.0, 4, "°")
        self.argp = _spin(0.0, 0.0, 360.0, 5.0, 4, "°")
        self.anom_kind = QtWidgets.QComboBox()
        self.anom_kind.addItems(["True anomaly ν", "Mean anomaly M"])
        self.anom = _spin(0.0, 0.0, 360.0, 10.0, 4, "°")
        self.form.addWidget(_group("Orientation (body equator; Earth: J2000)", [
            ("Inclination i", self.inc), ("RAAN Ω", self.raan), ("Arg. of periapsis ω", self.argp),
            (self.anom_kind, self.anom)]))
        self.zonal = QtWidgets.QCheckBox("Secular J2 drift of Ω, ω, M")
        self.zonal.setChecked(True)
        self.span = _spin(365.0, 1.0, 3650.0, 30.0, 0, "days")
        self.b_pin = _button("Pin orbit")
        self.b_pin.setToolTip("Pin current orbit for side-by-side comparison")
        self.b_unpin = _button("Clear pins")
        rowp = QtWidgets.QWidget()
        lp = QtWidgets.QHBoxLayout(rowp)
        lp.setContentsMargins(0, 0, 0, 0)
        for b in (self.b_pin, self.b_unpin):
            lp.addWidget(b)
        self._analysis_group = _group("Analysis", [self.zonal, ("Span", self.span), rowp])
        self.form.addWidget(self._analysis_group)
        self.pins = []
        # helpers
        self.b_sso = _button("Sun-synchronous i")
        self.b_frozen = _button("Frozen e, ω (J2–J3)")
        self.b_crit = _button("Critical i (63.43°)")
        self.rgt_k = _ispin(15, 1, 400)
        self.rgt_d = _ispin(1, 1, 100)
        self.b_rgt = _button("Repeat track a")
        row1 = QtWidgets.QHBoxLayout()
        for b in (self.b_sso, self.b_crit):
            row1.addWidget(b)
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(self.rgt_k)
        row2.addWidget(QtWidgets.QLabel("revs in"))
        row2.addWidget(self.rgt_d)
        row2.addWidget(QtWidgets.QLabel("days"))
        row2.addWidget(self.b_rgt)
        w1, w2 = QtWidgets.QWidget(), QtWidgets.QWidget()
        w1.setLayout(row1)
        w2.setLayout(row2)
        for w in (w1, w2):
            w.layout().setContentsMargins(0, 0, 0, 0)
        self.form.addWidget(_group("Design helpers (change the inputs above)", [w1, self.b_frozen, w2]))
        # Moon cycles
        self.y0 = _ispin(2026, 1900, 2140)
        self.y1 = _ispin(2045, 1901, 2150)
        self.b_moon = _button("Moon cycles and eclipses")   # not blocked by the orbit's input checks
        self.form.addWidget(_group("Moon cycles", [("From year", self.y0), ("To year", self.y1), self.b_moon]))
        self.readout = QtWidgets.QLabel()
        self.readout.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.readout.setWordWrap(True)
        self.readout.setObjectName("hint")
        self.form.addWidget(self.readout)

        # ---------------- views
        # Orbit
        ow = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.scene = Scene3D()
        self.track = plot2d("Ground track (three orbits)", "longitude [deg]", "latitude [deg]")
        self.track.setXRange(-180, 180)
        self.track.setYRange(-90, 90)
        ow.addWidget(self.scene)
        ow.addWidget(self.track)
        ow.setSizes([520, 280])
        self.tabs.addTab(ow, "Orbit")
        # J2 drift
        dw = QtWidgets.QWidget()
        dl = QtWidgets.QVBoxLayout(dw)
        bar = QtWidgets.QHBoxLayout()
        self.num_days = _spin(10.0, 0.5, 120.0, 5.0, 1, "days")
        self.b_num = _button("Compare with the numerical model (J2 + Sun + Moon)", primary=True)
        bar.addWidget(QtWidgets.QLabel("Numerical span"))
        bar.addWidget(self.num_days)
        bar.addWidget(self.b_num)
        bar.addStretch(1)
        dl.addLayout(bar)
        self.drift_text = QtWidgets.QLabel()
        self.drift_text.setObjectName("hint")
        self.drift_text.setWordWrap(True)
        dl.addWidget(self.drift_text)
        self.p_node = plot2d("RAAN Ω (unwrapped)", "time [days]", "deg")
        self.p_argp = plot2d("Argument of periapsis ω (unwrapped)", "time [days]", "deg")
        self.p_sma = plot2d("Semi-major axis (numerical, osculating)", "time [days]", "km")
        self.p_sma.hide()                                    # shown with the numerical model
        for p in (self.p_node, self.p_argp, self.p_sma):
            p.addLegend(offset=(10, 10))
            dl.addWidget(p, 1)
        self.tabs.addTab(dw, "J2 drift")
        # Eclipses
        ew = QtWidgets.QWidget()
        el = QtWidgets.QVBoxLayout(ew)
        self.p_beta = plot2d("β angle (Sun above the orbit plane)", "", "β [deg]", dates=True)
        self.p_dur = plot2d("Eclipse per orbit by the central body (conical shadow)", "", "minutes", dates=True)
        self.p_dur.addLegend(offset=(10, 10))
        self.p_dur.setXLink(self.p_beta)
        el.addWidget(self.p_beta, 1)
        el.addWidget(self.p_dur, 1)
        bar = QtWidgets.QHBoxLayout()
        self.tl_days = _spin(30.0, 0.1, 3650.0, 10.0, 1, "days")
        self.b_tl = _button("Eclipse timeline (Earth and Moon shadows)", primary=True)
        bar.addWidget(QtWidgets.QLabel("Timeline span"))
        bar.addWidget(self.tl_days)
        bar.addWidget(self.b_tl)
        bar.addStretch(1)
        el.addLayout(bar)
        self.tl_text = QtWidgets.QLabel("Press the button for every eclipse with entry and exit times.")
        self.tl_text.setObjectName("hint")
        self.tl_text.setWordWrap(True)
        el.addWidget(self.tl_text)
        self.tl_table = Table(["#", "Shadow of", "Entry (UTC)", "Exit (UTC)", "Duration [min]", "Umbra [min]",
                               "Depth"])
        el.addWidget(self.tl_table, 1)
        self.tabs.addTab(ew, "Eclipses")
        # Integrals of Motion (Specific Energy ε, Specific Angular Momentum h, Eccentricity Vector e)
        iw = QtWidgets.QWidget()
        il = QtWidgets.QVBoxLayout(iw)
        self.int_summary = MathLabel()
        il.addWidget(self.int_summary)
        self.p_energy = plot2d("Specific energy along the orbit",
                               "True anomaly ν [deg]", "Specific energy [km²/s²]")
        self.p_energy.addLegend(offset=(10, 10))
        self.p_hvec = plot2d("Specific angular momentum along the orbit",
                             "True anomaly ν [deg]", "Angular momentum [km²/s]")
        self.p_hvec.addLegend(offset=(10, 10))
        il.addWidget(self.p_energy, 1)
        il.addWidget(self.p_hvec, 1)
        self.integrals_tab = iw
        self.tabs.addTab(iw, "Constants of motion")
        self.frames_text = MathView(lazy=True)
        self.tabs.addTab(self.frames_text, "Rotation matrix")
        # Moon cycles
        mw = QtWidgets.QWidget()
        ml = QtWidgets.QVBoxLayout(mw)
        self.moon_now = QtWidgets.QLabel("")
        self.moon_now.setObjectName("hint")
        self.moon_now.setWordWrap(True)
        ml.addWidget(self.moon_now)
        self.p_lunar = plot2d("Moon: longitude of the ascending node and of perigee (J2000 ecliptic)", "", "deg",
                              dates=True)
        self.p_lunar.addLegend(offset=(10, 10))
        self.p_season = plot2d("Sun's angle from the Moon's ascending node: eclipse seasons near 0° and 180°", "",
                               "deg", dates=True)
        self.p_season.addLegend(offset=(10, 10))
        self.p_season.setXLink(self.p_lunar)
        ml.addWidget(self.p_lunar, 1)
        ml.addWidget(self.p_season, 1)
        lower = QtWidgets.QSplitter()
        self.periods = Table(["Period", "Days", "Years", "From"])
        self.ecl_table = Table(["Greatest eclipse (TDB)", "Kind", "Type", "γ", "Sun–node [deg]"])
        lower.addWidget(self.periods)
        lower.addWidget(self.ecl_table)
        lower.setSizes([420, 560])
        ml.addWidget(lower, 1)
        self.tabs.addTab(mw, "Moon cycles")
        self.periods.fill([(k, f"{v:.4f}", f"{v / 365.25:.3f}", f) for k, (v, f) in O.lunar_periods().items()])

        # Manoeuvres (from a pinned orbit to the current one)
        mw2 = QtWidgets.QWidget()
        ml2 = QtWidgets.QVBoxLayout(mw2)
        bar = QtWidgets.QHBoxLayout()
        self.man_from = QtWidgets.QComboBox()
        self.rb_factor = _spin(3.0, 1.01, 100.0, 0.5, 2, "× larger radius")
        self.lt_acc = _spin(0.1, 1e-4, 100.0, 0.05, 4, "mm/s²")
        self.vinf_arr = _spin(2.65, 0.0, 50.0, 0.1, 3, "km/s")
        self.vinf_arr.setToolTip("Approach v∞ for the insertion and flyby lines (arrival at this orbit's periapsis)")
        self.lt_acc.setToolTip("Thrust acceleration F/m for the low-thrust (Edelbaum) time")
        bar.addWidget(QtWidgets.QLabel("From pinned orbit"))
        bar.addWidget(self.man_from, 1)
        bar.addWidget(QtWidgets.QLabel("Bi-elliptic apoapsis"))
        bar.addWidget(self.rb_factor)
        bar.addWidget(QtWidgets.QLabel("Low-thrust acceleration"))
        bar.addWidget(self.lt_acc)
        bar.addWidget(QtWidgets.QLabel("Arrival v∞"))
        bar.addWidget(self.vinf_arr)
        ml2.addLayout(bar)
        self.man_text = QtWidgets.QTextBrowser()
        ml2.addWidget(self.man_text, 1)
        self.p_split = plot2d("Total Δv as a function of the fraction of the plane change at the first manoeuvre", "fraction at manoeuvre 1",
                              "total Δv [km/s]")
        ml2.addWidget(self.p_split, 1)
        self.tabs.addTab(mw2, "Manoeuvres")
        self.man_from.currentIndexChanged.connect(lambda *_: self._draw_manoeuvres())
        self.rb_factor.valueChanged.connect(lambda *_: self._draw_manoeuvres())
        self.lt_acc.valueChanged.connect(lambda *_: self._draw_manoeuvres())
        self.vinf_arr.valueChanged.connect(lambda *_: self._draw_manoeuvres())
        # export
        self.b_oem = _button("Export OEM…")
        self.b_oem.clicked.connect(lambda: self.export_ephemeris())
        rowx = QtWidgets.QWidget()
        lx = QtWidgets.QHBoxLayout(rowx)
        lx.setContentsMargins(0, 0, 0, 0)
        lx.addWidget(self.b_oem)
        gx = _group("Export (span above, 60 s steps)", [rowx])
        self._export_layout = gx.layout()
        self.form.insertWidget(self.form.indexOf(self._analysis_group) + 1, gx)

        for w_, tip in (
                (self.body, "Central body. Elements refer to its mean equator at the epoch (Earth: J2000/EME2000; "
                            "Sun: ecliptic J2000)."),
                (self.date, "Epoch of the elements (UTC date); the hour field adds the time of day."),
                (self.mode, "How size and shape are entered; switching converts the current orbit."),
                (self.inc, "Inclination: angle between the orbit plane and the body's equator (0–180°; above 90° "
                           "is retrograde)."),
                (self.raan, "Right ascension of the ascending node: where the orbit crosses the equator northward, "
                            "measured from the frame's x axis."),
                (self.argp, "Argument of periapsis: from the ascending node to periapsis, in the orbit plane."),
                (self.anom, "Position on the orbit at the epoch: true anomaly ν (angle from periapsis) or mean "
                            "anomaly M (time from periapsis × mean motion)."),
                (self.zonal, "Secular J2 drift of Ω, ω and M (mean elements; Curtis, eqs. 4.52 and 4.53; Walter, eq. 12.3.23). Off: two-body orbit."),
                (self.span, "Time span of the β angle, the eclipse season and the export."),
                (self.b_pin, "Keep this orbit as a reference: drawn in the views and used as the departure orbit in "
                             "Manoeuvres.")):
            w_.setToolTip(tip)
        self.b_tle = _button("From TLE…")
        self.b_tle.setToolTip("Set the epoch and elements from a two-line element set (mean elements, not SGP4)")
        self.b_tle.clicked.connect(lambda: self.tle_dialog())
        self._first_group_layout.addRow(self.b_tle)
        self.b_md = _button("Copy summary (Markdown)")
        self.b_md.setToolTip("The orbit's numbers as a Markdown table on the clipboard")
        self.b_md.clicked.connect(lambda: self.copy_summary())
        self._export_layout.addRow(self.b_md)

        # ---------------- signals
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.update_views)
        for w in (self.p1, self.p2, self.inc, self.raan, self.argp, self.anom, self.span, self.hour):
            w.valueChanged.connect(self._changed)
        self.date.dateChanged.connect(self._changed)
        self.zonal.toggled.connect(self._changed)
        self.anom_kind.currentIndexChanged.connect(self._anom_kind_changed)
        self.body.currentIndexChanged.connect(self._body_changed)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.b_sso.clicked.connect(self._sso)
        self.b_frozen.clicked.connect(self._frozen)
        self.b_crit.clicked.connect(lambda: self.inc.setValue(63.4349 if self.inc.value() < 90 else 116.5651))
        self.b_rgt.clicked.connect(self._rgt)
        self.b_num.clicked.connect(self.run_numerical)
        self.b_tl.clicked.connect(self.run_timeline)
        self.b_moon.clicked.connect(self.run_moon)
        self.b_pin.clicked.connect(self.pin)
        self.b_unpin.clicked.connect(self.clear_pins)
        self.tabs.currentChanged.connect(lambda i: self.ensure_season()
                                         if self.tabs.tabText(i) == "Eclipses" else None)
        self.finish()
        self._mode = 0
        self._set_mode_labels()
        self.preset.setCurrentText("ISS-like LEO (420 km, 51.64°)")
        self.update_views()

    def open_target(self, r):
        """A body chosen in the atlas (halo.route)."""
        self.body.setCurrentText(r.target)

    # ------------------------------------------------------------ inputs
    def body_name(self):
        return self.body.currentText().upper()

    def epoch(self):
        return float(spice.utc2et(self.date.date().toString("yyyy-MM-dd") + "T00:00:00") + self.hour.value() * 3600.0)

    def central(self):
        return O.Body.get(self.body_name(), self.epoch(), zonal=self.zonal.isChecked())

    def _size_from_spins(self, mode, body):
        a1, a2 = self.p1.value(), self.p2.value()
        if mode == 0:
            rp, ra = body.R + min(a1, a2), body.R + max(a1, a2)
            return (rp + ra) / 2, (ra - rp) / (ra + rp)
        if mode == 1:
            return a1, a2
        return (body.mu * (a1 * 60.0 / (2 * np.pi)) ** 2) ** (1 / 3), a2

    def _spins_from_size(self, mode, a, e, body):
        if mode == 0:
            return a * (1 - e) - body.R, a * (1 + e) - body.R
        if mode == 1:
            return a, e
        return 2 * np.pi * np.sqrt(a**3 / body.mu) / 60.0, e

    def elements(self, body=None):
        body = body or self.central()
        a, e = self._size_from_spins(self.mode.currentIndex(), body)
        e = min(max(e, 0.0), 0.999999)
        ang = self.anom.value() * DEG
        nu = ang if self.anom_kind.currentIndex() == 0 else O.mean_to_true(ang, e)
        return O.Elements(a, e, self.inc.value() * DEG, self.raan.value() * DEG, self.argp.value() * DEG, float(nu))

    def job_inputs(self):
        el = self.elements()
        return dict(body=self.body_name(), el=dict(a=el.a, e=el.e, i=el.i, raan=el.raan, argp=el.argp, nu=el.nu),
                    et0=self.epoch(), zonal=self.zonal.isChecked())

    def input_key(self):
        k = self.job_inputs()
        return (k["body"], tuple(round(v, 9) for v in k["el"].values()), round(k["et0"], 3), k["zonal"])

    def _set_mode_labels(self):
        m = self.mode.currentIndex()
        labels = [("Perigee altitude", "Apogee altitude"), ("Semi-major axis", "Eccentricity"),
                  ("Period", "Eccentricity")][m]
        self.p1_lab.setText(labels[0])
        self.p2_lab.setText(labels[1])
        self.p1.setSuffix([" km", " km", " min"][m])
        self.p1.setDecimals([3, 3, 6][m])
        self.p2.setSuffix([" km", "", ""][m])
        self.p2.setDecimals([3, 7, 7][m])
        self.p2.setSingleStep([10.0, 0.001, 0.001][m])
        self.p2.setRange(*[(0.0, 1e11), (0.0, 0.999999), (0.0, 0.999999)][m])
        self.p1.setRange(0.0, [1e11, 1e11, 1e9][m])

    def _set_spins(self, v1, v2):
        for s, v in ((self.p1, v1), (self.p2, v2)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def _mode_changed(self, m):
        body = O.Body.get(self.body_name(), self.epoch())
        a, e = self._size_from_spins(self._mode, body)
        self._mode = m
        self._set_mode_labels()
        self._set_spins(*self._spins_from_size(m, a, e, body))
        self._changed()

    def _anom_kind_changed(self, k):
        e = self.elements().e
        ang = self.anom.value() * DEG
        new = O.true_to_mean(ang, e) if k == 1 else O.mean_to_true(ang, e)
        self.anom.blockSignals(True)
        self.anom.setValue(float(np.degrees(new)) % 360.0)
        self.anom.blockSignals(False)
        self._changed()

    def _body_changed(self, *_):
        self._changed()

    def _changed(self, *_):
        if self.sender() not in (self.preset, None) and not getattr(self, "_applying", False):
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)
            self.preset.blockSignals(False)
        self._timer.start()

    def _apply_preset(self, *_):
        p = PRESETS.get(self.preset.currentText())
        if p is None:
            return
        self._applying = True
        try:
            bname, size, inc, raan, argp, nu = p
            self.body.setCurrentText(bname)
            body = O.Body.get(bname.upper(), self.epoch())
            if size == "molniya":
                a = (body.mu * (86164.0905 / 2 / (2 * np.pi)) ** 2) ** (1 / 3)
                e = 0.74
            elif size == "sync":
                a, e = O.synchronous_radius(body), 0.0
            elif size[0] == "au":
                a, e = size[1] * C.AU, size[2]
            else:
                rp, ra = body.R + size[0], body.R + size[1]
                a, e = (rp + ra) / 2, (ra - rp) / (ra + rp)
            if inc == "sso":
                inc = np.degrees(O.sso_inclination(a, e, body))
            self._set_spins(*self._spins_from_size(self.mode.currentIndex(), a, e, body))
            self.inc.setValue(inc)
            self.raan.setValue(raan)
            self.argp.setValue(argp)
            self.anom_kind.setCurrentIndex(0)
            self.anom.setValue(nu)
        finally:
            self._applying = False
        self._timer.start()

    def _sso(self):
        b = O.Body.get(self.body_name(), self.epoch())
        el = self.elements(b)
        i = O.sso_inclination(el.a, el.e, b)
        if np.isnan(i):
            self.win.log("Sun-synchronous orbit: not available for this body or semi-major axis "
                         "(the J2 regression cannot match the Sun's rate)")
            return
        self.inc.setValue(np.degrees(i))

    def _frozen(self):
        b = O.Body.get(self.body_name(), self.epoch())
        el = self.elements(b)
        e, w = O.frozen_eccentricity(el.a, el.i, b)
        if np.isnan(e):
            return
        if self.mode.currentIndex() == 0:
            self._set_spins(*self._spins_from_size(0, el.a, e, b))
        else:
            self._set_spins(self.p1.value(), e)
        self.argp.setValue(np.degrees(w))
        self._changed()
        if b.name == "MOON":
            self.win.log("Frozen orbit from J2 and J3 only; lunar frozen orbits depend on higher harmonics")

    def _rgt(self):
        b = O.Body.get(self.body_name(), self.epoch())
        el = self.elements(b)
        a = O.repeat_ground_track(self.rgt_k.value(), self.rgt_d.value(), el.e, el.i, b)
        if np.isnan(a):
            self.win.log("Repeat ground track: no semi-major axis found for these k, d")
            return
        self._set_spins(*self._spins_from_size(self.mode.currentIndex(), a, el.e, b))
        self._changed()

    # ------------------------------------------------------------ live views
    def update_views(self):
        try:
            body = self.central()
            el = self.elements(body)
        except Exception as exc:  # noqa: BLE001
            self.readout.setText(f"Invalid inputs: {exc}")
            return
        if el.rp <= body.R:
            self.readout.setText(f"<span style='color:{tokens()['err']}'>Periapsis {el.rp - body.R:,.1f} km is below the "
                                 f"surface of the {body.name.title()}.</span>")
            return
        et0 = self.epoch()
        self._readout(body, el)
        self._draw_moon_now(et0)
        self._draw_orbit(body, el, et0)
        self._draw_drift(body, el)
        self._season_args = (body, el, et0)                 # drawn when the Eclipses tab is (or becomes) visible
        self._season_done = None
        if self.tabs.tabText(self.tabs.currentIndex()) == "Eclipses":
            self.ensure_season()
        self._draw_manoeuvres()

    def _draw_moon_now(self, et0):
        if not hasattr(self, "moon_now"):
            return
        m = O.moon_at(et0)
        self.moon_now.setText(
            f"Moon at the epoch: {'waxing' if m['waxing'] else 'waning'}, {100 * m['illuminated']:.1f} % lit (phase "
            f"angle {m['phase_angle']:.1f}°, elongation {m['elongation']:.1f}°), {m['distance']:,.0f} km from the "
            f"Earth's centre, declination {m['declination']:+.2f}° (DE440, geometric).")

    def _readout(self, body, el):
        d = O.derived(el, body)
        dr = O.drift_summary(el, body)
        x = d["state_j2000"]
        rows = [
            ("Period", f"{d['period'] / 60:,.3f} min = {d['period'] / 3600:,.4f} h" if d["period"] < 2 * 86400 else
                       f"{d['period'] / 86400:,.4f} d = {d['period'] / (365.25 * 86400):,.5f} yr"),
            ("Periapsis / apoapsis radius", f"{d['rp']:,.3f} / {d['ra']:,.3f} km" if body.name != "SUN" else
                                            f"{d['rp'] / C.AU:,.6f} / {d['ra'] / C.AU:,.6f} AU"),
            ("Periapsis / apoapsis altitude", f"{d['hp']:,.3f} / {d['ha']:,.3f} km"),
            ("v periapsis / apoapsis", f"{d['vp']:.5f} / {d['va']:.5f} km/s"),
            ("Energy, h", f"{d['energy']:.5f} km²/s², {d['h']:,.2f} km²/s"),
            ("At the anomaly", f"r {d['r']:,.3f} km, v {d['v']:.5f} km/s, γ {d['fpa_deg']:.4f}°, "
                               f"M {d['M_deg']:.4f}°, E {d['E_deg']:.4f}°"),
            ("v circular / escape here", f"{d['v_circ']:.5f} / {d['v_esc']:.5f} km/s"),
            ("J2 rates", f"Ω̇ {dr['raan_dot']:+.5f}°/d, ω̇ {dr['argp_dot']:+.5f}°/d"
                         if body.J2 else "J2 off"),
            ("Drift cycles", (f"Ω {dr['raan_cycle']:,.1f} d, ω {dr['argp_cycle']:,.1f} d"
                              + ((", Sun-synchronous (the node keeps its angle to the Sun)"
                                  if dr["sun_relative_cycle"] > 36500 else
                                  f", node vs Sun {dr['sun_relative_cycle']:,.1f} d") if "sun_relative_cycle" in dr else ""))
             if body.J2 else "—"),
            ("State (J2000, km, km/s)", "<br>".join(["&nbsp;r = " + ", ".join(f"{v:,.4f}" for v in x[:3]),
                                                    "&nbsp;v = " + ", ".join(f"{v:.7f}" for v in x[3:])])),
        ]
        if body.name != "EARTH":
            rows.append(("Frame", f"{body.name.title()} mean equator at the epoch (IAU pole, pck00011)"))
        self.readout.setText("<table>" + "".join(f"<tr><td><b>{k}</b>&nbsp;&nbsp;</td><td>{v}</td></tr>"
                                                 for k, v in rows) + "</table>")
        self.drift_text.setText(
            (f"Secular J2 (mean elements; Curtis, eqs. 4.52 and 4.53): Ω̇ = {dr['raan_dot']:+.6f}°/day, "
             f"ω̇ = {dr['argp_dot']:+.6f}°/day, nodal period {dr['nodal_period_orbit']:.3f} min. "
             f"J2 = {body.J2:.6e}, R = {body.R_ref} km.") if body.J2 else
            "J2 drift is off (two-body orbit). Tick the J2 box to see the secular drift.")

    def _draw_orbit(self, body, el, et0):
        period = 2 * np.pi * np.sqrt(el.a**3 / body.mu)
        M = np.linspace(0, 2 * np.pi, 721)
        nu_arr = O.mean_to_true(M, el.e)
        r, v_arr = O.coe2rv(el.a, el.e, el.i, el.raan, el.argp, nu_arr, body.mu)
        self._update_integrals_tab(body, el, nu_arr, r, v_arr)
        self._draw_frames(el)
        R = body.R
        s = self.scene
        s.begin(extent=max(el.ra * 1.15 / R, 2.2), grid=False)
        s.body(body.name, (0, 0, 0), 1.0, (70, 120, 200) if body.name == "EARTH" else (150, 150, 160))
        th = np.linspace(0, 2 * np.pi, 181)
        s.line(np.c_[np.cos(th), np.sin(th), 0 * th] * 1.015, (120, 165, 220), 1.4, 0.55)
        s.line(r / R, C_ORBIT, 2.0)
        node = np.array([np.cos(el.raan), np.sin(el.raan), 0.0]) * el.ra / R
        s.line(np.vstack([-node, node]), (150, 160, 180), 1.0, 0.8)
        rp, _ = O.coe2rv(el.a, el.e, el.i, el.raan, el.argp, 0.0, body.mu)
        s.points(rp / R, (255, 120, 120), 9)
        rs, _ = O.coe2rv(el.a, el.e, el.i, el.raan, el.argp, el.nu, body.mu)
        s.points(rs / R, (255, 255, 255), 11)
        s.label(node * 1.05, "Ω")
        s.label(rp / R * 1.08, "periapsis")
        legend = [(C_ORBIT, "orbit"), ((255, 255, 255), "spacecraft at the epoch"),
                  ((255, 120, 120), "periapsis"), ((150, 160, 180), "line of nodes"), ((120, 140, 170), "equator")]
        for k, pn in enumerate(self.pins):
            if pn["body"] == body.name:
                e2 = pn["el"]
                r2, _ = O.coe2rv(e2.a, e2.e, e2.i, e2.raan, e2.argp, O.mean_to_true(M, e2.e), body.mu)
                s.line(r2 / R, PIN_COLORS[k % len(PIN_COLORS)], 1.5, 0.9)
                legend.append((PIN_COLORS[k % len(PIN_COLORS)], "pinned: " + pn["label"]))
        s.set_legend(legend)
        self.track.clear()
        if body.name == "SUN":
            self.track.getPlotItem().setTitle("No ground track for a heliocentric orbit", color=(210, 215, 225),
                                              size="10pt")
        if body.name in ("EARTH", "MOON", "MARS", "VENUS", "MERCURY", "JUPITER", "SATURN"):
            from .views import draw_ground_track_map
            draw_ground_track_map(self.track, body.name.lower())
            t = np.linspace(0, 3 * period, 900)
            lon, lat = O.ground_track(el, body, et0, t)
            jumps = np.where(np.abs(np.diff(lon)) > 180.0)[0] + 1
            lon2 = np.insert(lon.astype(float), jumps, np.nan)
            lat2 = np.insert(lat.astype(float), jumps, np.nan)
            self.track.plot(lon2, lat2, pen=pen((56, 217, 255), 2.0), connect="finite")
            self.track.plot([lon[0]], [lat[0]], pen=None, symbol="o", symbolBrush=(255, 255, 255), symbolSize=9)
            for k, pn in enumerate(self.pins):
                if pn["body"] != body.name:
                    continue
                e2 = pn["el"]
                t2 = np.linspace(0, 3 * 2 * np.pi * np.sqrt(e2.a**3 / body.mu), 900)
                lo, la = O.ground_track(e2, body, pn["et0"], t2)
                j = np.where(np.abs(np.diff(lo)) > 180.0)[0] + 1
                lo = np.insert(lo.astype(float), j, np.nan)
                la = np.insert(la.astype(float), j, np.nan)
                self.track.plot(lo, la, pen=pen(PIN_COLORS[k % len(PIN_COLORS)], 1.2, "dash"), connect="finite")
            self.track.getPlotItem().setTitle(f"Ground track over three orbits ({body.name.title()}, IAU body-fixed)",
                                              color=(210, 215, 225), size="10pt")

    def _draw_drift(self, body, el):
        days = self.span.value()
        t = np.linspace(0, days * C.DAY, 400)
        Od, wd, _ = O.secular_rates(el.a, el.e, el.i, body)
        self.p_sma.hide()
        for p in (self.p_node, self.p_argp, self.p_sma):
            p.clear()
        self.p_node.plot(t / C.DAY, np.degrees(el.raan + Od * t), pen=pen(C_SEC, 2), name="secular J2 (mean)")
        self.p_argp.plot(t / C.DAY, np.degrees(el.argp + wd * t), pen=pen(C_SEC, 2), name="secular J2 (mean)")
        self._num_key = None

    def _draw_frames(self, el):
        """The matrix from the inertial to the perifocal frame: angles, formula, numbers."""
        from .. import rotations as R
        from .frames_page import numbers
        self._frames_el = el
        seq = R.Sequence.of("313", ("Ω", "i", "ω"))
        C_ = seq.matrix((el.raan, el.i, el.argp))
        sun, d = self.body_name() == "SUN", np.degrees
        plane = "ecliptic" if sun else "equator"
        axes = ("the equinox of J2000" if sun or self.body_name() == "EARTH"
                else "the ascending node of the body's equator on the Earth's equator of J2000")
        r = el.a * (1 - el.e**2) / (1 + el.e * np.cos(el.nu)) * np.array([np.cos(el.nu), np.sin(el.nu), 0.0])
        head = f"<p style='margin:14px 0 4px 0; color:{tokens()['accent']};'><b>{{}}</b></p>".format
        par = "<p style='margin:0 0 6px 0; line-height:20px;'>{}</p>".format
        angle = lambda tex, v, text: par(rf"${tex}={v:.4f}^\circ$, {text}.")  # noqa: E731
        turns = "".join(rf"$${t.tex()}={R.matrix_tex([[R.tex(p) for p in row] for row in R.symbolic_elementary(t.axis, t.name)])}$$" for t in seq.turns)
        self.frames_text.set_math("".join((
            head("The angles"),
            angle(r"\Omega", d(el.raan) % 360, f"{'longitude' if sun else 'right ascension'} of the ascending node: in the {plane}, from {axes} to the point where the orbit "
                                               f"crosses the {plane} northward"),
            angle("i", d(el.i), f"inclination: from the {plane} to the orbit plane, about the line of nodes"),
            angle(r"\omega", d(el.argp) % 360, "argument of periapsis: in the orbit plane, from the ascending node to the periapsis"),
            angle(r"\nu", d(el.nu) % 360, "true anomaly: in the orbit plane, from the periapsis to the spacecraft"),
            head("From the inertial axes to the axes of the orbit"),
            par(f"Inertial: $x$ points to {axes}, $z$ is normal to the {plane}. Perifocal: $\\hat p$ points to the periapsis, $\\hat w$ along the angular "
                r"momentum $\mathbf{r}\times\mathbf{v}$, and $\hat q=\hat w\times\hat p$. Three rotations turn the first axes into the second:"),
            rf"$$C={seq.product_tex()}$$", turns, par("Multiplied out:"),
            rf"$$C={R.matrix_tex([[R.tex(p) for p in row] for row in seq.expressions()])}$$",
            par("and for this orbit"), rf"$$C={numbers(C_)}$$", par(r"Its rows are $\hat p$, $\hat q$ and $\hat w$ in inertial components."),
            head("The spacecraft now"),
            rf"$$\mathbf{{r}}_{{\mathrm{{pqw}}}}=\frac{{a(1-e^2)}}{{1+e\cos\nu}}\begin{{bmatrix}}\cos\nu\\\sin\nu\\0\end{{bmatrix}}={numbers(r, 3)}\ \mathrm{{km}}$$",
            rf"$$\mathbf{{r}}_{{\mathrm{{inertial}}}}=C^T\,\mathbf{{r}}_{{\mathrm{{pqw}}}}={numbers(C_.T @ r, 3)}\ \mathrm{{km}}$$",
            par(r"With $\omega+\nu$ in place of $\omega$ the same matrix leads to the axes that move with the spacecraft: radial, along-track, normal. The page "
                "Frames and rotations turns the axes one step at a time. (Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Sec. 4.6.)"))))

    def theme_changed(self):
        if getattr(self, "_frames_el", None) is not None:
            self._draw_frames(self._frames_el)

    def _update_integrals_tab(self, body, el, nu_arr, r, v_arr):
        """Populate Two-Body Integrals of Motion (ε, h = r×v, LRL eccentricity vector e)."""
        if not hasattr(self, "p_energy"):
            return
        nu_deg = np.degrees(nu_arr % (2.0 * np.pi))
        order = np.argsort(nu_deg)
        nu_deg = nu_deg[order]
        rr = r[order]
        vv = v_arr[order]
        rmag = np.linalg.norm(rr, axis=1)
        vmag = np.linalg.norm(vv, axis=1)
        ke = 0.5 * vmag**2
        pe = -body.mu / rmag
        eps = ke + pe
        h_vec = np.cross(rr, vv)
        h_mag = np.linalg.norm(h_vec, axis=1)
        e_vec = np.cross(vv, h_vec) / body.mu - rr / rmag[:, None]
        e_mag = np.linalg.norm(e_vec, axis=1)

        eps0 = -body.mu / (2.0 * el.a)
        h0 = float(np.sqrt(body.mu * el.a * max(1.0 - el.e**2, 1e-12)))
        d_eps = float(np.max(np.abs(eps - eps0)))
        d_h = float(np.max(np.abs(h_mag - h0)))

        h = h_vec[0]
        self.int_summary.set_math(
            rf"<p>Energy: $\varepsilon=\frac{{v^2}}{{2}}-\frac{{\mu}}{{r}}=-\frac{{\mu}}{{2a}}={eps0:.6f}$ km²/s², constant along the drawn orbit to "
            rf"{d_eps:.0e}.</p><p>Angular momentum: $\mathbf{{h}}=\mathbf{{r}}\times\mathbf{{v}}=({h[0]:.2f},\ {h[1]:.2f},\ {h[2]:.2f})$ km²/s, "
            rf"$h=\sqrt{{\mu a(1-e^2)}}={h0:.3f}$ km²/s, to {d_h:.0e}.</p><p>Eccentricity vector: "
            rf"$\mathbf{{e}}=\frac{{\mathbf{{v}}\times\mathbf{{h}}}}{{\mu}}-\frac{{\mathbf{{r}}}}{{r}}$, $e={float(np.mean(e_mag)):.6f}$; it points to the "
            rf"periapsis. Speed there ${float(np.max(vmag)):.3f}$ km/s, at the apoapsis ${float(np.min(vmag)):.3f}$ km/s. $\mu={body.mu:.2f}$ km³/s².</p>")
        self.p_energy.clear()
        self.p_energy.plot(nu_deg, ke, pen=pen((255, 195, 78), 2.0), name="kinetic")
        self.p_energy.plot(nu_deg, pe, pen=pen((78, 196, 255), 2.0), name="potential")
        self.p_energy.plot(nu_deg, eps, pen=pen((74, 222, 128), 2.5), name="total, constant")

        self.p_hvec.clear()
        self.p_hvec.plot(nu_deg, h_mag, pen=pen((255, 205, 86), 2.4), name="|h|, constant")
        self.p_hvec.plot(nu_deg, h_vec[:, 0], pen=pen((255, 110, 100), 1.5, "dash"), name="h_x")
        self.p_hvec.plot(nu_deg, h_vec[:, 1], pen=pen((74, 222, 128), 1.5, "dash"), name="h_y")
        self.p_hvec.plot(nu_deg, h_vec[:, 2], pen=pen((78, 196, 255), 1.8), name="h_z (constant with J₂ too)")

    def ensure_season(self):
        """Draw the β angle and eclipse season for the current inputs (once)."""
        args = getattr(self, "_season_args", None)
        if args is None or self._season_done is args:
            return
        self._season_done = args
        self._draw_season(*args)

    def _draw_season(self, body, el, et0):
        days = self.span.value()
        if body.name == "SUN":
            self.p_beta.clear()
            self.p_dur.clear()
            self.p_dur.getPlotItem().setTitle("Heliocentric orbit: no eclipses by the central body",
                                              color=(210, 215, 225), size="10pt")
            return
        s = O.eclipse_season(el, body, et0, days, step_days=max(days / 700.0, 0.05), n_orbit=1440)
        x = _unix(et0 + s["t"] * C.DAY)
        self.p_beta.clear()
        self.p_dur.clear()
        self.p_beta.plot(x, s["beta"], pen=pen(C_SUN, 1.8))
        for b in (s["beta_star"], -s["beta_star"]):
            self.p_beta.addItem(pg.InfiniteLine(b, angle=0, pen=pen((150, 160, 180), 1, "dash")))
        self.p_dur.plot(x, s["duration"], pen=pen(C_ORBIT, 1.8), name="penumbra + umbra")
        self.p_dur.plot(x, s["umbra"], pen=pen(C_NUM, 1.4), name="umbra")
        for k, pn in enumerate(self.pins):
            if pn["body"] != body.name:
                continue
            b2 = O.Body.get(pn["body"], pn["et0"], zonal=pn["zonal"])
            s2 = O.eclipse_season(pn["el"], b2, pn["et0"], days, step_days=max(days / 700.0, 0.05), n_orbit=1440)
            x2 = _unix(pn["et0"] + s2["t"] * C.DAY)
            cpin = PIN_COLORS[k % len(PIN_COLORS)]
            self.p_beta.plot(x2, s2["beta"], pen=pen(cpin, 1.2, "dash"))
            self.p_dur.plot(x2, s2["duration"], pen=pen(cpin, 1.2, "dash"), name="pinned: " + pn["label"])
        n = int(np.sum(s["duration"] > 0))
        self.p_dur.getPlotItem().setTitle(
            f"Eclipse per orbit by the {body.name.title()} (conical shadow): longest {s['duration'].max():.1f} min "
            f"of {s['period_min']:.1f}; {n}/{len(s['t'])} samples with eclipses; dashed: |β| = β* = "
            f"{s['beta_star']:.1f}° (circular-orbit limit)", color=(210, 215, 225), size="10pt")

    # ------------------------------------------------------------ jobs
    def run_numerical(self):
        kw = self.job_inputs()
        if not self.zonal.isChecked():
            self.win.log("numerical comparison: tick the J2 box (the model includes J2)")
            return
        self.run("orbit_numerical", self._show_numerical, guard=self.input_key, days=self.num_days.value(), **kw)

    def _show_numerical(self, out):
        t = out["t"] / C.DAY
        self.p_node.plot(t, np.degrees(out["raan"]), pen=pen(C_NUM, 1.2), name="numerical (osculating)")
        self.p_argp.plot(t, np.degrees(out["argp"]), pen=pen(C_NUM, 1.2), name="numerical (osculating)")
        self.p_sma.clear()
        self.p_sma.show()
        self.p_sma.plot(t, out["a"], pen=pen(C_NUM, 1.2), name="osculating a")
        for p in (self.p_node, self.p_argp, self.p_sma):
            p.getViewBox().setAutoVisible(y=True)       # y follows the visible span
            p.enableAutoRange(axis="y")
            p.setXRange(0, out["days"], padding=0.02)
        b = self.central()
        el = self.elements(b)
        Od, wd, _ = O.secular_rates(el.a, el.e, el.i, b)
        if len(out["t"]) < 2 or out["t"][-1] <= 0:
            self.win.log("numerical comparison: the propagation stopped at the start")
            return
        num = (out["raan"][-1] - out["raan"][0]) / (out["t"][-1])
        self.drift_text.setText(self.drift_text.text() + f"<br>Numerical model over {out['days']:.1f} d: mean Ω̇ "
                                f"{np.degrees(num) * C.DAY:+.6f}°/day (secular {np.degrees(Od) * C.DAY:+.6f}); the "
                                "short-period J2 terms and the third bodies make the difference."
                                + (" Near-circular orbit: the osculating ω is poorly defined and swings by large "
                                   "angles; the mean ω is the meaningful one." if el.e < 0.01 else ""))
        self.tabs.show_name("J2 drift")

    def run_timeline(self):
        if self.body_name() == "SUN":
            self.win.log("eclipse timeline: not for heliocentric orbits")
            return
        self.run("orbit_eclipses", self._show_timeline, guard=self.input_key, days=self.tl_days.value(),
                 **self.job_inputs())

    def _show_timeline(self, out):
        et0 = out["et0"]
        rows = []
        cols = []
        for k, r in enumerate(out["rows"]):
            rows.append((str(k + 1), r["body"].title(), spice.et2utc(et0 + r["start"], "ISOC", 0),
                         spice.et2utc(et0 + r["end"], "ISOC", 0), f"{r['duration'] / 60:.2f}",
                         f"{r['umbra'] / 60:.2f}" if r["umbra"] else "—", f"{r['depth']:.3f}"))
            cols.append(C_MOON if r["body"] == "MOON" else None)
        self.tl_table.fill(rows, cols)
        s = out["summary"]
        by = ", ".join(f"{v} by the {k.title()}" for k, v in s["by_body"].items()) or "none"
        self.tl_text.setText(f"{s['count']} eclipses in {out['days']:.1f} days ({by}); longest {s['longest'] / 60:.2f} "
                             f"min (umbra {s['longest_umbra'] / 60:.2f}); {100 * s['shadow_fraction']:.2f} % of the "
                             f"time in shadow over {s['orbits']:.1f} orbits. Orbit: secular J2 mean elements; Sun and "
                             "Moon: DE440; conical shadows with partial discs.")
        moon = [r for r in out["rows"] if r["body"] == "MOON"]
        if moon:
            self.p_dur.plot(_unix([et0 + r["start"] for r in moon]), [r["duration"] / 60 for r in moon], pen=None,
                            symbol="t", symbolBrush=C_MOON, symbolSize=9, name="Moon's shadow (timeline)")

    def run_moon(self):
        y0, y1 = sorted((self.y0.value(), self.y1.value()))
        if y1 == y0:
            y1 = y0 + 1
        et0 = float(spice.utc2et(f"{y0}-01-01T00:00:00"))
        et1 = float(spice.utc2et(f"{y1}-01-01T00:00:00"))
        self.run("moon_cycles", self._show_moon, guard=lambda: (self.y0.value(), self.y1.value()), et0=et0, et1=et1)

    def _show_moon(self, out):
        x = _unix(out["et"])
        self.p_lunar.clear()
        self.p_season.clear()

        def broken(v):
            v = np.asarray(v, float).copy()
            v[np.r_[False, np.abs(np.diff(v)) > 180]] = np.nan
            return v
        self.p_lunar.plot(x, broken(out["node_osc"]), pen=pen(C_SEC, 1.0), connect="finite", name="node (DE440, osculating)")
        self.p_lunar.plot(x, broken(out["node_mean"]), pen=pen((40, 120, 255), 2.2), connect="finite",
                          name="node (mean, Meeus 47.7): 18.61 yr regression")
        self.p_lunar.plot(x, broken(out["perigee_osc"]), pen=pen((255, 170, 120), 1.0), connect="finite",
                          name="perigee (DE440, osculating)")
        self.p_lunar.plot(x, broken(out["perigee_mean"]), pen=pen(C_NUM, 2.2), connect="finite",
                          name="perigee (mean): 8.85 yr cycle")
        self.p_season.plot(x, broken(out["sun_minus_node"]), pen=pen(C_SUN, 1.0), connect="finite",
                           name="Sun longitude − node")
        for b in (0, 180, 360):
            self.p_season.addItem(pg.InfiniteLine(b, angle=0, pen=pen((150, 160, 180), 1, "dash")))
        ev = out["events"]
        for kind, sym, colr in (("solar", "t", (255, 230, 120)), ("lunar", "o", (200, 120, 255))):
            sel = [e for e in ev if e["kind"] == kind]
            if sel:
                y = [np.interp(e["et"], out["et"], np.unwrap(out["sun_minus_node"], period=360)) % 360 for e in sel]
                self.p_season.plot(_unix([e["et"] for e in sel]), y, pen=None, symbol=sym, symbolBrush=colr,
                                   symbolSize=8, name=f"{kind} eclipses")
        self.ecl_table.fill([(e["tdb"], e["kind"], e["type"], f"{e['gamma']:+.4f}", f"{e['node_angle']:+.1f}")
                             for e in ev],
                            [(255, 230, 120) if e["kind"] == "solar" else (200, 120, 255) for e in ev])
        self.tabs.show_name("Moon cycles")
        self.win.log(f"Moon cycles: {sum(e['kind'] == 'solar' for e in ev)} solar and "
                     f"{sum(e['kind'] == 'lunar' for e in ev)} lunar eclipses between {self.y0.value()} and "
                     f"{self.y1.value()} (DE440 geometry)")

    # ------------------------------------------------------------ workflow
    def problems(self):
        out = []
        try:
            body = O.Body.get(self.body_name(), self.epoch())
            a, e = self._size_from_spins(self.mode.currentIndex(), body)
        except Exception as exc:  # noqa: BLE001
            return [f"inputs: {exc}"]
        if e >= 1.0:
            out.append("eccentricity must be below 1 (elliptic orbits only)")
        elif a * (1 - e) <= body.R:
            hp = a * (1 - e) - body.R
            hp = 0.0 if abs(hp) < 0.05 else hp
            out.append(f"periapsis altitude must be above 0 km (now {hp:,.1f} km): the orbit "
                       f"meets the surface of the {body.name.title()}")
        return out

    def label(self):
        el = self.elements()
        b = O.Body.get(self.body_name(), self.epoch())
        if b.name == "SUN":
            return f"Sun a {el.a / C.AU:.4f} AU, e {el.e:.4f}, i {np.degrees(el.i):.2f}°"
        return f"{b.name.title()} {el.rp - b.R:,.0f}×{el.ra - b.R:,.0f} km, i {np.degrees(el.i):.2f}°"

    def pin(self):
        if self.check_inputs():
            return
        if len(self.pins) >= len(PIN_COLORS):
            self.pins.pop(0)
        self.pins.append(dict(label=self.label(), body=self.body_name(), el=self.elements(), et0=self.epoch(),
                              zonal=self.zonal.isChecked()))
        self.win.log(f"pinned orbit for comparison: {self.pins[-1]['label']}")
        self.update_views()

    def clear_pins(self):
        self.pins.clear()
        self.update_views()

    # ------------------------------------------------------------ manoeuvres and export
    def _arrival_html(self, body):
        if self.problems() or self.vinf_arr.value() <= 0:
            return ""
        el = self.elements(body)
        a = O.arrival(self.vinf_arr.value(), el, body)
        return ("<p><b>Arrival with v∞ " f"{self.vinf_arr.value():.3f} km/s</b> at periapsis "
                f"({el.rp - body.R:,.0f} km altitude): insertion into this orbit "
                f"<b>{1000 * a['dv_capture']:,.1f} m/s</b> (hyperbolic periapsis speed {a['v_peri_hyp']:.4f} km/s); "
                f"without a manoeuvre, a flyby with the turn angle {a['turn_deg']:.2f}° (B = {a['b_km']:,.0f} km).</p>")

    def _draw_manoeuvres(self):
        if not hasattr(self, "man_from"):
            return
        body = O.Body.get(self.body_name(), self.epoch(), zonal=self.zonal.isChecked())
        pins = [q for q in self.pins if q["body"] == body.name]
        cur = self.man_from.currentIndex()
        self.man_from.blockSignals(True)
        self.man_from.clear()
        self.man_from.addItems([q["label"] for q in pins])
        self.man_from.setCurrentIndex(min(max(cur, 0), len(pins) - 1) if pins else -1)
        self.man_from.blockSignals(False)
        self.p_split.clear()
        earth_pins = [q for q in self.pins if q["body"] == "EARTH"]
        if not pins and body.name == "MOON" and earth_pins and not self.problems():
            e1, e2 = earth_pins[-1]["el"], self.elements(body)
            t = O.earth_moon_transfer(e1.a, e2.rp, e2.ra)
            self.man_from.blockSignals(True)
            self.man_from.clear()
            self.man_from.addItem(earth_pins[-1]["label"])
            self.man_from.blockSignals(False)
            self.man_text.setHtml(self._arrival_html(body) +
                "<table cellpadding=4>"
                f"<tr><td><b>Earth parking orbit (circular at a)</b></td><td>{e1.a - O.Body.get('EARTH').R:,.1f} km "
                "altitude</td></tr>"
                f"<tr><td><b>Trans-lunar injection</b></td><td><b>{t['tli']:.4f} km/s</b>, Hohmann to the Moon's mean "
                f"distance (384,400 km), {t['tof'] / 86400:.2f} d</td></tr>"
                f"<tr><td><b>Arrival v∞ at the Moon</b></td><td>{t['v_inf']:.4f} km/s</td></tr>"
                f"<tr><td><b>Lunar orbit insertion</b></td><td><b>{t['loi']:.4f} km/s</b> at periapsis into "
                f"{e2.rp - body.R:,.0f} × {e2.ra - body.R:,.0f} km</td></tr>"
                f"<tr><td><b>Total</b></td><td><b>{t['total']:.4f} km/s</b></td></tr></table>"
                "<p style='color:#9aa3b2'>Patched conics: coplanar Hohmann transfer to the Moon's mean distance, "
                "Moon on a circular orbit, insertion at periapsis of the lunar orbit on the page. Low-energy and "
                "free-return trajectories, plane changes and the lunar sphere-of-influence geometry are not "
                "modelled.</p>")
            return
        if not pins:
            self.man_text.setHtml(self._arrival_html(body) + "<p>Pin an orbit (Analysis group) as the departure orbit, then set the target "
                                  "orbit on the page: this tab gives the manoeuvres between them. Pin an Earth "
                                  "orbit and set a lunar orbit for an Earth–Moon transfer.</p>")
            return
        if self.problems():
            return
        e1 = pins[max(self.man_from.currentIndex(), 0)]["el"]
        e2 = self.elements(body)
        rb = self.rb_factor.value() * max(e1.a, e2.a)
        t = O.transfer_summary(e1, e2, body, rb=rb)
        h, hp, bi = t["hohmann"], t["hohmann_plane"], t["bielliptic"]
        km = lambda v: f"{1000 * v:,.1f} m/s" if v < 1 else f"{v:,.4f} km/s"   # noqa: E731
        hrs = lambda s_: f"{s_ / 3600:,.2f} h" if s_ < 3 * 86400 else f"{s_ / 86400:,.2f} d"   # noqa: E731
        drift = t["drift_wait_days"]
        rows = [
            ("Radii (both orbits taken as circular at a)", f"{t['r1']:,.1f} → {t['r2']:,.1f} km "
                                                          f"(ratio {t['r2'] / t['r1']:.3f})"),
            ("Plane angle between the orbits", f"{t['di_deg']:.4f}° (Δi {t['d_inc_deg']:+.4f}°, ΔΩ {t['d_raan_deg']:+.4f}°)"),
            ("Hohmann, coplanar", f"{km(h[0])} + {km(h[1])} = <b>{km(h[2])}</b>, {hrs(h[3])}"),
            ("Hohmann with the plane change", f"{km(hp['dv1'])} + {km(hp['dv2'])} = <b>{km(hp['total'])}</b>; "
                                              f"{100 * hp['split']:.1f} % of the plane change at manoeuvre 1 "
                                              f"(all at manoeuvre 2: {km(hp['dv_plane_only_at_end'])})"),
            (f"Bi-elliptic via {bi[5]:,.0f} km", f"{km(bi[0])} + {km(bi[1])} + {km(bi[2])} = <b>{km(bi[3])}</b>, "
                                                 f"{hrs(bi[4])}"),
            ("Pure plane change at r1 / r2", f"{km(t['plane_only'][0])} / {km(t['plane_only'][1])}"),
            ("Low thrust (Edelbaum)", f"<b>{km(t['edelbaum'])}</b>, {hrs(1000 * t['edelbaum'] / (self.lt_acc.value() * 1e-3))}"
                                      f" at {self.lt_acc.value():g} mm/s² (constant acceleration, optimal yaw)"),
            ("J2 nodal precession instead of a RAAN manoeuvre", (f"{drift:,.1f} days in the departure orbit"
                                                      if np.isfinite(drift) else "no differential drift")),
        ]
        self.man_text.setHtml(self._arrival_html(body) + "<table cellpadding=4>" + "".join(
                              f"<tr><td><b>{k}</b></td><td>{v}</td></tr>"
                                                                for k, v in rows) + "</table>"
                              "<p style='color:#9aa3b2'>Two-body manoeuvres with impulses (Curtis, §6.3, 6.4 and 6.9) and with low thrust (Edelbaum, ARS Journal 31, 1961, 1079); the "
                              "eccentricities are ignored. The drift wait uses the secular J2 rates of both orbits.</p>")
        di = np.radians(t["di_deg"])
        if di > 1e-9:
            s_ = np.linspace(0, 1, 201)
            at = 0.5 * (t["r1"] + t["r2"])
            v1, v2 = np.sqrt(body.mu / t["r1"]), np.sqrt(body.mu / t["r2"])
            vp, va = np.sqrt(body.mu * (2 / t["r1"] - 1 / at)), np.sqrt(body.mu * (2 / t["r2"] - 1 / at))
            tot = O.combined_burn(v1, vp, s_ * di) + O.combined_burn(va, v2, (1 - s_) * di)
            self.p_split.plot(s_, tot, pen=pen(C_ORBIT, 1.8))
            self.p_split.plot([hp["split"]], [hp["total"]], pen=None, symbol="o", symbolBrush=(255, 255, 255),
                              symbolSize=9)

    def export_ephemeris(self, path=None, step=60.0):
        from .. import export
        if self.check_inputs():
            return None
        body = self.central()
        el = self.elements(body)
        days = min(self.span.value(), 60.0)
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export OEM", "orbit.oem", "CCSDS OEM (*.oem *.txt)")
            if not path:
                return None
        t = np.arange(0.0, days * C.DAY + step, step)
        X = O.states_analytic(el, body, t, frame="J2000")
        frame = "EME2000" if body.name == "EARTH" else "ICRF"
        export.write_oem(path, self.epoch() + t, X, object_name=self.label(), center=body.name, frame=frame)
        self.win.log(f"OEM written: {path} ({len(t)} states over {days:g} d, secular-J2 mean orbit, {frame})")
        return path

    def summary_markdown(self):
        body = self.central()
        el = self.elements(body)
        d = O.derived(el, body)
        dr = O.drift_summary(el, body)
        x = d["state_j2000"]
        rows = [("Central body", body.name.title()), ("Epoch (UTC)", spice.et2utc(self.epoch(), "ISOC", 3)),
                ("a [km]", f"{el.a:,.3f}"), ("e", f"{el.e:.7f}"), ("i [deg]", f"{np.degrees(el.i):.4f}"),
                ("Ω [deg]", f"{np.degrees(el.raan):.4f}"), ("ω [deg]", f"{np.degrees(el.argp):.4f}"),
                ("ν [deg]", f"{np.degrees(el.nu):.4f}"), ("Periapsis / apoapsis altitude [km]",
                                                         f"{d['hp']:,.3f} / {d['ha']:,.3f}"),
                ("Period [min]", f"{d['period'] / 60:,.4f}"), ("v periapsis / apoapsis [km/s]",
                                                                f"{d['vp']:.5f} / {d['va']:.5f}")]
        if body.J2:
            rows += [("Ω̇ / ω̇ (secular J2) [deg/day]", f"{dr['raan_dot']:+.6f} / {dr['argp_dot']:+.6f}")]
        rows += [("r J2000 [km]", ", ".join(f"{v:,.4f}" for v in x[:3])),
                 ("v J2000 [km/s]", ", ".join(f"{v:.7f}" for v in x[3:]))]
        return "| Quantity | Value |\n| --- | --- |\n" + "\n".join(f"| {k} | {v} |" for k, v in rows) + "\n"

    def copy_summary(self):
        if self.check_inputs():
            return None
        md = self.summary_markdown()
        QtWidgets.QApplication.clipboard().setText(md)
        self.win.log(f"Orbit summary copied ({len(md.splitlines()) - 2} rows, Markdown)")
        return md

    def load_tle(self, text):
        """Set the page from a TLE. Returns (ok, message)."""
        try:
            t = O.parse_tle(text)
        except Exception as exc:  # noqa: BLE001
            return False, f"TLE: {exc}"
        el = t["elements"]
        utc = spice.et2utc(t["et"], "ISOC", 6)
        hh, mm, ss = utc[11:].split(":")
        self._applying = True
        try:
            self.body.setCurrentText("Earth")
            self.date.setDate(QtCore.QDate.fromString(utc[:10], "yyyy-MM-dd"))
            self.hour.setValue(int(hh) + int(mm) / 60 + float(ss) / 3600)
            self.mode.setCurrentIndex(1)
            self._set_spins(el.a, el.e)
            self.inc.setValue(np.degrees(el.i))
            self.raan.setValue(np.degrees(el.raan))
            self.argp.setValue(np.degrees(el.argp))
            self.anom_kind.setCurrentIndex(0)
            self.anom.setValue(np.degrees(el.nu) % 360.0)
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)
            self.preset.blockSignals(False)
        finally:
            self._applying = False
        self.update_views()
        return True, (f"TLE {t['name'] or t['norad']}: epoch {utc[:19]} UTC, a {el.a:,.3f} km (Brouwer mean), "
                      f"e {el.e:.7f}, i {np.degrees(el.i):.4f}°. Mean elements used as osculating: not SGP4, "
                      "km-level differences.")

    def tle_dialog(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Orbit from a TLE")
        v = QtWidgets.QVBoxLayout(dlg)
        txt = QtWidgets.QPlainTextEdit()
        txt.setPlaceholderText("Optional name line, then line 1 and line 2 of the TLE")
        f = txt.font()
        f.setFamily("Menlo")
        txt.setFont(f)
        txt.setMinimumWidth(620)
        err = QtWidgets.QLabel("")
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        v.addWidget(txt)
        v.addWidget(err)
        v.addWidget(bb)

        def ok():
            good, msg = self.load_tle(txt.toPlainText())
            if good:
                self.win.log(msg)
                dlg.accept()
            else:
                err.setText(f"<span style='color:{tokens()['err']}'>{msg}</span>")
        bb.accepted.connect(ok)
        bb.rejected.connect(dlg.reject)
        dlg.exec()



