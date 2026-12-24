"""The "Vary" button: change one input over a range, see how the results change, and use a value from the curve.

`SPECS` says what each page can vary. An entry is a list of `Input`s and a list of results with the job that
computes them, or a function that opens the view of the page that already does this (an orbit family, a scan over
the energy, a sweep of a model parameter).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from PySide6 import QtWidgets

from .common import _button, _ispin, _spin
from .views import pen, plot2d

DAY = 86400.0
GOLD = (255, 200, 60)


@dataclass
class Input:
    key: str
    label: str
    unit: str
    now: Callable                       # page -> value on the page
    span: Callable                      # page, value -> (from, to)
    use: Callable                       # page, value -> sets the input
    n: int = 25
    date: bool = False                  # the value is an MJD2000 date


@dataclass
class Spec:
    inputs: Callable                    # page -> [Input]
    outputs: Callable                   # page -> [(key, label with unit)]
    job: Callable                       # page, Input, values -> (job name, keyword arguments)
    ready: Callable = lambda page: ""   # page -> what has to be done first, or ""


def _around(f, lo=None, hi=None):
    def span(page, v):
        a, b = v - f, v + f
        return (a if lo is None else max(a, lo)), (b if hi is None else min(b, hi))
    return span


def _factor(f, lo=None):
    return lambda page, v: ((v / f) if lo is None else max(v / f, lo), v * f if v else 1.0)


def _set(widget):
    return lambda page, v: getattr(page, widget).setValue(v)


def _get(widget):
    return lambda page: getattr(page, widget).value()


# --------------------------------------------------------------------------- orbit basics
def _orbit_inputs(page):
    b = page.central()
    el = page.elements(b)

    def altitude(which):
        def use(p, v):
            hp, ha = p.elements().rp - b.R, p.elements().ra - b.R
            p.mode.setCurrentIndex(0)
            p.p1.setValue(v if which in ("hp", "h") else hp)
            p.p2.setValue(v if which in ("ha", "h") else ha)
        return use

    def use_e(p, v):
        p.mode.setCurrentIndex(1)
        p.p2.setValue(v)
    out = [Input("i", "Inclination", "°", _get("inc"), lambda p, v: (0.0, 180.0), _set("inc"), 73)]
    if b.name != "SUN":
        near = b.R * 0.03
        out += [Input("h", "Altitude of a circular orbit", "km", lambda p: el.a - b.R, lambda p, v: (near, max(2 * v, 10 * near)), altitude("h"), 41),
                Input("hp", "Periapsis altitude", "km", lambda p: el.rp - b.R, lambda p, v: (near, max(el.ra - b.R, 2 * near)), altitude("hp"), 41),
                Input("ha", "Apoapsis altitude", "km", lambda p: el.ra - b.R, lambda p, v: (max(el.rp - b.R, near), max(4 * v, 8 * near)), altitude("ha"), 41)]
    out += [Input("e", "Eccentricity (same semi-major axis)", "", lambda p: el.e, lambda p, v: (0.0, max(0.0, min(0.95, 1 - b.R / el.a))), use_e, 41)]
    if b.name == "EARTH":
        out += [Input("raan", "Right ascension of the ascending node", "°", _get("raan"), lambda p, v: (0.0, 360.0), _set("raan"), 25)]
    return out


def _orbit_outputs(page):
    out = [("period", "Period [min]")]
    if page.central().J2:
        out = [("raan_dot", "Drift of the node, Ω̇ [°/day]"), ("argp_dot", "Drift of the periapsis, ω̇ [°/day]"), *out,
               ("sso_i", "Inclination of a Sun-synchronous orbit [°]")]
    if page.body_name() != "SUN":
        out += [("ecl_max", "Longest eclipse in a year [min]"), ("beta_max", "Largest angle between the Sun and the orbit plane [°]")]
    return out


def _orbit_job(page, q, v):
    k = page.job_inputs()
    outs = [o for o, _ in _orbit_outputs(page)]
    return "orbit_sweep", dict(body=k["body"], el=k["el"], et0=k["et0"], span_days=365.0, var=q.key, lo=v[0], hi=v[-1], n=len(v),
                               outputs=outs, zonal=k["zonal"])


# --------------------------------------------------------------------------- interplanetary
def _transfer_ready(page):
    return "" if page.selected() is not None else "Press “Design trajectory” first: Vary starts from the selected solution."


def _is_moon(page):
    return bool(page.result) and page.result.get("mode") == "moon"


def _transfer_inputs(page):
    from ..workflows import mjd2000_to_date

    def set_date(p, v):
        from PySide6 import QtCore
        for w, d in ((p.l0, -5.0), (p.l1, 5.0)):
            w.setDate(QtCore.QDate.fromString(mjd2000_to_date(v + d)[:10], "yyyy-MM-dd"))
    s = page.selected()
    if _is_moon(page):
        return [Input("tof", "Flight time", "days", lambda p: s["best"]["tof"] / DAY, lambda p, v: (2.0, 6.5), lambda p, v: None, 37),
                Input("h_moon", "Altitude over the Moon", "km", lambda p: s["h_moon"], lambda p, v: (30.0, 5000.0), lambda p, v: None, 31),
                Input("inc", "Inclination of the parking orbit", "°", lambda p: s["inc_deg"], lambda p, v: (0.0, 90.0), lambda p, v: None, 31)]
    legs = len(s["nodes"]) - 1

    def set_tof(p, v):
        i = p.tof.rowCount() - 1
        p.tof.item(i, 1).setText(f"{0.97 * v:.0f}")
        p.tof.item(i, 2).setText(f"{1.03 * v:.0f}")
    last = float(np.diff(s["epochs"])[-1])
    return [Input("launch", "Launch date", "", lambda p: s["launch_mjd"], lambda p, v: (v - 60.0, v + 60.0), set_date, 25, date=True),
            Input("tof", "Flight time" + (" of the last leg" if legs > 1 else ""), "days", lambda p: last, lambda p, v: (0.6 * v, 1.5 * v), set_tof, 25),
            Input("vinf_max", "Launch v∞, at most", "km/s", _get("vinf"), lambda p, v: (max(0.3 * s["launch_vinf"], 0.2), max(v, 1.5 * s["launch_vinf"])), _set("vinf"), 17)]


def _transfer_outputs(page):
    if _is_moon(page):
        return [("total", "Both manoeuvres [km/s]"), ("dv_loi", "Lunar orbit insertion [km/s]"), ("dv_tli", "Injection from low Earth orbit [km/s]"),
                ("c3", "Launch energy C3 [km²/s²]")]
    return [("dv", "Onboard Δv [km/s]"), ("c3", "Launch energy C3 [km²/s²]"), ("vinf_arr", "Arrival v∞ [km/s]"), ("tof", "Total flight time [days]")]


def _transfer_job(page, q, v):
    s = page.selected()
    if _is_moon(page):
        return "vary_moon", dict(et_dep=float(s["et_dep"]), tof=float(s["tof"]), h_moon=float(s["h_moon"]), inc_deg=float(s["inc_deg"]), var=q.key, values=v)
    return "vary_transfer", dict(spec=page.spec, bodies=page.win.bodies, x=[float(a) for a in s["x"]], var=q.key, values=v)


# --------------------------------------------------------------------------- moon tours
def _tour_ready(page):
    return "" if page.method.currentText() == "Resonance hopping" else "Vary works with the method “Resonance hopping”."


def _tour_inputs(page):
    return [Input("vinf", "v∞ at the moon", "km/s", _get("vinf"), lambda p, v: (0.6 * v, 1.4 * v), _set("vinf"), 41),
            Input("alt", "Lowest flyby altitude", "km", _get("alt_min"), lambda p, v: (25.0, max(1000.0, 3 * v)), _set("alt_min"), 40),
            Input("p1", "Period to reach", "days", _get("p_target"), lambda p, v: (0.6 * v, min(2.5 * v, 0.95 * p.p_start.value())), _set("p_target"), 40),
            Input("p0", "Period at the start", "days", _get("p_start"), lambda p, v: (1.1 * p.p_target.value(), 1.5 * v), _set("p_start"), 40)]


def _tour_job(page, q, v):
    return "vary_tour", dict(planet=page.planet.currentText(), moon=page.moon.currentText(), vinf=page.vinf.value(), alt=page.alt_min.value(),
                             p0=page.p_start.value(), p1=page.p_target.value(), var=q.key, values=v)


# --------------------------------------------------------------------------- rockets
def _rocket_inputs(page):
    return [Input("c3", "Launch energy C3", "km²/s²", _get("c3_sp"), lambda p, v: (min(0.0, v), max(100.0, 1.2 * v)), _set("c3_sp"), 61),
            Input("dv", "Onboard Δv", "km/s", _get("dv"), lambda p, v: (0.0, max(6.0, 2 * v)), _set("dv"), 61),
            Input("dry", "Dry mass", "kg", _get("dry"), _factor(4.0), _set("dry"), 61),
            Input("isp", "Specific impulse", "s", _get("isp"), lambda p, v: (200.0, 450.0) if v < 460 else (200.0, 3500.0), _set("isp"), 51)]


def _rocket_job(page, q, v):
    status = ["Operational"] + (["Retired", "Sold out"] if page.chk_retired.isChecked() else []) + (["In development"] if page.chk_dev.isChecked() else [])
    return "vary_rocket", dict(c3=page.c3_sp.value(), dry=page.dry.value(), dv=page.dv.value(), isp=page.isp.value(), diam=page.sc_diam.value(),
                               height=page.sc_h.value(), status=status, var=q.key, values=v)


# --------------------------------------------------------------------------- pages with their own view of this
def _show_family(page, button="compute_family"):
    if not page.tabs.show_name("Family"):
        return "This page has no family view."
    if getattr(page, "fam", None) is None:
        if button == "continue_family" and page.hit is None:
            return "Press “Search cyclers” first and select an orbit: Vary then follows its family."
        page._stay_on_family = True
        getattr(page, button)()
    return "Each point is one orbit of the family. Click a point to see that orbit."


def _show_scan(page):
    page.scan.setChecked(True)
    page.tabs.show_name("Energy scan")
    page.compute()
    return "Searching for connections at a range of energies."


def _show_sweep(page):
    page.tabs.show_name("Sweep")
    page.run_sweep()
    return "The parameter and the number of points are under More options."


SPECS = {
    "OrbitBasicsPage": Spec(_orbit_inputs, _orbit_outputs, _orbit_job),
    "TransferPage": Spec(_transfer_inputs, _transfer_outputs, _transfer_job, _transfer_ready),
    "MoonToursPage": Spec(_tour_inputs, lambda p: [("days", "Duration of the tour [days]"), ("flybys", "Number of flybys"), ("turn", "Largest turn in one flyby [°]")],
                          _tour_job, _tour_ready),
    "LaunchVehiclePage": Spec(_rocket_inputs, lambda p: [("mass", "Launch mass [kg]"), ("count", "Rockets that can launch it"), ("margin", "Margin of the largest one [%]")],
                              _rocket_job),
    "CR3BPPage": _show_family,
    "CyclersPage": lambda p: _show_family(p, "continue_family"),
    "ConnectionsPage": _show_scan,
    "ModelFidelityPage": _show_sweep,
}


def open_vary(win, page):
    """The window, or the page's own view; None when something has to be done first."""
    spec = SPECS[type(page).__name__]
    if callable(spec):
        win.status.setText(spec(page))
        return None
    why = spec.ready(page)
    if why:
        win.status.setText(why)
        return None
    d = VaryDialog(win, page, spec)
    d.show()
    return d


class VaryDialog(QtWidgets.QDialog):
    def __init__(self, win, page, spec):
        super().__init__(win)
        self.win, self.page, self.spec, self.data, self._closed = win, page, spec, None, False
        self.setWindowTitle(f"Vary: {page.title}")
        self.resize(860, 560)
        self.inputs, self.outs = spec.inputs(page), spec.outputs(page)
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.var, self.out = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.var.addItems([q.label for q in self.inputs])
        self.out.addItems([lab for _, lab in self.outs])
        self.lo, self.hi, self.n = _spin(0, -1e9, 1e9, 1, 3), _spin(1, -1e9, 1e9, 1, 3), _ispin(25, 3, 200)
        self.dlo, self.dhi = QtWidgets.QDateEdit(), QtWidgets.QDateEdit()
        for w in (self.dlo, self.dhi):
            w.setDisplayFormat("yyyy-MM-dd")
            w.setCalendarPopup(True)
        for lab, ws in (("Vary", (self.var,)), ("from", (self.lo, self.dlo)), ("to", (self.hi, self.dhi)), ("points", (self.n,))):
            row.addWidget(QtWidgets.QLabel(lab))
            for w in ws:
                row.addWidget(w)
        self.go = _button("Compute", primary=True)
        row.addWidget(self.go)
        row.addStretch(1)
        v.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Show"))
        row.addWidget(self.out)
        row.addStretch(1)
        self.read = QtWidgets.QLabel("")
        row.addWidget(self.read)
        self.b_use = _button("Use this value")
        self.b_use.setEnabled(False)
        row.addWidget(self.b_use)
        v.addLayout(row)
        self.box = QtWidgets.QVBoxLayout()
        v.addLayout(self.box, 1)
        self.plot = None
        self.pick = None
        self.var.currentIndexChanged.connect(self._input_changed)
        self.out.currentIndexChanged.connect(self.draw)
        self.go.clicked.connect(self.compute)
        self.b_use.clicked.connect(self.use)
        self._input_changed()

    def done(self, r):
        self._closed = True
        super().done(r)

    def closeEvent(self, ev):
        self._closed = True
        super().closeEvent(ev)

    def input(self):
        return self.inputs[self.var.currentIndex()]

    def _input_changed(self, *_):
        from PySide6 import QtCore

        from ..workflows import mjd2000_to_date
        q = self.input()
        a, b = q.span(self.page, q.now(self.page))
        for w in (self.lo, self.hi):
            w.setVisible(not q.date)
            w.setSuffix(f" {q.unit}" if q.unit else "")
        for w, x in ((self.dlo, a), (self.dhi, b)):
            w.setVisible(q.date)
            if q.date:
                w.setDate(QtCore.QDate.fromString(mjd2000_to_date(x)[:10], "yyyy-MM-dd"))
        self.lo.setValue(a)
        self.hi.setValue(b)
        self.n.setValue(q.n)
        self.compute()

    def values(self):
        if self.input().date:
            from .transfer import _mjd
            return np.linspace(_mjd(self.dlo), _mjd(self.dhi), self.n.value())
        return np.linspace(self.lo.value(), self.hi.value(), self.n.value())

    def compute(self):
        q, v = self.input(), self.values()
        if not v[-1] > v[0]:
            self.read.setText("The range must increase.")
            return
        name, kw = self.spec.job(self.page, q, v)
        self.read.setText("Computing…")
        self.b_use.setEnabled(False)
        self.data = self.pick = None
        self._want = (q.key, tuple(v))
        self.win.run(name, lambda r, want=self._want: self._done(r, want), **kw)

    def _done(self, r, want):
        try:
            if want != self._want or self._closed:
                return
        except RuntimeError:                       # the window no longer exists
            return
        self.data = (self.input(), np.asarray(r["values"], float), {k: np.asarray(a, float) for k, a in r["outputs"].items()})
        outs = self.data[2]

        def changes(k):
            y = outs[k][np.isfinite(outs[k])]
            return len(y) > 1 and np.ptp(y) > 1e-6 * max(1e-12, np.abs(y).max())
        if not changes(self.outs[self.out.currentIndex()][0]):          # show something this input has an effect on
            i = next((i for i, (k, _) in enumerate(self.outs) if changes(k)), None)
            if i is not None:
                self.out.blockSignals(True)
                self.out.setCurrentIndex(i)
                self.out.blockSignals(False)
        self.draw()

    def draw(self, *_):
        if self.data is None:
            return
        q, x, outs = self.data
        key, lab = self.outs[self.out.currentIndex()]
        y = outs[key]
        if self.plot is not None:
            self.plot.setParent(None)
            self.plot.deleteLater()
        xl = "Launch date" if q.date else q.label + (f" [{q.unit}]" if q.unit else "")
        self.plot = p = plot2d("", xl, lab, dates=q.date)
        self.box.addWidget(p)
        from .. import workflows as S
        f = (lambda v: S.mjd2000_to_unix(np.atleast_1d(v))) if q.date else np.atleast_1d
        ok = np.isfinite(y)
        self.pick = None
        self.b_use.setEnabled(False)
        if not ok.any():
            self.read.setText("No result in this range.")
            return
        p.plot(np.asarray(f(x), float), y, pen=pen((90, 170, 255), 2), connect="finite", symbol="o", symbolSize=5, symbolBrush=(90, 170, 255), symbolPen=None)
        import pyqtgraph as pg
        now = float(np.asarray(f(q.now(self.page)))[0])
        p.addItem(pg.InfiniteLine(now, angle=90, pen=pen((200, 200, 200), 1, "dash"), label="now", labelOpts=dict(position=0.95, color=(210, 210, 210))))
        self._mark = p.plot([], [], pen=None, symbol="o", symbolSize=12, symbolBrush=GOLD, symbolPen=None)
        self._xy = (np.asarray(f(x), float), y)
        i = int(np.nanargmin(y))
        inside = 0 < i < len(y) - 1 and y[i] < np.nanmax(y[: i + 1]) and y[i] < np.nanmax(y[i:])
        self.read.setText((f"Lowest {y[i]:,.5g} at {self._text(q, x[i])}. " if inside else "") + "Click a point to choose it.")
        p.scene().sigMouseClicked.connect(self._clicked)

    @staticmethod
    def _text(q, v):
        if q.date:
            from ..workflows import mjd2000_to_date
            return mjd2000_to_date(v)[:10]
        return f"{v:,.5g} {q.unit}".strip()

    def _clicked(self, ev):
        q, x, _ = self.data
        X, y = self._xy
        vb = self.plot.getPlotItem().vb
        pt = vb.mapSceneToView(ev.scenePos())
        (x0, x1), (y0, y1) = vb.viewRange()
        d = ((X - pt.x()) / (x1 - x0)) ** 2 + ((y - pt.y()) / (y1 - y0)) ** 2
        if np.isfinite(d).any():
            self.choose(int(np.nanargmin(d)))

    def choose(self, i):
        q, x, _ = self.data
        X, y = self._xy
        self.pick = float(x[i])
        self._mark.setData([X[i]], [y[i]])
        self.read.setText(f"{self._text(q, x[i])}: {y[i]:,.5g}")
        self.b_use.setEnabled(True)

    def use(self):
        q = self.data[0]
        q.use(self.page, self.pick)
        self.win.status.setText(f"{q.label} set to {self._text(q, self.pick)}")
        self.close()
        if any(b.objectName() == "primary" for b in self.page.controls.findChildren(QtWidgets.QPushButton)) and type(self.page).__name__ != "LaunchVehiclePage":
            self.win.run_primary()
