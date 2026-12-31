"""Cyclers and orbit-discovery pages: both search one CR3BP system, list the
orbits found, and show the selected one animated (rotating and inertial
frames), in the top view, and with its family.
Computations in halo.workflows (halo.discovery, halo.families, halo.cyclers)."""
from __future__ import annotations

import html

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets

from .. import workflows as S
from .common import SYSTEMS, Page, _button, _group, _ispin, _mjd, _spin, system_label
from .theme import FlowLayout
from .cr3bp_pages import draw_system, draw_zvc
from .views import OrbitPlayer, Table, pen, plot2d, stability_color

RESONANCES = [(1, 1), (2, 1), (3, 1), (4, 1), (1, 2), (3, 2), (5, 2), (4, 3), (1, 3), (2, 3), (3, 4), (5, 3)]


def round_up(x, digits=2):
    """x rounded up to `digits` significant digits (limits that read well)."""
    if x <= 0:
        return 0.0
    s = 10.0 ** (np.floor(np.log10(x)) - digits + 1)
    return float(np.ceil(x / s) * s)


def _set(spin, v):
    spin.blockSignals(True)
    spin.setValue(v)
    spin.blockSignals(False)


PIN_COLORS = [(110, 220, 200), (200, 150, 255), (150, 200, 120), (230, 150, 170)]


class OrbitPage(Page):
    """Right-hand side shared by the two pages. A `hit` is a dict with label,
    model, T, X, C, T_days, nu (text), and either sym (discovery.SymOrbit)
    or po (PeriodicOrbit)."""

    EPH_TEXT = ("Corrects the orbit by multiple shooting to a continuous ballistic trajectory of the ephemeris model, for ten initial epochs "
                "within one revolution of the smaller primary, and shows the solution closest to the CR3BP orbit.")

    def __init__(self, win):
        super().__init__(win)
        self.hit = None                 # what is shown
        self.fam = None                 # its family (orbit_family_job)
        self.fams = []                  # that family and its three-dimensional branches
        self.hits = []

    # ---- layout
    def build_system(self):
        self.system = QtWidgets.QComboBox()
        for s in SYSTEMS:
            self.system.addItem(system_label(s), s)
        self.facts = QtWidgets.QLabel("")
        self.facts.setObjectName("hint")
        self.facts.setWordWrap(True)
        self.form.addWidget(_group("Three-body system", [("System", self.system), self.facts]))
        self.system.currentIndexChanged.connect(self.system_changed)

    def build_right(self, headers):
        self.table = Table(headers)
        self.table.itemSelectionChanged.connect(self._selected)
        from .ephemeris_view import EphemerisView
        self.eph = EphemerisView("Correct in the ephemeris model", self.EPH_TEXT, revs=2)
        self.eph.go.clicked.connect(self.to_ephemeris)
        self.form.addWidget(self.eph.group)
        self.inspect = QtWidgets.QTextBrowser()
        self.inspect.setMinimumHeight(230)
        self.form.addWidget(self.inspect)
        self.finish()
        self.player = OrbitPlayer()
        self.player.memberShown.connect(self._mark_member)
        self.player.ask_flow = self.fly_manifolds
        self.tabs.addTab(self.player, "Animation")
        self.plot = plot2d("Rotating frame, x-y (grey: forbidden at this energy)", "x [LU]", "y [LU]", equal=True)
        self.tabs.addTab(self.plot, "Top view")
        fw = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(fw)
        bar_w = QtWidgets.QWidget()
        bar = FlowLayout(bar_w, margin=0, hspacing=6, vspacing=4)
        self.fam_btn = _button("Continue the family of this orbit", primary=True)
        self.fam_btn.clicked.connect(self.continue_family)
        self.fam_n = _ispin(70, 10, 400, 10)
        self.fam_n.setToolTip("members computed in each direction")
        self.branch_btn = _button("Branch to 3D")
        self.branch_btn.setToolTip("three-dimensional families that leave this planar family at its vertical-critical orbits")
        self.branch_btn.clicked.connect(self.branch)
        self.fam_pick = QtWidgets.QComboBox()
        self.fam_pick.setMinimumWidth(170)
        self.fam_pick.currentIndexChanged.connect(self._family_picked)
        self.fam_y = QtWidgets.QComboBox()
        self.fam_y.addItems([
            "Period [days]",
            "Stability (sinh⁻¹ ν)",
            "Lowest altitude, secondary [km]",
            "Stability ν against lowest altitude",
            "Planar and vertical • member order",
        ])
        self.fam_y.currentIndexChanged.connect(lambda *_: self.draw_family())
        self.pins = []
        self.pin_btn = _button("Pin for comparison")
        self.pin_btn.clicked.connect(self.pin)
        self.unpin_btn = _button("Clear pins")
        self.unpin_btn.clicked.connect(self.clear_pins)
        for w in (self.pin_btn, self.unpin_btn, self.fam_btn, QtWidgets.QLabel("members ±"), self.fam_n, self.branch_btn,
                  QtWidgets.QLabel("Family"),
                  self.fam_pick, QtWidgets.QLabel("Vertical axis"), self.fam_y):
            bar.addWidget(w)
        fv.addWidget(bar_w)
        self.fplot = plot2d("Family: click a member to propagate it (green: stable; yellow to red: unstable)", "Jacobi constant", "")
        fv.addWidget(self.fplot, 1)
        self.fam_info = QtWidgets.QLabel("Select an orbit and continue its family.")
        self.fam_info.setWordWrap(True)
        fv.addWidget(self.fam_info)
        self._fam_tab = fw
        self.tabs.addTab(fw, "Family")
        self.tabs.addTab(self.eph, "Ephemeris model")
        self.eph.explain(self.live_text(self.eph, diagram="arcs"))
        self.tabs.currentChanged.connect(self._tab_shown)
        self._tab_shown()
        self.add_bottom("Orbits found (click one to propagate it)", self.table, 210)
        self._buttons()

    def system_key(self):
        return self.system.currentData()

    def system_changed(self, *_):
        s = self.scales = S.system_scales(self.system_key())
        self.facts.setText(f"mass ratio {s['mu']:.4g}; one revolution of the {s['names'][1]} takes {s['period_days']:,.2f} d "
                           f"with the length unit of the model, {s['lu_km']:,.0f} km; Hill radius "
                           f"{s['hill_km']:,.0f} km; Jacobi constant of L1 {s['C_L'][0]:.6g}, L2 {s['C_L'][1]:.6g}")
        for k, name in ((-3, s["names"][1]), (-2, s["names"][0])):
            self.table.horizontalHeaderItem(self.table.columnCount() + k).setText(f"Min. altitude, {name} [km]")
        self.clear("Search to list orbits of this system.")
        self.set_limits(s)

    def clear(self, msg):
        self.hits, self.hit, self.fam, self.fams = [], None, None, []
        self.table.fill([])
        self.inspect.setHtml(f"<p>{msg}</p>")
        self.plot.clear()
        self.fplot.clear()
        self.fam_pick.blockSignals(True)
        self.fam_pick.clear()
        self.fam_pick.blockSignals(False)
        self.fam_info.setText("Select an orbit and continue its family.")
        self.eph.clear()
        self.player.reset(msg)
        self._buttons()

    def to_ephemeris(self):
        if self.hit is None:
            self.win.log("select an orbit first")
            return
        h = self.hit
        self.run("cycler_ephemeris_job", self._ephemeris_done, guard=self.hit_key, model=h["model"], x0=np.asarray(h["X"][0], float),
                 period=float(h["T"][-1] - h["T"][0]), system=self.system_key(), revs=self.eph.revs.value(),
                 epoch_mjd=_mjd(self.eph.date))

    def _ephemeris_done(self, r):
        names = [q.title() for q in r["model"].primaries]
        good = [t for t in r["trials"] if t["ok"]]
        rows = [("Initial epochs with a solution", f"{len(good)} of {len(r['trials'])}")]
        text = (f"{len(good)} of {len(r['trials'])} initial epochs yield a continuous ballistic trajectory over {r['revs']} periods"
                + (": " + ", ".join(t["date"] for t in good) if good else "") + ". ")
        if r["ok"]:
            a = r["altitude_km"]
            rows += [("Initial epoch", S.mjd2000_to_date(r["epoch"])[:10]), ("Duration", f"{r['days']:,.1f} d"),
                     ("Maximum distance from the CR3BP orbit", f"{r['max_dev_km']:,.0f} km"),
                     (f"Minimum altitude, {names[0]}", f"{a[0]:,.0f} km"), (f"Minimum altitude, {names[1]}", f"{a[1]:,.0f} km"),
                     ("Largest position defect", f"{max(r['gap_km'] * 1e3, 0.001):.3f} m")]
            text += "The result holds for these periods only and does not imply stability over longer times."
        else:
            text += ("Close approaches increase the sensitivity of the trajectory to the eccentricity of the orbit of the smaller primary and to third-body "
                     "perturbations. Fewer periods, or an orbit with a larger minimum altitude, may lead to convergence.")
        self.tabs.setCurrentWidget(self.eph)
        self.eph.show_result(r, text, rows)
        self.show_results()

    def result_rows(self):
        return self.eph.result_rows() if self.tabs.shown() is self.eph else None

    def _tab_shown(self, *_):
        experiment = hasattr(self,"study") and self.tabs.shown() is self.study
        if experiment and not getattr(self,"_study_active",False):
            self._restore_inputs = not self.controls_scroll.isHidden()
            self.controls_scroll.hide()
        elif not experiment and getattr(self,"_study_active",False):
            self.controls_scroll.setVisible(self._restore_inputs)
        self._study_active = experiment
        if hasattr(self,"study"):
            self.right.widget(self.right.count()-1).setVisible(not experiment and self.table.rowCount()>0)
        here = self.tabs.shown() is self.eph                    # its inputs and its own background come first there
        if self.form.indexOf(self.eph.group) != 2:
            self.form.removeWidget(self.eph.group)
            self.form.insertWidget(2, self.eph.group)
        self.eph.group.setVisible(here)
        self.background_box.setVisible(not here)

    # ---- manifolds
    def fly_manifolds(self):
        """The arcs that leave an unstable orbit and those that arrive at it, for the player."""
        h = self.hit
        if h is None:
            return
        from ..cr3bp import PeriodicOrbit
        T = float(h["T"][-1] - h["T"][0])
        po = h.get("po") or PeriodicOrbit(h["model"], np.asarray(h["X"][0], float), T)
        lam = np.abs(po.eig()[0]).max()
        if lam < 1.0 + 1e-3:
            self.player.say("This orbit is stable: |ν| ≤ 1 in the plane and out of it.\nNothing leaves it or approaches it exponentially, "
                            "so it has no manifolds.\nChoose an orbit with |ν| > 1 in the table.")
            return
        self.player.say("Computing the manifolds…")
        # long enough for a displacement of 50 km to grow to a tenth of the distance of the bodies, and to be seen for a while
        t_max = float(np.clip(np.log(0.1 * h["model"].lstar / 50.0) / np.log(lam), 0.6, 4.0) * T + 0.5 * T)
        self._flow_days = t_max * h["model"].tstar / 86400.0
        self.run("manifold_tubes", self._flow_done, guard=self.hit_key, po=po, stable=True, unstable=True, n_traj=30, t_max=t_max)

    def _flow_done(self, tubes):
        self.player.say("")
        self.player.set_flow(S.colored_flow(tubes), self._flow_days)

    def _buttons(self):
        self.eph.go.setEnabled(self.hit is not None)
        self.fam_btn.setEnabled(self.hit is not None)
        self.pin_btn.setEnabled(self.hit is not None)
        self.unpin_btn.setEnabled(bool(self.pins))
        m = [] if self.fam is None else self.fam["marks"]
        self.branch_btn.setEnabled(self.fam is not None and self.fam.get("family") is not None
                                   and any("ν_z = +1" in q["name"] for q in m))

    # ---- selection
    def _selected(self):
        i = self.table.currentRow()
        if 0 <= i < len(self.hits):
            self.fam, self.fams = None, []
            self.fam_pick.blockSignals(True)
            self.fam_pick.clear()
            self.fam_pick.blockSignals(False)
            self.fplot.clear()
            self.fam_info.setText("Continue the family to which this orbit belongs.")
            self.player.set_family(None, show=False)
            self.show_hit(self.hits[i])

    def show_hit(self, h):
        if self.hit is not h:
            self.eph.clear()
        self.hit = h
        self.player.mode.blockSignals(True)
        self.player.mode.setCurrentIndex(0)
        self.player.mode.blockSignals(False)
        self.player.set_flow(None, 0.0, show=False)
        self.player.set_orbit(h["model"], h["T"], h["X"], label=h["label"], C=h["C"])
        self.draw_top(h)
        self.describe(h)
        self._buttons()

    def draw_top(self, h):
        p, m, X = self.plot, h["model"], h["X"]
        p.clear()
        c = 0.5 * (X[:, :2].min(0) + X[:, :2].max(0))
        r = 0.6 * float(np.ptp(X[:, :2], axis=0).max())
        draw_zvc(p, m, h["C"], (c[0] - 2 * r, c[0] + 2 * r), (c[1] - 2 * r, c[1] + 2 * r))
        draw_system(None, p, m, r)
        for k, q in enumerate(q for q in self.pins if q["system"] == self.system_key()):
            Xq = q["X"]
            p.plot(Xq[:, 0], Xq[:, 1], pen=pen(PIN_COLORS[k % len(PIN_COLORS)], 1.3, "dash"),
                   name=None)
        p.plot(X[:, 0], X[:, 1], pen=pen((255, 200, 90), 2.0))
        # 1-day tick marks along the orbit (Ross & Roberts-Tsoukkas AAS 25-621 style)
        T_arr = np.asarray(h["T"], float)
        T_days = float(h["T_days"])
        if T_arr.size > 10 and 1.5 <= T_days <= 400.0:
            step_d = 1.0 if T_days <= 120.0 else 5.0
            tick_t = np.arange(0.0, T_days, step_d) * 86400.0 / m.tstar
            tx = np.interp(tick_t, T_arr, X[:, 0])
            ty = np.interp(tick_t, T_arr, X[:, 1])
            p.plot(tx, ty, pen=None, symbol="o", symbolSize=4.5,
                   symbolBrush=(110, 215, 255), symbolPen=None)
        h["passes"] = S.orbit_passes(m, h["T"], X)
        for rows, col, sym in zip(h["passes"], ((120, 200, 255), (255, 160, 100)), ("t1", "t")):
            if rows:
                xy = np.array([q["xy"] for q in rows])
                p.plot(xy[:, 0], xy[:, 1], pen=None, symbol=sym, symbolSize=9, symbolBrush=col)
        p.setXRange(c[0] - r, c[0] + r)
        p.setYRange(c[1] - r, c[1] + r)

    def describe(self, h):
        names = [p.title() for p in h["model"].primaries]
        t = (f"<h3>{html.escape(h['label'])}</h3><p>Period {h['T_days']:,.3f} d; Jacobi constant {h['C']:.8f}; "
             f"{h['nu']}.</p>")
        for n, rows in zip(names, h.get("passes", ([], []))):
            t += f"<p><b>Passes of {n}</b> ({len(rows)} per period)</p><ol>"
            t += "".join(f"<li>day {q['days']:,.2f}: altitude {q['altitude_km']:,.0f} km, {q['speed_kms']:.3f} km/s</li>"
                         for q in rows[:8]) + ("<li>…</li>" if len(rows) > 8 else "") + "</ol>"
        pins = [q for q in self.pins if q["system"] == self.system_key()]
        if pins:
            t += ("<p><b>Pinned for comparison</b> (dashed in the x-y view)</p><table cellpadding=3>"
                  "<tr><th align=left>Orbit</th><th>Period [d]</th><th>C</th><th>ΔC</th><th>Period ratio</th></tr>")
            for k, q in enumerate(pins):
                c = PIN_COLORS[k % len(PIN_COLORS)]
                t += (f"<tr><td style='color: rgb{c}'>{html.escape(q['label'])}</td><td>{q['T_days']:,.3f}</td>"
                      f"<td>{q['C']:.6f}</td><td>{h['C'] - q['C']:+.6f}</td><td>{h['T_days'] / q['T_days']:.4f}</td></tr>")
            t += "</table>"
        self.inspect.setHtml(t)

    # ---- pins
    def pin(self):
        h = self.hit
        if h is None:
            return
        if len(self.pins) >= len(PIN_COLORS):
            self.pins.pop(0)
        self.pins.append(dict(system=self.system_key(), label=h["label"], X=np.asarray(h["X"])[:, :3].copy(),
                              T_days=float(h["T_days"]), C=float(h["C"])))
        self.win.log(f"pinned for comparison: {h['label']}")
        self.show_hit(h)

    def clear_pins(self):
        self.pins.clear()
        if self.hit is not None:
            self.show_hit(self.hit)
        self._buttons()

    # ---- family
    def hit_key(self):
        return (self.system_key(), id(self.hit))

    def continue_family(self):
        if self.hit is None:
            self.win.log("select an orbit first")
            return
        self.run("orbit_family_job", self._family_done, guard=self.hit_key, orbit=self.hit.get("sym"), po=self.hit.get("po"),
                 n=self.fam_n.value())

    def _family_done(self, r):
        self.fams = [r]
        self._fill_pick(0)

    def branch(self):
        if self.fam is not None and self.fam.get("family") is not None:
            self.run("vertical_branches_job", self._branched, guard=self.hit_key, family=self.fam["family"])

    def _branched(self, rs):
        if not rs:
            self.win.log("no three-dimensional branch converged")
            return
        self.fams = [self.fams[0], *rs]
        self._fill_pick(1)

    def _fill_pick(self, i):
        self.fam_pick.blockSignals(True)
        self.fam_pick.clear()
        self.fam_pick.addItems([f["kind"] for f in self.fams])
        self.fam_pick.setCurrentIndex(i)
        self.fam_pick.blockSignals(False)
        self._family_picked(i)

    def _family_picked(self, i):
        if not 0 <= i < len(self.fams):
            return
        f = self.fam = self.fams[i]
        self.draw_family()
        self.player.m = f["model"]
        self.player.set_family(f["members"])
        if self.__dict__.pop("_stay_on_family", False):
            self.tabs.show_name("Family")
        else:
            self.tabs.setCurrentWidget(self.player)
        t = f"{f['kind']}: {len(f['members'])} members, C from {min(q['C'] for q in f['members']):.7g} to " \
            f"{max(q['C'] for q in f['members']):.7g}."
        if any(f["ends"]):
            t += f" Ends: {f['ends'][0]}; {f['ends'][1]}."
        for w in f["windows"][:5]:
            q = w["member"]
            t += (f"<br>Stable in the plane for C = {w['C'][0]:.10g} to {w['C'][1]:.10g} (ΔC = {w['dC']:.1e}); middle member: "
                  f"span {1000*w['width_km']:,.3f} m, period {q['T_days']:,.3f} d, {q['alt2']:,.0f} km over {f['model'].primaries[1].title()}.")
        if f["marks"]:
            t += "<br>Stability changes: " + "; ".join(f"{q['name']} at C = {q['C']:.7g}" for q in f["marks"][:8]) + "."
        self.fam_info.setText(t)
        self._buttons()

    def draw_family(self):
        f, p = self.fam, self.fplot
        p.clear()
        if f is None:
            return
        M = f["members"]
        C = np.array([q["C"] for q in M])
        k = self.fam_y.currentIndex()
        p.setTitle("Family • select a member to propagate it")
        if k == 4:
            if not f["planar"]:
                p.setTitle("Separate planar and vertical indices require a planar family.")
                return
            Xax=np.arange(len(M))
            Y=np.arcsinh([q["sym"].nu for q in M])
            Z=np.arcsinh([q["sym"].nu_z for q in M])
            p.setLabel("bottom","Member • green dots pass both linear stability tests")
            p.setLabel("left","asinh index")
            p.setTitle("Planar (blue) and vertical (orange) • |index| < 1 between dashed lines")
            p.plot(Xax,Z,pen=pen((255,167,64),2))
            p.plot(Xax,Y,pen=pen((97,169,255),2))
            for y in (-1,1):
                p.addItem(pg.InfiniteLine(np.arcsinh(y),angle=0,pen=pen((90,210,156),1,"dash")))
        elif k == 3:
            # Ross & Roberts-Tsoukkas AAS 25-621 Fig. 8–10 style: ν vs secondary periapsis altitude [km]
            Xax = np.array([q["alt2"] for q in M])
            Y = np.array([np.clip(q["sym"].nu if q["sym"] else q["nu"], -12.0, 12.0) for q in M])
            p.getPlotItem().setLabel("bottom", f"Secondary periapsis altitude over {f['model'].primaries[1].title()} [km]")
            p.getPlotItem().setLabel("left", "Planar stability parameter ν (clipped ±12; |ν| < 1 stable)")
            # Shaded green linearly stable strip |nu| <= 1
            region = pg.LinearRegionItem((-1.0, 1.0), orientation="horizontal", movable=False,
                                         brush=pg.mkBrush(70, 210, 120, 38), pen=pen((110, 225, 145), 1.0, "dash"))
            p.addItem(region)
        else:
            Xax = C
            Y = np.array([(q["T_days"], np.arcsinh(q["nu"]), q["alt2"])[k] for q in M])
            p.getPlotItem().setLabel("bottom", "Jacobi constant")
            p.getPlotItem().setLabel("left", self.fam_y.currentText())
        self._fxy = (Xax, Y)
        p.plot(Xax, Y, pen=pen((90, 100, 120), 1))
        sp = pg.ScatterPlotItem(Xax, Y, size=8, pen=None, brush=[pg.mkBrush(*stability_color(q["nu"])) for q in M],
                                data=list(range(len(M))))
        sp.sigClicked.connect(lambda _i, pts: len(pts) and self.fly_member(int(pts[0].data())))
        p.addItem(sp)
        if k == 1:
            for v in (-np.arcsinh(1), np.arcsinh(1)):
                p.addItem(pg.InfiniteLine(v, angle=0, pen=pen((120, 200, 140), 1, "dash")))
        self._fsel = p.plot([Xax[f["seed"]]], [Y[f["seed"]]], pen=None, symbol="o", symbolSize=15, symbolBrush=None,
                            symbolPen=pen((255, 255, 255), 2))
        p.getPlotItem().enableAutoRange()

    def _mark_member(self, i):
        if self.fam is not None and getattr(self, "_fxy", None) is not None and i < len(self._fxy[0]):
            self._fsel.setData([self._fxy[0][i]], [self._fxy[1][i]])

    def fly_member(self, i):
        """A member clicked in the family plot becomes the orbit shown."""
        q = self.fam["members"][i]
        self._mark_member(i)
        o = q["sym"]
        T, X = o.path(1600) if o is not None else (q["T"], q["X"])
        m = self.fam["model"]
        self.show_hit(dict(label=f"{self.fam['kind']}, member {i + 1}", model=m, T=T, X=X, C=q["C"], T_days=q["T_days"],
                           nu=f"stability index ν = {q['nu']:.4g}", sym=o, po=q.get("po")))
        self.tabs.setCurrentWidget(self.player)


# =================================================================== cyclers
ROSS_QUICK_PRESETS = [
    ("Earth–Moon: five planar-stable examples (AAS 25-621)", "ross_all"),
    ("Earth–Moon: (3,1) cycler (Ross, AAS 25-621)", "ross_31"),
    ("Earth–Moon: (3,3) cycler (Ross, AAS 25-621)", "ross_33"),
    ("Earth–Moon: (2,1) cycler (Ross, AAS 25-621)", "ross_21"),
    ("Jupiter–Europa: (k1, k2) cyclers", "k1k2:jupiter-europa:2:2"),
    ("Saturn–Titan: (k1, k2) cyclers", "k1k2:saturn-titan:2:2"),
    ("Sun–Mars: (k1, k2) cyclers", "k1k2:sun-mars:2:2"),
    ("Pluto–Charon: (k1, k2) cyclers", "k1k2:pluto-charon:2:2"),
    ("Earth–Moon: resonant orbits 3:1, 2:1 and 3:2", "res:earth-moon"),
]


class CyclersPage(OrbitPage):
    """(k1, k2) cyclers and p:q resonant periodic orbits of a CR3BP system."""
    title = "Cyclers"
    MORE_INPUTS = ("Search details", "Limits (reset to suit the system when it changes)")
    summary = ("Periodic orbits that alternate between the two primaries without manoeuvres: (k1, k2) cyclers through "
               "the L1 gateway and p:q resonant orbits.")
    TYPES = [("Resonant p:q", "resonant"), ("(k1, k2) cycler through L1", "k1k2"),
             ("JPL catalogue, resonant (Earth–Moon)", "jpl")]
    HINTS = {"resonant": "p revolutions about {0} during q revolutions of {1}. The orbit returns to the vicinity of {1} every q revolutions.",
             "k1k2": "Periodic orbits through the L1 gateway: k1 revolutions about {0} and k2 about {1} in each period.",
             "jpl": "Resonant families of the JPL three-body periodic orbit catalogue."}
    SORTS = [("most stable first", "stability"), ("closest to the secondary first", "closest"), ("shortest first", "period")]

    EPH_TEXT = (OrbitPage.EPH_TEXT + " A converged ephemeris arc depends on the start date and duration. "
                "Planar stability in the circular model does not imply long-term stability in the ephemeris model.")

    def __init__(self, win):
        super().__init__(win)
        self.preset_cb = QtWidgets.QComboBox()
        for lbl, key in ROSS_QUICK_PRESETS:
            self.preset_cb.addItem(lbl, key)
        self.preset_btn = _button("Show")
        self.preset_btn.clicked.connect(self.load_ross_preset)
        self.form.addWidget(_group("Examples", [
            ("Example", self.preset_cb),
            self.preset_btn,
        ]))

        self.build_system()
        self.kind = QtWidgets.QComboBox()
        for t, k in self.TYPES:
            self.kind.addItem(t, k)
        self.kind_hint = QtWidgets.QLabel("")
        self.kind_hint.setObjectName("hint")
        self.kind_hint.setWordWrap(True)
        self.res_box = QtWidgets.QWidget()
        res_v = QtWidgets.QVBoxLayout(self.res_box)
        res_v.setContentsMargins(0, 0, 0, 0)
        res_v.setSpacing(4)
        self._res_grid = QtWidgets.QGridLayout()
        self._res_grid.setContentsMargins(0, 0, 0, 0)
        self.resonance_checks = []
        for i, (p, q) in enumerate(RESONANCES):
            cb = QtWidgets.QCheckBox(f"{p}:{q}")
            cb.setChecked((p, q) in [(2, 1), (3, 1), (3, 2), (1, 2)])
            self._res_grid.addWidget(cb, i // 4, i % 4)
            self.resonance_checks.append(((p, q), cb))
        res_v.addLayout(self._res_grid)
        cust_row = QtWidgets.QHBoxLayout()
        self.cust_p = _ispin(5, 1, 15)
        self.cust_q = _ispin(4, 1, 15)
        b_add_pq = _button("+ Add p:q")
        b_add_pq.clicked.connect(self._add_custom_resonance)
        cust_row.addWidget(QtWidgets.QLabel("Custom:"))
        cust_row.addWidget(self.cust_p)
        cust_row.addWidget(QtWidgets.QLabel(":"))
        cust_row.addWidget(self.cust_q)
        cust_row.addWidget(b_add_pq)
        res_v.addLayout(cust_row)

        self.class_box = QtWidgets.QWidget()
        cf = QtWidgets.QFormLayout(self.class_box)
        cf.setContentsMargins(0, 0, 0, 0)
        self.k1, self.k2 = _ispin(3, 1, 12), _ispin(3, 1, 12)
        self.exact_klass = QtWidgets.QCheckBox("This (k1, k2) only")
        self.exact_klass.setToolTip("When unchecked, searches all (k₁, k₂) classes up to the chosen limits.")
        self.exact_klass.setChecked(False)
        self.nC = _ispin(6, 1, 40)
        self.nC.setToolTip("Jacobi constants scanned, at equal steps below that of L1")
        self.pro = QtWidgets.QCheckBox("Prograde at both bodies only")
        self.pro.setChecked(True)
        cf.addRow("k1, up to", self.k1)
        cf.addRow("k2, up to", self.k2)
        self.go = _button("Search cyclers", primary=True)
        self.go.clicked.connect(self.compute)
        self.form.addWidget(_group("Cycler search", [("Type", self.kind), self.kind_hint, self.res_box, self.class_box,
                                                           self.go]))
        self.form.addWidget(_group("Search details", [self.exact_klass, ("Energies scanned", self.nC), self.pro]))
        self.a2max = _spin(1.0, 0.0, 1e9, 1000.0, 0, "km")
        self.a2min = _spin(0.0, 0.0, 1e9, 100.0, 0, "km")
        self.a1min = _spin(0.0, 0.0, 1e9, 100.0, 0, "km")
        self.Tmax = _spin(1.0, 0.01, 1e7, 10.0, 2, "d")
        self.stab = QtWidgets.QCheckBox("Stable orbits only")
        self.sort = QtWidgets.QComboBox()
        for t, k in self.SORTS:
            self.sort.addItem(t, k)
        self.limit = _ispin(40, 1, 300, 10)
        self.l2max, self.l2min, self.l1min = (QtWidgets.QLabel("") for _ in range(3))
        self.form.addWidget(_group("Limits (reset to suit the system when it changes)", [
            (self.l2max, self.a2max), (self.l2min, self.a2min), (self.l1min, self.a1min), ("Longest period", self.Tmax),
            self.stab, ("List", self.sort), ("Keep", self.limit)]))
        self.build_right(["#", "Class", "Period [d]", "C", "ν in plane", "ν vertical", "Lowest, secondary [km]",
                          "Lowest, primary [km]", "Orbit"])
        for col, words in ((4, "A small push within the orbital plane: it stays small when ν is between −1 and 1, and grows when it is not"),
                           (5, "A small push out of the orbital plane: it stays small when ν is between −1 and 1, and grows when it is not")):
            self.table.horizontalHeaderItem(col).setToolTip(words)
        from .cycler_experiment import CyclerExperiment
        self.study = CyclerExperiment(self)
        self.tabs.addTab(self.study, "Orbit explorer")
        self.player.show_ine.setChecked(True)
        self.kind.currentIndexChanged.connect(self.kind_changed)
        self.system_changed()

    def _add_custom_resonance(self):
        pq = (self.cust_p.value(), self.cust_q.value())
        for existing, cb in self.resonance_checks:
            if existing == pq:
                cb.setChecked(True)
                return
        i = len(self.resonance_checks)
        cb = QtWidgets.QCheckBox(f"{pq[0]}:{pq[1]}")
        cb.setChecked(True)
        self._res_grid.addWidget(cb, i // 4, i % 4)
        self.resonance_checks.append((pq, cb))

    def load_ross_preset(self):
        key = self.preset_cb.currentData()
        if not key:
            return
        if key.startswith("ross_"):
            idx = self.system.findData("earth-moon")
            if idx >= 0:
                self.system.setCurrentIndex(idx)
            self.kind.setCurrentIndex(1)
            self.pro.setChecked(True)
            cls_map = {
                "ross_all": [(3, 1), (3, 3), (3, 2), (2, 1), (1, 1)],
                "ross_31": [(3, 1)],
                "ross_33": [(3, 3)],
                "ross_21": [(2, 1)],
            }
            classes = cls_map[key]
            self.k1.setValue(max(c[0] for c in classes))
            self.k2.setValue(max(c[1] for c in classes))
            self.exact_klass.setChecked(len(classes) == 1)
            self.clear("Loading planar-stable examples for the classes in AAS 25-621…")
            self.run("ross_benchmarks_job", self._computed, classes=classes)
        elif key.startswith("k1k2:"):
            _, sys_name, k1s, k2s = key.split(":")
            idx = self.system.findData(sys_name)
            if idx >= 0:
                self.system.setCurrentIndex(idx)
            self.kind.setCurrentIndex(1)
            self.k1.setValue(int(k1s))
            self.k2.setValue(int(k2s))
            self.exact_klass.setChecked(False)
            self.pro.setChecked(True)
            self.nC.setValue(5)
            self.compute()
        elif key.startswith("res:"):
            _, sys_name = key.split(":")
            idx = self.system.findData(sys_name)
            if idx >= 0:
                self.system.setCurrentIndex(idx)
            self.kind.setCurrentIndex(0)
            for pq, cb in self.resonance_checks:
                cb.setChecked(pq in [(3, 1), (2, 1), (3, 2)])
            self.compute()

    def kind_key(self):
        return self.kind.currentData()

    def kind_changed(self, *_):
        k = self.kind_key()
        self.kind_hint.setText(self.HINTS[k].format(*self.scales["names"]))
        self.res_box.setVisible(k != "k1k2")
        self.class_box.setVisible(k == "k1k2")
        for w in (self.exact_klass, self.nC, self.pro):
            w.setEnabled(k == "k1k2")
        s = self.scales
        _set(self.Tmax, round_up(2.4 * s["half_days"] if k == "k1k2" else 4.5 * s["period_days"]))
        _set(self.a2max, round_up((1.0 if k == "resonant" else 1.2) * s["hill_km"]))

    def set_limits(self, s):
        em = self.system_key() == "earth-moon"
        self.kind.model().item(2).setEnabled(em)
        if not em and self.kind_key() == "jpl":
            self.kind.setCurrentIndex(0)
        self.l2max.setText(f"{s['names'][1]}: passes within")
        self.l2min.setText(f"{s['names'][1]}: stays above")
        self.l1min.setText(f"{s['names'][0]}: stays above")
        _set(self.a2min, 100.0)
        _set(self.a1min, 200.0)
        self.kind_changed()

    def _selected_resonances(self):
        return tuple(pq for pq, cb in self.resonance_checks if cb.isChecked())

    def input_key(self):
        return (self.system_key(), self.kind_key(), self._selected_resonances(), self.k1.value(), self.k2.value(),
                self.exact_klass.isChecked(), self.nC.value(), self.pro.isChecked(), self.a2max.value(),
                self.a2min.value(), self.a1min.value(), self.Tmax.value(), self.stab.isChecked(),
                self.sort.currentData(), self.limit.value())

    def compute(self):
        res = self._selected_resonances()
        if self.kind_key() != "k1k2" and not res:
            self.win.log("Cyclers: tick at least one resonance")
            return
        self.clear("Searching…")
        ex_kl = (self.k1.value(), self.k2.value()) if (self.kind_key() == "k1k2" and self.exact_klass.isChecked()) else None
        self.run("cyclers_job", self._computed, guard=self.input_key, system=self.system_key(), kind=self.kind_key(),
                 resonances=res, kmax=(self.k1.value(), self.k2.value()), exact_klass=ex_kl, n_C=self.nC.value(),
                 alt2_min_km=self.a2min.value(), alt2_max_km=self.a2max.value(), alt1_min_km=self.a1min.value(),
                 T_max_days=self.Tmax.value(), max_nu=1.0 if self.stab.isChecked() else None,
                 prograde=self.pro.isChecked(), sort=self.sort.currentData(), limit=self.limit.value())

    def _computed(self, r):
        rows, colors = [], []
        self.hits = []
        for i, o in enumerate(r["hits"]):
            cls = f"{o.tag['p']}:{o.tag['q']}" if "p" in o.tag else f"({o.klass[0]},{o.klass[1]})"
            T, X = o.path(1600)
            self.hits.append(dict(label=f"{cls} cycler of {o.model.primaries[0].title()}–{o.model.primaries[1].title()}", model=o.model,
                                  T=T, X=X, C=o.C, T_days=o.period_days, sym=o, po=None,
                                  nu=f"stability index {o.nu:.4g} in the plane and {o.nu_z:.4g} out of it "
                                     f"({'stable' if o.stable else 'unstable'}); {o.kind}"))
            rows.append([i + 1, cls, f"{o.period_days:,.2f}", f"{o.C:.7f}", f"{o.nu:.3g}", f"{o.nu_z:.3g}",
                         f"{o.altitude2_km:,.0f}", f"{o.altitude1_km:,.0f}", o.kind])
            colors.append((120, 230, 140) if o.stable else None)
        self.table.fill(rows, colors)
        if not rows:
            self.clear(f"{r['found']} cyclers were computed but none is within the limits. Widen them, or tick more resonances."
                       if r["found"] else "No cycler found. Tick more resonances, or scan more energies.")
            return
        self.win.log(f"{r['system']}: {r['matched']} cyclers within the limits, {len(rows)} listed (green: stable)")
        self.table.selectRow(0)
        self.tabs.setCurrentWidget(self.player)

    def problems(self):
        return (["secondary altitude: the lowest must be below the highest"]
                if self.a2min.value() >= self.a2max.value() else [])

    def guarded_buttons(self):
        return [self.go]


# =================================================================== discovery
LOCAL_KINDS = ("lyapunov", "halo-N", "halo-S", "vertical", "dro")
CATALOGUE_KINDS = ("axial", "butterfly", "dragonfly", "dpo", "lpo", "longp", "resonant", "short")
CATALOGUE_SYSTEMS = ("earth-moon", "sun-earth", "sun-mars", "jupiter-europa", "saturn-titan", "saturn-enceladus")
