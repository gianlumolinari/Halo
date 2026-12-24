"""Three-body pages: libration orbits and manifolds, heteroclinic connections."""
from __future__ import annotations


import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import workflows as S
from .views import OrbitPlayer, Scene3D, pen, plot2d, polylines

from .theme import FlowLayout
from .common import Page, SYSTEMS, _button, _date_edit, _group, _ispin, _mjd, _spin

# ================================================================ CR3BP
def draw_system(scene: Scene3D, plot, m, ext, C=None, curves=None):
    """Primaries, libration points and (2D) zero-velocity region."""
    from ..constants import RADIUS
    pts_all = None
    if curves is not None:
        try:
            arrs = [np.asarray(c, float)[:, :3] for c in curves if c is not None and len(c) > 0]
            if arrs:
                pts_all = np.vstack(arrs)
        except Exception:
            pts_all = None
    for x, name, col in ((-m.mu, m.primaries[0], (80, 150, 255)), (1 - m.mu, m.primaries[1], (200, 200, 200))):
        if scene is not None:
            r_true = RADIUS.get(name, 0.0) / max(float(m.lstar), 1e-9)
            legible = 0.026 * ext if name == m.primaries[0] else 0.016 * ext
            r_vis = max(r_true, legible)
            if pts_all is not None:
                d_min = float(np.linalg.norm(pts_all - np.array([x, 0.0, 0.0]), axis=1).min())
                if d_min > r_true > 0.0:
                    r_vis = max(r_true, min(r_vis, 0.78 * d_min))
                elif d_min <= r_true and r_true > 0.0:
                    r_vis = r_true
            scene.body(name, [x, 0, 0], r_vis, col)
            scene.label([x, 0, r_vis + 0.025 * ext], name.capitalize())
        if plot is not None:
            plot.plot([x], [0], pen=None, symbol="o", symbolBrush=col, symbolSize=12 if name == m.primaries[0] else 8)
    for k, (x, y) in S.lagrange_points(m).items():
        if scene is not None:
            scene.points([x, y, 0], (255, 90, 200), 6)
            scene.label([x, y, 0.02 * ext], k, (255, 150, 220))
        if plot is not None:
            plot.plot([x], [y], pen=None, symbol="+", symbolPen=pen((255, 90, 200), 1.5), symbolSize=10)
            t = pg.TextItem(k, color=pg.getConfigOption("foreground"), anchor=(0, 1))
            t.setPos(x, y)
            plot.addItem(t)


def draw_zvc(plot, m, C, xlim, ylim):
    X, Y, G = S.zero_velocity(m, C, xlim, ylim, n=400)
    img = pg.ImageItem((G < 0).T.astype(float) * 0.55)
    img.setRect(QtCore.QRectF(xlim[0], ylim[0], xlim[1] - xlim[0], ylim[1] - ylim[0]))
    img.setColorMap(pg.ColorMap([0, 1], [(0, 0, 0, 0), (120, 130, 150, 255)]))
    img.setLevels((0, 1))
    img.setZValue(-10)
    plot.addItem(img)


ORBIT = (255, 205, 86)                       # the selected orbit


class CR3BPPage(Page):
    title = "Periodic orbits"
    MORE_INPUTS = ("Family details", "Manifold details")

    def __init__(self, win):
        super().__init__(win)
        self.fam = None
        self._fam_curves = []
        self.system = QtWidgets.QComboBox()
        self.system.addItems(SYSTEMS)
        self.point = QtWidgets.QComboBox()
        self.point.addItems(["L1", "L2", "L3"])
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(["lyapunov", "halo-N", "halo-S", "vertical", "dro"])
        from ..special_orbits import periodic_names
        self.stored = periodic_names()                       # families kept with Halo, for the Earth-Moon system
        self.kind.insertSeparator(self.kind.count())
        self.kind.addItems(list(self.stored))
        self.n = _ispin(60, 10, 400, 10)
        self.chk_clearance = QtWidgets.QCheckBox("Leave out orbits that hit a body")
        self.chk_clearance.setChecked(True)
        self.chk_clearance.setToolTip(
            "The equations treat the two bodies as points, so a family can continue below their surfaces. "
            "Clear the box to see those members too."
        )
        self.chk_clearance.toggled.connect(self._reapply_clearance)
        go = _button("Compute family", primary=True)
        go.clicked.connect(self.compute_family)
        self.form.addWidget(_group("Family of periodic orbits", [("System", self.system), ("Libration point", self.point),
                                                                 ("Family", self.kind), go]))
        self.form.addWidget(_group("Family details", [("Members", self.n), self.chk_clearance]))
        self.member = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.member.valueChanged.connect(self.show_member)
        self.Cj = _spin(3.0, 0.0, 10.0, 0.0005, 5)
        self.Cj.setEnabled(False)
        self.Cj.setToolTip("limited to the range of the computed family; the orbit is corrected at this exact energy")
        self.Cj.editingFinished.connect(self.at_jacobi)
        self._po = None
        self.minfo = QtWidgets.QLabel("")
        self.minfo.setObjectName("hint")
        self.minfo.setWordWrap(True)
        self.st = QtWidgets.QCheckBox("Stable (green)")
        self.un = QtWidgets.QCheckBox("Unstable (red)")
        self.un.setChecked(True)
        self.st.setChecked(True)
        self.b_in = QtWidgets.QCheckBox("Branch +1")
        self.b_out = QtWidgets.QCheckBox("Branch −1")
        for b_ in (self.b_in, self.b_out):
            b_.setToolTip("sign of the seed displacement along the eigenvector; the side each branch reaches is "
                          "assessed from a short propagation for the selected orbit")
        self.b_in.setChecked(True)
        self.b_out.setChecked(True)
        self.narc = _ispin(60, 10, 400, 10)
        self.tmax = _spin(4.0, 0.5, 30.0, 0.5, 1, "TU")
        self.pin_btn = _button("Pin this orbit as reference")
        self.pin_btn.clicked.connect(self.pin_orbit)
        self.halo_n, self.halo_s = _button("Continue halo N from the bifurcation"), _button("… halo S")
        self.halo_n.clicked.connect(lambda: self.continue_halo("N"))
        self.halo_s.clicked.connect(lambda: self.continue_halo("S"))
        for b_ in (self.halo_n, self.halo_s):
            b_.setEnabled(False)
            b_.setToolTip("continue the halo family from the refined tangent bifurcation of this Lyapunov family")
        mg = _button("Compute its manifolds")
        self.mg_btn = mg
        mg.clicked.connect(self.compute_manifolds)
        self.eph_revs = _ispin(4, 1, 40)
        self.eph_epoch = _date_edit("2030-01-01")
        self.eph_pts = _ispin(8, 4, 30)
        eb = _button("Move to the ephemeris model")
        eb.clicked.connect(self.to_ephemeris)
        self.eph_btn = eb
        self.form.addWidget(_group("Selected orbit", [("Member", self.member), ("Jacobi constant", self.Cj), self.minfo, mg]))
        self.form.addWidget(_group("Manifold details", [self.st, self.un, self.b_in, self.b_out,
                                                        ("Arcs per branch", self.narc), ("Duration", self.tmax)]))
        self.finish()
        self.scene = Scene3D()
        self.top = plot2d("Rotating frame, x-y (grey: forbidden region at this energy, slice z = 0)", "x [LU]", "y [LU]",
                          equal=True)
        famw = QtWidgets.QWidget()
        fv_ = QtWidgets.QVBoxLayout(famw)
        fv_.setContentsMargins(0, 0, 0, 0)
        fb_ = QtWidgets.QHBoxLayout()
        self.fam_x = QtWidgets.QComboBox()
        self.fam_x.addItems(["Jacobi constant", "continuation index"])
        self.fam_x.currentIndexChanged.connect(lambda *_: self.draw_family())
        fb_.addWidget(QtWidgets.QLabel("Horizontal axis"))
        fb_.addWidget(self.fam_x)
        fb_.addStretch(1)
        fb_.addWidget(self.pin_btn)
        fb_.addWidget(self.halo_n)
        fb_.addWidget(self.halo_s)
        fv_.addLayout(fb_)
        self.famplot = plot2d("Family (click a member; colour: log10 stability index)", "Jacobi constant", "period [days]")
        fv_.addWidget(self.famplot, 1)
        self.stab = plot2d("Floquet multipliers (unit circle; values beyond |λ| = 2 drawn at the edge, labelled)",
                           "Re λ", "Im λ", equal=True)
        self.stab_info = QtWidgets.QLabel("")
        self.stab_info.setWordWrap(True)
        stw = QtWidgets.QWidget()
        sv_ = QtWidgets.QVBoxLayout(stw)
        sv_.addWidget(self.stab, 1)
        sv_.addWidget(self.stab_info)
        self.tabs.addTab(self.scene, "3D")
        self.tabs.addTab(self.top, "Top view")
        self.player = OrbitPlayer()
        self.player.memberShown.connect(self._mark_member)
        self.tabs.addTab(self.player, "Animation")
        self.tabs.addTab(famw, "Family")
        self.tabs.addTab(stw, "Stability")
        self.pinned = None
        from .cr3bp_lab_tabs import CompareTab, SpecialOrbitsTab, _pair
        ew = QtWidgets.QWidget()
        ev = QtWidgets.QVBoxLayout(ew)
        bar = QtWidgets.QWidget()
        flow = FlowLayout(bar, margin=4, hspacing=8, vspacing=4)
        for label, w in (("Revolutions", self.eph_revs), ("Epoch", self.eph_epoch),
                         ("Patch points per revolution", self.eph_pts)):
            flow.addWidget(_pair(label, w))
        flow.addWidget(self.eph_btn)
        bar.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        ev.addWidget(bar)
        self.eph_plot = plot2d("CR3BP orbit and its ephemeris-model counterpart (rotating frame, pulsating units)",
                               "x [LU]", "y [LU]", equal=True)
        self.eph_plot_xz = plot2d("x-z", "x [LU]", "z [LU]", equal=True)
        self.eph_info = QtWidgets.QLabel(
            "Corrects the selected orbit by multiple shooting until it is a natural trajectory of the DE440 ephemeris model, "
            "and shows how far it moves from the periodic orbit.")
        self.eph_info.setWordWrap(True)
        hs = QtWidgets.QHBoxLayout()
        hs.addWidget(self.eph_plot, 3)
        hs.addWidget(self.eph_plot_xz, 2)
        ev.addLayout(hs, 1)
        ev.addWidget(self.eph_info)
        self._eph_tab = ew
        self.compare_tab = CompareTab(self)
        self.special_tab = SpecialOrbitsTab(self)
        self.special_tab.b_open.clicked.connect(lambda: self.open_stored(self.special_tab.key(), self.special_tab.slider.value()))
        from .station_tab import StationKeepingTab
        self.station_tab = StationKeepingTab(self)
        self.tabs.addTab(self.station_tab, "Station-keeping")
        from .torus_tab import TorusTab
        self.torus_tab = TorusTab(self)
        self.tabs.addTab(self.torus_tab, "Tori")
        self.tabs.addTab(self.compare_tab, "Compare")
        self.tabs.addTab(self.special_tab, "More families")
        self.tabs.addTab(ew, "Ephemeris")
        self.tabs.currentChanged.connect(self._on_cr3bp_tab_changed)
        self.tubes = []
        self._labels = {}
        self.system.currentTextChanged.connect(self.preview)
        self.point.currentTextChanged.connect(self._family_inputs_changed)
        self.kind.currentTextChanged.connect(self._family_inputs_changed)
        self.kind.currentTextChanged.connect(self._kind_changed)
        self.preview()

    def theme_changed(self):
        self.station_tab.theme_changed()

    def _on_cr3bp_tab_changed(self, _idx: int):
        # this view has its own inputs
        w = self.tabs.shown()
        self.controls_scroll.setVisible(w is not self.special_tab)

    def _kind_changed(self, k):
        self.point.setEnabled(k != "dro" and k not in self.stored)
        self.n.setEnabled(k not in self.stored)
        if k in self.stored and self.system.currentText() != "earth-moon":
            self.system.setCurrentText("earth-moon")

    def open_stored(self, key, member):
        """A family of `special_orbits` as the family of the page, with this member selected."""
        from ..special_orbits import load
        for box, text in ((self.system, "earth-moon"), (self.kind, load()[key]["name"])):
            box.setCurrentText(text)

        def done(fam):
            self.compute_done(fam)
            self.member.setValue(member)
            self.tabs.setCurrentWidget(self.scene)
        self.run("family", done, guard=self.family_key, system="earth-moon", point=self.point.currentText(),
                 kind=self.kind.currentText(), n=self.n.value())

    def open_orbit(self, po, system, point, kind):
        """An orbit from another page, with the family it belongs to."""
        for box, text in ((self.system, system), (self.point, point), (self.kind, kind)):
            box.setCurrentText(text)

        def done(r):
            self.compute_done(r["family"])
            self.member.setValue(int(np.argmin(np.abs(self.fam.jacobi - po.jacobi) + np.abs(self.fam.period - po.period))))
            self.tabs.setCurrentWidget(self.scene)
        self.run("family_through", done, guard=self.family_key, po=po, n=self.n.value())

    def family_key(self):
        return (self.system.currentText(), self.point.currentText(), self.kind.currentText(), self.n.value())

    def orbit_key(self):
        return (self.family_key(), id(self.fam), id(self._po))

    def _family_inputs_changed(self, *_):
        if self.fam is not None:
            self.win.log("family inputs changed: the shown family no longer matches; compute it again")
            self.preview()

    def preview(self):
        """System only (primaries, libration points) until a family is computed."""
        m = S.cr3bp_model(self.system.currentText())
        self.fam = None
        self._po = None
        self._fam_curves = []
        self.Cj.setEnabled(False)
        self.tubes = []
        self.scene.begin(1.3, grid=False)
        self.top.clear()
        draw_system(self.scene, self.top, m, 1.3)
        self.scene.fit(np.array([[-1.2, -1.2, 0], [1.2, 1.2, 0]]))
        self.minfo.setText("Compute a family to select an orbit.")
        self.player.reset("Compute a family to animate it.")

    def compute_family(self):
        self.run("family", self.compute_done, guard=self.family_key, system=self.system.currentText(),
                 point=self.point.currentText(), kind=self.kind.currentText(), n=self.n.value())

    def compute_done(self, fam):
        self._raw_fam = fam
        self._apply_family(fam)

    def _reapply_clearance(self, *_):
        if getattr(self, "_raw_fam", None) is not None:
            self._apply_family(self._raw_fam)

    def _apply_family(self, raw_fam):
        fam = raw_fam
        dropped = 0
        stored = raw_fam.name in self.stored         # its members are clear of the bodies already
        if getattr(self, "chk_clearance", None) is not None and self.chk_clearance.isChecked() and not stored:
            filtered = raw_fam.filter_non_impacting(min_alt_km=0.0, n=120)
            if len(filtered) >= 1:
                dropped = len(raw_fam) - len(filtered)
                fam = filtered
        self._dropped_impact_count = dropped
        self.fam = fam
        self.tubes = []
        Cs = np.asarray(fam.jacobi)
        self.Cj.blockSignals(True)
        self.Cj.setRange(float(Cs.min()), float(Cs.max()))
        self.Cj.blockSignals(False)
        self.Cj.setEnabled(True)
        self.member.setRange(0, len(fam) - 1)
        self.member.setValue(min(len(fam) // 3, max(0, len(fam) - 1)))
        tang = [b_ for b_ in fam.bifurcations if "tangent" in b_[1] and b_[3] is not None]
        is_lyap = "lyap" in (fam.name or "").lower()
        for b_ in (self.halo_n, self.halo_s):
            b_.setEnabled(bool(tang) and is_lyap)
        # the sweep through the family (at most 120 members, evenly spaced)
        pick = np.unique(np.linspace(0, len(fam) - 1, min(len(fam), 120)).astype(int))
        self._anim_members = list(pick)
        members = [self._anim_member(fam[i]) for i in pick]
        self._fam_curves = [q["X"][:, :3] for q in members]
        self._fam_C = np.asarray(fam.jacobi)[pick]
        self.draw_family()
        self.show_member()
        self.player.set_family(members)
        self.note(f"{len(fam)} orbits" + (f", {dropped} left out (they hit a body)" if dropped else ""))

    @staticmethod
    def _anim_member(o):
        sol, m = o.states(220), o.model
        return dict(T=sol.t, X=sol.x, nu=o.stability if o.stability > 1 + 1e-6 else 0.0,
                    text=f"C = {o.jacobi:.7f}\nperiod {o.period * m.tstar / 86400:,.3f} d\nstability {o.stability:,.4g}")

    def _mark_member(self, i):
        """The member the sweep is showing, in the family plot."""
        if self.fam is not None and getattr(self, "_fam_sel", None) is not None and i < len(self._anim_members):
            k = self._anim_members[i]
            xs = self.fam.jacobi[k] if self.fam_x.currentIndex() == 0 else float(k)
            self._fam_sel.setData([xs], [self.fam.period[k] * self.fam.model.tstar / 86400])

    def draw_family(self):
        fam = self.fam
        if fam is None:
            return
        m = fam.model
        C, P, nu = np.array(fam.jacobi), np.array(fam.period) * m.tstar / 86400, np.array(fam.stability)
        X = C if self.fam_x.currentIndex() == 0 else np.arange(len(C), dtype=float)
        self.famplot.clear()
        self.famplot.addLegend()
        self.famplot.getPlotItem().setLabel("bottom", self.fam_x.currentText())
        cm = pg.colormap.get("plasma")
        lnu = np.log10(np.maximum(nu, 1.0))
        brushes = [pg.mkBrush(cm.map(v)) for v in (lnu - lnu.min()) / (np.ptp(lnu) or 1)]
        self.famplot.plot(X, P, pen=pen((90, 100, 120), 1))
        sp = pg.ScatterPlotItem(X, P, brush=brushes, size=8, pen=None, data=list(range(len(C))))
        sp.sigClicked.connect(lambda _it, pts: pts and self.member.setValue(int(pts[0].data())))
        self.famplot.addItem(sp)
        named = set()
        for i, kind, j, orb in fam.bifurcations:
            label = f"{kind.split(' ')[0]} bifurcation" + ("" if orb is not None else ", position approximate")
            xb = orb.jacobi if (orb is not None and self.fam_x.currentIndex() == 0) else X[i]
            yb = orb.period * m.tstar / 86400 if orb is not None else P[i]
            self.famplot.plot([xb], [yb], pen=None, symbol="d", symbolSize=14,
                              symbolBrush=(255, 230, 90) if orb is not None else (150, 150, 150),
                              name=None if label in named else label)
            named.add(label)
        self._fam_sel = self.famplot.plot([], [], pen=None, symbol="o", symbolSize=16, symbolBrush=None,
                                          symbolPen=pen((255, 255, 255), 2))

    def draw_stability(self, po, D):
        p = self.stab
        p.clear()
        th = np.linspace(0, 2 * np.pi, 300)
        p.plot(np.cos(th), np.sin(th), pen=pen((150, 150, 150), 1, "dash"))
        for lam in D["multipliers"]:
            z = complex(lam)
            r = abs(z)
            zc = z if r <= 2.0 else z / r * 2.15
            p.plot([zc.real], [zc.imag], pen=None, symbol="x" if r > 2 else "o", symbolSize=12,
                   symbolPen=pen((255, 150, 80), 2), symbolBrush=(255, 150, 80))
            if r > 2.0 or r < 0.5:
                t = pg.TextItem(f"{z.real:.3g}{z.imag:+.2g}i", color=pg.getConfigOption("foreground"), anchor=(0, 1))
                t.setPos(zc.real, zc.imag)
                p.addItem(t)
        p.setXRange(-2.6, 2.6)
        p.setYRange(-2.3, 2.3)
        nu = D["stability_indices"]
        fmt = lambda c: f"{c.real:.4f}" if abs(c.imag) < 1e-9 else f"{c.real:.4f}{c.imag:+.4f}i"  # noqa: E731
        cat = S.catalogue_comparison(po, self.system.currentText()) if po.family else None
        cats = "" if not cat else (f" Catalogue ({cat['key']}) member at C = {cat['C']:.9f}: this family corrected at that C "
                                   f"differs by |Δx0| = {cat['dx0']:.1e} LU, |ΔT| = {cat['dT']:.1e} TU; stability "
                                   f"{cat['stability']:.4f} vs {cat['stability_catalogue']:.4f}.")
        self.stab_info.setText(f"Stability indices: {', '.join(fmt(c) for c in nu)}. One-period closure: "
                               f"{D['closure_km']:.2e} km, {D['closure_mms']:.2e} mm/s. "
                               f"{'Unstable: hyperbolic manifolds exist.' if D['unstable'] else 'Not unstable: no hyperbolic manifolds.'}"
                               + cats)

    def pin_orbit(self):
        self.pinned = self._po
        if self._po is not None:
            self.win.log(f"pinned reference orbit: C = {self._po.jacobi:.5f}")
            self.show_orbit()

    def continue_halo(self, branch):
        """Halo family from the refined tangent bifurcation of the shown Lyapunov family (worker job)."""
        def done(fam):
            self.kind.blockSignals(True)
            self.kind.setCurrentText(f"halo-{branch}")
            self.kind.blockSignals(False)
            self.fam = None
            self.compute_done(fam)
        self.run("family", done, guard=self.family_key, system=self.system.currentText(),
                 point=self.point.currentText(), kind=f"halo-{branch}", n=self.n.value())

    def orbit(self):
        return self._po

    def show_member(self, *_):
        if self.fam is None:
            return
        self._po = self.fam[self.member.value()]
        self.tubes = []
        self.Cj.blockSignals(True)
        self.Cj.setValue(self._po.jacobi)
        self.Cj.blockSignals(False)
        self.show_orbit()

    def at_jacobi(self):
        """Member at the typed Jacobi constant (inside the family's range), corrected at that energy."""
        if self.fam is None:
            return
        C = self.Cj.value()

        def done(po, C=C):
            self._po = po
            self.tubes = []
            Cs = np.asarray(self.fam.jacobi)
            self.member.blockSignals(True)
            self.member.setValue(int(np.argmin(abs(Cs - C))))
            self.member.blockSignals(False)
            self.show_orbit()
        self.run("orbit_at_jacobi", done, guard=lambda: (self.family_key(), id(self.fam)), fam=self.fam, Cj=C)

    def show_orbit(self):
        po = self._po
        if po is None:
            return
        for tab in (self.station_tab, self.torus_tab):
            if tab.isVisible():
                tab.orbit_changed()
        try:
            self._labels = L_ = S.branch_labels(po)
            side = lambda t: t.split(" the ")[-1]  # noqa: E731
            for b_, sg in ((self.b_in, 1), (self.b_out, -1)):
                b_.setText(f"Branch {'+1' if sg > 0 else '−1'}: Wᵘ → {side(L_[(False, sg)])}, Wˢ ← {side(L_[(True, sg)])}")
                b_.setToolTip(f"unstable branch {L_[(False, sg)]}; stable branch {L_[(True, sg)]} "
                              "(from a short propagation of this orbit)")
        except ValueError:                                   # not hyperbolic: no manifolds
            self._labels = {}
            self.b_in.setText("Branch +1 (orbit not unstable: no hyperbolic manifolds)")
            self.b_out.setText("Branch −1")
        m = po.model
        X = po.states(400).x
        D = S.orbit_diagnostics(po)
        A, Ak = D["amplitude_lu"], D["amplitude_km"]
        a1, a2 = m.min_altitudes_km(po.states(6000).x)
        p1_nm, p2_nm = m.primaries[0].title(), m.primaries[1].title()
        impact_flag = (a1 < 0.0) or (a2 < 0.0)
        alt_txt = f"min alt: {p1_nm} {a1:,.0f} km, {p2_nm} {a2:,.0f} km"
        if impact_flag:
            alt_txt = f"<span style='color:#ff5b62;font-weight:700;'>It hits a body.</span> {alt_txt}"
        self.minfo.setText(
            f"C = {D['C']:.6f}; period {D['period_tu']:.5f} TU = {D['period_days']:.3f} d; "
            f"Ax, Ay, Az = {Ak[0]:,.0f}, {Ak[1]:,.0f}, {Ak[2]:,.0f} km; stability ν = {D['stability']:.2f}; {alt_txt}"
        )
        self.mg_btn.setEnabled(D["unstable"])
        self.mg_btn.setToolTip("" if D["unstable"] else "this orbit is not unstable: no hyperbolic manifolds")
        self.draw_stability(po, D)
        if getattr(self, "_fam_sel", None) is not None and self.fam is not None:
            i = self.member.value()
            xs = self.fam.jacobi[i] if self.fam_x.currentIndex() == 0 else float(i)
            self._fam_sel.setData([xs], [self.fam.period[i] * m.tstar / 86400])
        ext = max(np.abs(X[:, :3] - [1 - m.mu, 0, 0]).max() * 2, 0.3)
        self.draw(po, X, ext)
        sol = po.states(1200)
        self.player.set_orbit(m, sol.t, sol.x, label=f"{po.family or 'periodic'} orbit", C=po.jacobi, color=ORBIT)
        self.player.set_flow(None, 0.0, show=False)

    def draw(self, po, X, ext):
        m = po.model
        family = [] if self.tubes else self._fam_curves
        allpts = np.vstack([X[:, :3]] + family + [a[:, :3] for t in self.tubes for a in t["arcs"]])
        # the orbits fill the view; a body is kept in it when it is near them
        size = float(np.max(np.ptp(allpts, axis=0)))
        for x in (-m.mu, 1 - m.mu):
            if np.abs(allpts[:, 0] - x).min() < 1.0 * size:
                allpts = np.vstack([allpts, [x, 0.0, 0.0]])
        span = float(np.max(np.ptp(allpts, axis=0))) / 2 + 0.05
        cen = 0.5 * (allpts.min(0) + allpts.max(0))
        self.scene.begin(span, grid=False)
        self.top.clear()
        lim = 1.15 * span
        draw_zvc(self.top, m, po.jacobi, (cen[0] - 3 * lim, cen[0] + 3 * lim), (cen[1] - 3 * lim, cen[1] + 3 * lim))
        draw_system(self.scene, self.top, m, span, curves=[X[:, :3]])
        legend = [(ORBIT, f"{po.family or 'periodic'} orbit, C = {po.jacobi:.4f}")]
        if family:
            # colour: Jacobi constant, in eight steps from dark blue to light blue
            lo, hi = float(np.min(self._fam_C)), float(np.max(self._fam_C))
            step = np.minimum(((self._fam_C - lo) / ((hi - lo) or 1.0) * 8).astype(int), 7)
            shade = [tuple(int(a + (b - a) * k / 7) for a, b in zip((42, 72, 150), (150, 215, 255))) for k in range(8)]
            for k in np.unique(step):
                group = [c for c, q in zip(family, step) if q == k]
                self.scene.lines(group, shade[k], 1.0, 0.55)
                polylines(self.top, group, (*shade[k], 110), 1)
            legend += [(shade[0], f"family, lowest C = {lo:.4f}"), (shade[7], f"family, highest C = {hi:.4f}")]
        for t in self.tubes:
            c = (80, 220, 120) if t["stable"] else (255, 90, 70)
            if t["branch"] < 0:
                c = (40, 160, 90) if t["stable"] else (255, 160, 60)
            self.scene.lines(t["arcs"], c, 1.0, 0.55)
            polylines(self.top, t["arcs"], (*c, 110), 1)
            lab = (f"{'stable' if t['stable'] else 'unstable'} branch {t['branch']:+d}: "
                   f"{self._labels.get((t['stable'], t['branch']), '')}")
            if (c, lab) not in legend:
                legend.append((c, lab))
        self.scene.set_legend(legend)
        self.scene.line(X[:, :3], ORBIT, 3)
        self.top.plot(X[:, 0], X[:, 1], pen=pen(ORBIT, 2.5))
        if self.pinned is not None and self.pinned is not po:
            Xp = self.pinned.states(300).x
            self.scene.line(Xp[:, :3], (170, 170, 170), 1.5, 0.8)
            self.top.plot(Xp[:, 0], Xp[:, 1], pen=pen((170, 170, 170), 1.5, "dash"))
            legend.append(((170, 170, 170), f"pinned reference, C = {self.pinned.jacobi:.5f}"))
            self.scene.set_legend(legend)
        self.scene.fit(allpts)
        self.top.setXRange(cen[0] - lim, cen[0] + lim)
        self.top.setYRange(cen[1] - lim, cen[1] + lim)

    def _ephemeris_done(self, r):
        self._eph = (self.orbit_key(), r)
        m = r["model"]
        for p_ in (self.eph_plot, self.eph_plot_xz):
            p_.clear()
            p_.addLegend()
        b, e = r["cr3bp"], r["synodic"]
        for p_, j in ((self.eph_plot, 1), (self.eph_plot_xz, 2)):
            p_.plot(b[:, 0], b[:, j], pen=pen((90, 200, 255), 2.5), name="CR3BP periodic orbit")
            p_.plot(e[:, 0], e[:, j], pen=pen((255, 150, 80), 1.2),
                    name=f"ephemeris model, {r['revs']} revolutions")
            for x, c_ in ((-m.mu, (80, 150, 255)), (1 - m.mu, (200, 200, 200))):
                p_.plot([x], [0], pen=None, symbol="o", symbolBrush=c_, symbolSize=9)
        pad = 0.25 * np.ptp(np.vstack([b[:, :3], e[:, :3]]), axis=0).max()
        for p_, j in ((self.eph_plot, 1), (self.eph_plot_xz, 2)):
            allp = np.vstack([b[:, [0, j]], e[:, [0, j]]])
            p_.setXRange(allp[:, 0].min() - pad, allp[:, 0].max() + pad)
            p_.setYRange(allp[:, 1].min() - pad, allp[:, 1].max() + pad)
        self.eph_info.setText(
            f"{r['system']}: perturbing bodies {', '.join(b_.capitalize() for b_ in r['bodies'])} "
            f"(centre {r['center'].capitalize()}), epoch {S.mjd2000_to_date(r['epoch'])}, {r['revs']} revolutions. "
            + (f"Converged ({r['method']}) in {r['iterations']} iterations, residual {r['residuals'][-1]:.1e}; "
               if r["ok"] else f"Not converged after {r['iterations']} iterations; ")
            + f"largest distance from the CR3BP orbit {r['max_dev_km']:,.0f} km. Natural trajectory: no impulses.")
        self.tabs.setCurrentWidget(self._eph_tab)

    def to_ephemeris(self):
        po = self.orbit()
        if po is None:
            self.win.log("compute a family and select an orbit first")
            return
        system = self.system.currentText()
        if system not in S.EPHEMERIS_BODIES:
            self.win.log(f"{system}: no ephemeris model in the bundled DE440 kernel set "
                         f"(available: {', '.join(S.EPHEMERIS_BODIES)})")
            return

        self.run("ephemeris_orbit", self._ephemeris_done, guard=self.orbit_key, po=po, system=system, revs=self.eph_revs.value(),
                 epoch_mjd=_mjd(self.eph_epoch), patches_per_rev=self.eph_pts.value())

    def _manifolds_done(self, tubes):
        po = self.orbit()
        self.tubes = tubes
        self.draw(po, po.states(400).x, 1.0)
        arcs = S.manifold_flow(tubes)
        for a in arcs:
            a["color"] = ((80, 220, 120) if a["branch"] > 0 else (40, 160, 90)) if a["stable"] else \
                ((255, 90, 70) if a["branch"] > 0 else (255, 160, 60))
            a["name"] = f"{'stable' if a['stable'] else 'unstable'} branch {a['branch']:+d}"
        self.player.set_flow(arcs, self.tmax.value() * po.model.tstar / 86400)

    def compute_manifolds(self):
        po = self.orbit()
        if po is None:
            self.win.log("compute a family first")
            return
        br = tuple(b for b, c in ((1, self.b_in), (-1, self.b_out)) if c.isChecked())

        self.run("manifold_tubes", self._manifolds_done, guard=self.orbit_key, po=po, stable=self.st.isChecked(), unstable=self.un.isChecked(), branches=br,
                 n_traj=self.narc.value(), t_max=self.tmax.value())
