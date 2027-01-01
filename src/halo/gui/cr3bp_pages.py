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


def _border(V, F, m, C):
    """The zero-velocity curve: the edges of the forbidden part of the plane that lie on 2*Omega = C."""
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    e, times = np.unique(e, axis=0, return_counts=True)
    x, y = V[:, 0], V[:, 1]
    on = np.abs(x * x + y * y + 2 * (1 - m.mu) / np.hypot(x + m.mu, y) + 2 * m.mu / np.hypot(x - 1 + m.mu, y) - C) < 1e-9
    return V[e[(times == 1) & on[e].all(1)]]


def draw_zvc(plot, m, C, xlim, ylim):
    X, Y, G = S.zero_velocity(m, C, xlim, ylim, n=400)
    img = pg.ImageItem((G < 0).T.astype(float) * 0.55)
    img.setRect(QtCore.QRectF(xlim[0], ylim[0], xlim[1] - xlim[0], ylim[1] - ylim[0]))
    img.setColorMap(pg.ColorMap([0, 1], [(0, 0, 0, 0), (120, 130, 150, 255)]))
    img.setLevels((0, 1))
    img.setZValue(-10)
    plot.addItem(img)


ORBIT = (255, 157, 72)                       # the selected orbit


from .family_tools import FamilyTools, columns


class FamilyBox(QtWidgets.QComboBox):
    """The families about one point. A key, or a name of an earlier version in a saved session, selects its family, also at another point."""
    OLD = {"Butterfly": "butterfly", "Dragonfly": "dragonfly", "Fan of six": "fan6", "Cage, six turns": "cage6", "Cage, seven turns": "cage7",
           "Cage, eight turns": "cage8", "Stacked rings": "rings", "Axial, L2": "axial2", "Axial, L4": "axial4", "Vertical, L4": "vertical4"}

    def __init__(self, page):
        super().__init__()
        self._page = page

    def findText(self, text, *a):
        i = super().findText(text, *a)
        if i < 0:
            try:
                self._page.choose(self._page.system.currentText(), self._page.point.currentText(), self.OLD.get(text, text))
            except KeyError:
                pass                                         # a family that no longer exists: the selection stays as it is
            i = self.currentIndex()
        return i

    def setCurrentText(self, text):
        self.setCurrentIndex(self.findText(text))


class CR3BPPage(FamilyTools, Page):
    title = "Periodic orbits"
    MORE_INPUTS = ("Family details", "Manifold details")

    def __init__(self, win):
        super().__init__(win)
        self.fam = None
        self._fam_curves = []
        self.system = QtWidgets.QComboBox()
        self.system.addItems(SYSTEMS)
        self.point = QtWidgets.QComboBox()
        self.point.setToolTip("A libration point, or the smaller of the two primaries")
        self.kind = FamilyBox(self)                          # the families about `point`: the name, and the key of S.family
        from ..special_orbits import names
        self.stored = set(names(periodic=True))              # families kept with Halo, for the Earth-Moon system
        self._fill_places()
        self.n = _ispin(60, 10, 400, 10)
        self.chk_clearance = QtWidgets.QCheckBox("Omit orbits that intersect a primary")
        self.chk_clearance.setChecked(True)
        self.chk_clearance.setToolTip(
            "The primaries are point masses in the equations of motion, so a family can continue below their surfaces. "
            "Clear the box to see those members too."
        )
        self.chk_clearance.toggled.connect(self._reapply_clearance)
        go = _button("Compute family", primary=True)
        go.clicked.connect(self.compute_family)
        self.form.addWidget(_group("Family of periodic orbits", [("System", self.system), ("Orbits about", self.point),
                                                                 ("Family", self.kind), go]))
        self.form.addWidget(_group("Family details", [("Members", self.n), self.chk_clearance]))
        self.member = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.member.valueChanged.connect(self.show_member)
        self.Cj = _spin(3.0, 0.0, 10.0, 0.0005, 12)
        self.Cj.setEnabled(False)
        self.Cj.setToolTip("limited to the range of the computed family; the orbit is corrected at this exact energy")
        self.Cj.editingFinished.connect(lambda: self.at_jacobi(interactive=True))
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
        self.halo_n, self.halo_s = _button("Northern halo from the bifurcation"), _button("Southern halo")
        self.halo_n.clicked.connect(lambda: self.continue_halo("N"))
        self.halo_s.clicked.connect(lambda: self.continue_halo("S"))
        for b_ in (self.halo_n, self.halo_s):
            b_.setEnabled(False)
            b_.setToolTip("continue the halo family from the refined tangent bifurcation of this Lyapunov family")
        mg = _button("Compute its manifolds")
        self.mg_btn = mg
        mg.clicked.connect(self.compute_manifolds)
        from .ephemeris_view import EphemerisView
        self.eph_pts = _ispin(8, 4, 30)
        self.eph = EphemerisView("Correct in the ephemeris model", "Corrects the selected orbit by multiple shooting until it is a "
                                 "ballistic trajectory of the ephemeris model, and shows its maximum distance from the periodic orbit.",
                                 revs=4, revs_max=40, more=[("Patch points per period", self.eph_pts)])
        self.eph_epoch, self.eph_revs, self.eph_btn, self.eph_info = self.eph.date, self.eph.revs, self.eph.go, self.eph.info_text
        self.eph_btn.clicked.connect(self.to_ephemeris)
        self.forbidden = QtWidgets.QCheckBox("Forbidden region in 3D")
        self.forbidden.setToolTip("The surface of zero velocity at the Jacobi constant of the orbit: a spacecraft with this "
                                  "energy cannot cross it")
        self.forbidden.toggled.connect(lambda *_: (self._draw_forbidden(), self._aim()))
        self._zvs, self._legend, self._near, self._whole = [], [], None, None
        self.minfo.hide()
        self.form.addWidget(_group("Selected orbit", [("Member", self.member), ("Jacobi constant", self.Cj), self.minfo,
                                                      self.forbidden, mg]))
        self.setup_scale()
        self.form.addWidget(self.eph.group)
        self.form.addWidget(_group("Manifold details", [self.st, self.un, self.b_in, self.b_out,
                                                        ("Arcs per branch", self.narc), ("Duration", self.tmax)]))
        self.finish()
        self.scene = Scene3D()
        self.top = plot2d("Rotating frame, x-y (grey: forbidden region at this energy, slice z = 0)", "x [LU]", "y [LU]",
                          equal=True)
        self.top.scene().sigMouseClicked.connect(self.pick_top)
        famw = QtWidgets.QWidget()
        fv_ = QtWidgets.QVBoxLayout(famw)
        fv_.setContentsMargins(0, 0, 0, 0)
        self.setup_axes(fv_)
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
        self.player.ask_flow = self.fly_manifolds
        self.tabs.addTab(self.player, "Animation")
        self.tabs.addTab(famw, "Family")
        self.tabs.addTab(stw, "Stability")
        self.pinned = None
        from .cr3bp_lab_tabs import CompareTab, SpecialOrbitsTab
        self.compare_tab = CompareTab(self)
        self.special_tab = SpecialOrbitsTab(self)
        self.special_tab.b_open.clicked.connect(lambda: self.open_stored(self.special_tab.key(), self.special_tab.slider.value()))
        from .station_tab import StationKeepingTab
        self.station_tab = StationKeepingTab(self)
        self.tabs.addTab(self.station_tab, "Station-keeping")
        from .torus_tab import TorusTab
        self.torus_tab = TorusTab(self)
        self.tabs.addTab(self.torus_tab, "Quasi-periodic orbits")
        self.tabs.addTab(self.compare_tab, "Compare")
        self.tabs.addTab(self.special_tab, "More families")
        self.tabs.addTab(self.eph, "Ephemeris")
        self.eph.explain(self.live_text(self.eph, diagram="arcs"))
        self.tabs.currentChanged.connect(self._on_cr3bp_tab_changed)
        self.tabs.currentChanged.connect(self._tab_shown)
        self._tab_shown()
        self.tubes = []
        self._labels = {}
        from .family_theory import family_html
        self._family_html = family_html
        self.stored_text = self.live_text(self.special_tab)
        self.special_tab.fam_cb.currentIndexChanged.connect(self._stored_theory)
        self._stored_theory()
        self.family_text = self.live_text()                  # last: for the tabs without a text of their own
        self.system.currentTextChanged.connect(self._system_changed)
        self.point.currentTextChanged.connect(self._fill_kinds)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self._kind_changed()
        self.preview()

    def theme_changed(self):
        self.station_tab.theme_changed()

    def _on_cr3bp_tab_changed(self, _idx: int):
        # this view has its own inputs
        w = self.tabs.shown()
        self.controls_scroll.setVisible(w is not self.special_tab)

    def _fill_places(self):
        """The libration points and the smaller primary of the system."""
        places, old = S.family_places(self.system.currentText()), self.point.currentText()
        self.point.blockSignals(True)
        self.point.clear()
        self.point.addItems(places)
        self.point.setCurrentText(old if old in places else places[-1] if old and old[0] != "L" else places[0])
        self.point.blockSignals(False)
        self._fill_kinds()

    def _fill_kinds(self, *_):
        """The families about the selected point or body; the kind of family stays the same where it exists."""
        old, was = self.kind.currentData(), self.kind.currentText()
        self.kind.blockSignals(True)
        self.kind.clear()
        for key, name in S.family_choices(self.system.currentText(), self.point.currentText()).items():
            self.kind.addItem(name, key)
        i = self.kind.findData(old)
        self.kind.setCurrentIndex(max(0, i if i >= 0 else QtWidgets.QComboBox.findText(self.kind, was)))
        self.kind.blockSignals(False)
        self.kind.currentIndexChanged.emit(self.kind.currentIndex())

    def _system_changed(self, *_):
        self._fill_places()
        self.preview()

    def _kind_changed(self, *_):
        self._family_theory()
        self._family_inputs_changed()

    def _stored_theory(self, *_):
        from ..special_orbits import entry, title
        key = self.special_tab.key()
        self.stored_text.title = f"Selected family: {title(key)}"
        self.stored_text.set_math(self._family_html("earth-moon", entry(key)["point"], key))

    def _family_theory(self):
        system, point, key = self.system.currentText(), self.point.currentText(), self.kind.currentData()
        self.n.setEnabled(key not in self.stored)
        self.family_text.title = f"Selected family: {S.family_title(system, point, key)}"
        self.family_text.set_math(self._family_html(system, point, key))

    def choose(self, system, point, kind):
        """Set the selectors to a family. A family that is not about `point` (or with `point` None) brings its own point."""
        from ..special_orbits import RENAMED
        kind = RENAMED.get(kind, kind)
        if kind in self.stored:
            system = "earth-moon"
        self.system.setCurrentText(system)
        if point not in S.family_places(system) or kind not in S.family_choices(system, point):
            point = next((p for p in S.family_places(system) if kind in S.family_choices(system, p)), None)
            if point is None:
                raise KeyError(kind)
        self.point.setCurrentText(point)
        self.kind.setCurrentIndex(self.kind.findData(kind))

    def open_stored(self, key, member):
        """A family of `special_orbits` as the family of the page, with this member selected."""
        self.choose("earth-moon", None, key)

        def done(fam):
            self.compute_done(fam)
            self.member.setValue(member)
            self.tabs.setCurrentWidget(self.scene)
        self.run("family", done, guard=self.family_key, system="earth-moon", point=self.point.currentText(), kind=key, n=self.n.value())

    def open_orbit(self, po, system, point, kind):
        """An orbit from another page, with the family it belongs to."""
        self.choose(system, point, kind)

        def done(r):
            self.compute_done(r["family"])
            self.member.setValue(int(np.argmin(np.abs(self.fam.jacobi - po.jacobi) + np.abs(self.fam.period - po.period))))
            self.tabs.setCurrentWidget(self.scene)
        self.run("family_through", done, guard=self.family_key, po=po, n=self.n.value())

    def family_key(self):
        return (self.system.currentText(), self.point.currentText(), self.kind.currentData(), self.n.value())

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
        self._raw_fam = None
        self._fam_curves = []
        self.famplot.clear()
        self.scale_readout.clear()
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
                 point=self.point.currentText(), kind=self.kind.currentData(), n=self.n.value())

    def compute_done(self, fam):
        self._raw_fam = fam
        self._apply_family(fam)

    def _reapply_clearance(self, *_):
        if getattr(self, "_raw_fam", None) is not None:
            self._apply_family(self._raw_fam)

    def _apply_family(self, raw_fam):
        fam = raw_fam
        dropped = 0
        stored = getattr(raw_fam, "key", None) in self.stored            # its members are clear of the bodies already
        if getattr(self, "chk_clearance", None) is not None and self.chk_clearance.isChecked() and not stored:
            filtered = raw_fam.filter_non_impacting(min_alt_km=0.0, n=120)
            if len(filtered) >= 1:
                dropped = len(raw_fam) - len(filtered)
                fam = filtered
        self._dropped_impact_count = dropped
        self._fam_sel = None
        self.fam = fam
        self.tubes = []
        Cs = np.asarray(fam.jacobi)
        self.Cj.blockSignals(True)
        self.Cj.setRange(float(Cs.min()), float(Cs.max()))
        self.Cj.blockSignals(False)
        self.Cj.setEnabled(True)
        self.member.blockSignals(True)
        self.member.setRange(0, len(fam) - 1)
        self.member.setValue(min(len(fam) // 3, max(0, len(fam) - 1)))
        self.member.blockSignals(False)
        tang = [b_ for b_ in fam.bifurcations if "tangent" in b_[1] and b_[3] is not None]
        is_lyap = "lyap" in (fam.name or "").lower()
        for b_ in (self.halo_n, self.halo_s):
            b_.setEnabled(bool(tang) and is_lyap)
        self._samples = [self._anim_member(o) for o in fam.orbits]
        self._data = columns(fam,self._samples)
        members = self.arrange_family()
        self.draw_family()
        self.show_member()
        self.player.set_family(members)
        self.note(f"{len(fam)} orbits" + (f", {dropped} left out (they hit a body)" if dropped else ""))

    @staticmethod
    def _anim_member(o):
        sol, m = o.states(220), o.model
        return dict(T=sol.t, X=sol.x, nu=o.stability if o.stability > 1 + 1e-6 else 0.0,
                    text=f"C = {o.jacobi:.7f}\nperiod {o.period * m.tstar / 86400:,.3f} d\nstability {o.stability:,.4g}")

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
            self.kind.setCurrentIndex(self.kind.findData(f"halo-{branch}"))
            self.kind.blockSignals(False)
            self._family_theory()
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

    def at_jacobi(self, *, interactive=False):
        """Member at the typed Jacobi constant (inside the family's range), corrected at that energy."""
        if self.fam is None:
            return
        C = self.Cj.value()

        options = self.fam.jacobi_candidates(C)
        seed = min(options,key=lambda i:abs(i-self.member.value()))
        if interactive and len(options)>1:
            labels = [f"#{i}   {self._data[i,2]:.5f} d   secondary altitude {self._data[i,5]:,.0f} km" for i in options]
            choice,ok = QtWidgets.QInputDialog.getItem(self,"Choose branch","Nearest sampled members",labels,options.index(seed),False)
            if not ok:
                return
            seed=options[labels.index(choice)]

        def done(po, C=C):
            self._po = po
            self.tubes = []
            Cs = np.asarray(self.fam.jacobi)
            self.member.blockSignals(True)
            self.member.setValue(seed)
            self.member.blockSignals(False)
            self.show_orbit()
        self.run("orbit_at_jacobi", done, guard=lambda: (self.family_key(), id(self.fam)), fam=self.fam, Cj=C, seed_index=seed)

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
        self.minfo.setText("<span style='color:#ff5b62;font-weight:700;'>The orbit intersects a primary.</span>" if impact_flag else "")
        self.minfo.setVisible(impact_flag)
        self._rows = [("Jacobi constant", f"{D['C']:.6f}"), ("Period", f"{D['period_days']:.3f} d ({D['period_tu']:.5f} TU)"),
                      *((f"Amplitude {q}", f"{a_:,.0f} km") for q, a_ in zip("xyz", Ak)),
                      ("Stability index ν", f"{D['stability']:.2f}"),
                      (f"Min. altitude, {p1_nm}", f"{a1:,.0f} km"), (f"Min. altitude, {p2_nm}", f"{a2:,.0f} km")]
        self.show_results()
        self.mg_btn.setEnabled(D["unstable"])
        self.mg_btn.setToolTip("" if D["unstable"] else "this orbit is not unstable: no hyperbolic manifolds")
        self.draw_stability(po, D)
        self.mark_index(self.member.value())
        ext = max(np.abs(X[:, :3] - [1 - m.mu, 0, 0]).max() * 2, 0.3)
        self.draw(po, X, ext)
        sol = po.states(1200)
        self.player.set_orbit(m, sol.t, sol.x, label=f"{po.family or 'periodic'} orbit", C=po.jacobi, color=ORBIT)
        self.player.set_flow(None, 0.0, show=False)

    _rows = ()

    def result_rows(self):
        shown = self.tabs.shown()
        if shown is self.special_tab:                            # it shows another orbit, with its own values
            return []
        return self.eph.result_rows() if shown is self.eph else list(self._rows)

    def _draw_forbidden(self, *_):
        """The zero-velocity surface around what the scene shows."""
        for it in self._zvs:
            if it in self.scene.items:
                self.scene.removeItem(it)
        self._zvs, self._whole = [], None
        po = self.orbit()
        if po is None:
            return
        if not self.forbidden.isChecked():
            self.scene.set_legend(self._legend)
            return
        from ..cr3bp import zero_velocity_surface
        q = zero_velocity_surface(po.model, po.jacobi)
        self._whole = q["vertices"]
        if q["plane_faces"] is None:
            self.win.log("at this Jacobi constant no part of the orbital plane is forbidden; two separate regions above and below it are")
        parts = [((150, 165, 200), "cannot be reached, in the orbital plane", "plane_faces"),
                 ((90, 130, 215), "zero-velocity surface (the outer wall goes on above and below)", "faces")]
        self.scene.set_legend(self._legend + [(c, text) for c, text, k in parts if q[k] is not None])
        for kind, color, alpha in (("plane_", (150, 165, 200), 0.17), ("", (90, 130, 215), 0.11)):
            if q[kind + "faces"] is not None:
                self._zvs.append(self.scene.surface(q[kind + "vertices"], q[kind + "faces"], color, alpha,
                                                    None if kind else q["normals"]))
        if q["plane_faces"] is not None:
            self._zvs.append(self.scene.lines(_border(q["plane_vertices"], q["plane_faces"], po.model, po.jacobi), (190, 215, 255), 2.0, 0.95))

    def _aim(self):
        """The orbits fill the view, or the whole zero-velocity surface when it is shown."""
        pts = self._near if self._whole is None else self._whole
        if pts is not None:
            self.scene.fit(pts)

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
        self._shown = (cen, span)
        self.scene.begin(span, grid=False)
        self.top.clear()
        lim = 1.15 * span
        draw_zvc(self.top, m, po.jacobi, (cen[0] - 3 * lim, cen[0] + 3 * lim), (cen[1] - 3 * lim, cen[1] + 3 * lim))
        draw_system(self.scene, self.top, m, span, curves=[X[:, :3]])
        legend = [(ORBIT, f"{(po.family or 'periodic').replace('halo N', 'northern halo').replace('halo S', 'southern halo')} orbit, C = {po.jacobi:.4f}")]
        if family:
            for i,curve in zip(self._anim_members,family):
                rgb = self._colors[i]
                self.scene.line(curve,rgb,self.stroke.value(),self.opacity.value())
                self.top.plot(curve[:,0],curve[:,1],pen=pen((*rgb,int(self.opacity.value()*255)),self.stroke.value()))
            legend += self._scale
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
        self.scene.line(X[:, :3], (255, 238, 210), 4)
        self.scene.line(X[:, :3], ORBIT, 2)
        self.top.plot(X[:, 0], X[:, 1], pen=pen(ORBIT, 2.5))
        if self.pinned is not None and self.pinned is not po:
            Xp = self.pinned.states(300).x
            self.scene.line(Xp[:, :3], (170, 170, 170), 1.5, 0.8)
            self.top.plot(Xp[:, 0], Xp[:, 1], pen=pen((170, 170, 170), 1.5, "dash"))
            legend.append(((170, 170, 170), f"pinned reference, C = {self.pinned.jacobi:.5f}"))
        self._legend = legend
        self._near = allpts
        self._draw_forbidden()
        self._aim()
        self.top.setXRange(cen[0] - lim, cen[0] + lim)
        self.top.setYRange(cen[1] - lim, cen[1] + lim)

    def _ephemeris_done(self, r):
        self._eph = (self.orbit_key(), r)
        names, a = [q.title() for q in r["model"].primaries], r["altitude_km"]
        rows = [("Initial epoch", S.mjd2000_to_date(r["epoch"])[:10]), ("Duration", f"{r['days']:,.1f} d"),
                ("Maximum distance from the CR3BP orbit", f"{r['max_dev_km']:,.0f} km"),
                (f"Min. altitude, {names[0]}", f"{a[0]:,.0f} km"), (f"Min. altitude, {names[1]}", f"{a[1]:,.0f} km"),
                ("Largest position defect", f"{max(r['gap_km'] * 1e3, 0.001):.3f} m")]
        self.tabs.setCurrentWidget(self.eph)
        self.eph.show_result(r, (f"Converged in {r['iterations']} iterations ({r['method']}); ballistic trajectory. " if r["ok"] else
                                 f"Not converged after {r['iterations']} iterations: the arcs are not continuous. ")
                             + "Bodies: " + ", ".join(q.title() for q in [r["center"], *r["bodies"]]) + ".", rows)
        self.show_results()

    def _tab_shown(self, *_):
        here = self.tabs.shown() is self.eph                    # its inputs and its own background come first there
        if self.form.indexOf(self.eph.group) != 2:
            self.form.removeWidget(self.eph.group)
            self.form.insertWidget(2, self.eph.group)
        self.eph.group.setVisible(here)
        self.background_box.setVisible(not here)

    def to_ephemeris(self):
        po = self.orbit()
        if po is None:
            self.win.log("compute a family and select an orbit first")
            return
        system = self.system.currentText()
        self.run("ephemeris_orbit", self._ephemeris_done, guard=self.orbit_key, po=po, system=system, revs=self.eph_revs.value(),
                 epoch_mjd=_mjd(self.eph_epoch), patches_per_rev=self.eph_pts.value())

    def _manifolds_done(self, tubes):
        po = self.orbit()
        self.tubes = tubes
        self.draw(po, po.states(400).x, 1.0)
        arcs = S.colored_flow(tubes)
        self.player.set_flow(arcs, self.tmax.value() * po.model.tstar / 86400)

    def fly_manifolds(self):
        po = self.orbit()
        if po is not None and not S.orbit_diagnostics(po)["unstable"]:
            self.player.say("This orbit is stable, so it has no manifolds.\nChoose a member with |ν| > 1.")
        elif po is not None:
            self.compute_manifolds()

    def compute_manifolds(self):
        po = self.orbit()
        if po is None:
            self.win.log("compute a family first")
            return
        br = tuple(b for b, c in ((1, self.b_in), (-1, self.b_out)) if c.isChecked())

        self.run("manifold_tubes", self._manifolds_done, guard=self.orbit_key, po=po, stable=self.st.isChecked(), unstable=self.un.isChecked(), branches=br,
                 n_traj=self.narc.value(), t_max=self.tmax.value())
