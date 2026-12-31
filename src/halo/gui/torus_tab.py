"""Tab of the Periodic orbits page: the quasi-periodic orbits around the selected orbit, and how their torus is found."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import constants as K
from .. import cr3bp_advanced as CA
from .. import tori
from .common import _button, _spin
from .frames_text import number
from .theme import FlowLayout, KpiStrip, current_theme
from .torus_text import others, torus_html
from .torus_views import TorusLab

METHODS = (("GMOS: one curve", "gmos"), ("GMOS: frequency and phase", "phased"), ("Whole torus: PDE", "surface"))
KINDS = (("Out of the plane", "vertical"), ("In the plane", "planar"))


class TorusTab(QtWidgets.QWidget):
    def __init__(self, page):
        super().__init__(page)
        from .cr3bp_lab_tabs import _pair
        self.page, self._r, self._for = page, None, None
        self.size = _spin(1000.0, 1.0, 1e7, 500.0, 0, "km")
        self.size.setToolTip("Maximum distance of the invariant curve from its centre, at the initial point of the orbit")
        self.kind = QtWidgets.QComboBox()
        for name, key in KINDS:
            self.kind.addItem(name, key)
        self.kind.setToolTip("A stable planar orbit has two motions around it, each with its own tori")
        self.kind_box = _pair("Motion", self.kind)
        self.method = QtWidgets.QComboBox()
        for name, key in METHODS:
            self.method.addItem(name, key)
        self.method.setToolTip("GMOS: a curve that one revolution turns into itself (Gómez and Mondelo; Olikara and Scheeres).\n"
                               "Frequency and phase: the same for a given frequency, from a chosen point of the torus (Henry and Scheeres).\n"
                               "Whole torus: the equation of the surface, solved at all its points together (Schilder, Osinga and Vogt; "
                               "Baresi, Olikara and Scheeres).")
        self.angles = [_spin(0.0, 0.0, 360.0, 15.0, 0, "°") for _ in range(2)]
        self.angles_box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.angles_box)
        row.setContentsMargins(0, 0, 0, 0)
        for name, w, tip in zip(("Start at θ₀", "θ₁"), self.angles, ("Angle along the periodic orbit of the first point", "Angle around the torus of the first point")):
            w.setToolTip(tip)
            row.addWidget(_pair(name, w))
        self.method.currentIndexChanged.connect(self._method_changed)
        self._last = {}
        self.b_go = _button("Compute the torus", primary=True)
        self.b_go.clicked.connect(self.compute)
        self.expand = _button("Expand views")
        self.expand.clicked.connect(self.open_lab)
        bar = QtWidgets.QWidget()
        flow = FlowLayout(bar, margin=4, hspacing=8, vspacing=4)
        for w in (_pair("Size", self.size), self.kind_box, _pair("Method", self.method), self.angles_box, self.b_go, self.expand):
            flow.addWidget(w)
        bar.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        self._method_changed()
        self.kpi = KpiStrip()
        self.lab = TorusLab()
        self.play = self.lab.play
        self.text = page.live_text(self, lesson=True, diagram="")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(bar)
        lay.addWidget(self.kpi)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.lab)
        lay.addWidget(self.scroll, 1)

    def _method_changed(self, *_):
        self.angles_box.setVisible(self.method.currentData() == "phased")

    def open_lab(self):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Invariant torus: linked views")
        dialog.resize(1120, 790)
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(self.scroll.takeWidget())
        try:
            dialog.exec()
        finally:
            self.play.setChecked(False)
            layout.removeWidget(self.lab)
            self.scroll.setWidget(self.lab)
            self.lab.show()
            dialog.deleteLater()

    # ---- the selected orbit
    def showEvent(self, e):
        super().showEvent(e)
        self.orbit_changed()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.play.setChecked(False)

    def orbit_changed(self):
        po = self.page.orbit()
        key = None if po is None else (po.model.mu, po.model.lstar, po.model.tstar, tuple(po.x0), po.period)
        if po is not None and key == self._for:
            return
        self._for, self._r, self._last = key, None, {}
        self.kpi.set_metrics([])
        self.lab.clear()
        if po is None:
            self.b_go.setEnabled(False)
            self.text.set_math("<p>Compute a family and select an orbit first.</p>")
            return
        modes = []
        for _name, key in KINDS:
            try:
                tori.center_mode(po, key)
                modes.append(key)
            except ValueError:
                pass
        self.kind_box.setVisible(len(modes) == 2)
        if modes and self.kind.currentData() not in modes:
            self.kind.setCurrentIndex(self.kind.findData(modes[0]))
        self.b_go.setEnabled(bool(modes))
        if not modes:
            lam = po.eig()[0]
            self.page.note("no tori around this orbit, see Theory")
            self.text.set_math("<p>There are no quasi-periodic orbits of this kind around the selected orbit. They need a pair of multipliers on the unit circle, "
                               r"$e^{\pm i\alpha}$, besides the two that are always 1. Here the other four are "
                               + ", ".join(f"${number(v.real, 4)}$" if abs(v.imag) < 1e-9 else rf"${number(v.real, 4)}{'+' if v.imag > 0 else '-'}{abs(v.imag):.4f}\,i$" for v in others(lam))
                               + ". Halo orbits and distant retrograde orbits have them; Lyapunov orbits do as long as they are small.</p>")
            return
        X = po.states(300).x[:, :3]
        across = float(np.linalg.norm(X.max(0) - X.min(0)))
        km = min(0.08 * CA.hill_radius(po.model), 0.08 * across) * po.model.lstar
        d = 10.0 ** np.floor(np.log10(km))
        self.size.setSingleStep(d)
        self.size.setValue(round(km / d) * d)
        self.text.set_math("<p>Quasi-periodic orbits exist in the neighbourhood of the selected orbit; each of them fills a two-dimensional invariant torus densely. "
                           "Choose the size of the torus and press Compute the torus.</p>")

    def inputs(self):
        method = self.method.currentData()
        return dict(amplitude_km=self.size.value(), mode=self.kind.currentData(), method=method,
                    phase=tuple(w.value() for w in self.angles) if method == "phased" else (0.0, 0.0))

    def compute(self):
        po = self.page.orbit()
        if po is not None:
            self.page.run("torus_job", self.show_result, guard=lambda: (self._for, tuple(self.inputs().values())), po=po, revolutions=96, **self.inputs())

    # ---- result
    def show_result(self, r):
        self._r = r
        near = [q for q in self._last.values() if q["method"] != r["method"] and q["mode"] == r["mode"] and abs(q["size_km"] - r["size_km"]) < 1e-3 * r["size_km"]]
        r["others"] = [{k: q[k] for k in ("method", "seconds", "unknowns", "circle", "base", "history")} for q in near]
        self._last[r["method"]] = r
        c, m, po = r["circle"], r["orbit"].model, r["orbit"]
        day = m.tstar / K.DAY
        if "track6" not in r:
            r.update(tori.torus_picture(c, r["circles"], len(r["path"]), per_piece=21, full=True))
        self.kpi.set_metrics([("Size", f"{r['size_km']:,.0f} km"), ("One revolution", f"{c.T * day:.4f} days"),
                              ("Once around in", f"{2 * np.pi / abs(c.rho):.2f} revolutions"),
                              ("Largest position defect", f"{1e3 * r['join_km']:.2g} m"), ("Variation of the Jacobi constant", f"{r['jacobi_range']:.1g}")])
        self.lab.load(r)
        self.text.set_math(torus_html(r, current_theme()))

    def theme_changed(self):
        if self._r is not None:
            self.lab.theme_changed()
            self.text.set_math(torus_html(self._r, current_theme()))
