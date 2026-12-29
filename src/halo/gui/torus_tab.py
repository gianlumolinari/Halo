"""Tab of the Periodic orbits page: the quasi-periodic orbits around the selected orbit, and how their torus is found."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import constants as K
from .. import cr3bp_advanced as CA
from .. import tori
from .common import _button, _spin
from .frames_text import Text, number, numbers, power
from .theme import FlowLayout, KpiStrip, current_theme
from .views import Scene3D, pen, plot2d

GOLD, CYAN, SLATE, WHITE, CORAL = (255, 205, 86), (78, 196, 255), (148, 163, 184), (255, 255, 255), (255, 110, 100)
METHODS = (("GMOS: one curve", "gmos"), ("Whole torus: PDE", "surface"))
KINDS = (("Out of the plane", "vertical"), ("In the plane", "planar"))


class TorusTab(QtWidgets.QWidget):
    def __init__(self, page):
        super().__init__(page)
        from .cr3bp_lab_tabs import _pair
        self.page, self._r, self._for = page, None, None
        self.size = _spin(1000.0, 1.0, 1e7, 500.0, 0, "km")
        self.size.setToolTip("Largest distance from the middle of the torus, measured at the start of the orbit")
        self.kind = QtWidgets.QComboBox()
        for name, key in KINDS:
            self.kind.addItem(name, key)
        self.kind.setToolTip("A stable planar orbit has two motions around it, each with its own tori")
        self.kind_box = _pair("Motion", self.kind)
        self.method = QtWidgets.QComboBox()
        for name, key in METHODS:
            self.method.addItem(name, key)
        self.method.setToolTip("GMOS: a curve that one revolution turns into itself (Gómez and Mondelo; Olikara and Scheeres).\n"
                               "Whole torus: the equation of the surface, solved at all its points together (Schilder, Osinga and Vogt; "
                               "Baresi, Olikara and Scheeres).")
        self._last = {}
        self.b_go = _button("Find the torus", primary=True)
        self.b_go.clicked.connect(self.compute)
        bar = QtWidgets.QWidget()
        flow = FlowLayout(bar, margin=4, hspacing=8, vspacing=4)
        for w in (_pair("Size", self.size), self.kind_box, _pair("Method", self.method), self.b_go):
            flow.addWidget(w)
        bar.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        self.kpi = KpiStrip()
        self.scene, self.cut = Scene3D(), plot2d("The start of every revolution, on the curve u(θ)", "x from the orbit [km]", "z from the orbit [km]", equal=True)
        self.play = _button("▶ Play")
        self.play.setCheckable(True)
        self.revs, self.label = QtWidgets.QSlider(QtCore.Qt.Horizontal), QtWidgets.QLabel()
        self.revs.setRange(1, 40)
        self.revs.setPageStep(1)
        self.revs.valueChanged.connect(self.draw_path)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(6, 0, 10, 0)
        for w, s in ((self.play, 0), (self.revs, 1), (self.label, 0)):
            row.addWidget(w, s)
        top = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(top)
        v.setContentsMargins(0, 0, 0, 4)
        v.addWidget(self.scene, 1)
        v.addLayout(row)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(top)
        left.addWidget(self.cut)
        left.setSizes([470, 250])
        self.text = page.live_text(self, lesson=True, diagram="")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(bar)
        lay.addWidget(self.kpi)
        lay.addWidget(left, 1)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._tick)
        self.play.toggled.connect(self._play)

    # ---- the selected orbit
    def showEvent(self, e):
        super().showEvent(e)
        self.orbit_changed()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.play.setChecked(False)

    def orbit_changed(self):
        po = self.page.orbit()
        key = None if po is None else (tuple(po.x0), po.period)
        if po is not None and key == self._for:
            return
        self._for, self._r, self._last = key, None, {}
        self.kpi.set_metrics([])
        self.scene.begin(extent=1.0, grid=False)
        self.cut.clear()
        self.play.setChecked(False)
        for w in (self.play, self.revs):
            w.setEnabled(False)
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
                               + ", ".join(f"${number(v.real, 4)}$" if abs(v.imag) < 1e-9 else rf"${number(v.real, 4)}{'+' if v.imag > 0 else '-'}{abs(v.imag):.4f}\,i$" for v in _others(lam))
                               + ". Halo orbits and distant retrograde orbits have them; Lyapunov orbits do as long as they are small.</p>")
            return
        X = po.states(300).x[:, :3]
        across = float(np.linalg.norm(X.max(0) - X.min(0)))
        km = min(0.08 * CA.hill_radius(po.model), 0.08 * across) * po.model.lstar
        d = 10.0 ** np.floor(np.log10(km))
        self.size.setSingleStep(d)
        self.size.setValue(round(km / d) * d)
        self.text.set_math("<p>Around the selected orbit there are orbits that never close: they wind around it and fill a torus. "
                           "Choose how far they may go from the orbit and press Find the torus.</p>")

    def inputs(self):
        return dict(amplitude_km=self.size.value(), mode=self.kind.currentData(), method=self.method.currentData())

    def compute(self):
        po = self.page.orbit()
        if po is not None:
            self.page.run("torus_job", self.show_result, guard=lambda: (self._for, tuple(self.inputs().values())), po=po, **self.inputs())

    # ---- result
    def show_result(self, r):
        self._r = r
        other = self._last.get("surface" if r["method"] == "gmos" else "gmos")
        same = other is not None and other["mode"] == r["mode"] and abs(other["size_km"] - r["size_km"]) < 1e-3 * r["size_km"]
        r["other"] = {k: other[k] for k in ("method", "seconds", "unknowns", "circle", "history")} if same else None
        self._last[r["method"]] = r
        c, m, po = r["circle"], r["orbit"].model, r["orbit"]
        day = m.tstar / K.DAY
        self.kpi.set_metrics([("Size", f"{r['size_km']:,.0f} km"), ("One revolution", f"{c.T * day:.4f} days"), ("Periodic orbit", f"{po.period * day:.4f} days"),
                              ("Once around the torus in", f"{2 * np.pi / abs(c.rho):.2f} revolutions"),
                              ("Unknowns", f"{r['unknowns']:,}"), ("Computed in", f"{r['seconds']:.2f} s")])
        for w in (self.play, self.revs):
            w.setEnabled(True)
        self.revs.setRange(1, len(r["path"]))
        self.scene.begin(extent=1.0, grid=False)
        S = r["surface"]
        ring = np.concatenate([S, S[:, :1]], axis=1)
        self.scene.lines([ring[j] for j in range(0, len(S), 2)], CYAN, 1.4, 0.45)
        flow = np.swapaxes(S, 0, 1)
        self.scene.lines([flow[j] for j in range(0, flow.shape[0], 3)], CYAN, 1.2, 0.35)
        self.scene.line(po.states(400).x[:, :3], GOLD, 2.4)
        body = m.primaries[1]
        self.scene.body(body, np.array([1.0 - m.mu, 0.0, 0.0]), K.RADIUS.get(body, 1737.0) / m.lstar)
        self._path = self._dot = None
        self.scene.fit(S.reshape(-1, 3))
        self.scene.set_legend([(GOLD, "Periodic orbit"), (CYAN, "Torus"), (WHITE, "One quasi-periodic orbit"), (CORAL, "Start of each revolution")])
        self.draw_path()
        self.text.set_math(torus_html(r, current_theme()))

    def theme_changed(self):
        if self._r is not None:
            self.show_result(self._r)

    def draw_path(self, *_):
        r = self._r
        if r is None:
            return
        k, m = self.revs.value(), r["orbit"].model
        self.label.setText(f"{k} revolution{'s' if k > 1 else ''}")
        for it in (self._path, self._dot):
            if it is not None:
                self.scene.removeItem(it)
        cross = r["crossings"]
        self._path = self.scene.line(np.vstack([r["path"][:k].reshape(-1, 3), cross[k:k + 1, :3]]), WHITE, 1.2, 0.8)
        self._dot = self.scene.points(cross[:k + 1, :3], CORAL, 8)
        a, b, names = _plane(r)
        centre = r["orbit"].x0[:3]
        flat = lambda X: ((X[:, a] - centre[a]) * m.lstar, (X[:, b] - centre[b]) * m.lstar)  # noqa: E731
        p = self.cut
        p.clear()
        p.setLabel("bottom", f"{names[0]} from the orbit [km]")
        p.setLabel("left", f"{names[1]} from the orbit [km]")
        u = r["circle"].evaluate(np.linspace(0, 2 * np.pi, 200))
        p.plot(*flat(u), pen=pen(CYAN, 2.0))
        lin = r["linear"]
        p.plot(*flat(np.vstack([lin, lin[:1]])), pen=pen(SLATE, 1.2, "dash"))
        p.plot([0], [0], pen=None, symbol="o", symbolSize=9, symbolBrush=GOLD, symbolPen=None)
        p.plot(*flat(cross[:k + 1]), pen=None, symbol="o", symbolSize=6, symbolBrush=CORAL, symbolPen=None)
        p.plot(*flat(cross[k:k + 1]), pen=None, symbol="o", symbolSize=12, symbolBrush=CORAL, symbolPen=None)

    def _play(self, on):
        self.play.setText("❚❚ Stop" if on else "▶ Play")
        self._timer.start() if on else self._timer.stop()

    def _tick(self):
        s = self.revs
        s.setValue(s.minimum() if s.value() == s.maximum() else s.value() + 1)


def _others(lam):
    """The four multipliers that are not the pair at 1."""
    return sorted(lam[np.argsort(np.abs(lam - 1.0))[2:]], key=lambda v: (-abs(v), -v.imag))


def _plane(r):
    """The two coordinates in which the curve u(θ) is widest."""
    U = r["circle"].U[:, :3]
    a, b = sorted(np.argsort(np.ptp(U, axis=0))[1:])
    return a, b, ("xyz"[a], "xyz"[b])


def torus_html(r, theme):
    T, c, po, m = Text(theme), r["circle"], r["orbit"], r["orbit"].model
    day, N, M = m.tstar / K.DAY, r["circle"].N, r["circles"].shape[0]
    al, w = r["alpha"], r["vector"]
    T.title("Quasi-periodic orbits")
    if r["size_km"] < 0.9 * r["asked_km"]:
        T.par(f"<b>Newton's method found tori up to {r['size_km']:,.0f} km here, not up to the {r['asked_km']:,.0f} km asked for. The largest one is shown.</b>")
    T.head("Which orbits have them", False)
    T.par(r"A small deviation $\delta$ from the periodic orbit becomes $M\delta$ after one period, where $M$ is the monodromy matrix. Two of the six multipliers, the eigenvalues of $M$, are always 1. The others:")
    T.lines([rf"\lambda_{k + 1}&=" + (number(v.real, 5) if abs(v.imag) < 1e-9 else rf"{number(v.real, 5)}{'+' if v.imag > 0 else '-'}{abs(v.imag):.5f}\,i") for k, v in enumerate(_others(r["multipliers"]))])
    T.par(rf"A pair on the unit circle is $\lambda=e^{{\pm i\alpha}}$, here with $\alpha={number(al, 6)}$ rad. Along its eigenvector $\mathbf{{w}}$ a deviation neither grows nor shrinks, it turns.")
    T.head("The motion close to the orbit")
    T.par(r"The deviations made from the eigenvector $M\mathbf{w}=e^{i\alpha}\mathbf{w}$ lie on a closed curve, with the angle $\theta$ as its parameter and the size $A$:")
    T.eq(r"\delta(\theta)=A\,\mathrm{Re}\left(\mathbf{w}\,e^{i\theta}\right)=A\,(\mathbf{w}_r\cos\theta-\mathbf{w}_i\sin\theta)")
    T.par("One period later:")
    T.lines([r"M\,\delta(\theta)&=A\,\mathrm{Re}(M\mathbf{w}\,e^{i\theta})", r"&=A\,\mathrm{Re}(\mathbf{w}\,e^{i\alpha}e^{i\theta})", r"&=\delta(\theta+\alpha)"])
    T.par("Every point moves on by the same angle, so the curve as a whole comes back to itself. Seen over the whole period it sweeps a tube that closes: a torus. In numbers, with the position part of length 1:")
    T.eq(rf"\mathbf{{w}}_r={numbers(w.real, 4)}\,,\qquad \mathbf{{w}}_i={numbers(w.imag, 4)}")
    if r["method"] == "surface":
        _surface_theory(T, r)
        return T.html()
    T.head("What Halo looks for (method GMOS)", False)
    T.par(r"Far from the orbit the curve is no longer an ellipse, and the time and the angle change. So look for a curve $\mathbf{u}(\theta)$, a time $T$ and an angle $\rho$ with")
    T.eq(r"\varphi_T\left(\mathbf{u}(\theta)\right)=\mathbf{u}(\theta+\rho)\qquad\mathrm{for\ every}\ \theta")
    T.par(r"$\varphi_T(\mathbf{x})$ is the state after flying from $\mathbf{x}$ for the time $T$. In the plot below the picture the dashed curve is the ellipse of the linear motion, the blue one is $\mathbf{u}(\theta)$.")
    T.head("A curve in the computer")
    T.par(rf"The curve is kept as ${N}$ states $\mathbf{{u}}_j=\mathbf{{u}}(2\pi j/{N})$. Between them it is a Fourier series, and turning it by $\rho$ multiplies each coefficient by $e^{{ik\rho}}$:")
    T.lines([rf"\mathbf{{c}}_k&=\frac{{1}}{{{N}}}\sum_{{j=0}}^{{{N - 1}}}\mathbf{{u}}_j\,e^{{-2\pi i\,jk/{N}}}", rf"\mathbf{{u}}(\theta+\rho)&=\sum_{{k=-{N // 2}}}^{{{N // 2}}}\mathbf{{c}}_k\,e^{{ik\rho}}\,e^{{ik\theta}}"])
    T.par(rf"The unknowns are $6\cdot{N}+2={6 * N + 2}$ numbers: the states, $T$ and $\rho$. The conditions are the $6\cdot{N}={6 * N}$ differences")
    T.eq(r"\mathbf{F}_j=\varphi_T(\mathbf{u}_j)-\mathbf{u}(\theta_j+\rho)=0")
    T.head("Which torus")
    T.par("These have many solutions, a family with four parameters: how large the torus is, its energy, which point of the curve is called θ = 0, and at which moment of the flight the curve is taken. Four conditions choose one:")
    T.lines([r"\frac{1}{N}\sum_j\left|\mathbf{r}_j-\bar{\mathbf{r}}\right|^2&=s^2", r"\frac{1}{N}\sum_j C(\mathbf{u}_j)&=C_0", r"\sum_j(\mathbf{u}_j-\mathbf{u}^0_j)\cdot\frac{d\mathbf{u}^0_j}{d\theta}&=0", r"\sum_j(\mathbf{u}_j-\mathbf{u}^0_j)\cdot\mathbf{f}(\mathbf{u}^0_j)&=0"])
    T.par(rf"$\mathbf{{r}}_j$ is the position in $\mathbf{{u}}_j$ and $\bar{{\mathbf{{r}}}}$ their mean, $C_0={number(po.jacobi, 6)}$ the Jacobi constant of the periodic orbit, $\mathbf{{u}}^0$ the curve before the "
          r"correction and $\mathbf{f}$ the equations of motion. The last two say: do not slide along the curve, do not slide along the flight.")
    T.head("Newton's method")
    grow = r["growth"]
    T.par(("An error grows about " + (f"{2 * grow:,.0f}" if grow > 5 else f"{max(grow, 1.0) * 2:.1f}") + f" times in one revolution. " if grow > 5 else "")
          + f"The revolution is cut into {M} pieces with a curve at the start of each, as in multiple shooting (page Differential correction). The start is the linear curve, enlarged in steps. The largest gap in the last of them, in km:")
    T.eq(r"\;\rightarrow\;".join(power(h * m.lstar) if h * m.lstar < 0.01 else number(h * m.lstar, 2) for h in r["history"]))
    T.head("The result", False)
    T.lines([rf"T&={number(c.T, 6)}={number(c.T * day, 4)}\ \mathrm{{days}}", rf"\rho&={number(c.rho, 6)}\ \mathrm{{rad}}={number(np.degrees(c.rho), 3)}^\circ"])
    T.par(rf"The periodic orbit has the period ${number(po.period * day, 4)}$ days and $\alpha={number(np.degrees(al), 3)}^\circ$: the larger the torus, the further its numbers are from these. A spacecraft goes once around the "
          rf"tube in $2\pi/\rho={number(2 * np.pi / abs(c.rho), 3)}$ revolutions. If this number is not a fraction of whole numbers the orbit never closes, and it fills the torus.")
    T.par(rf"Check: states between the {N} points, flown for $T$ piece by piece, arrive within ${power(max(r['between'], 1e-16) * m.lstar)}$ km of the curve.")
    _compared(T, r)
    T.head("What they are good for", False)
    T.par("Around every halo orbit there is a whole family of them, so a mission can choose the size and the phase, for example to stay out of an eclipse. Two spacecraft on the same torus stay close together. "
          "Gaia and Planck flew orbits of this kind about the Sun–Earth point L2.")
    T.par("<i>Sources: Gómez and Mondelo, Physica D 157 (2001), 283. Olikara and Scheeres, Advances in the Astronautical Sciences 145 (2012), 911. "
          "Baresi, Olikara and Scheeres, J. Astronaut. Sci. 65 (2018), 157, compare the methods.</i>")
    return T.html()


NAMES = {"gmos": "GMOS", "surface": "the whole torus"}


def _compared(T, r):
    """The two methods side by side, when both were used on this orbit."""
    q = r["other"]
    T.head("The two methods", False)
    if q is None:
        T.par("Choose the other method and press Find the torus again: the two results are then compared here.")
        return
    a, b, m = r["circle"], q["circle"], r["orbit"].model
    T.par("Both were used on this torus. They share no step after the linear motion, so their agreement checks both:")
    T.lines([rf"\Delta T&={power(max(abs(a.T - b.T) * m.tstar, 1e-12))}\ \mathrm{{s}}", rf"\Delta\rho&={power(max(abs(a.rho - b.rho), 1e-16))}\ \mathrm{{rad}}"])
    for z in (r, q):
        T.par(f"{NAMES[z['method']][:1].upper() + NAMES[z['method']][1:]}: {z['unknowns']:,} unknowns, {z['seconds']:.2f} s.")


def _surface_theory(T, r):
    c, m, G = r["circle"], r["orbit"].model, r["grid"]
    n0, n1 = G.shape[:2]
    w0 = 2 * np.pi / c.T
    T.head("What Halo looks for (method: the whole torus)", False)
    T.par(r"The torus is a surface $\mathbf{u}(\theta_0,\theta_1)$: $\theta_0$ goes along the orbit, $\theta_1$ around the tube. On it both angles grow evenly with time, "
          r"$\dot{\theta}_0=\omega_0$ and $\dot{\theta}_1=\omega_1$. The velocity along the surface must be the one of the equations of motion $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x})$. The chain rule gives a partial "
          "differential equation, the invariance equation:")
    T.eq(r"\omega_0\,\frac{\partial\mathbf{u}}{\partial\theta_0}+\omega_1\,\frac{\partial\mathbf{u}}{\partial\theta_1}=\mathbf{f}(\mathbf{u})")
    T.par("No trajectory is flown. This is the difference from GMOS, where the time of flight does the first derivative.")
    T.head("A surface in the computer")
    T.par(rf"The surface is kept at ${n0}\times{n1}$ points. In each direction the values are a Fourier series, so a derivative is a product with a matrix:")
    T.eq(r"\left(\frac{\partial\mathbf{u}}{\partial\theta_0}\right)_{ij}=\sum_k D^{(0)}_{ik}\,\mathbf{u}_{kj}\,,\qquad\left(\frac{\partial\mathbf{u}}{\partial\theta_1}\right)_{ij}=\sum_k D^{(1)}_{jk}\,\mathbf{u}_{ik}")
    T.par(rf"This turns the equation into $6\cdot{n0}\cdot{n1}={G.size:,}$ equations for the ${G.size:,}$ numbers of the states and the two frequencies.")
    T.head("Which torus")
    T.par("The same four conditions as in GMOS choose one torus of the family: its size, its Jacobi constant, and where each of the two angles is zero:")
    T.lines([r"\frac{1}{N_1}\sum_j\left|\mathbf{r}_{0j}-\bar{\mathbf{r}}_0\right|^2&=s^2", r"\frac{1}{N_1}\sum_j C(\mathbf{u}_{0j})&=C_0", r"\sum_{ij}(\mathbf{u}_{ij}-\mathbf{u}^0_{ij})\cdot\frac{\partial\mathbf{u}^0_{ij}}{\partial\theta_0}&=0",
             r"\sum_{ij}(\mathbf{u}_{ij}-\mathbf{u}^0_{ij})\cdot\frac{\partial\mathbf{u}^0_{ij}}{\partial\theta_1}&=0"])
    T.head("Newton's method")
    T.par(r"A change $\delta\mathbf{u}$ of the surface changes the difference of the two sides by")
    T.eq(r"\omega_0\frac{\partial\,\delta\mathbf{u}}{\partial\theta_0}+\omega_1\frac{\partial\,\delta\mathbf{u}}{\partial\theta_1}-\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{u}+\frac{\partial\mathbf{u}}{\partial\theta_0}\,\delta\omega_0+\frac{\partial\mathbf{u}}{\partial\theta_1}\,\delta\omega_1")
    T.par("The start is the linear motion, enlarged in steps. The largest difference in the last of them, in the units of the problem:")
    T.eq(r"\;\rightarrow\;".join(power(max(h, 1e-16)) for h in r["history"]))
    T.head("The result", False)
    T.lines([rf"\omega_0&={number(w0, 6)}\,,\quad T=2\pi/\omega_0={number(c.T * m.tstar / K.DAY, 4)}\ \mathrm{{days}}", rf"\omega_1&={number(c.rho / c.T, 6)}\,,\quad\rho=2\pi\,\omega_1/\omega_0={number(np.degrees(c.rho), 3)}^\circ"])
    T.par(rf"Check: states between the points, now really flown for $T$ piece by piece, arrive within ${power(max(r['between'], 1e-16) * m.lstar)}$ km of the surface.")
    T.par("An unstable orbit does no harm here, because no error can grow along a flight. The price is a much larger system of equations. Orbits with a close pass need so many points that GMOS is the better choice.")
    _compared(T, r)
    T.par("<i>Sources: Schilder, Osinga and Vogt, SIAM J. Appl. Dyn. Syst. 4 (2005), 459. Olikara and Howell, AAS 10-120 (2010). Baresi, Olikara and Scheeres, J. Astronaut. Sci. 65 (2018), 157.</i>")
