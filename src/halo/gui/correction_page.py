"""Page: how a guess becomes a periodic orbit, and one orbit a family, with every matrix of every step."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import constants as K
from .. import cr3bp_advanced as CA
from ..rotations import matrix_tex
from .common import SYSTEMS, Page, _button, _group, _ispin, _spin, system_label
from .tex import section
from .views import Scene3D, pen, plot2d

GOLD, CYAN, EMERALD, CORAL, SLATE = (255, 205, 86), (78, 196, 255), (74, 222, 128), (255, 110, 100), (148, 163, 184)
FAMILIES = (("Halo about L1", "L1_halo"), ("Halo about L2", "L2_halo"), ("Lyapunov about L1", "L1_lyapunov"),
            ("Lyapunov about L2", "L2_lyapunov"), ("Distant retrograde", "dro"))


# ------------------------------------------------------------------ numbers in LaTeX
def sci(v, digits=3):
    """1.234 × 10⁻⁵ in LaTeX; plain digits for ordinary sizes."""
    v = float(v)
    if not np.isfinite(v):
        return r"\infty"
    if v == 0 or 1e-3 <= abs(v) < 1e5:
        return f"{v:.6f}" if abs(v) < 1e3 else f"{v:.2f}"
    m, e = f"{v:.{digits}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def column(v, f=sci):
    return matrix_tex([[f(x)] for x in v])


def fixed(digits):
    return lambda x: f"{x:.{digits}f}"


def _head(text, more=False):
    return section(text, more)


def _par(text):
    return f"<p style='margin:0 0 6px 0; line-height:20px;'>{text}</p>"


# ------------------------------------------------------------------ one Newton step
def newton_html(dc, k):
    """Step k of the correction with its matrices."""
    its, it = dc["iterations"], dc["iterations"][k]
    m, spatial = dc["model"], dc["is_3d"]
    last = k == len(its) - 1
    x, Th = it["x0"], it["Th"]
    names = r"\begin{bmatrix}x_0\\\dot{y}_0\\T/2\end{bmatrix}" if spatial else r"\begin{bmatrix}\dot{y}_0\\T/2\end{bmatrix}"
    X = [x[0], x[4], Th] if spatial else [x[4], Th]
    cond = r"\begin{bmatrix}y\\\dot{x}\\\dot{z}\end{bmatrix}_{t=T/2}" if spatial else r"\begin{bmatrix}y\\\dot{x}\end{bmatrix}_{t=T/2}"
    symbols = (r"\begin{bmatrix}\Phi_{21}&\Phi_{25}&\dot{y}\\\Phi_{41}&\Phi_{45}&\ddot{x}\\\Phi_{61}&\Phi_{65}&\ddot{z}\end{bmatrix}" if spatial else
               r"\begin{bmatrix}\Phi_{25}&\dot{y}\\\Phi_{45}&\ddot{x}\end{bmatrix}")
    held = f"$z_0={x[2]:.6f}$" if spatial else f"$x_0={x[0]:.6f}$"
    out = [f"<p style='margin:0 0 4px 0; font-size:16px;'><b>Iteration {k} of {len(its) - 1}</b></p>",
           _head("The unknowns"),
           _par(f"{'The first guess' if k == 0 else 'After the last step'}, with {held} held so that one orbit of the family is picked:"),
           f"$$X_{k}={names}={column(X, fixed(10))}$$",
           _head("Fly half a period and look"),
           _par("The orbit starts on the $xz$ plane at a right angle. It closes if it meets that plane at a right angle again, so these must be zero:"),
           f"$$F(X_{k})={cond}={column(it['F'])}$$",
           _par(rf"$\|F\|={sci(it['residual'])}$. Flown for a whole period, the orbit misses its start by ${sci(it['closure_km'])}$ km.")]
    if last and dc["converged"]:
        out += [_head("Done"),
                _par(rf"$\|F\|<10^{{-11}}$: the orbit is periodic. Its period is ${it['period_days']:.6f}$ days and its Jacobi constant "
                     rf"$C={it['C_J']:.9f}$; along the orbit $C$ changes by ${sci(it['jacobi_drift'], 1)}$, which is the error of the integration.")]
        if len(its) > 3:
            r = [q["residual"] for q in its]
            out.append(_par(r"The errors were " + ", ".join(f"${sci(q, 1)}$" for q in r) + ". Close to the solution each is about the square of the one "
                            "before, times a constant: the number of correct digits doubles."))
        return "".join(out)
    if it["step"] is None:
        return "".join(out + [_head("No way on"), _par("No part of Newton's step makes the error smaller, or the largest number of iterations is reached. The "
                                                         "guess is too far from an orbit: move it closer.")])
    n = its[k + 1]
    Xn = [n["x0"][0], n["x0"][4], n["Th"]] if spatial else [n["x0"][4], n["Th"]]
    out += [_head("How the miss depends on the unknowns"),
            f"$$DF={symbols}={matrix_tex([[sci(q) for q in row] for row in it['DF']])}$$",
            _par(r"$\Phi_{ij}$ says how much number $i$ of the state at $T/2$ moves when number $j$ of the start moves by one unit; the state is "
                 r"$(x,y,z,\dot{x},\dot{y},\dot{z})$. In the last column the end time moves, and the state moves along the trajectory: these are its rates."),
            _head("Newton's step"),
            f"$$\\Delta X=-DF^{{-1}}F={column(it['step'])}$$"]
    a, cond = it["taken"], it["cond_J"]
    if a < 1:
        out.append(_par(rf"The whole step would make $\|F\|$ larger, so ${a:g}$ of it is taken."))
    out += [f"$$X_{{{k + 1}}}=X_{k}+{'' if a == 1 else f'{a:g}' + chr(92) + ','}\\Delta X={column(Xn, fixed(10))}$$",
            _par((rf"The condition number of $DF$ is ${sci(cond, 1) if cond >= 1e5 else f'{cond:.1f}'}$: about ${int(np.log10(max(cond, 1.0)))}$ of the 16 digits of "
                  "a computer number are lost in this step. " if np.isfinite(cond) else "$DF$ is singular here. ")
                 + f"One time unit is {m.tstar / K.DAY:.4f} days, one length unit {m.lstar:,.0f} km.")]
    return "".join(out)


# ------------------------------------------------------------------ one step along the family
def continuation_html(pa, k):
    mem, q = pa["members"], pa["members"][k]
    spatial = pa["is_3d"]
    U = r"\begin{bmatrix}x_0\\z_0\\\dot{y}_0\\T/2\end{bmatrix}" if spatial else r"\begin{bmatrix}x_0\\\dot{y}_0\\T/2\end{bmatrix}"
    n = "four" if spatial else "three"
    c = "three" if spatial else "two"
    f8 = fixed(8)
    out = [f"<p style='margin:0 0 4px 0; font-size:16px;'><b>Member {k + 1} of {len(mem)}</b></p>",
           _head("One unknown more than conditions"),
           _par(f"Now nothing is held: {n} unknowns and {c} conditions leave a curve of solutions, the family. Lengths and speeds are in Hill radii "
                "of the smaller body here, so that all unknowns have a similar size."),
           f"$$U_{{{k + 1}}}={U}={column(q['U'], f8)}$$",
           _par(rf"$C={q['C_J']:.6f}$, period ${q['period_days']:.4f}$ days, stability index $\nu={q['nu']:.3f}$ "
                + (r"(stable)." if q["nu"] <= 1 + 1e-6 else r"(unstable: above 1)."))]
    if k == len(mem) - 1:
        return "".join(out)
    nxt = mem[k + 1]
    pred = q["U"] + q["step"] * q["tangent"]
    out += [_head("The direction of the family"),
            _par(r"Along the family $F(U(s))=0$ for every $s$. Differentiating with respect to $s$ gives"),
            r"$$DF(U)\,\frac{dU}{ds}=0$$",
            _par(r"so the unit tangent $\hat{t}$ is the null vector of $DF$:"),
            f"$$\\hat{{t}}={column(q['tangent'], f8)}$$",
            _head("Predict"),
            f"$$U^*=U_{{{k + 1}}}+\\Delta s\\,\\hat{{t}}={column(pred, f8)}\\,,\\qquad\\Delta s={q['step']:.4f}$$",
            _head("Correct"),
            _par(r"Newton's method again, with one more condition: the solution lies at the distance $\Delta s$ measured along $\hat{t}$."),
            r"$$\begin{bmatrix}DF\\\hat{t}^T\end{bmatrix}\Delta U=-\begin{bmatrix}F(U)\\(U-U_k)\cdot\hat{t}-\Delta s\end{bmatrix}$$",
            f"$$U_{{{k + 2}}}={column(nxt['U'], f8)}\\,,\\qquad\\|U_{{{k + 2}}}-U^*\\|={sci(np.linalg.norm(nxt['U'] - pred))}$$",
            _par(r"The extra row keeps the matrix regular where the family turns back in $x_0$, in $z_0$ or in $C$. Stepping in one of these "
                 "numbers alone would fail there.")]
    return "".join(out)


# ------------------------------------------------------------------ the derivation
def mathematics_html():
    return "".join([
        _par("A guess of a periodic orbit does not close. By how much must the start change so that it does? The answer needs the "
             "derivative of the end of a trajectory with respect to its start."),
        _head("Equations of motion", True),
        _par(r"Circular restricted three-body problem in the rotating frame; lengths in units of the distance between the two bodies, time in units of "
             r"their period over $2\pi$; the bodies stand at $(-\mu,0,0)$ and $(1-\mu,0,0)$:"),
        r"$$\begin{aligned}\ddot{x}-2\dot{y}&=\Omega_x\,,\quad\ddot{y}+2\dot{x}=\Omega_y\,,\quad\ddot{z}=\Omega_z\\"
        r"\Omega&=\frac{x^2+y^2}{2}+\frac{1-\mu}{r_1}+\frac{\mu}{r_2}\end{aligned}$$",
        _par(r"As a system of first order for the state $\mathbf{x}=(x,y,z,\dot{x},\dot{y},\dot{z})$ this reads $\dot{\mathbf{x}}=f(\mathbf{x})$."),
        _head("The state transition matrix", True),
        _par(r"Let $\mathbf{x}(t;\mathbf{x}_0)$ be the trajectory that starts at $\mathbf{x}_0$, and"),
        r"$$\Phi(t)=\frac{\partial\mathbf{x}(t;\mathbf{x}_0)}{\partial\mathbf{x}_0}$$",
        _par(r"Differentiate $\dot{\mathbf{x}}=f(\mathbf{x})$ with respect to $\mathbf{x}_0$, exchange the two derivatives on the left and use the chain "
             "rule on the right:"),
        r"$$\dot{\Phi}=A(t)\,\Phi\,,\qquad\Phi(0)=I\,,\qquad A=\frac{\partial f}{\partial\mathbf{x}}=\begin{bmatrix}0&I\\\Omega''&J\end{bmatrix}\,,"
        r"\qquad J=\begin{bmatrix}0&2&0\\-2&0&0\\0&0&0\end{bmatrix}$$",
        _par(r"$\Omega''$ holds the second derivatives of $\Omega$, for example"),
        r"$$\Omega_{xx}=1-\frac{1-\mu}{r_1^3}-\frac{\mu}{r_2^3}+\frac{3(1-\mu)(x+\mu)^2}{r_1^5}+\frac{3\mu(x-1+\mu)^2}{r_2^5}\,,\qquad"
        r"\Omega_{xy}=3y\left(\frac{(1-\mu)(x+\mu)}{r_1^5}+\frac{\mu(x-1+\mu)}{r_2^5}\right)$$",
        _par("These are 36 more differential equations, integrated together with the six of the trajectory. A small change of the start then moves the end by"),
        r"$$\delta\mathbf{x}(t)=\Phi(t)\,\delta\mathbf{x}_0+\dot{\mathbf{x}}(t)\,\delta t$$",
        _par(r"where the second term is there when the end time changes too."),
        _head("Symmetry turns a period into half a period", True),
        _par(r"The equations of motion stay the same under $(x,y,z,t)\rightarrow(x,-y,z,-t)$: $\dot{x}$ and $\dot{z}$ change sign, $\dot{y}$ does not. "
             "So the mirror image of a trajectory in the $xz$ plane, flown backwards, is a trajectory. One that meets this plane at a right "
             "angle is its own mirror image. If it meets the plane at a right angle twice, at $t=0$ and at $t=T/2$, the second half is the mirror image "
             "of the first and the orbit closes after $T$."),
        _head("Conditions, unknowns and Newton's step", True),
        _par(r"The start is $\mathbf{x}_0=(x_0,0,z_0,0,\dot{y}_0,0)$. The conditions are"),
        r"$$F(X)=\begin{bmatrix}y(T/2)\\\dot{x}(T/2)\\\dot{z}(T/2)\end{bmatrix}=0\,,\qquad X=\begin{bmatrix}x_0\\\dot{y}_0\\T/2\end{bmatrix}\,,\qquad z_0\ \mathrm{held}$$",
        _par("To first order"),
        r"$$F(X+\Delta X)=F(X)+DF\,\Delta X+\ldots=0\qquad\Rightarrow\qquad\Delta X=-DF^{-1}F$$",
        _par(r"and the state transition matrix gives the elements of $DF$: numbers 2, 4 and 6 of the state are $y$, $\dot{x}$ and $\dot{z}$, and numbers 1 and 5 of "
             r"the start are $x_0$ and $\dot{y}_0$, so"),
        r"$$DF=\begin{bmatrix}\Phi_{21}&\Phi_{25}&\dot{y}\\\Phi_{41}&\Phi_{45}&\ddot{x}\\\Phi_{61}&\Phi_{65}&\ddot{z}\end{bmatrix}_{t=T/2}$$",
        _par("Howell (1984) stops the integration where $y=0$ and removes the time from these equations. With the first row,"),
        r"$$\delta(T/2)=-\frac{\Phi_{21}\,\delta x_0+\Phi_{25}\,\delta\dot{y}_0}{\dot{y}}$$",
        _par("put into the other two rows this gives her two equations for $\\delta x_0$ and $\\delta\\dot{y}_0$:"),
        r"$$\begin{bmatrix}\Phi_{41}-\Phi_{21}\,\ddot{x}/\dot{y}&\Phi_{45}-\Phi_{25}\,\ddot{x}/\dot{y}\\\Phi_{61}-\Phi_{21}\,\ddot{z}/\dot{y}&"
        r"\Phi_{65}-\Phi_{25}\,\ddot{z}/\dot{y}\end{bmatrix}\begin{bmatrix}\delta x_0\\\delta\dot{y}_0\end{bmatrix}=-\begin{bmatrix}\dot{x}\\\dot{z}\end{bmatrix}$$",
        _par(r"For a planar orbit $z_0=0$ and $\dot{z}=0$ always. Then $x_0$ is held, and $\dot{y}_0$ and $T/2$ remain for $y=0$ and $\dot{x}=0$."),
        _head("Why it is fast, and when it fails", True),
        _par(r"The terms left out are of second order, so the new error is proportional to the square of the old one: $10^{-2}$, $10^{-4}$, $10^{-8}$. This "
             r"holds near a solution. On an unstable orbit the elements of $\Phi$ grow like $|\lambda|^{t/T}$, with $\lambda$ the largest eigenvalue below: a small guess error becomes a large miss, and the "
             "linear step is wrong. The cures are a better guess, a shorter step, or multiple shooting, which cuts the orbit into short arcs."),
        _head("From one orbit to the family", True),
        _par(r"Release the number that was held. $F(U)=0$ with $U=(x_0,z_0,\dot{y}_0,T/2)$ is three equations for four unknowns: a curve $U(s)$. "
             r"Differentiating $F(U(s))=0$ shows that its tangent is the null vector of the $3\times4$ matrix $DF$:"),
        r"$$DF\,\hat{t}=0\,,\qquad U^*=U_k+\Delta s\,\hat{t}\,,\qquad\begin{bmatrix}F(U)\\(U-U_k)\cdot\hat{t}-\Delta s\end{bmatrix}=0$$",
        _par(r"The prediction $U^*$ follows the tangent, and Newton's method solves the four equations on the right. This is pseudo-arclength continuation (Keller 1977)."),
        _head("Stability", True),
        _par(r"After a whole period a deviation is multiplied by the monodromy matrix $\Phi(T)$. Two of its eigenvalues are 1: one along the orbit, one because of the "
             r"Jacobi constant. The others come in pairs $\lambda$, $1/\lambda$, and"),
        r"$$\nu=\frac{1}{2}\left|\lambda+\frac{1}{\lambda}\right|$$",
        _par(r"An orbit is linearly stable when both pairs have $|\lambda|=1$ and no eigenvalue is repeated. Where an eigenvalue passes through $+1$, a new family can branch off: the halo orbits leave the "
             "planar Lyapunov family at such a point."),
        _head("Sources", True),
        _par("Howell, Three-dimensional, periodic, halo orbits, Celestial Mechanics 32, 53–71 (1984). Keller, Numerical solution of bifurcation and nonlinear "
             "eigenvalue problems, in Applications of Bifurcation Theory, Academic Press (1977). Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and "
             "Space Mission Design (2011)."),
    ])


# ------------------------------------------------------------------ page
class CorrectionPage(Page):
    FLOATING = False
    title = "Differential correction"
    summary = "From a first guess to a periodic orbit and its family: every step of Newton's method with its matrices."
    MORE_INPUTS = ("Details",)

    def __init__(self, win):
        super().__init__(win, controls_width=(290, 340))
        self._dc = self._pa = None
        self.system = QtWidgets.QComboBox()
        for k in SYSTEMS:
            self.system.addItem(system_label(k), k)
        self.family = QtWidgets.QComboBox()
        for name, key in FAMILIES:
            self.family.addItem(name, key)
        self.form.addWidget(_group("Orbit to look for", [("System", self.system), ("Family", self.family)]))
        self.x0, self.z0, self.vy0, self.half = (_spin(0, -20, 20, 0.001, 8) for _ in range(4))
        self.half.setRange(0.01, 60)
        self.half.setToolTip("Half the period, in time units")
        self.z0.setToolTip("0 looks for a planar orbit")
        self.b_reset = _button("Suggest a guess")
        self.b_reset.setToolTip("Rounded numbers near a member of the chosen family")
        self.b_reset.clicked.connect(self.suggest)
        self._for_newton = [_group("Your first guess", [("x₀ [LU]", self.x0), ("z₀ [LU]", self.z0), ("ẏ₀ [LU/TU]", self.vy0), ("T/2 [TU]", self.half),
                                                        self.b_reset])]
        self.form.addWidget(self._for_newton[0])
        self.maxit, self.steps, self.ds = _ispin(12, 1, 30), _ispin(14, 4, 40, 2), _spin(0.25, 0.05, 0.6, 0.05, 2)
        self.form.addWidget(_group("Details", [("Iterations, at most", self.maxit), ("Members of the family", self.steps), ("Step Δs", self.ds)]))
        self.info = QtWidgets.QLabel()
        self.info.setObjectName("hint")
        self.info.setWordWrap(True)
        self.b_open, self.b_copy = _button("Open in Periodic orbits"), _button("Copy the orbit")
        self.b_open.setToolTip("Continues its family there, for stability, manifolds, comparison and the ephemeris model")
        self.b_open.clicked.connect(self.open_orbit)
        self.b_copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.orbit_text()))
        self._for_newton.append(_group("The corrected orbit", [self.info, self.b_open, self.b_copy]))
        self.form.addWidget(self._for_newton[1])
        self.finish()

        self.newton = self._view("Error at each iteration", "iteration", "log₁₀ of the error", self.draw_newton)
        self.follow = self._view("The family", "Jacobi constant C", "period [days]", self.draw_family)
        self.tabs.addTab(self.newton["widget"], "Newton's method")
        self.tabs.addTab(self.follow["widget"], "Continuation")
        from .shooting_tab import ShootingTab
        self.pieces = self._view("Size of the gaps at each iteration", "iteration", "log₁₀ of the gaps", lambda *_: self.shooting.draw())
        self.shooting = ShootingTab(self, self.pieces)
        self.tabs.addTab(self.shooting, "Multiple shooting")
        self.tabs.currentChanged.connect(self._tab)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(900)
        self._timer.timeout.connect(self._tick)
        for w in (self.system, self.family):
            w.currentIndexChanged.connect(self._new_orbit)
        self._soon = QtCore.QTimer(self)                       # correct again while the numbers are typed
        self._soon.setSingleShot(True)
        self._soon.setInterval(200)
        self._soon.timeout.connect(self.compute)
        for w in (self.x0, self.z0, self.vy0, self.half, self.maxit):
            w.valueChanged.connect(lambda *_: self._soon.start())
        for w in (self.steps, self.ds):
            w.valueChanged.connect(self._family_stale)

    def _view(self, title, xlabel, ylabel, show):
        """Scene, step slider and plot; the matrices go into the Theory panel."""
        scene, plot = Scene3D(), plot2d(title, xlabel, ylabel)
        text = self.live_text(scene, lesson=True)
        slider, label, play = QtWidgets.QSlider(QtCore.Qt.Horizontal), QtWidgets.QLabel(), _button("▶ Step")
        slider.setPageStep(1)
        play.setCheckable(True)
        play.toggled.connect(self._play)
        slider.valueChanged.connect(show)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(6, 0, 10, 0)
        for w, s in ((play, 0), (slider, 1), (label, 0)):
            row.addWidget(w, s)
        top = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(top)
        v.setContentsMargins(0, 0, 0, 4)
        v.addWidget(scene, 1)
        v.addLayout(row)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(top)
        left.addWidget(plot)
        left.setSizes([480, 230])
        return dict(widget=left, scene=scene, plot=plot, text=text, slider=slider, label=label, play=play)

    # ---- inputs
    def guess(self):
        return self.x0.value(), self.z0.value(), self.vy0.value(), self.half.value()

    def suggest(self, *_):
        m, x, T, _spatial = CA._seed_for_dc(self.system.currentData(), self.family.currentData())
        h = CA.hill_radius(m)
        d = max(4, int(np.ceil(-np.log10(h))) + 3)                 # rounded, but not more than the orbit allows
        for w, v in ((self.x0, x[0] - 0.02 * h), (self.z0, x[2]), (self.vy0, x[4] + 0.05 * h), (self.half, 0.5 * T)):
            w.setValue(round(float(v), d))

    def _new_orbit(self, *_):
        self.newton["slider"].setValue(0)
        self.suggest()
        self.compute()
        if self.tabs.shown() is self.shooting:
            self.shooting.update_for_page()

    def showEvent(self, e):
        super().showEvent(e)
        if self._dc is None:
            self._new_orbit()
        self._tab()

    def theme_changed(self):
        for v, r, f in ((self.newton, self._dc, self.draw_newton), (self.follow, self._pa, self.draw_family)):
            if r:
                f()
        self.shooting.draw()

    # ---- computation
    def compute(self):
        self._soon.stop()
        try:
            self._dc = CA.differential_correction_trace(self.system.currentData(), self.family.currentData(), guess=self.guess(),
                                                        max_iter=self.maxit.value())
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as e:
            self._dc = None
            self.info.setText(f"No correction from this guess: {e}.")
            self.newton["text"].set_math(_par(f"No correction from this guess: {e}."))
            for b in (self.b_open, self.b_copy):
                b.setEnabled(False)
            return
        it = self._dc["iterations"][-1]
        ok = self._dc["converged"]
        if ok:
            low = self.orbit().min_altitudes_km()
            hit = [b.replace("_BARYCENTER", "").title() for b, h in zip(self._dc["model"].primaries, low) if h < 0]
            self.info.setText(f"Periodic after {it['k']} iterations: C = {it['C_J']:.6f}, period {it['period_days']:.4f} days."
                              + (f" It passes through {hit[0]}." if hit else ""))
        else:
            self.info.setText("Newton's method does not converge from this guess. Move it closer to an orbit.")
        for b in (self.b_open, self.b_copy):
            b.setEnabled(ok)
        s = self.newton["slider"]
        s.blockSignals(True)                                   # the iteration on show stays while the guess changes
        s.setRange(0, len(self._dc["iterations"]) - 1)
        s.blockSignals(False)
        self.draw_newton()

    def orbit(self):
        """The corrected orbit, or None."""
        if not self._dc or not self._dc["converged"]:
            return None
        from ..cr3bp import PeriodicOrbit
        it = self._dc["iterations"][-1]
        return PeriodicOrbit(self._dc["model"], it["x0"].copy(), 2.0 * it["Th"], family="corrected", symmetry="xz")

    def family_name(self, po):
        """(point, kind) of the Periodic orbits page nearest to what was looked for."""
        point, _, kind = self.family.currentData().rpartition("_")
        if abs(po.x0[2]) > 1e-12:
            z = po.states(400).x[:, 2]
            kind = "halo-N" if z.max() > -z.min() else "halo-S"
        elif kind != "dro":
            kind = "lyapunov"
        return point or "L2", kind

    def orbit_text(self):
        po = self.orbit()
        return "" if po is None else (f"# {system_label(self.system.currentData())} CR3BP, mu = {po.model.mu!r}\n"
                                      f"x0 = {[float(v) for v in po.x0]}\nT = {float(po.period)!r}\n")

    def open_orbit(self):
        po = self.orbit()
        if po is not None:
            page = self.win.page["CR3BPPage"]
            self.win.show_page(page)
            page.open_orbit(po, self.system.currentData(), *self.family_name(po))

    # ---- steps
    def _tab(self, *_):
        w = self.tabs.shown()
        for g in self._for_newton:
            g.setVisible(w is self.newton["widget"])
        for v in (self.newton, self.follow, self.pieces):
            if not w.isAncestorOf(v["play"]):
                v["play"].setChecked(False)
        if w is self.shooting:
            self.shooting.update_for_page()
        if w is self.follow["widget"] and self._family_key() != (self._pa or {}).get("key"):
            self._continue()

    def _family_key(self):
        return self.system.currentData(), self.family.currentData(), self.steps.value(), self.ds.value()

    def _family_stale(self, *_):
        if self.tabs.shown() is self.follow["widget"]:
            self._continue()

    def _continue(self):
        self._pa = CA.pseudo_arclength_continuation_demo(self.system.currentData(), self.family.currentData(), n_steps=self.steps.value(), ds=self.ds.value())
        self._pa["key"] = self._family_key()
        s = self.follow["slider"]
        s.blockSignals(True)
        s.setRange(0, len(self._pa["members"]) - 1)
        s.setValue(0)
        s.blockSignals(False)
        self.draw_family()

    def _play(self, on):
        for v in (self.newton, self.follow, self.pieces):
            v["play"].setText("❚❚ Stop" if v["play"].isChecked() else "▶ Step")
        self._timer.start() if on else self._timer.stop()

    def _tick(self):
        for v in (self.newton, self.follow, self.pieces):
            if v["play"].isChecked() and self.isVisible():
                s = v["slider"]
                s.setValue(0 if s.value() == s.maximum() else s.value() + 1)

    # ---- drawing
    def _moon(self, scene, m, arc):
        body, at = m.primaries[1], np.array([1.0 - m.mu, 0.0, 0.0])
        R = K.RADIUS.get(body, 1737.0) / m.lstar
        d = float(np.linalg.norm(arc[:, :3] - at, axis=1).min())
        scene.body(body, at, max(R, min(0.09 * CA.hill_radius(m), 0.75 * d)))
        return at

    def draw_newton(self, *_):
        dc = self._dc
        if dc is None:
            return
        its, k = dc["iterations"], self.newton["slider"].value()
        it, m, sc = its[k], dc["model"], self.newton["scene"]
        self.newton["label"].setText(f"Iteration {k} of {len(its) - 1}")
        sc.begin(extent=0.45, grid=False)
        self._moon(sc, m, it["arc"])
        for j in range(k):
            sc.line(its[j]["arc"][:, :3], CORAL if j == 0 else SLATE, 1.4, 0.5)
        color = EMERALD if it["residual"] < 1e-9 else GOLD
        sc.line(it["arc"][:, :3], color, 3.0)
        sc.points(it["arc"][:1, :3], (255, 255, 255), 10)
        sc.points(it["arc"][-1:, :3], CORAL if it["closure_km"] > 1.0 else EMERALD, 10)
        ref = dc["reference_arc"][:, :3]
        mid = 0.5 * (ref.min(0) + ref.max(0))
        sc.fit(mid + 1.35 * (ref - mid))
        sc.set_legend(([(CORAL, "First guess")] if k else []) + [(color, f"Iteration {k}, one period"), ((255, 255, 255), "Start"),
                                                               (CORAL if it["closure_km"] > 1.0 else EMERALD, "End after one period")])
        p, r = self.newton["plot"], np.log10(np.maximum([q["residual"] for q in its], 1e-17))
        p.clear()
        p.plot(np.arange(len(its)), r, pen=pen(CYAN, 2.0), symbol="o", symbolSize=8, symbolBrush=CYAN)
        p.plot([k], [r[k]], pen=None, symbol="o", symbolSize=14, symbolBrush=GOLD)
        p.getPlotItem().getAxis("bottom").setTicks([[(j, str(j)) for j in range(len(its))]])
        self.newton["text"].set_math(newton_html(dc, k))

    def draw_family(self, *_):
        pa = self._pa
        if pa is None:
            return
        mem, k = pa["members"], self.follow["slider"].value()
        sc, q = self.follow["scene"], mem[k]
        self.follow["label"].setText(f"Member {k + 1} of {len(mem)}")
        sc.begin(extent=0.55, grid=False)
        self._moon(sc, pa["model"], q["arc"])
        for j in range(k):
            sc.line(mem[j]["arc"][:, :3], CYAN, 1.4, 0.6)
        sc.line(q["arc"][:, :3], GOLD, 3.0)
        if k < len(mem) - 1:
            sc.line(q["predictor_arc"][:, :3], CORAL, 1.8, 0.8)
        sc.fit(np.vstack([w["arc"][:, :3] for w in mem[:max(2, k + 1)]]))
        sc.set_legend([(GOLD, f"Member {k + 1}")] + ([(CORAL, "Prediction of the next one")] if k < len(mem) - 1 else [])
                      + ([(CYAN, "Members before it")] if k else []))
        p = self.follow["plot"]
        p.clear()
        c, t = [w["C_J"] for w in mem], [w["period_days"] for w in mem]
        line = pg.PlotDataItem(c, t, pen=pen(CYAN, 2.0), symbol="o", symbolSize=8, symbolBrush=CYAN)
        line.sigPointsClicked.connect(lambda _i, pts, *_: self.follow["slider"].setValue(int(pts[0].index())))
        p.addItem(line)
        p.plot([c[k]], [t[k]], pen=None, symbol="o", symbolSize=14, symbolBrush=GOLD)
        self.follow["text"].set_math(continuation_html(pa, k))
