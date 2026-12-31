"""Page: differential correction of a periodic orbit and continuation of its family, with the matrices of every step."""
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
           _par(f"{'Initial approximation' if k == 0 else 'Result of the previous step'}. The condition {held} selects one member of the family:"),
           f"$$X_{k}={names}={column(X, fixed(10))}$$",
           _head("Propagation over half a period"),
           _par("The initial velocity is perpendicular to the $xz$ plane. The orbit is periodic if the next intersection with this plane is also perpendicular, so that the following components must vanish:"),
           f"$$F(X_{k})={cond}={column(it['F'])}$$",
           _par(rf"$\|F\|={sci(it['residual'])}$. After integration over a full period, the distance between the final and the initial position is ${sci(it['closure_km'])}$ km.")]
    if last and dc["converged"]:
        out += [_head("Converged solution"),
                _par(rf"$\|F\|<10^{{-11}}$: the orbit is periodic. Its period is ${it['period_days']:.6f}$ days and its Jacobi constant "
                     rf"$C={it['C_J']:.9f}$; along the orbit $C$ changes by ${sci(it['jacobi_drift'], 1)}$, which measures the error of the numerical integration.")]
        if len(its) > 3:
            r = [q["residual"] for q in its]
            out.append(_par(r"The constraint norms of the iterations were " + ", ".join(f"${sci(q, 1)}$" for q in r) + ". Near the solution, each value is approximately proportional to the "
                            "square of the preceding one, which corresponds to quadratic convergence."))
        return "".join(out)
    if it["step"] is None:
        return "".join(out + [_head("No convergence"), _par("No fraction of the Newton step reduces the constraint norm, or the maximum number of iterations is reached. An "
                                                             "initial guess closer to a periodic orbit is required.")])
    n = its[k + 1]
    Xn = [n["x0"][0], n["x0"][4], n["Th"]] if spatial else [n["x0"][4], n["Th"]]
    out += [_head("Jacobian matrix of the constraints"),
            f"$$DF={symbols}={matrix_tex([[sci(q) for q in row] for row in it['DF']])}$$",
            _par(r"$\Phi_{ij}$ is the partial derivative of component $i$ of the state at $T/2$ with respect to component $j$ of the initial state, for the state "
                 r"$(x,y,z,\dot{x},\dot{y},\dot{z})$. The last column contains the time derivatives of the final state."),
            _head("Newton step"),
            f"$$\\Delta X=-DF^{{-1}}F={column(it['step'])}$$"]
    a, cond = it["taken"], it["cond_J"]
    if a < 1:
        out.append(_par(rf"The full step would increase $\|F\|$; the step is therefore multiplied by ${a:g}$."))
    out += [f"$$X_{{{k + 1}}}=X_{k}+{'' if a == 1 else f'{a:g}' + chr(92) + ','}\\Delta X={column(Xn, fixed(10))}$$",
            _par((rf"The condition number of $DF$ is ${sci(cond, 1) if cond >= 1e5 else f'{cond:.1f}'}$: about ${int(np.log10(max(cond, 1.0)))}$ of the 16 significant digits of "
                  "double precision are lost in the solution of this linear system. " if np.isfinite(cond) else "$DF$ is singular here. ")
                 + f"The unit of time is {m.tstar / K.DAY:.4f} days and the unit of length {m.lstar:,.0f} km.")]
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
           _head("One-parameter family"),
           _par(f"With no coordinate fixed, {n} unknowns and {c} constraints define a one-parameter family of solutions. Lengths and speeds are scaled with the Hill radius "
                "of the smaller primary here, so that the unknowns have similar magnitudes."),
           f"$$U_{{{k + 1}}}={U}={column(q['U'], f8)}$$",
           _par(rf"$C={q['C_J']:.6f}$, period ${q['period_days']:.4f}$ days, stability index $\nu={q['nu']:.3f}$ "
                + (r"(stable)." if q["nu"] <= 1 + 1e-6 else r"(unstable, $\nu>1$)."))]
    if k == len(mem) - 1:
        return "".join(out)
    nxt = mem[k + 1]
    pred = q["U"] + q["step"] * q["tangent"]
    out += [_head("Tangent of the family"),
            _par(r"Along the family, $F(U(s))=0$ for every $s$. Differentiation with respect to $s$ yields"),
            r"$$DF(U)\,\frac{dU}{ds}=0$$",
            _par(r"so that the unit tangent $\hat{t}$ is the null vector of $DF$:"),
            f"$$\\hat{{t}}={column(q['tangent'], f8)}$$",
            _head("Predictor"),
            f"$$U^*=U_{{{k + 1}}}+\\Delta s\\,\\hat{{t}}={column(pred, f8)}\\,,\\qquad\\Delta s={q['step']:.4f}$$",
            _head("Corrector"),
            _par(r"Newton's method is applied to the constraints and the pseudo-arclength condition, which prescribes the projection $\Delta s$ of the step on $\hat{t}$."),
            r"$$\begin{bmatrix}DF\\\hat{t}^T\end{bmatrix}\Delta U=-\begin{bmatrix}F(U)\\(U-U_k)\cdot\hat{t}-\Delta s\end{bmatrix}$$",
            f"$$U_{{{k + 2}}}={column(nxt['U'], f8)}\\,,\\qquad\\|U_{{{k + 2}}}-U^*\\|={sci(np.linalg.norm(nxt['U'] - pred))}$$",
            _par(r"The additional row keeps the matrix regular at extrema of $x_0$, $z_0$ or $C$ along the family, where a continuation in this "
                 "parameter alone would fail.")]
    return "".join(out)


# ------------------------------------------------------------------ the derivation
def mathematics_html():
    return "".join([
        _par("A periodic orbit of the circular restricted three-body problem (CR3BP) is computed from an initial approximation by Newton's method. The "
             "correction requires the derivative of the final state of a trajectory with respect to its initial state, which is the state transition matrix."),
        _head("Equations of motion", True),
        _par(r"The rotating frame has its origin at the barycentre of the primaries. Lengths are divided by the distance between the primaries, and time by the inverse of "
             r"their mean motion. The primaries are located at $(-\mu,0,0)$ and $(1-\mu,0,0)$, where $\mu$ is the mass ratio, and $r_1$ and $r_2$ denote the distances from them "
             "([1], equations 2.20 to 2.28):"),
        r"$$\begin{aligned}\ddot{x}-2\dot{y}&=\Omega_x\,,\quad\ddot{y}+2\dot{x}=\Omega_y\,,\quad\ddot{z}=\Omega_z\\"
        r"\Omega&=\frac{x^2+y^2}{2}+\frac{1-\mu}{r_1}+\frac{\mu}{r_2}\end{aligned}$$",
        _par(r"For the state $\mathbf{x}=(x,y,z,\dot{x},\dot{y},\dot{z})$ these equations form the first-order system $\dot{\mathbf{x}}=f(\mathbf{x})$."),
        _head("State transition matrix", True),
        _par(r"Let $\mathbf{x}(t;\mathbf{x}_0)$ be the solution with the initial state $\mathbf{x}_0$. The state transition matrix is"),
        r"$$\Phi(t)=\frac{\partial\mathbf{x}(t;\mathbf{x}_0)}{\partial\mathbf{x}_0}$$",
        _par(r"Differentiation of $\dot{\mathbf{x}}=f(\mathbf{x})$ with respect to $\mathbf{x}_0$ and the chain rule yield the variational equations "
             "([1], equations 3.19 to 3.27; [2], equation 4.2.5)"),
        r"$$\dot{\Phi}=A(t)\,\Phi\,,\qquad\Phi(0)=I\,,\qquad A=\frac{\partial f}{\partial\mathbf{x}}=\begin{bmatrix}0&I\\\Omega''&J\end{bmatrix}\,,"
        r"\qquad J=\begin{bmatrix}0&2&0\\-2&0&0\\0&0&0\end{bmatrix}$$",
        _par(r"The matrix $\Omega''$ contains the second partial derivatives of $\Omega$. Differentiation of the expression above gives, for example,"),
        r"$$\Omega_{xx}=1-\frac{1-\mu}{r_1^3}-\frac{\mu}{r_2^3}+\frac{3(1-\mu)(x+\mu)^2}{r_1^5}+\frac{3\mu(x-1+\mu)^2}{r_2^5}\,,\qquad"
        r"\Omega_{xy}=3y\left(\frac{(1-\mu)(x+\mu)}{r_1^5}+\frac{\mu(x-1+\mu)}{r_2^5}\right)$$",
        _par("The 36 equations for the elements of the matrix are integrated simultaneously with the six equations of motion. If the final time is also varied, the "
             "first-order variation of the final state is ([2], section 4.4, step 3)"),
        r"$$\delta\mathbf{x}(t)=\Phi(t)\,\delta\mathbf{x}_0+\dot{\mathbf{x}}(t)\,\delta t$$",
        _head("Symmetry with respect to the xz plane", True),
        _par(r"The equations of motion are invariant under $(x,y,z,t)\rightarrow(x,-y,z,-t)$, which reverses the signs of $\dot{x}$ and $\dot{z}$ and preserves that of $\dot{y}$ "
             "([2], equation 3.3.1, for the planar problem). The reflection of a trajectory in the $xz$ plane, traversed backwards in time, is therefore also a trajectory. A trajectory that "
             r"intersects the plane perpendicularly at $t=0$ and at $t=T/2$ is periodic with the period $T$, and only half of the orbit has to be computed ([1], section 3.3.1)."),
        _head("Constraints, unknowns and Newton's method", True),
        _par(r"The initial state is $\mathbf{x}_0=(x_0,0,z_0,0,\dot{y}_0,0)$. The conditions for a perpendicular intersection at $T/2$ are ([1], equation 3.61)"),
        r"$$F(X)=\begin{bmatrix}y(T/2)\\\dot{x}(T/2)\\\dot{z}(T/2)\end{bmatrix}=0\,,\qquad X=\begin{bmatrix}x_0\\\dot{y}_0\\T/2\end{bmatrix}\,,\qquad z_0\ \mathrm{fixed}$$",
        _par("Expansion of the constraint vector to first order yields the correction ([1], equations 3.4 to 3.8)"),
        r"$$F(X+\Delta X)=F(X)+DF\,\Delta X+\ldots=0\qquad\Rightarrow\qquad\Delta X=-DF^{-1}F$$",
        _par(r"The Jacobian matrix $DF$ consists of elements of the state transition matrix and of time derivatives of the final state ([1], equation 3.62, here with $z_0$ fixed). The second, "
             r"fourth and sixth components of the state are $y$, $\dot{x}$ and $\dot{z}$; the first and the fifth component of the initial state are $x_0$ and $\dot{y}_0$:"),
        r"$$DF=\begin{bmatrix}\Phi_{21}&\Phi_{25}&\dot{y}\\\Phi_{41}&\Phi_{45}&\ddot{x}\\\Phi_{61}&\Phi_{65}&\ddot{z}\end{bmatrix}_{t=T/2}$$",
        _par("If the integration is terminated at $y=0$, the first row of the linear system determines the variation of the final time,"),
        r"$$\delta(T/2)=-\frac{\Phi_{21}\,\delta x_0+\Phi_{25}\,\delta\dot{y}_0}{\dot{y}}$$",
        _par("and its substitution into the other two rows leaves two equations for $\\delta x_0$ and $\\delta\\dot{y}_0$:"),
        r"$$\begin{bmatrix}\Phi_{41}-\Phi_{21}\,\ddot{x}/\dot{y}&\Phi_{45}-\Phi_{25}\,\ddot{x}/\dot{y}\\\Phi_{61}-\Phi_{21}\,\ddot{z}/\dot{y}&"
        r"\Phi_{65}-\Phi_{25}\,\ddot{z}/\dot{y}\end{bmatrix}\begin{bmatrix}\delta x_0\\\delta\dot{y}_0\end{bmatrix}=-\begin{bmatrix}\dot{x}\\\dot{z}\end{bmatrix}$$",
        _par(r"For a planar orbit, $z$ and $\dot{z}$ vanish identically. In this case $x_0$ is fixed, and the unknowns $\dot{y}_0$ and $T/2$ satisfy the conditions $y=0$ and $\dot{x}=0$ "
             "([2], section 4.4, step 3)."),
        _head("Convergence", True),
        _par(r"Newton's method is expected to converge quadratically in the vicinity of a solution ([1], section 3.1), so that the constraint norm decreases, for example, from $10^{-2}$ to $10^{-4}$ and "
             r"$10^{-8}$. On an unstable orbit the error of the initial state is amplified by the state transition matrix, and the first-order approximation may be insufficient for a distant "
             "initial guess. In this case the step is reduced, the initial guess is improved, or the orbit is divided into several arcs (multiple shooting)."),
        _head("Pseudo-arclength continuation", True),
        _par(r"If the fixed coordinate is released, $F(U)=0$ with $U=(x_0,z_0,\dot{y}_0,T/2)$ represents three equations for four unknowns. Its solutions form a curve $U(s)$, the family of periodic orbits. "
             r"Differentiation of $F(U(s))=0$ shows that the unit tangent $\hat{t}$ lies in the null space of the $3\times4$ matrix $DF$. The next member is determined from the augmented system "
             "([1], equations 3.66 to 3.68):"),
        r"$$DF\,\hat{t}=0\,,\qquad U^*=U_k+\Delta s\,\hat{t}\,,\qquad\begin{bmatrix}F(U)\\(U-U_k)\cdot\hat{t}-\Delta s\end{bmatrix}=0$$",
        _par(r"The predictor $U^*$ is the initial approximation of Newton's method for the four equations on the right."),
        _head("Linear stability", True),
        _par(r"The monodromy matrix $\Phi(T)$ maps an initial displacement to the displacement after one period, to first order ([2], equation 4.3.1). It has the eigenvalue 1 with the vector field as "
             r"eigenvector ([2], section 4.3), and its eigenvalues occur in reciprocal pairs $\lambda$, $1/\lambda$ ([1], section 3.4). The stability index is defined by the eigenvalue of the largest modulus "
             "([3], equation 4):"),
        r"$$\nu=\frac{1}{2}\left(|\lambda_{\max}|+\frac{1}{|\lambda_{\max}|}\right)$$",
        _par(r"The implementation evaluates the maximum of $\frac{1}{2}|\lambda+1/\lambda|$ over all eigenvalues, which is equal to $\nu$ if the eigenvalues are real or lie on the unit circle. "
             r"A value of 1 indicates that no eigenvalue lies outside the unit circle; larger values indicate linear instability."),
        _head("Sources", True),
        _par("[1] T. A. Pavlak, Trajectory design and orbit maintenance strategies in multi-body dynamical regimes, Ph.D. thesis, Purdue University (2013)."),
        _par("[2] W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design (2022)."),
        _par("[3] D. J. Grebow, M. T. Ozimek, K. C. Howell and D. C. Folta, Multibody orbit architectures for lunar south pole coverage, J. Spacecraft Rockets 45 (2008), 344–358."),
    ])


# ------------------------------------------------------------------ page
class CorrectionPage(Page):
    FLOATING = False
    title = "Differential correction"
    summary = "Computation of a periodic orbit and its family from an initial guess, with the matrices of every Newton step."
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
        self.form.addWidget(_group("Target orbit", [("System", self.system), ("Family", self.family)]))
        self.x0, self.z0, self.vy0, self.half = (_spin(0, -20, 20, 0.001, 8) for _ in range(4))
        self.half.setRange(0.01, 60)
        self.half.setToolTip("Half the period, in time units")
        self.z0.setToolTip("0 looks for a planar orbit")
        self.b_reset = _button("Suggest an initial guess")
        self.b_reset.setToolTip("Rounded numbers near a member of the chosen family")
        self.b_reset.clicked.connect(self.suggest)
        self._for_newton = [_group("Initial guess", [("x₀ [LU]", self.x0), ("z₀ [LU]", self.z0), ("ẏ₀ [LU/TU]", self.vy0), ("T/2 [TU]", self.half),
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
        self.pieces = self._view("Norm of the constraint violation at each iteration", "iteration", "log₁₀ of the constraint norm", lambda *_: self.shooting.draw())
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
            self.info.setText(f"No correction from this initial guess: {e}.")
            self.newton["text"].set_math(_par(f"No correction from this initial guess: {e}."))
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
            self.info.setText("Newton's method does not converge from this initial guess. Choose one closer to a periodic orbit.")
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
        sc.set_legend(([(CORAL, "Initial guess")] if k else []) + [(color, f"Iteration {k}, one period"), ((255, 255, 255), "Initial state"),
                                                               (CORAL if it["closure_km"] > 1.0 else EMERALD, "Final state after one period")])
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
