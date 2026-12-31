"""The theory of the tab Tori: definitions, derivations and the numbers of the torus on the page.

Every definition, theorem and equation is given with its number in the source, or with the numbered equation from which it follows.
"""
from __future__ import annotations

import numpy as np

from .. import constants as K
from .frames_text import Text, number, numbers, power

NAMES = {"gmos": "GMOS", "surface": "the whole torus", "phased": "GMOS with given frequency and phase"}
GM, BOS, SOV, HS, JN, OL, HM, JV, KL, PA = (f"[{k}]" for k in range(1, 11))
SOURCES = (
    "Gómez and Mondelo, The dynamics around the collinear equilibrium points of the RTBP, Physica D 157 (2001), 283–321.",
    "Baresi, Olikara and Scheeres, Fully numerical methods for continuing families of quasi-periodic invariant tori in astrodynamics, "
    "J. Astronaut. Sci. 65 (2018), 157–182.",
    "Schilder, Osinga and Vogt, Continuation of quasi-periodic invariant tori, SIAM J. Appl. Dyn. Syst. 4 (2005), 459–488. "
    "The numbers of the equations and sections are those of the preprint M 04/12 of the Technical University of Ilmenau.",
    "Henry and Scheeres, Fully numerical computation of heteroclinic connection families in the spatial three-body problem, "
    "Commun. Nonlinear Sci. Numer. Simul. 130 (2024), 107780.",
    "Jorba and Nicolás, Transport and invariant manifolds near L3 in the Earth-Moon Bicircular model, "
    "Commun. Nonlinear Sci. Numer. Simul. 89 (2020), 105327.",
    "Olikara, Computation of quasi-periodic tori and heteroclinic connections in astrodynamics using collocation techniques, "
    "PhD thesis, University of Colorado Boulder (2016).",
    "Haro and Mondelo, Flow map parameterization methods for invariant tori in Hamiltonian systems, arXiv:2101.07665v1 (2021).",
    "Jorba and Villanueva, On the normal behaviour of partially elliptic lower-dimensional tori of Hamiltonian systems, "
    "Nonlinearity 10 (1997), 783–822.",
    "Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design, version 1.3 (2022).",
    "Parker and Anderson, Low-Energy Lunar Trajectory Design (2013).",
)


class _Numbered(Text):
    """Text with numbered equations: eq(key, formula) gives the number that ref(key) returns."""

    def __init__(self, theme):
        super().__init__(theme)
        self.n = {}

    def tag(self, key, s):
        self.n[key] = len(self.n) + 1
        super().eq(s + rf"\qquad({self.n[key]})")

    def tags(self, key, rows):
        self.n[key] = len(self.n) + 1
        self.lines(rows[:-1] + [rows[-1] + rf"\qquad({self.n[key]})"])

    def ref(self, key):
        return f"({self.n[key]})"


def _group(n, d=0):
    """A number in a formula, with a thin comma between the thousands."""
    return f"{n:,.{d}f}".replace(",", "{,}")


def others(lam):
    """The four multipliers that are not the pair at 1."""
    return sorted(lam[np.argsort(np.abs(lam - 1.0))[2:]], key=lambda v: (-abs(v), -v.imag))


def torus_html(r, theme):
    T = _Numbered(theme)
    T.title("Quasi-periodic orbits and invariant tori")
    T.par("This section describes the two-dimensional invariant tori that surround a periodic orbit of the circular restricted three-body problem (CR3BP), and the numerical method by which the torus "
          "on this page was computed.")
    T.par("The four views show one trajectory on the torus at a common time. The white dot marks the state at this time, the bright white line the last revolution and the faint line the "
          "revolutions before it. In the phase space each axis has its own scale.")
    T.par(r"The third view shows only the angle $\theta_0$ along the torus and the angle $\theta_1$ around it, and its radii have no dynamical meaning. The Poincaré section contains the state "
          r"after every revolution, or the states at which $y$ passes a given value with $\dot y>0$. Selecting a point in the section sets the time of all views to the time of that point.")
    if r["size_km"] < 0.9 * r["asked_km"]:
        T.par(f"<b>Newton's method converged for tori up to a size of {r['size_km']:,.0f} km, but not up to the {r['asked_km']:,.0f} km asked for. The largest torus found is shown.</b>")
    _definition(T)
    _which_orbits(T, r)
    _persistence(T, r)
    if r["method"] == "surface":
        _surface(T, r)
    else:
        _curve(T, r)
        _conditions(T, r) if r["method"] == "gmos" else _phased(T, r)
        _newton(T, r)
        if r["method"] == "phased":
            _frequency(T, r)
    _result(T, r)
    _away(T, r)
    _compared(T, r)
    T.head("Applications", False)
    T.par(f"Since tori occur in families, the size and the phase of a quasi-periodic orbit can be selected according to the requirements of a mission. The Herschel and Planck observatories were "
          f"transferred to Lissajous orbits, which are quasi-periodic, about the Sun–Earth point L2 ({PA}, Sect. 1.6.2).")
    T.par(rf"Tori have also been used to obtain initial conditions for bounded relative motion of several spacecraft ({BOS}, p. 158). By {T.ref('flow')}, the differences between the angles of two spacecraft "
          "on the same torus remain constant, because both have the same two frequencies.")
    T.head("Sources", False)
    for k, s in enumerate(SOURCES):
        T.par(f"<i>[{k + 1}] {s}</i>")
    return T.html()


# ------------------------------------------------- what a torus is
def _definition(T):
    T.head("Definition of an invariant torus", False)
    T.par(r"Consider the equations of motion $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x})$ of the CR3BP in the rotating frame, where the state $\mathbf{x}$ consists of the three components of the position and the "
          rf"three components of the velocity in nondimensional units ({GM}, Sect. 1.1). The flow $\varphi_t(\mathbf{{x}})$ is the state reached from $\mathbf{{x}}$ after the time $t$. Since $\mathbf{{f}}$ does not "
          r"depend explicitly on time, $\varphi_s(\varphi_t(\mathbf{x}))=\varphi_{s+t}(\mathbf{x})$.")
    T.par(r"Let $\mathbf{u}(\theta_0,\theta_1)$ be a smooth function with values in the space of states that has the period $2\pi$ in each angle, so that its image is a torus. The torus is invariant and carries "
          r"quasi-periodic motion if two constant frequencies $\omega_0$ and $\omega_1$, in radians per unit of time, exist with")
    T.tag("flow", r"\varphi_t\left(\mathbf{u}(\theta_0,\theta_1)\right)=\mathbf{u}(\theta_0+\omega_0t,\ \theta_1+\omega_1t)")
    T.par("for all angles and all times, and with")
    T.tag("free", r"k_0\,\omega_0+k_1\,\omega_1\neq0")
    T.par(rf"for all integers $k_0,k_1$ that are not both zero. Equation {T.ref('flow')} is Eq. 6 of {GM} and Eq. 5 of {HS}, and {T.ref('free')} states that the two frequencies are rationally independent, as in Proposition 2.2 of {GM}.")
    T.par(rf"According to {T.ref('flow')}, a trajectory with its initial state on the torus remains on the torus, and both angles increase at constant rates. According to {T.ref('free')} the trajectory is not periodic. "
          rf"For $t\to\infty$ it covers the whole torus ({BOS}, p. 160). In the following, $\theta_0$ is the angle along the periodic orbit and $\theta_1$ the angle around the tube that surrounds it, which "
          f"{HS} (Sect. 2.2.1) denote as the longitudinal and the latitudinal angle.")
    T.head("Invariance equation")
    T.par(rf"Differentiating {T.ref('flow')} with respect to $t$ at $t=0$ gives $\mathbf{{f}}(\mathbf{{u}})$ on the left side, and the chain rule on the right side yields")
    T.tag("pde", r"\omega_0\,\frac{\partial\mathbf{u}}{\partial\theta_0}+\omega_1\,\frac{\partial\mathbf{u}}{\partial\theta_1}=\mathbf{f}(\mathbf{u})")
    T.par(rf"This partial differential equation is called the invariance equation ({SOV}, Eq. 6; {BOS}, Eq. 2; {HS}, Eq. 6). Conversely, let {T.ref('pde')} hold for all angles. Then "
          r"$\mathbf{y}(t)=\mathbf{u}(\theta_0+\omega_0t,\theta_1+\omega_1t)$ satisfies $\dot{\mathbf{y}}=\mathbf{f}(\mathbf{y})$ by the chain rule and has the initial state "
          rf"$\mathbf{{u}}(\theta_0,\theta_1)$. The solution of this initial value problem is unique, so that $\mathbf{{y}}(t)=\varphi_t(\mathbf{{u}}(\theta_0,\theta_1))$, which is {T.ref('flow')}. The two equations are therefore equivalent.")


def _which_orbits(T, r):
    al, w = r["alpha"], r["vector"]
    T.head("Periodic orbits that are surrounded by tori", False)
    T.par(r"Let $M$ be the monodromy matrix of a periodic orbit of period $T_0$, that is, the derivative of $\varphi_{T_0}$ with respect to the state at a point of the orbit. To first order, a deviation $\delta$ from the "
          rf"orbit becomes $M\delta$ after one period ({KL}, Eq. 4.3.1). The eigenvalues of $M$ are the Floquet multipliers. Two of the six are equal to 1, and the others occur in reciprocal pairs ({GM}, Sect. 1.2; {PA}, Eq. 2.45). "
          "For the selected orbit the remaining four are")
    T.lines([rf"\lambda_{k + 1}&=" + (number(v.real, 5) if abs(v.imag) < 1e-9 else rf"{number(v.real, 5)}{'+' if v.imag > 0 else '-'}{abs(v.imag):.5f}\,i") for k, v in enumerate(others(r["multipliers"]))])
    T.par(rf"A torus around the orbit is obtained from a pair $e^{{\pm i\alpha}}$ on the unit circle, here with $\alpha={number(al, 6)}$ rad. Let $\mathbf{{w}}=\mathbf{{w}}_r+i\,\mathbf{{w}}_i$ be its eigenvector, "
          r"$M\mathbf{w}=e^{i\alpha}\mathbf{w}$, with a position part of unit length. The deviations")
    T.tag("ellipse", r"\delta(\theta)=A\,\mathrm{Re}\left(\mathbf{w}\,e^{i\theta}\right)=A\,(\mathbf{w}_r\cos\theta-\mathbf{w}_i\sin\theta)")
    T.par(r"form an ellipse with the amplitude $A$. Since $M$ is real, it can be taken into the real part, which gives")
    T.lines([r"M\,\delta(\theta)&=A\,\mathrm{Re}(M\mathbf{w}\,e^{i\theta})", r"&=A\,\mathrm{Re}(\mathbf{w}\,e^{i(\theta+\alpha)})", r"&=\delta(\theta+\alpha)"])
    T.par(rf"Every point of the ellipse is advanced by the same angle $\alpha$, so that the ellipse as a whole is invariant. This is Proposition 2.3 of {GM}, where the ellipse is Eq. 18. The same ellipse is Eq. 4 of {BOS}, "
          rf"which writes the rotation with the opposite sign. Propagated with the linearised flow over one period, the ellipse generates a closed tube, which is the torus of the linearised motion ({GM}, Eq. 21).")
    T.par("For the selected orbit the two parts of the eigenvector are")
    T.eq(rf"\mathbf{{w}}_r={numbers(w.real, 4)}\,,\qquad \mathbf{{w}}_i={numbers(w.imag, 4)}")


def _persistence(T, r):
    c = r["circle"]
    T.head("Persistence of the tori in the full equations")
    T.par("The linearised flow has a torus for every amplitude. In the full equations the tori are deformed, and some of them do not persist. The reason appears in the equation for a small correction "
          r"$\mathbf{h}(\theta_0,\theta_1)$ of an approximate torus. In coordinates adapted to the torus this computation leads to equations of the form")
    T.tag("small", r"\omega_0\,\frac{\partial\mathbf{h}}{\partial\theta_0}+\omega_1\,\frac{\partial\mathbf{h}}{\partial\theta_1}=\mathbf{g}(\theta_0,\theta_1)")
    T.par(rf"with a known right side $\mathbf{{g}}$. The mean of $\mathbf{{g}}$ over both angles has to be zero, because the mean of the left side is zero. Equation {T.ref('small')} is written for the flow. Its counterpart for the map over "
          rf"one revolution is the small divisors equation $\xi(\theta)-\xi(\theta+\omega)=\eta(\theta)$ ({HM}, Eq. 16).")
    T.par(rf"Let both sides of {T.ref('small')} be expanded in Fourier series with the terms $e^{{i(k_0\theta_0+k_1\theta_1)}}$. The derivatives multiply a term by $ik_0$ and $ik_1$, and comparing the coefficients yields")
    T.tag("divisor", r"\mathbf{h}_{k_0k_1}=\frac{\mathbf{g}_{k_0k_1}}{i\,(k_0\,\omega_0+k_1\,\omega_1)}")
    T.par(rf"for all $k=(k_0,k_1)\neq(0,0)$. By {T.ref('free')} no divisor is zero, but arbitrarily small divisors occur. For an analytic $\mathbf{{g}}$ the convergence of the series is ensured if the divisors are bounded by a power of $\|k\|$,")
    T.tag("dioph", r"\frac{1}{|k_0\,\omega_0+k_1\,\omega_1|}\leq c\,\|k\|^{\nu}\,,\qquad c>0\,,\ \nu\geq1")
    T.par(rf"This is the Diophantine condition ({HS}, Sect. 2.2.1; {HM}, Sect. 3.2.1).")
    T.par(rf"The existence of tori of the full equations is the subject of the theory of Kolmogorov, Arnold and Moser. For the tori considered here it is stated in Theorem 4.3 of {JV}. The Hamiltonian is assumed to be real analytic, "
          "and the initial torus, here the periodic orbit, to have elliptic directions, distinct normal eigenvalues and a normal flow that is reducible to constant coefficients, which for a periodic orbit follows from the "
          f"theorem of Floquet ({KL}, Sect. 4.3). The frequencies and the normal eigenvalues of the initial torus have to satisfy a Diophantine condition, and those of the surrounding tori have to depend on the "
          "amplitudes in a nondegenerate way (Eqs. 4.3 and 4.7 there).")
    T.par("Then there is a Cantor set of frequency vectors for each of which the system has a real invariant torus. Close to the frequencies of the initial torus, the "
          "measure of the frequency vectors that are excluded is exponentially small. The program does not verify these assumptions for the selected orbit.")
    T.par(rf"The excluded frequencies are those with a ratio close to a rational number, so that a family of tori has gaps. In practice the gaps do not prevent the continuation of a family as long as they are not too large ({GM}, Sect. 2.2.5). Here "
          rf"$\omega_0/\omega_1={number(2 * np.pi / c.rho, 5)}$. The family has two parameters, for example the Jacobi constant and the size, or the two frequencies ({HS}, Sect. 2.2.3).")


# ------------------------------------------------- the methods that use a curve
def _curve(T, r):
    c, N = r["circle"], r["circle"].N
    T.head("Reduction of the torus to an invariant curve", False)
    T.par(r"Both forms of GMOS compute a closed curve instead of the surface. Let $\theta_0$ be fixed and let $\mathbf{v}(\theta)=\mathbf{u}(\theta_0,\theta)$. After the time")
    T.tag("time", r"T=\frac{2\pi}{\omega_0}\,,\qquad\rho=\omega_1T=2\pi\,\frac{\omega_1}{\omega_0}")
    T.par(rf"the angle $\theta_0$ has returned to its initial value modulo $2\pi$, and $\theta_1$ has increased by the rotation number $\rho$. Equation {T.ref('flow')} then becomes")
    T.tag("curve", r"\varphi_T\left(\mathbf{v}(\theta)\right)=\mathbf{v}(\theta+\rho)\qquad\mathrm{for\ every}\ \theta")
    T.par(rf"The curve as a whole is invariant under the stroboscopic map $\varphi_T$ ({GM}, Eqs. 7 and 8; {BOS}, Eqs. 19 and 20; {HS}, Eq. 7). In the section at multiples of $T$ it is shown as the blue line, and the "
          rf"ellipse {T.ref('ellipse')} as the dashed line.")
    T.head("Reconstruction of the torus from the curve")
    T.par(r"The invariant curve determines the whole torus. Let $\mathbf{v}$ be the curve at $\theta_0=0$. Every other state of the torus is obtained by propagation from the curve:")
    T.tag("back", r"\mathbf{u}(\theta_0,\theta_1)=\varphi_{\tau}\left(\mathbf{v}\left(\theta_1-\frac{\rho}{2\pi}\theta_0\right)\right)\,,\qquad\tau=\frac{\theta_0}{2\pi}T")
    T.par(rf"This is Eq. 9 of {GM}, and the following two steps are the proof of Proposition 2.1 there.")
    T.par(rf"<b>Periodicity.</b> Replacing $\theta_0$ by $\theta_0+2\pi$ changes the time to $\tau+T$ and reduces the argument of $\mathbf{{v}}$ by $\rho$. With $\varphi_{{\tau+T}}=\varphi_\tau\circ\varphi_T$ and {T.ref('curve')}, the "
          r"propagation over the additional time $T$ increases the argument by $\rho$ again, so that the state is unchanged.")
    T.par(rf"<b>Invariance.</b> Propagation over the time $t$ replaces $\tau$ by $\tau+t$ and hence $\theta_0$ by $\theta_0+\omega_0t$. The argument of $\mathbf{{v}}$ remains the same only if $\theta_1$ increases by "
          rf"$\rho\,\omega_0t/2\pi=\omega_1t$, which is {T.ref('flow')}.")
    T.par(rf"The curve determines $\rho$ only up to multiples of $2\pi$, because $\rho+2\pi$ describes the same curve with a different definition of the angles ({GM}, remark after Proposition 2.1).")
    T.head("Discrete representation of the curve")
    T.par(rf"The curve is represented by $N={N}$ states $\mathbf{{v}}_j=\mathbf{{v}}(\theta_j)$ at the angles $\theta_j=\theta_1^*+2\pi j/{N}$, where $\theta_1^*$ is the angle of the first point. Between these points it is "
          "interpolated by the truncated Fourier series")
    T.tags("fourier", [r"\mathbf{c}_k&=\frac{1}{N}\sum_{j=0}^{N-1}\mathbf{v}_j\,e^{-ik\theta_j}", rf"\mathbf{{v}}(\theta)&=\sum_{{k=-{N // 2}}}^{{{N // 2}}}\mathbf{{c}}_k\,e^{{ik\theta}}"])
    T.par(rf"The number $N$ is odd, so that every order $k$ has its counterpart $-k$ and the interpolated curve is real. A shift of the argument and a derivative act on each term separately: $\mathbf{{v}}(\theta+\rho)$ has the "
          r"coefficients $e^{ik\rho}\mathbf{c}_k$, and $d\mathbf{v}/d\theta$ has the coefficients $ik\,\mathbf{c}_k$. Substituting the first line into the second expresses the shift by a matrix $Q$:")
    T.tag("turn", r"\mathbf{v}(\theta_j+\rho)=\sum_{m=0}^{N-1}Q_{jm}(\rho)\,\mathbf{v}_m\,,\qquad Q_{jm}=\frac{1}{N}\sum_k\cos\left(k(\theta_j-\theta_m+\rho)\right)")
    T.par(rf"The unknowns are the $6\cdot{N}$ components of the states, $T$ and $\rho$, which are $6\cdot{N}+2={6 * N + 2}$ numbers. The equations are the $6\cdot{N}={6 * N}$ components of the invariance error")
    T.tag("gap", r"\mathbf{F}_j=\varphi_T(\mathbf{v}_j)-\mathbf{v}(\theta_j+\rho)=0")
    T.par(rf"{GM} (Eqs. 12 to 16) state this system for the Fourier coefficients, {BOS} (Eq. 21) and {HS} (Eqs. 13 to 17) for the states. In the last two works $\varphi_T$ is rotated by $-\rho$ instead, which gives the same solutions.")
    T.head("The four free parameters")
    T.par(rf"Equation {T.ref('curve')} does not determine the curve uniquely. If $\mathbf{{v}}(\theta)$ is a solution, two further families of solutions are")
    T.lines([r"&\mathbf{v}(\theta+\beta)\ \ \mathrm{for\ every}\ \beta:\ \mathrm{the\ same\ curve\ with\ another\ origin\ of\ the\ angle}", r"&\varphi_s(\mathbf{v}(\theta))\ \ \mathrm{for\ every}\ s:\ \mathrm{another\ curve\ of\ the\ same\ torus}"])
    T.par(rf"The second follows from $\varphi_T\circ\varphi_s=\varphi_s\circ\varphi_T$. These two shifts are the phases of the torus ({GM}, Sect. 2.2.1; {BOS}, p. 171). In addition, the tori themselves form a family with two parameters, so that "
          rf"four conditions have to be added ({GM}, Sect. 2.2.4).")
    T.par(rf"Each of the four parameters gives a solution of the linearised equations, so that the derivative of {T.ref('gap')} with respect to the {6 * N + 2} unknowns has a rank of at most {6 * N - 2}. In the test computations of the program "
          rf"the numerical rank is equal to this value. Two of the {6 * N} equations are therefore redundant to first order, a property of Hamiltonian systems that is described in Sect. 2.1.5 of {OL}.")


def _size(r):
    """What the three numbers for the size are."""
    return (rf"The size asked for, ${_group(r['found_km'])}$ km, is the largest distance of a point of the ellipse from its centre, and $s$ is the root mean square of these distances. On the computed torus the largest distance is ${_group(r['size_km'])}$ km.")


def _distance(T):
    """The phase conditions from the distance to a curve that is known already."""
    T.par(r"Let $\breve{\mathbf{v}}$ be a known curve in the vicinity of the unknown one. Let the unknown torus be shifted by $\beta=(\beta_0,\beta_1)$ in its two angles, and consider the mean squared distance between the two curves,")
    T.tag("distance", r"d(\beta)=\frac{1}{2\pi}\int_0^{2\pi}\left|\mathbf{u}(\theta_0+\beta_0,\theta+\beta_1)-\breve{\mathbf{u}}(\theta_0,\theta)\right|^2d\theta")
    T.par(rf"The phases are fixed by the requirement that no shift reduces this distance, which has the necessary condition that the derivatives of $d$ are zero at $\beta=0$ ({SOV}, Sect. 3.1; {BOS}, p. 171; {HS}, Eq. 19). For $\beta_1$ this derivative is")
    T.lines([r"\frac{1}{2}\frac{\partial d}{\partial\beta_1}(0)&=\frac{1}{2\pi}\int_0^{2\pi}(\mathbf{v}-\breve{\mathbf{v}})\cdot\frac{d\mathbf{v}}{d\theta}\,d\theta",
             r"&=\frac{1}{2\pi}\int_0^{2\pi}(\mathbf{v}-\breve{\mathbf{v}})\cdot\frac{d\breve{\mathbf{v}}}{d\theta}\,d\theta"])
    T.par(r"In the second line the derivative of $\mathbf{v}$ is replaced by the derivative of $\breve{\mathbf{v}}$. The two lines differ by the integral of $(\mathbf{v}-\breve{\mathbf{v}})\cdot\frac{d}{d\theta}(\mathbf{v}-\breve{\mathbf{v}})="
          r"\frac{1}{2}\frac{d}{d\theta}|\mathbf{v}-\breve{\mathbf{v}}|^2$ over a full revolution, which is zero. The resulting condition is linear in the unknown curve.")


# ------------------------------------------------- GMOS
def _conditions(T, r):
    po = r["orbit"]
    T.head("Selection of the torus: the conditions of GMOS", False)
    T.par(rf"GMOS is the method of Gómez and Mondelo {GM} in the form of Olikara and Scheeres ({BOS}, p. 159). Two parametrising conditions select the torus by its size and its Jacobi constant, and two phase conditions fix the "
          "origins of the angles:")
    T.tags("four", [r"\frac{1}{N}\sum_j\left|\mathbf{r}_j-\bar{\mathbf{r}}\right|^2&=s^2", r"\frac{1}{N}\sum_j C(\mathbf{v}_j)&=C_0",
                    r"\frac{1}{N}\sum_j(\mathbf{v}_j-\breve{\mathbf{v}}_j)\cdot\frac{d\breve{\mathbf{v}}_j}{d\theta}&=0", r"\frac{1}{N}\sum_j(\mathbf{v}_j-\breve{\mathbf{v}}_j)\cdot\mathbf{f}(\breve{\mathbf{v}}_j)&=0"])
    T.par(rf"Here $\mathbf{{r}}_j$ is the position contained in $\mathbf{{v}}_j$, $\bar{{\mathbf{{r}}}}$ is the mean of these positions, $C_0={number(po.jacobi, 6)}$ is the Jacobi constant of the periodic orbit, and $\breve{{\mathbf{{v}}}}$ is the curve before the "
          rf"correction. {_size(r)}")
    T.par(rf"The last three conditions are the discrete form of Eqs. 2.1d<sub>1</sub>, 2.1c<sub>2</sub> and 2.1c<sub>1</sub> of {OL}. The size replaces the distance along the family, Eq. 2.1d<sub>2</sub> there, because the torus of a given size is sought.")
    T.head("Derivation of the phase conditions")
    _distance(T)
    T.par(rf"The third condition of {T.ref('four')} is obtained when the integral is replaced by the mean over the $N$ points. The error of this mean consists of the Fourier coefficients of the integrand of the orders $\pm N,\pm2N,\ldots$, which "
          rf"decrease exponentially with the order for an analytic function ({HM}, Sect. 3.6).")
    T.par(rf"The fourth condition states the same requirement for the shift $\varphi_s$ along the trajectories, whose derivative at $s=0$ is $\mathbf{{f}}$. By {T.ref('pde')}, $\mathbf{{f}}$ is a linear combination of the two derivatives of $\mathbf{{u}}$. "
          r"On an invariant torus the third and the fourth condition together are therefore equivalent to the two conditions with $\partial\breve{\mathbf{u}}/\partial\theta_0$ and $\partial\breve{\mathbf{u}}/\partial\theta_1$.")


def _newton(T, r):
    c, m, N, M, grow = r["circle"], r["orbit"].model, r["circle"].N, r["circles"].shape[0], r["growth"]
    T.head("Newton's method", False)
    T.par(rf"Let the states be changed by $\delta\mathbf{{v}}_j$, the time by $\delta T$ and the rotation number by $\delta\rho$. Differentiating {T.ref('gap')} with {T.ref('turn')} gives the change of the invariance error to first order,")
    T.tag("newton", r"\delta\mathbf{F}_j=\Phi_j\,\delta\mathbf{v}_j-\sum_mQ_{jm}\,\delta\mathbf{v}_m+\mathbf{f}\left(\varphi_T(\mathbf{v}_j)\right)\delta T-\frac{d\mathbf{v}}{d\theta}(\theta_j+\rho)\,\delta\rho")
    T.par(rf"where $\Phi_j=\partial\varphi_T/\partial\mathbf{{x}}$ is the state transition matrix at $\mathbf{{v}}_j$. It is the solution of the variational equations ({KL}, Eq. 4.2.5), which are integrated together with the trajectory. Each iteration solves "
          r"$\delta\mathbf{F}_j=-\mathbf{F}_j$ together with the four linearised conditions.")
    T.par(rf"These are $6N+4={6 * N + 4}$ equations for {6 * N + 2} unknowns. Because two of the equations are redundant, the system is solved in the sense of least squares, as with the pseudo-inverse in {OL} (Sect. 2.1.5), and all equations are "
          "satisfied to the tolerance at convergence.")
    T.head("Multiple shooting")
    T.par((f"The largest Floquet multiplier of the periodic orbit is about {2 * grow:,.0f}, so that an error is amplified by about this factor in one revolution. " if grow > 5 else "")
          + rf"To limit the growth of errors, the revolution is divided into $M={M}$ arcs of equal duration, with a curve $\mathbf{{v}}^{{(q)}}$ at the beginning of each arc. Equation {T.ref('curve')} is replaced by")
    T.tags("pieces", [r"\varphi_{T/M}\left(\mathbf{v}^{(q)}(\theta)\right)&=\mathbf{v}^{(q+1)}(\theta)\,,\qquad q=0,\ldots,M-2", r"\varphi_{T/M}\left(\mathbf{v}^{(M-1)}(\theta)\right)&=\mathbf{v}^{(0)}(\theta+\rho)"])
    T.par(rf"This is Eq. 14 of {GM}. The corrections of the curves $1$ to $M-1$ follow from the correction of the first curve by means of the state transition matrices of the arcs, so that the linear system keeps its size. The principle is described on the "
          "page Differential correction.")
    if r["method"] == "gmos":
        T.par("The initial approximation is the ellipse of the linearised motion. The size is increased in steps, and every torus is the initial approximation of the next (<code>halo.tori.torus_about</code>). In the last step, "
              "the largest component of the defects between the arcs, in nondimensional units, decreases from iteration to iteration as")
    else:
        T.par("The initial approximation is the curve of the reference torus. The first defect is small, because the reference satisfies the invariance equation and differs only in its frequency. The largest component of the defects between the arcs, "
              "in nondimensional units, decreases from iteration to iteration as")
    T.eq(r"\;\rightarrow\;".join(power(max(h, 1e-16)) for h in r["history"]))


# ------------------------------------------------- the method of Henry and Scheeres
def _phased(T, r):
    i, po, m, c = r["info"], r["orbit"], r["orbit"].model, r["circle"]
    ref, th = i["reference"], np.degrees(i["theta"])
    v0, v1 = ref.frequencies()
    T.head("Selection of the torus: frequency, energy and phase", False)
    T.par(rf"This is the form of GMOS given by Henry and Scheeres {HS}. The conditions of GMOS select a torus of a given size, and the position of its first point depends on the initial approximation. The computation of connections between tori requires the state "
          rf"$\mathbf{{u}}(\theta_0^*,\theta_1^*)$ at two prescribed angles, on the torus with a prescribed frequency, as a smooth function of all three. At a fixed Jacobi constant the tori form a family with one parameter, for which $\omega_1$ is used "
          rf"({HS}, Sect. 2.2.3).")
    T.par("The torus is selected by the two conditions")
    T.tags("given", [r"\frac{1}{N}\sum_jC(\mathbf{v}_j)-C_0&=0", r"\frac{\rho}{T}-\omega_1^*&=0"])
    T.par(rf"with $C_0={number(po.jacobi, 6)}$ and $\omega_1^*={number(c.rho / c.T, 8)}$. They are Eq. 18 of {HS}, which is written with the energy $H=-C/2$.")
    T.head("Shift of a curve on its own torus")
    T.par(r"The origins of the angles are defined by a torus computed before, the reference $\breve{\mathbf{u}}$, whose curve is first shifted to the prescribed angles. "
          rf"Let $\breve{{\mathbf{{v}}}}$ be its curve at $\breve\theta_0$, with the first point at $\breve\theta_1$, and let $\Delta\theta_0=\theta_0^*-\breve\theta_0$ and $\Delta\theta_1=\theta_1^*-\breve\theta_1$. Propagation over the time $\Delta\theta_0/\breve\omega_0$ "
          rf"increases the first angle by $\Delta\theta_0$ and, by {T.ref('flow')}, the second by $\breve\omega_1\Delta\theta_0/\breve\omega_0$. The remainder of $\Delta\theta_1$ is a shift of the argument of the curve, so that")
    T.tag("shift", r"\left(\mathcal{Q}\,\breve{\mathbf{v}}\right)(\theta)=\varphi_{\Delta\theta_0/\breve\omega_0}\left(\breve{\mathbf{v}}\left(\theta+\Delta\theta_1-\frac{\breve\omega_1}{\breve\omega_0}\Delta\theta_0\right)\right)")
    T.par(rf"This is Eq. 22 of {HS}. By {T.ref('flow')} the operator $\mathcal{{Q}}$ maps an invariant torus to itself without approximation. In the implementation (<code>halo.tori.at_phase</code>), {r['circles'].shape[0]} curves of the reference are stored, and the propagation starts "
          rf"at the last of them before the prescribed angle, which limits the growth of errors. Here $\theta_0^*={number(th[0], 1)}^\circ$ and $\theta_1^*={number(th[1], 1)}^\circ$. In the following, $\breve{{\mathbf{{v}}}}$ denotes the curve after this shift.")
    T.head("Derivation of the phase conditions")
    _distance(T)
    T.par(r"For $\beta_0$ the same replacement leaves an additional term, because the integral extends over $\theta$ and not over $\theta_0$:")
    T.tag("rest", r"\frac{1}{2}\frac{\partial d}{\partial\beta_0}(0)=\frac{1}{2\pi}\int_0^{2\pi}(\mathbf{v}-\breve{\mathbf{v}})\cdot\frac{\partial\breve{\mathbf{u}}}{\partial\theta_0}\,d\theta+\frac{1}{4\pi}\frac{\partial}{\partial\theta_0}\int_0^{2\pi}\left|\mathbf{v}-\breve{\mathbf{v}}\right|^2d\theta")
    T.par(rf"The last term is quadratic in the difference between the two tori and is omitted. The omission changes the origin of the angles slightly, but not the torus. In {HS} the term does not appear, because the shifted angle is held fixed in the "
          "differentiation of the distance (unnumbered equation after Eq. 19). The two phase conditions are then")
    T.tag("phases", r"\frac{1}{N}\sum_j(\mathbf{v}_j-\breve{\mathbf{v}}_j)\cdot\frac{\partial\breve{\mathbf{u}}_j}{\partial\theta_q}=0\,,\qquad q=0,1")
    T.par(rf"These are Eqs. 21 and 23 of {HS}. The derivative around the curve follows from the coefficients $ik\,\mathbf{{c}}_k$ of the Fourier series ({HS}, Eq. 24). The derivative along the torus follows from {T.ref('pde')} without a finite difference ({HS}, Eq. 25):")
    T.tag("along", r"\frac{\partial\breve{\mathbf{u}}}{\partial\theta_0}=\frac{1}{\breve\omega_0}\left(\mathbf{f}(\breve{\mathbf{v}})-\breve\omega_1\frac{d\breve{\mathbf{v}}}{d\theta}\right)")
    d = c.U - i["reference_at"]
    T.par(rf"The first point $\mathbf{{v}}_0$ of the resulting curve is the state $\mathbf{{u}}(\theta_0^*,\theta_1^*)$ of the new torus ({HS}, Sect. 3.1), and the angles of all tori of the family are related to those of one reference. "
          rf"The reference used here has $\breve\omega_1={number(v1, 8)}$ and {100 * ref.amplitude / r['base'].amplitude:.0f} % of the size of the new torus. The root mean square distance between the two curves is {np.sqrt(np.mean(np.sum(d[:, :3] ** 2, 1))) * m.lstar:,.0f} km.")
    T.par(rf"The relation between the angles is established on the curve at $\theta_0^*$. Expanding {T.ref('phases')} to first order in $\omega_1^*-\breve\omega_1$ shows that the resulting shift is proportional to this difference, with a factor that "
          r"contains averages over the curve at $\theta_0^*$. With another value of $\theta_0^*$ the same state can therefore obtain slightly different angles, except on the reference itself.")


def _frequency(T, r):
    i, m, c = r["info"], r["orbit"].model, r["circle"]
    dU, dT, drho = i["rates"]
    T.head("Derivative with respect to the frequency", False)
    T.par(rf"Let the unknowns be collected in $\mathbf{{y}}=(\mathbf{{v}}_0,\ldots,\mathbf{{v}}_{{N-1}},T,\rho)$ and all equations in $\mathbf{{g}}(\mathbf{{y}},\omega_1^*)=0$. The solution $\mathbf{{y}}$ is a function of $\omega_1^*$, and differentiating the equations with respect to it gives")
    T.tag("implicit", r"\frac{\partial\mathbf{g}}{\partial\mathbf{y}}\,\frac{d\mathbf{y}}{d\omega_1^*}=-\frac{\partial\mathbf{g}}{\partial\omega_1^*}")
    T.par(rf"Since $\omega_1^*$ appears only in the second equation of {T.ref('given')}, the right side is 1 in this row and 0 in all others. The rows with 0 state that $d\mathbf{{y}}/d\omega_1^*$ lies in the kernel of the matrix without the frequency "
          rf"condition. This kernel has the dimension one, and the row with 1 determines the length of the vector. {HS} (Eqs. 38 to 43) proceed in this order, first with the kernel and then with the length.")
    T.par("The matrix is that of Newton's method, so that the derivative requires one additional solution of the linear system. For the torus shown it is")
    T.lines([rf"\frac{{dT}}{{d\omega_1}}&={number(dT, 5)}\,,\qquad\frac{{d\rho}}{{d\omega_1}}={number(drho, 5)}"])
    T.par(rf"in nondimensional units. To first order, the first point is displaced by {np.linalg.norm(dU[0, :3]) * 0.01 * abs(c.rho / c.T) * m.lstar:,.0f} km when $\omega_1$ changes by 1 %.")
    T.head("Frequency of the torus of a given size")
    T.par("The size is entered in km, and the corresponding frequency is computed with this derivative. The mean squared size is "
          r"$s^2=\frac{1}{N}\sum_j|\mathbf{r}_j-\bar{\mathbf{r}}|^2$. " + _size(r) + r" The sum of the deviations from the mean is zero, so that the derivative of $\bar{\mathbf{r}}$ does not contribute and")
    T.tag("slope", r"\frac{d(s^2)}{d\omega_1}=\frac{2}{N}\sum_j(\mathbf{r}_j-\bar{\mathbf{r}})\cdot\frac{d\mathbf{r}_j}{d\omega_1}")
    T.par("Newton's method for this single unknown gives the following sequence from the reference to the torus shown (<code>halo.tori.phased_about</code>):")
    T.lines([rf"\omega_1&={number(q['w1'], 8)}\,,\qquad s={number(np.sqrt(q['size2']) * m.lstar, 2)}\ \mathrm{{km}}" for q in _some(i["tried"])])
    T.par(rf"The method fails where the frequency is stationary along the family, $d\omega_1/d(s^2)=0$, because $\omega_1$ does not distinguish the tori there. A family with such a point is shown in Fig. 3 of {JN} for the planar bicircular problem. "
          "In this case the size has to be used as the parameter, as in GMOS.")


def _some(rows, most=8):
    return rows if len(rows) <= most else rows[:most // 2] + rows[-most // 2:]


# ------------------------------------------------- the whole torus
def _surface(T, r):
    m, G = r["orbit"].model, r["grid"]
    n0, n1 = G.shape[:2]
    n = G.size
    T.head("Method: the invariance equation on the whole torus", False)
    T.par(rf"In this method {T.ref('pde')} is solved directly for the surface $\mathbf{{u}}$ and the two frequencies ({SOV}, Eq. 6; {BOS}, Eqs. 2 and 6). No trajectory is integrated in the correction, whereas in GMOS the numerical integration takes the place of the derivative with respect to $\theta_0$.")
    T.head("Discrete representation of the surface")
    T.par(rf"The surface is represented by its values $\mathbf{{u}}_{{ij}}=\mathbf{{u}}(2\pi i/N_0,\,2\pi j/N_1)$ on a grid of $N_0\times N_1={n0}\times{n1}$ points. In each direction the values are interpolated by a Fourier series. The derivative multiplies its coefficients by $ik$, "
          "which is equivalent to the product of the values with a matrix:")
    T.tags("matrices", [r"\left(\frac{\partial\mathbf{u}}{\partial\theta_0}\right)_{ij}&=\sum_mD^{(0)}_{im}\,\mathbf{u}_{mj}\,,\qquad\left(\frac{\partial\mathbf{u}}{\partial\theta_1}\right)_{ij}=\sum_mD^{(1)}_{jm}\,\mathbf{u}_{im}",
                        r"D_{jm}&=-\frac{1}{N}\sum_kk\,\sin\left(k(\theta_j-\theta_m)\right)"])
    T.par(rf"Inserting {T.ref('matrices')} into {T.ref('pde')} gives $6N_0N_1={_group(n)}$ equations for the {n:,} components of the states and the two frequencies. This is the method PDE(DFT) of {BOS} (p. 165). {SOV} use finite differences instead (Sect. 4.1).")
    T.head("Selection of the torus")
    T.par("As in GMOS, four parameters are free: the two parameters of the family and the origins of the two angles. The size and the Jacobi constant select the torus and are prescribed on the curve $i=0$:")
    T.tags("four", [r"\frac{1}{N_1}\sum_j\left|\mathbf{r}_{0j}-\bar{\mathbf{r}}_0\right|^2&=s^2", r"\frac{1}{N_1}\sum_j C(\mathbf{u}_{0j})&=C_0"])
    T.par(rf"Here $\mathbf{{r}}_{{0j}}$ is the position contained in $\mathbf{{u}}_{{0j}}$, $\bar{{\mathbf{{r}}}}_0$ is the mean of these positions, and $C_0$ is the Jacobi constant of the periodic orbit. A mean Jacobi constant is also prescribed in {BOS} (p. 164).")
    T.par(r"For the angles, let $\breve{\mathbf{u}}$ be the surface before the correction. The origins of the angles are fixed by the requirement that no shift of the new surface reduces the mean squared distance over both angles,")
    T.tag("distance", r"d(\beta)=\frac{1}{4\pi^2}\int\!\!\int\left|\mathbf{u}(\theta_0+\beta_0,\theta_1+\beta_1)-\breve{\mathbf{u}}(\theta_0,\theta_1)\right|^2d\theta_0\,d\theta_1")
    T.par(r"Its derivative at $\beta=0$ is twice the mean of $(\mathbf{u}-\breve{\mathbf{u}})\cdot\partial\mathbf{u}/\partial\theta_q$. The derivative of $\mathbf{u}$ can be replaced by that of $\breve{\mathbf{u}}$, because the difference is the mean of "
          r"$\frac{1}{2}\frac{\partial}{\partial\theta_q}|\mathbf{u}-\breve{\mathbf{u}}|^2$, which is zero over a full revolution. This yields")
    T.tag("phases", r"\sum_{ij}(\mathbf{u}_{ij}-\breve{\mathbf{u}}_{ij})\cdot\frac{\partial\breve{\mathbf{u}}_{ij}}{\partial\theta_q}=0\,,\qquad q=0,1")
    T.par(rf"These are the phase conditions of {SOV} (Eq. 7) and {BOS} (Eq. 8), in which the term with $\breve{{\mathbf{{u}}}}$ alone is zero for the same reason.")
    T.head("Newton's method")
    T.par(rf"Let the surface be changed by $\delta\mathbf{{u}}$ and the frequencies by $\delta\omega_0$ and $\delta\omega_1$. To first order, the difference between the two sides of {T.ref('pde')} changes by")
    T.tag("newton", r"\omega_0\frac{\partial\,\delta\mathbf{u}}{\partial\theta_0}+\omega_1\frac{\partial\,\delta\mathbf{u}}{\partial\theta_1}-\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{u}+\frac{\partial\mathbf{u}}{\partial\theta_0}\,\delta\omega_0+\frac{\partial\mathbf{u}}{\partial\theta_1}\,\delta\omega_1")
    T.par(rf"With the four conditions there are {n + 4:,} equations for {n + 2:,} unknowns. The surplus of two equations is a property of Hamiltonian systems ({OL}, Sect. 2.1.5). Following {OL} (Eqs. 2.11 and 2.17), two unfolding parameters $\kappa_0,\kappa_1$ make the system square: the terms "
          r"$\kappa_q\,S\,\partial\mathbf{u}/\partial\theta_q$ are added, where $S$ is the matrix of the symplectic form. Up to the sign, these vectors are the gradients of the two actions of the torus.")
    T.par(rf"Proposition 1 of {OL} (Sect. 2.2.2) applies to a quasi-periodic solution with a neighbourhood that a canonical transformation puts into the normal form in action–angle coordinates with an exponentially small remainder. Then every nearby quasi-periodic solution of the system with "
          r"the additional terms has exponentially small unfolding parameters. If the neighbourhood is completely filled with tori, the parameters are zero. In the implementation (<code>halo.tori.solve_surface</code>) $\kappa_0$ and $\kappa_1$ are not retained, and the residual is evaluated for the "
          rf"original equation {T.ref('pde')}.")
    T.par("The initial approximation is the torus of the linearised motion. The size is increased in steps, and every torus is the initial approximation of the next (<code>halo.tori.surface_about</code>). In the last step, the largest component of the residual, "
          "in nondimensional units, decreases from iteration to iteration as")
    T.eq(r"\;\rightarrow\;".join(power(max(h, 1e-16)) for h in r["history"]))
    T.par("Since no trajectory is integrated in the correction, the instability of the periodic orbit does not amplify errors along a trajectory. The system of equations is much larger than in GMOS, and the number of grid points is limited to 1,200 in the implementation. Orbits with a close approach to a primary "
          "can require more points, and GMOS has to be used for them.")


# ------------------------------------------------- the result
def _result(T, r):
    c, m, po = r["circle"], r["orbit"].model, r["orbit"]
    day, (w0, w1) = m.tstar / K.DAY, c.frequencies()
    T.head("Computed torus and accuracy", False)
    T.par("The frequencies, the time of one revolution and the rotation number are")
    T.lines([rf"\omega_0&={number(w0, 6)}\,,\qquad T={number(c.T, 6)}={number(c.T * day, 4)}\ \mathrm{{days}}",
             rf"\omega_1&={number(w1, 6)}\,,\qquad\rho={number(c.rho, 6)}\ \mathrm{{rad}}={number(np.degrees(c.rho), 3)}^\circ"])
    T.par(rf"The periodic orbit has the period ${number(po.period * day, 4)}$ days and $\alpha={number(np.degrees(r['alpha']), 3)}^\circ$. For small tori the two differences are proportional to the square of the size, because the frequencies depend on the squared "
          rf"amplitude through the actions ({JV}, Eqs. 2.6 and 2.7). The angle $\theta_1$ around the tube increases by $2\pi$ in $2\pi/|\rho|={number(2 * np.pi / abs(c.rho), 3)}$ revolutions.")
    if r["method"] == "phased":
        T.par("The state at the prescribed angles, in nondimensional units, is")
        T.eq(rf"\mathbf{{u}}(\theta_0^*,\theta_1^*)={numbers(c.U[0], 8)}")
    where = "surface" if r["method"] == "surface" else "curve"
    T.par(rf"The invariance error is evaluated between the points of the {where}, as in {GM} (Sect. 2.2.6). States at intermediate angles are propagated arc by arc over the time $T$ and compared with the interpolated {where}. The largest difference is ${power(max(r['between'], 1e-16))}$ in each component, in nondimensional units.")


def _away(T, r):
    if not r["away"]:
        return
    (ls, _), (lu, _) = r["away"]
    c, m = r["circle"], r["orbit"].model
    T.head("Stable and unstable directions of the torus", False)
    T.par(r"An unstable periodic orbit has a direction in which deviations grow and one in which they decay. The tori in its vicinity have corresponding directions. At every point of the curve there is a direction $\delta\mathbf{v}(\theta)$ that the linearised map takes to the direction "
          r"at the image point, multiplied by one common factor $\lambda$:")
    T.tag("bundle", r"\Phi(\theta)\,\delta\mathbf{v}(\theta)=\lambda\,\delta\mathbf{v}(\theta+\rho)")
    if r["method"] == "surface":
        T.par(r"Here $\mathbf{v}(\theta)=\mathbf{u}(0,\theta)$ is one curve of the torus. The flow over the time $T=2\pi/\omega_0$ maps it to itself and advances its angle by $\rho=\omega_1T$.")
    T.par(rf"The matrix $\Phi(\theta)$ is $\partial\varphi_T/\partial\mathbf{{x}}$ at $\mathbf{{v}}(\theta)$. Such a field of directions is called an invariant bundle, and {T.ref('bundle')} is Eq. 10 of {HS} and Eq. 7 of {JN}. For the $N$ points of the curve, with the shift expressed by a matrix, it becomes an eigenvalue problem "
          rf"for a matrix of size $6N$ ({HS}, Eq. 27), which is solved by <code>halo.tori.hyperbolic_bundle</code>.")
    T.par(rf"<b>The eigenvalues lie on circles.</b> If $\delta\mathbf{{v}}(\theta)$ belongs to $\lambda$, inserting it into {T.ref('bundle')} shows that $e^{{ik\theta}}\delta\mathbf{{v}}(\theta)$ belongs to $\lambda e^{{-ik\rho}}$ for every integer $k$. "
          rf"All these eigenvalues have the same modulus and describe the same direction. The real eigenvector belongs to the real eigenvalue ({HS}, Sect. 3.2; {JN}, Sect. 2.3).")
    T.par(rf"<b>The two factors are reciprocal.</b> The state transition matrix is symplectic, $\Phi^{{\top}}S\,\Phi=S$ ({KL}, Sect. 4.3). With {T.ref('bundle')} for both directions, $g(\theta)=\delta\mathbf{{v}}_s\cdot S\,\delta\mathbf{{v}}_u$ satisfies $\lambda_s\lambda_u\,g(\theta+\rho)=g(\theta)$. "
          rf"The maximum of $|g|$ over the curve is the same on both sides, so that $|\lambda_s\lambda_u|=1$ if $g$ is not zero everywhere. {JN} (Sect. 2.3) state the same relation. For the torus shown,")
    T.lines([rf"\lambda_u&={number(lu, 4)}\,,\qquad\lambda_s={power(ls, 5)}", rf"\lambda_s\lambda_u-1&={power(ls * lu - 1)}"])
    T.par(rf"A deviation in the unstable direction doubles in ${number(np.log(2) / np.log(abs(lu)) * c.T * m.tstar / K.DAY, 2)}$ days, which follows from Eq. 2.59 of {PA} with $T$ and $\lambda_u$. The states $\mathbf{{v}}(\theta)\pm\varepsilon\,\delta\mathbf{{v}}(\theta)$ with a small $\varepsilon$ are the initial states of the stable and "
          rf"the unstable manifold of the torus, also called its whiskers ({HS}, Eq. 9; {JN}, Sect. 2.4). The manifolds are computed by <code>halo.tori.torus_manifold</code>.")


def _compared(T, r):
    """The methods side by side, when more than one was used on this torus."""
    T.head("Comparison of the methods", False)
    if not r["others"]:
        T.par("When the torus is computed with another method, the difference between the results is given here. To obtain it, select the method and press Compute the torus.")
        return
    a, m = r["base"], r["orbit"].model
    for q in r["others"]:
        b = q["base"]
        T.par(f"For the same torus, the result differs from that of {NAMES[q['method']]} by")
        T.lines([rf"\Delta T&={power(max(abs(a.T - b.T) * m.tstar, 1e-12))}\ \mathrm{{s}}\,,\qquad\Delta\rho={power(max(abs(a.rho - b.rho), 1e-16))}\ \mathrm{{rad}}"])
    used = {r["method"], *(q["method"] for q in r["others"])}
    if "surface" in used:
        T.par("The method for the whole torus has only the linearised motion in common with the other two, so that the agreement is a check of both.")
    if {"gmos", "phased"} <= used:
        T.par("GMOS and its form with frequency and phase use the same numerical integration but different conditions. The size is prescribed in the first, and the frequency in the second.")
    for z in (r, *r["others"]):
        T.par(f"{NAMES[z['method']][:1].upper() + NAMES[z['method']][1:]}: {z['unknowns']:,} unknowns, {z['seconds']:.2f} s.")
