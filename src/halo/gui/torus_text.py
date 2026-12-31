"""The theory of the tab Tori: definitions, derivations and the numbers of the torus on the page.

The equation numbers of the sources are given where a statement is taken from them. Everything else is derived in the text.
"""
from __future__ import annotations

import numpy as np

from .. import constants as K
from .frames_text import Text, number, numbers, power

NAMES = {"gmos": "GMOS", "surface": "the whole torus", "phased": "GMOS with given frequency and phase"}
GM, OS, BOS, SOV, HS, JO, OL = "[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[7]"
SOURCES = (
    "Gómez and Mondelo, The dynamics around the collinear equilibrium points of the RTBP, Physica D 157 (2001), 283–321.",
    "Olikara and Scheeres, Numerical method for computing quasi-periodic orbits and their stability in the restricted three-body problem, "
    "Advances in the Astronautical Sciences 145 (2012), 911–930.",
    "Baresi, Olikara and Scheeres, Fully numerical methods for continuing families of quasi-periodic invariant tori in astrodynamics, "
    "J. Astronaut. Sci. 65 (2018), 157–182.",
    "Schilder, Osinga and Vogt, Continuation of quasi-periodic invariant tori, SIAM J. Appl. Dyn. Syst. 4 (2005), 459–488.",
    "Henry and Scheeres, Fully numerical computation of heteroclinic connection families in the spatial three-body problem, "
    "Commun. Nonlinear Sci. Numer. Simul. 130 (2024), 107780.",
    "Jorba, Numerical computation of the normal behaviour of invariant curves of n-dimensional maps, Nonlinearity 14 (2001), 943–976; "
    "used as in Jorba and Nicolás, Commun. Nonlinear Sci. Numer. Simul. 89 (2020), 105327, Sect. 2.3.",
    "Olikara, Computation of quasi-periodic tori and heteroclinic connections in astrodynamics using collocation techniques, "
    "PhD thesis, University of Colorado Boulder (2016).",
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
    T.title("Quasi-periodic orbits and their tori")
    T.par("The four views show the same trajectory at the same time. The white dot is where it is now, the bright white line its last revolution and the "
          "faint one the revolutions before. The axes of the phase space have their own scales.")
    T.par(r"The third view shows only the two angles $\theta_0$ along the torus and $\theta_1$ around it; the radii there have no meaning. The section keeps the state "
          "after every revolution, or where the trajectory passes a plane upwards. Click a point to go to its time.")
    if r["size_km"] < 0.9 * r["asked_km"]:
        T.par(f"<b>Newton's method found tori up to {r['size_km']:,.0f} km here, not up to the {r['asked_km']:,.0f} km asked for. The largest one is shown.</b>")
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
    T.head("What they are good for", False)
    T.par("Tori come in families, so a mission can choose the size and the phase, for example to stay out of an eclipse. Two spacecraft on the same torus have the same two frequencies: "
          "the differences of their angles stay constant, so they do not drift apart. Gaia and Planck flew quasi-periodic orbits about the Sun–Earth point L2.")
    T.head("Sources", False)
    for k, s in enumerate(SOURCES):
        T.par(f"<i>[{k + 1}] {s}</i>")
    return T.html()


# ------------------------------------------------- what a torus is
def _definition(T):
    T.head("Definition", False)
    T.par(r"The equations of motion are $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x})$, where the state $\mathbf{x}$ has six elements: position and velocity in the rotating frame. "
          r"$\varphi_t(\mathbf{x})$ is the state that $\mathbf{x}$ reaches after the time $t$. So $\varphi_s(\varphi_t(\mathbf{x}))=\varphi_{s+t}(\mathbf{x})$.")
    T.par(r"Let $\mathbf{u}(\theta_0,\theta_1)$ be a smooth surface of states that repeats after $2\pi$ in each angle: a torus. It is an invariant torus with quasi-periodic motion if there are "
          r"two constant frequencies $\omega_0$ and $\omega_1$ with")
    T.tag("flow", r"\varphi_t\left(\mathbf{u}(\theta_0,\theta_1)\right)=\mathbf{u}(\theta_0+\omega_0t,\ \theta_1+\omega_1t)")
    T.par("for all angles and all times, and")
    T.tag("free", r"k_0\,\omega_0+k_1\,\omega_1\neq0")
    T.par(rf"for all integers $k_0,k_1$ that are not both zero. {T.ref('flow')} says that a trajectory that starts on the surface stays on it, and that both angles grow evenly. {T.ref('free')} says that "
          r"it never closes; it then comes as near as wanted to every point of the surface. $\theta_0$ goes along the periodic orbit and $\theta_1$ around the tube. "
          f"({GM}, Eq. 6; {HS}, Eq. 5.)")
    T.head("The same as a differential equation")
    T.par(rf"Take the derivative of {T.ref('flow')} with respect to $t$ at $t=0$. On the left it is $\mathbf{{f}}(\mathbf{{u}})$, on the right the chain rule applies:")
    T.tag("pde", r"\omega_0\,\frac{\partial\mathbf{u}}{\partial\theta_0}+\omega_1\,\frac{\partial\mathbf{u}}{\partial\theta_1}=\mathbf{f}(\mathbf{u})")
    T.par(rf"The converse also holds. If {T.ref('pde')} is true everywhere, then $\mathbf{{y}}(t)=\mathbf{{u}}(\theta_0+\omega_0t,\theta_1+\omega_1t)$ has the derivative $\dot{{\mathbf{{y}}}}=\mathbf{{f}}(\mathbf{{y}})$ "
          rf"and starts at $\mathbf{{u}}(\theta_0,\theta_1)$. Only one trajectory does so, which is {T.ref('flow')}. {T.ref('pde')} is called the invariance equation. ({SOV}, Eq. 6; {BOS}, Eq. 2; {HS}, Eq. 6.)")


def _which_orbits(T, r):
    al, w = r["alpha"], r["vector"]
    T.head("Which periodic orbits have tori around them", False)
    T.par(r"A small deviation $\delta$ from a periodic orbit of period $T_0$ becomes $M\delta$ after one period. $M$ is the monodromy matrix, the derivative of $\varphi_{T_0}$ at a point of the orbit. "
          "Two of its six eigenvalues, the multipliers, are always 1. The others are here:")
    T.lines([rf"\lambda_{k + 1}&=" + (number(v.real, 5) if abs(v.imag) < 1e-9 else rf"{number(v.real, 5)}{'+' if v.imag > 0 else '-'}{abs(v.imag):.5f}\,i") for k, v in enumerate(others(r["multipliers"]))])
    T.par(rf"A pair $e^{{\pm i\alpha}}$ on the unit circle is needed, here with $\alpha={number(al, 6)}$ rad. Let $\mathbf{{w}}=\mathbf{{w}}_r+i\,\mathbf{{w}}_i$ be its eigenvector, "
          r"$M\mathbf{w}=e^{i\alpha}\mathbf{w}$. The deviations")
    T.tag("ellipse", r"\delta(\theta)=A\,\mathrm{Re}\left(\mathbf{w}\,e^{i\theta}\right)=A\,(\mathbf{w}_r\cos\theta-\mathbf{w}_i\sin\theta)")
    T.par(r"form an ellipse of size $A$. $M$ is real, so it can be taken into the real part:")
    T.lines([r"M\,\delta(\theta)&=A\,\mathrm{Re}(M\mathbf{w}\,e^{i\theta})", r"&=A\,\mathrm{Re}(\mathbf{w}\,e^{i(\theta+\alpha)})", r"&=\delta(\theta+\alpha)"])
    T.par("Every point of the ellipse moves on by the same angle, so the ellipse as a whole comes back to itself. Over one period it sweeps a tube that closes: the torus of the linear motion. "
          f"({GM}, Sect. 1.2; {BOS}, Eq. 4.) In numbers, with a position part of length 1:")
    T.eq(rf"\mathbf{{w}}_r={numbers(w.real, 4)}\,,\qquad \mathbf{{w}}_i={numbers(w.imag, 4)}")


def _persistence(T, r):
    c = r["circle"]
    T.head("Why most of these tori remain in the full equations")
    T.par("The linear motion has a torus of every size. In the full equations the tori change their shape, and some of them disappear. The reason is seen when a torus is corrected by a small "
          r"$\mathbf{h}(\theta_0,\theta_1)$. The simplest form of the equation for it is")
    T.eq(r"\omega_0\,\frac{\partial\mathbf{h}}{\partial\theta_0}+\omega_1\,\frac{\partial\mathbf{h}}{\partial\theta_1}=\mathbf{g}(\theta_0,\theta_1)")
    T.par(r"with a known right side of mean zero. Write both sides as Fourier series, with the terms $e^{i(k_0\theta_0+k_1\theta_1)}$. A derivative multiplies a term by $ik_0$ or $ik_1$, so")
    T.tag("divisor", r"\mathbf{h}_{k_0k_1}=\frac{\mathbf{g}_{k_0k_1}}{i\,(k_0\,\omega_0+k_1\,\omega_1)}")
    T.par(rf"By {T.ref('free')} no divisor is zero, but some are very small. The series still converges if the divisors do not shrink faster than a power of $k=(k_0,k_1)$:")
    T.tag("dioph", r"\frac{1}{|k_0\,\omega_0+k_1\,\omega_1|}\leq c\,\|k\|^{\nu}\,,\qquad c>0\,,\ \nu\geq1")
    T.par(rf"This is the Diophantine condition ({HS}, Sect. 2.2.1). KAM theory shows that, under general conditions, tori with such frequencies remain. The frequencies left out lie near ratios of small whole numbers, so "
          rf"the family of tori has gaps. In practice they do not disturb the computation as long as they are small ({GM}, Sect. 2.2.5). Here "
          rf"$\omega_0/\omega_1={number(2 * np.pi / c.rho, 5)}$.")
    T.par(r"The family has two parameters, for example the Jacobi constant and the size, or the two frequencies.")


# ------------------------------------------------- the methods that use a curve
def _curve(T, r):
    c, N = r["circle"], r["circle"].N
    T.head("From the torus to a curve", False)
    T.par(r"Both GMOS methods look for a curve instead of the surface. Hold $\theta_0$ and let $\theta_1$ run: $\mathbf{v}(\theta)=\mathbf{u}(\theta_0,\theta)$. After the time")
    T.tag("time", r"T=\frac{2\pi}{\omega_0}\,,\qquad\rho=\omega_1T=2\pi\,\frac{\omega_1}{\omega_0}")
    T.par(rf"$\theta_0$ is again where it was and $\theta_1$ has grown by $\rho$, the rotation number. So {T.ref('flow')} becomes")
    T.tag("curve", r"\varphi_T\left(\mathbf{v}(\theta)\right)=\mathbf{v}(\theta+\rho)\qquad\mathrm{for\ every}\ \theta")
    T.par(rf"The curve as a whole is mapped to itself. In the section at every T it is the blue line; the dashed one is the ellipse {T.ref('ellipse')}. ({GM}, Eqs. 7 and 8; {BOS}, Eq. 19; {HS}, Eq. 7.)")
    T.head("Nothing is lost: the torus follows from the curve")
    T.par(r"Let the curve be the one at $\theta_0=0$. Every other point of the torus is reached by flying from it:")
    T.tag("back", r"\mathbf{u}(\theta_0,\theta_1)=\varphi_{\tau}\left(\mathbf{v}\left(\theta_1-\frac{\rho}{2\pi}\theta_0\right)\right)\,,\qquad\tau=\frac{\theta_0}{2\pi}T")
    T.par(rf"<b>It closes.</b> For $\theta_0+2\pi$ the time is $\tau+T$ and the argument is smaller by $\rho$. With $\varphi_{{\tau+T}}=\varphi_\tau\circ\varphi_T$ and {T.ref('curve')}, the "
          r"last $T$ adds $\rho$ to the argument again, so the state is the same.")
    T.par(rf"<b>It is invariant.</b> Fly for the time $t$. This is $\tau\to\tau+t$, so $\theta_0\to\theta_0+\omega_0t$. The argument must not change, so $\theta_1$ grows by $\rho\,\omega_0t/2\pi=\omega_1t$. This is {T.ref('flow')}. "
          f"({GM}, Eq. 9 and Proposition 2.1.)")
    T.par(r"The curve fixes $\rho$ only up to whole turns: $\rho+2\pi$ describes the same curve with another counting of the angles.")
    T.head("A curve in the computer")
    T.par(rf"The curve is kept as $N={N}$ states $\mathbf{{v}}_j=\mathbf{{v}}(\theta_j)$ at $\theta_j=\theta_1^*+2\pi j/{N}$, where $\theta_1^*$ is the angle of the first point. Between them it is a Fourier series:")
    T.tags("fourier", [r"\mathbf{c}_k&=\frac{1}{N}\sum_{j=0}^{N-1}\mathbf{v}_j\,e^{-ik\theta_j}", rf"\mathbf{{v}}(\theta)&=\sum_{{k=-{N // 2}}}^{{{N // 2}}}\mathbf{{c}}_k\,e^{{ik\theta}}"])
    T.par(rf"$N$ is odd, so that each $k$ has its partner $-k$ and the curve is real. A turn and a derivative follow term by term: $\mathbf{{v}}(\theta+\rho)$ has the coefficients $e^{{ik\rho}}\mathbf{{c}}_k$, and "
          r"$d\mathbf{v}/d\theta$ has $ik\,\mathbf{c}_k$. Put the sum for $\mathbf{c}_k$ into the second line, and the turn is a matrix:")
    T.tag("turn", r"\mathbf{v}(\theta_j+\rho)=\sum_{m=0}^{N-1}Q_{jm}(\rho)\,\mathbf{v}_m\,,\qquad Q_{jm}=\frac{1}{N}\sum_k\cos\left(k(\theta_j-\theta_m+\rho)\right)")
    T.par(rf"The unknowns are $6\cdot{N}+2={6 * N + 2}$ numbers: the states, $T$ and $\rho$. The equations are the $6\cdot{N}={6 * N}$ differences")
    T.tag("gap", r"\mathbf{F}_j=\varphi_T(\mathbf{v}_j)-\mathbf{v}(\theta_j+\rho)=0")
    T.par(rf"({GM}, Eqs. 12 to 16, for the Fourier coefficients; {BOS}, Eq. 21, and {HS}, Eqs. 13 to 17, for the states. There $\varphi_T$ is turned back by $\rho$ instead, which gives the same solutions.)")
    T.head("Four conditions are missing")
    T.par(rf"{T.ref('curve')} has many solutions. If $\mathbf{{v}}(\theta)$ is one, then")
    T.lines([r"&\mathbf{v}(\theta+\beta)\ \ \mathrm{is\ one:\ the\ same\ curve,\ counted\ from\ another\ point}", r"&\varphi_s(\mathbf{v}(\theta))\ \ \mathrm{is\ one:\ another\ curve\ of\ the\ same\ torus}"])
    T.par(r"The second holds because $\varphi_T\circ\varphi_s=\varphi_s\circ\varphi_T$. These two shifts are the phases. In addition the tori themselves form a family with two parameters. "
          rf"Together these are four free numbers. The matrix of the derivatives of {T.ref('gap')} shows the same: with {6 * N + 2} unknowns it has the rank {6 * N - 2}.")


def _size(r):
    """What the three numbers for the size are."""
    return (rf"The size asked for, ${_group(r['found_km'])}$ km, is the largest distance of the ellipse from its middle; the root mean square of this ellipse is $s$. On the torus itself the largest distance is ${_group(r['size_km'])}$ km.")


def _distance(T):
    """The phase conditions from the distance to a curve that is known already."""
    T.par(r"Let $\breve{\mathbf{v}}$ be a curve that is known already and lies near the new one. Shift the new torus by $\beta=(\beta_0,\beta_1)$ in its two angles and measure the mean squared distance between the two curves:")
    T.tag("distance", r"d(\beta)=\frac{1}{2\pi}\int_0^{2\pi}\left|\mathbf{u}(\theta_0+\beta_0,\theta+\beta_1)-\breve{\mathbf{u}}(\theta_0,\theta)\right|^2d\theta")
    T.par(r"The phases are right when no shift brings the curves closer: $d$ is smallest at $\beta=0$. For $\beta_1$:")
    T.lines([r"\frac{1}{2}\frac{\partial d}{\partial\beta_1}(0)&=\frac{1}{2\pi}\int_0^{2\pi}(\mathbf{v}-\breve{\mathbf{v}})\cdot\frac{d\mathbf{v}}{d\theta}\,d\theta",
             r"&=\frac{1}{2\pi}\int_0^{2\pi}(\mathbf{v}-\breve{\mathbf{v}})\cdot\frac{d\breve{\mathbf{v}}}{d\theta}\,d\theta"])
    T.par(r"In the second line $\mathbf{v}$ was replaced by $\breve{\mathbf{v}}$ in the derivative. The difference is the integral of $(\mathbf{v}-\breve{\mathbf{v}})\cdot\frac{d}{d\theta}(\mathbf{v}-\breve{\mathbf{v}})="
          r"\frac{1}{2}\frac{d}{d\theta}|\mathbf{v}-\breve{\mathbf{v}}|^2$ over a full turn, which is zero. This makes the condition linear in the unknown curve.")


# ------------------------------------------------- GMOS
def _conditions(T, r):
    po = r["orbit"]
    T.head("Which torus: the conditions of GMOS", False)
    T.par("The first two conditions choose the torus, by its size and its Jacobi constant. The other two fix the phases:")
    T.tags("four", [r"\frac{1}{N}\sum_j\left|\mathbf{r}_j-\bar{\mathbf{r}}\right|^2&=s^2", r"\frac{1}{N}\sum_j C(\mathbf{v}_j)&=C_0",
                    r"\frac{1}{N}\sum_j(\mathbf{v}_j-\breve{\mathbf{v}}_j)\cdot\frac{d\breve{\mathbf{v}}_j}{d\theta}&=0", r"\frac{1}{N}\sum_j(\mathbf{v}_j-\breve{\mathbf{v}}_j)\cdot\mathbf{f}(\breve{\mathbf{v}}_j)&=0"])
    T.par(rf"$\mathbf{{r}}_j$ is the position in $\mathbf{{v}}_j$ and $\bar{{\mathbf{{r}}}}$ the mean of all of them, $C_0={number(po.jacobi, 6)}$ is the Jacobi constant of the periodic orbit, and $\breve{{\mathbf{{v}}}}$ is the curve before the "
          rf"correction. {_size(r)} ({OL}, Eqs. 2.1c and 2.1d, with the distance along the family instead of the size.)")
    T.head("Where the phase conditions come from")
    _distance(T)
    T.par(r"With the mean over the $N$ points in place of the integral this is the third condition. For a smooth periodic function this mean converges faster than any power of $1/N$.")
    T.par(rf"The fourth condition does the same for the shift along the flight, whose direction is $\mathbf{{f}}$. By {T.ref('pde')} $\mathbf{{f}}$ is a sum of the two derivatives, so on a torus the third and the fourth condition together are "
          r"the same as the two conditions with $\partial\breve{\mathbf{u}}/\partial\theta_0$ and $\partial\breve{\mathbf{u}}/\partial\theta_1$.")


def _newton(T, r):
    c, m, N, M, grow = r["circle"], r["orbit"].model, r["circle"].N, r["circles"].shape[0], r["growth"]
    T.head("Newton's method", False)
    T.par(rf"Change the states by $\delta\mathbf{{v}}_j$, the time by $\delta T$ and the angle by $\delta\rho$. To first order {T.ref('gap')} changes by")
    T.tag("newton", r"\delta\mathbf{F}_j=\Phi_j\,\delta\mathbf{v}_j-\sum_mQ_{jm}\,\delta\mathbf{v}_m+\mathbf{f}\left(\varphi_T(\mathbf{v}_j)\right)\delta T-\frac{d\mathbf{v}}{d\theta}(\theta_j+\rho)\,\delta\rho")
    T.par(r"$\Phi_j=\partial\varphi_T/\partial\mathbf{x}$ is the state transition matrix from $\mathbf{v}_j$. It is integrated together with the trajectory. Each step solves $\delta\mathbf{F}_j=-\mathbf{F}_j$ together with the four conditions. "
          rf"These are $6N+4={6 * N + 4}$ equations for {6 * N + 2} unknowns, but two follow from the others, so they are solved by least squares and all of them are met in the end.")
    T.head("Several short flights instead of a long one")
    T.par((f"An error grows about {2 * grow:,.0f} times in one revolution. " if grow > 5 else "")
          + rf"The revolution is cut into $M={M}$ pieces, with a curve $\mathbf{{v}}^{{(q)}}$ at the start of each. {T.ref('curve')} becomes")
    T.tags("pieces", [r"\varphi_{T/M}\left(\mathbf{v}^{(q)}(\theta)\right)&=\mathbf{v}^{(q+1)}(\theta)\,,\qquad q=0,\ldots,M-2", r"\varphi_{T/M}\left(\mathbf{v}^{(M-1)}(\theta)\right)&=\mathbf{v}^{(0)}(\theta+\rho)"])
    T.par(rf"({GM}, Eq. 14.) The changes of the curves $1$ to $M-1$ follow from the one of the first curve, so the size of the system stays the same. See also the page Differential correction.")
    if r["method"] == "gmos":
        T.par("The start is the ellipse of the linear motion, enlarged in steps. The largest gap of a component in the last of them, in units of the model:")
    else:
        T.par("The start is the curve of the reference. The first gap is small because the reference is itself a torus; it only has another frequency. The largest gap of a component from step to step, in units of the model:")
    T.eq(r"\;\rightarrow\;".join(power(max(h, 1e-16)) for h in r["history"]))


# ------------------------------------------------- the method of Henry and Scheeres
def _phased(T, r):
    i, po, m, c = r["info"], r["orbit"], r["orbit"].model, r["circle"]
    ref, th = i["reference"], np.degrees(i["theta"])
    v0, v1 = ref.frequencies()
    T.head("Which torus: its frequency, energy and phase", False)
    T.par(rf"This is the form of GMOS by Henry and Scheeres {HS}. GMOS finds a torus of a given size, and its first point is where the start happened to be. A search for connections between tori needs more: the state "
          rf"$\mathbf{{u}}(\theta_0^*,\theta_1^*)$ at two chosen angles, on the torus with a chosen frequency, as a smooth function of all three. At one Jacobi constant the tori form a family with one parameter, and $\omega_1$ is used as this parameter "
          rf"({HS}, Sect. 2.2.3).")
    T.par("The two conditions that choose the torus are")
    T.tags("given", [r"\frac{1}{N}\sum_jC(\mathbf{v}_j)-C_0&=0", r"\frac{\rho}{T}-\omega_1^*&=0"])
    T.par(rf"with $C_0={number(po.jacobi, 6)}$ and $\omega_1^*={number(c.rho / c.T, 8)}$. ({HS}, Eq. 18, which uses the energy $H=-C/2$.)")
    T.head("Moving a curve along its own torus")
    T.par(r"A torus found before, the reference $\breve{\mathbf{u}}$, defines where the angles are zero. Its curve must first be brought to the angles asked for. "
          rf"Let $\breve{{\mathbf{{v}}}}$ be its curve at $\breve\theta_0$ and $\Delta\theta_0=\theta_0^*-\breve\theta_0$. Flying for the time $\Delta\theta_0/\breve\omega_0$ adds $\Delta\theta_0$ to the first angle, and by {T.ref('flow')} it "
          r"adds $\breve\omega_1\Delta\theta_0/\breve\omega_0$ to the second. The rest of $\Delta\theta_1$ is a turn of the curve:")
    T.tag("shift", r"\left(\mathcal{Q}\,\breve{\mathbf{v}}\right)(\theta)=\varphi_{\Delta\theta_0/\breve\omega_0}\left(\breve{\mathbf{v}}\left(\theta+\Delta\theta_1-\frac{\breve\omega_1}{\breve\omega_0}\Delta\theta_0\right)\right)")
    T.par(rf"This is an exact map of the torus to itself ({HS}, Eq. 22). Halo keeps {r['circles'].shape[0]} curves of the reference and flies from the last one before the angle asked for, so that errors cannot grow much. Here "
          rf"$\theta_0^*={number(th[0], 1)}^\circ$ and $\theta_1^*={number(th[1], 1)}^\circ$. From now on $\breve{{\mathbf{{v}}}}$ is the curve after this map.")
    T.head("The phase conditions")
    _distance(T)
    T.par(r"For $\beta_0$ the same step leaves a rest, because the integral runs over $\theta$ and not over $\theta_0$:")
    T.tag("rest", r"\frac{1}{2}\frac{\partial d}{\partial\beta_0}(0)=\frac{1}{2\pi}\int_0^{2\pi}(\mathbf{v}-\breve{\mathbf{v}})\cdot\frac{\partial\breve{\mathbf{u}}}{\partial\theta_0}\,d\theta+\frac{1}{4\pi}\frac{\partial}{\partial\theta_0}\int_0^{2\pi}\left|\mathbf{v}-\breve{\mathbf{v}}\right|^2d\theta")
    T.par("The last term is quadratic in the distance between the two tori. It is left out, which changes the zero of the angle a little but not the torus. So the two conditions are")
    T.tag("phases", r"\frac{1}{N}\sum_j(\mathbf{v}_j-\breve{\mathbf{v}}_j)\cdot\frac{\partial\breve{\mathbf{u}}_j}{\partial\theta_q}=0\,,\qquad q=0,1")
    T.par(rf"({HS}, Eqs. 19 to 23.) The derivative around the curve is $ik\,\mathbf{{c}}_k$ in the Fourier series. The one along the torus follows from {T.ref('pde')}, without a finite difference ({HS}, Eq. 25):")
    T.tag("along", r"\frac{\partial\breve{\mathbf{u}}}{\partial\theta_0}=\frac{1}{\breve\omega_0}\left(\mathbf{f}(\breve{\mathbf{v}})-\breve\omega_1\frac{d\breve{\mathbf{v}}}{d\theta}\right)")
    d = c.U - i["reference_at"]
    T.par(rf"The result is a curve whose first point $\mathbf{{v}}_0$ is the state $\mathbf{{u}}(\theta_0^*,\theta_1^*)$ of the new torus. The angles of all tori of the family are linked to those of one reference. "
          rf"Here it has $\breve\omega_1={number(v1, 8)}$ and {100 * ref.amplitude / r['base'].amplitude:.0f} % of the size, and the root of the mean squared distance between the two curves is {np.sqrt(np.mean(np.sum(d[:, :3] ** 2, 1))) * m.lstar:,.0f} km.")
    T.par(r"The link is made on the curve at $\theta_0^*$. If it is made at another $\theta_0^*$, the same state can get slightly different angles. The difference is proportional to $\omega_1^*-\breve\omega_1$, and it is zero on the reference itself.")


def _frequency(T, r):
    i, m, c = r["info"], r["orbit"].model, r["circle"]
    dU, dT, drho = i["rates"]
    T.head("The derivative with respect to the frequency", False)
    T.par(rf"Collect the unknowns in $\mathbf{{y}}=(\mathbf{{v}}_0,\ldots,\mathbf{{v}}_{{N-1}},T,\rho)$ and all equations in $\mathbf{{g}}(\mathbf{{y}},\omega_1^*)=0$. The solution $\mathbf{{y}}$ is a function of $\omega_1^*$. Differentiate the equations with respect to it:")
    T.tag("implicit", r"\frac{\partial\mathbf{g}}{\partial\mathbf{y}}\,\frac{d\mathbf{y}}{d\omega_1^*}=-\frac{\partial\mathbf{g}}{\partial\omega_1^*}")
    T.par(rf"$\omega_1^*$ appears in one equation only, the second of {T.ref('given')}. So the right side is 1 in this row and 0 in all others. The rows with 0 say that $d\mathbf{{y}}/d\omega_1^*$ lies in the kernel of the matrix without the frequency "
          rf"condition. This kernel is a line, and the row with 1 fixes the length. ({HS}, Eqs. 38 to 43, in this order: first the kernel, then the length.) The matrix is the one of Newton's method, so the derivative costs one more solution of the linear system. Here")
    T.lines([rf"\frac{{dT}}{{d\omega_1}}&={number(dT, 5)}\,,\qquad\frac{{d\rho}}{{d\omega_1}}={number(drho, 5)}"])
    T.par(rf"in the units of the problem, and the first point moves by {np.linalg.norm(dU[0, :3]) * 0.01 * abs(c.rho / c.T) * m.lstar:,.0f} km when $\omega_1$ changes by 1 %.")
    T.head("The frequency that belongs to a size")
    T.par("The size in the field above is given in km. The frequency that belongs to it is found with this derivative. The mean squared size is "
          r"$s^2=\frac{1}{N}\sum_j|\mathbf{r}_j-\bar{\mathbf{r}}|^2$. " + _size(r) + r" The deviations from the mean add up to zero, so the change of $\bar{\mathbf{r}}$ drops out:")
    T.tag("slope", r"\frac{d(s^2)}{d\omega_1}=\frac{2}{N}\sum_j(\mathbf{r}_j-\bar{\mathbf{r}})\cdot\frac{d\mathbf{r}_j}{d\omega_1}")
    T.par("Newton's method for this one unknown, from the reference to the torus shown:")
    T.lines([rf"\omega_1&={number(q['w1'], 8)}\,,\qquad s={number(np.sqrt(q['size2']) * m.lstar, 2)}\ \mathrm{{km}}" for q in _some(i["tried"])])
    T.par(r"It fails where the frequency does not change along the family, $d\omega_1/d(s^2)=0$. There $\omega_1$ does not tell the tori apart, and the size must be used, as in GMOS.")


def _some(rows, most=8):
    return rows if len(rows) <= most else rows[:most // 2] + rows[-most // 2:]


# ------------------------------------------------- the whole torus
def _surface(T, r):
    m, G = r["orbit"].model, r["grid"]
    n0, n1 = G.shape[:2]
    n = G.size
    T.head("The method: the invariance equation on the whole torus", False)
    T.par(rf"Here {T.ref('pde')} is solved as it stands, for the surface and the two frequencies. No trajectory is flown. In GMOS the flight does the derivative along $\theta_0$. ({SOV}, Eq. 6; {BOS}, Eqs. 2 and 6.)")
    T.head("A surface in the computer")
    T.par(rf"The surface is kept at $N_0\times N_1={n0}\times{n1}$ points $\mathbf{{u}}_{{ij}}=\mathbf{{u}}(2\pi i/N_0,\,2\pi j/N_1)$. In each direction the values are a Fourier series. Its derivative multiplies each coefficient by $ik$, "
          "which is a product of the values with a matrix:")
    T.tags("matrices", [r"\left(\frac{\partial\mathbf{u}}{\partial\theta_0}\right)_{ij}&=\sum_mD^{(0)}_{im}\,\mathbf{u}_{mj}\,,\qquad\left(\frac{\partial\mathbf{u}}{\partial\theta_1}\right)_{ij}=\sum_mD^{(1)}_{jm}\,\mathbf{u}_{im}",
                        r"D_{jm}&=-\frac{1}{N}\sum_kk\,\sin\left(k(\theta_j-\theta_m)\right)"])
    T.par(rf"This gives $6N_0N_1={_group(n)}$ equations for the {n:,} numbers of the states and the two frequencies. ({BOS}, method PDE(DFT); {SOV} uses finite differences, Sect. 4.1.)")
    T.head("Which torus")
    T.par("Four numbers are free, as in GMOS: the two parameters of the family and the zero of each angle. The size and the Jacobi constant choose the torus, on the curve $i=0$:")
    T.tags("four", [r"\frac{1}{N_1}\sum_j\left|\mathbf{r}_{0j}-\bar{\mathbf{r}}_0\right|^2&=s^2", r"\frac{1}{N_1}\sum_j C(\mathbf{u}_{0j})&=C_0"])
    T.par(r"For the angles, let $\breve{\mathbf{u}}$ be the surface before the correction. The new one is shifted until the mean squared distance is smallest, now over both angles:")
    T.tag("distance", r"d(\beta)=\frac{1}{4\pi^2}\int\!\!\int\left|\mathbf{u}(\theta_0+\beta_0,\theta_1+\beta_1)-\breve{\mathbf{u}}(\theta_0,\theta_1)\right|^2d\theta_0\,d\theta_1")
    T.par(r"The derivative at $\beta=0$ is twice the mean of $(\mathbf{u}-\breve{\mathbf{u}})\cdot\partial\mathbf{u}/\partial\theta_q$. Here $\mathbf{u}$ can be replaced by $\breve{\mathbf{u}}$ in the derivative: the difference is the mean of "
          r"$\frac{1}{2}\frac{\partial}{\partial\theta_q}|\mathbf{u}-\breve{\mathbf{u}}|^2$, which is zero over a full turn. So")
    T.tag("phases", r"\sum_{ij}(\mathbf{u}_{ij}-\breve{\mathbf{u}}_{ij})\cdot\frac{\partial\breve{\mathbf{u}}_{ij}}{\partial\theta_q}=0\,,\qquad q=0,1")
    T.par(rf"({SOV}, Eq. 7; {BOS}, Eq. 8.)")
    T.head("Newton's method")
    T.par(rf"A change $\delta\mathbf{{u}}$ of the surface and $\delta\omega_0$, $\delta\omega_1$ of the frequencies changes the difference of the two sides of {T.ref('pde')} by")
    T.tag("newton", r"\omega_0\frac{\partial\,\delta\mathbf{u}}{\partial\theta_0}+\omega_1\frac{\partial\,\delta\mathbf{u}}{\partial\theta_1}-\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{u}+\frac{\partial\mathbf{u}}{\partial\theta_0}\,\delta\omega_0+\frac{\partial\mathbf{u}}{\partial\theta_1}\,\delta\omega_1")
    T.par(rf"With the four conditions there are {n + 4:,} equations for {n + 2:,} unknowns. Two of them follow from the others, because the motion is Hamiltonian. Two more unknowns $\kappa_0,\kappa_1$ make the system square: the terms "
          r"$\kappa_q\,S\,\partial\mathbf{u}/\partial\theta_q$ are added, where $S$ is the matrix of the symplectic form. On a torus these vectors are the gradients of its two actions, and they are perpendicular to everything that the first three terms can give. So "
          rf"$\kappa_0=\kappa_1=0$ at the solution. ({OL}, Sect. 2.2.2.)")
    T.par("The start is the linear motion, enlarged in steps. The largest difference in the last of them, in the units of the problem:")
    T.eq(r"\;\rightarrow\;".join(power(max(h, 1e-16)) for h in r["history"]))
    T.par("An unstable orbit does no harm here, because no error can grow along a flight. The price is a much larger system of equations. Orbits with a close pass need so many points that GMOS is the better choice.")


# ------------------------------------------------- the result
def _result(T, r):
    c, m, po = r["circle"], r["orbit"].model, r["orbit"]
    day, (w0, w1) = m.tstar / K.DAY, c.frequencies()
    T.head("The result", False)
    T.lines([rf"\omega_0&={number(w0, 6)}\,,\qquad T={number(c.T, 6)}={number(c.T * day, 4)}\ \mathrm{{days}}",
             rf"\omega_1&={number(w1, 6)}\,,\qquad\rho={number(c.rho, 6)}\ \mathrm{{rad}}={number(np.degrees(c.rho), 3)}^\circ"])
    T.par(rf"The periodic orbit has the period ${number(po.period * day, 4)}$ days and $\alpha={number(np.degrees(r['alpha']), 3)}^\circ$. The two differences grow with the square of the size. A spacecraft goes once around the "
          rf"tube in $2\pi/|\rho|={number(2 * np.pi / abs(c.rho), 3)}$ revolutions.")
    if r["method"] == "phased":
        T.par("The state at the angles asked for, in the units of the problem:")
        T.eq(rf"\mathbf{{u}}(\theta_0^*,\theta_1^*)={numbers(c.U[0], 8)}")
    where = "surface" if r["method"] == "surface" else "curve"
    T.par(rf"Check: states between the points of the {where}, flown for $T$ piece by piece, arrive where the {where} says, with differences of at most ${power(max(r['between'], 1e-16))}$ in each component, in units of the model.")


def _away(T, r):
    if not r["away"]:
        return
    (ls, _), (lu, _) = r["away"]
    c, m = r["circle"], r["orbit"].model
    T.head("Directions that leave the torus", False)
    T.par(r"An unstable periodic orbit has a direction in which deviations grow and one in which they shrink. Its tori keep them: at every point of the curve there is a direction $\delta\mathbf{v}(\theta)$ that the flight takes to the direction "
          r"at the next point, longer or shorter by one common factor:")
    T.tag("bundle", r"\Phi(\theta)\,\delta\mathbf{v}(\theta)=\lambda\,\delta\mathbf{v}(\theta+\rho)")
    if r["method"] == "surface":
        T.par(r"Here $\mathbf{v}(\theta)=\mathbf{u}(0,\theta)$ is one curve of the torus. The flight for $T=2\pi/\omega_0$ maps it to itself and turns it by $\rho=\omega_1T$.")
    T.par(rf"$\Phi(\theta)=\partial\varphi_T/\partial\mathbf{{x}}$ at $\mathbf{{v}}(\theta)$. Such a field of directions is an invariant bundle. In $N$ points, with the turn as a matrix, this is an eigenvalue problem for a matrix of size $6N$. "
          f"({JO}; {HS}, Eqs. 10 and 27.)")
    T.par(r"<b>Its eigenvalues lie on circles.</b> If $\delta\mathbf{v}(\theta)$ belongs to $\lambda$, then $e^{ik\theta}\delta\mathbf{v}(\theta)$ belongs to $\lambda e^{-ik\rho}$, for every whole number $k$: put it into the equation. "
          "All of them have the same modulus and describe the same direction. The real one is the direction itself.")
    T.par(r"<b>The two factors are inverse.</b> The flight keeps the symplectic form: $\Phi^{\top}S\,\Phi=S$. So $g(\theta)=\delta\mathbf{v}_s\cdot S\,\delta\mathbf{v}_u$ fulfils $\lambda_s\lambda_u\,g(\theta+\rho)=g(\theta)$. "
          r"The largest value of $|g|$ is the same on both sides, so $|\lambda_s\lambda_u|=1$. Here:")
    T.lines([rf"\lambda_u&={number(lu, 4)}\,,\qquad\lambda_s={power(ls, 5)}", rf"\lambda_s\lambda_u-1&={power(ls * lu - 1)}"])
    T.par(rf"A deviation in the unstable direction doubles in ${number(np.log(2) / np.log(abs(lu)) * c.T * m.tstar / K.DAY, 2)}$ days. The states $\mathbf{{v}}(\theta)\pm\varepsilon\,\delta\mathbf{{v}}(\theta)$, with a small $\varepsilon$, start the stable and "
          rf"the unstable manifold of the torus, also called its whiskers ({HS}, Eq. 9). In the library: halo.tori.torus_manifold.")


def _compared(T, r):
    """The methods side by side, when more than one was used on this torus."""
    T.head("The methods compared", False)
    if not r["others"]:
        T.par("Choose another method and press Find the torus again: the results are then compared here.")
        return
    a, m = r["base"], r["orbit"].model
    for q in r["others"]:
        b = q["base"]
        T.par(f"Difference from the result of {NAMES[q['method']]}, for the same torus:")
        T.lines([rf"\Delta T&={power(max(abs(a.T - b.T) * m.tstar, 1e-12))}\ \mathrm{{s}}\,,\qquad\Delta\rho={power(max(abs(a.rho - b.rho), 1e-16))}\ \mathrm{{rad}}"])
    used = {r["method"], *(q["method"] for q in r["others"])}
    if "surface" in used:
        T.par("The method of the whole torus shares only the linear motion with the two others, so its agreement checks both sides.")
    if {"gmos", "phased"} <= used:
        T.par("GMOS and its form with frequency and phase use the same integration, but other conditions: one is given the size, the other the frequency.")
    for z in (r, *r["others"]):
        T.par(f"{NAMES[z['method']][:1].upper() + NAMES[z['method']][1:]}: {z['unknowns']:,} unknowns, {z['seconds']:.2f} s.")

