"""Quasi-periodic invariant tori (2-D) of the CR3BP by the GMOS method
(Gomez and Mondelo 2001; Olikara and Scheeres 2012), and by solving the
invariance equation on the whole torus (solve_surface; Schilder, Osinga and
Vogt 2005; Baresi, Olikara and Scheeres 2018), and by the phased form of GMOS,
which finds the torus of a given frequency and energy from a given point on it
(solve_phased; Henry and Scheeres 2024).

A torus is represented by an invariant circle u(theta) of the stroboscopic
map with time T, sampled at N (odd) points:

    phi_T(u(theta)) = u(theta + rho)

with rotation number rho. The rotation is applied in Fourier space through
the real matrix Q(rho). Unknowns X = [U (N x 6), T, rho]; equations are the
invariance (6N), two phase conditions against a reference circle (angle and
time shifts), the Jacobi constant and optionally a fixed T. The system is
consistent but redundant (energy), so it is solved by Gauss-Newton
(least-squares steps).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cr3bp import PeriodicOrbit, _jacobi_grad
from .models import CR3BP
from .propagate import propagate, propagate_batch
from .solvers import newton


def fourier_ops(N: int, rho: float):
    """Rotation Q(rho), dQ/drho and the angular derivative D on N samples."""
    th = 2 * np.pi * np.arange(N) / N
    k = np.arange(-(N - 1) // 2, (N - 1) // 2 + 1)
    d = th[:, None] - th[None, :]
    arg = k[None, None, :] * (d[:, :, None] + rho)
    Q = np.cos(arg).sum(-1) / N
    dQ = -(k * np.sin(arg)).sum(-1) / N
    D = -(k * np.sin(k[None, None, :] * d[:, :, None])).sum(-1) / N
    return Q, dQ, D


@dataclass
class InvariantCircle:
    model: CR3BP
    U: np.ndarray       # (N, 6)
    T: float            # stroboscopic time
    rho: float          # rotation number [rad]
    residual: float = np.nan

    @property
    def N(self):
        return self.U.shape[0]

    @property
    def jacobi(self):
        return float(np.mean(self.model.jacobi(self.U)))

    @property
    def amplitude(self):
        """Largest position distance of the circle from its mean [LU]."""
        return float(np.linalg.norm(self.U[:, :3] - self.U[:, :3].mean(0), axis=1).max())

    def frequencies(self):
        """(omega_0, omega_1) = (2 pi / T, rho / T)."""
        return 2 * np.pi / self.T, self.rho / self.T

    def evaluate(self, theta):
        """Trigonometric interpolation of the circle at angles theta."""
        N = self.N
        k = np.arange(-(N - 1) // 2, (N - 1) // 2 + 1)
        th = 2 * np.pi * np.arange(N) / N
        c = np.exp(-1j * np.outer(k, th)) @ self.U / N
        return np.real(np.exp(1j * np.outer(np.atleast_1d(theta), k)) @ c)

    def invariance_error(self, n_test=64):
        """Max distance between phi_T(u(theta)) and u(theta + rho) off the grid."""
        th = np.linspace(0, 2 * np.pi, n_test, endpoint=False) + np.pi / n_test
        b = propagate_batch(self.model, self.evaluate(th), 0.0, self.T)
        return float(np.abs(b.xf - self.evaluate(th + self.rho)).max())

    def surface(self, n_theta=40, n_t=60):
        """Torus points (n_theta, n_t, 6) for plotting."""
        th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        X0 = self.evaluate(th)
        tt = np.linspace(0, self.T, n_t)
        out = np.zeros((n_theta, n_t, 6))
        for i, x in enumerate(X0):
            out[i] = propagate(self.model, x, 0.0, self.T, t_eval=tt).x
        return out


def _residual(model, X, N, Uref, dUref, fref, C_star, T_fix, amp2=None, both=False):
    U = X[: 6 * N].reshape(N, 6)
    T, rho = X[6 * N], X[6 * N + 1]
    Q, dQ, _ = fourier_ops(N, rho)
    b = propagate_batch(model, U, 0.0, T, stm=True)
    PU = b.xf                                       # phi_T(U)
    F_inv = (PU - Q @ U).ravel()
    n = 6 * N
    rows = n + 3 + (1 if T_fix is not None else 0) + (1 if both else 0)
    J = np.zeros((rows, n + 2))
    for j in range(N):
        J[6 * j: 6 * j + 6, 6 * j: 6 * j + 6] += b.stm[j]
    J[:n, :n] -= np.kron(Q, np.eye(6))
    J[:n, n] = np.concatenate([model.f(0.0, PU[j]) for j in range(N)])
    J[:n, n + 1] = -(dQ @ U).ravel()
    dU = (U - Uref).ravel()
    p1 = dU @ dUref.ravel() / N
    p2 = dU @ fref.ravel() / N
    J[n, :n] = dUref.ravel() / N
    J[n + 1, :n] = fref.ravel() / N
    extra = []
    if amp2 is None or both:
        Cs = model.jacobi(U)
        pc = Cs.mean() - C_star
        J[n + 2, :n] = np.concatenate([_jacobi_grad(model, U[j]) for j in range(N)]) / N
    if amp2 is not None:
        # amplitude condition: mean squared position distance from the circle's centre
        dr = U[:, :3] - U[:, :3].mean(0)
        pa = float(np.mean(np.sum(dr * dr, axis=1))) - amp2
        g = np.zeros((N, 6))
        g[:, :3] = 2.0 * dr / N
        if both:
            J[rows - 1, :n] = g.ravel()
            extra = [pa]
        else:
            pc = pa
            J[n + 2, :n] = g.ravel()
    F = [F_inv, [p1, p2, pc]]
    if T_fix is not None:
        F.append([T - T_fix])
        J[n + 3, n] = 1.0
    F.append(extra)
    return np.concatenate(F), J


def solve_circle(model: CR3BP, U0, T0, rho0, *, C=None, fix_T=True, Uref=None, tol=1e-10, maxiter=30,
                 verbose=False, condition="jacobi") -> InvariantCircle:
    """Correct an invariant-circle guess at Jacobi constant C (default: mean
    of U0), or with condition='amplitude' at the guess's mean squared
    position distance from its centre (C then follows from the solution), or
    with 'jacobi+amplitude' at both (use with fix_T=False: a torus of given
    energy and size, T follows)."""
    U0 = np.asarray(U0, float)
    N = U0.shape[0]
    if N % 2 == 0:
        raise ValueError("N must be odd")
    Uref = U0 if Uref is None else Uref
    _, _, D = fourier_ops(N, 0.0)
    dUref = D @ Uref
    fref = np.array([model.f(0.0, u) for u in Uref])
    C_star = float(np.mean(model.jacobi(U0))) if C is None else C
    X0 = np.concatenate([U0.ravel(), [T0, rho0]])
    if condition in ("amplitude", "jacobi+amplitude"):
        d0 = U0[:, :3] - U0[:, :3].mean(0)
        amp2 = float(np.mean(np.sum(d0 * d0, axis=1)))
    elif condition == "jacobi":
        amp2 = None
    else:
        raise ValueError(condition)
    both = condition == "jacobi+amplitude"
    r = newton(lambda X: _residual(model, X, N, Uref, dUref, fref, C_star, T0 if fix_T else None, amp2, both),
               X0, tol=tol, maxiter=maxiter, verbose=verbose)
    if not r.converged:
        raise RuntimeError(f"invariant circle did not converge (|F| = {r.residuals[-1]:.2e})")
    return InvariantCircle(model, r.x[: 6 * N].reshape(N, 6), r.x[6 * N], r.x[6 * N + 1], r.residuals[-1])


def center_mode(po: PeriodicOrbit, mode: str = "max"):
    """Rotation angle alpha and complex eigenvector of a centre (unit-modulus,
    non-trivial) eigenvalue pair of the monodromy. mode 'max': the pair with
    the largest imaginary part; 'vertical' / 'planar': the pair whose
    eigenvector lies mostly out of / in the xy plane (planar orbits such as
    DROs and Lyapunov orbits have one of each)."""
    lam, V = po.eig()
    cand = [i for i in range(6) if abs(abs(lam[i]) - 1) < 1e-6 and abs(lam[i].imag) > 1e-3 and lam[i].imag > 0]
    if mode in ("vertical", "planar"):
        vert = [i for i in cand if np.linalg.norm(V[[2, 5], i]) > 0.5 * np.linalg.norm(V[:, i])]
        cand = vert if mode == "vertical" else [i for i in cand if i not in vert]
    elif mode != "max":
        raise ValueError(mode)
    if not cand:
        raise ValueError("no centre eigenvalue pair: the orbit has no nearby quasi-periodic tori of this kind")
    i = max(cand, key=lambda j: abs(lam[j].imag))
    return float(np.angle(lam[i])), V[:, i]


def circle_guess(po: PeriodicOrbit, amplitude: float, N: int = 25, mode: str = "max"):
    """Linearised invariant circle u(theta) = x0 + K Re(w e^{i theta}) with K
    such that the position amplitude is `amplitude` (LU)."""
    alpha, w = center_mode(po, mode)
    w = w / np.linalg.norm(w[:3])
    th = 2 * np.pi * np.arange(N) / N
    U = po.x0 + amplitude * np.real(np.outer(np.exp(1j * th), w))
    return U, po.period, alpha


def torus_family(po: PeriodicOrbit, amplitudes, N: int = 25, fix_T=True, verbose=False, mode: str = "max",
                 condition: str = "jacobi", max_halvings: int = 0, C: float | None = None):
    """Natural-parameter family of tori around po at fixed stroboscopic time
    T = period: for each amplitude (largest position distance from the centre,
    LU), the guess is scaled from the previous member's shape and corrected.

    condition 'jacobi' fixes the guess's mean Jacobi constant. With fix_T=True
    that pins both T and C; the guess matches the torus family's C(A) only to
    first order, so for some orbits (DROs) no torus has both and Newton
    stalls. condition 'amplitude' fixes the guess's mean squared distance
    from the centre instead, which with fixed T is the well-posed choice (C
    follows). fix_T=False frees T; with the Jacobi condition the circle can
    then collapse onto a periodic orbit of the same C (a trivial solution),
    which is rejected (amplitude < 0.1 A). max_halvings > 0 inserts
    intermediate amplitudes after a failed step (up to that many times in
    total); the members returned then include them. C: Jacobi constant for
    the Jacobi condition (default: the guess's mean), e.g. with
    condition='jacobi+amplitude' and fix_T=False for tori of one energy."""
    out = []
    prev = None
    amps = list(amplitudes)
    i = halvings = 0
    while i < len(amps):
        A = amps[i]
        if prev is None:
            U, T, rho = circle_guess(po, A, N, mode)
        else:
            dev = prev.U - prev.U.mean(0)
            scale = A / max(np.linalg.norm(dev[:, :3], axis=1).max(), 1e-12)
            U = prev.U.mean(0) + dev * scale
            T, rho = prev.T, prev.rho
        try:
            circ = solve_circle(po.model, U, T, rho, fix_T=fix_T, verbose=verbose, condition=condition, C=C)
            if circ.amplitude < 0.1 * A:
                raise RuntimeError(f"invariant circle collapsed onto a periodic orbit (amplitude "
                                   f"{circ.amplitude:.1e} for {A:.1e} requested): trivial solution")
        except RuntimeError:
            if prev is None or halvings >= max_halvings:
                raise
            amps.insert(i, 0.5 * (prev.amplitude + A))
            halvings += 1
            continue
        out.append(circ)
        prev = circ
        i += 1
    return out


# ------------------------------------------------- a torus in several short pieces
def linear_circles(po: PeriodicOrbit, amplitude: float, N: int = 25, segments: int = 8, mode: str = "max"):
    """(circles (segments, N, 6), rotation angle) from the linear motion about the orbit: at the time t_j they are
    x(t_j) + K Re(Phi(t_j) w exp(i theta)), with K such that the first is `amplitude` (LU) from its centre."""
    alpha, w = center_mode(po, mode)
    e = np.exp(1j * 2 * np.pi * np.arange(N) / N)
    dev = np.real(np.outer(e, w))
    k = amplitude / np.linalg.norm(dev[:, :3], axis=1).max()
    U, x, v, h = np.empty((segments, N, 6)), po.x0.copy(), w.copy(), po.period / segments
    for j in range(segments):
        U[j] = x + k * np.real(np.outer(e, v))
        s = propagate(po.model, x, 0.0, h, stm=True)
        x, v = s.xf, s.stm @ v
    return U, alpha


def _pieces(model, U, T, rho, amp2, C):
    """Defects of the circles U (M, N, 6) propagated for T/M, and the linear system for the first circle, T and rho: the changes of
    the others follow from it. With M pieces the integration time, and with it the growth of an error, is reduced in each piece."""
    M, N, _ = U.shape
    b = propagate_batch(model, U.reshape(-1, 6), 0.0, T / M, stm=True)
    end, phi = b.xf.reshape(M, N, 6), b.stm.reshape(M, N, 6, 6)
    Q, dQ, _ = fourier_ops(N, rho)
    gap = end - np.concatenate([U[1:], [Q @ U[0]]])
    rate = np.array([[model.f(0.0, x) for x in row] for row in end]) / M
    A, bT, c = np.tile(np.eye(6), (N, 1, 1)), np.zeros((N, 6)), np.zeros((N, 6))
    for j in range(M):
        A = phi[j] @ A
        bT = np.einsum("nij,nj->ni", phi[j], bT) + rate[j]
        c = np.einsum("nij,nj->ni", phi[j], c) + gap[j]
    J = np.zeros((6 * N, 6 * N + 2))
    for i in range(N):
        J[6 * i: 6 * i + 6, 6 * i: 6 * i + 6] = A[i]
    J[:, :-2] -= np.kron(Q, np.eye(6))
    J[:, -2], J[:, -1] = bT.ravel(), -(dQ @ U[0]).ravel()
    dr = U[0][:, :3] - U[0][:, :3].mean(0)
    size, energy = np.zeros(6 * N + 2), np.zeros(6 * N + 2)
    size[:-2] = np.c_[2 * dr / N, np.zeros((N, 3))].ravel()
    energy[:-2] = np.concatenate([_jacobi_grad(model, x) for x in U[0]]) / N
    extra = [np.mean(np.sum(dr * dr, 1)) - amp2, model.jacobi(U[0]).mean() - C]
    return gap, phi, rate, J, c.ravel(), np.vstack([size, energy]), np.array(extra)


def solve_pieces(model, U, T, rho, *, amp2, C, tol=1e-10, maxiter=25):
    """Newton's method for circles given at `segments` times of one period, at a given mean squared size and Jacobi constant.
    Returns (InvariantCircle, circles, history of the largest gap)."""
    U = np.array(U, float)
    M, N, _ = U.shape
    _, _, D = fourier_ops(N, 0.0)
    ref, turn, along = U[0].copy(), D @ U[0], np.array([model.f(0.0, x) for x in U[0]])
    history = []
    for _ in range(maxiter + 1):
        gap, phi, rate, J, c, K, e = _pieces(model, U, T, rho, amp2, C)
        history.append(float(np.abs(gap).max()))
        if max(history[-1], np.abs(e).max()) < tol:
            return InvariantCircle(model, U[0], float(T), float(rho), history[-1]), U, history
        if len(history) > 4 and history[-1] > 0.5 * max(history[-4], 1e-2) or not np.isfinite(history[-1]):
            break
        phase = np.zeros((2, 6 * N + 2))                                      # no shift along the circle and along the flight
        phase[0, :-2], phase[1, :-2] = turn.ravel() / N, along.ravel() / N
        off = (U[0] - ref).ravel() @ np.c_[turn.ravel(), along.ravel()] / N
        rows, rhs = np.vstack([J, K, phase]), -np.concatenate([c, e, off])
        d = np.linalg.lstsq(rows, rhs, rcond=1e-13)[0]
        du = d[:-2].reshape(N, 6)
        a = min(1.0, 0.3 * np.sqrt(amp2) / max(np.abs(du[:, :3]).max(), 1e-300) + 0.1)
        for j in range(M):
            U[j] += a * du
            du = np.einsum("nij,nj->ni", phi[j], du) + rate[j] * d[-2] + gap[j]
        T, rho = T + a * d[-2], rho + a * d[-1]
    raise RuntimeError(f"no torus of this size was found (gap {history[-1]:.1e})")


# ------------------------------------------------- the whole torus at once, from a partial differential equation
def _spectral(N):
    """Derivative matrix of a Fourier series on N (odd) points of a turn."""
    return fourier_ops(N, 0.0)[2]


def _rates(mu, x):
    """Rates (n, 6) and their derivatives (n, 6, 6) at many states of the CR3BP."""
    r, v = x[:, :3], x[:, 3:]
    a = np.column_stack([r[:, 0] + 2 * v[:, 1], r[:, 1] - 2 * v[:, 0], np.zeros(len(x))])
    A = np.zeros((len(x), 6, 6))
    A[:, :3, 3:], A[:, 3, 4], A[:, 4, 3], A[:, 3, 0], A[:, 4, 1] = np.eye(3), 2.0, -2.0, 1.0, 1.0
    for m, c in ((1 - mu, -mu), (mu, 1 - mu)):
        d = r - [c, 0.0, 0.0]
        q = np.linalg.norm(d, axis=1)[:, None]
        a -= m * d / q**3
        A[:, 3:, :3] += 3 * m * d[:, :, None] * d[:, None, :] / q[:, :, None] ** 5 - m * np.eye(3) / q[:, :, None] ** 3
    return np.hstack([v, a]), A


_PAIR = np.zeros((6, 6))                       # the symplectic form of the CR3BP in positions and velocities
_PAIR[:3, 3:], _PAIR[3:, :3], _PAIR[0, 1], _PAIR[1, 0] = -np.eye(3), np.eye(3), 2.0, -2.0


@dataclass
class TorusSurface:
    """States u(theta0, theta1) on a grid (N0, N1, 6), with u_theta0 w0 + u_theta1 w1 = f(u)."""
    model: CR3BP
    U: np.ndarray
    w0: float
    w1: float
    residual: float = np.nan

    @property
    def T(self):
        return 2 * np.pi / self.w0

    @property
    def rho(self):
        return self.w1 * self.T

    def at(self, theta0):
        """The curves (len(theta0), N1, 6) at given values of the first angle."""
        n = self.U.shape[0]
        k = np.arange(-(n // 2), n // 2 + 1)
        c = np.exp(-1j * np.outer(k, 2 * np.pi * np.arange(n) / n)) @ self.U.reshape(n, -1) / n
        return np.real(np.exp(1j * np.outer(np.atleast_1d(theta0), k)) @ c).reshape(-1, *self.U.shape[1:])

    def circles(self, segments=8):
        """(InvariantCircle, curves at the times j T / segments), as solve_pieces gives them."""
        # along the flight the second angle advances too: the curves are taken back to the angles of the first one
        U = self.at(2 * np.pi * np.arange(segments) / segments)
        n = max(self.U.shape[1], 25)
        out = [InvariantCircle(self.model, u, self.T, self.rho).evaluate(2 * np.pi * np.arange(n) / n + self.rho * j / segments) for j, u in enumerate(U)]
        return InvariantCircle(self.model, out[0], self.T, self.rho, self.residual), np.array(out)


def solve_surface(model, U, w0, w1, *, amp2, C, tol=1e-10, maxiter=15):
    """Newton's method for w0 dU/dtheta0 + w1 dU/dtheta1 = f(U) on all points of the torus together, with Fourier derivatives
    (Schilder, Osinga and Vogt 2005; Baresi, Olikara and Scheeres 2018). Nothing is integrated. The mean squared size and the
    mean Jacobi constant of the curve at theta0 = 0 are given. Returns (TorusSurface, history of the largest residual)."""
    from scipy.linalg import lu_factor, lu_solve
    N0, N1, _ = U.shape
    n = 6 * N0 * N1
    U = np.array(U, float)
    D0, D1 = _spectral(N0), _spectral(N1)
    d0 = lambda V: np.tensordot(D0, V, 1)                                     # noqa: E731
    d1 = lambda V: np.einsum("ab,ibk->iak", D1, V)                            # noqa: E731
    ref, r0, r1 = U.copy(), d0(U), d1(U)
    history, e = [], np.arange(6)
    i, a = np.arange(N0), np.arange(N1)
    for _ in range(maxiter + 1):
        f, A = _rates(model.mu, U.reshape(-1, 6))
        u0, u1 = d0(U), d1(U)
        R = w0 * u0 + w1 * u1 - f.reshape(U.shape)
        dr = U[0][:, :3] - U[0][:, :3].mean(0)
        g = np.array([np.mean(np.sum(dr * dr, 1)) - amp2, model.jacobi(U[0]).mean() - C, np.sum((U - ref) * r0) / n, np.sum((U - ref) * r1) / n])
        history.append(float(np.abs(R).max()))
        if max(history[-1], np.abs(g).max()) < tol:
            return TorusSurface(model, U, float(w0), float(w1), history[-1]), history
        if len(history) > 4 and history[-1] > 0.5 * max(history[-4], 1e-2) or not np.isfinite(history[-1]):
            break
        # unknowns: all states, the two frequencies, and two factors that end at zero and make the system square
        J = np.zeros((n + 4, n + 4), order="F")
        B = np.zeros((N0, N1, 6, N0, N1, 6))
        for q in e:
            B[:, a, q, :, a, q] += w0 * D0[None]
            B[i, :, q, i, :, q] += w1 * D1[None]
        B = B.reshape(n, n)
        for q in range(N0 * N1):
            B[6 * q: 6 * q + 6, 6 * q: 6 * q + 6] -= A[q]
        J[:n, :n] = B
        J[:n, n], J[:n, n + 1] = u0.ravel(), u1.ravel()
        J[:n, n + 2], J[:n, n + 3] = (u0 @ _PAIR.T).ravel(), (u1 @ _PAIR.T).ravel()
        J[n, : 6 * N1] = np.c_[2 * dr / N1, np.zeros((N1, 3))].ravel()
        J[n + 1, : 6 * N1] = np.concatenate([_jacobi_grad(model, x) for x in U[0]]) / N1
        J[n + 2, :n], J[n + 3, :n] = r0.ravel() / n, r1.ravel() / n
        d = lu_solve(lu_factor(J, overwrite_a=True, check_finite=False), -np.concatenate([R.ravel(), g]), check_finite=False)
        du = d[:n].reshape(U.shape)
        step = min(1.0, 0.3 * np.sqrt(amp2) / max(np.abs(du[..., :3]).max(), 1e-300) + 0.1)
        U, w0, w1 = U + step * du, w0 + step * d[n], w1 + step * d[n + 1]
    raise RuntimeError(f"no torus of this size was found (residual {history[-1]:.1e})")


def points_along(po: PeriodicOrbit, tol=1e-9, most=161):
    """Points of the first angle that give the periodic orbit as a Fourier series to `tol`."""
    x = propagate(po.model, po.x0, 0.0, po.period, t_eval=np.linspace(0, po.period, 513)).x[:-1]
    c = np.abs(np.fft.rfft(x, axis=0)).max(1) / len(x)
    k = int(np.argmax(c < tol)) if (c < tol).any() else most
    return min(max(2 * k + 1, 21), most)


def surface_about(po: PeriodicOrbit, amplitude: float, *, N1: int = 11, mode: str = "max", steps: int = 4, tol: float = 1e-10, between: float = 1e-8,
                  partial: bool = False, most: int = 1200):
    """torus_about by solve_surface: the same torus, found without flying anything. `most` limits the points of the grid.
    Returns (TorusSurface, history of the last Newton iteration)."""
    alpha, w = center_mode(po, mode)
    N0 = points_along(po, between / 3)

    def linear(N0, N1):
        t = np.arange(N0) / N0
        x, v, out = po.x0.copy(), w.copy(), []
        for q in range(N0):
            out.append((x, v * np.exp(-1j * alpha * t[q])))
            s = propagate(po.model, x, 0.0, po.period / N0, stm=True)
            x, v = s.xf, s.stm @ v
        e = np.exp(1j * 2 * np.pi * np.arange(N1) / N1)
        return np.array([q[0] for q in out])[:, None], np.array([np.real(np.outer(e, q[1])) for q in out])
    if N0 * N1 > most:
        raise RuntimeError(f"the orbit needs {N0} points along it and {N1} across: too many for this method, GMOS finds the torus")
    first = np.real(np.outer(np.exp(1j * np.linspace(0, 2 * np.pi, 25, endpoint=False)), w))[:, :3]
    centre, shape = linear(N0, N1)
    shape = shape / np.linalg.norm(first, axis=1).max()
    rms = float(np.sqrt(np.mean(np.sum(shape[0][:, :3] ** 2, 1))))
    a, da, out, tries = 0.0, amplitude / steps, None, 0
    while a < amplitude * (1 - 1e-12):
        b = min(amplitude, a + da)
        if out is None:
            guess = centre + b * shape, 2 * np.pi / po.period, alpha / po.period
        else:
            mean = out[0].U.mean(1, keepdims=True)
            guess = mean + (out[0].U - mean) * b / a, out[0].w0, out[0].w1
        try:
            new = solve_surface(po.model, *guess, amp2=(b * rms) ** 2, C=po.jacobi, tol=tol)
        except (RuntimeError, np.linalg.LinAlgError):
            tries += 1
            if tries > 10 or da < 0.02 * amplitude:
                if out is None:
                    raise RuntimeError("no torus was found about this orbit; try a smaller size") from None
                if partial:
                    break
                raise RuntimeError(f"tori were found up to {a * po.model.lstar:,.0f} km, not further") from None
            da *= 0.5
            continue
        out, a = new, b
    while _off_grid(*reversed(out[0].circles(8))) > between:                   # more points in both directions, as long as there is room
        U = out[0].U
        n0, n1 = U.shape[0] + 10, U.shape[1] + 4
        if n0 * n1 > most:
            break
        fine = out[0].at(2 * np.pi * np.arange(n0) / n0)
        fine = np.array([InvariantCircle(po.model, u, 0, 0).evaluate(2 * np.pi * np.arange(n1) / n1) for u in fine])
        d = fine[0][:, :3] - fine[0][:, :3].mean(0)
        try:
            out = solve_surface(po.model, fine, out[0].w0, out[0].w1, amp2=float(np.mean(np.sum(d * d, 1))), C=po.jacobi, tol=tol)
        except (RuntimeError, np.linalg.LinAlgError):
            break
    return out


def _off_grid(U, circle):
    """Largest gap at angles between the points of the circles."""
    model, M, N, th = circle.model, U.shape[0], U.shape[1], np.linspace(0, 2 * np.pi, 2 * U.shape[1], endpoint=False) + np.pi / (2 * U.shape[1])
    on = [InvariantCircle(model, u, circle.T, circle.rho) for u in U]
    b = propagate_batch(model, np.vstack([c.evaluate(th) for c in on]), 0.0, circle.T / M)
    goal = np.vstack([c.evaluate(th) for c in on[1:]] + [on[0].evaluate(th + circle.rho)])
    return float(np.abs(b.xf - goal).max())


def torus_about(po: PeriodicOrbit, amplitude: float, *, N: int = 25, segments: int = 8, mode: str = "max", steps: int = 4, tol: float = 1e-10,
                between: float = 1e-8, partial: bool = False):
    """The torus about a periodic orbit with its Jacobi constant and with the size `amplitude` (LU, largest distance from
    the centre in the linear motion). It is reached in steps from the linear motion; a step that fails is halved. More points
    are taken on the circles while the gap between the points is above `between`, up to 65.
    Returns (InvariantCircle, circles at the times j T / segments, history of the last Newton iteration); with partial=True
    the largest torus found when the size asked for is not reached."""
    U0, alpha = linear_circles(po, 1.0, N, segments, mode)
    centre = np.array([U0[j].mean(0) for j in range(segments)])
    shape = U0 - centre[:, None]
    rms = float(np.sqrt(np.mean(np.sum(shape[0][:, :3] ** 2, 1))))
    a, da, out, tries = 0.0, amplitude / steps, None, 0
    while a < amplitude * (1 - 1e-12):
        b = min(amplitude, a + da)
        if out is None:
            guess = centre[:, None] + b * shape, po.period, alpha
        else:
            mean = out[1].mean(1, keepdims=True)
            guess = mean + (out[1] - mean) * b / a, out[0].T, out[0].rho
        try:
            new = solve_pieces(po.model, *guess, amp2=(b * rms) ** 2, C=po.jacobi, tol=tol)
        except (RuntimeError, np.linalg.LinAlgError):
            tries += 1
            if tries > 10 or da < 0.02 * amplitude:
                if out is None:
                    raise RuntimeError("no torus was found about this orbit; try a smaller size") from None
                if partial:
                    break
                raise RuntimeError(f"tori were found up to {a * po.model.lstar:,.0f} km, not further") from None
            da *= 0.5
            continue
        out, a = new, b
    while out[0].N < 65 and _off_grid(out[1], out[0]) > between:
        n = out[0].N + 20
        fine = np.array([InvariantCircle(po.model, u, 0, 0).evaluate(2 * np.pi * np.arange(n) / n) for u in out[1]])
        d = fine[0][:, :3] - fine[0][:, :3].mean(0)
        try:
            out = solve_pieces(po.model, fine, out[0].T, out[0].rho, amp2=float(np.mean(np.sum(d * d, 1))), C=po.jacobi, tol=tol)
        except (RuntimeError, np.linalg.LinAlgError):
            break
    return out


# ------------------------------------------------- the torus of a given frequency, from a given point on it
def mean_square(u):
    """Mean squared distance of the positions of a curve from their middle: the measure of the size of a torus."""
    d = u[:, :3] - u[:, :3].mean(0)
    return float(np.mean(np.sum(d * d, 1)))


def linear_spread(po: PeriodicOrbit, mode: str = "max", N: int = 25):
    """Root of mean_square of the linear curve whose largest distance from the centre is 1: it turns a size asked for into the condition."""
    return float(np.sqrt(mean_square(linear_circles(po, 1.0, N, 1, mode)[0][0])))


def at_phase(circle: InvariantCircle, U, theta0: float = 0.0, theta1: float = 0.0):
    """The curves of the same torus with both angles advanced by theta0 (along) and theta1 (around): the map Q of Henry and
    Scheeres (2024), Eq. 22, flown from the last of the curves U (M, N, 6) before the angle. Curve k of the result is met k T/M after the
    first, and its first point has the angles (theta0 + 2 pi k/M, theta1 + rho k/M)."""
    M, N, _ = U.shape
    grid, out = 2 * np.pi * np.arange(N) / N, []
    for k in range(M):
        s = theta0 / (2 * np.pi) * M + k
        j = int(np.floor(s + 1e-12))
        rest = max(s - j, 0.0)                                                 # what is left to fly, in pieces of T/M
        on = InvariantCircle(circle.model, U[j % M], circle.T, circle.rho)
        x = on.evaluate(theta1 + grid + circle.rho * (k - rest - j % M) / M)
        out.append(propagate_batch(circle.model, x, 0.0, rest * circle.T / M).xf if rest > 1e-12 else x)
    return np.array(out)


def solve_phased(circle: InvariantCircle, U, w1: float, *, C: float | None = None, theta=(0.0, 0.0), start=None, tol: float = 1e-10,
                 maxiter: int = 25):
    """The torus with the frequency w1 around the tube and the Jacobi constant C, on the curves that start at the angles theta
    (Henry and Scheeres 2024, Eqs. 13 to 26). The angles are those of the torus `circle`, `U` found before, which must be near:
    the new curve is the closest to the old one that a shift can give. start: (curves, T, rho) for Newton's method.
    Returns (InvariantCircle, curves, history of the largest gap, (dU, dT, drho)): the last is the derivative of the first
    curve, of T and of rho with respect to w1 (their Eqs. 38 to 43)."""
    model, C = circle.model, circle.jacobi if C is None else C
    R = at_phase(circle, U, *theta) if any(theta) else np.array(U, float)
    M, N, _ = R.shape
    ref, (v0, v1) = R[0], circle.frequencies()
    around = _spectral(N) @ ref                                                # Eq. 24
    along = (np.array([model.f(0.0, x) for x in ref]) - v1 * around) / v0      # Eq. 25
    U, T, rho = (R, circle.T, circle.rho) if start is None else (np.array(start[0], float), start[1], start[2])
    history = []
    for _ in range(maxiter + 1):
        gap, phi, rate, J, c, K, e = _pieces(model, U, T, rho, 0.0, C)
        history.append(float(np.abs(gap).max()))
        given = np.zeros((4, 6 * N + 2))                                       # Jacobi constant, frequency, the two phases (Eqs. 18, 23)
        given[0], given[1, -2:] = K[1], (-rho / T**2, 1.0 / T)
        given[2, :-2], given[3, :-2] = along.ravel() / N, around.ravel() / N
        miss = np.r_[e[1], rho / T - w1, given[2:, :-2] @ (U[0] - ref).ravel()]
        rows = np.vstack([J, given])
        if max(history[-1], np.abs(miss).max()) < tol:
            unit = np.zeros(len(rows))
            unit[6 * N + 1] = 1.0                                              # one unit more of w1, the other equations unchanged
            d = np.linalg.lstsq(rows, unit, rcond=1e-13)[0]
            return InvariantCircle(model, U[0], float(T), float(rho), history[-1]), U, history, (d[:-2].reshape(N, 6), float(d[-2]), float(d[-1]))
        if len(history) > 4 and history[-1] > 0.5 * max(history[-4], 1e-2) or not np.isfinite(history[-1]):
            break
        d = np.linalg.lstsq(rows, -np.concatenate([c, miss]), rcond=1e-13)[0]
        du, U = d[:-2].reshape(N, 6), U.copy()
        for j in range(M):
            U[j] += du
            du = np.einsum("nij,nj->ni", phi[j], du) + rate[j] * d[-2] + gap[j]
        T, rho = T + d[-2], rho + d[-1]
    raise RuntimeError(f"no torus with this frequency was found (gap {history[-1]:.1e})")


def phased_about(po: PeriodicOrbit, amplitude: float, *, theta=(0.0, 0.0), N: int = 25, segments: int = 8, mode: str = "max", tol: float = 1e-10,
                 between: float = 1e-8, partial: bool = False):
    """torus_about by solve_phased, on the curve that starts at the angles theta. A torus of three quarters of the size (GMOS) is
    the reference for the angles. The frequency that belongs to the size asked for follows from Newton's method with the
    derivative of the torus with respect to its frequency.
    Returns (InvariantCircle, curves, history, info); info has the reference, the frequencies tried, the derivative and the
    curve at the angles (0, 0)."""
    goal = (amplitude * linear_spread(po, mode, N)) ** 2
    ref, R, _ = torus_about(po, 0.75 * amplitude, N=N, segments=segments, mode=mode, tol=tol, between=between, partial=partial)

    def refined(c, U, n):
        th = 2 * np.pi * np.arange(n) / n
        fine = np.array([InvariantCircle(po.model, u, c.T, c.rho).evaluate(th) for u in U])
        return InvariantCircle(po.model, fine[0], c.T, c.rho, c.residual), fine
    now = solve_phased(ref, R, ref.rho / ref.T, C=po.jacobi, tol=10 * tol)
    tried, halved = [], 0
    while True:
        c, U, history, (dU, dT, drho) = now
        have, w = mean_square(U[0]), c.rho / c.T
        tried.append(dict(w1=w, size2=have, iterations=len(history) - 1, T=c.T, rho=c.rho))
        if abs(have / goal - 1) < 1e-9 or len(tried) > 30:
            if _off_grid(U, c) > between and c.N < 65:                         # more points on the curves
                ref, R = refined(ref, R, c.N + 20)
                fine = refined(c, U, c.N + 20)
                now = solve_phased(ref, R, w, C=po.jacobi, tol=10 * tol, start=(fine[1], c.T, c.rho))
                tried.pop()
                continue
            break
        d = U[0][:, :3] - U[0][:, :3].mean(0)
        slope = 2 * float(np.mean(np.sum(d * dU[:, :3], 1)))                   # change of the mean square with the frequency
        step = (min(goal, 1.7 * have) - have) / slope * 0.5**halved
        try:
            if abs(step) > 0.3 * abs(w):
                raise RuntimeError("the frequency changes too little with the size")
            guess = U.copy()
            guess[0] = U[0] + step * dU
            h = c.T / len(U)
            for j in range(1, len(U)):
                guess[j] = propagate_batch(po.model, guess[j - 1], 0.0, h + step * dT / len(U)).xf
            now, halved = solve_phased(ref, R, w + step, C=po.jacobi, start=(guess, c.T + step * dT, c.rho + step * drho), tol=tol), max(halved - 1, 0)
        except (RuntimeError, np.linalg.LinAlgError):
            halved += 1
            if halved > 5:
                if partial:
                    break
                raise RuntimeError(f"tori were found up to {np.sqrt(have / goal) * amplitude * po.model.lstar:,.0f} km, not further") from None
    base, U0 = now[0], now[1]
    c, U, history, rates = base, U0, now[2], now[3]
    w = base.rho / base.T
    try:                                                                       # the same frequency at the angles asked for, from the reference
        c, U, history, rates = solve_phased(ref, R, w, C=po.jacobi, theta=theta, tol=tol)
    except (RuntimeError, np.linalg.LinAlgError):
        c, U, history, rates = solve_phased(ref, R, w, C=po.jacobi, theta=theta, tol=tol, start=(at_phase(base, U0, *theta), base.T, base.rho))
    return c, U, history, dict(reference=ref, reference_curves=R, tried=tried, rates=rates, base=base, base_curves=U0, theta=tuple(theta))


def torus_picture(circle: InvariantCircle, U, revolutions: int = 40, n_theta: int = 48, per_piece: int = 9,
                  *, full=False):
    """Propagate the mesh and one trajectory piecewise. Optionally keep all six
    states and ascending section events, with time measured in units of T."""
    from .propagate import section
    m, M = circle.model, len(U)
    on = [InvariantCircle(m, u, circle.T, circle.rho) for u in U]
    tt = np.linspace(0, circle.T / M, per_piece)
    turn = circle.rho * np.arange(revolutions + 1)
    cross = on[0].evaluate(turn)
    sections = [section(1, 0., 1), section(1, float(circle.U[:, 1].mean()), 1)]
    hits = [[], []]
    gaps = []

    def fly(angles, track):
        blocks = []
        for j, c in enumerate(on):
            states = c.evaluate(angles)
            block = []
            for k, x in enumerate(states):
                sol = propagate(m, x, 0., tt[-1], t_eval=tt, rtol=1e-12, atol=1e-13,
                                events=sections if track and full else None, max_events=64)
                if sol.status < 0 or sol.truncated or len(sol.x) != len(tt):
                    raise RuntimeError("Incomplete torus arc. Try a smaller amplitude.")
                block.append(sol.x[:, :6])
                if track and full:
                    for e in sol.events:
                        if e.x[4] > 0:
                            hits[e.index].append([k + j / M + e.t / circle.T, *e.x[:6]])
            blocks.append(np.array(block))
        if track and full:
            for j, block in enumerate(blocks):
                nxt = blocks[j+1][:, 0] if j+1 < M else cross[1:]
                gaps.append(np.linalg.norm(block[:, -1, :3] - nxt[:, :3], axis=1).max())
        return np.concatenate([b[:, :-1] for b in blocks], axis=1)

    mesh = fly(np.arange(n_theta) * (2*np.pi/n_theta), False).swapaxes(0, 1)
    path = fly(turn[:-1], True)
    if not full:
        return mesh[..., :3], path[..., :3], cross
    def unique(rows):
        a = np.asarray(sorted(rows, key=lambda r:r[0]), float).reshape(-1, 7)
        if len(a):
            a = a[np.r_[True, np.diff(a[:, 0]) > 1e-9]]
        return a
    return dict(mesh6=mesh, track6=path, crossings=cross, plane_hits=unique(hits[0]),
                local_hits=unique(hits[1]), plane_y=float(circle.U[:, 1].mean()),
                join_km=float(max(gaps) * m.lstar),
                jacobi_range=float(np.ptp(m.jacobi(path.reshape(-1, 6)))))


# ------------------------------------------------- stability and manifolds
def circle_stability(circ: InvariantCircle):
    """Eigenvalues and eigenvectors of the linearised stroboscopic map on the
    circle, L = R(-rho) diag(Phi_j): an invariant bundle v satisfies
    Phi(theta) v(theta) = lambda v(theta + rho). Each eigenvalue appears as
    lambda e^{i k rho} (k = Fourier shift); k = 0 gives the smooth bundle."""
    lam, V, _ = _circle_stability(circ)
    return lam, V


def _circle_stability(circ: InvariantCircle):
    from scipy.linalg import block_diag
    b = propagate_batch(circ.model, circ.U, 0.0, circ.T, stm=True)
    Q, _, _ = fourier_ops(circ.N, -circ.rho)
    B = block_diag(*b.stm)
    lam, V = np.linalg.eig(np.kron(Q, np.eye(6)) @ B)
    return lam, V, B


def hyperbolic_bundle(circ: InvariantCircle, stable: bool):
    """(lambda, V): the real stable or unstable eigenvalue of the circle map
    and its direction field (N, 6), position part of unit max norm."""
    lam, V, B = _circle_stability(circ)
    mod = np.abs(lam)
    ext = mod.min() if stable else mod.max()
    # all copies: the discretisation spreads their moduli (most for high k)
    cand = np.nonzero(np.abs(np.log(mod / ext)) < 0.2)[0]
    # The copies lambda e^{i k rho} (k = Fourier shift) share the modulus; the
    # bundle is the k = 0 copy with a real eigenvalue. Near a resonance
    # k rho ~ 2 pi m some copies' eigenvalues nearly coincide with it and the
    # computed eigenvectors are mixtures, so take, in the span of the
    # near-real candidates, the vector with the smallest invariance defect
    # |Phi(theta) W(theta) - lambda W(theta + rho)| (smallest singular vector).
    i0 = cand[np.argmin(np.abs(np.angle(lam[cand])))]
    lr = float(np.sign(np.real(lam[i0])) * mod[i0])
    near = np.union1d(cand[np.abs(np.angle(lam[cand] * np.sign(np.real(lam[i0])))) < 0.3], [i0])
    A, _ = np.linalg.qr(V[:, near])
    R = np.kron(fourier_ops(circ.N, circ.rho)[0], np.eye(6))
    M = (B - lr * R) @ A
    _, sv, Vh = np.linalg.svd(M, full_matrices=False)
    v = A @ Vh[-1].conj()
    v = v * np.exp(-1j * np.angle(v[np.argmax(np.abs(v))]))
    W = np.real(v).reshape(circ.N, 6)
    W = W / np.linalg.norm(W[:, :3], axis=1).max()
    return lr, W


def _interp(N, A, theta):
    k = np.arange(-(N - 1) // 2, (N - 1) // 2 + 1)
    th = 2 * np.pi * np.arange(N) / N
    c = np.exp(-1j * np.outer(k, th)) @ A / N
    return np.real(np.exp(1j * np.outer(np.atleast_1d(theta), k)) @ c)


@dataclass
class TorusManifold:
    """First crossings of a torus manifold with a section, sampled over the
    torus (theta, s): with tau = s T, the seed is phi_tau(U(theta)) + sign eps
    v / |v_r|, v = Phi(tau) W(theta) the bundle transported by the STM (eps
    fixed, as for periodic-orbit manifolds; stepping eps by Lambda^s instead
    leaves the linear regime when Lambda is large)."""
    circ: InvariantCircle
    stable: bool
    sign: float
    eps: float
    lam: float
    W: np.ndarray
    theta: np.ndarray
    s: np.ndarray
    t: np.ndarray          # (n_theta, n_s) crossing times (NaN if none)
    x: np.ndarray          # (n_theta, n_s, 6) crossing states

    def seeds(self, theta, s):
        N = self.circ.N
        u = _interp(N, self.circ.U, theta)
        w = _interp(N, self.W, theta)
        tau = np.asarray(s, float) * self.circ.T
        b = propagate_batch(self.circ.model, u, np.zeros_like(tau), tau, stm=True)
        v = np.einsum("nij,nj->ni", b.stm, w)
        v /= np.linalg.norm(v[:, :3], axis=1)[:, None]
        return b.xf + self.sign * self.eps * v

    def crossing(self, theta, s, events, t_max, t_near=None):
        """Section crossing of the trajectories from (theta, s): the first one,
        or with t_near (scalar or per point) the one closest in time to t_near,
        which keeps the crossing a continuous function of (theta, s) when an
        earlier grazing crossing appears or disappears."""
        x0 = self.seeds(np.atleast_1d(theta), np.atleast_1d(s))
        tf = -t_max if self.stable else t_max
        if t_near is None:
            b = propagate_batch(self.circ.model, x0, 0.0, tf, events=events, max_events=4)
            return b.crossings(0, 1)
        from dataclasses import replace
        evs = [replace(e, terminal=0) for e in events]
        b = propagate_batch(self.circ.model, x0, 0.0, tf, events=evs, max_events=16)
        m = x0.shape[0]
        tn = np.broadcast_to(np.asarray(t_near, float), (m,))
        t, x = np.full(m, np.nan), np.full((m, 6), np.nan)
        for i in range(m):
            idx = np.nonzero(b.ev_index[i, : b.nev[i]] == 0)[0]
            if idx.size:
                j = idx[np.argmin(np.abs(b.ev_t[i, idx] - tn[i]))]
                t[i], x[i] = b.ev_t[i, j], b.ev_x[i, j]
        return t, x


def torus_manifold(circ: InvariantCircle, *, stable: bool, sign: float = 1.0, eps: float = 1e-4,
                   n_theta: int = 40, n_s: int = 12, events=None, t_max: float = 8.0, W_ref=None) -> TorusManifold:
    """Globalise the stable or unstable manifold of an invariant circle (and so
    of its torus) to the first crossing of events[0]: seeds over the torus,
    theta in [0, 2 pi) and flow time s T, s in [0, 1), displaced by eps (LU,
    position) along the transported hyperbolic bundle; the stable manifold is
    propagated backwards. The eigenvector's sign is arbitrary, so the branch
    selected by `sign` can switch between neighbouring tori of a family; pass
    the previous member's bundle as W_ref (any N; the circles' angles are
    tied by the phase conditions of the continuation) to keep the branch."""
    lam, W = hyperbolic_bundle(circ, stable)
    if W_ref is not None:
        Wr = _interp(W_ref.shape[0], W_ref, 2 * np.pi * np.arange(circ.N) / circ.N)
        if np.sum(W * Wr) < 0:
            W = -W
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    ss = (np.arange(n_s) + 0.5) / n_s
    tm = TorusManifold(circ, stable, sign, eps, lam, W, th, ss, None, None)
    T_, S_ = np.meshgrid(th, ss, indexing="ij")
    t, x = tm.crossing(T_.ravel(), S_.ravel(), events, t_max)
    tm.t, tm.x = t.reshape(n_theta, n_s), x.reshape(n_theta, n_s, 6)
    return tm


def patched_connection(ma: TorusManifold, mb: TorusManifold, p0, events, t_max: float = 8.0, maxiter: int = 200,
                       events_b=None, prematch: bool = True, t_near=None, natural: bool = False):
    """Position-continuous connection between the first section crossings of
    two torus manifolds with the smallest velocity jump: SLSQP over
    p = (theta_a, s_a, theta_b, s_b), minimise |v_a - v_b|^2 subject to equal
    (y, z) on the section (x is fixed by it). p0: start, e.g. the phases of a
    periodic-orbit connection (s = tau / T). events_b: the section for mb if
    it differs (e.g. a crossing direction for a backward-propagated stable
    manifold). prematch: first restore position continuity from p0 by least
    squares (trust region on the 2 position residuals), which keeps
    SLSQP from stepping off the branch. A local method. Returns a dict with p,
    the two crossing states, the position gap (LU) and dv (VU).
    t_near = (t_a, t_b): track the crossings closest in time to these (e.g.
    from the previous solution of a continuation) instead of the first ones.
    natural: instead, solve the full match (y, z, vy, vz) by least squares (a
    natural connection, Delta-v -> 0 where the two traces intersect)."""
    from scipy.optimize import least_squares, minimize
    ta_near, tb_near = (None, None) if t_near is None else t_near

    def pair(p, times=False):
        t1, x1 = ma.crossing(p[0], p[1], events, t_max, t_near=ta_near)
        t2, x2 = mb.crossing(p[2], p[3], events if events_b is None else events_b, t_max, t_near=tb_near)
        return (x1[0], x2[0], t1[0], t2[0]) if times else (x1[0], x2[0])

    def obj(p):
        x1, x2 = pair(p)
        d = x1[3:] - x2[3:]
        return float(d @ d) if np.all(np.isfinite(d)) else 10.0

    def con(p):
        x1, x2 = pair(p)
        r = (x1 - x2)[1:3]
        return np.where(np.isfinite(r), r, 1.0)
    p0 = np.asarray(p0, float)
    if natural:
        def full(p):
            x1, x2 = pair(p)
            r = (x1 - x2)[[1, 2, 4, 5]]
            return np.where(np.isfinite(r), r, 1.0)
        lsq = least_squares(full, p0, method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, diff_step=1e-8, max_nfev=400)
        x1, x2, t1, t2 = pair(lsq.x, times=True)
        return dict(p=lsq.x, x_a=x1, x_b=x2, t_a=float(t1), t_b=float(t2), gap=float(np.linalg.norm(x1[:3] - x2[:3])),
                    dv=float(np.linalg.norm(x1[3:] - x2[3:])), message=lsq.message)
    if prematch:
        lm = least_squares(con, p0, method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, diff_step=1e-8, max_nfev=200)
        if np.all(np.isfinite(lm.fun)) and np.linalg.norm(lm.fun) < np.linalg.norm(con(p0)):
            p0 = lm.x
    r = minimize(obj, p0, method="SLSQP", constraints=[dict(type="eq", fun=con)],
                 options=dict(maxiter=maxiter, ftol=1e-14, eps=1e-7))
    x1, x2, t1, t2 = pair(r.x, times=True)
    return dict(p=r.x, x_a=x1, x_b=x2, t_a=float(t1), t_b=float(t2), gap=float(np.linalg.norm(x1[:3] - x2[:3])),
                dv=float(np.linalg.norm(x1[3:] - x2[3:])), message=r.message)


def torus_continuation(circ: InvariantCircle, *, n: int = 40, ds: float = 2e-3, ds_max: float = 0.02,
                       direction: float = 1.0, amplitude_max: float | None = None):
    """Pseudo-arclength continuation of a torus family at the Jacobi constant
    of `circ` (T free): F = invariance, two phase conditions (reference: the
    first circle) and the Jacobi condition, one redundant row from energy
    conservation, so the solution set is a curve through the circle. Passes
    folds of the natural-parameter (amplitude) continuation. direction = +1
    follows growing amplitude. Returns the circles along the curve."""
    from .solvers import continuation
    model, N = circ.model, circ.N
    Uref = circ.U
    _, _, D = fourier_ops(N, 0.0)
    dUref = D @ Uref
    fref = np.array([model.f(0.0, u) for u in Uref])
    C = circ.jacobi
    X0 = np.concatenate([circ.U.ravel(), [circ.T, circ.rho]])

    def fun(X):
        return _residual(model, X, N, Uref, dUref, fref, C, None)

    # direction of growing amplitude: towards larger deviation from the circle's centre
    dev = (circ.U - circ.U.mean(0)).ravel()
    dvec = np.concatenate([dev * direction, [0.0, 0.0]])
    stop = None
    if amplitude_max is not None:
        def stop(X):
            U = X[: 6 * N].reshape(N, 6)
            return np.linalg.norm(U[:, :3] - U[:, :3].mean(0), axis=1).max() > amplitude_max
    fam = continuation(fun, X0, n=n, ds=ds, ds_max=ds_max, direction=dvec, stop=stop)
    out = []
    for X in fam.members:
        F, _ = fun(X)
        out.append(InvariantCircle(model, X[: 6 * N].reshape(N, 6), X[6 * N], X[6 * N + 1], float(np.linalg.norm(F))))
    return out
