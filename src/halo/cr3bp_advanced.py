"""Differential correction and pseudo-arclength continuation with every step kept.

  - ``differential_correction_trace``: single shooting from a guess the user disturbs; returns each iteration.
  - ``pseudo_arclength_continuation_demo``: prediction along the tangent of the family, correction normal to it.
  - ``jacobi_integral_profile``: Jacobi constant along a trajectory.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import constants as C
from . import cr3bp
from .models import CR3BP
from .propagate import propagate


def jacobi_integral_profile(model: CR3BP, t_tu: np.ndarray, states: np.ndarray) -> dict:
    """Jacobi constant C(t) = 2Ω(r) − ‖v‖² and its change from the start."""
    cj = np.array([model.jacobi(st) for st in states], float)
    c0 = float(cj[0])
    drift = np.abs(cj - c0)
    return dict(
        t_days=np.asarray(t_tu, float) * model.tstar / C.DAY,
        jacobi=cj,
        C0=c0,
        drift=drift,
        max_drift=float(np.max(drift)) if drift.size else 0.0,
    )


# ------------------------------------------------------------------------------
# 1. Interactive Single-Shooting STM Differential Correction Trace
# ------------------------------------------------------------------------------
def _cr3bp_rhs_single(mu: float, x: np.ndarray) -> np.ndarray:
    rx, ry, rz, vx, vy, vz = x
    dx1 = rx + mu
    dx2 = rx - (1.0 - mu)
    r1 = np.sqrt(dx1 * dx1 + ry * ry + rz * rz)
    r2 = np.sqrt(dx2 * dx2 + ry * ry + rz * rz)
    mu1 = 1.0 - mu
    ax = 2.0 * vy + rx - mu1 * dx1 / (r1 ** 3) - mu * dx2 / (r2 ** 3)
    ay = -2.0 * vx + ry - mu1 * ry / (r1 ** 3) - mu * ry / (r2 ** 3)
    az = -mu1 * rz / (r1 ** 3) - mu * rz / (r2 ** 3)
    return np.array([vx, vy, vz, ax, ay, az], float)


@lru_cache(maxsize=32)
def _seed_for_dc(system: str, family: str) -> tuple[CR3BP, np.ndarray, float, bool]:
    """Return ``(model, x0_true, T_true, is_3d)`` for differential correction demos."""
    m = CR3BP.system(system)
    fam = family.lower()
    if "halo" in fam:
        L = "L1" if "l1" in fam else "L2"
        ly = cr3bp.lyapunov_family(m, L, n=65)
        hf = cr3bp.halo_family(m, L, from_family=ly, branch="N", n=40)
        po = hf[min(12, len(hf) - 1)]
        return m, po.x0.copy(), float(po.period), True
    if "dro" in fam:
        po = cr3bp.dro_seed(m)
        return m, po.x0.copy(), float(po.period), False
    L = "L1" if "l1" in fam else "L2"
    lf = cr3bp.lyapunov_family(m, L, n=40)
    po = lf[min(10, len(lf) - 1)]
    return m, po.x0.copy(), float(po.period), False


def hill_radius(m: CR3BP) -> float:
    """Hill radius of the smaller primary in length units: the size of the orbits about L1 and L2."""
    return float((m.mu / 3.0) ** (1.0 / 3.0))


def _fly(m, x, tf, **kw):
    """One arc of a correction. An ordinary one takes about 50 steps; 20,000 mean a fall into the centre of a body."""
    s = propagate(m, x, 0.0, tf, max_steps=20_000, **kw)
    if s.status < 0:
        raise ValueError("the trajectory falls into the centre of a body")
    return s


def differential_correction_trace(system: str = "earth-moon", family: str = "L1_halo", *, dx: float = -0.02,
                                  dvy: float = 0.05, max_iter: int = 12, tol: float = 1e-11, guess=None) -> dict:
    """Newton's method from a disturbed guess to a symmetric periodic orbit, with every iteration kept.

    The orbit starts and ends its half period perpendicular to the x–z plane. For a halo orbit z0 is held and
    x0, vy0 and T/2 are corrected until y, vx and vz vanish at T/2 (Howell 1984); for a planar orbit x0 is held and
    vy0 and T/2 are corrected until y and vx vanish. The value held picks the orbit out of its family. With nothing
    held the correction can shrink the orbit to the libration point, where all the conditions are met too.
    The guess is a member of the family with x0 and vy0 changed by dx and dvy, in Hill radii of the smaller body, so
    that the same numbers disturb the orbits of every system alike.

    guess = (x0, z0, vy0, T/2) starts from these numbers instead; z0 = 0 asks for a planar orbit.
    A guess that starts inside a body or falls into its centre raises ValueError."""
    m, x_true, T_true, is_3d = _seed_for_dc(system, family)
    h = hill_radius(m)
    x = x_true.copy()
    if guess is None:
        x[0] += dx * h
        x[4] += dvy * h
    else:
        x, T_true = np.array([guess[0], 0.0, guess[1], 0.0, guess[2], 0.0], float), 2.0 * float(guess[3])
        is_3d, x_true = abs(guess[1]) > 1e-12, x.copy()
        for body, at, r in zip(m.primaries, m.primary_positions(), m.primary_radii_lu()):
            if np.linalg.norm(x[:3] - at) <= r:
                raise ValueError(f"the start lies inside {body.replace('_BARYCENTER', '').title()}")
    if not is_3d:
        x[2] = x[5] = 0.0
    Th = 0.5 * T_true
    free = [0, 4] if is_3d else [4]                          # corrected components of the state, then T/2
    rows = [1, 3, 5] if is_3d else [1, 3]                    # components that vanish at T/2

    iters, converged = [], False
    for k in range(int(max_iter) + 1):
        sol = _fly(m, x, Th, stm=True, rtol=1e-12, atol=1e-12)
        F = sol.xf[rows]
        J = np.column_stack([sol.stm[np.ix_(rows, free)], _cr3bp_rhs_single(m.mu, sol.xf)[rows]])
        vis = _fly(m, x, 2.0 * Th, t_eval=np.linspace(0.0, 2.0 * Th, 220), rtol=1e-11, atol=1e-11)
        prof = jacobi_integral_profile(m, vis.t, vis.x)
        res = float(np.linalg.norm(F))
        iters.append(dict(
            k=k, x0=x.copy(), Th=float(Th), period_days=float(2.0 * Th * m.tstar / C.DAY), residual=res,
            closure_km=float(np.linalg.norm(vis.x[-1, :3] - x[:3]) * m.lstar), cond_J=float(np.linalg.cond(J)),
            C_J=float(m.jacobi(x)), jacobi_drift=prof["max_drift"], arc=vis.x, t_days=prof["t_days"],
            jacobi_series=prof["jacobi"], end=sol.xf.copy(), F=F.copy(), DF=J.copy(), step=None, taken=1.0))
        if res < tol:
            converged = True
            break
        if k == int(max_iter):
            break
        dU = np.linalg.solve(J, -F)
        for alpha in (1.0, 0.5, 0.25, 0.125):                # a shorter step when the full one makes it worse
            x_try, Th_try = x.copy(), Th + alpha * dU[-1]
            x_try[free] += alpha * dU[:-1]
            if 0.4 * T_true / 2 < Th_try < 2.5 * T_true / 2:
                try:
                    if np.linalg.norm(_fly(m, x_try, Th_try, rtol=1e-12, atol=1e-12).xf[rows]) < res:
                        break
                except ValueError:                           # this step ends in a body: try a shorter one
                    pass
        else:
            break                                            # no step helps: the guess is too far away
        iters[-1].update(step=dU.copy(), taken=alpha)        # DF·step = −F, and the part of it that was used
        x, Th = x_try, Th_try

    if guess is not None:
        x_true, T_true = x, 2.0 * Th
    ref = propagate(m, x_true, 0.0, T_true, t_eval=np.linspace(0.0, T_true, 200), rtol=1e-11, atol=1e-11).x
    return dict(system=system, family=family, model=m, is_3d=is_3d, held="z" if is_3d else "x", converged=converged,
                n_iters=len(iters) - 1, iterations=iters, reference_x0=x_true, reference_arc=ref)


# ------------------------------------------------------------------------------
# 2. Interactive Pseudo-Arclength Continuation Demo
# ------------------------------------------------------------------------------
def multiple_shooting_steps(system: str = "earth-moon", family: str = "L2_halo", *, arcs: int = 5, error_km: float = 1000.0, max_iter: int = 15,
                            tol: float = 1e-9, seed: int = 7) -> dict:
    """Newton's method for a periodic orbit cut into arcs of the same duration, with every iteration kept.

    The guess: points of an orbit of the family at the times j T / arcs, each moved by error_km in a random direction and its velocity by
    the same number of units. Unknowns: the states of all points and the period, 6 arcs + 1. Conditions: every arc ends where the next one
    starts, the last at the first point, 6 arcs. Of all steps that solve the linear equations the shortest is taken; a step that makes the
    gaps larger is halved. The first point is the same for any number of arcs, so runs with one and with several can be compared."""
    from .propagate import propagate_batch
    m, x0, T, spatial = _seed_for_dc(system, family)
    n, e = int(arcs), error_km / m.lstar
    X = propagate(m, x0, 0.0, T, t_eval=np.arange(n) * T / n if n > 1 else [0.0], rtol=1e-12, atol=1e-12).x[:n].copy()
    rng = np.random.default_rng(seed)
    for j in range(n):
        for part in (slice(0, 3), slice(3, 6)):
            d = rng.normal(size=3) * [1, 1, spatial]
            X[j, part] += e * d / np.linalg.norm(d)

    def fly(X, T):
        b = propagate_batch(m, X, 0.0, T / n, stm=True, rtol=1e-12, atol=1e-12)
        return b.xf, b.stm, b.xf - np.roll(X, -1, axis=0)
    xf, phi, gap = fly(X, T)
    out, converged = [], False
    for k in range(max_iter + 1):
        F = gap.ravel()
        size = float(np.linalg.norm(F))
        J = np.zeros((6 * n, 6 * n + 1))
        for j in range(n):
            r = slice(6 * j, 6 * j + 6)
            c = 6 * ((j + 1) % n)
            J[r, r] += phi[j]
            J[r, c:c + 6] -= np.eye(6)
            J[r, -1] = m.f(0.0, xf[j]) / n
        lines = [propagate(m, x, 0.0, T / n, t_eval=np.linspace(0, T / n, max(40, 200 // n)), rtol=1e-10, atol=1e-10).x[:, :3] for x in X]
        it = dict(k=k, X=X.copy(), T=T, arcs=lines, ends=xf.copy(), gaps=gap.copy(), gap_km=np.linalg.norm(gap[:, :3], axis=1) * m.lstar, residual=size, phi=phi.copy(),
                  growth=float(max(np.linalg.norm(p, 2) for p in phi)), J=J, step=None, taken=None)
        out.append(it)
        converged = size < tol
        if converged or k == max_iter:
            break
        step = np.linalg.lstsq(J, -F, rcond=None)[0]                  # the shortest of all solutions
        a = 1.0
        while a > 1e-3:
            Xn, Tn = X + a * step[:-1].reshape(n, 6), T + a * step[-1]
            xf, phi, gap = fly(Xn, Tn) if Tn > 0 else (xf, phi, np.full_like(gap, np.nan))
            if np.linalg.norm(gap) < size:
                break
            a *= 0.5
        else:
            break
        it.update(step=step, taken=a)
        X, T = Xn, Tn
    return dict(system=system, family=family, model=m, arcs=n, error_km=error_km, iterations=out, converged=converged, period0=out[0]["T"],
                reference=propagate(m, x0, 0.0, out[0]["T"], t_eval=np.linspace(0, out[0]["T"], 300)).x)


def pseudo_arclength_continuation_demo(system: str = "earth-moon", family: str = "L1_halo", *, n_steps: int = 14,
                                       ds: float = 0.25) -> dict:
    """Pseudo-arclength continuation of a family towards larger orbits, with the prediction of every step kept.

    The unknowns are U = (x0, z0, vy0, T/2) for a halo family and (x0, vy0, T/2) for a planar one. The prediction goes
    ds along the unit tangent of the family (the null space of DF), the correction solves F(U) = 0 together with
    (U − U_k)·t = ds. Lengths and speeds in U and ds are in Hill radii of the smaller body; T/2 in the time unit."""
    m, x0, T0, is_3d = _seed_for_dc(system, family)
    h = hill_radius(m)
    free = [0, 2, 4] if is_3d else [0, 4]
    rows = [1, 3, 5] if is_3d else [1, 3]
    scale = np.array([h] * len(free) + [1.0])

    def state(U):
        x = np.zeros(6)
        x[free] = U[:-1] * h
        return x, float(U[-1])

    def equations(U):
        x, Th = state(U)
        sol = propagate(m, x, 0.0, Th, stm=True, rtol=1e-12, atol=1e-12)
        J = np.column_stack([sol.stm[np.ix_(rows, free)], _cr3bp_rhs_single(m.mu, sol.xf)[rows]])
        return sol.xf[rows] / h, J * scale / h

    def correct(U_k, t, step):
        """The member at the distance step along t from U_k, or None when Newton's method does not get there."""
        U = U_k + step * t
        for _ in range(10):
            F, J = equations(U)
            G = np.append(F, np.dot(U - U_k, t) - step)
            if np.linalg.norm(G) < 1e-10:
                return U
            U = U + np.linalg.solve(np.vstack([J, t]), -G)
            if not np.all(np.isfinite(U)) or np.linalg.norm(U - U_k) > 3.0 * step or U[-1] < 0.05:
                return None
        return None

    # towards larger orbits: out of the plane for a halo, away from the centre of the family for a planar orbit
    grow = 1 if is_3d else 0
    lp = m.lagrange_points().get(family[:2].upper())
    centre = 0.0 if is_3d else (1.0 - m.mu) if lp is None else float(lp[0])
    U = np.append(x0[free], 0.5 * T0) / scale
    away = np.sign(U[grow] - centre / h)
    t, step, members = None, float(ds), []
    for k in range(int(n_steps)):
        F, J = equations(U)
        t_new = np.linalg.svd(J)[2][-1]
        t = t_new * (np.sign(t_new[grow]) * away if t is None else np.sign(np.dot(t_new, t)))
        x, Th = state(U)
        sol = propagate(m, x, 0.0, 2.0 * Th, stm=True, t_eval=np.linspace(0.0, 2.0 * Th, 160), rtol=1e-11, atol=1e-11)
        lam = np.linalg.eigvals(sol.stm)
        nu = float(0.5 * np.max(np.abs(lam + 1.0 / lam)))
        U_next = None
        while k < int(n_steps) - 1 and U_next is None and step > 0.02 * ds:
            U_next = correct(U, t, step)
            if U_next is None:
                step *= 0.5
        xp, Tp = state(U + step * t)
        pred = propagate(m, xp, 0.0, 2.0 * Tp, t_eval=np.linspace(0.0, 2.0 * Tp, 140), rtol=1e-10, atol=1e-10)
        members.append(dict(idx=k, U=U.copy(), x0=x, period_tu=2.0 * Th, period_days=2.0 * Th * m.tstar / C.DAY,
                            C_J=float(m.jacobi(x)), nu=nu, tangent=t.copy(), step=step, arc=sol.x, predictor_arc=pred.x))
        if U_next is None:
            break
        U = U_next
    return dict(system=system, family=family, model=m, is_3d=is_3d, members=members)
