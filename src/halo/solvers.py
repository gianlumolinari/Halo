"""Correction and continuation.

Every shooting problem (periodic orbits, connections, ephemeris transition)
is written as F(X) = 0 and solved by `newton`, which uses the minimum-norm
update dX = -DF^T (DF DF^T)^{-1} F for underdetermined systems, the
least-squares update for overdetermined ones, and a backtracking line search.

`continuation` follows a one-parameter family by pseudo-arclength (default,
passes folds) or natural-parameter steps.

`reduced_newton` minimises a cost along a chain of joined arcs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class NewtonResult:
    x: np.ndarray
    converged: bool
    iterations: int
    residuals: list = field(default_factory=list)   # ||F|| per iteration
    jac: np.ndarray | None = None


def _step(J, F):
    """Minimum-norm (m < n), exact (m = n) or least-squares (m > n) step."""
    if sp.issparse(J):
        m, n = J.shape
        if m == n:
            return -spla.spsolve(J.tocsc(), F)
        if m < n:
            JJt = (J @ J.T).tocsc()
            return -(J.T @ spla.spsolve(JJt, F))
        return -spla.lsqr(J, F, atol=1e-15, btol=1e-15)[0]
    m, n = J.shape
    if m == n:
        try:
            return -np.linalg.solve(J, F)
        except np.linalg.LinAlgError:
            return -np.linalg.lstsq(J, F, rcond=None)[0]
    if m < n:
        try:
            c, low = sla.cho_factor(J @ J.T)
            return -J.T @ sla.cho_solve((c, low), F)
        except (np.linalg.LinAlgError, sla.LinAlgError):
            return -np.linalg.pinv(J) @ F
    return -np.linalg.lstsq(J, F, rcond=None)[0]


def newton(fun: Callable, x0, tol: float = 1e-10, maxiter: int = 30, line_search: bool = True,
           max_step: float | None = None, verbose: bool = False) -> NewtonResult:
    """Solve F(X) = 0 where fun(X) returns (F, DF)."""
    x = np.array(x0, float)
    F, J = fun(x)
    res = [float(np.linalg.norm(F))]
    if not np.isfinite(res[0]):
        return NewtonResult(x, False, 0, res, J)
    for it in range(1, maxiter + 1):
        if res[-1] < tol:
            return NewtonResult(x, True, it - 1, res, J)
        dx = _step(J, F)
        if max_step is not None:
            nrm = np.linalg.norm(dx)
            if nrm > max_step:
                dx *= max_step / nrm
        lam = 1.0
        while True:
            xn = x + lam * dx
            try:
                Fn, Jn = fun(xn)
                ok = np.all(np.isfinite(Fn))
            except (FloatingPointError, ValueError, RuntimeError):
                ok = False
            if ok and (not line_search or np.linalg.norm(Fn) < (1 - 1e-4 * lam) * res[-1] or lam < 1 / 64):
                break
            lam *= 0.5
            if lam < 1 / 1024:
                return NewtonResult(x, False, it, res, J)
        x, F, J = xn, Fn, Jn
        res.append(float(np.linalg.norm(F)))
        if verbose:
            print(f"  newton {it:2d}  |F| = {res[-1]:.3e}  step {lam:.3f}")
    return NewtonResult(x, res[-1] < tol, maxiter, res, J)


def null_vector(J) -> np.ndarray:
    """Unit null vector of an (n-1) x n Jacobian."""
    J = J.toarray() if sp.issparse(J) else np.asarray(J)
    _, _, vt = np.linalg.svd(J)
    return vt[-1]


@dataclass
class Family:
    members: list = field(default_factory=list)     # converged X vectors
    params: list = field(default_factory=list)      # user-defined scalars per member
    jacobians: list = field(default_factory=list)
    steps: list = field(default_factory=list)


def continuation(fun: Callable, x0, *, n: int = 100, ds: float = 1e-3, ds_min: float = 1e-7,
                 ds_max: float = 0.05, direction=None, mode: str = "pseudo-arclength",
                 param_index: int | None = None, tol: float = 1e-10, stop: Callable | None = None,
                 record: Callable | None = None, target_iters: int = 4, verbose=False) -> Family:
    """Follow the solution curve of F(X) = 0 (dim F = dim X - 1).

    pseudo-arclength: augment with (X - X_k) . dX_k - ds = 0.
    natural: fix X[param_index] at X_k[param_index] + ds and correct the rest.
    The step adapts to the Newton iteration count; stop(X) ends the family.
    """
    x = np.array(x0, float)
    r = newton(fun, x, tol=tol)
    if not r.converged:
        raise RuntimeError("initial member did not converge")
    x = r.x
    fam = Family([x.copy()], [record(x) if record else None], [r.jac], [ds])
    tvec = null_vector(r.jac)
    if direction is not None:
        if np.dot(tvec, direction) < 0:
            tvec = -tvec
    for k in range(n - 1):
        while True:
            if mode == "pseudo-arclength":
                xg = x + ds * tvec
                xk, tk, dsk = x.copy(), tvec.copy(), ds

                def aug(X, xk=xk, tk=tk, dsk=dsk):
                    F, J = fun(X)
                    Fa = np.append(F, np.dot(X - xk, tk) - dsk)
                    Ja = np.vstack([J.toarray() if sp.issparse(J) else J, tk])
                    return Fa, Ja
                rr = newton(aug, xg, tol=tol, maxiter=12)
            else:
                xg = x.copy()
                xg[param_index] += ds
                fixed = xg[param_index]

                def nat(X, fixed=fixed):
                    F, J = fun(X)
                    e = np.zeros(X.size)
                    e[param_index] = 1
                    return np.append(F, X[param_index] - fixed), np.vstack([J, e])
                rr = newton(nat, xg, tol=tol, maxiter=12)
            if rr.converged:
                break
            ds *= 0.5
            if abs(ds) < ds_min:
                if verbose:
                    print("continuation: step below ds_min, stopping")
                return fam
        xn = rr.x
        Fj = fun(xn)[1]
        tn = null_vector(Fj)
        if np.dot(tn, tvec) < 0:
            tn = -tn
        x, tvec = xn, tn
        fam.members.append(x.copy())
        fam.params.append(record(x) if record else None)
        fam.jacobians.append(Fj)
        fam.steps.append(ds)
        if verbose:
            print(f"member {len(fam.members)}: ds={ds:.2e} iters={rr.iterations}")
        if stop is not None and stop(x):
            break
        # adapt step to Newton effort
        if rr.iterations <= target_iters - 2:
            ds = np.sign(ds) * min(abs(ds) * 1.5, ds_max)
        elif rr.iterations > target_iters + 1:
            ds *= 0.6
    return fam


@dataclass
class ReducedResult:
    x: np.ndarray
    fun: float
    multipliers: np.ndarray           # L = f + multipliers . c
    nit: int
    success: bool
    message: str


def reduced_newton(fun, con, curvature, x0, lo, hi, *, gain=1e-9, maxiter=150, radius=1e-2, tol=1e-10):
    """Minimise f(x) with c(x) = 0 and lo <= x <= hi when the constraints leave few freedoms (a chain of arcs has hundreds of
    variables and about ten freedoms).

    fun(x) -> (f, gradient); con(x) -> (c, Jacobian); curvature(x, m, Z) -> Z' H Z with H
    the second derivatives of f + m . c.
    Each step solves a trust-region problem in the null space of the Jacobian, then Newton's method of least change closes
    the constraints again, so that every iterate is feasible and f never rises. Ends when the model promises less than `gain`
    (success), or without success when ten steps together brought less than 100 `gain`."""
    from scipy.optimize import minimize
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    small = 1e-12                                         # singular values below this share of the largest count as zero

    def closed(x, n=12):
        x = np.clip(x, lo, hi)
        best, least = None, np.inf
        for _ in range(n):
            c, J = con(x)
            err = np.abs(c).max()
            if not np.isfinite(err) or err > 10 * least:
                break
            if err < least:
                best, least = x, err
            if err < tol:
                break
            free = (x > lo) & (x < hi)
            s = np.zeros(x.size)
            s[free] = np.linalg.lstsq(J[:, free], -c, rcond=small)[0]
            x = np.clip(x + s, lo, hi)
        return best if least < 100 * tol else None        # round-off may keep a very sensitive chain above tol

    def step(g, w, Z, x, D):
        """Least g.p + p.w.p/2 with |p| <= D, inside the box."""
        reach = np.linalg.norm(Z, axis=1) * D
        near = (x - lo < reach) | (hi - x < reach)
        A, a, b = Z[near], (lo - x)[near], (hi - x)[near]
        inside = [dict(type="ineq", fun=lambda p: D * D - p @ p, jac=lambda p: -2 * p)]
        if near.any():
            inside.append(dict(type="ineq", fun=lambda p: np.r_[A @ p - a, b - A @ p], jac=lambda p: np.vstack([A, -A])))
        p0 = -g / np.maximum(np.abs(w), 1e-3)
        p0 *= 0.9 * min(1.0, D / max(np.linalg.norm(p0), 1e-30))
        k = 1e6                                           # brings the small gains into the range of the solver
        return minimize(lambda p: k * (g @ p + 0.5 * p @ (w * p)), p0, jac=lambda p: k * (g + w * p), method="SLSQP",
                        constraints=inside, options=dict(ftol=1e-10, maxiter=60)).x

    x = closed(x0, 30)
    if x is None:
        c, J = con(np.clip(x0, lo, hi))
        return ReducedResult(np.clip(x0, lo, hi), np.inf, np.zeros(c.size), 0, False, "the constraints could not be met")
    f, D, edge = fun(x)[0], radius, 1e-9
    past = []
    for it in range(1, maxiter + 1):
        past.append(f)
        g, J = fun(x)[1], con(x)[1]
        low, high = x <= lo + edge, x >= hi - edge
        free = ~(low | high)
        for _ in range(5):                                # a variable leaves its bound when that lowers f
            m = np.linalg.lstsq(J[:, free].T, -g[free], rcond=small)[0]
            z = g + m @ J
            leave = ~free & ((low & (z < -1e-7)) | (high & (z > 1e-7)))
            if not leave.any():
                break
            free |= leave
        N = sla.null_space(J[:, free], rcond=small)
        if not N.shape[1]:
            return ReducedResult(x, f, m, it, True, "no freedom left")
        Z = np.zeros((x.size, N.shape[1]))
        Z[free] = N
        w, V = np.linalg.eigh(curvature(x, m, Z))
        Z = Z @ V
        gz = Z.T @ g
        refused = False
        while True:
            p = step(gz, w, Z, x, D)
            pred = -(gz @ p + 0.5 * p @ (w * p))
            if pred < gain and not refused and np.linalg.norm(p) > 0.8 * D and D < 2.0:
                D *= 3                                    # only the length of the step limits the gain
                continue
            if pred < gain:
                return ReducedResult(x, f, m, it, True, "no better point nearby")
            new = closed(x + Z @ p)
            fn = np.inf if new is None else fun(new)[0]
            rho = (f - fn) / pred
            if rho > 0.1:
                if rho > 0.75 and np.linalg.norm(p) > 0.8 * D:
                    D = min(3 * D, 2.0)
                elif rho < 0.3:
                    D *= 0.5
                break
            refused = True
            D = 0.25 * min(D, np.linalg.norm(p))
            if D < 1e-9:
                return ReducedResult(x, f, m, it, False, "the step became too small")
        x, f = new, fn
        if len(past) > 9 and past[-10] - f < 100 * gain:
            return ReducedResult(x, f, m, it, False, "hardly any progress in ten steps")
    return ReducedResult(x, f, m, maxiter, False, "limit of iterations reached")
