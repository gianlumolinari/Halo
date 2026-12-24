"""Correction and continuation.

Every shooting problem (periodic orbits, connections, ephemeris transition)
is written as F(X) = 0 and solved by `newton`, which uses the minimum-norm
update dX = -DF^T (DF DF^T)^{-1} F for underdetermined systems, the
least-squares update for overdetermined ones, and a backtracking line search.

`continuation` follows a one-parameter family by pseudo-arclength (default,
passes folds) or natural-parameter steps.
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
