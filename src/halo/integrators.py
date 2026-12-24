"""Independent integrators: RKF7(8), fixed-step ABM and variable-step,
variable-order ABM (abm_adaptive).

Runge-Kutta-Fehlberg 7(8) (Fehlberg 1968, NASA TR R-287): 13 stages, the
8th-order solution is propagated (local extrapolation) and the difference to
the 7th-order one controls the step.

A Python driver over the model's vector field (model.f), so it is slower than
the Fortran DOP853 in halo.propagate; it is here as the independent
integrator of the design document, for cross-checks on long arcs. The
coefficients are checked by the row-sum condition and by the observed order
of convergence (tests/test_numerics.py)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Fr

import numpy as np

_C = [Fr(0), Fr(2, 27), Fr(1, 9), Fr(1, 6), Fr(5, 12), Fr(1, 2), Fr(5, 6), Fr(1, 6), Fr(2, 3), Fr(1, 3),
      Fr(1), Fr(0), Fr(1)]
_A = [
    [],
    [Fr(2, 27)],
    [Fr(1, 36), Fr(1, 12)],
    [Fr(1, 24), 0, Fr(1, 8)],
    [Fr(5, 12), 0, Fr(-25, 16), Fr(25, 16)],
    [Fr(1, 20), 0, 0, Fr(1, 4), Fr(1, 5)],
    [Fr(-25, 108), 0, 0, Fr(125, 108), Fr(-65, 27), Fr(125, 54)],
    [Fr(31, 300), 0, 0, 0, Fr(61, 225), Fr(-2, 9), Fr(13, 900)],
    [Fr(2), 0, 0, Fr(-53, 6), Fr(704, 45), Fr(-107, 9), Fr(67, 90), Fr(3)],
    [Fr(-91, 108), 0, 0, Fr(23, 108), Fr(-976, 135), Fr(311, 54), Fr(-19, 60), Fr(17, 6), Fr(-1, 12)],
    [Fr(2383, 4100), 0, 0, Fr(-341, 164), Fr(4496, 1025), Fr(-301, 82), Fr(2133, 4100), Fr(45, 82), Fr(45, 164),
     Fr(18, 41)],
    [Fr(3, 205), 0, 0, 0, 0, Fr(-6, 41), Fr(-3, 205), Fr(-3, 41), Fr(3, 41), Fr(6, 41), 0],
    [Fr(-1777, 4100), 0, 0, Fr(-341, 164), Fr(4496, 1025), Fr(-289, 82), Fr(2193, 4100), Fr(51, 82), Fr(33, 164),
     Fr(12, 41), 0, Fr(1)],
]
_B7 = [Fr(41, 840), 0, 0, 0, 0, Fr(34, 105), Fr(9, 35), Fr(9, 35), Fr(9, 280), Fr(9, 280), Fr(41, 840), 0, 0]
_B8 = [0, 0, 0, 0, 0, Fr(34, 105), Fr(9, 35), Fr(9, 35), Fr(9, 280), Fr(9, 280), 0, Fr(41, 840), Fr(41, 840)]

C = np.array([float(c) for c in _C])
A = np.zeros((13, 13))
for i, row in enumerate(_A):
    A[i, : len(row)] = [float(a) for a in row]
B7 = np.array([float(b) for b in _B7])
B8 = np.array([float(b) for b in _B8])


def tableau_exact():
    """Exact (Fraction) tableau (c, a, b7, b8), for checks of the order conditions."""
    a = [list(r) + [Fr(0)] * (13 - len(r)) for r in _A]
    return _C, a, _B7, _B8


@dataclass
class RKResult:
    t: np.ndarray
    x: np.ndarray
    nsteps: int
    nrejected: int
    nfev: int

    @property
    def xf(self):
        return self.x[-1]


def _step(f, t, x, h):
    k = np.empty((13, x.size))
    for i in range(13):
        k[i] = f(t + C[i] * h, x + h * (A[i, :i] @ k[:i]) if i else x)
    return x + h * (B8 @ k), x + h * (B7 @ k)


def rkf78(f, t0, x0, tf, *, rtol=1e-12, atol=1e-12, h0=None, fixed_steps=None, max_steps=1_000_000,
          order=8):
    """Integrate x' = f(t, x) from t0 to tf (either direction). f may be a
    callable or a model with a method f(t, x). fixed_steps = n integrates with
    n equal steps (no error control; order 8 or 7 selects the solution kept).
    Returns RKResult with the accepted step points."""
    fun = f.f if hasattr(f, "f") else f
    x = np.array(x0, float)
    t = float(t0)
    ts, xs = [t], [x.copy()]
    if fixed_steps:
        h = (tf - t0) / fixed_steps
        for _ in range(fixed_steps):
            x8, x7 = _step(fun, t, x, h)
            x = x8 if order == 8 else x7
            t += h
            ts.append(t)
            xs.append(x.copy())
        return RKResult(np.array(ts), np.array(xs), fixed_steps, 0, 13 * fixed_steps)
    span = tf - t0
    if span == 0:
        return RKResult(np.array(ts), np.array(xs), 0, 0, 0)
    sgn = np.sign(span)
    h = abs(h0) if h0 else abs(span) * 1e-3
    nacc = nrej = 0
    while sgn * (tf - t) > 0:
        if nacc + nrej > max_steps:
            raise RuntimeError("rkf78: step limit reached")
        h = min(h, abs(tf - t))
        x8, x7 = _step(fun, t, x, sgn * h)
        sc = atol + rtol * np.maximum(np.abs(x), np.abs(x8))
        err = np.sqrt(np.mean(((x8 - x7) / sc) ** 2))
        if err <= 1.0:
            t += sgn * h
            x = x8
            ts.append(t)
            xs.append(x.copy())
            nacc += 1
        else:
            nrej += 1
        # error of the 7th-order estimate ~ h^8
        h *= min(4.0, max(0.2, 0.9 * (1.0 / max(err, 1e-16)) ** (1 / 8)))
    return RKResult(np.array(ts), np.array(xs), nacc, nrej, 13 * (nacc + nrej))


# ------------------------------------------------- Adams-Bashforth-Moulton
def _solve_exact(M, b):
    """Gaussian elimination in Fractions (small Vandermonde systems)."""
    n = len(b)
    M = [list(r) + [b[i]] for i, r in enumerate(M)]
    for i in range(n):
        p = next(r for r in range(i, n) if M[r][i] != 0)
        M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i and M[r][i] != 0:
                q = M[r][i] / M[i][i]
                M[r] = [a - q * c for a, c in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def adams_coefficients(order: int):
    """Exact weights of the PECE pair of the given order p: Adams-Bashforth
    (p-1)-step predictor x_{n+1} = x_n + h sum_{j=0}^{p-2} b_j f_{n-j} (order
    p-1) and Adams-Moulton corrector x_{n+1} = x_n + h sum_{j=-1}^{p-2} a_j f_{n-j}
    (order p). Derived from exactness for f = s^m (s = (t - t_n)/h), so no
    tabulated values are involved."""
    k = order - 1
    if k < 1:
        raise ValueError("order >= 2")
    ab = _solve_exact([[Fr(-j) ** m for j in range(k)] for m in range(k)], [Fr(1, m + 1) for m in range(k)])
    am = _solve_exact([[Fr(-j) ** m for j in range(-1, k)] for m in range(k + 1)],
                      [Fr(1, m + 1) for m in range(k + 1)])
    return ab, am


def abm(f, t0, x0, tf, *, h, order=10):
    """Fixed-step Adams-Bashforth-Moulton PECE of the given order (2-13), two
    function evaluations per step; the first order-2 steps come from RKF7(8)
    with four substeps each. Suited to long smooth arcs (e.g. heliocentric
    cruise) where the step can stay fixed. abm_adaptive below has step and
    order control."""
    fun = f.f if hasattr(f, "f") else f
    ab, am = (np.array([float(c) for c in w]) for w in adams_coefficients(order))
    k = order - 1
    n = int(np.ceil(abs(tf - t0) / h - 1e-12))
    hs = (tf - t0) / n
    t = float(t0)
    x = np.array(x0, float)
    ts, xs = [t], [x.copy()]
    F = [fun(t, x)]                                 # F[-1] = f_n, F[-2] = f_{n-1}, ...
    nfev = 1
    for i in range(n):
        if len(F) < k:
            x = rkf78(fun, t, x, t + hs, fixed_steps=4).xf
            nfev += 52
        else:
            past = np.array(F[::-1][:k])            # f_n, f_{n-1}, ..., f_{n-k+1}
            xp = x + hs * (ab @ past)
            fp = fun(t + hs, xp)
            x = x + hs * (am[0] * fp + am[1:] @ past)
            nfev += 1
        t = t0 + (i + 1) * hs
        F.append(fun(t, x))
        nfev += 1
        F = F[-k:]
        ts.append(t)
        xs.append(x.copy())
    return RKResult(np.array(ts), np.array(xs), n, 0, nfev)


# ------------------------------- variable-step, variable-order Adams PECE
_GL = {}


def adams_weights(nodes):
    """Weights w_i = int_0^1 l_i(s) ds of the Lagrange basis on the given nodes
    (in units of the step, s = (t - t_n)/h, so t_n -> 0 and t_{n+1} -> 1).
    Integrated by Gauss-Legendre quadrature, exact for the degree len(nodes) - 1
    and stable for unequal spacing. For nodes 0, -1, ..., -(k-1) these are the
    Adams-Bashforth weights, for 1, 0, -1, ... the Adams-Moulton ones."""
    S = np.asarray(nodes, float)
    n = S.size
    g = n // 2 + 2
    if g not in _GL:
        x, w = np.polynomial.legendre.leggauss(g)
        _GL[g] = (0.5 * (x + 1.0), 0.5 * w)
    x, w = _GL[g]
    D = x[:, None] - S[None, :]
    W = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        W[i] = w @ np.prod(D[:, m], axis=1) / np.prod(S[i] - S[m])
    return W


@dataclass
class AdamsResult(RKResult):
    orders: np.ndarray = None          # order of the solution kept on each accepted step


def abm_adaptive(f, t0, x0, tf, *, rtol=1e-12, atol=1e-12, h0=None, max_order=12, max_steps=1_000_000):
    """Variable-step, variable-order Adams-Bashforth-Moulton PECE.

    With k stored values f_n, ..., f_{n-k+1} at their own (unequal) times, the
    predictor is the order-k Adams-Bashforth formula and the corrector the
    order-(k+1) Adams-Moulton formula on the same nodes plus t_{n+1}; weights
    come from adams_weights at every step (variable-coefficient form). The
    local error of the order-k method is estimated by the difference of the
    order-(k+1) and order-k correctors evaluated with the same predicted
    derivative, and the order-(k+1) value is kept (local extrapolation, as in
    rkf78). The next order is the one of k-1, k, k+1 whose error estimate
    allows the largest step; step ratios are held in [0.2, 2] and steps are
    left unchanged for ratios between 1 and 1.25. The method starts at
    order 1 from a step of sqrt(rtol) times the time scale |x|/|f|, so it is
    self-starting, and returns to order 1 after three rejections in a row.
    The state update uses compensated summation. Two evaluations per
    accepted step. Returns AdamsResult with the
    accepted points and the order used on each step."""
    fun = f.f if hasattr(f, "f") else f
    x = np.array(x0, float)
    t = float(t0)
    span = float(tf) - t
    ts, xs, orders = [t], [x.copy()], []
    if span == 0:
        return AdamsResult(np.array(ts), np.array(xs), 0, 0, 0, np.array(orders, int))
    sgn = np.sign(span)
    fn = np.asarray(fun(t, x), float)
    nfev = 1
    T, F = [t], [fn]                                # history, most recent last
    if h0:
        h = abs(h0)
    else:
        sc = atol + rtol * np.abs(x)
        d0, d1 = np.sqrt(np.mean((x / sc) ** 2)), np.sqrt(np.mean((fn / sc) ** 2))
        h = (0.5 * np.sqrt(rtol) * d0 / d1) if d0 > 1e-5 and d1 > 1e-5 else 1e-6 * abs(span)
    h = min(h, abs(span))
    k = 1
    nacc = nrej = fails = 0
    comp = np.zeros_like(x)

    def rms(e, xa, xb):
        return np.sqrt(np.mean((e / (atol + rtol * np.maximum(np.abs(xa), np.abs(xb)))) ** 2))

    while sgn * (tf - t) > 0:
        if nacc + nrej > max_steps:
            raise RuntimeError("abm_adaptive: step limit reached")
        last = h >= abs(tf - t) * (1 - 1e-12)
        if last:
            h = abs(tf - t)
        hs = sgn * h
        tp = np.array(T[::-1])                       # t_n, t_{n-1}, ...
        S = (tp - t) / hs                            # 0, -r1, -r2, ...
        Fp = np.array(F[::-1])
        k = min(k, len(T))
        xp = x + hs * (adams_weights(S[:k]) @ Fp[:k])
        fp = np.asarray(fun(t + hs, xp), float)
        nfev += 1

        def corr(q):                                 # order-q Adams-Moulton increment (q nodes incl. t_{n+1})
            w = adams_weights(np.r_[1.0, S[: q - 1]])
            return hs * (w[0] * fp + w[1:] @ Fp[: q - 1])
        dx = {q: corr(q) for q in range(max(1, k - 1), min(k + 2, len(T) + 1) + 1)}
        xc = {q: x + v for q, v in dx.items()}
        err = {q: rms(dx[q + 1] - dx[q], x, xc[q + 1]) for q in range(max(1, k - 1), k + 2) if q + 1 in xc}
        ek = err[k]
        # step factor for each candidate order q (error ~ h^(q+1))
        fac = {q: 0.9 * max(e, 1e-16) ** (-1.0 / (q + 1)) for q, e in err.items() if q <= max_order}
        if ek <= 1.0:
            t = float(tf) if last else t + hs
            # compensated (Kahan) update: the increment's low-order bits are carried to the next step
            inc = dx[k + 1] + comp
            xn = x + inc
            comp = inc - (xn - x)
            x = xn
            fn = np.asarray(fun(t, x), float)
            nfev += 1
            T.append(t)
            F.append(fn)
            del T[: -(max_order + 1)], F[: -(max_order + 1)]
            ts.append(t)
            xs.append(x.copy())
            orders.append(k + 1)
            nacc += 1
            fails = 0
            q = max(fac, key=fac.get)
            k = q if abs(q - k) <= 1 else k
            r = min(2.0, max(0.2, fac[k]))
            if 1.0 <= r < 1.25:
                r = 1.0
            h *= r
        else:
            nrej += 1
            fails += 1
            lower = {q: v for q, v in fac.items() if q <= k}
            k = 1 if fails >= 3 else max(lower, key=lower.get)
            h *= min(0.9, max(0.2, fac[k] if k in fac else 0.2))
    return AdamsResult(np.array(ts), np.array(xs), nacc, nrej, nfev, np.array(orders, int))
