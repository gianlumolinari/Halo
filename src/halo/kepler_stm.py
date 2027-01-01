"""Analytic universal-variable Kepler state transition matrix (elliptic,
parabolic, and hyperbolic) via exact differentiation of the Lagrange f, g
functions with Laguerre–Conway universal-anomaly root finding."""
from __future__ import annotations

import numpy as np


def _stumpff_all(psi: float) -> tuple[float, float, float, float, float]:
    """Return Stumpff functions (c1, c2, c3, c4, c5) without cancellation near 0."""
    if abs(psi) < 0.1:
        def _series(k: int) -> float:
            s = 0.0
            term = 1.0
            for j in range(1, k + 1):
                term /= j
            for j in range(8):
                s += term
                term *= -psi / ((k + 2 * j + 1) * (k + 2 * j + 2))
            return float(s)
        return _series(1), _series(2), _series(3), _series(4), _series(5)
    if psi > 0.0:
        sp = np.sqrt(psi)
        c2 = (1.0 - np.cos(sp)) / psi
        c3 = (sp - np.sin(sp)) / (sp**3)
    else:
        sp = np.sqrt(-psi)
        c2 = (np.cosh(sp) - 1.0) / (-psi)
        c3 = (np.sinh(sp) - sp) / (sp**3)
    c1 = 1.0 - psi * c3
    c4 = (0.5 - c2) / psi
    c5 = (1.0 / 6.0 - c3) / psi
    return float(c1), float(c2), float(c3), float(c4), float(c5)


def kepler_stm(r0, v0, dt: float, mu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate ``(r0, v0)`` over ``dt`` and return ``(r, v, Phi)`` (6×6 STM)."""
    r0 = np.asarray(r0, float).reshape(3)
    v0 = np.asarray(v0, float).reshape(3)
    dt = float(dt)
    if abs(dt) == 0.0:
        return r0.copy(), v0.copy(), np.eye(6)
    smu = np.sqrt(mu)
    r0m = float(np.linalg.norm(r0))
    v02 = float(np.dot(v0, v0))
    sigma0 = float(np.dot(r0, v0)) / smu
    alpha = 2.0 / r0m - v02 / mu  # 1/a

    if alpha > 1e-12:
        chi = smu * dt * alpha
    elif alpha < -1e-12:
        a = 1.0 / alpha
        sgn = np.sign(dt)
        arg = -2.0 * mu * alpha * dt / (np.dot(r0, v0) + sgn * np.sqrt(-mu * a) * (1.0 - r0m * alpha))
        chi = sgn * np.sqrt(-a) * np.log(max(abs(arg), 1e-12))
    else:
        h = np.linalg.norm(np.cross(r0, v0))
        p = max(h * h / mu, 1e-12 * r0m)                          # first guess only; 0 on a straight line through the centre
        s = 0.5 * np.arctan(1.0 / max(1e-15, 3.0 * np.sqrt(mu / p**3) * abs(dt)))
        w = np.arctan(np.tan(s) ** (1.0 / 3.0))
        chi = np.sign(dt) * np.sqrt(p) * 2.0 / np.tan(2.0 * w)

    rhs = smu * dt
    for _ in range(80):
        psi = alpha * chi * chi
        c1, c2, c3, _, _ = _stumpff_all(psi)
        u0 = 1.0 - psi * c2
        u1 = chi * c1
        u2 = chi * chi * c2
        u3 = chi * chi * chi * c3
        r_m = u2 + sigma0 * u1 + r0m * u0
        F = u3 + sigma0 * u2 + r0m * u1 - rhs
        if abs(F) <= 1e-15 * max(1.0, abs(rhs), r0m * abs(chi)):
            break
        Fp = r_m
        Fpp = (1.0 - r0m * alpha) * u1 + sigma0 * u0
        disc = max(0.0, 16.0 * Fp * Fp - 20.0 * F * Fpp)
        denom = Fp + np.copysign(np.sqrt(disc), Fp if Fp != 0.0 else 1.0)
        if abs(denom) < 1e-30:
            break
        dchi = -5.0 * F / denom
        chi += dchi
        if abs(dchi) <= 1e-15 * max(1.0, abs(chi)):
            break

    psi = alpha * chi * chi
    c1, c2, c3, c4, c5 = _stumpff_all(psi)
    u0 = 1.0 - psi * c2
    u1 = chi * c1
    u2 = chi**2 * c2
    u3 = chi**3 * c3
    u4 = chi**4 * c4
    u5 = chi**5 * c5
    r_m = u2 + sigma0 * u1 + r0m * u0

    f = 1.0 - u2 / r0m
    g = dt - u3 / smu
    fdot = -smu * u1 / (r_m * r0m)
    gdot = 1.0 - u2 / r_m
    r = f * r0 + g * v0
    v = fdot * r0 + gdot * v0

    # Exact partial derivatives of u_k = chi^k * c_k(alpha * chi^2):
    #   du_k/dchi = u_{k-1}, du_k/dalpha = 0.5 * (k * u_{k+2} - chi * u_{k+1})
    du1_da = 0.5 * (1.0 * u3 - chi * u2)
    du2_da = 0.5 * (2.0 * u4 - chi * u3)
    du3_da = 0.5 * (3.0 * u5 - chi * u4)
    du0_da = -u2 - alpha * du2_da

    da_dr0 = -2.0 * r0 / (r0m**3)
    da_dv0 = -2.0 * v0 / mu
    dr0m_dr0 = r0 / r0m
    dsig_dr0 = v0 / smu
    dsig_dv0 = r0 / smu

    dF_da = du3_da + sigma0 * du2_da + r0m * du1_da
    dchi_dr0 = -(dF_da * da_dr0 + u2 * dsig_dr0 + u1 * dr0m_dr0) / r_m
    dchi_dv0 = -(dF_da * da_dv0 + u2 * dsig_dv0) / r_m

    Du0_r0 = -alpha * u1 * dchi_dr0 + du0_da * da_dr0
    Du0_v0 = -alpha * u1 * dchi_dv0 + du0_da * da_dv0
    Du1_r0 = u0 * dchi_dr0 + du1_da * da_dr0
    Du1_v0 = u0 * dchi_dv0 + du1_da * da_dv0
    Du2_r0 = u1 * dchi_dr0 + du2_da * da_dr0
    Du2_v0 = u1 * dchi_dv0 + du2_da * da_dv0
    Du3_r0 = u2 * dchi_dr0 + du3_da * da_dr0
    Du3_v0 = u2 * dchi_dv0 + du3_da * da_dv0
    Drm_r0 = Du2_r0 + dsig_dr0 * u1 + sigma0 * Du1_r0 + dr0m_dr0 * u0 + r0m * Du0_r0
    Drm_v0 = Du2_v0 + dsig_dv0 * u1 + sigma0 * Du1_v0 + r0m * Du0_v0

    df_r0 = -Du2_r0 / r0m + (u2 / r0m**2) * dr0m_dr0
    df_v0 = -Du2_v0 / r0m
    dg_r0 = -Du3_r0 / smu
    dg_v0 = -Du3_v0 / smu
    dfdot_r0 = -smu * (Du1_r0 / (r_m * r0m) - u1 * (Drm_r0 / (r_m**2 * r0m) + dr0m_dr0 / (r_m * r0m**2)))
    dfdot_v0 = -smu * (Du1_v0 / (r_m * r0m) - u1 * Drm_v0 / (r_m**2 * r0m))
    dgdot_r0 = -Du2_r0 / r_m + (u2 / r_m**2) * Drm_r0
    dgdot_v0 = -Du2_v0 / r_m + (u2 / r_m**2) * Drm_v0

    I3 = np.eye(3)
    Phi = np.empty((6, 6))
    Phi[:3, :3] = f * I3 + np.outer(r0, df_r0) + np.outer(v0, dg_r0)
    Phi[:3, 3:] = g * I3 + np.outer(r0, df_v0) + np.outer(v0, dg_v0)
    Phi[3:, :3] = fdot * I3 + np.outer(r0, dfdot_r0) + np.outer(v0, dgdot_r0)
    Phi[3:, 3:] = gdot * I3 + np.outer(r0, dfdot_v0) + np.outer(v0, dgdot_v0)
    return r, v, Phi
