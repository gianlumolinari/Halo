"""State-transition matrix of the two-body problem and propagation with a change of centre."""
from __future__ import annotations

import numpy as np
import pytest

from halo import kepler_stm, time as mdtime


def test_analytic_kepler_stm_vs_finite_diff_and_symplectic():
    mu = 398600.4418
    J_symp = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
    cases = [
        ("elliptic", np.array([7000.0, 1200.0, -500.0, -1.2, 7.6, 2.1]), 2400.0),
        ("eccentric", np.array([6678.0, 0.0, 0.0, 0.0, 10.1, 0.5]), 15000.0),
        ("hyperbolic", np.array([6800.0, 0.0, 0.0, 0.0, 12.2, 0.3]), 1800.0),
        ("near_parabolic", np.array([7000.0, 0.0, 0.0, 0.0, np.sqrt(2 * mu / 7000.0) + 1e-6, 0.0]), 900.0),
        ("backward", np.array([7000.0, 1200.0, -500.0, -1.2, 7.6, 2.1]), -1800.0),
    ]
    for label, x0, dt in cases:
        r, v, Phi = kepler_stm.kepler_stm(x0[:3], x0[3:], dt, mu)
        # Symplecticity: Phi^T J Phi = J
        assert np.allclose(Phi.T @ J_symp @ Phi, J_symp, atol=1e-10), f"{label} symplectic"
        assert np.linalg.det(Phi) == pytest.approx(1.0, abs=1e-10), label
        # Central finite difference
        J_fd = np.empty((6, 6))
        for j in range(6):
            h = 1e-4 if j < 3 else 1e-7
            xp = x0.copy(); xp[j] += h
            xm = x0.copy(); xm[j] -= h
            rp, vp, _ = kepler_stm.kepler_stm(xp[:3], xp[3:], dt, mu)
            rm, vm, _ = kepler_stm.kepler_stm(xm[:3], xm[3:], dt, mu)
            J_fd[:, j] = (np.r_[rp, vp] - np.r_[rm, vm]) / (2.0 * h)
        assert np.allclose(Phi, J_fd, rtol=1e-6, atol=1e-7), label


def test_soi_switched_propagate():
    from halo.refine import soi_switched_propagate
    et0 = mdtime.Epoch.parse("2028-10-01T00:00:00 UTC").et
    x_leo = np.array([7000.0, 0.0, 0.0, 0.0, 7.55, 0.0])
    segs = soi_switched_propagate(x_leo, et0, et0 + 3600.0, center0="EARTH")
    assert len(segs) == 1 and segs[0]["center"] == "EARTH"
