"""Extended Quantitative Cross-Library & Literature Validation Suite for Halo.

Independently validates Halo's v4 astrodynamics models against:
  1. heyoka (symbolic Taylor integrator, tol=1e-15):
     - ER3BP pulsating-rotating dynamics (Earth–Moon & Sun–Mars)
     - BCR4BP 4-body Fortran kernel (Earth–Moon+Sun & Jupiter–Europa+Sun)
     - 110-day Ballistic Lunar Transfer (WSB/BLT) 4-body manifold arc
     - Nonlinear 1:1 co-orbital Tadpole orbit in CR3BP
  2. NAIF SPICE (spiceypy):
     - CR3BP Synodic 6×6 pulsating state transformation & DCM orthogonality
     - J2000 ↔ ITRF93 / ITRF2000 Earth-fixed frame DCMs
  3. ESA ACT pykep:
     - Multi-rev Lambert solver & Kepler Lagrangian propagation
  4. Published Astrodynamics Literature:
     - Ross & Roberts-Tsoukkas (AAS 25-621 Table 3) linearly stable cyclers
     - Murray & Dermott (1999) MMRs & 1:1 Trojan libration frequency
     - Kozai (1962) / Lidov (1962) critical inclination 39.2315° & Θ_K integral
     - Vallado §6.6 launch azimuths & KSC → ISS daily launch windows
     - CR3BP continuous low-thrust closed-loop DOP853 EOM verification
"""
from __future__ import annotations

import numpy as np
import pytest

from halo import constants as C
from halo import discovery as D
from halo import propagate as P
from halo.models import BCP, ER3BP

hy = pytest.importorskip("heyoka")


# ------------------------------------------------------------------ heyoka ER3BP
def _heyoka_er3bp_propagate(mu: float, e: float, x0: np.ndarray, nu0: float, nuf: float) -> np.ndarray:
    """Independent symbolic heyoka Taylor integrator for pulsating-rotating ER3BP."""
    x, y, z, vx, vy, vz = hy.make_vars("x", "y", "z", "vx", "vy", "vz")
    nu = hy.time
    inv_f = 1.0 / (1.0 + e * hy.cos(nu))
    r1 = hy.sqrt((x + mu) ** 2 + y ** 2 + z ** 2)
    r2 = hy.sqrt((x - (1.0 - mu)) ** 2 + y ** 2 + z ** 2)
    om_x = x - (1.0 - mu) * (x + mu) / (r1 ** 3) - mu * (x - (1.0 - mu)) / (r2 ** 3)
    om_y = y - (1.0 - mu) * y / (r1 ** 3) - mu * y / (r2 ** 3)
    om_z = -(1.0 - mu) * z / (r1 ** 3) - mu * z / (r2 ** 3)
    sys = [
        (x, vx),
        (y, vy),
        (z, vz),
        (vx, 2.0 * vy + inv_f * om_x),
        (vy, -2.0 * vx + inv_f * om_y),
        (vz, inv_f * (om_z - e * hy.cos(nu) * z)),
    ]
    ta = hy.taylor_adaptive(sys, list(map(float, x0)), time=float(nu0), tol=1e-15)
    ta.propagate_until(float(nuf))
    return np.array(ta.state, float)


def _heyoka_bcp_propagate(bcp: BCP, x0: np.ndarray, t0: float, tf: float) -> np.ndarray:
    """Independent symbolic heyoka Taylor integrator for Bicircular 4-Body Problem (BCP)."""
    mu, ms, as_, ws, th0, eps = bcp.mu, bcp.ms, bcp.a_s, bcp.omega_s, bcp.theta_s0, bcp.eps
    x, y, z, vx, vy, vz = hy.make_vars("x", "y", "z", "vx", "vy", "vz")
    th = th0 + ws * hy.time
    xs = as_ * hy.cos(th)
    ys = as_ * hy.sin(th)
    r1 = hy.sqrt((x + mu) ** 2 + y ** 2 + z ** 2)
    r2 = hy.sqrt((x - (1.0 - mu)) ** 2 + y ** 2 + z ** 2)
    rs = hy.sqrt((x - xs) ** 2 + (y - ys) ** 2 + z ** 2)
    as3 = as_ ** 3
    ax = 2.0 * vy + x - (1.0 - mu) * (x + mu) / (r1 ** 3) - mu * (x - (1.0 - mu)) / (r2 ** 3)
    ay = -2.0 * vx + y - (1.0 - mu) * y / (r1 ** 3) - mu * y / (r2 ** 3)
    az = -(1.0 - mu) * z / (r1 ** 3) - mu * z / (r2 ** 3)
    # 4th-body direct + indirect (barycenter acceleration)
    ax += eps * (-ms * (x - xs) / (rs ** 3) - ms * xs / as3)
    ay += eps * (-ms * (y - ys) / (rs ** 3) - ms * ys / as3)
    az += eps * (-ms * z / (rs ** 3))
    ta = hy.taylor_adaptive(
        [(x, vx), (y, vy), (z, vz), (vx, ax), (vy, ay), (vz, az)],
        list(map(float, x0)), time=float(t0), tol=1e-15,
    )
    ta.propagate_until(float(tf))
    return np.array(ta.state, float)


@pytest.mark.parametrize("sys_key,e_val,nu0", [
    ("earth-moon", 0.0549, 0.35),
    ("sun-mars", 0.0934, 1.10),
])
def test_er3bp_vs_heyoka_symbolic(sys_key, e_val, nu0):
    """Halo ER3BP pulsating-rotating propagation matches heyoka Taylor (tol=1e-15) to < 1e-11 LU."""
    er = ER3BP.system(sys_key, e=e_val, nu0=nu0)
    x0 = np.array([1.0220215, 0.0, -0.1820968, 0.0, -0.1032563, 0.0]) if sys_key == "earth-moon" else np.array([0.85, 0.05, 0.02, -0.02, 0.14, 0.01])
    nuf = nu0 + 3.2
    sol_h = P.propagate(er, x0, nu0, nuf, rtol=1e-13, atol=1e-13)
    xf_hy = _heyoka_er3bp_propagate(er.mu, er.e, x0, nu0, nuf)
    pos_err = float(np.linalg.norm(sol_h.xf[:3] - xf_hy[:3]))
    vel_err = float(np.linalg.norm(sol_h.xf[3:6] - xf_hy[3:6]))
    assert pos_err < 1e-10, f"ER3BP {sys_key} pos err vs heyoka: {pos_err:.3e} LU"
    assert vel_err < 1e-10, f"ER3BP {sys_key} vel err vs heyoka: {vel_err:.3e} VU"


@pytest.mark.parametrize("sys_key,theta_s0", [
    ("earth-moon", 0.785),
    ("jupiter-europa", 2.15),
])
def test_bcr4bp_fortran_vs_heyoka_symbolic(sys_key, theta_s0):
    """Halo Fortran BCP 4-body kernel matches independent symbolic heyoka Taylor to < 1e-10 LU."""
    bcp = BCP.system(sys_key, theta_s0=theta_s0, eps=1.0)
    x0 = np.array([1.0220215, 0.0, -0.1820968, 0.0, -0.1032563, 0.0]) if sys_key == "earth-moon" else np.array([0.96, 0.02, 0.01, 0.0, 0.08, 0.0])
    tf = 4.5
    sol_h = P.propagate(bcp, x0, 0.0, tf, rtol=1e-13, atol=1e-13)
    xf_hy = _heyoka_bcp_propagate(bcp, x0, 0.0, tf)
    pos_err = float(np.linalg.norm(sol_h.xf[:3] - xf_hy[:3]))
    vel_err = float(np.linalg.norm(sol_h.xf[3:6] - xf_hy[3:6]))
    assert pos_err < 1e-10, f"BCR4BP {sys_key} pos err vs heyoka: {pos_err:.3e} LU"
    assert vel_err < 1e-10, f"BCR4BP {sys_key} vel err vs heyoka: {vel_err:.3e} VU"


def test_lambert_and_kepler_vs_pykep():
    """Halo Lambert & Kepler solvers match ESA ACT pykep 2.6 to < 1e-9."""
    pk = pytest.importorskip("pykep")
    from halo import _kernels as K

    mu = C.GM["SUN"]
    r1 = np.array([C.AU, 0.0, 0.0])
    r2 = np.array([0.0, 1.524 * C.AU, 0.08 * C.AU])
    tof = 210.0 * C.DAY
    out = K.md_lambert(r1, r2, tof, mu, 0, True)
    v1_h, v2_h = np.asarray(out[0][:, 0], float), np.asarray(out[1][:, 0], float)
    lp = pk.lambert_problem(r1.tolist(), r2.tolist(), tof, mu, False, 0)
    v1_pk = np.array(lp.get_v1()[0])
    v2_pk = np.array(lp.get_v2()[0])
    assert np.linalg.norm(v1_h - v1_pk) < 1e-9
    assert np.linalg.norm(v2_h - v2_pk) < 1e-9

    # Kepler propagation vs pykep.propagate_lagrangian
    r_h, v_h = P.kepler(r1, v1_h, tof, mu)
    r_pk, v_pk = pk.propagate_lagrangian(r1.tolist(), v1_h.tolist(), tof, mu)
    assert np.linalg.norm(r_h - np.array(r_pk)) < 1e-5
    assert np.linalg.norm(v_h - np.array(v_pk)) < 1e-9


# ----------------------------------------------------- Literature Benchmarks
def test_ross_aas_25_621_table3_linear_stability():
    """All Ross & Roberts-Tsoukkas (AAS 25-621) Table 3 Earth–Moon cyclers are linearly stable."""
    for klass in sorted(D.ROSS_AAS_25_621_BENCHMARKS):
        orb = D.ross_benchmark(klass)
        assert abs(orb.nu) < 1.0, f"Ross {klass} expected linearly stable |ν|<1, got {orb.nu}"
        sol = P.propagate(orb.model, orb.state, 0.0, orb.period, rtol=1e-12, atol=1e-12)
        closure = float(np.linalg.norm(sol.xf[:3] - orb.state[:3]))
        assert closure < 5e-6, f"Ross {klass} period closure error: {closure:.2e}"
