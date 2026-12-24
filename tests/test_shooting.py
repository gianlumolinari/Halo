"""M4 validation: frames, ephemeris propagation against SPICE states, the
multiple-shooting corrector and the CR3BP -> ephemeris transition."""
import json
from pathlib import Path

import numpy as np
import pytest

from halo import constants as C
from halo import cr3bp, spice
from halo.models import CR3BP, EphemerisNBody
from halo.propagate import propagate
from halo.shooting import MultipleShooting, ephemeris_to_synodic, patch_points, transition

EM = CR3BP.system("earth-moon")
CAT = json.loads((Path(__file__).parent / "data" / "jpl_periodic_subset.json").read_text(encoding="utf-8"))
ET0 = 849700000.0      # 2026-12-04


def test_synodic_frame_roundtrip_and_moon_position():
    X = spice.state("MOON", ET0, "EARTH", "J2000") * 1.3 + 100
    xs = spice.inertial_to_synodic(X, ET0)
    assert np.abs(spice.synodic_to_inertial(xs, ET0) - X).max() < 1e-9
    moon = spice.inertial_to_synodic(spice.state("MOON", ET0, "EARTH", "J2000"), ET0)
    mu = C.GM["MOON"] / (C.GM["MOON"] + C.GM["EARTH"])
    assert np.allclose(moon, [1 - mu, 0, 0, 0, 0, 0], atol=1e-8)


def test_moon_as_test_particle_matches_de440():
    pert = ("SUN", "VENUS", "MARS", "JUPITER", "SATURN")
    gm = {b: C.GM.get(b + "_BARYCENTER", C.GM[b]) for b in pert}
    gm["EARTH"] = C.GM["EARTH"] + C.GM["MOON"]
    eph = EphemerisNBody(center="EARTH", bodies=pert, et_ref=ET0, lstar=384400.0, span=(-2, 32), gm=gm, slot=6)
    x0 = eph.from_dim(spice.state("MOON", ET0, "EARTH", "J2000"))
    s = propagate(eph, x0, 0.0, eph.tau(ET0 + 30 * 86400))
    err = np.linalg.norm(eph.to_dim(s.xf)[:3] - spice.state("MOON", ET0 + 30 * 86400, "EARTH", "J2000")[:3])
    assert err < 5.0      # km after 30 days; remainder: Earth J2, lunar figure, relativity
    # dropping the indirect term would give errors of order 1e4 km


def test_juice_coast_arc_error_is_the_omitted_srp():
    k = spice.KERNEL_DIR / "juice_orbc_000115_230414_310721_v01.bsp"
    if not k.exists():
        pytest.skip("JUICE kernel not available")
    spice.load(k.name)
    et = spice.utc2et("2024-12-01T00:00:00")
    pl = ("MERCURY", "VENUS", "EARTH", "MOON", "MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE")
    gm = {b: C.GM.get(b + "_BARYCENTER", C.GM[b]) if b in ("MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE") else C.GM[b] for b in pl}
    gm["SUN"] = C.GM["SUN"]
    errs = {}
    # k = a_srp(1 AU) AU^2 [km^3/s^2]. 8.4e5 corresponds to the radial residual
    # acceleration measured against the kernel on this arc (3.7e-8 m/s^2 at
    # 1 AU, i.e. Cr A/m ~ 0.008 m^2/kg); it is outward and scales as 1/r^2.
    for srp in (0.0, 8.4e5):
        eph = EphemerisNBody(center="SUN", bodies=pl, et_ref=et, lstar=C.AU, span=(-2, 32), seg_days=4,
                             gm=gm, srp_k=srp, slot=7)
        x0 = eph.from_dim(spice.state("-28", et, "SUN", "J2000"))
        e = []
        for d in (10, 20):
            s = propagate(eph, x0, 0.0, eph.tau(et + d * 86400))
            e.append(np.linalg.norm(eph.to_dim(s.xf)[:3] - spice.state("-28", et + d * 86400, "SUN", "J2000")[:3]))
        errs[srp] = e
    # point masses only: quadratic growth from a near-constant unmodelled acceleration
    e10, e20 = errs[0.0]
    assert 3.0 < e20 / e10 < 5.0 and e20 < 500
    # a cannonball SRP of the right size removes most of it
    assert errs[8.4e5][1] < 0.1 * e20


def test_multiple_shooting_recovers_periodic_orbit():
    v = [float(s) for s in CAT["halo-1-N"]["data"][10]]
    x0, T = np.array(v[:6]), v[7]
    xs, ts, Ts = patch_points(EM, x0, 0.0, T, 6)
    xs = xs + 1e-5 * np.random.default_rng(0).normal(size=xs.shape)     # perturb the guess
    ms = MultipleShooting(EM, xs, ts, Ts, periodic=True, free_epochs=False)
    r = ms.solve(tol=1e-11)
    assert r.converged and r.total_dv < 1e-10
    po = cr3bp.PeriodicOrbit(EM, r.states[0], r.durations.sum())
    assert po.periodicity_error() < 1e-9
    # min-norm Newton lands on a nearby family member
    assert abs(po.jacobi - EM.jacobi(x0)) < 1e-3


def test_min_dv_mode_with_a_free_impulse():
    # two arcs of a Lyapunov orbit with a gap: allowing Delta-v at the middle
    # node, min-dv must close the position gap and drive the impulse to ~0
    v = [float(s) for s in CAT["lyapunov-1-None"]["data"][3]]
    xs, ts, Ts = patch_points(EM, np.array(v[:6]), 0.0, v[7], 2)
    xs[1, 4] += 1e-4
    ms = MultipleShooting(EM, xs, ts, Ts, dv_nodes=[1], periodic=True, free_epochs=False)
    r = ms.solve("min-dv", maxiter=60)
    assert r.residuals[-1] < 1e-8 and r.total_dv < 1e-6


def test_nrho_transition_to_ephemeris_is_natural():
    v = [float(s) for s in CAT["nrho-L2S-6.56d"]["data"][0]]
    po = cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])
    r = transition(EM, po.x0, po.period, 6, ET0, bodies=("MOON", "SUN"), patches_per_rev=10)
    assert r.converged and r.residuals[-1] < 1e-9
    assert r.dv.max() * r.model.vstar < 1e-9            # km/s: no impulses needed
    # the ephemeris orbit stays near the CR3BP baseline (rotating frame)
    syn = ephemeris_to_synodic(r.model, r.states, r.epochs)
    dev = np.linalg.norm(syn[:, :3] - r.info["cr3bp_states"][:, :3], axis=1) * EM.lstar
    assert dev.max() < 2.0e4


def test_homotopy_and_epoch_scan():
    from halo.shooting import epoch_scan
    v = [float(s) for s in CAT["nrho-L2S-6.56d"]["data"][0]]
    po = cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])
    # Sun switched on gradually: eps = 0 (Earth-Moon point masses only) -> 1
    r = transition(EM, po.x0, po.period, 4, ET0, bodies=("MOON", "SUN"), patches_per_rev=10,
                   homotopy=[0.0, 0.5, 1.0])  # 10 patches per rev: 8 is too coarse through perilune
    assert r.converged and r.model.eps == 1.0
    scan = epoch_scan(EM, po.x0, po.period, 3, [ET0, ET0 + 7 * 86400], bodies=("MOON", "SUN"), patches_per_rev=10)
    assert all(s["converged"] for s in scan)


def test_heteroclinic_connection_moves_to_ephemeris_model():
    from halo.propagate import section
    from halo.shooting import transition_path
    a = cr3bp.lyapunov_family(EM, "L1", n=30).at_jacobi(3.15)
    b = cr3bp.lyapunov_family(EM, "L2", n=30).at_jacobi(3.15)
    sec = section(0, 1 - EM.mu, 0, terminal=1)
    Wu = cr3bp.manifold(a, stable=False, branch=-1, n=300, eps_km=30, t_max=8, events=[sec])
    Ws = cr3bp.manifold(b, stable=True, branch=-1, n=300, eps_km=30, t_max=8, events=[sec])
    c = cr3bp.heteroclinic(Wu, Ws)[1]
    sa = cr3bp._seed(a, c.tau_a, False, c.eps, c.sign_a)
    r = transition_path(EM, [(sa, 0.0, c.t_a), (c.x_patch_b, c.t_a, c.t_a - c.t_b)], ET0)
    assert r.converged and r.residuals[-1] < 1e-9 and r.dv.max() * r.model.vstar < 1e-9
    syn = ephemeris_to_synodic(r.model, r.states, r.epochs)
    assert np.linalg.norm(syn[:, :3] - r.info["cr3bp_states"][:-1, :3], axis=1).max() * EM.lstar < 3e4


def test_residual_jacobian_matches_finite_differences_with_free_epochs():
    """Every block of DF, including the epoch column of a pinned final position
    (missing before 29 Nov 2026), against central differences."""
    eph = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), et_ref=ET0, span=(-5.0, 20.0), slot=6)
    x0 = eph.from_dim(np.array([4.0e5, 1.0e4, 2.0e4, 0.0, 0.9, 0.1]))
    ts = np.array([0.0, 1.0, 2.0])
    sol = propagate(eph, x0, 0.0, 3.0, t_eval=np.r_[ts, 3.0])
    xs = sol.x[:3] * (1 + 1e-4)
    ms = MultipleShooting(eph, xs, ts, np.ones(3), free_epochs=True, dv_nodes=[1], fix_first="position",
                          fix_last="position", last_target=sol.x[3], last_epoch=3.0, rtol=1e-13, atol=1e-14)
    X = ms.pack(ms.x0, ms.T0, ms.t0)
    _, J, _ = ms.residual(X)
    J = J.toarray()
    Jfd = np.zeros_like(J)
    for j in range(X.size):
        h = 1e-6 * max(1.0, abs(X[j]))
        e = np.zeros(X.size)
        e[j] = h
        Jfd[:, j] = (ms.residual(X + e, want_jac=False)[0] - ms.residual(X - e, want_jac=False)[0]) / (2 * h)
    assert np.abs(J - Jfd).max() < 1e-6 * max(1.0, np.abs(Jfd).max())
    it = 7 * ms.N + ms.N - 1                          # epoch of the last arc
    assert np.abs(J[-4:-1, it]).max() > 1e-3          # final-position rows depend on it
