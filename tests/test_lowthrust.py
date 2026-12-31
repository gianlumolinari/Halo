"""Sims-Flanagan low-thrust leg."""
import numpy as np
import pytest

from halo import constants as C
from halo.lowthrust import SimsFlanaganLeg, Spacecraft
from halo.mga import jpl_lp_state
from halo.propagate import kepler


def _leg(N):
    t0, t1 = 1000.0, 1450.0
    r0, v0 = jpl_lp_state("earth", t0)
    r1, v1 = jpl_lp_state("mars", t1)
    return SimsFlanaganLeg(t0 * 86400, np.r_[r0, v0], 1500.0, t1 * 86400, np.r_[r1, v1], Spacecraft(1500.0, 0.5, 3000.0),
                           nseg=N, mu=C.GM["SUN"])


def test_zero_thrust_mismatch_is_kepler():
    leg = _leg(10)
    mm = leg.mismatch(np.zeros((10, 3)), 1500.0)
    T = leg.t1 - leg.t0
    a, va = kepler(leg.x0[:3], leg.x0[3:], T / 2, leg.mu)
    b, vb = kepler(leg.x1[:3], leg.x1[3:], -T / 2, leg.mu)
    assert np.abs(mm[:3] - (a[0] - b[0])).max() < 1e-3 and abs(mm[6]) < 1e-12


@pytest.mark.slow
def test_sims_flanagan_converges_and_approaches_continuous_thrust():
    from scipy.integrate import solve_ivp
    misses = []
    for N in (10, 20):
        leg = _leg(N)
        res = leg.solve(maxiter=500)
        assert res["success"] and 1100 < res["m_final"] < 1300
        u, dt, sc = res["throttles"], leg.dt, leg.sc

        def f(t, y):
            k = min(int((t - leg.t0) // dt), N - 1)
            a = -leg.mu * y[:3] / np.linalg.norm(y[:3]) ** 3 + u[k] * sc.thrust / y[6] / 1000.0
            return np.r_[y[3:6], a, -np.linalg.norm(u[k]) * sc.thrust / (sc.isp * 9.80665)]
        sol = solve_ivp(f, (leg.t0, leg.t1), np.r_[leg.x0, leg.m0], method="DOP853", rtol=1e-11, atol=1e-6,
                        max_step=dt / 4)
        misses.append(np.linalg.norm(sol.y[:3, -1] - leg.x1[:3]))
    assert misses[1] < 0.4 * misses[0]          # discretisation error shrinks with N


def test_leg_as_trajectory():
    leg = _leg(8)
    u = np.zeros((8, 3))
    u[:, 0] = 0.3
    tr = leg.to_trajectory(u, 1400.0)
    assert len(tr.segments) == 16 and tr.is_chain()
    m, expected = 1500.0, 0.0
    for _ in range(4):                         # impulse capacity grows as the mass drops
        dv = 0.3 * leg._dvmax(m)
        expected += dv
        m *= np.exp(-dv / leg.sc.veff)
    m = 1400.0
    for _ in range(4):                         # the second half is counted back from the final mass
        dv = 0.3 * leg._dvmax(m)
        expected += dv
        m *= np.exp(dv / leg.sc.veff)
    assert abs(tr.total_dv() - expected) < 1e-9


@pytest.mark.parametrize("n", [7, 10])
def test_trajectory_of_a_solved_leg_reaches_the_target(n):
    leg = _leg(n)
    r = leg.solve()
    assert r["success"]
    tr = leg.to_trajectory(r["throttles"], r["m_final"])
    end = tr.segments[-1].xf
    assert np.linalg.norm(end[:3] - leg.x1[:3]) < 100.0 and np.linalg.norm(end[3:] - leg.x1[3:]) < 1e-4


@pytest.mark.slow
def test_mga_lt_single_leg_free_epochs():
    pytest.importorskip("cyipopt")
    from halo import spice
    from halo.lowthrust import MGALowThrust
    t0 = float(spice.et_to_mjd2000(spice.utc2et("2028-06-01")))
    p = MGALowThrust(["EARTH", "MARS"], (t0 - 200, t0 + 200), [(200, 600)], Spacecraft(1500.0, 0.5, 3000.0),
                     nseg=12, vinf_max=2.0)
    r = p.solve(p.guess(t0, [400.0]), maxiter=2000)
    assert r["feasible"] and r["vinf_dep"] <= 2.0 + 1e-6
    assert 1150 < r["m_final"] < 1500
    # certified: polar throttles (smooth mass flow) from the Cartesian result;
    # IPOPT ends at a KKT point (1295 kg from the last iterate of the 28 Nov
    # finite-difference solver, 1325.26 kg here)
    rc = p.solve_certified(p.guess(t0, [400.0]), maxiter=2000)
    assert rc["certified"] and rc["m_final"] > 1324.0
    zc = rc["z_cartesian"]
    assert np.abs(p.eq(zc)).max() < 1e-6 and p.ineq(zc).min() > -1e-6


@pytest.mark.slow
def test_mga_lt_with_venus_flyby_seeded_from_ballistic_mga():
    pytest.importorskip("cyipopt")
    from halo import spice
    from halo.lowthrust import MGALowThrust
    from halo.mga import MGAProblem
    from halo.optimise import optimise
    t0 = float(spice.et_to_mjd2000(spice.utc2et("2028-06-01")))
    mga = MGAProblem(["EARTH", "VENUS", "MARS"], t0=(t0 - 200, t0 + 200), tof=[(100, 400), (150, 600)],
                     encoding="mga", arrival="rendezvous", vinf_free=2.0, slot=7)
    ro = optimise(mga, "jde", gens=400, seed=0)
    p = MGALowThrust(["EARTH", "VENUS", "MARS"], (t0 - 200, t0 + 200), [(100, 400), (150, 600)],
                     Spacecraft(1500.0, 0.5, 3000.0), nseg=10, vinf_max=2.0)
    r = p.solve_certified(p.guess_from_mga(mga, ro.x), maxiter=3000)
    # Certified KKT optimum: 1163.75 kg with analytic kepler_stm + IPOPT 3.14.20
    # (same basin as the 29 Nov 1163 kg result; an earlier DOP853 STM run reached a 1190.35 kg basin)
    assert r["certified"] and r["m_final"] > 1150
    # unpowered flyby: |v_inf in| = |v_inf out| and the turn is reachable
    zc = r["z_cartesian"]
    assert np.abs(p.eq(zc)).max() < 1e-6 and p.ineq(zc).min() > -1e-6


def test_sims_flanagan_jacobians_match_finite_differences():
    """Exact leg Jacobian (Kepler STMs through the impulse/mass chain) and the
    MGA-LT constraint Jacobians, Cartesian and polar throttles, against central
    differences."""
    from halo import spice
    from halo.lowthrust import MGALowThrust, SimsFlanaganLeg
    t0 = spice.utc2et("2028-06-01")
    t1 = t0 + 400 * 86400
    x0 = spice.state("EARTH", t0, "SUN", "ECLIPJ2000") + np.r_[0, 0, 0, 1.0, 0.5, 0.2]
    x1 = spice.state("MARS", t1, "SUN", "ECLIPJ2000")
    n = 11
    leg = SimsFlanaganLeg(t0, x0, 1500.0, t1, x1, Spacecraft(1500.0, 0.5, 3000.0), n)
    rng = np.random.default_rng(0)
    u = rng.uniform(-0.6, 0.6, (n, 3))
    F, J = leg.mismatch_jacobian(u, 1300.0)
    assert np.abs(F - leg.mismatch(u, 1300.0)).max() < 1e-6

    def Fz(z):
        L_ = SimsFlanaganLeg(t0, z[0:6], z[6], t0 + n * z[-1], z[7:13], leg.sc, n)
        return L_.mismatch(z[14:14 + 3 * n].reshape(n, 3), z[13])
    z = np.r_[x0, 1500.0, x1, 1300.0, u.ravel(), leg.dt]
    Jfd = np.zeros_like(J)
    for j in range(z.size):
        h = 1.0 if j == z.size - 1 else 1e-6 * max(1.0, abs(z[j]))
        e = np.zeros(z.size)
        e[j] = h
        Jfd[:, j] = (Fz(z + e) - Fz(z - e)) / (2 * h)
    assert (np.abs(J - Jfd) / (np.abs(Jfd).max(axis=1, keepdims=True) + 1e-30)).max() < 1e-6
    tm = float(spice.et_to_mjd2000(t0))
    for smooth in (False, True):
        p = MGALowThrust(["EARTH", "VENUS", "MARS"], (tm - 200, tm + 200), [(100, 400), (150, 600)], leg.sc, nseg=6,
                         vinf_max=2.0, smooth_mass=smooth)
        S = p._slices()
        z = p.guess(tm, [200.0, 350.0])
        z[S["u"]] = rng.uniform(-0.8, 0.8, S["u"].stop - S["u"].start)
        z[S["tau"]] = rng.uniform(0.2, 0.9, S["tau"].stop - S["tau"].start)
        z[S["vfb"]] += rng.normal(size=6) * 0.3
        Je, Ji = p.eq_jac(z), p.ineq_jac(z)
        Efd, Ifd = np.zeros_like(Je), np.zeros_like(Ji)
        for j in range(z.size):
            h = 1e-6 * max(1.0, abs(z[j]))
            e = np.zeros(z.size)
            e[j] = h
            Efd[:, j] = (p.eq(z + e) - p.eq(z - e)) / (2 * h)
            Ifd[:, j] = (p.ineq(z + e) - p.ineq(z - e)) / (2 * h)
        assert (np.abs(Je - Efd) / (np.abs(Efd).max(axis=1, keepdims=True) + 1e-30)).max() < 1e-5
        assert np.abs(Ji - Ifd).max() < 1e-6
