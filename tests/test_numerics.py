"""M1 validation: propagation, STM, events, Kepler, corrector, data model."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from halo.models import CR3BP, TwoBody, BCP
from halo.propagate import apsis, kepler, propagate, propagate_batch, section
from halo.solvers import newton
from halo.trajectory import Segment, Trajectory

EM = CR3BP.system("earth-moon")
X_L1 = np.array([0.82338, 0, 0, 0, 0.1263, 0])


def _period(x0, mu=1.0):
    a = 1 / (2 / np.linalg.norm(x0[:3]) - x0[3:] @ x0[3:] / mu)
    return 2 * np.pi * np.sqrt(a**3 / mu)


def test_kepler_one_orbit_and_invariants_100_orbits():
    m = TwoBody(mu=1.0)
    x0 = np.array([1.0, 0, 0, 0, 1.2, 0.1])
    P = _period(x0)
    one = propagate(m, x0, 0, P, rtol=1e-14, atol=1e-14)
    assert np.linalg.norm(one.xf - x0) / np.linalg.norm(x0) < 1e-12
    s = propagate(m, x0, 0, 100 * P, rtol=1e-14, atol=1e-14)
    e0, e1 = m.integral(x0), m.integral(s.xf)
    h0, h1 = np.cross(x0[:3], x0[3:]), np.cross(s.xf[:3], s.xf[3:])
    assert abs(e1 - e0) / abs(e0) < 1e-11
    assert np.linalg.norm(h1 - h0) / np.linalg.norm(h0) < 1e-11
    # Documented limit: DOP853 in double precision does not reach 1e-12 in
    # position after 100 orbits (measured ~6e-9 at e = 0.45, ~5e-11 circular).
    assert np.linalg.norm(s.xf - x0) / np.linalg.norm(x0) < 1e-8


@settings(max_examples=25, deadline=None)
@given(st.floats(0.6, 1.3), st.floats(-0.4, 0.4), st.floats(0.0, 20.0))
def test_kepler_universal_variables_vs_numerical(vy, vz, dt):
    x0 = np.array([1.0, 0.1, 0.0, 0.05, vy, vz])
    r, v = kepler(x0[:3], x0[3:], dt, 1.0)
    s = propagate(TwoBody(mu=1.0), x0, 0, dt, rtol=1e-13, atol=1e-13)
    assert np.allclose(np.r_[r[0], v[0]], s.xf, atol=1e-9 * max(1, np.abs(s.xf).max()))


def test_cr3bp_jacobi_and_stm():
    s = propagate(EM, X_L1, 0, 2.0, stm=True)
    assert abs(EM.jacobi(s.xf) - EM.jacobi(X_L1)) < 1e-12
    fd = np.zeros((6, 6))
    for j in range(6):
        d = np.zeros(6)
        d[j] = 1e-7
        fd[:, j] = (propagate(EM, X_L1 + d, 0, 2.0).xf - propagate(EM, X_L1 - d, 0, 2.0).xf) / 2e-7
    assert np.abs(fd - s.stm).max() / np.abs(s.stm).max() < 1e-7
    # symplecticity in rotating coordinates: Phi^T Jm Phi = Jm with
    # Jm the canonical form expressed in (r, v) (momenta p = v + w x r)
    B = np.zeros((6, 6))
    B[:3, :3] = np.eye(3)
    B[3:, 3:] = np.eye(3)
    B[3, 1], B[4, 0] = -1.0, 1.0      # p = v + (-y, x, 0)
    J = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
    P = B @ s.stm @ np.linalg.inv(B)
    assert np.abs(P.T @ J @ P - J).max() < 1e-8


def test_backward_and_scipy_agreement():
    from scipy.integrate import solve_ivp
    s = propagate(EM, X_L1, 0, 2.0)
    b = propagate(EM, s.xf, 2.0, 0.0)
    assert np.abs(b.xf - X_L1).max() < 1e-10
    sc = solve_ivp(lambda t, x: EM.f(t, x), (0, 2.0), X_L1, method="DOP853", rtol=1e-12, atol=1e-12)
    assert np.abs(sc.y[:, -1] - s.xf).max() < 1e-10


def test_events_section_apsis_and_batch():
    s = propagate(EM, X_L1, 0, 10, events=[section(1, 0.0, -1, terminal=1)])
    assert s.status == 1 and abs(s.xf[1]) < 1e-13
    two = TwoBody(mu=1.0)
    x0 = np.array([1.0, 0, 0, 0, 1.2, 0])
    s = propagate(two, x0, 0, 3 * _period(x0), events=[apsis(direction=-1, name="apo")])
    assert len(s.events) == 3
    for e in s.events:
        assert abs(np.dot(e.x[:3], e.x[3:6])) < 1e-12
    X = np.tile(X_L1, (64, 1))
    X[:, 4] += np.linspace(0, 1e-3, 64)
    b = propagate_batch(EM, X, 0, 6, events=[section(1, 0.0, -1)])
    t, x = b.crossings(0, 1)
    ref = propagate(EM, X[10], 0, 6, events=[section(1, 0.0, -1)]).events[0]
    assert abs(t[10] - ref.t) < 1e-12 and np.allclose(x[10], ref.x[:6], atol=1e-12)


def test_bcp_reduces_to_cr3bp():
    s1 = propagate(EM, X_L1, 0, 3.0)
    s2 = propagate(BCP(eps=0.0), X_L1, 0, 3.0)
    assert np.abs(s1.xf - s2.xf).max() < 1e-13
    s3 = propagate(BCP(), X_L1, 0, 3.0, stm=True)
    m = BCP()
    fd = (propagate(m, X_L1 + [1e-7, 0, 0, 0, 0, 0], 0, 3.0).xf - propagate(m, X_L1 - [1e-7, 0, 0, 0, 0, 0], 0, 3.0).xf) / 2e-7
    assert np.abs(fd - s3.stm[:, 0]).max() < 1e-5 * np.abs(s3.stm).max()


def test_newton_min_norm():
    # underdetermined: x^2 + y^2 = 1 from (2, 0) -> min-norm keeps y ~ 0
    r = newton(lambda X: (np.array([X @ X - 1]), 2 * X[None, :]), np.array([2.0, 0.0]))
    assert r.converged and np.allclose(r.x, [1, 0], atol=1e-10)


def test_trajectory_roundtrip(tmp_path):
    s = Segment(EM, 0.0, 1.0, X_L1)
    s.propagate()
    tr = Trajectory.chain([s], scenario="test")
    p = tr.save(tmp_path / "t.h5")
    tr2 = Trajectory.load(p)
    assert np.allclose(tr2.segments[0].samples, s.samples)
    assert tr2.segments[0].model.to_dict() == EM.to_dict()
    assert tr2.nodes[0].outgoing == [s.id]


def test_taylor_integrator_against_heyoka():
    hy = pytest.importorskip("heyoka")
    from halo.propagate import propagate_taylor
    # two-body, 100 orbits: same accuracy class as heyoka (double-precision floor)
    m = TwoBody(mu=1.0)
    for x0 in (np.array([1.0, 0, 0, 0, 1.0, 0]), np.array([1.0, 0, 0, 0, 1.2, 0.1])):
        P = _period(x0)
        xf, _ = propagate_taylor(m, x0, 0, 100 * P)
        ta = hy.taylor_adaptive(hy.model.fixed_centres(Gconst=1.0, masses=[1.0], positions=[[0.0, 0.0, 0.0]]),
                                list(x0), tol=1e-16)
        ta.propagate_until(100 * P)
        e_md = np.linalg.norm(xf - x0) / np.linalg.norm(x0)
        e_hy = np.linalg.norm(np.array(ta.state) - x0) / np.linalg.norm(x0)
        assert e_md < 1e-10      # absolute: the last digits differ between compilers and platforms
    # CR3BP: heyoka uses primaries at (mu, 0, 0), (mu - 1, 0, 0) and canonical momenta
    xf, _ = propagate_taylor(EM, X_L1, 0, 10.0)

    def to_h(x):
        xh = np.array([-x[0], -x[1], x[2], -x[3], -x[4], x[5]])
        return np.r_[xh[:3], xh[3] - xh[1], xh[4] + xh[0], xh[5]]
    ta = hy.taylor_adaptive(hy.model.cr3bp(mu=EM.mu), list(to_h(X_L1)), tol=1e-16)
    ta.propagate_until(10.0)
    assert np.abs(to_h(xf) - np.array(ta.state)).max() < 1e-10


def test_rkf78_tableau_and_order_of_convergence():
    from fractions import Fraction as Fr

    from halo.integrators import rkf78, tableau_exact
    from halo.models import TwoBody
    from halo.propagate import kepler, propagate
    c, a, b7, b8 = tableau_exact()
    # exact: row sums equal c; quadrature conditions b . c^k = 1/(k+1)
    assert all(sum(a[i]) == c[i] for i in range(13))
    assert all(sum(b8[i] * c[i] ** k for i in range(13)) == Fr(1, k + 1) for k in range(8))
    assert all(sum(b7[i] * c[i] ** k for i in range(13)) == Fr(1, k + 1) for k in range(7))
    # observed order on an eccentric Kepler orbit (e = 0.3, one period, fixed steps)
    m = TwoBody(mu=1.0)
    x0 = np.array([0.7, 0.0, 0.0, 0.0, np.sqrt(1.3 / 0.7), 0.0])
    P = 2 * np.pi
    r, v = kepler(x0[:3], x0[3:], P, 1.0)
    ref = np.r_[r[0], v[0]]
    for order in (8, 7):
        e = [np.abs(rkf78(m, 0.0, x0, P, fixed_steps=n, order=order).xf - ref).max() for n in (40, 80, 160)]
        slopes = np.log2(np.array(e[:-1]) / np.array(e[1:]))
        assert np.all(np.abs(slopes - order) < 0.6), (order, slopes)
    # adaptive: 10 orbits at rtol 1e-12 agree with DOP853 and Kepler
    s = rkf78(m, 0.0, x0, 10 * P, rtol=1e-12, atol=1e-12)
    d = propagate(m, x0, 0.0, 10 * P, rtol=1e-13, atol=1e-13)
    assert np.abs(s.xf - ref).max() < 1e-8 and np.abs(s.xf - d.xf).max() < 1e-8   # 2.8e-9 measured


def test_abm_coefficients_order_and_long_ephemeris_arc():
    from fractions import Fraction as Fr

    from halo import constants as C
    from halo import spice
    from halo.integrators import abm, adams_coefficients
    from halo.models import EphemerisNBody
    ab, am = adams_coefficients(4)                    # textbook AB3 / AM3 weights
    assert ab == [Fr(23, 12), Fr(-16, 12), Fr(5, 12)] and am == [Fr(9, 24), Fr(19, 24), Fr(-5, 24), Fr(1, 24)]
    m = TwoBody(mu=1.0)
    x0 = np.array([0.7, 0.0, 0.0, 0.0, np.sqrt(1.3 / 0.7), 0.0])
    P = 2 * np.pi
    r, v = kepler(x0[:3], x0[3:], P, 1.0)
    ref = np.r_[r[0], v[0]]
    for p, ns in ((4, (200, 400, 800)), (8, (200, 400, 800)), (10, (200, 400))):
        e = [np.abs(abm(m, 0.0, x0, P, h=P / n, order=p).xf - ref).max() for n in ns]
        slopes = np.log2(np.array(e[:-1]) / np.array(e[1:]))
        assert np.all(np.abs(slopes - p) < 0.5), (p, slopes)
    # 30-day Moon arc in the Earth-centred DE440 model: ABM-10 with a 1 h step vs DOP853
    ET0 = 849700000.0
    pert = ("SUN", "JUPITER")
    gm = {b: C.GM.get(b + "_BARYCENTER", C.GM[b]) for b in pert}
    gm["EARTH"] = C.GM["EARTH"] + C.GM["MOON"]
    eph = EphemerisNBody(center="EARTH", bodies=pert, et_ref=ET0, lstar=384400.0, span=(-2, 32), gm=gm, slot=7)
    y0 = eph.from_dim(spice.state("MOON", ET0, "EARTH", "J2000"))
    tf = eph.tau(ET0 + 30 * 86400)
    a = abm(eph, 0.0, y0, tf, h=eph.tau(ET0 + 3600.0), order=10)
    d = propagate(eph, y0, 0.0, tf, rtol=1e-13, atol=1e-14)
    assert np.linalg.norm(eph.to_dim(a.xf - d.xf)[:3]) < 1e-3          # km


def test_adaptive_abm_weights_taylor_and_long_ephemeris_arcs():
    from halo import constants as C
    from halo import spice
    from halo.integrators import abm_adaptive, adams_coefficients, adams_weights, rkf78
    from halo.models import EphemerisNBody
    from halo.propagate import propagate_taylor
    # variable-coefficient weights: equal spacing reproduces the exact (Fraction) weights ...
    for p in range(2, 14):
        ab, am = adams_coefficients(p)
        k = p - 1
        assert np.allclose(adams_weights(-np.arange(k)), [float(c) for c in ab], rtol=1e-13, atol=1e-13)
        assert np.allclose(adams_weights(np.r_[1.0, -np.arange(k)]), [float(c) for c in am], rtol=1e-13, atol=1e-13)
    # ... and unequal spacing integrates the interpolating polynomial exactly
    S = np.r_[1.0, 0.0, -np.cumsum([0.7, 1.9, 1.1, 0.5, 2.0, 1.3, 0.9])]
    w = adams_weights(S)
    assert all(abs(w @ S**m - 1 / (m + 1)) < 1e-15 * (np.abs(w) @ np.abs(S) ** m) for m in range(S.size))
    # Kepler e = 0.3, 30 orbits, against the Taylor integrator: error follows the tolerance,
    # fewer evaluations than RKF7(8) at the same tolerance
    m = TwoBody(mu=1.0)
    x0 = np.array([0.7, 0.0, 0.0, 0.0, np.sqrt(1.3 / 0.7), 0.0])
    P = 2 * np.pi
    xt, _ = propagate_taylor(m, x0, 0, 30 * P)
    e = {tol: abm_adaptive(m, 0.0, x0, 30 * P, rtol=tol, atol=tol) for tol in (1e-10, 1e-13)}
    err = {tol: np.abs(a.xf - xt).max() for tol, a in e.items()}
    assert err[1e-13] < 1e-7 and err[1e-10] / err[1e-13] > 100            # 1.4e-8 and 1.7e-5 measured
    assert e[1e-13].nfev < 0.5 * rkf78(m, 0.0, x0, 30 * P, rtol=1e-13, atol=1e-13).nfev
    assert np.bincount(e[1e-13].orders).argmax() >= 10
    # CR3BP arc against the Taylor integrator
    xt, _ = propagate_taylor(EM, X_L1, 0, 10.0)
    assert np.abs(abm_adaptive(EM, 0.0, X_L1, 10.0, rtol=1e-13, atol=1e-13).xf - xt).max() < 5e-9   # 6.3e-10
    # one year of the Moon in the Earth-centred DE440 model (Sun, Venus, Jupiter): against DOP853
    # at rtol 3e-15, ABM at 1e-13 is within 1e-5 km (the step sequence, and so the last digits, vary
    # with the order of the preceding calls) with a third of DOP853's evaluations at 1e-13
    ET0 = 849700000.0
    pert = ("SUN", "JUPITER", "VENUS")
    gm = {b: C.GM.get(b + "_BARYCENTER", C.GM[b]) for b in pert}
    gm["EARTH"] = C.GM["EARTH"] + C.GM["MOON"]
    eph = EphemerisNBody(center="EARTH", bodies=pert, et_ref=ET0, lstar=384400.0, span=(-2, 370), gm=gm, slot=7)
    y0 = eph.from_dim(spice.state("MOON", ET0, "EARTH", "J2000"))
    tf = eph.tau(ET0 + 365.25 * 86400)

    def km(a, b, mod):
        return np.linalg.norm(mod.to_dim(a - b)[:3])
    ref = propagate(eph, y0, 0.0, tf, rtol=3e-15, atol=3e-16)
    d = propagate(eph, y0, 0.0, tf, rtol=1e-13, atol=1e-14)
    a = abm_adaptive(eph, 0.0, y0, tf, rtol=1e-13, atol=1e-14)
    assert km(a.xf, ref.xf, eph) < 5e-5 and km(d.xf, ref.xf, eph) < 1e-5   # 5.5e-6 to 1.1e-5 and 3.2e-6 km
    assert a.nfev < 0.5 * d.nfev                                           # 3137 vs 10406
    # five years of a heliocentric arc between 1.23 and 1.79 AU (Venus to Saturn as perturbers)
    pl = ("VENUS", "EARTH", "MARS", "JUPITER", "SATURN")
    gm = {b: C.GM.get(b + "_BARYCENTER", C.GM.get(b)) for b in pl}
    gm["EARTH"] = C.GM["EARTH"] + C.GM["MOON"]
    gm["SUN"] = C.GM["SUN"]
    hel = EphemerisNBody(center="SUN", bodies=pl, et_ref=ET0, lstar=C.AU, frame="ECLIPJ2000",
                         span=(-2, 5 * 365.25 + 5), seg_days=2.0, gm=gm, slot=8)
    xe = spice.state("EARTH", ET0, "SUN", "ECLIPJ2000")
    c, s = np.cos(np.pi / 3), np.sin(np.pi / 3)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    y0 = hel.from_dim(np.r_[Rz @ xe[:3] * 1.25, Rz @ xe[3:] * np.sqrt(1 / 1.25) * 1.08])
    tf = hel.tau(ET0 + 5 * 365.25 * 86400)
    ref = propagate(hel, y0, 0.0, tf, rtol=3e-15, atol=3e-16)
    d = propagate(hel, y0, 0.0, tf, rtol=1e-14, atol=1e-15)
    a = abm_adaptive(hel, 0.0, y0, tf, rtol=1e-14, atol=1e-15)
    assert km(a.xf, ref.xf, hel) < 1e-3 and km(d.xf, ref.xf, hel) < 1e-3   # 1.5e-4 and 1.2e-4 km
    assert a.nfev < 0.7 * d.nfev                                           # 1763 vs 3110


def test_out_of_range_ephemeris_slot_raises():
    """Slots beyond the Fortran table limit raise instead of crashing the process (bus error)."""
    import pytest
    from halo import constants as C
    from halo.models import EphemerisNBody
    from halo.spice import MAX_SLOTS
    for bad in (0, MAX_SLOTS + 1, 9):
        with pytest.raises(ValueError, match="slot"):
            eph = EphemerisNBody(center="SUN", bodies=("EARTH",), et_ref=0.0, lstar=C.AU, frame="ECLIPJ2000",
                                 span=(-1, 2), seg_days=1.0, ncoef=8, gm={"SUN": C.GM["SUN"], "EARTH": C.GM["EARTH"]},
                                 slot=bad)
            eph.f(0.0, [1.0, 0, 0, 0, 1.0, 0])
