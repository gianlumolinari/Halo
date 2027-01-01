"""Cases at the limits of the methods: conditions that touch zero, straight lines, exact parabolas, axes of the planets."""
import numpy as np
import pytest

from halo import analysis, coverage, cr3bp, gravity, mga, moon_transfer, mission_kernels, poincare, propagate, spice, steppers
from halo import ephemeris_system as E
from halo.kepler_stm import kepler_stm
from halo.models import CR3BP, EphemerisNBody, Model

EM = CR3BP.system("earth-moon")
DAY = 86400.0


@pytest.mark.parametrize("name, body", [("jupiter-europa", "JUPITER"), ("saturn-titan", "SATURN"), ("neptune-triton", "NEPTUNE")])
def test_pole_of_the_central_body_is_the_third_axis_of_its_frame(name, body):
    import spiceypy as sp
    et = spice.utc2et("2030-01-01")
    pole = np.asarray(E.model(name, CR3BP.system(name), et, 1.0).pole)
    assert pole == pytest.approx(sp.pxform(f"IAU_{body}", "J2000", et) @ [0.0, 0.0, 1.0], abs=1e-12)
    ra, dec = sp.bodeul(sp.bodn2c(body), et)[:2]
    assert pole == pytest.approx([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], abs=1e-9)


def test_windows_with_a_zero_exactly_on_the_grid():
    w = lambda g, step=10.0: coverage.access_windows([g], 0.0, 100.0, step=step)        # noqa: E731
    for step in (10.0, 7.0, 20.0):
        assert np.allclose(w(lambda t: -(t - 20.0) * (t - 60.0), step), [(20.0, 60.0)], atol=2e-3)
        assert np.allclose(w(lambda t: (t - 20.0) * (t - 60.0), step), [(0.0, 20.0), (60.0, 100.0)], atol=2e-3)
    assert w(lambda t: -(t - 20.0) ** 2) == []                                          # touches zero from below
    assert w(lambda t: (t - 20.0) ** 2) == [(0.0, 100.0)]                               # and from above
    assert w(lambda t: t - t + 1.0) == [(0.0, 100.0)] and w(lambda t: t - t - 1.0) == []


def test_elevation_at_the_zenith_and_line_of_sight_from_a_point_to_itself():
    n = np.random.default_rng(1).normal(size=(20000, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    el = coverage._elevation_deg(n * np.linspace(1.0, 200.0, len(n))[:, None], n)
    assert np.isfinite(el).all() and np.allclose(el, 90.0, atol=1e-5)
    a = lambda t: np.tile([3.0, 4.0, 0.0], (len(t), 1))                                 # noqa: E731
    assert coverage.line_of_sight(a, a, 1.0)(np.zeros(2)) == pytest.approx([4.0, 4.0])


def test_osculating_orbit_about_the_larger_primary():
    """A circular orbit about the Earth, which is at x = -mu, has equal distances at periapsis and apoapsis."""
    r, v = 0.2, np.sqrt((1.0 - EM.mu) / 0.2)
    x = np.array([[-EM.mu + r, 0.0, 0.0, 0.0, v - r, 0.0], [-EM.mu, r, 0.0, -(v - r), 0.0, 0.0]])
    for q in analysis.osculating_rp_ra(EM, x):
        assert q == pytest.approx([r, r], abs=1e-7)


def test_time_on_a_parabola_and_beside_it():
    f = lambda c: moon_transfer.time_to_radius(c, 6563.0, 384400.0)                     # noqa: E731
    assert 0.5 * (f(1e-4) + f(-1e-4)) == pytest.approx(f(0.0), rel=1e-9)
    assert f(-1.01e-7) == pytest.approx(f(0.0), abs=0.02) and f(1.01e-7) == pytest.approx(f(0.0), abs=0.02)
    for tof in (f(0.0), f(0.0) + 1e-3, f(0.0) - 1e-3, 3.0 * DAY, 1.5 * DAY):
        assert f(moon_transfer.c3_for(6563.0, 384400.0, tof)) == pytest.approx(tof, abs=0.02)


@pytest.mark.parametrize("out", [1.0, -1.0])
def test_kepler_on_a_straight_line_with_parabolic_speed(out):
    mu, r0, dt = 398600.4418, 7000.0, 3600.0
    r, v, phi = kepler_stm([r0, 0.0, 0.0], [out * np.sqrt(2.0 * mu / r0), 0.0, 0.0], out * dt, mu)
    assert r == pytest.approx([(r0 ** 1.5 + 1.5 * np.sqrt(2.0 * mu) * dt) ** (2.0 / 3.0), 0.0, 0.0], rel=1e-10)
    assert np.isfinite(phi).all() and np.linalg.det(phi) == pytest.approx(1.0, rel=1e-6)


def test_bplane_needs_a_reference_axis_off_the_asymptote():
    with pytest.raises(ValueError, match="k_ref"):
        mga.bplane([0.0, 0.0, 5.0], [1.0, 0.0, np.sqrt(24.0)], 4.0e5)
    b = mga.bplane([0.0, 0.0, 5.0], [1.0, 0.0, np.sqrt(24.0)], 4.0e5, k_ref=(1.0, 0.0, 0.0))
    assert np.hypot(b["BT"], b["BR"]) == pytest.approx(b["B"])


def test_growth_with_fewer_crossings_than_moments():
    x = poincare.state_at(EM, "periapsis", 60.0, 0.48, 3.15)                            # inside the 3:1 island
    for n in (5, 11, 12, 13):
        U, _, T, end, p = poincare.follow(EM, "periapsis", x, n, growth=True)
        assert len(U[0]) == n and end[0] == 0 and abs(p[0]) < poincare.ORDERED
        assert T[0] == pytest.approx(poincare.follow(EM, "periapsis", x, n)[2][0], abs=1e-6)
    with pytest.raises(ValueError):
        poincare.follow(EM, "periapsis", x, 1, growth=True)


def test_manifold_directions_of_complex_multipliers():
    """A quadruple of complex multipliers, as in Broucke's region of complex instability."""
    t, g = 0.7, 1.3
    c, s = np.cos(t), np.sin(t)
    block = np.array([[c, -s], [s, c]])
    M = np.zeros((6, 6))
    M[:2, :2], M[2:4, 2:4], M[4:, 4:] = g * block, block / g, np.eye(2)

    class Orbit:
        def eig(self):
            return np.linalg.eig(M)
    with pytest.raises(ValueError, match="complex"):
        cr3bp.manifold_directions(Orbit())


def test_tubes_stop_at_the_time_asked():
    po = cr3bp.lyapunov_family(EM, "L1", n=3)[0]
    for stable in (False, True):
        W = cr3bp.manifold(po, stable=stable, n=4, t_max=3.0)
        full, part = W.tubes(n_traj=2, n=31), W.tubes(n_traj=2, n=11, t_max=1.0)
        assert part[0][-1] == pytest.approx(full[0][10], abs=1e-8) and W.tubes(n_traj=2, n=31, t_max=9.0)[0][-1] == pytest.approx(full[0][-1])


def test_gravity_field_slot():
    with pytest.raises(ValueError, match="slot"):
        gravity.GravityField.zonal(398600.4418, 6378.137, j2=1e-3, slot=9)


def test_gravity_field_and_j2_agree_with_the_attraction_of_the_oblate_earth():
    """The J2 term as a gravity field of degree 2 and as `j2` give the same accelerations, the pull of the Moon on the bulge included."""
    et, pole = spice.utc2et("2030-01-01"), np.array([0.1, -0.2, 0.97])
    kw = dict(center="EARTH", bodies=("MOON", "SUN"), et_ref=et, span=(-2.0, 2.0))
    a = EphemerisNBody(j2=1.0826e-3, j2_radius=6378.137, pole=tuple(pole), **kw)
    f = gravity.GravityField.zonal(a.gm["EARTH"], 6378.137, j2=1.0826e-3, pole=tuple(pole), slot=3)
    b, c = EphemerisNBody(gravity_field=f, slot=2, **kw), EphemerisNBody(gravity_field=f, figure=False, slot=2, **kw)
    x = np.array([30000.0 / a.lstar, 12000.0 / a.lstar, -9000.0 / a.lstar, 0.1, 0.2, 0.0])
    want = []
    for m in (a, b, c):
        m.ensure()
        want.append(m.f(0.3, x)[3:])
    assert want[1] == pytest.approx(want[0], rel=1e-12)
    assert 1e-13 < np.linalg.norm(want[2] - want[0]) / np.linalg.norm(want[0]) < 1e-6


def test_batch_of_a_model_written_in_python():
    class Oscillator(Model):
        name = "oscillator"

        def f(self, t, x):
            return np.r_[x[3:], -np.asarray(x[:3])]

        def A(self, t, x):
            return np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
    x0 = np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.5, 0.0, 0.2, 0.0, 0.0, 0.0]])
    b = propagate.propagate_batch(Oscillator(), x0, 0.0, [1.0, 2.0], stm=True, events=[propagate.section(0, 0.0)])
    assert b.xf[0] == pytest.approx([np.cos(1), np.sin(1), 0, -np.sin(1), np.cos(1), 0], abs=1e-9)
    assert b.stm[1][:3, :3] == pytest.approx(np.cos(2.0) * np.eye(3), abs=1e-9)
    assert b.nev.tolist() == [0, 1] and b.crossings(0, 1)[0][1] == pytest.approx(np.pi / 2, abs=1e-8)


def test_batch_outside_the_ephemeris_table_warns():
    m = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), et_ref=spice.utc2et("2030-01-01"), span=(-1.0, 1.0))
    x, day = np.array([[0.1, 0.0, 0.0, 0.0, 3.0, 0.0]]), DAY / m.tstar
    assert not propagate.propagate_batch(m, x, 0.0, 0.5 * day).out_of_bounds
    with pytest.warns(RuntimeWarning, match="exceeds ephemeris table"):
        assert propagate.propagate_batch(m, x, 0.0, 1.5 * day).out_of_bounds
    with pytest.raises(ValueError):
        propagate.propagate_batch(m, x, 0.0, 1.5 * day, strict_bounds=True)


@pytest.mark.parametrize("utc", ["1979-07-09 22:29:51", "2005-07-04 05:44:36", "2016-12-31 23:59:58", "2017-01-01 00:00:02", "2022-09-26 23:14:24"])
def test_dates_of_missions_follow_the_leap_seconds(utc):
    assert mission_kernels.et_to_utc_str(spice.utc2et(utc.replace(" ", "T")), seconds=True) == utc + " UTC"


def test_launch_windows_in_utc_for_a_start_in_tdb():
    from halo.launch_window import compute_launch_windows
    w = [compute_launch_windows(28.5, -80.6, 51.6, 120.0, s, n_days=1)[0] for s in ("2028-03-01T00:00:00 UTC", "2028-03-01T00:01:09.184 TDB")]
    assert w[0]["utc"] == w[1]["utc"] and w[0]["et"] == pytest.approx(w[1]["et"], abs=0.01)


def test_direction_of_the_flight_round_the_moon(monkeypatch):
    """The word for the direction follows the sign of the angular momentum at perilune."""
    s = moon_transfer.transfer(spice.utc2et("2028-03-01"), 4.5 * DAY)
    r = moon_transfer.integrate(s)["integrated"]
    assert r is not None
    x, mo, dt = r["path"][-3:], r["moon"][-3:], r["t"][-1] - r["t"][-3]
    h = np.cross(x[-1] - mo[-1], ((x[-1] - mo[-1]) - (x[0] - mo[0])) / dt)
    assert r["direction"] == ("same sense as the transfer" if h @ s["h"] > 0 else "opposite")


def test_first_records_stay_if_the_energy_of_one_is_exact(monkeypatch):
    """A failure in a later step: the records before it are kept, also when the energy error of the first one is exactly zero."""
    def fixed_run(*a):
        n = a[-1]
        x, e = np.zeros((6, n)), np.zeros(n)
        x[:, :3], e[:3] = np.ones((6, 3)), [0.0, 1e-16, 2e-16]
        return x, e, 1
    monkeypatch.setattr(steppers, "K", type("K", (), dict(md_fixed_run=staticmethod(fixed_run))))
    r = steppers.run(steppers.kepler(), "RK4" if "RK4" in steppers.METHODS else next(k for k, m in steppers.METHODS.items() if m.kernel), 5)
    assert r.failed and len(r.x) == 3


def test_jacobi_change_is_exact_for_a_large_burn():
    from halo import tours, tours3b
    eu = tours.MoonSystem.system("JUPITER")["EUROPA"]
    m = eu.cr3bp()
    a, e = 1.25 * eu.sma, 0.18
    r = 1.25 * 1.18
    v = np.sqrt((1.0 - m.mu) * (2.0 / r - 1.0 / 1.25))
    C = lambda q: float(m.jacobi(tours3b.from_planet_centred(m, [r, 0, 0, 0, q, 0])))     # noqa: E731
    for dC in (0.1, 0.01, -0.2):
        assert C(v + tours3b.jacobi_change_dv(eu, a, e, dC)["dv"] / (m.lstar / m.tstar)) - C(v) == pytest.approx(dC, rel=1e-9)
    with pytest.raises(ValueError):
        tours3b.jacobi_change_dv(eu, a, e, 5.0)
