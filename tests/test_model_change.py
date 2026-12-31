"""Hill's problem, the four-body problem with elliptic, inclined orbits, and trajectories taken from one model into another."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import constants as C
from halo import model_change, spice, synodic
from halo import own_trajectory as OWN
from halo.models import BCP, BCP_SB1, CR3BP, ER3BP, ER4BP, Hill, _ellipse, model_from_dict
from halo.propagate import propagate, propagate_batch

EXAMPLE = Path(OWN.__file__).parent / "data" / "example_flight.oem"
X = np.array([0.8, 0.1, 0.05, 0.1, -0.2, 0.03])
Y = np.array([1.005, 0.002, 0.001, 0.0, 0.01, 0.0])
DAY = 86400.0


# ---- the equations
def test_hill_is_the_circular_problem_near_a_small_body():
    u = np.array([0.5, 0.3, 0.2, 0.1, -0.4, 0.3])
    off = []
    for mu in (1e-3, 1e-6, 1e-9):
        m = CR3BP(mu=mu)
        h = Hill.of(m)
        assert np.allclose(h.from_pair(h.to_pair(u)), u, atol=1e-12)
        off.append(np.abs(m.f(0, h.to_pair(u)) / mu ** (1 / 3) - h.f(0, u)).max())
    assert np.allclose(np.diff(np.log10(off)), -1.0, atol=0.02)          # the terms left out are of the order mu^(1/3)


def test_hill_integral_points_and_jacobian():
    h, u = Hill.system("earth-moon"), np.array([0.5, 0.3, 0.2, 0.1, -0.4, 0.3])
    x, y, z, vx, vy, vz = u
    r3 = np.linalg.norm(u[:3]) ** 3
    assert np.allclose(h.f(0, u), [vx, vy, vz, 2 * vy + 3 * x - x / r3, -2 * vx - y / r3, -z - z / r3], atol=1e-14)
    s = propagate(h, u, 0.0, 3.0)
    assert h.jacobi(s.xf) == pytest.approx(float(h.jacobi(u)), abs=1e-10)
    for p in h.lagrange_points().values():
        assert np.abs(h.f(0, np.r_[p, 0, 0, 0])).max() < 1e-14
    d = 1e-6
    J = np.array([(h.f(0, u + d * e) - h.f(0, u - d * e)) / (2 * d) for e in np.eye(6)]).T
    assert np.abs(J - h.A(0, u)).max() < 1e-8


@pytest.mark.parametrize("t", [0.0, 1.3, 9.0, -20.0])
def test_four_bodies_contain_the_simpler_problems(t):
    assert np.allclose(ER4BP.system("earth-moon", e=0, e4=0, M4=0.7).f(t, X), BCP.system("earth-moon", theta_s0=0.7).f(t, X), atol=1e-14)
    m = ER4BP.system("earth-moon")
    m.m4 = 0.0
    assert np.allclose(m.f(t, X), ER3BP.system("earth-moon").f(t, X), atol=1e-14)
    s = BCP_SB1(theta0=0.4)
    m = ER4BP(mu=s.mu, m4=s.moon_fraction, a4=s.a_em, n4=s.omega_em + 1.0, M4=0.4, split=True)
    assert np.allclose(m.f(t, Y), s.f(t, Y), atol=1e-13)


def _cases():
    et = spice.utc2et("2028-03-01")
    return [(ER4BP.on_date(("EARTH", "MOON"), et, "SUN"), X), (ER4BP.on_date(("SUN", "EARTH_BARYCENTER"), et, "MOON", split=True), Y),
            (ER4BP.on_date(("SUN", "MARS_BARYCENTER"), et, "JUPITER_BARYCENTER"), Y), (ER4BP.system("earth-moon", e=0.3, e4=0.2, inclination=0.6, node=1.0, periapsis=2.0, M4=0.5), X)]


@pytest.mark.parametrize("k", range(4))
def test_four_bodies_against_newton_in_axes_that_do_not_turn(k):
    """The same flight with the attraction of the bodies at their places on the ellipses, integrated by SciPy in inertial axes."""
    m, x0 = _cases()[k]
    clock = ER3BP(mu=m.mu, e=m.e)

    def frame(nu):
        rho, d, rate = m.scale(nu)
        c, s = np.cos(nu), np.sin(nu)
        return rho, d, rate, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def out(x, nu):
        rho, d, rate, R = frame(nu)
        return np.r_[R @ (rho * x[:3]), R @ (rate * (d * x[:3] + rho * x[3:] + np.cross([0, 0, rho], x[:3])))]

    def rhs(t, y):
        nu = float(clock.mean_anomaly_to_nu(t))
        rho, _, _, R = frame(nu)
        a, b, far = (R @ (rho * np.asarray(q, float)) for q in ([-m.mu, 0, 0], [1 - m.mu, 0, 0], m.fourth_position(nu)))
        pull = lambda k, p: -k * (y[:3] - p) / np.linalg.norm(y[:3] - p) ** 3  # noqa: E731
        if m.split:
            g = pull(1 - m.mu, a) + pull(m.mu * (1 - m.m4), b - m.m4 * far) + pull(m.mu * m.m4, b + (1 - m.m4) * far)
        else:
            g = pull(1 - m.mu, a) + pull(m.mu, b) + pull(m.m4, far) - m.m4 * far / np.linalg.norm(far) ** 3
        return np.r_[y[3:], g]
    a, b = m.nu0, m.nu0 + 2.0
    s = solve_ivp(rhs, (float(clock.nu_to_mean_anomaly(a)), float(clock.nu_to_mean_anomaly(b))), out(x0, a), method="DOP853", rtol=1e-12, atol=1e-13)
    assert np.abs(out(propagate(m, x0, a, b).xf, b) - s.y[:, -1]).max() < 1e-9
    d = 1e-6
    J = np.array([(m.f(a, x0 + d * e) - m.f(a, x0 - d * e)) / (2 * d) for e in np.eye(6)]).T
    assert np.abs(J - m.A(a, x0)).max() < 1e-6 * max(1.0, np.abs(J).max())


def test_the_orbits_on_a_date_are_those_of_the_ephemeris():
    et = spice.utc2et("2028-03-01")
    m = ER4BP.on_date(("EARTH", "MOON"), et, "SUN")
    x = synodic.convert(spice.state("SUN", et, "EARTH", "J2000"), et, "J2000/EARTH", "EM")[:3]
    assert np.allclose(m.fourth_position(m.nu0), x, rtol=1e-9)
    assert np.degrees(m.inclination) == pytest.approx(5.145, abs=0.16)          # the Moon's orbit and the ecliptic: 4.99 to 5.30 degrees
    m = ER4BP.on_date(("SUN", "EARTH_BARYCENTER"), et, "MOON", split=True)
    moon, earth = (synodic.convert(spice.state(b, et, "SUN", "J2000"), et, "J2000/SUN", "SE")[:3] for b in ("MOON", "EARTH"))
    assert np.allclose(m.fourth_position(m.nu0), moon - earth, atol=1e-9)
    a, e, M, P, Q, W = _ellipse([7000.0, 0, 0], [0, 8.0, 0], C.GM["EARTH"])
    assert a * (1 - e) == pytest.approx(7000.0) and M == pytest.approx(0.0) and np.allclose([P, Q, W], np.eye(3))


@pytest.mark.parametrize("m", [Hill.system("sun-earth"), ER3BP.system("earth-moon", nu0=0.3), ER4BP.system("earth-moon", inclination=0.1)])
def test_kept_and_read_again(m):
    k = model_from_dict(json.loads(json.dumps(m.to_dict())))
    assert k == m and type(k) is type(m) and k.key() == m.key()


# ---- the solver
def _flight(turns, n=400):
    from halo.cislunar import get_catalog_orbit
    o = get_catalog_orbit("NRHO L2 S 9:2")
    t = np.linspace(0, turns * o.period, n)
    x = propagate(o.model, o.x0, 0.0, t[-1], t_eval=t).x
    return OWN.read_table(OWN.Table("o", [], [repr(float(q)) for q in t], x), frame="EM", time="TU", length="LU")


@pytest.fixture(scope="module")
def nrho():
    return _flight(2)


@pytest.mark.parametrize("key", list(model_change.NAMES))
def test_the_result_is_a_trajectory_of_the_model(nrho, key):
    r = model_change.refine(nrho, key)
    assert r.converged and r.gap_km < 1e-4 and r.gap_ms < 1e-4 and (np.diff(r.times) > 0).all()
    # flown again arc by arc
    m = model_change.model_for(nrho, key).model if key == "ephemeris" else r.model
    s = propagate_batch(m, r.nodes[:-1], r.times[:-1], r.times[1:])
    assert np.abs(s.xf - r.nodes[1:]).max() < 1e-8
    assert np.isfinite(r.x).all() and r.km.max() < 25_000
    if key == "circular":
        assert r.km.max() < 1e-3 and len(r.history) <= 3                # it was one already
    if key == "ephemeris":
        q = OWN.intervals(r.trajectory())
        assert q["best"] == "nbody" and q["models"]["nbody"]["unexplained"] < 1e-7 and not q["burns"]


def test_nothing_nearer(nrho):
    """No solution next to the one that was found is nearer to the old trajectory: the difference to it is normal to all of them."""
    m = model_change.model_for(nrho, "elliptic")
    et = np.linspace(nrho.et[0], nrho.et[-1], 25)
    Z0, t0 = m.enter(model_change._Path(nrho, [], "circular")(et), et), m.time(et)
    r = model_change.nearest(m.model, Z0, t0)
    assert r["converged"] and r["distance"] == sorted(r["distance"], reverse=True)
    state = model_change._gaps(m.model, r["Z"], r["t"], np.array([], int))
    D, _use, go = model_change._system(m.model, r["Z"], r["t"], state[1], [], [0, len(et) - 1])
    d = np.r_[(r["Z"] - Z0).ravel(), r["t"] - t0][go]
    D = D.toarray()
    along = d - D.T @ np.linalg.lstsq(D.T, d, rcond=None)[0]             # the part that keeps the gaps closed
    assert np.linalg.norm(along) < 2e-3 * np.linalg.norm(d)
    h = 1e-6                                                             # D itself, by differences
    for j, col in ((6 * 3 + 1, 0), (r["Z"].size + 4, 1)):
        Zp, tp = r["Z"].copy(), r["t"].copy()
        Zm, tm = r["Z"].copy(), r["t"].copy()
        if col:
            tp[4] += h
            tm[4] -= h
        else:
            Zp[3, 1] += h
            Zm[3, 1] -= h
        slope = (model_change._gaps(m.model, Zp, tp, [])[0] - model_change._gaps(m.model, Zm, tm, [])[0]).ravel() / (2 * h)
        k = np.nonzero(np.nonzero(go)[0] == j)[0][0]
        assert np.abs(slope - D[:, k]).max() < 1e-4 * np.abs(D[:, k]).max()


def test_the_number_of_arcs_makes_no_difference():
    own = _flight(10, 1500)                                             # 65 days
    mean = []
    for growth in (12.0, 30.0, 60.0):
        r = model_change.refine(own, "ephemeris", growth=growth)
        assert r.converged
        mean.append(r.km.mean())
    assert np.ptp(mean) < 0.03 * np.mean(mean)


def test_a_velocity_change_stays(nrho):
    own = OWN.read(EXAMPLE)
    r = model_change.refine(own, "ephemeris")
    assert r.converged and r.km.max() < 1.0 and r.burns[0].size == pytest.approx(16.401, abs=2e-3)        # already in this model
    r = model_change.refine(own, "inclined")
    assert r.converged and len(r.burns) == 1 and r.burns[0].et == r.old_burns[0].et and np.isfinite(r.x).all()
    k = own.starts[1]
    assert np.abs(r.x[k, :3] - r.x[k - 1, :3]).max() < 1e-3 and 1e3 * np.linalg.norm(r.x[k, 3:] - r.x[k - 1, 3:]) == pytest.approx(r.burns[0].size, abs=1e-3)


def test_models_that_do_not_suit():
    own = OWN.read(EXAMPLE)
    c = model_change.choices(own)
    assert "near the smaller body" in c["hill"] and not c["elliptic"]
    et = own.et[0] + np.linspace(0, 5 * DAY, 50)
    sat = OWN.Own(et, propagate_two(et), OWN.Frame("J2000/SATURN_BARYCENTER", "Saturn", "J2000", "SATURN_BARYCENTER"))
    c = model_change.choices(sat)
    assert [k for k, why in c.items() if not why] == ["ephemeris"]


def propagate_two(et):
    from halo.models import TwoBody
    m = TwoBody(mu=spice.gm("SATURN_BARYCENTER"))
    return propagate(m, [1e6, 0, 0, 0, 6.2, 1.0], 0.0, et[-1] - et[0], t_eval=et - et[0]).x


def test_a_table_of_another_pair_is_recognised(tmp_path):
    for key, name in OWN.SYSTEMS.items():
        m = CR3BP.system(name)
        x0 = np.r_[m.lagrange_points()["L2"] * [1.001, 0, 0], 0, 0.005, 0.001]
        t = np.linspace(0, 1.0, 40)
        p = tmp_path / f"{key}.csv"
        p.write_text("t,x,y,z,vx,vy,vz\n" + "\n".join(",".join(repr(float(q)) for q in (a, *b)) for a, b in zip(t, propagate(m, x0, 0, 1.0, t_eval=t).x)))
        assert OWN.look(p).frame == key
