"""The star search against flown missions, and its flyby cost against the formula of the kernel used by the optimiser."""
import numpy as np
import pytest

from halo import _kernels as K
from halo import constants as C
from halo import spice, star
from halo import workflows as S


def _day(text):
    return float(spice.et_to_mjd2000(spice.epoch(text)))


def _spec(target, launch, flybys, n, tof, vinf, **kw):
    return star.StarSpec("EARTH", target, tuple(_day(q) for q in launch), flybys, n, tof_max=tof, vinf_max=vinf, **kw)


def test_flyby_cost_is_that_of_the_largest_turn():
    rng = np.random.default_rng(1)
    vin, vout = rng.normal(0, 5, (40, 3)), rng.normal(0, 5, (30, 3))
    mu, rp = C.GM["VENUS"], C.RADIUS["VENUS"] + 300
    c, ib = K.md_star_step(np.asfortranarray(vin.T), np.zeros(40), np.asfortranarray(vout.T), np.zeros(30), mu, rp)
    for j in range(30):
        d = [K.md_flyby(2, a, vout[j], np.zeros(3), mu, 0.0, 0.0, rp)[1] for a in vin]
        assert c[j] == pytest.approx(min(d), abs=1e-9) and ib[j] - 1 == int(np.argmin(d))


def test_all_branches_of_lambert():
    r1, r2 = np.array([C.AU, 0, 0]), np.array([0, 0.75 * C.AU, 0.01 * C.AU])
    tof, mu = 800 * C.DAY, C.GM["SUN"]
    v1, v2, n = K.md_lambert_all(5, np.asfortranarray(r1[:, None]), np.asfortranarray(r2[:, None]), np.array([tof]), mu, 2)
    a1, _, m, _ = K.md_lambert(r1, r2, tof, mu, 0, 2)
    assert n[0] == m >= 3 and np.allclose(v1[:, :m, 0], a1[:, :m])
    for k in range(m):
        r, _, _ = K.md_kepler_batch(np.asfortranarray(r1[:, None]), np.asfortranarray(v1[:, k:k + 1, 0]), np.array([tof]), mu)
        assert np.linalg.norm(r[:, 0] - r2) < 10.0


def test_galileo_route_is_found_without_naming_it():
    """Galileo flew by Venus on 10 February 1990 and by the Earth on 8 December 1990 and 8 December 1992."""
    spec = _spec("JUPITER", ("1989-07-01", "1990-03-01"), ("VENUS", "EARTH"), 3, 2700.0, 4.2, dv_max=1.5, fine=2.0)
    r = S.star_search_job(spec, S.BodySet(), refine=2, hops=30, progress=lambda *_: None)
    flown = [_day(q) for q in ("1990-02-10", "1990-12-08", "1992-12-08")]
    rows = [q for q in r["rows"] if q["flybys"] == ["VENUS", "EARTH", "EARTH"]]
    off = [np.abs(np.subtract([n["mjd"] for n in q["solution"]["nodes"][1:4]], flown)).max() for q in rows]
    k = int(np.argmin(off))
    assert off[k] < 12.0
    assert rows[k]["solution"]["dv_total"] < 0.25 and rows[k]["solution"]["ok"]


def test_cassini_route_is_on_the_grid():
    """Cassini met Venus on 26 April 1998 and 24 June 1999, the Earth on 18 August 1999 and Jupiter on 30 December 2000."""
    spec = _spec("SATURN", ("1997-07-01", "1998-02-01"), ("VENUS", "EARTH", "JUPITER"), 4, 2800.0, 4.3, dv_max=2.0, fine=2.0)
    rows = [q for q in star.star_search(spec, progress=lambda *_: None) if q["flybys"] == ["VENUS", "VENUS", "EARTH", "JUPITER"]]
    flown = [_day(q) for q in ("1998-04-26", "1999-06-24", "1999-08-18", "2000-12-30")]
    assert rows and min(np.abs(np.subtract(q["epochs"][1:5], flown)).max() for q in rows) < 45.0


def test_grid_solution_as_a_starting_point():
    """The variables written from a grid solution give nearly its dates, and a trajectory not far from its cost."""
    spec = _spec("JUPITER", ("1989-07-01", "1990-03-01"), ("VENUS", "EARTH"), 3, 2700.0, 4.2, dv_max=1.5, fine=2.0)
    q = star.star_search(spec, progress=lambda *_: None)[0]
    e = q["epochs"]
    m = S.MGASpec("EARTH", q["flybys"], "JUPITER", (e[0] - 5, e[0] + 5), [(b - a - 30, b - a + 30) for a, b in zip(e[:-1], e[1:])],
                  arrival="flyby", vinf_max=4.2)
    prob = S.mga_problem(m, S.BodySet())
    x = star.decision_vector(q, prob)
    lb, ub = prob.bounds()
    assert np.all(x >= lb - 1e-9) and np.all(x <= ub + 1e-9)
    d = prob.decode(x)
    assert np.allclose(d["epochs"], e, atol=1e-6)
    assert np.sqrt(d["c3"]) == pytest.approx(np.linalg.norm(q["arcs"][0][0]), rel=1e-6)
    from halo.optimise import descend
    assert descend(prob.fitness, x[None], lb, ub, iters=200)[1][0] < 1.5
