"""The global search: differential evolution in slices of the launch window, then basin hopping."""
import numpy as np
import pytest

from halo import workflows as W
from halo.gtop import CASSINI2, Cassini2
from halo.optimise import basin_hopping, descend, search


def rastrigin(X):
    X = np.atleast_2d(X)
    return 10.0 * X.shape[1] + np.sum(X**2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1)


def test_descend_reaches_the_minimum_in_the_box():
    def bowl(X):                                              # narrow valley; the free minimum has x[2] = 2, outside the box
        X = np.atleast_2d(X)
        return (X[:, 0] - 0.3) ** 2 + 50.0 * (X[:, 1] - X[:, 0]) ** 2 + (X[:, 2] - 2.0) ** 2
    X, f = descend(bowl, np.random.default_rng(1).uniform(-1.0, 1.0, (12, 3)), [-1.0] * 3, [1.0] * 3, iters=200)
    np.testing.assert_allclose(X, np.tile([0.3, 0.3, 1.0], (12, 1)), atol=1e-3)
    np.testing.assert_allclose(f, 1.0, atol=1e-6)


def test_search_finds_the_lowest_of_many_minima_and_repeats():
    lb, ub = np.full(4, -5.12), np.full(4, 4.3)
    a, b = (search(rastrigin, lb, ub, runs=3, starts=2, gens=150, hops=30, seed=5) for _ in range(2))
    assert a.f < 1e-6 and a.agree() == 3 and np.abs(a.x).max() < 1e-4
    np.testing.assert_array_equal(a.points, b.points)
    assert np.all(np.diff(a.costs) >= 0.0) and len(a.costs) == 6


def test_hops_only_go_down():
    rng = np.random.default_rng(3)
    X = rng.uniform(-5.0, 4.0, (5, 4))
    seen = []
    _, f = basin_hopping(rastrigin, X, rastrigin(X), np.full(4, -5.12), np.full(4, 4.3), hops=12, step=lambda s, b: seen.append(b))
    assert np.all(f <= rastrigin(X)) and np.all(np.diff(seen) <= 0.0)


def test_published_cassini2_trajectories_have_their_published_cost():
    p = Cassini2()
    lb, ub = p.bounds()
    for who, cost, x in CASSINI2:
        y = p.from_gtop(x)
        assert np.all(y >= lb - 1e-9) and np.all(y <= ub + 1e-9), who
        assert float(p.fitness(y)[0]) == pytest.approx(cost, abs=1e-3), who


def test_search_on_cassini2_gets_close_to_the_record():
    """The best trajectory known costs 8.383 km/s. Differential evolution alone, as in Halo 0.11.0, stopped between 9.8 and 13.5."""
    p = Cassini2()
    r = search(p.fitness, *p.bounds(), seed=0)
    assert 8.38 < r.f < 8.8


def test_design_reports_the_agreement_and_no_solution_twice():
    b = W.BodySet()
    seq = ["EARTH", "VENUS", "MARS"]
    spec = W.MGASpec("EARTH", ["VENUS"], "MARS", (W.date_to_mjd2000("2030-01-01"), W.date_to_mjd2000("2032-12-31")), W.suggest_tof(b, seq))
    said = []
    r = W.design_mga(spec, b, progress=said.append)
    assert r["agreement"]["of"] == 4 and 1 <= r["agreement"]["agree"] <= 4 and any("%" in s for s in said)
    t = np.sort([s["launch_mjd"] for s in r["solutions"]])
    assert np.all(np.diff(t) > 10.0) and r["solutions"][0]["dv_total"] < 5.63
    with pytest.raises(W.Cancelled):
        W.design_mga(spec, b, progress=said.append, cancel=lambda: True)


def test_no_flight_next_to_the_target_before_the_arrival():
    """Stopping at Mars early and flying next to it until the arrival costs the same (seed 3 used to end there): the design ends
    such a flight at the burn, for the same cost."""
    b = W.BodySet()
    seq = ["EARTH", "VENUS", "MARS"]
    launch = (W.date_to_mjd2000("2030-01-01"), W.date_to_mjd2000("2032-12-31"))
    for seed in range(4):
        spec = W.MGASpec("EARTH", ["VENUS"], "MARS", launch, W.suggest_tof(b, seq), gens=300, restarts=2, hops=15, seed=seed)
        s = W.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
        assert s["arrival_vinf"] > 4.0 and s["dv_total"] < 5.63


def test_search_each_solves_every_problem_of_a_batch():
    """Three problems with their own bounds, or their own cost, searched together (launch periods, limits of the flight time)."""
    import numpy as np

    from halo.optimise import search_each
    wavy = lambda X: np.sum((X - 1.3) ** 2 + 0.6 * (1 - np.cos(6 * (X - 1.3))), axis=1)                   # noqa: E731
    lb, ub = np.tile([-4.0, -4.0], (3, 1)), np.tile([4.0, 4.0], (3, 1))
    lb[:, 0], ub[:, 0] = [-4.0, 0.0, 2.0], [0.0, 2.0, 4.0]
    X, f = search_each(lambda x, k: wavy(x), lb, ub, starts=4, gens=60, hops=9)
    assert np.all(X >= lb - 1e-12) and np.all(X <= ub + 1e-12)
    assert abs(f[1]) < 1e-8 and np.allclose(X[1], 1.3, atol=1e-4) and np.allclose(X[:, 1], 1.3, atol=1e-4) and np.allclose(f, wavy(X))
    cap = np.array([0.5, 1.0, 3.0])                                             # more room can never cost more
    X, f = search_each(lambda x, k: wavy(x) + 50 * np.maximum(0, x[:, 0] - cap[k]), np.tile([-4.0, -4.0], (3, 1)), np.tile([4.0, 4.0], (3, 1)),
                       starts=4, gens=60, hops=9, share=True)
    assert f[0] >= f[1] - 1e-9 >= f[2] - 2e-9 and f[2] < 1e-8
