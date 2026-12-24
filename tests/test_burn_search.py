"""The small optimisation of one burn, after the example of ESA's GODOT tutorial."""
import numpy as np
import pytest

from halo import burn_search as B


def test_the_burn_reaches_the_target():
    for p in (B.Problem(), B.Problem(free=True), B.Problem(a=20000, e=0.4, a_target=42164, free=True)):
        for t in (0.05, 0.37, 0.8):
            r, v, dv = p.after(t, 0.4)
            assert 1 / (2 / np.linalg.norm(r) - v @ v / p.mu) == pytest.approx(p.a_target, rel=1e-11)
            assert np.linalg.norm(dv) == pytest.approx(float(p.cost([t, 0.4 / (np.pi / 2)][: p.n_vars])), rel=1e-12)


def test_the_state_repeats_after_a_period_and_starts_at_the_true_anomaly():
    p = B.Problem()
    r, v = p.state(0.0)
    assert np.allclose(p.state(1.0)[0], r, atol=1e-7)
    P, Q = p.axes()
    assert np.arctan2(r @ Q, r @ P) == pytest.approx(p.nu, abs=1e-12)
    h = 1e-6
    assert np.allclose((p.state(h)[0] - p.state(-h)[0]) / (2 * h * p.period), v, atol=1e-6)


def test_searches_that_follow_the_slope_end_in_the_nearest_valley():
    p = B.Problem()
    for m in ("descent", "newton"):
        assert p.search(m, (0.30,))[-1]["x"][0] == pytest.approx(0.16059, abs=1e-4)
        assert p.search(m, (0.55,))[-1]["x"][0] == pytest.approx(0.67217, abs=1e-4)
    assert p.search("population")[-1]["x"][0] == pytest.approx(0.16059, abs=1e-3)
    assert p.best()["cost"] == pytest.approx(0.1044197, abs=1e-7)


@pytest.mark.parametrize("e", [0.02, 0.3])
def test_with_a_free_direction_the_best_burn_is_at_the_closest_point_along_the_velocity(e):
    p = B.Problem(a=10000, e=e, a_target=14000, free=True)
    rp = p.a * (1 - e)
    by_hand = np.sqrt(p.mu * (2 / rp - 1 / p.a_target)) - np.sqrt(p.mu * (2 / rp - 1 / p.a))
    for m, s in (("descent", (0.3, 0.5)), ("newton", (0.6, -0.4)), ("population", (0, 0))):
        assert p.search(m, s, steps=80)[-1]["cost"] == pytest.approx(by_hand, abs=2e-6)
    assert p.best()["cost"] == pytest.approx(by_hand, rel=1e-10) and abs(p.best()["x"][1]) < 1e-5


def test_the_cost_never_rises():
    p = B.Problem(free=True)
    for m in B.METHODS:
        c = [s["cost"] for s in p.search(m, (0.45, 0.9))]
        assert np.all(np.diff(c) <= 1e-15)
