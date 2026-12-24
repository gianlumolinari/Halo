"""Fixed-step integrators: order, symplecticity, energy over many revolutions, and the models they belong to."""
import numpy as np
import pytest

from halo import steppers as S
from halo.models import CR3BP
from halo.propagate import propagate

FIXED = [k for k, m in S.METHODS.items() if m.kernel]
J = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])


@pytest.mark.parametrize("key", FIXED)
def test_order(key):
    """The error of the position falls with the power of the step that the table on the page states."""
    m, p = S.METHODS[key], S.hilda()
    steps = {1: (4000, 8000), 2: (500, 1000), 4: (200, 400), 6: (70, 140), 8: (28, 56)}[m.order]
    (_, a), (_, b) = S.precision(p, key, 1, [n * m.evaluations for n in steps])
    assert np.log2(a / b) == pytest.approx(m.order, abs=0.35 if m.order < 8 else 0.8)


@pytest.mark.parametrize("problem", ["kepler", "hilda", "halo"])
@pytest.mark.parametrize("key", FIXED)
def test_only_the_symplectic_methods_keep_the_symplectic_form(key, problem):
    p = S.PROBLEMS[problem]()
    h, d = p.period / 40, 1e-4
    to_p = np.eye(6)
    to_p[3, 1], to_p[4, 0] = -p.w, p.w                                                 # p = v + w x q
    back = np.linalg.inv(to_p)
    z0 = to_p @ p.x0
    f = lambda z: to_p @ S.one_step(p, key, back @ z, h)                                # noqa: E731
    M = np.empty((6, 6))
    for k in range(6):
        e = np.eye(6)[k] * d
        M[:, k] = (8 * (f(z0 + e) - f(z0 - e)) - (f(z0 + 2 * e) - f(z0 - 2 * e))) / (12 * d)
    wrong = np.abs(M.T @ J @ M - J).max()
    if S.METHODS[key].symplectic:
        assert wrong < 1e-7
    else:
        assert wrong > 1e-6


def test_energy_stays_bounded_or_grows():
    p = S.kepler(0.5)
    grow = {}
    for k in ("leapfrog", "yoshida4", "yoshida6", "rk4"):
        e = S.run(p, k, 2000, 500).energy_error
        grow[k] = e[-len(e) // 10:].max() / e[: len(e) // 10].max()
    assert all(grow[k] < 1.05 for k in ("leapfrog", "yoshida4", "yoshida6"))
    assert grow["rk4"] > 5


@pytest.mark.parametrize("problem", ["hilda", "dro", "halo"])
def test_the_split_energy_is_the_three_body_problem(problem):
    """The formulation with the larger body at the origin gives the motion and the Jacobi constant of halo.models.CR3BP."""
    p = S.PROBLEMS[problem]()
    m, mu = CR3BP.system(p.system), p.gm2
    x = p.shift(p.x0)
    q = np.vstack([p.x0, np.random.default_rng(1).normal(size=(50, 6))])                  # any point, not only on the orbit
    np.testing.assert_allclose([float(m.jacobi(p.shift(z))) for z in q], -2 * p.energy(q) + mu**2, atol=1e-9)
    r = S.run(p, "kahan_li8", 1, 6000)
    s = propagate(m, x, 0.0, p.period, rtol=1e-13, atol=1e-13)
    assert np.linalg.norm(p.shift(r.x[-1]) - s.xf) < 1e-9


def test_reference_solutions():
    """Kepler's equation against DOP853, and Taylor series against DOP853."""
    for p, n in ((S.kepler(0.7), 3), (S.dro(), 3)):
        t = np.linspace(0.13, n, 25)
        s = propagate(p.model, p.shift(p.x0), 0.0, float(t[-1] * p.period), t_eval=t * p.period, rtol=3e-14, atol=3e-14)
        assert np.abs(S.reference(p, t) - p.shift(s.x, -1.0)).max() < 1e-10


def test_wisdom_holman_is_exact_for_two_bodies():
    p = S.kepler(0.3)
    r = S.run(p, "wisdom_holman", 10, 10)
    assert S.position_error(p, r).max() < 1e-10


def test_every_run_ends_at_the_last_revolution():
    p = S.kepler(0.2)
    for k in S.METHODS:
        for n, c in ((7, 333), (1, 97), (1000, 500)):
            assert S.run(p, k, n, c).revolutions[-1] == pytest.approx(n, abs=1e-12)


def test_the_page(window):
    from halo.gui.integrators_page import CHOICES
    p = window.page["IntegratorsPage"]
    window.show_page(p)
    p.compute()
    for i, (_, key, _n) in enumerate(CHOICES):
        p.which.setCurrentIndex(i)
        assert p.problem is not None and p.table.rowCount() == len(S.METHODS)
        for v in range(3):
            p.views.setCurrentIndex(v)
            p.draw()
    p.which.setCurrentIndex(1)
    assert p.ecc.isEnabled()
