"""The page Building a manifold: its numbers against SciPy's integrator and against cr3bp.manifold."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import manifold_links as ML
from halo import manifold_steps as MS
from halo.models import CR3BP

CASES = [("earth-moon", "L1", "Lyapunov", 0.2, False, "secondary"), ("earth-moon", "L1", "Lyapunov", 0.2, True, "primary"),
         ("earth-moon", "L2", "halo (north)", 0.2, False, "outside"), ("sun-earth", "L2", "halo (south)", 0.15, True, "secondary")]


def rhs(mu):
    def f(_t, s):
        x, y, z, u, v, w = s
        a, b = (1 - mu) / ((x + mu) ** 2 + y * y + z * z) ** 1.5, mu / ((x - 1 + mu) ** 2 + y * y + z * z) ** 1.5
        return [u, v, w, 2 * v + x - a * (x + mu) - b * (x - 1 + mu), -2 * u + y - (a + b) * y, -(a + b) * z]
    return f


def fly(mu, x, t, **kw):
    return solve_ivp(rhs(mu), (0.0, t), x, method="DOP853", rtol=1e-13, atol=1e-13, **kw)


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}-{'stable' if c[4] else 'unstable'}")
def built(request):
    system, L, kind, size, stable, realm = request.param
    return MS.build(ML.member(ML.family(CR3BP.system(system), L, kind), size), stable=stable, realm=realm)


def test_eigenvalues(built):
    M, lam = built["monodromy"], built["eigenvalues"]
    assert np.linalg.det(M) == pytest.approx(1.0, abs=1e-4)
    assert np.prod(lam).real == pytest.approx(1.0, abs=1e-4)
    # sorted by size: the largest and the smallest are a pair, and two are 1
    assert (lam[0] * lam[-1]).real == pytest.approx(1.0, abs=1e-4)
    assert np.sort(np.abs(lam - 1.0))[1] < 2e-3
    assert built["value"] == pytest.approx(lam[-1 if built["stable"] else 0].real, rel=1e-4)


def test_monodromy_by_differences(built):
    """The columns of the matrix from two neighbouring trajectories each, by SciPy."""
    o = built["orbit"]
    h = 1e-9 if o.model.mu < 1e-4 else 1e-7
    for j in (0, 4):
        e = np.zeros(6)
        e[j] = h
        d = (fly(o.model.mu, o.x0 + e, o.period).y[:, -1] - fly(o.model.mu, o.x0 - e, o.period).y[:, -1]) / (2 * h)
        assert np.allclose(d, built["monodromy"][:, j], atol=1e-4 * np.abs(built["monodromy"]).max())


def test_direction_is_multiplied_by_the_eigenvalue(built):
    """An offset along the direction of the marked point comes back after a period, multiplied: full equations, SciPy."""
    o, d, x = built["orbit"], built["directions"][built["at"]], built["points"][built["at"]]
    lu = abs(built["multiplier"])
    size = 100.0 / o.model.lstar
    T = -o.period if built["stable"] else o.period
    y = fly(o.model.mu, x + size / lu * d, T).y[:, -1]
    assert np.linalg.norm(y[:3] - x[:3]) == pytest.approx(size, rel=5e-3)
    assert np.linalg.norm(y[:3] - x[:3] - size * d[:3]) < 5e-3 * size
    assert np.linalg.norm(d[:3]) == pytest.approx(1.0, abs=1e-7)
    assert abs(built["gradient"] @ d) < 1e-6 * np.linalg.norm(built["gradient"]) * np.linalg.norm(d)


def test_the_tube(built):
    """One trajectory from its first point to the section, by SciPy, and the Jacobi constant of all of them."""
    o, m = built["orbit"], built["orbit"].model
    day = m.tstar / 86400.0
    i = built["at"]
    assert np.linalg.norm(built["seeds"][i, :3] - built["points"][i, :3]) * m.lstar == pytest.approx(built["eps_km"], rel=1e-6)
    t = built["crossing_days"][i] / day * (-1 if built["stable"] else 1)
    y = fly(m.mu, built["seeds"][i], t).y[:, -1]
    assert np.linalg.norm(y[:3] - built["crossing"][i, :3]) * m.lstar < 1.0
    axis, value = built["plane"]
    ok = np.isfinite(built["crossing"][:, 0])
    assert ok.mean() > 0.9 and np.allclose(built["crossing"][ok, axis], value, atol=1e-10)
    if built["realm"] != "secondary":
        assert np.all(built["crossing"][ok, 0] < -m.mu)            # on the far side of the larger body
    assert np.allclose([m.jacobi(q) for q in built["crossing"][ok]], o.jacobi, atol=1e-7)


def test_the_distance_follows_the_formula(built):
    """Far from the start and before it leaves, the largest distance stays near eps lambda^(t/T)."""
    o = built["orbit"]
    T = o.period * o.model.tstar / 86400.0
    t = built["times_days"]
    k = (t > 0.1 * built["days_to_leave"]) & (t < 0.9 * built["days_to_leave"])
    # Some columns after the escape have no samples. Only reduce the tested interval.
    distances = built["away_km"][:, k]
    assert k.any() and np.isfinite(distances).any(axis=0).all()
    ratio = np.nanmax(distances, axis=0) / (built["eps_km"] * abs(built["multiplier"]) ** (t[k] / T))
    assert np.all((ratio > 0.3) & (ratio < 4.0))


def test_a_state_inside_the_cut_came_through():
    """Planar, unstable, towards the Moon: with the same Jacobi constant, a state just inside the closed curve came through the
    gap at L1 and one just outside did not."""
    from matplotlib.path import Path
    b = MS.build(ML.member(ML.family(CR3BP.system("earth-moon"), "L1", "Lyapunov"), 0.2), stable=False, realm="secondary", n=360)
    m, C = b["orbit"].model, b["orbit"].jacobi
    q = b["crossing"][:, [1, 4]]
    scale = np.ptp(q, axis=0)
    curve = Path(np.vstack([q, q[:1]]) / scale)
    x = 1.0 - m.mu

    def came_through(y, vy):
        two = x * x + y * y + 2 * (1 - m.mu) / np.hypot(x + m.mu, y) + 2 * m.mu / abs(y)

        def left(_t, z):
            return z[0] - 0.7

        def back(t, z):
            return z[0] - x if t < -1e-6 else -1.0
        left.terminal = back.terminal = True
        r = fly(m.mu, np.array([x, y, 0.0, np.sqrt(two - C - vy * vy), vy, 0.0]), -8.0, events=(left, back))
        return len(r.t_events[0]) > 0
    seen = []
    for k in range(0, 360, 24):
        along = (q[(k + 1) % 360] - q[k - 1]) / scale
        side = np.array([-along[1], along[0]]) / np.linalg.norm(along)
        for s in (-0.01, 0.01):
            p = q[k] / scale + s * side
            seen.append(bool(curve.contains_point(p)))
            assert came_through(*(p * scale)) == seen[-1], (k, s)
    assert 10 <= sum(seen) <= 20


def test_page(window):
    from test_frames_page import _check_arithmetic

    from halo.gui.manifold_text import STEPS, step_html
    p = window.page["ManifoldStepsPage"]
    window.show_page(p)
    p.compute()
    assert p._b["point"] == "L1"
    for k in range(len(STEPS)):
        p.buttons.button(k).click()
        assert p.step_at(p.slider.value())[0] == k and p.text.source().count(STEPS[k])
    n = sum(_check_arithmetic(step_html(p._b, k)) for k in range(7))
    assert n >= 5
    # the sides follow the point; a new orbit gives a new result
    p.orbit.setCurrentText("L2 halo (north)")
    assert [p.way.itemData(i) for i in range(p.way.count())] == ["secondary", "outside"]
    p.kind.setCurrentIndex(1)
    p.compute()
    assert p._b["stable"] and p._b["point"] == "L2" and not p._b["planar"]
    n = sum(_check_arithmetic(step_html(p._b, k)) for k in range(7))
    assert n >= 5
    p.system.setCurrentIndex(p.system.findData("sun-earth"))
    assert p.eps.value() == 100.0
    # playing stops at the end and starts again from the first step
    p.slider.setValue(p.slider.maximum() - 1)
    p.play.setChecked(True)
    p._tick()
    p._tick()
    assert not p.play.isChecked()
    p.play.setChecked(True)
    assert p.slider.value() == 0
    p.play.setChecked(False)
    p.open_connections()
    c = window.page["ConnectionsPage"]
    assert c.orbit.currentText() == "L2 halo (north)" and c.orbit_b.currentText() == "L1 halo (north)"
