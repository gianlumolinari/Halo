"""Poincaré maps, resonant orbits and their manifolds."""
import numpy as np
import pytest

from halo import poincare as P
from halo.models import CR3BP

EM = CR3BP.system("earth-moon")


@pytest.mark.parametrize("kind", P.SECTIONS)
def test_points_and_states_are_inverse_and_keep_the_jacobi_constant(kind):
    u, v = (np.array([-150.0, 10.0, 77.0]), np.array([0.40, 0.48, 0.62])) if kind == "periapsis" else (np.array([0.25, 0.4, 0.5]) * (1 if kind == "up" else -1), np.array([0.3, -0.6, 0.1]))
    x = P.state_at(EM, kind, u, v, 3.15)
    assert np.allclose(EM.jacobi(x), 3.15, atol=1e-13)
    a, b = P.coordinates(EM, kind, x)
    assert np.allclose(a, u, atol=1e-10) and np.allclose(b, v, atol=1e-12)


def test_no_state_where_the_motion_is_forbidden():
    assert np.isnan(P.state_at(EM, "up", 0.8, 0.0, 3.3)[0, 0])


def test_order_and_chaos():
    m = P.compute(EM, 3.15, "periapsis", orbits=40, crossings=300)
    assert len(m.u) == 40 and 15 <= m.regular.sum() <= 32
    # centre of the 3:1 island, and a start next to the unstable orbit
    x = P.state_at(EM, "periapsis", [60.0, 0.3], [0.48, 0.473], 3.15)
    _, _, _, end, p = P.follow(EM, "periapsis", x, 600, growth=True)
    assert end[0] == 0 and p[0] < P.ORDERED < p[1]


def test_section_points_do_not_depend_on_the_stretches():
    x = P.state_at(EM, "periapsis", 30.0, 0.62, 3.15)
    a, b = P.follow(EM, "periapsis", x, 60, tol=1e-12), P.follow(EM, "periapsis", x, 60, tol=1e-12, growth=True)
    assert len(a[0][0]) == len(b[0][0]) == 60
    assert np.allclose(a[1][0], b[1][0], atol=1e-7) and np.allclose(a[2][0], b[2][0], atol=1e-6)


@pytest.mark.parametrize("system,C", [("earth-moon", 3.15), ("sun-jupiter", 3.03), ("jupiter-europa", 3.0)])
@pytest.mark.parametrize("p,q", [(2, 1), (3, 1)])
def test_resonant_orbits_come_in_pairs(system, C, p, q):
    m = CR3BP.system(system)
    o = P.resonant_orbits(m, C, p, q)
    assert [r.stable for r in o] == [True, False]
    for r in o:
        assert len(P.section_points(r.orbit, "periapsis")) == p
        assert abs(r.C - C) < 1e-12 and r.orbit.periodicity_error() < 1e-7
        assert abs(r.orbit.period / (2 * np.pi * q) - 1) < 0.3


def test_manifold_leaves_the_orbit_along_the_unstable_direction():
    o = P.resonant_orbits(EM, 3.15, 3, 1)[1]
    u, v = P.manifold(o, "periapsis", n=60, extra=0)
    w = P.section_points(o.orbit, "periapsis")
    d = np.min([np.hypot(((u - a + 180) % 360 - 180) / 180, v - b) for a, b in w], axis=0)
    assert d.min() < 5e-4 and 0.05 < d.max() < 2.5
    with pytest.raises(ValueError):
        P.manifold(P.resonant_orbits(EM, 3.15, 3, 1)[0], "periapsis")


def test_the_mirror_image_is_the_stable_manifold():
    """A point of the mirrored curve comes to the orbit forwards in time."""
    o = P.resonant_orbits(EM, 3.15, 3, 1)[1]
    u, v = P.manifold(o, "periapsis", n=20, extra=-1)
    us, vs = P.mirror("periapsis", u, v)
    x = P.state_at(EM, "periapsis", us, vs, o.C)
    U, V, _, _ = P.follow(EM, "periapsis", x[np.isfinite(x[:, 0])], 12)
    w = P.section_points(o.orbit, "periapsis")
    near = lambda a, b: np.min([np.hypot(((a - c + 180) % 360 - 180) / 180, b - e) for c, e in w], axis=0)  # noqa: E731
    first, best = near(us, vs)[np.isfinite(x[:, 0])], np.array([near(a, b).min() for a, b in zip(U, V)])
    far = first > 5e-3
    assert far.sum() > 5 and np.median(best[far] / first[far]) < 0.2
