"""Rotation matrices against SPICE, and the written-out products against the numbers."""
import numpy as np
import pytest
import spiceypy as sp

from halo import rotations as R

RNG = np.random.default_rng(3)


@pytest.mark.parametrize("axes", R.EULER_SEQUENCES)
def test_all_twelve_sequences_against_spice(axes):
    """SPICE's eul2m(a3, a2, a1, i3, i2, i1) = [a3]_i3 [a2]_i2 [a1]_i1: the same matrix, and the same angles back."""
    s = R.Sequence.of(axes, "abc")
    for _ in range(20):
        a = RNG.uniform(-np.pi, np.pi, 3)
        C = s.matrix(a)
        theirs = sp.eul2m(a[2], a[1], a[0], int(axes[2]), int(axes[1]), int(axes[0]))
        assert np.abs(C - theirs).max() < 1e-14
        first, second, third, singular = R.euler_angles(C, axes)
        t3, t2, t1 = sp.m2eul(theirs, int(axes[2]), int(axes[1]), int(axes[0]))
        assert not singular
        for mine, spice in ((first, t1), (second, t2), (third, t3)):
            assert abs(np.angle(np.exp(1j * (mine - spice)))) < 1e-9


@pytest.mark.parametrize("axes", R.EULER_SEQUENCES)
def test_gimbal_lock_still_gives_the_matrix(axes):
    for lock in ((0.0, np.pi) if axes[0] == axes[2] else (np.pi / 2, -np.pi / 2)):
        s = R.Sequence.of(axes, "abc")
        C = s.matrix([0.7, lock, -0.4])
        a, b, c, singular = R.euler_angles(C, axes)
        assert singular and np.abs(s.matrix([a, b, c]) - C).max() < 1e-9


@pytest.mark.parametrize("case", [c.key for c in R.CASES])
def test_written_out_product_is_the_matrix(case):
    c = R.case(case)
    s = R.Sequence(c.turns)
    for _ in range(5):
        a = RNG.uniform(-3, 3, len(c.turns))
        values = {t.name: x for t, x in zip(c.turns, a)}
        E = np.array([[R.evaluate(p, values) for p in row] for row in s.expressions()])
        assert np.abs(E - s.matrix(a)).max() < 1e-14


def test_text_of_the_classical_matrix():
    """The elements of R3(ω) R1(i) R3(Ω), for example Curtis, 3rd ed. (2014), eq. 4.49."""
    T = R.Sequence.of("313", ["Ω", "i", "ω"]).symbolic()
    assert set(T[2]) == {"sin i sin Ω", "−sin i cos Ω", "cos i"}
    assert T[0][2] == "sin ω sin i" and T[1][2] == "cos ω sin i"
    assert T[0][0].replace("−", "+").count("+") == 1 and "cos ω cos Ω" in T[0][0]


def test_ecliptic_matrix_of_spice():
    c = R.case("ecliptic")
    C = R.Sequence(c.turns).matrix([R.OBLIQUITY])
    assert np.abs(C - sp.pxform("J2000", "ECLIPJ2000", 0.0)).max() < 1e-15


def test_perifocal_matrix_gives_the_state_of_spice():
    """conics gives the state for the elements; in the perifocal axes it must be (p cos ν, p sin ν, 0)/(1 + e cos ν)."""
    mu, rp, e, inc, node, w = 398600.4418, 7000.0, 0.3, 0.9, 0.7, 1.2
    x = sp.conics([rp, e, inc, node, w, 0.8, 0.0, mu], 0.0)
    r = R.Sequence(R.case("perifocal").turns).matrix([node, inc, w]) @ x[:3]
    nu = np.arctan2(r[1], r[0])
    assert abs(r[2]) < 1e-9 and abs(np.linalg.norm(r) - rp * (1 + e) / (1 + e * np.cos(nu))) < 1e-8


def test_east_north_up_is_right():
    lon, lat = 0.4, -0.8
    E, N, U = R.Sequence(R.case("enu").turns).matrix([lon, lat])
    up = np.array(sp.latrec(1.0, lon, lat))
    east = np.cross([0, 0, 1], up)
    assert np.allclose(U, up) and np.allclose(E, east / np.linalg.norm(east)) and np.allclose(N, np.cross(U, E))


def test_axis_angle_and_quaternion_against_spice():
    for _ in range(50):
        C = R.Sequence.of("313", "abc").matrix(RNG.uniform(-np.pi, np.pi, 3))
        axis, angle = R.axis_angle(C)
        assert np.abs(sp.axisar(axis, angle) - C.T).max() < 1e-12       # axisar turns the vector, C turns the axes
        assert np.allclose(C @ axis, axis, atol=1e-12)
        assert np.allclose(sp.q2m(R.quaternion(C)), C.T, atol=1e-12)


def test_velocity_in_turning_axes():
    """The state matrix against a numerical derivative, and SPICE's rav2xf."""
    w, C0 = 7.3e-5, R.elementary(3, 0.9)
    M = R.state_matrix(C0, [0, 0, w])
    r, v = np.array([7000.0, 1200.0, -300.0]), np.array([-1.0, 7.2, 0.4])
    at = lambda t: R.elementary(3, 0.9 + w * t) @ (r + v * t)  # noqa: E731
    numeric = (at(0.5) - at(-0.5)) / 1.0
    assert np.abs((M @ np.r_[r, v])[3:] - numeric).max() < 1e-6
    assert np.abs(sp.rav2xf(C0, [0, 0, w]) - M).max() < 1e-15


def test_geostationary_satellite_stands_still_over_the_ground():
    c = R.case("earthfixed")
    x = R.state_matrix(R.elementary(3, 0.0), [0, 0, c.rate]) @ np.r_[c.vector, c.velocity]
    assert np.linalg.norm(x[3:]) < 1e-4                                # km/s; 3.07 km/s in inertial axes
