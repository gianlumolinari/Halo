"""Synodic frames against SPICE's own frames defined by two vectors, against the bodies themselves and against each other."""
import numpy as np
import pytest
import spiceypy as sp

from halo import spice, synodic as S
from halo.models import CR3BP

RNG = np.random.default_rng(7)
DATES = ("1999-05-05T03:00:00", "2028-01-20T12:00:00", "2041-10-31T00:00:00")
PAIRS = [k for k, f in S.FRAMES.items() if f.synodic]
INERTIAL = [k for k, f in S.FRAMES.items() if not f.synodic]


@pytest.fixture(scope="module")
def spice_frames():
    """The same axes as parameterized dynamic frames of SPICE: x along the position of P2 as seen from P1, y towards its velocity."""
    spice.load_default()
    names = {}
    for k, key in enumerate(PAIRS):
        p1, p2 = (spice.naif(q) for q in S.FRAMES[key].pair)
        name, code = f"HALO_TEST_{k}", 1899100 + k
        p = f"FRAME_{code}_"
        sp.lmpool([s for s in (
            f"FRAME_{name} = {code}", f"{p}NAME = '{name}'", f"{p}CLASS = 5", f"{p}CLASS_ID = {code}", f"{p}CENTER = '{p1}'",
            f"{p}RELATIVE = 'J2000'", f"{p}DEF_STYLE = 'PARAMETERIZED'", f"{p}FAMILY = 'TWO-VECTOR'", f"{p}PRI_AXIS = 'X'",
            f"{p}PRI_VECTOR_DEF = 'OBSERVER_TARGET_POSITION'", f"{p}PRI_OBSERVER = '{p1}'", f"{p}PRI_TARGET = '{p2}'", f"{p}PRI_ABCORR = 'NONE'",
            f"{p}SEC_AXIS = 'Y'", f"{p}SEC_VECTOR_DEF = 'OBSERVER_TARGET_VELOCITY'", f"{p}SEC_OBSERVER = '{p1}'", f"{p}SEC_TARGET = '{p2}'",
            f"{p}SEC_ABCORR = 'NONE'", f"{p}SEC_FRAME = 'J2000'")])
        names[key] = name
    return names


@pytest.mark.parametrize("key", PAIRS)
@pytest.mark.parametrize("axes", ("J2000", "ECLIPJ2000"))
def test_axes_and_their_rate_against_spice(spice_frames, key, axes):
    """The 6 x 6 matrix of SPICE holds the direction cosines and their derivative, -[omega]x C."""
    for utc in DATES:
        et = spice.utc2et(utc)
        a = S.axes_of(key, et, axes)
        M = sp.sxform(axes, spice_frames[key], et)
        assert np.abs(a.C - M[:3, :3]).max() < 1e-12
        r, v = RNG.normal(size=3) * a.L, RNG.normal(size=3) * a.L * a.omega[2]
        q, qdot = a.turn(r, v)
        theirs = M @ np.r_[r, v]
        assert np.abs(q - theirs[:3]).max() < 1e-11 * a.L
        assert np.abs(qdot - theirs[3:]).max() < 1e-7 * a.L * a.omega[2]


def test_the_tilt_of_the_orbit_plane_is_needed(spice_frames):
    """Without omega_x, the turn of the plane of the Moon's orbit, the velocity is off by more than 1 m/s at the distance of the Moon."""
    et = max(spice.utc2et("2028-01-01") + 86400 * np.arange(0, 180.0), key=lambda e: abs(S.axes_of("EM", e).omega[0]))
    a = S.axes_of("EM", et)
    v = np.zeros(3)
    r = a.C.T @ [0.0, a.L, 0.0]
    theirs = (sp.sxform("ECLIPJ2000", spice_frames["EM"], et) @ np.r_[r, v])[3:]
    q, qdot = a.turn(r, v)
    flat = a.C @ v - np.cross([0.0, 0.0, a.omega[2]], q)
    assert np.linalg.norm(qdot - theirs) < 1e-8 and np.linalg.norm(flat - theirs) > 1e-3


@pytest.mark.parametrize("key", PAIRS)
def test_the_two_bodies_stand_still(key):
    f = S.FRAMES[key]
    for utc in DATES:
        et = spice.utc2et(utc)
        mu = S.pair_mu(key)
        for body, x in ((f.pair[0], -mu), (f.pair[1], 1 - mu)):
            for old in INERTIAL:
                i = S.FRAMES[old]
                state = np.zeros(6) if body == i.centre else spice.state(body, et, i.centre, i.axes)
                assert np.abs(S.convert(state, et, old, key) - [x, 0, 0, 0, 0, 0]).max() < 1e-9


@pytest.mark.parametrize("old", S.FRAMES)
@pytest.mark.parametrize("new", S.FRAMES)
def test_there_and_back_and_through_a_third_frame(old, new):
    et = spice.utc2et(DATES[1])
    x = np.array([1.1, 0.05, -0.08, 0.02, 0.18, 0.01])
    start = S.convert(x, et, "EM", old)
    there = S.convert(start, et, old, new)
    size = np.maximum(np.abs(start), np.r_[[np.linalg.norm(start[:3])] * 3, [np.linalg.norm(start[3:])] * 3])
    assert np.all(np.abs(S.convert(there, et, new, old) - start) < 1e-9 * size)
    direct = S.convert(x, et, "EM", new)
    size = np.r_[[np.linalg.norm(direct[:3])] * 3, [np.linalg.norm(direct[3:])] * 3]
    assert np.all(np.abs(there - direct) < 1e-9 * size)


def test_same_as_the_conversion_used_for_ephemeris_orbits():
    """halo.spice.synodic_to_inertial takes the rate of the axes from a numerical derivative of the matrix."""
    x = np.array([1.02, 0.0, -0.18, 0.0, -0.1, 0.0])
    for utc in DATES:
        et = spice.utc2et(utc)
        theirs = spice.synodic_to_inertial(x, et, "EARTH", "MOON", "J2000")
        mine = S.convert(x, et, "EM", "J2000/EARTH")
        assert np.abs(mine[:3] - theirs[:3]).max() < 1e-5 and np.abs(mine[3:] - theirs[3:]).max() < 1e-8


def test_velocity_is_the_derivative_of_the_position():
    """A spacecraft on a straight line in inertial axes, seen from Sun–Earth axes a little before and after."""
    et, h = spice.utc2et(DATES[1]), 200.0
    x = np.array([4.0e5, 1.2e6, -2.0e5, 0.4, -0.9, 0.3])
    at = lambda t: S.convert(np.r_[x[:3] + t * x[3:], x[3:]], et + t, "ECLIPJ2000/EARTH", "SE*")  # noqa: E731
    a = S.axes_of("SE*", et)
    numeric = (at(h)[:3] - at(-h)[:3]) / (2 * h) * a.tu
    # the Earth, the origin of the inertial axes, is not on a straight line: at() uses its real motion
    assert np.abs(numeric - at(0.0)[3:]).max() < 1e-8


def test_circular_orbits_against_the_formulas_of_the_book():
    """Koon et al., eqs. (5.3.15)-(5.3.21): out of one rotating frame about a common body and into the other. The common body
    here is the barycentre of the Earth and the Moon, the second body of the Sun–Earth problem of Halo."""
    m, s = CR3BP.system("earth-moon"), CR3BP.system("sun-earth")
    T = S.circular()
    x = np.array([1.12, 0.03, -0.05, 0.01, 0.17, 0.02])
    for theta in (0.0, 0.7, 2.9, 5.1):
        for turn_s in (0.0, 1.3):                                      # the direction of the Sun–Earth line does not matter
            th = theta + turn_s
            c, d = np.cos(th), np.sin(th)
            R = np.array([[c, -d], [d, c]])
            Rdot = np.array([[-d, -c], [c, -d]])
            pos, vel = R @ x[:2], Rdot @ x[:2] + R @ x[3:5]            # inertial, small units
            k, g = m.lstar / s.lstar, m.tstar / s.tstar
            pos, vel = k * pos, k / g * vel                            # inertial, large units
            c, d = np.cos(turn_s), np.sin(turn_s)
            R = np.array([[c, -d], [d, c]])
            Rdot = np.array([[-d, -c], [c, -d]])
            rot = R.T @ pos
            vrot = R.T @ (vel - Rdot @ rot)
            out = T.forward(x, theta)
            assert np.allclose(out[:2], rot + [1 - s.mu, 0], atol=1e-14) and np.allclose(out[3:5], vrot, atol=1e-13)
            assert np.isclose(out[2], k * x[2]) and np.isclose(out[5], k / g * x[5])
        assert np.allclose(T.back(T.forward(x, theta), theta), x, atol=1e-12)


def test_circular_orbits_are_the_limit_of_the_real_ones():
    """Axes made from two circular orbits in one plane give the formula for circular orbits."""
    T, x = S.circular(), np.array([1.12, 0.03, -0.05, 0.01, 0.17, 0.02])
    m, s = CR3BP.system("earth-moon"), CR3BP.system("sun-earth")

    def orbit(l, t, angle, mu):
        c, d, n = np.cos(angle), np.sin(angle), 1 / t
        r = l * np.array([c, d, 0.0])
        return S.Axes(r, l * n * np.array([-d, c, 0.0]), -n * n * r, mu)
    a, b = orbit(m.lstar, m.tstar, 2.2, m.mu), orbit(s.lstar, s.tstar, 0.9, s.mu)
    r, v = a.turn_back(*a.scale_back(x[:3], x[3:]))
    # barycentre of the small pair = second body of the large one, at (1 - mu) R from the barycentre of the large pair
    q = b.scale(*b.turn(r + (1 - s.mu) * b.R, v + (1 - s.mu) * b.V))
    assert np.allclose(np.r_[q], T.forward(x, 1.3), atol=1e-12)


def test_steps_of_a_conversion_add_up():
    et = spice.utc2et(DATES[1])
    c = S.conversion([1.12, 0.0, 0.02, 0.0, 0.15, 0.0], et, "EM", "SE")
    assert np.allclose(c.C, c.b.C @ c.a.C.T) and np.isclose(np.linalg.det(c.C), 1.0)
    # the tilt between the two orbit planes is the inclination of the Moon's orbit to the ecliptic, 4.99 to 5.30 degrees
    assert 4.9 < np.degrees(np.arccos(c.C[2, 2])) < 5.4
    assert abs(c.result[0] - 1) < 0.004 and np.linalg.norm(c.result[1:3]) < 0.004
