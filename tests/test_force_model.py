"""The elliptic problem and gravity fields in Fortran, shadows, and the Taylor integrator with the state transition matrix."""
from math import factorial

import numpy as np
import pytest

from halo import _kernels as K
from halo import constants as C
from halo import spice
from halo.gravity import GravityField, pole_axes, read_field, rotation
from halo.models import CR3BP, ER3BP, EphemerisNBody, TwoBody, model_from_dict
from halo.propagate import propagate, propagate_batch, propagate_taylor

J = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
X0 = np.array([1.022, 0.015, -0.182, 0.012, -0.103, 0.008])


# ---- elliptic three-body problem
@pytest.mark.parametrize("nu", [0.0, 0.7, 2.1, np.pi])
def test_elliptic_kernel_is_the_formula_in_python(nu):
    m = ER3BP.system("earth-moon")
    y = K.md_rhs(m.kernel_id, m.params(), nu, np.r_[X0, np.eye(6).ravel(order="F")])
    np.testing.assert_allclose(y[:6], m.f(nu, X0), atol=1e-14)
    np.testing.assert_allclose(y[6:42].reshape(6, 6, order="F"), m.A(nu, X0), atol=1e-12)


def test_elliptic_problem_forwards_backwards_and_in_a_batch():
    m = ER3BP.system("earth-moon")
    a = propagate(m, X0, 0.0, 2.5, stm=True, rtol=1e-13, atol=1e-13)
    b = propagate(m, a.xf, 2.5, 0.0, stm=True, rtol=1e-13, atol=1e-13)
    assert np.abs(b.xf - X0).max() < 1e-11 and np.abs(b.stm @ a.stm - np.eye(6)).max() < 1e-9
    assert np.linalg.det(a.stm) == pytest.approx(1.0, abs=1e-11)                        # no divergence in these coordinates
    many = propagate_batch(m, np.vstack([X0, X0 + 1e-3]), 0.0, 2.5, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(many.xf[0], a.xf, atol=1e-12)


def test_without_eccentricity_it_is_the_circular_problem():
    a = propagate(ER3BP.system("earth-moon", e=0.0), X0, 0.0, 2.0, rtol=1e-13, atol=1e-13).xf
    np.testing.assert_allclose(a, propagate(CR3BP.system("earth-moon"), X0, 0.0, 2.0, rtol=1e-13, atol=1e-13).xf, atol=1e-13)


def test_an_equilateral_point_stays_in_the_elliptic_problem():
    """In pulsating coordinates L4 is an equilibrium for any eccentricity (Szebehely, Theory of Orbits, Ch. 10)."""
    m = ER3BP.system("earth-moon", e=0.3)
    x = np.array([0.5 - m.mu, np.sqrt(3) / 2, 0, 0, 0, 0])
    assert np.abs(m.f(1.234, x)).max() < 1e-15


# ---- Taylor series with the state transition matrix
@pytest.mark.parametrize("model, x0, tf", [(TwoBody(mu=1.0), np.array([1.2, 0.1, 0.3, -0.1, 0.85, 0.2]), 3.0), (CR3BP.system("earth-moon"), X0, 1.5)])
def test_taylor_transition_matrix(model, x0, tf):
    x, phi, n = propagate_taylor(model, x0, 0.0, tf, stm=True)
    s = propagate(model, x0, 0.0, tf, stm=True, rtol=1e-13, atol=1e-13)
    assert n > 0 and np.abs(x - s.xf).max() < 1e-11 and np.abs(phi - s.stm).max() < 1e-8
    B = np.eye(6)                                                                        # velocity to momentum in the turning frame
    if model.kernel_id == 2:
        B[3, 1], B[4, 0] = -1.0, 1.0
    M = B @ phi @ np.linalg.inv(B)
    assert np.abs(M.T @ J @ M - J).max() < 1e-10
    np.testing.assert_allclose(propagate_taylor(model, x0, 0.0, tf)[0], x, atol=1e-13)


# ---- gravity fields
def _potential(C_, S_, mu, R, r):
    """Without the point mass, from the solid harmonics by recursion (Montenbruck and Gill, Satellite Orbits, eqs. 3.29 to 3.31)."""
    N = len(C_) - 1
    x, y, z = r
    r2 = x * x + y * y + z * z
    V, W = np.zeros((N + 1, N + 1), complex), np.zeros((N + 1, N + 1), complex)
    V[0, 0] = R / np.sqrt(r2)
    for m in range(N + 1):
        if m:
            V[m, m] = (2 * m - 1) * R / r2 * (x * V[m - 1, m - 1] - y * W[m - 1, m - 1])
            W[m, m] = (2 * m - 1) * R / r2 * (x * W[m - 1, m - 1] + y * V[m - 1, m - 1])
        for n in range(m + 1, N + 1):
            for Q in (V, W):
                Q[n, m] = (2 * n - 1) / (n - m) * z * R / r2 * Q[n - 1, m] - ((n + m - 1) / (n - m) * R * R / r2 * Q[n - 2, m] if n - 2 >= m else 0)
    u = 0
    for n in range(2, N + 1):
        for m in range(n + 1):
            k = np.sqrt((2 - (m == 0)) * (2 * n + 1) * factorial(n - m) / factorial(n + m))
            u += k * (C_[n, m] * V[n, m] + S_[n, m] * W[n, m])
    return mu / R * u


def _field(N=8, **kw):
    rng = np.random.default_rng(3)
    A, B = (np.tril(rng.normal(size=(N + 1, N + 1))) * 1e-6 for _ in range(2))
    A[:2] = B[:2] = 0
    B[:, 0] = 0
    A[2, 0] = -4.84e-4
    return GravityField("random", C.GM["EARTH"], 6378.0, A, B, **kw)


def test_field_is_the_gradient_of_the_potential():
    g = _field()
    for r in ([4200.0, -3500.0, 4800.0], [100.0, 20.0, 7000.0], [-6500.0, 1.0, 0.0]):
        a, G = g.acceleration(r)
        ref = [_potential(g.C, g.S, g.mu, g.radius, np.array(r) + 1e-20j * e).imag / 1e-20 for e in np.eye(3)]
        np.testing.assert_allclose(a, ref, atol=1e-13 * np.abs(ref).max() + 1e-18)
        h = 0.05
        num = np.column_stack([(g.acceleration(r + h * e)[0] - g.acceleration(r - h * e)[0]) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(G, num, atol=1e-7 * np.abs(G).max())
        assert np.abs(G - G.T).max() < 1e-15 * np.abs(G).max() + 1e-20 and abs(np.trace(G)) < 1e-13 * np.abs(G).max()         # Laplace


def test_field_at_the_pole_and_its_turning():
    g = _field()
    a, G = g.acceleration([0.0, 0.0, 7000.0])
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(G))
    r = np.array([4200.0, -3500.0, 4800.0])
    t = 1234.0
    turning = _field(w0=0.4, wdot=7.3e-5, rpole=pole_axes([0.2, -0.1, 1.0]))
    w = 0.4 + 7.3e-5 * t
    Q = np.array([[np.cos(w), np.sin(w), 0], [-np.sin(w), np.cos(w), 0], [0, 0, 1]]) @ turning.rpole
    np.testing.assert_allclose(turning.acceleration(r, t)[0], Q.T @ g.acceleration(Q @ r)[0], atol=1e-19)


def test_rotation_of_the_body_axes():
    from halo.earth import body_fixed
    spice.load_default()
    for body, off in (("EARTH", 1e-7), ("MARS", 1e-7), ("MOON", 1e-5)):                    # the Moon rocks a little
        et = spice.utc2et("2030-01-01T00:00:00")
        Q, w0, rate = rotation(body, et)
        for t in (0.0, 3000.0):
            w = w0 + rate * t
            R = np.array([[np.cos(w), np.sin(w), 0], [-np.sin(w), np.cos(w), 0], [0, 0, 1]]) @ Q
            assert np.abs(R - body_fixed(body, et + t)[0]).max() < off


def test_a_zonal_field_flies_like_j2():
    et = spice.utc2et("2030-01-01T00:00:00") if spice.load_default() is None else 0.0
    j2, R, pole = 1.0826e-3, 6378.0, (0.1, -0.2, 0.97)
    kw = dict(center="EARTH", bodies=("MOON", "SUN"), et_ref=et, lstar=7000.0, span=(-1, 2), figure=False)
    a = EphemerisNBody(**kw, j2=j2, j2_radius=R, pole=pole, slot=4)
    b = EphemerisNBody(**kw, gravity_field=GravityField.zonal(a.gm["EARTH"], R, j2=j2, pole=pole, slot=2), slot=4)
    x0 = a.from_dim(np.array([7000.0, 0, 0, 0, 4.0, 6.4]))
    s, t = (propagate(m, x0, 0.0, float(m.tau(et + 86400.0)), stm=True, rtol=1e-13, atol=1e-13) for m in (a, b))
    assert np.abs(s.xf - t.xf).max() * 7e6 < 1e-3 and np.abs(s.stm - t.stm).max() < 1e-6 * np.abs(s.stm).max()
    c = model_from_dict(b.to_dict())                                                    # a saved project keeps the field
    assert c.key() == b.key() != a.key()
    np.testing.assert_array_equal(c.f(0.1, x0), b.f(0.1, x0))


def test_files(tmp_path):
    from halo import gmat
    g = _field(4)
    (tmp_path / "a.cof").write_text(gmat.field_file(g.mu, g.radius, g.C, g.S))
    rows = "".join(f"gfc {n} {m} {g.C[n, m]:.16e} {g.S[n, m]:.16e} 0 0\n" for n in range(2, 5) for m in range(n + 1)).replace("e", "D", 1)
    (tmp_path / "a.gfc").write_text(f"modelname test\nearth_gravity_constant {g.mu * 1e9:.12e}\nradius {g.radius * 1e3}\nmax_degree 4\nnorm fully_normalized\nend_of_head\n{rows}")
    for f in ("a.cof", "a.gfc"):
        d = read_field(tmp_path / f)
        np.testing.assert_allclose(d["C"], g.C, rtol=1e-13)
        np.testing.assert_allclose(d["S"], g.S, rtol=1e-13)
        assert d["mu"] == pytest.approx(g.mu, rel=1e-12) and d["radius"] == pytest.approx(g.radius, rel=1e-12)
        assert read_field(tmp_path / f, degree=3, order=1)["C"].shape == (4, 4)
    (tmp_path / "b.gfc").write_text("norm unnormalized\n")
    with pytest.raises(ValueError, match="fully normalised"):
        read_field(tmp_path / "b.gfc")


# ---- sunlight and shadow
def test_shadow_from_full_light_to_none():
    spice.load_default()
    et = spice.utc2et("2028-03-20T00:00:00")
    sun = spice.state("SUN", et, "EARTH", "J2000").ravel()[:3]
    u = sun / np.linalg.norm(sun)
    side = np.cross(u, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    kw = dict(center="EARTH", bodies=("SUN",), et_ref=et, lstar=6378.137, slot=4)
    dark = EphemerisNBody(**kw)
    k = 1.3 * 0.02 * 4.56e-6 * C.AU**2 * 1e-3

    def light(shadow, x):
        m = EphemerisNBody(**kw, srp_k=k, srp_shadow=shadow)
        return np.linalg.norm(m.f(0.0, np.r_[x, 0, 0, 0])[3:] - dark.f(0.0, np.r_[x, 0, 0, 0])[3:])
    for shadow in ("cylindrical", "conical"):
        assert light(shadow, -2.0 * u) < 1e-6 * light("none", -2.0 * u) and light(shadow, 2.0 * u) == pytest.approx(light("none", 2.0 * u), rel=1e-12)
    part = [light("conical", -6.6 * u + d * side) / light("none", -6.6 * u + d * side) for d in np.linspace(0.96, 1.04, 9)]
    assert part[0] < 1e-6 and part[-1] == pytest.approx(1.0, abs=1e-9) and np.all(np.diff(part) >= -1e-12) and 0.3 < part[4] < 0.7
