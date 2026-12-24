"""Sun-B1 bicircular model."""
import numpy as np

from halo.models import BCP_SB1, CR3BP
from halo.propagate import propagate


def test_reduces_to_sun_emb_cr3bp_when_earth_moon_coincide():
    m = BCP_SB1(a_em=0.0)
    cr = CR3BP(mu=m.mu)
    x0 = np.array([1.01, 0.0, 0.0, 0.0, 0.01, 0.0])
    assert np.abs(propagate(m, x0, 0, 0.5).xf - propagate(cr, x0, 0, 0.5).xf).max() < 1e-12


def test_jacobian_and_body_positions():
    m = BCP_SB1(theta0=0.3)
    x = np.array([1.0 - m.mu + 0.002, 0.001, 0.0005, 0.0, 0.01, 0.0])
    A = m.A(0.7, x)
    fd = np.zeros((6, 6))
    for j in range(6):
        d = np.zeros(6)
        d[j] = 1e-8
        fd[:, j] = (m.f(0.7, x + d) - m.f(0.7, x - d)) / 2e-8
    assert np.abs(A - fd).max() < 1e-4 * np.abs(A).max()
    rE, rM = m.body_positions(0.0)
    assert abs(np.linalg.norm(rM - rE) - m.a_em) < 1e-15
    # synodic month: the Earth-Moon line returns after 2 pi / omega_em (about 29.5 days)
    assert abs(2 * np.pi / m.omega_em * m.tstar / 86400 - 29.5) < 0.2
