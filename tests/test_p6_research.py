"""Gravity of irregular bodies and non-gravitational accelerations."""
from __future__ import annotations

import math
import numpy as np

from halo import proximity


def test_proximity_ellipsoid_polyhedron_and_nongrav():
    # Triaxial ellipsoid reduces to point mass when a = b = c
    mu = 1e-4
    r = np.array([2.0, -1.5, 3.0])
    a_ell = proximity.triaxial_ellipsoid_accel(r, mu, 0.5, 0.5, 0.5)
    a_pm = -mu * r / np.linalg.norm(r) ** 3
    assert np.allclose(a_ell, a_pm, rtol=1e-13)
    # Werner-Scheeres polyhedron on icosphere (subdiv=2) matches point mass of same volume & rho
    verts, faces = proximity.icosphere_mesh(radius=1.0, subdivisions=2)
    rho = 2000.0
    pg = proximity.polyhedron_gravity([5.0, 1.0, -2.0], verts, faces, rho)
    mu_poly = proximity.G_KM * rho * 1e9 * pg["volume_km3"]
    r_p = np.array([5.0, 1.0, -2.0])
    assert abs(pg["solid_angle_sum"]) < 1e-12  # outside -> Laplacian omega sum == 0
    assert np.linalg.norm(pg["accel"] - (-mu_poly * r_p / np.linalg.norm(r_p) ** 3)) / np.linalg.norm(pg["accel"]) < 1e-3
    # Inside point has solid_angle_sum == 4*pi
    pg_in = proximity.polyhedron_gravity([0.1, 0.0, 0.0], verts, faces, rho)
    assert abs(abs(pg_in["solid_angle_sum"]) - 4.0 * math.pi) < 1e-10
    # Mascon
    Um, am, Gm = proximity.mascon_gravity([5.0, 0, 0], [[0, 0, 0]], [1.0], gradient=True)
    assert abs(np.trace(Gm)) < 1e-14
    # Marsden & Yarkovsky
    ang = proximity.marsden_nongrav_accel([1.5e8, 0, 0], [0, 30.0, 0], 1e-8, -1e-9)
    assert np.linalg.norm(ang) > 0
    assert proximity.yarkovsky_dadt(1.126, 0.2, 178.0, 0.49) < 0.0
