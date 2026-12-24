"""Central-body J2 in the ephemeris model: nodal regression of a LEO."""
import numpy as np

from halo import constants as C
from halo.models import EphemerisNBody
from halo.propagate import propagate

J2_EARTH = 1.08262668e-3


def _node(x):
    h = np.cross(x[:3], x[3:])
    return np.arctan2(h[0], -h[1])


def test_nodal_regression_matches_secular_theory():
    R = C.RADIUS["EARTH"]
    eph = EphemerisNBody(center="EARTH", bodies=("MOON",), et_ref=8.5e8, lstar=R, span=(-1, 3), eps=0.0,
                         gm={"EARTH": C.GM["EARTH"], "MOON": C.GM["MOON"]}, j2=J2_EARTH, j2_radius=R, slot=5)
    a, inc = R + 700.0, np.radians(51.6)
    v = np.sqrt(C.GM["EARTH"] / a)
    x0 = np.array([a, 0, 0, 0, v * np.cos(inc), v * np.sin(inc)])
    days = 2.0
    s = propagate(eph, eph.from_dim(x0), 0.0, eph.tau(8.5e8 + days * 86400))
    dnode = np.unwrap([_node(x0), _node(eph.to_dim(s.xf))])[1] - _node(x0)
    n = np.sqrt(C.GM["EARTH"] / a**3)
    rate = -1.5 * n * J2_EARTH * (R / a) ** 2 * np.cos(inc)
    expected = rate * days * 86400
    # osculating vs mean elements: agreement to a few percent over two days
    assert abs(dnode - expected) / abs(expected) < 0.05
    # STM with J2 against finite differences
    s2 = propagate(eph, eph.from_dim(x0), 0.0, 0.2, stm=True)
    d = np.zeros(6)
    d[0] = 1e-7
    fd = (propagate(eph, eph.from_dim(x0) + d, 0.0, 0.2).xf - propagate(eph, eph.from_dim(x0) - d, 0.0, 0.2).xf) / 2e-7
    assert np.abs(fd - s2.stm[:, 0]).max() < 1e-5 * np.abs(s2.stm[:, 0]).max()
