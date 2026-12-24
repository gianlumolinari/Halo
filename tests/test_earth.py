"""The turning Earth against ERFA 2.0 (the IAU's reference routines): values of erfa.c2t06a, stored here."""
import numpy as np
import pytest

from halo import orbit as O
from halo import spice
from halo.earth import body_fixed, earth_fixed
from halo.time import EOPTable

AS = np.pi / 648000.0
# date; x and y of the pole ["] and UT1 - UTC [s]; matrix from J2000 to the Earth-fixed axes
ERFA = [("2010-06-01T07:12:00", None, [[0.9990723646, -0.043050265, -0.001041645], [0.043050234, 0.9990729076, -5.21947e-05],
                                       [0.0010429263, 7.3033e-06, 0.9999994561]]),
        ("2026-12-25T18:00:00", None, [[0.9976616167, 0.0682959867, -0.0026375621], [-0.0682958128, 0.9976651029, 0.0001560527],
                                       [0.0026420615, 2.44466e-05, 0.9999965095]]),
        ("2028-10-01T00:00:00", (0.15, 0.40, 0.05), [[0.9851573907, 0.171630921, -0.0027825263], [-0.1716302664, 0.9851613202, 0.0004741456],
                                                     [0.0028226153, 1.04577e-05, 0.9999960164]])]


@pytest.mark.parametrize("date,pole,R", ERFA)
def test_the_earth_is_turned_as_in_erfa(date, pole, R):
    spice.load_default()
    eop = None if pole is None else EOPTable([50000.0, 70000.0], [pole[0] * AS] * 2, [pole[1] * AS] * 2, [pole[2]] * 2)
    got = earth_fixed(spice.utc2et(date), eop)[0]
    assert np.abs(got - R).max() * 6378137.0 < 2.0                            # metres on the ground
    np.testing.assert_allclose(got @ got.T, np.eye(3), atol=1e-14)


def test_other_bodies_follow_spice_and_frames_can_be_named():
    import spiceypy as sp
    spice.load_default()
    et = spice.utc2et("2030-01-01T00:00:00") + np.array([0.0, 5e4])
    for name in ("MOON", "IAU_MOON", "MARS"):
        np.testing.assert_array_equal(body_fixed(name, et)[1], sp.pxform("J2000", "IAU_" + name.removeprefix("IAU_"), et[1]))
    e = np.asarray(sp.pxform("ECLIPJ2000", "J2000", 0.0))
    np.testing.assert_allclose(body_fixed("EARTH", et, "ECLIPJ2000")[0], body_fixed("EARTH", et)[0] @ e, atol=1e-15)


def test_ground_track_and_station_use_the_same_earth():
    earth = O.Body.get("EARTH")
    el = O.Elements(earth.R + 550.0, 0.001, np.radians(97.6), 1.0, 0.5, 0.0)
    et0 = spice.utc2et("2027-05-01T00:00:00")
    lon, lat = O.ground_track(el, earth, et0, np.array([700.0]))
    up = O.station_vectors(lat[0], lon[0], 0.0, earth, [et0 + 700.0])[1][0]
    r = O.states_analytic(el, earth, np.array([700.0]), frame="J2000")[0, :3]
    assert np.linalg.norm(np.cross(up, r / np.linalg.norm(r))) < 1e-12
