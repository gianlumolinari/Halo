"""Tour refinement on the Galilean ephemeris (NOE-5-2023). Skipped when the
kernels are not in kernels/tours/."""
from pathlib import Path

import numpy as np
import pytest

from halo import tours_eph as TE

K = Path(__file__).resolve().parents[1] / "kernels"
KERNELS = [K / "naif0012.tls", K / "tours" / "noe-5-2023_20200101_20500101.bsp", K / "de440s.bsp",
           K / "pck00011.tpc"]
pytestmark = pytest.mark.skipif(not all(k.is_file() for k in KERNELS), reason="satellite kernels not present")
DAY = 86400.0


@pytest.fixture(scope="module")
def chain():
    return TE.refine_pump_sequence(KERNELS, "jupiter", "ganymede", 6.0, 200 * DAY, 14.4 * DAY,
                                   "2032-03-01T00:00:00", alt_min=300.0, model="kepler")


def test_ephemeris_interpolation_and_utc(chain):
    import spiceypy as sp
    eph = chain["ephemeris"]
    for k in KERNELS[:2]:
        sp.furnsh(str(k))
    try:
        et = eph.et0 + 12.3456 * DAY
        ref = sp.spkezr("GANYMEDE", et, "ECLIPJ2000", "NONE", "JUPITER")[0]
        assert sp.et2utc(et, "ISOC", 0) == eph.utc(et)
    finally:
        for k in KERNELS[:2]:
            sp.unload(str(k))
    s = eph.state("ganymede", et)
    assert np.linalg.norm(s[:3] - ref[:3]) < 1e-3 and np.linalg.norm(s[3:] - ref[3:]) < 1e-5


def test_kepler_chain_closes_near_the_design(chain):
    o, seq = chain["refined"], chain["patched"]
    assert o["converged"] and len(o["flybys"]) == len(seq["legs"]) + 1
    assert o["position_error"] < 20.0 and o["vinf_mismatch"] < 1e-5          # km, km/s
    # independent check of each leg: SciPy two-body integration from the mid state to both flybys
    from scipy.integrate import solve_ivp
    mu = chain["ephemeris"].system.gm
    t = o["times"]
    for i, x in enumerate(o["mid"]):
        tm = 0.5 * (t[i] + t[i + 1])
        for te in (t[i], t[i + 1]):
            y = solve_ivp(lambda _, y: np.r_[y[3:], -mu * y[:3] / np.linalg.norm(y[:3]) ** 3], (tm, te), x,
                          method="DOP853", rtol=1e-12, atol=1e-9).y[:, -1]
            assert np.linalg.norm(y[:3] - chain["ephemeris"].pos("ganymede", te)) < 25.0
    # stays the designed tour: excess speed, flyby altitudes, timing, in the moon's plane
    for f, l in zip(o["flybys"][1:-1], seq["legs"][1:]):
        assert abs(f["vinf_in"] - 6.0) < 0.05
        assert abs(f["altitude"] - l["flyby_altitude"]) < 0.1 * (l["flyby_altitude"] + 2634.0)
        assert f["feasible"]
    assert max(abs(f["time_shift"]) for f in o["flybys"]) < 3600.0
    assert max(l["inc"] for l in o["legs"]) < np.radians(0.2)
    for l, p in zip(o["legs"], seq["legs"]):
        assert abs(l["period"] / p["period"] - 1.0) < 2e-3


def test_j2_acceleration_is_the_gradient_of_its_potential(chain):
    eph = chain["ephemeris"]
    j2, re = TE.J2["JUPITER"]
    mu, k = eph.system.gm, eph.pole
    assert abs(np.linalg.norm(k) - 1.0) < 1e-12

    def U(r):                                    # point mass + J2 only
        rn = np.linalg.norm(r)
        s = (r @ k) / rn
        return mu / rn * (1.0 - j2 * (re / rn) ** 2 * 0.5 * (3.0 * s * s - 1.0))

    bare = TE.Ephemeris.__new__(TE.Ephemeris)
    bare.system, bare.pole, bare._spl, bare.sun = eph.system, k, {}, None
    r = np.array([4.1e5, -6.3e5, 2.2e5])
    h = 1.0
    grad = np.array([(U(r + h * e) - U(r - h * e)) / (2 * h) for e in np.eye(3)])
    assert np.allclose(bare.acceleration(0.0, r), grad, rtol=1e-7, atol=1e-13)


@pytest.mark.slow
def test_perturbed_chain(chain):
    eph, kep = chain["ephemeris"], chain["refined"]
    o = TE.refine(eph, dict(moons=kep["moons"], times=kep["times"], mid=kep["mid"]), model="perturbed",
                  alt_min=300.0)
    assert o["converged"] and o["position_error"] < 20.0 and o["vinf_mismatch"] < 1e-5
    # perturbations move the flybys by minutes and the excess speed by about 0.1 km/s
    assert max(abs(a - b) for a, b in zip(o["times"], kep["times"])) < 3600.0
    assert all(abs(f["vinf_in"] - 6.0) < 0.2 for f in o["flybys"][1:])


def test_page_refine_button():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    if TE.default_kernels("jupiter") is None:
        pytest.skip("app kernel folder has no satellite ephemeris")
    from halo.gui.app import MainWindow
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    try:
        p = w.page["MoonToursPage"]
        w.show_page(p)
        assert not p.b_refine.isEnabled()
        p.run()
        assert p.b_refine.isEnabled()
        p.refine()
        assert len(p.result["refined"]["flybys"]) == 5 and "2032-03-01" in p.out_txt.toPlainText()
        p.planet.setCurrentText("Saturn")
        assert not p.b_refine.isEnabled()
    finally:
        w.close()
