"""GTOP Cassini1 as coded in pagmo1 (halo.gtop): swing-by inversion,
transcription of the analytic ephemerides, and the published best value."""
import numpy as np
import pytest

from halo import gtop, spice

# local optimum found from the region of GTOP's published solution, with T2 measured from the
# epoch at which the Venus-Venus arc reaches 360 degrees (bit-exact floats)
X_BEST = np.array([float.fromhex(h) for h in (
    "-0x1.8adca59628133p+9", "0x1.3c721017d3849p+7", "0x1.c162c8995a7b9p+8",
    "0x1.b5f20f3a23560p+5", "0x1.001ac5935455fp+10", "0x1.1c8646b1a9a72p+12")])
# [-789.7238033, 158.2227790, 449.3858734, 54.7431931, 1024.4183091, 4552.3922593]


def test_pow_swingby_inverse_recovers_periapsis():
    rng = np.random.default_rng(0)
    vin, vout = rng.uniform(1, 15, 200), rng.uniform(1, 15, 200)
    rp = rng.uniform(0.02, 3.0, 200) / np.minimum(vin, vout) ** 2       # normalised by mu
    alpha = np.arcsin(1 / (1 + rp * vin**2)) + np.arcsin(1 / (1 + rp * vout**2))
    dv, rp2 = gtop.pow_swingby_inv(vin, vout, alpha)
    assert np.allclose(rp2, rp, rtol=1e-8)
    assert np.allclose(dv, np.abs(np.sqrt(vout**2 + 2 / rp) - np.sqrt(vin**2 + 2 / rp)), rtol=1e-8)


def test_gtop_ephemerides_follow_de440():
    # GTOP's epoch t (days) corresponds to MJD2000 t + 0.5 (its T counts from J2000 noon); mean
    # elements of date, so the angle to DE440 grows with precession: < 0.4 deg over 1997-2011
    # (a transcription error in a coefficient would show as degrees)
    for ip, name in ((2, "VENUS"), (3, "EARTH"), (5, "JUPITER BARYCENTER"), (6, "SATURN BARYCENTER")):
        for t in (-1000.0, 0.0, 2000.0, 4000.0):
            s = gtop.planet_state(t, ip)[0]
            d = spice.state(name, spice.mjd2000_to_et(t + 0.5), "SUN", "ECLIPJ2000")
            ang = np.degrees(np.arccos(s[:3] @ d[:3] / np.linalg.norm(s[:3]) / np.linalg.norm(d[:3])))
            assert ang < 0.4 and abs(np.linalg.norm(s[:3]) / np.linalg.norm(d[:3]) - 1) < 5e-3, (name, t, ang)


def test_cassini1_reaches_published_best():
    p = gtop.cassini1()
    lb, ub = p.bounds()
    assert np.all(X_BEST >= lb) and np.all(X_BEST <= ub)
    d = p.details(X_BEST)
    assert abs(d["total"] - 4.9307) < 1e-4                  # GTOP: 4.9307 km/s; here 4.930730
    assert d["penalty"] == 0.0 and abs(d["rp"][0] - 6351.8) < 1e-3   # first Venus swing-by at the threshold
    # T2 is 0.005 d below the 360-degree edge: past it, the single-revolution arc flips to the short way
    x = X_BEST.copy()
    x[2] += 0.01
    assert p.fitness(x[None])[0] > 50.0


def test_published_optimum_sits_just_below_the_venus_venus_edge():
    p = gtop.cassini1()
    lb, ub = p.bounds()
    e = gtop.transfer_angle_edge(X_BEST[0] + X_BEST[1], 1, lb[2], ub[2], w=0.9)[0]
    assert 0.004 < e - X_BEST[2] < 0.006                     # 0.005 d below the 360-degree edge (second wrap)
    E = gtop.EdgeLeg(p, 1)
    z = np.r_[X_BEST[:2], np.log10(e - X_BEST[2]), X_BEST[3:], 0.9]
    assert np.allclose(E.to_x(z)[0], X_BEST, atol=1e-6) and abs(E.fitness(z[None])[0] - 4.930730) < 1e-5


@pytest.mark.slow
def test_edge_search_finds_the_published_best_unaided():
    """jDE on the Venus-Venus edge parameterisation (one of the cases the
    all-legs search runs) reaches 4.9307 km/s; plain jDE stops at 5.3034."""
    r = gtop.edge_search(legs=[1], seeds=(0,), pop=70, gens=3000, workers=1, progress=lambda *a: None)
    assert abs(r["f"] - 4.9307) < 2e-4
