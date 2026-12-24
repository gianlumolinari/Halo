"""Departure options: hyperbola targeting, lunar gravity-assist node,
manifold-aware porkchop."""
import numpy as np

from halo import constants as C
from halo import cr3bp, spice
from halo import departure as dp
from halo.models import CR3BP, TwoBody
from halo.propagate import propagate


def test_hyperbola_through_point_has_the_requested_asymptote():
    rng = np.random.default_rng(3)
    for _ in range(20):
        r = rng.normal(size=3) * 3e5
        s = rng.normal(size=3) * 1.5
        for v in dp.hyperbola_through_point(r, s):
            assert np.abs(dp.vinf_of(r, v) - s).max() < 1e-10
            # far along the hyperbola the velocity tends to s
            sol = propagate(TwoBody(mu=C.GM["EARTH"]), np.r_[r, v], 0, 2e8, rtol=1e-12, atol=1e-12)
            assert np.linalg.norm(sol.xf[3:] - s) < 1e-2


def test_lga_saves_delta_v_at_low_vinf():
    et = spice.utc2et("2027-03-01")
    vinf = 1.2 * np.array([0.6, 0.7, 0.2]) / np.linalg.norm([0.6, 0.7, 0.2])
    res = dp.lga_departure(vinf, et, window_days=8)
    L = res["lga"]
    assert L["total_dv"] < res["direct_dv"]
    assert L["rp_moon"] >= C.RADIUS["MOON"] + 100.0 - 1e-6
    assert abs(L["et_flyby"] - et) <= 8 * 86400
    assert np.abs(dp.vinf_of(L["r_moon"], L["v_out"]) - vinf).max() < 1e-9
    v = L["verification"]
    assert v["ok"] and v["apogee_km"] >= v["moon_distance_km"] - 1e-6


def test_tli_reachability_at_apogee():
    """Just inside, at and just beyond the apogee of the trans-lunar orbit:
    reachable, tangent (radial speed zero, kept), unreachable."""
    r_leo = C.RADIUS["EARTH"] + 200.0
    mu = C.GM["EARTH"]
    C3 = -1.95
    apo = 2 * (-mu / C3) - r_leo
    assert dp.tli_reachable(apo * (1 - 1e-9), C3, r_leo)
    assert dp.tli_reachable(apo, C3, r_leo)
    assert not dp.tli_reachable(apo * (1 + 1e-9), C3, r_leo)
    rM = np.array([apo, 0.0, 0.0])
    v = dp._tli_velocity_at(rM, C3, 0.3, r_leo)
    assert v is not None and abs(v @ rM) / apo < 1e-6               # tangent case retained
    assert dp._tli_velocity_at(rM * (1 + 1e-9), C3, 0.3, r_leo) is None
    assert dp._tli_velocity_at(rM * 1.0001, C3, 0.3, r_leo) is None


def test_lga_rejects_moon_beyond_apogee_regression():
    """Review case (1 March 2027, 200 km parking orbit): the search used to
    report a 25.1 m/s saving on a trans-lunar orbit whose apogee (355,786 km)
    lies inside the Moon's distance (398,756 km), by clamping a negative
    radial speed squared to zero. Any candidate returned now reaches the Moon
    and passes the independent two-body reconstruction."""
    et = spice.utc2et("2027-03-01")
    vinf = np.array([-0.42776160, 0.32379107, 0.59344701])
    res = dp.lga_departure(vinf, et)
    L = res["lga"]
    if L is not None:
        v = L["verification"]
        assert v["ok"] and v["apogee_km"] >= v["moon_distance_km"] - 1e-6
        assert v["reconstruction_error_km"] < 1.0 and v["perigee_radius_error_km"] < 1.0
        assert abs(L["saving"] - 0.0251) > 1e-3
    assert res["direct_dv"] > 0
    # the old candidate itself fails the reconstruction
    from halo.departure import verify_lga
    bad = dict(L or {}, et_flyby=float(et), C3_tli=-2.2, psi=0.0,
               r_moon=spice.state("MOON", float(et), "EARTH", "J2000")[:3], v_out=np.zeros(3))
    chk = verify_lga(bad, vinf, r_leo=C.RADIUS["EARTH"] + 200.0,
                     moon_state=lambda t: spice.state("MOON", t, "EARTH", "J2000"))
    assert not chk["ok"] and "apogee" in chk["reason"]


def test_manifold_porkchop_exit_states_and_grid():
    se = CR3BP.from_bodies("SUN", "EARTH")
    fam = cr3bp.lyapunov_family(se, "L2", n=40, ax_km=1e5)
    Ay = np.array([o.dimensional()["Ay_km"] for o in fam.orbits])
    po = fam[int(np.argmin(abs(Ay - 6e5)))]
    tau, X = dp.manifold_exits(po, branch=1, n=40, exit_radius_km=3e6)
    r = np.linalg.norm(X[:, :3] - [1 - se.mu, 0, 0], axis=1) * se.lstar
    assert len(tau) > 30 and np.abs(r - 3e6).max() < 1e-3
    mp = dp.manifold_porkchop(po, "MARS", np.linspace(9800, 10100, 11), np.linspace(150, 350, 9), n=40,
                              exit_radius_km=3e6)
    assert np.isfinite(mp["manifold_cost"]).all() and mp["manifold_cost"].shape == (11, 9)
