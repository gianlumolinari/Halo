"""Scenario A step 5: patched-conic MGA-1DSM refined in the Sun-centred
DE440 point-mass model by multiple shooting."""
import numpy as np
import pytest

from halo import constants as C
from halo import spice
from halo.mga import MGAProblem
from halo.propagate import kepler
from halo.refine import refine_mga

X_EVEJ = [11534.403430697728, 0.5958272030124909, 0.6315251039201866, 3.999999944635257, 0.0010019342807301597,
          166.97893614754872, -1.6987483893368136, 1.4227653250407104, 0.2501386740003299, 523.3613314202166,
          4.761277388236831, 1.1000000042181968, 0.0010000346953546728, 846.7843877192586]


def test_hyperbolic_kepler_backwards():
    from halo.models import TwoBody
    from halo.propagate import propagate
    x = np.array([7000.0, 0, 0, 0, 12.0, 0])
    for dt in (-2e4, -3e5, 2e4):
        r, v = kepler(x[:3], x[3:], dt, 324859.0)
        s = propagate(TwoBody(mu=324859.0), x, 0, dt, rtol=1e-13, atol=1e-13)
        assert np.abs(np.r_[r[0], v[0]] - s.xf).max() < 1e-6


def test_evej_refines_in_the_ephemeris_model():
    mj = spice.et_to_mjd2000(spice.utc2et(["2030-01-01", "2032-12-31"]))
    prob = MGAProblem(["EARTH", "VENUS", "EARTH", "JUPITER"], t0=(float(mj[0]), float(mj[1])),
                      tof=[(80, 400), (300, 700), (600, 1500)], encoding="mga-1dsm", arrival="orbit",
                      rp_target=12 * C.RADIUS["JUPITER"], e_target=0.9, vinf=(0.0, 4.0))
    x = np.array(X_EVEJ)
    pc = prob.fitness(x[None, :])[0]
    res, info = refine_mga(prob, x)
    assert res.converged and res.residuals[-1] < 1e-9
    assert abs(info["r_arr"] - prob.rp_target) < 1.0                 # km: capture periapsis reached
    assert abs(info["total"] - pc) / pc < 0.2                         # same Delta-v class as patched conics
    assert abs(info["vinf_dep"] - 4.0) < 0.5


def test_didymos_rendezvous_refines_with_target_spk(tmp_path):
    from pathlib import Path
    from halo import export
    from halo.mga import Body
    from halo.optimise import optimise
    from halo.smallbody import JD_J2000
    d = np.load(Path(__file__).parent / "data" / "mode_m_65803.npz")
    sid = str(d["spkid"])
    spk = export.write_spk(tmp_path / "did.bsp", int(sid), 10, "ECLIPJ2000", (d["jd"] - JD_J2000) * C.DAY, d["X"])
    spice.load(str(spk))
    # JPL Mode M minimum: departure MJD 60930, TOF 500 d
    t0 = 60930.0 - 51544.0
    prob = MGAProblem(["EARTH", sid], t0=(t0 - 20, t0 + 20), tof=[(450, 550)], encoding="mga", arrival="rendezvous",
                      bodies=[Body.planet("EARTH"), Body(sid, 1e-9, 0.4, 0.5)], maxrev=2, slot=3)
    r = optimise(prob, "jde", pop=20, gens=150, seed=0)
    res, info = refine_mga(prob, r.x)
    assert res.converged
    pc = prob.decode(r.x)
    assert abs(info["dv_arr"] - pc["vinf_in"][-1]) < 0.1        # km/s, ephemeris vs patched conics
    assert abs(info["vinf_dep"] - pc["vinf_out"][0]) < 0.1


@pytest.mark.slow
def test_evej_min_dv_refinement_respects_flyby_altitudes():
    mj = spice.et_to_mjd2000(spice.utc2et(["2030-01-01", "2032-12-31"]))
    prob = MGAProblem(["EARTH", "VENUS", "EARTH", "JUPITER"], t0=(float(mj[0]), float(mj[1])),
                      tof=[(80, 400), (300, 700), (600, 1500)], encoding="mga-1dsm", arrival="orbit",
                      rp_target=12 * C.RADIUS["JUPITER"], e_target=0.9, vinf=(0.0, 4.0))
    x = np.array(X_EVEJ)
    _, feas = refine_mga(prob, x)
    res, info = refine_mga(prob, x, mode="min-dv")
    assert res.converged and res.residuals[-1] < 1e-9
    assert info["total"] < feas["total"]
    floors = {b.name: b.safe_radius - b.radius for b in prob.bodies}
    assert all(info["flyby_altitudes"][k] >= floors[k] - 1.0 for k in info["flyby_altitudes"])
    # flyby nodes in (v_inf, r_p, B-plane angle): the second phase (vanishing DSMs
    # made continuous) ends at a KKT point, and the zero impulses are optimal
    assert res.info.get("kkt_certified") is True
    assert all(v <= 1.0 for v in res.info.get("zero_impulse_multiplier_norms", []))
    assert info["total"] < 2.26


@pytest.mark.slow
def test_min_dv_does_not_depend_on_round_off():
    """A start that differs by parts in 10^10 gives the minimum of the test above."""
    mj = spice.et_to_mjd2000(spice.utc2et(["2030-01-01", "2032-12-31"]))
    prob = MGAProblem(["EARTH", "VENUS", "EARTH", "JUPITER"], t0=(float(mj[0]), float(mj[1])),
                      tof=[(80, 400), (300, 700), (600, 1500)], encoding="mga-1dsm", arrival="orbit",
                      rp_target=12 * C.RADIUS["JUPITER"], e_target=0.9, vinf=(0.0, 4.0))
    res, info = refine_mga(prob, np.array(X_EVEJ) * (1 + 2e-10), mode="min-dv")
    assert res.info["kkt_certified"] and info["total"] == pytest.approx(2.249, abs=2e-3)


def test_slow_departure_starts_on_the_escape_hyperbola():
    """Launch v_inf below 0.5 km/s: the first patch lies on the outgoing
    hyperbola from a 200 km perigee near the sphere of influence (formerly
    refused); a v_inf of zero has no escape hyperbola and is refused."""
    from halo.refine import mga_patch_points
    mj = spice.et_to_mjd2000(spice.utc2et(["2030-01-01", "2032-12-31"]))
    prob = MGAProblem(["EARTH", "VENUS", "EARTH", "JUPITER"], t0=(float(mj[0]), float(mj[1])),
                      tof=[(80, 400), (300, 700), (600, 1500)], encoding="mga-1dsm", arrival="orbit",
                      rp_target=12 * C.RADIUS["JUPITER"], e_target=0.9, vinf=(0.0, 4.0))
    x = np.array(X_EVEJ)
    x[3] = 0.1
    pts, ets = mga_patch_points(prob, x)[:2]
    rel = pts[0] - spice.state("EARTH", ets[0], "SUN", "ECLIPJ2000")
    soi = C.SMA["EARTH"] * (C.GM["EARTH"] / C.GM["SUN"]) ** 0.4
    assert abs(np.linalg.norm(rel[:3]) - 0.9 * soi) < 1.0
    v2 = rel[3:] @ rel[3:] - 2 * C.GM["EARTH"] / np.linalg.norm(rel[:3])
    assert abs(np.sqrt(v2) - 0.1) < 1e-6 and rel[:3] @ rel[3:] > 0          # escaping, v_inf 0.1 km/s
    x[3] = 0.0
    with pytest.raises(ValueError, match="launch v_inf"):
        mga_patch_points(prob, x)


def test_bplane_chart_round_trip_and_geometry():
    from halo.refine import bplane_from_state, periapsis_from_bplane
    mu = 324859.0                                       # Venus
    rng = np.random.default_rng(1)
    for _ in range(20):
        vinf, rp, beta = rng.normal(size=3) * 4, 6400 + 2e4 * rng.random(), rng.uniform(-3, 3)
        x = periapsis_from_bplane(vinf, rp, beta, mu)
        assert abs(x[:3] @ x[3:]) < 1e-9 * np.linalg.norm(x[:3]) * np.linalg.norm(x[3:])   # periapsis
        v2, rp2, b2 = bplane_from_state(x, mu)
        assert np.abs(v2 - vinf).max() < 1e-12 and abs(rp2 - rp) < 1e-8
        assert abs(np.angle(np.exp(1j * (b2 - beta)))) < 1e-12
        # far back along the hyperbola: velocity along the asymptote, offset at angle beta in the B-plane
        r, v = kepler(x[:3], x[3:], -3e8, mu)
        S = vinf / np.linalg.norm(vinf)
        T = np.cross(S, [0, 0, 1.0])
        T /= np.linalg.norm(T)
        B = r[0] - (r[0] @ S) * S
        assert np.linalg.norm(v[0] / np.linalg.norm(v[0]) - S) < 1e-5
        assert abs(np.angle(np.exp(1j * (np.arctan2(B @ np.cross(S, T), B @ T) - beta)))) < 1e-5


def test_reduced_newton_with_bounds_and_a_curved_constraint():
    """Closest point of the sphere |x| = 2 to (3, 1, 0.5) with x2 <= 0.3: known in closed form."""
    from halo.solvers import reduced_newton
    q = np.array([3.0, 1.0, 0.5])
    r = reduced_newton(lambda x: ((x - q) @ (x - q), 2 * (x - q)), lambda x: (np.array([x @ x - 4.0]), 2 * x[None]),
                       lambda x, m, Z: 2 * (1 + m[0]) * Z.T @ Z, [0.5, 0.1, 1.9], [-3, -3, -3], [3, 0.3, 3], gain=1e-14)
    a = np.sqrt((4 - 0.09) / (9 + 0.25))
    assert r.success and np.allclose(r.x, [3 * a, 0.3, 0.5 * a], atol=1e-6)
