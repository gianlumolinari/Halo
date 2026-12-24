"""Unit and GUI verification tests for Halo v0.3.x research additions:
  1. ER3BP, BCR4BP (BCP) models & Multi-Model Fidelity Lab
  2. Ross & Roberts-Tsoukkas (AAS 25-621) (k1,k2) cyclers & CyclersPage
  3. Three-Body Moon Tours patched-Δv continuous geometry
  4. CR3BP Synodic frames + Direction Cosine Matrices (DCMs) in Frame Studio
  5. L-Point Low-Thrust (to asteroids/moons/planets) & End-to-End Mission Composer
  6. 3D Launch Windows, Azimuth/Elevation, & Animated 3D Rocket Ascent
"""
from __future__ import annotations

import numpy as np
import pytest


# ----------------------------------------- Pillar 1: ER3BP, BCR4BP & Fidelity
def test_er3bp_reduces_to_cr3bp_and_exact_jacobian():
    from halo.models import CR3BP, ER3BP

    cr = CR3BP.system("earth-moon")
    er0 = ER3BP.system("earth-moon", e=0.0, nu0=0.0)
    x0 = np.array([1.0220215127, 0.01, -0.1820967615, 0.02, -0.1032563411, -0.01])
    assert np.allclose(cr.f(0.0, x0), er0.f(0.0, x0), atol=1e-13)
    assert np.allclose(cr.A(0.0, x0), er0.A(0.0, x0), atol=1e-12)

    # Analytical Jacobian matches central finite difference at nonzero e and nu
    er = ER3BP.system("sun-mars", nu0=0.85)
    assert er.e > 0.09
    J_an = er.A(0.85, x0)
    h = 1e-7
    J_fd = np.column_stack([(er.f(0.85, x0 + h * np.eye(6)[j]) - er.f(0.85, x0 - h * np.eye(6)[j])) / (2 * h) for j in range(6)])
    assert np.max(np.abs(J_an - J_fd)) < 1e-7

    # Kepler time <-> nu and pulsating <-> synodic exact round-trips
    taus = np.linspace(-8.0, 15.0, 41)
    nus = er.time_to_nu(taus)
    assert np.allclose(er.nu_to_time(nus), taus, atol=1e-12)
    xp = er.synodic_to_pulsating(x0, 0.85)
    assert np.allclose(er.pulsating_to_synodic(xp, 0.85), x0, atol=1e-13)


def test_bcr4bp_and_fidelity_lab():
    from halo import fidelity as F
    from halo.models import BCR4BP

    # BCR4BP works for non-Earth-Moon systems too
    b_mars = BCR4BP.system("sun-mars", theta_s0=0.4, eps=1.0)
    assert b_mars.fourth_body == "JUPITER"
    b_eu = BCR4BP.system("jupiter-europa", theta_s0=1.2, eps=1.0)
    assert b_eu.fourth_body == "SUN"

    seed = F.get_archetype_seed("Near-rectilinear halo orbit, L2 (9:2)")
    r_open = F.compare_models(
        "earth-moon", seed["x0_syn"], 6.6,
        models=("kepler", "cr3bp", "er3bp", "bcr4bp", "de440"),
        mode="open_loop", n_samples=80,
    )
    for k in ("kepler", "cr3bp", "er3bp", "bcr4bp", "de440"):
        assert r_open["results"][k]["ok"]

    r_tr = F.compare_models(
        "earth-moon", seed["x0_syn"], 6.6,
        models=("cr3bp", "er3bp", "bcr4bp"),
        mode="transition", n_samples=80,
    )
    assert r_tr["results"]["er3bp"]["converged"]
    assert r_tr["results"]["bcr4bp"]["converged"]
    assert r_tr["results"]["er3bp"]["residual"] < 1e-9

    sw = F.sweep_model_parameter("earth-moon", seed["x0_syn"], 6.6, sweep_kind="theta_s0", n_points=5)
    assert len(sw["values"]) == 5 and np.all(np.isfinite(sw["max_drift_km"]))


# ----------------------------------------- Pillar 2: Ross AAS 25-621 Cyclers
def test_ross_aas_25_621_benchmarks_are_linearly_stable():
    from halo import discovery as D

    for kl in ((1, 1), (2, 1), (3, 1), (3, 2), (3, 3)):
        orb = D.ross_benchmark(kl)
        assert orb.klass == kl
        assert orb.prograde
        assert orb.defect < 1e-8
        assert abs(orb.nu) < 1.0, f"{kl} planar nu={orb.nu} should be < 1"
        assert orb.altitude2_km > 0.0


# ----------------------------------------- Pillar 3: Three-Body Moon Tour Patch
def test_moon_tour_three_body_patched_continuity():
    from halo import tours, tours3b

    sysm = tours.MoonSystem.system("jupiter")
    t = tours3b.tube_transfer(sysm, "ganymede", "europa", n=80, apses=3)
    p = t["patched"]
    assert p["from_xy"].ndim == 2 and p["to_xy"].ndim == 2
    if len(p["bridge_xy"]) > 1:
        assert np.linalg.norm(p["from_xy"][-1] - p["bridge_xy"][0]) < 1.0
        assert np.linalg.norm(p["bridge_xy"][-1] - p["to_xy"][0]) < 1.0
        assert p["burn2_xy"] is not None
    else:
        assert np.linalg.norm(p["from_xy"][-1] - p["to_xy"][0]) < 1.0


# ----------------------------------------- Pillar 6: 3D Launch Windows & Ascent
def test_launch_windows_and_3d_ascent():
    from halo import launch_window as lw

    ksc = lw.LAUNCH_SITES["Kennedy Space Center / LC-39A (USA)"]
    wins = lw.compute_launch_windows(ksc.lat_deg, ksc.lon_deg, 51.64, 115.0, "2028-10-01T00:00:00", n_days=3)
    assert len(wins) == 6
    asc_w = next(w for w in wins if w["node"] == "ascending")
    assert 43.0 < asc_w["az_inertial_deg"] < 47.0
    assert asc_w["az_rot_deg"] < asc_w["az_inertial_deg"]  # Earth rotation pulls azimuth north/counterclockwise
    assert asc_w["dogleg_dv_ms"] == 0.0

    # Launching from KSC (28.6°) into equatorial 5.2° requires a dogleg
    w_eq = lw.compute_launch_windows(ksc.lat_deg, ksc.lon_deg, 5.2, 90.0, "2028-10-01T00:00:00", n_days=1)[0]
    assert not w_eq["in_plane"] and w_eq["dogleg_dv_ms"] > 2000.0

    asc = lw.illustrate_ascent(
        "Falcon 9 (ASDS, approx.)", ksc.lat_deg, ksc.lon_deg, ksc.alt_km,
        asc_w["utc"].replace(" UTC", ""), 420.0, 420.0, 51.64, 115.0, node="ascending",
    )
    assert abs(asc["alt_km"][asc["n_pow"] - 1] - 420.0) < 2.0
    assert abs(asc["el_deg"][0] - 90.0) < 1e-3
    assert 30.0 < asc["az_deg"][40] < 55.0
    assert [e["name"] for e in asc["events"]] == ["Liftoff", "First stage ends", "Fairing", "Orbit"]
    assert not {"v_kms", "accel_g", "q_kpa"} & set(asc)                      # nothing that a drawing cannot know
    r = asc["r_eci_km"][asc["n_pow"]:]                                       # after the insertion: the target plane
    i, O = np.radians(51.64), np.radians(115.0)
    assert np.abs(r @ [np.sin(O) * np.sin(i), -np.cos(O) * np.sin(i), np.cos(i)]).max() < 1e-6 * np.linalg.norm(r[0])


@pytest.mark.parametrize("site", range(10))
@pytest.mark.parametrize("inc,raan", [(51.64, 115.0), (97.79, 75.0), (30.0, 300.0)])
def test_launch_times_put_the_site_in_the_plane(site, inc, raan):
    """At each launch time the geodetic site (WGS-84) lies in the target plane, and the orbit passes it in the direction given."""
    import spiceypy as sp

    from halo import launch_window as lw
    from halo import spice
    from halo.earth import body_fixed
    s = list(lw.LAUNCH_SITES.values())[site]
    spice.load_default()
    i, O = np.radians(inc), np.radians(raan)
    h = np.array([np.sin(O) * np.sin(i), -np.cos(O) * np.sin(i), np.cos(i)])
    wins = lw.compute_launch_windows(s.lat_deg, s.lon_deg, inc, raan, "2028-10-01T00:00:00", n_days=2)
    assert len(wins) == 4 and wins[0]["et"] >= spice.utc2et("2028-10-01T00:00:00") - 1200.0
    for w in wins:
        r = body_fixed("EARTH", w["et"])[0].T @ sp.georec(np.radians(s.lon_deg), np.radians(s.lat_deg), 0.0, 6378.137, 1 / 298.257223563)
        u = r / np.linalg.norm(r)
        off = abs(np.degrees(np.arcsin(u @ h)))
        lat = abs(lw.geocentric_latitude(s.lat_deg))
        if w["in_plane"]:
            assert off < 1e-3
            pole = body_fixed("EARTH", w["et"])[0][2]
            east = np.cross(pole, u) / np.linalg.norm(np.cross(pole, u))
            v = np.cross(h, u)
            az = np.degrees(np.arctan2(v @ east, v @ np.cross(u, east))) % 360.0
            assert abs((az - w["az_inertial_deg"] + 180.0) % 360.0 - 180.0) < 1.0 and (np.cos(np.radians(az)) > 0) == (w["node"] == "ascending")
        else:
            assert abs(off - (lat - min(inc, 180.0 - inc))) < 0.2 and w["dogleg_dv_ms"] > 0.0


# ----------------------------------------- GUI Smoke Tests (offscreen)
