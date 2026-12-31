"""Orbit basics (halo.orbit): elements, secular J2, eclipses, Moon cycles."""
import json
from pathlib import Path

import numpy as np
import pytest
import spiceypy as sp

from halo import constants as C
from halo import orbit as O
from halo import spice

DATA = Path(__file__).parent / "data"
EARTH = O.Body.get("EARTH")


def test_elements_round_trip_including_near_circular_and_equatorial():
    rng = np.random.default_rng(1)
    for _ in range(200):
        el = O.Elements(rng.uniform(6600, 50000), rng.uniform(0, 0.9), rng.uniform(0.01, 3.13),
                        rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi))
        back = O.Elements.from_state(el.state(EARTH.mu), EARTH.mu)
        assert back.state(EARTH.mu) == pytest.approx(el.state(EARTH.mu), rel=1e-11, abs=1e-8)
        assert back.a == pytest.approx(el.a, rel=1e-12)
    for el in (O.Elements(7000, 0.0, 0.5, 1.0, 0.0, 2.0), O.Elements(7000, 0.1, 0.0, 0.0, 1.0, 2.0)):
        back = O.Elements.from_state(el.state(EARTH.mu), EARTH.mu)
        assert back.state(EARTH.mu) == pytest.approx(el.state(EARTH.mu), abs=1e-8)
    M = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    assert O.true_to_mean(O.mean_to_true(M, 0.7), 0.7) == pytest.approx(M, abs=1e-12)


def test_sun_synchronous_frozen_and_repeat_track():
    a = EARTH.R + 700.0
    assert np.degrees(O.sso_inclination(a, 0.0, EARTH)) == pytest.approx(98.19, abs=0.01)
    e, w = O.frozen_eccentricity(a, np.radians(98.19), EARTH)       # J3 < 0: e ~ 1e-3 at ω = 90°
    assert e == pytest.approx(1.04e-3, rel=0.02) and w == pytest.approx(np.pi / 2)
    a15 = O.repeat_ground_track(15, 1, 0.0, np.radians(98.0), EARTH)
    Od, wd, Md = O.secular_rates(a15, 0.0, np.radians(98.0), EARTH)
    assert 15 * 2 * np.pi / (Md + wd) == pytest.approx(2 * np.pi / (EARTH.omega - Od), rel=1e-9)
    assert 540 < a15 - EARTH.R < 580


def test_secular_node_rate_matches_the_numerical_model():
    el = O.Elements(EARTH.R + 700.0, 0.001, np.radians(98.2), 0.5, 1.0, 0.0)
    et0 = spice.utc2et("2027-03-20T00:00:00")
    t, X = O.propagate_numerical(el, EARTH, et0, 5.0, n_out=500)
    H = O.elements_history(X, EARTH.mu)
    Od, _, _ = O.secular_rates(el.a, el.e, el.i, EARTH)
    assert np.unwrap(H[:, 3])[-1] - H[0, 3] == pytest.approx(Od * t[-1], rel=5e-3)


def test_leo_eclipse_brackets_the_cylindrical_formula_and_timeline_agrees():
    a = EARTH.R + 500.0
    el = O.Elements(a, 0.0, np.radians(51.6), 0.3, 0.0, 0.0)
    et0 = spice.utc2et("2027-03-20T00:00:00")
    s = O.eclipse_season(el, EARTH, et0, 60.0)
    cyl = O.cylindrical_eclipse_minutes(a, s["beta"], EARTH)
    ok = cyl > 0
    # the cylinder lies between the umbra and penumbra cones (Earth radius vs solar disc), to one sample
    assert np.all(s["umbra"][ok] <= cyl[ok] + 0.3) and np.all(cyl[ok] <= s["duration"][ok] + 0.3)
    ec = O.eclipses(el, EARTH, et0, 1.0)
    full = [e for e in ec if e.start > 0 and e.end < C.DAY]
    assert len(full) >= 14
    assert np.median([e.duration for e in full]) / 60 == pytest.approx(s["duration"][0], abs=0.5)


def test_geo_eclipse_seasons_at_the_equinoxes():
    g = O.Elements(42164.17, 0.0, np.radians(0.05), 0.0, 0.0, 0.0)
    et0 = spice.utc2et("2027-01-01T00:00:00")
    s = O.eclipse_season(g, EARTH, et0, 365.0)
    assert 70.0 < s["duration"].max() < 73.0                      # ~72 min at the equinoxes
    days = s["t"][s["duration"] > 0]
    equinox = np.array([78.0, 265.0])                             # 20 Mar, 23 Sep 2027 (day of year - 1)
    assert np.all(np.min(np.abs(days[:, None] - equinox[None, :]), axis=1) <= 25)   # each season ~±23 d (penumbra included)
    assert 80 <= len(days) <= 100                                 # two ~45-day seasons


def test_eclipse_finder_matches_the_nasa_catalogue_2026_2030():
    ref = json.loads((DATA / "nasa_eclipses_2026_2030.json").read_text(encoding="utf-8"))
    ev = O.find_eclipses(spice.utc2et("2026-01-01T00:00:00"), spice.utc2et("2031-01-01T00:00:00"))
    for kind in ("solar", "lunar"):
        got = [e for e in ev if e.kind == kind]
        assert len(got) == len(ref[kind])
        for e, (td, typ, gamma) in zip(got, ref[kind]):
            et_ref = sp.str2et(td + " TDB")
            assert abs(e.et - et_ref) < 30.0, (kind, td, e.et - et_ref)
            assert e.type == typ, (td, e.type, typ)
            assert e.gamma == pytest.approx(gamma, abs=2e-3)


def test_moon_nodal_and_apsidal_cycles():
    P = O.lunar_periods()
    assert P["nodal regression"][0] == pytest.approx(6798.38, abs=0.5)
    assert P["apsidal precession"][0] == pytest.approx(3231.50, abs=0.5)
    assert P["draconic month"][0] == pytest.approx(27.212221, abs=1e-5)
    assert P["eclipse year"][0] == pytest.approx(346.6201, abs=1e-3)
    ets = np.linspace(spice.utc2et("2000-01-01T12:00:00"), spice.utc2et("2037-03-01T00:00:00"), 4000)
    m = O.moon_osculating(ets)
    day = ets / C.DAY
    node = np.polyfit(day, np.unwrap(np.radians(m["node"])), 1)[0]
    peri = np.polyfit(day, np.unwrap(np.radians(m["perigee"])), 1)[0]
    assert 2 * np.pi / abs(node) == pytest.approx(P["nodal regression"][0], rel=3e-3)
    assert 2 * np.pi / peri == pytest.approx(P["apsidal precession"][0], rel=3e-3)
    dn = (m["node"] - O.moon_mean_node(ets) + 180) % 360 - 180
    assert np.max(np.abs(dn)) < 2.5                               # osculating node within ~2° of the mean


def test_station_passes_match_the_coverage_module():
    """AOS/LOS from orbit.passes against coverage.access_windows (Hermite
    ephemeris of the same orbit, GroundTarget in IAU_EARTH): edges < 1 s."""
    from halo import coverage as cov
    el = O.Elements(EARTH.R + 550.0, 0.001, np.radians(97.6), 1.0, 0.5, 0.0)
    et0 = spice.utc2et("2027-05-01T00:00:00")
    lat, lon, alt = O.STATIONS["Kiruna (ESTRACK)"]
    ps = O.passes(el, EARTH, et0, 1.0, (lat, lon, alt), 5.0)
    assert 8 <= len(ps) <= 14                                   # high-latitude station, polar LEO
    t = np.arange(0.0, C.DAY + 20.0, 10.0)
    eph = cov.Ephem(et0 + t, O.states_analytic(el, EARTH, t, frame="J2000"), center="EARTH")
    tg = cov.GroundTarget("Kiruna", lat, lon, alt, body="EARTH")
    win = cov.access_windows([cov.elevation(tg, eph, 5.0)], et0, et0 + C.DAY, step=20.0)
    win = [(a - et0, b - et0) for a, b in win]
    assert len(win) == len(ps)
    for p, (a, b) in zip(ps, win):
        if a > 1 and b < C.DAY - 1:
            assert abs(p.aos - a) < 1.0 and abs(p.los - b) < 1.0
        assert 5.0 <= p.max_el <= 90.0


def test_covariance_linear_against_unscented_and_in_track_growth():
    el = O.Elements(EARTH.R + 700.0, 0.001, np.radians(98.0), 0.0, 0.0, 0.0)
    r = O.covariance_ric(el, EARTH, 0.01, 0.01, 24.0, n_out=50)
    assert r["ut_rss"] == pytest.approx(r["rss"][-1], rel=0.01)    # small covariance: the map is linear
    assert r["ric"][-1, 1] > 5 * r["ric"][-1, 0]                   # in-track error dominates after a day


def test_sweep_period_and_sso_inclination():
    el = O.Elements(EARTH.R + 500.0, 0.0, np.radians(98.0), 0.0, 0.0, 0.0)
    h = np.linspace(300, 1500, 7)
    r = O.sweep(el, EARTH, 0.0, 30.0, "h", h, ["period", "sso_i", "ecl_max"])
    a = EARTH.R + h
    assert r["period"] == pytest.approx(2 * np.pi * np.sqrt(a**3 / EARTH.mu) / 60.0, rel=1e-12)
    assert np.all(np.diff(r["sso_i"]) > 0) and r["sso_i"][0] == pytest.approx(96.7, abs=0.1)
    assert np.all(r["ecl_max"] >= 0)


def test_manoeuvres_hohmann_bielliptic_plane_change():
    # Vallado Example 6-1: 191.34 km to 35,781.35 km altitude: 2.457 + 1.478 = 3.935 km/s, 5.256 h
    r1, r2 = EARTH.R + 191.34, EARTH.R + 35781.35
    d1, d2, tof = O.hohmann(r1, r2, EARTH.mu)
    assert (d1, d2, d1 + d2) == pytest.approx((2.457, 1.478, 3.935), abs=1.5e-3)
    assert tof / 3600 == pytest.approx(5.256, abs=2e-3)
    # bi-elliptic: rb = r2 is the Hohmann transfer; the bi-parabolic limit ties with Hohmann at R = 11.94
    assert sum(O.bielliptic(1.0, 5.0, 5.0, 1.0)[:3]) == pytest.approx(sum(O.hohmann(1.0, 5.0, 1.0)[:2]), rel=1e-12)
    for R, better in ((11.5, False), (12.5, True)):
        h = sum(O.hohmann(1.0, R, 1.0)[:2])
        assert bool(sum(O.bielliptic(1.0, R, 1e9, 1.0)[:3]) < h) is better
    # plane change split: optimum below both extremes, a small share at the first (fast) burn
    hp = O.hohmann_with_plane_change(r1, r2, np.radians(28.5), EARTH.mu)
    assert hp["total"] < hp["dv_plane_only_at_end"] and 0 < hp["split"] < 0.15
    assert O.plane_change(7.0, np.radians(60)) == pytest.approx(7.0, rel=1e-12)
    # node drift wait: closes the RAAN gap at the differential J2 rate
    e1 = O.Elements(EARTH.R + 400, 0, np.radians(51.6), 0.0, 0, 0)
    e2 = O.Elements(EARTH.R + 800, 0, np.radians(51.6), np.radians(10.0), 0, 0)
    w = O.node_drift_wait(e1, e2, EARTH)
    O1 = O.secular_rates(e1.a, 0, e1.i, EARTH)[0]
    O2 = O.secular_rates(e2.a, 0, e2.i, EARTH)[0]
    assert abs((O1 - O2) * w * C.DAY) % (2 * np.pi) == pytest.approx(2 * np.pi - np.radians(10.0), rel=1e-9) or \
        abs((O1 - O2) * w * C.DAY) == pytest.approx(np.radians(10.0), rel=1e-9)


def test_sun_synchronous_at_mars_follows_the_martian_year():
    M = O.Body.get("MARS", 0.0)
    i = np.degrees(O.sso_inclination(M.R + 300.0, 0.0, M))
    assert 92.0 < i < 93.5                                       # MRO-like orbits: ~92.6–93°
    Od = O.secular_rates(M.R + 300.0, 0.0, np.radians(i), M)[0]
    assert Od * 686.980 * C.DAY == pytest.approx(2 * np.pi, rel=1e-9)


def test_launch_azimuth_and_windows():
    # Cape Canaveral into the ISS plane: about 45° (sin Az = cos 51.6° / cos 28.5°)
    a, d = O.launch_azimuth(28.5, 51.6)
    assert a == pytest.approx(44.98, abs=0.02) and d == pytest.approx(180 - a)
    assert np.isnan(O.launch_azimuth(45.9, 30.0)[0])            # Baikonur cannot launch directly into 30°
    assert O.launch_azimuth(5.2, 98.0)[0] > 300                   # Sun-synchronous from Kourou: north-north-west
    el = O.Elements(EARTH.R + 420, 0.0005, np.radians(51.64), np.radians(120), 0, 0)
    et0 = spice.utc2et("2027-03-20T00:00:00")
    lat, lon = O.LAUNCH_SITES["Cape Canaveral (SLC-40)"]
    w = O.launch_windows(el, EARTH, et0, lat, lon, days=2.0)
    assert len(w) == 4 and {x["kind"] for x in w} == {"ascending", "descending"}
    # at each window the site lies in the orbit plane
    for x in w:
        _, _, i, Om, _, _ = O.mean_elements_at(el, EARTH, np.array([x["t"]]))
        h = np.array([np.sin(Om[0]) * np.sin(i[0]), -np.cos(Om[0]) * np.sin(i[0]), np.cos(i[0])])
        rs, _ = O.station_vectors(lat, lon, 0.0, EARTH, np.array([et0 + x["t"]]))
        assert abs(np.dot(h, rs[0] / np.linalg.norm(rs[0]))) < 1e-9
    # same kind one sidereal day (less the node drift) apart
    asc = [x["t"] for x in w if x["kind"] == "ascending"]
    Od = O.secular_rates(el.a, el.e, el.i, EARTH)[0]
    assert asc[1] - asc[0] == pytest.approx(2 * np.pi / (EARTH.omega - Od), abs=2.0)


def test_drag_decay_quadrature_matches_the_closed_form_in_one_layer():
    """Within one exponential layer (400-450 km, H = 58.515 km), with sqrt(μ a)
    nearly constant, t = H / (B ρ0 sqrt(μ a)) (e^{(h1-h0)/H} - e^{(h2-h0)/H})."""
    B = 2.2 * 0.01 * 1e-6
    d = O.decay(445.0, 2.2, 0.01, EARTH, h_end=405.0)
    rho0, H = 3.725e-12 * 1e9, 58.515
    am = EARTH.R + 425.0
    t = H / (B * rho0 * np.sqrt(EARTH.mu * am)) * (np.exp(45.0 / H) - np.exp(5.0 / H)) / C.DAY
    assert d["lifetime_days"] == pytest.approx(t, rel=3e-3)
    assert O.density(100.0) == pytest.approx(5.297e-7) and O.density(1000.0) == pytest.approx(3.019e-15)
    assert O.decay(300, 2.2, 0.01)["lifetime_days"] < O.decay(400, 2.2, 0.01)["lifetime_days"]


ISS_TLE = """ISS (ZARYA)
1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927
2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"""


def test_tle_parsing_and_mean_semimajor_axis():
    t = O.parse_tle(ISS_TLE)
    el = t["elements"]
    assert t["name"] == "ISS (ZARYA)" and t["norad"] == "25544"
    assert np.degrees(el.i) == pytest.approx(51.6416) and el.e == pytest.approx(0.0006703)
    assert spice.et2utc(t["et"], "ISOC", 0).startswith("2008-09-20T12:2")   # day 264.5178 of 2008
    # Kepler's third law from the Kozai mean motion gives 6,724.6 km; the Brouwer
    # (un-Kozai'd) axis differs from it by the J2 correction, a few km
    a_kepler = (EARTH.mu / (t["n_rev_day"] * 2 * np.pi / 86400.0) ** 2) ** (1 / 3)
    assert abs(el.a - a_kepler) < 10.0 and 300 < el.a - EARTH.R < 400
    assert t["bstar"] == pytest.approx(-1.1606e-5)
    bad = ISS_TLE.replace("2927", "2928")
    with pytest.raises(ValueError):
        O.parse_tle(bad)


def test_visibility_circle():
    # GEO seen above 5° elevation: Earth central angle 76.3° (the textbook coverage limit)
    lo, la, lam = O.visibility_circle(0.0, 0.0, 35786.0, 5.0, EARTH.R)
    assert lam == pytest.approx(76.33, abs=0.02)
    # every point of the circle is lam from the station (spherical law of cosines)
    c = np.degrees(np.arccos(np.cos(np.radians(la)) * np.cos(np.radians(lo))))
    assert np.allclose(c, lam, atol=1e-9)


def test_covariance_in_the_ephemeris_model():
    el = O.Elements(EARTH.R + 700.0, 0.001, np.radians(98.0), 0.0, 0.0, 0.0)
    et0 = spice.utc2et("2027-03-20T00:00:00")
    r2 = O.covariance_ric(el, EARTH, 0.01, 0.01, 12.0, n_out=30)
    re = O.covariance_ric(el, EARTH, 0.01, 0.01, 12.0, n_out=30, model="ephemeris", et0=et0)
    assert re["ut_rss"] == pytest.approx(re["rss"][-1], rel=0.01)      # linear at this size in both models
    assert re["rss"][-1] == pytest.approx(r2["rss"][-1], rel=0.3)        # same order: J2 changes it, not wildly
    assert re["rss"][-1] != pytest.approx(r2["rss"][-1], rel=1e-4)


def test_lambert_scan_finds_hohmann():
    E0 = O.Body.get("EARTH", zonal=False)
    e1 = O.Elements(E0.R + 400, 0, np.radians(28.5), 0, 0, 0)
    e2 = O.Elements(E0.R + 35786, 0, np.radians(28.5), 0, 0, np.pi)
    T1 = 2 * np.pi * np.sqrt(e1.a**3 / E0.mu)
    r = O.lambert_scan(e1.state(E0.mu), 0.0, e2.state(E0.mu), 0.0, E0.mu, np.linspace(0, T1, 61),
                       np.linspace(3 * 3600, 8 * 3600, 61))
    h = sum(O.hohmann(e1.a, e2.a, E0.mu)[:2])
    assert r["best"]["total"] == pytest.approx(h, abs=5e-3)           # grid resolution: within 5 m/s
    assert (r["best"]["et_arr"] - r["best"]["et_dep"]) / 3600 == pytest.approx(5.26, abs=0.1)


def test_union_and_optical_visibility():
    assert O.union_intervals([(0, 5), (3, 8), (10, 12)]) == [(0, 8), (10, 12)]
    # Sun elevation at Kourou near the March equinox: up at local noon, down at local midnight
    lat, lon = 5.236, -52.769
    noon = spice.utc2et("2027-03-20T15:31:00")                 # local solar noon ~ 12:00 + 52.8°/15 h
    assert O.sun_elevation(lat, lon, EARTH, noon)[0] > 80
    assert O.sun_elevation(lat, lon, EARTH, noon + 43200)[0] < -80
    # a GEO satellite over the station at local midnight is outside the equinox eclipse only briefly: lit most nights
    g = O.Elements(42164.17, 0.0, 0.0, 0.0, 0.0, 0.0)
    m = O.optical_minutes(g, EARTH, spice.utc2et("2027-06-21T00:00:00"), (lat, lon), 0.0, 86400.0)
    assert 0 < m < 24 * 60 / 2                                  # some of the night, never daytime


def test_relative_motion_cw_and_in_track_offset():
    E0 = O.Body.get("EARTH", zonal=False)
    c = O.Elements(E0.R + 500, 0, np.radians(51.6), 0, 0, 0)
    xc = c.state(E0.mu)
    xd = xc.copy()
    xd[:3] += 0.1 * xc[:3] / np.linalg.norm(xc[:3])               # 100 m higher, same velocity
    r = O.relative_motion(xc, 0, xd, 0, E0.mu, 1.6)
    assert np.max(np.linalg.norm(r["ric"][:, :3] - r["cw"][:, :3], axis=1)) < 1e-3   # CW to 1 m over ~1 orbit
    assert r["ric"][0, 0] == pytest.approx(0.1, rel=1e-9) and r["range"].max() > 1.0  # it drifts behind
    d = O.Elements(c.a, 0, c.i, 0, 0, np.radians(0.01))
    r2 = O.relative_motion(xc, 0, d.state(E0.mu), 0, E0.mu, 3.0)
    assert np.allclose(r2["ric"][0, :3], r2["ric"][-1, :3], atol=1e-9)   # same orbit: fixed in the chief's frame


def test_geo_north_south_follows_the_lunar_node():
    """Literature: 0.75–0.95°/yr, largest when the Moon's node is near the
    vernal equinox (2006, 2025), smallest near 180° (2015)."""
    b = {r["year"]: r for r in O.geo_ns_budget([2015, 2025])}
    assert 0.73 < b[2015]["di"] < 0.80 and 0.92 < b[2025]["di"] < 0.98
    assert b[2025]["dv"] == pytest.approx(1000 * 3.0747 * np.radians(b[2025]["di"]), rel=1e-3)   # ≈ 51 m/s


def test_mars_oppositions_and_conjunction():
    r = O.solar_conjunctions("MARS", spice.utc2et("2024-01-01"), spice.utc2et("2029-12-31"), 3.0)
    opp = [spice.et2utc(o["t"], "ISOC", 0)[:10] for o in r["oppositions"]]
    assert opp == ["2025-01-16", "2027-02-19", "2029-03-25"]          # published opposition dates
    assert spice.et2utc(r["windows"][0]["t_min"], "ISOC", 0)[:10] == "2026-01-09"   # solar conjunction


def test_geo_east_west_triaxiality():
    r = O.geo_east_west(np.array([75.071, 255.071, -14.929, 30.071]))
    assert np.allclose(r["dv_ms_per_year"][:3], 0.0, atol=1e-6)      # stable and unstable points: no drift
    assert r["dv_ms_per_year"][3] == pytest.approx(1.76, abs=0.02)    # 45° from them: the ~1.7 m/s/yr maximum
    assert abs(r["accel_deg_day2"][3]) == pytest.approx(1.70e-3, rel=0.02)
    # near a stable point the acceleration pulls back towards it
    assert O.geo_east_west(80.0)["accel_deg_day2"] < 0 < O.geo_east_west(70.0)["accel_deg_day2"]


def test_edelbaum_low_thrust():
    E0 = O.Body.get("EARTH")
    r1, r2 = E0.R + 300.0, E0.R + 35786.0
    assert O.edelbaum(r1, r2, 0.0, E0.mu) == pytest.approx(np.sqrt(E0.mu / r1) - np.sqrt(E0.mu / r2), rel=1e-12)
    dv = O.edelbaum(r1, r2, np.radians(28.5), E0.mu)
    assert 5.7 < dv < 6.1                                              # textbook LEO(28.5°)–GEO: about 5.9 km/s
    v = np.sqrt(E0.mu / r1)
    assert O.edelbaum(r1, r1, np.radians(30.0), E0.mu) == pytest.approx(v * np.sqrt(2 - 2 * np.cos(np.pi**2 / 12)))   # cos(π/2 · π/6)
    # beyond 2 rad of plane change the way through infinity costs less: Δv stays at v1 + v2 and does not fall again
    both = np.sqrt(E0.mu / r1) + np.sqrt(E0.mu / r2)
    assert O.edelbaum(r1, r2, 2.0, E0.mu) == pytest.approx(both) and O.edelbaum(r1, r2, np.pi, E0.mu) == pytest.approx(both)


def test_earth_moon_patched_conic():
    """Apollo-like numbers: TLI about 3.1 km/s from a 185 km parking orbit,
    LOI about 0.8–0.9 km/s into a 110 km circular lunar orbit, ~5 days."""
    t = O.earth_moon_transfer(EARTH.R + 185.0, C.RADIUS["MOON"] + 110.0)
    assert 3.05 < t["tli"] < 3.2 and 0.75 < t["loi"] < 0.95 and 4.5 < t["tof"] / 86400 < 5.5


def test_heliocentric_numerical_and_sweep():
    """About the Sun the ephemeris model uses Jupiter and the Earth as third
    bodies (never the centre), and the sweep leaves eclipse outputs undefined."""
    S0 = O.Body.get("SUN", zonal=False)
    el = O.Elements(1.524 * C.AU, 0.0934, np.radians(1.85), 0.86, 5.0, 0.0)
    t, X = O.propagate_numerical(el, S0, spice.utc2et("2027-01-01T00:00:00"), 30.0, n_out=50)
    assert len(t) == 50 and np.all(np.isfinite(X))
    r = O.sweep(el, S0, 0.0, 30.0, "e", np.linspace(0.05, 0.2, 3), ["period", "ecl_max"])
    assert np.all(np.isfinite(r["period"])) and np.all(np.isnan(r["ecl_max"]))


def test_launch_asymptote_frame():
    # an asymptote along the ecliptic north pole has DLA = 90° − 23.44° and RLA = 270°
    a = O.launch_asymptote([0.0, 0.0, 3.0])
    assert a["dla"] == pytest.approx(90 - 23.4393, abs=1e-3) and a["rla"] == pytest.approx(270.0, abs=1e-6)
    assert a["c3"] == pytest.approx(9.0)


def test_moon_at_full_and_new():
    full = O.moon_at(spice.utc2et("2026-03-03T11:34:00"))            # total lunar eclipse: full Moon
    new = O.moon_at(spice.utc2et("2026-08-12T17:47:00"))             # total solar eclipse: new Moon
    assert full["illuminated"] > 0.999 and new["illuminated"] < 0.001
    assert 356000 < full["distance"] < 407000 and 356000 < new["distance"] < 407000


def test_arrival_capture_and_flyby():
    M = O.Body.get("MARS", 0.0)
    el = O.Elements(M.R + 400.0, 0.0, np.radians(93), 0, 0, 0)
    a = O.arrival(2.65, el, M)
    assert a["dv_capture"] == pytest.approx(np.sqrt(2.65**2 + 2 * M.mu / el.a) - np.sqrt(M.mu / el.a), rel=1e-12)
    assert 2.0 < a["dv_capture"] < 2.2                                 # ~2.1 km/s into a low circular Mars orbit
    # turn angle: δ = 2 asin(1/e_h), e_h = 1 + rp v∞²/μ; and b = rp sqrt(1 + 2μ/(rp v∞²))
    e_h = 1 + el.rp * 2.65**2 / M.mu
    assert a["turn_deg"] == pytest.approx(2 * np.degrees(np.arcsin(1 / e_h)))
    assert a["b_km"] == pytest.approx(el.rp * np.sqrt(e_h**2 - 1) / (e_h - 1), rel=1e-12)


def test_lunar_site_geometry():
    et = spice.utc2et("2027-01-01")
    eq = O.lunar_site(0.0, 0.0, et, 120, 2.0)
    pole = O.lunar_site(-89.9, 0.0, et, 365, 2.0)
    far = O.lunar_site(0.0, 180.0, et, 60, 2.0)
    assert 0.45 < eq["lit"] < 0.55 and 14 < eq["longest_night_days"] < 15.5 and eq["earth_up"] == 1.0
    assert max(abs(pole["sun"].min()), pole["sun"].max()) < 1.7          # axial tilt 1.54° plus libration
    assert far["earth_up"] == 0.0


def test_synchronous_radii_and_graveyard():
    assert O.synchronous_radius(EARTH) == pytest.approx(42164.2, abs=0.5)
    assert O.synchronous_radius(O.Body.get("MARS", 0.0)) == pytest.approx(20428, abs=5)   # areostationary
    g = O.geo_graveyard(1.5, 0.02)
    assert g["delta_h_km"] == pytest.approx(265.0)
    assert g["dv_ms"] == pytest.approx(265 * 3.64 / 100, rel=0.03)    # ~3.64 m/s per 100 km near GEO
