"""Flown missions from their kernels (Missions page): encounters found in the
trajectories against published flyby dates, and the frames. Kernels are not
in git (python tools/fetch_mission_kernels.py); tests skip when absent."""
import numpy as np
import pytest

from halo import missions as MS


def _need(name):
    e = MS.entry(name)
    if e is None or not e["available"]:
        pytest.skip(f"{name} kernel not downloaded")
    return e


def test_juice_lunar_earth_and_venus_flybys():
    _need("JUICE")
    r = MS.trajectory("JUICE", n=2000)
    enc = {(q["body"], q["date"][:7]): q for q in r["encounters"]}
    assert ("MOON", "2024-08") in enc and ("EARTH", "2024-08") in enc        # lunar-Earth flyby, 19-20 Aug 2024
    assert ("VENUS", "2025-08") in enc                                       # Venus flyby, 31 Aug 2025
    assert enc[("MOON", "2024-08")]["date"][:10] == "2024-08-19"
    assert enc[("EARTH", "2024-08")]["date"][:10] == "2024-08-20"
    assert enc[("VENUS", "2025-08")]["date"][:10] == "2025-08-31"
    assert enc[("EARTH", "2024-08")]["altitude_km"] < 10000


def test_hera_mars_flyby():
    _need("Hera")
    r = MS.trajectory("Hera", n=2000)
    mars = [q for q in r["encounters"] if q["body"] == "MARS"]
    assert mars and mars[0]["date"][:10] == "2025-03-12" and mars[0]["altitude_km"] < 10000


def test_jwst_about_l2_in_the_rotating_frame():
    e = _need("James Webb Space Telescope")
    r = MS.trajectory("James Webb Space Telescope", n=1500, frame="sun-earth",
                      span=(e["coverage"][0] + 200 * 86400, e["coverage"][1]))
    x = r["x"]
    assert 1.2e6 < np.median(x[:, 0]) < 1.7e6                                # beyond the Earth, away from the Sun
    assert np.abs(x[:, 1]).max() < 1.0e6 and np.abs(x[:, 2]).max() < 1.0e6


def test_bepicolombo_six_mercury_flybys_then_orbit():
    _need("BepiColombo")
    r = MS.trajectory("BepiColombo", n=2000)
    fb = [q["date"][:10] for q in r["encounters"] if q["body"] == "MERCURY" and q["kind"] == "flyby"
          and q["altitude_km"] < 50000]
    assert fb[:6] == ["2021-10-01", "2022-06-23", "2023-06-19", "2024-09-04", "2024-12-01", "2025-01-08"]
    orbit = [q for q in r["encounters"] if q["body"] == "MERCURY" and q["kind"] == "orbit"]
    assert len(orbit) <= 1                                                   # repeated periapses listed once


def test_horizons_kernels_resolve_fast_flybys():
    """Kernels written from Horizons vectors carry 10 min samples around
    inner-planet flybys and 1 h around outer-planet ones, so closest
    approaches match the published values."""
    _need("OSIRIS-REx / OSIRIS-APEX")
    _need("Voyager 1")
    _need("Parker Solar Probe")
    ox = [q for q in MS.trajectory("OSIRIS-REx / OSIRIS-APEX", n=1000)["encounters"]
          if q["body"] == "EARTH" and q["date"].startswith("2017-09-22")]
    assert ox and abs(ox[0]["altitude_km"] - 17237) < 300                   # Earth gravity assist, 22 Sep 2017
    vj = [q for q in MS.trajectory("Voyager 1", n=1000)["encounters"] if q["body"] == "JUPITER"]
    assert vj and vj[0]["date"][:10] == "1979-03-05" and abs(vj[0]["distance_km"] - 348890) < 3000
    pv = [q for q in MS.trajectory("Parker Solar Probe", n=1000)["encounters"] if q["body"] == "VENUS"]
    assert len(pv) == 7 and all(q["altitude_km"] > 0 for q in pv)


def test_every_path_is_smooth_and_close_to_its_source():
    """Between two points of a drawn path the straight line stays within 0.25 % of the width of the picture from the curve,
    and the cubic through the stored states within 0.05 % of it from the source, at dates in between."""
    from halo.mission_kernels import list_mission_kernels, load_mission_kernel
    phases = [(k, p) for k in list_mission_kernels() for p in load_mission_kernel(k).phases]
    assert len(phases) > 55
    for k, p in phases:
        r, v = p.sc_r_km.astype(float), p.sc_v_km_s.astype(float)
        width = 2 * p.extent_km if p.extent_km else np.ptp(r, axis=0).max()
        sag = np.linalg.norm(np.diff(p.ets)[:, None] / 8 * (v[:-1] - v[1:]), axis=1).max()
        assert sag < 2.5e-3 * width, (k, p.phase_id, sag / width)
        assert np.all(np.diff(p.ets) > 0), (k, p.phase_id)
        if not p.is_impact_view:                                        # straight, and compared with the kernel in its own test
            assert p.check_km is not None and p.check_dates >= 100 and p.check_km < 5e-4 * width, (k, p.phase_id, p.check_km / width)


def test_only_measured_parts_are_shown_as_flown(window):
    """Dates from the headers of JPL Horizons: after them the page says predicted, and planned for the plans of ESA."""
    from halo import mission_kernels as MK
    assert MK.et_to_utc_str(MK.predicted_from("roman"))[:10] == "2026-12-13" and MK.predicted_from("cassini") == float("inf")
    today = MK.predicted_from("apophis2029")
    for k in MK.list_mission_kernels():
        b = MK.load_mission_kernel(k)
        assert k in MK.KNOWN_UNTIL or all(p.ets[-1] <= today for p in b.phases), k
    p = window.page["MissionsPage"]
    window.show_page(p)
    p.show_mission("roman")
    assert "predicted after 2026-12-13" in p.hint
    assert "predicted" in p.anim.info(len(p.phase.ets) - 1) and "predicted" not in p.anim.info(0)
    p.show_mission("juice")
    assert "planned" in p.anim.info(50)
    p.show_mission("dart")
    p.phases.setCurrentIndex(p.phases.count() - 1)
    assert "NAIF" in p.hint
    assert p.anim.fmt_time(p.anim.t[-1]).startswith("2022-09-26 23:14:2")


def test_the_table_beside_every_spacecraft():
    from halo.gui.missions_page import MODEL_OF, SPACECRAFT, _specs, specs_html
    for k in SPACECRAFT:
        s = _specs().get(MODEL_OF.get(k, k))
        if k.startswith("cubesat") or k == "apophis2029":
            continue
        assert s and s["size"] and s["propulsion"] and s["sources"], k
        assert "Size" in specs_html(k) and "href" in specs_html(k)


def test_hiten_is_computed_and_says_so():
    """The path meets the published perigee, inclination, time and distance of the first flyby, and the Moon raises the orbit."""
    import numpy as np
    from halo.mission_kernels import load_mission_kernel
    b = load_mission_kernel("hiten")
    p = b.phases[0]
    t, r, v = (np.asarray(q, float) for q in p.states)
    assert "computed" in b.source and "computed" in p.title
    R = np.linalg.norm(r, axis=1)
    i = int(np.argmin(R))
    h = np.cross(r[i], v[i])
    a0 = 1 / (2 / R[i] - v[i] @ v[i] / 398600.4418)
    perigee = a0 * (1 - np.sqrt(1 - h @ h / 398600.4418 / a0)) - 6378.14
    assert abs(perigee - 262.0) < 5.0
    e = p.events[0]
    assert abs(e["alt_km"] + 1737.4 - 16472.4) < 5.0
    energy = 0.5 * np.sum(v**2, axis=1) - 398600.4418 / R
    a = -398600.4418 / 2 / energy
    before, after = a[np.searchsorted(t, e["et"] - 2 * 86400)], a[np.searchsorted(t, e["et"] + 5 * 86400)]
    assert before < 230e3 and after > 350e3


def test_flybys_of_the_giant_planets_have_their_own_view(window):
    from halo.mission_kernels import load_mission_kernel
    centres = {k: [p.central_body for p in load_mission_kernel(k).phases if p.title.startswith("Flyby")]
               for k in ("voyager1", "voyager2", "new_horizons", "pioneer10", "ulysses")}
    assert centres == dict(voyager1=["jupiter", "saturn"], voyager2=["jupiter", "saturn", "uranus", "neptune"],
                           new_horizons=["jupiter", "pluto"], pioneer10=["jupiter"], ulysses=["jupiter"])
    p = window.page["MissionsPage"]
    window.show_page(p)
    p.show_mission("voyager2")
    assert not p.craft.isHidden() and not p.traj.isHidden() and "Titan" in p.specs.text()
