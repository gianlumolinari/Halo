"""Target ephemerides through search and refinement (improvement plan,
package 2): bundled Horizons kernels with provenance, coverage checks, the
screening elements kept separate, changed orbit solutions, kernels in a
restarted worker, Apophis across its 2029 Earth encounter."""
from pathlib import Path

import numpy as np
import pytest

from halo import constants as C
from halo import spice
from halo import workflows as S
from halo.smallbody import JD_J2000, CoverageError

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("name,spkid", [("Bennu", "101955"), ("Ryugu", "162173"), ("Didymos", "65803")])
def test_bundled_kernels_against_stored_horizons_vectors(name, spkid):
    """Sampled target states (not porkchop minima): the bundled kernel against
    the Horizons vectors stored with the Mode M fixtures (Nov 2026 retrieval),
    and the SBDB screening elements against both."""
    d = np.load(DATA / f"mode_m_{spkid}.npz")
    tg = S.catalog_target(S.find_in_catalog(name))
    cov = tg.small.ephemeris["coverage"]
    et = (d["jd"] - JD_J2000) * C.DAY
    m = (et > cov[0]) & (et < cov[1])
    assert m.sum() > 200
    X = tg.small.state(et[m])
    assert np.abs(X[:, :3] - d["X"][m, :3]).max() < 50.0                 # km; same or neighbouring solutions
    assert np.abs(X[:, 3:] - d["X"][m, 3:]).max() < 1e-5                 # km/s
    scr = S.screening_target(tg).small.state(et[m])
    assert np.median(np.linalg.norm(scr[:, :3] - X[:, :3], axis=1)) > 1e4  # the screening orbit is not the ephemeris
    info = tg.small.source_info()
    assert info["source"].startswith("JPL Horizons") and len(info["digest"]) == 64 and info["solution"]["orbit_id"]


def test_apophis_ephemeris_across_the_2029_encounter():
    """Independent check: the bundled 6 April 2029 state propagated in the
    DE440 point-mass model (Sun, planets, Moon) follows the kernel through the
    13 April encounter; a two-body propagation does not."""
    from halo.models import EphemerisNBody
    from halo.propagate import kepler, propagate
    ta = S.catalog_target(S.find_in_catalog("Apophis"))
    et0, et1 = spice.utc2et("2029-04-06"), spice.utc2et("2029-04-21")
    x0 = ta.small.state(et0)[0]
    plist = ("MERCURY", "VENUS", "EARTH", "MOON", "MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE")
    gm = {b: C.GM.get(b, C.GM.get(b + "_BARYCENTER")) for b in plist}
    for b in ("MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE"):
        gm[b] = C.GM[b + "_BARYCENTER"]
    gm["SUN"] = C.GM["SUN"]
    eph = EphemerisNBody(center="SUN", bodies=plist, et_ref=et0, lstar=C.AU, frame="ECLIPJ2000", span=(-2, 20),
                         seg_days=0.25, ncoef=12, gm=gm, slot=7)
    tt = np.linspace(0, eph.tau(et1), 1500)
    s = propagate(eph, eph.from_dim(x0), 0.0, tt[-1], t_eval=tt, rtol=1e-13, atol=1e-14)
    ets = eph.et(s.t)
    K = ta.small.state(ets)
    err = np.linalg.norm(eph.to_dim(s.x)[:, :3] - K[:, :3], axis=1)
    d_earth = np.linalg.norm(K[:, :3] - spice.state("EARTH", ets, "SUN", "ECLIPJ2000")[:, :3], axis=1)
    i = int(np.argmin(d_earth))
    assert abs(d_earth[i] - 38011.0) < 200.0                              # SBDB close approach, 2029-04-13 21:46 UTC
    assert spice.et2utc(ets[i], "ISOC", 0).startswith("2029-04-13T21")
    assert err[i] < 1.0 and err.max() < 100.0
    r2, _ = kepler(x0[:3], x0[3:], ets[-1] - et0, C.GM["SUN"])
    assert np.linalg.norm(r2[0] - K[-1, :3]) > 1e5


def test_apophis_preset_after_the_encounter_and_coverage():
    b = S.BodySet()
    e = S.find_in_catalog("Apophis")
    ta = S.catalog_target(e)
    b.add(ta)
    assert e["valid_until"] is None
    w = e["rendezvous_windows"][0]
    assert w["dep_mjd"] + w["tof"] > S.date_to_mjd2000("2029-04-14")
    spec = S.MGASpec("EARTH", [], ta.key, (w["dep_mjd"] - 60, w["dep_mjd"] + 60), [(0.6 * w["tof"], 1.5 * w["tof"])],
                     gens=200, restarts=1)
    sol = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
    assert sol["arrival_mjd"] > S.date_to_mjd2000("2029-04-14")
    late = S.MGASpec("EARTH", [], ta.key, (S.date_to_mjd2000("2039-06-01"), S.date_to_mjd2000("2040-06-01")),
                     [(200.0, 700.0)], gens=50, restarts=1)
    with pytest.raises(CoverageError):
        S.design_mga(late, b, progress=lambda *_: None)
    with pytest.raises(CoverageError):
        ta.small.state(spice.utc2et("2041-06-01"))


def test_changed_orbit_solution_with_the_same_id(tmp_path):
    """Two ephemerides of the same body id: each target reads its own kernel
    whatever was loaded last, and the two-body refinement kernels of two
    element sets get distinct cache files."""
    from halo import export
    import copy
    tg = S.catalog_target(S.find_in_catalog("Bennu"))
    sb = tg.small
    cov = sb.ephemeris["coverage"]
    et = np.linspace(cov[0] + 86400, cov[0] + 400 * 86400, 200)
    X = sb.state(et).copy()
    X[:, 0] += 1000.0                                                      # a 'different solution'
    k2 = export.write_spk(tmp_path / "bennu_b.bsp", int(sb.spkid), 10, "ECLIPJ2000", et, X)
    sb2 = copy.copy(sb)
    sb2.kernel = str(k2)
    sb2.ephemeris = dict(sb.ephemeris, coverage=[float(et[0]), float(et[-1])], sha256="b" * 64)
    t = et[50:60]
    for _ in range(2):
        assert np.abs(sb2.state(t)[:, 0] - sb.state(t)[:, 0] - 1000.0).max() < 1e-6
    assert sb.source_info()["digest"] != sb2.source_info()["digest"]
    s1, s2 = S.screening_target(tg).small, S.screening_target(tg).small
    s2.elements = dict(s2.elements, e=s2.elements["e"] + 1e-4)
    assert s1.source_info()["digest"] != s2.source_info()["digest"]


def test_candidate_on_screening_and_horizons_ephemerides():
    b = S.BodySet()
    e = S.find_in_catalog("Bennu")
    scr = S.screening_target(S.catalog_target(e))
    b.add(scr)
    w = e["rendezvous_windows"][0]
    spec = S.MGASpec("EARTH", [], scr.key, (w["dep_mjd"] - 60, w["dep_mjd"] + 60), [(0.6 * w["tof"], 1.5 * w["tof"])],
                     gens=200, restarts=1)
    sol = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
    c = S.compare_target_sources(spec, b, sol["x"], progress=lambda *_: None)
    assert c["ok"] and c["rows"][0]["target_offset_km"] > 1e6
    assert c["dv_horizons_polished"] <= c["dv_horizons_same_x"] + 1e-9
    assert c["screening"][0]["source"].startswith("SBDB") and c["horizons"][0]["source"].startswith("JPL Horizons")
