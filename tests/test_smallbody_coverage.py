"""M5 validation: small-body rendezvous porkchops against JPL SB Mission
Design Mode M (Bennu, Ryugu, Didymos), and access windows against the SPICE
geometry finder."""
from pathlib import Path

import numpy as np
import pytest
import spiceypy as sp

from halo import constants as C
from halo import coverage as cov
from halo import export, spice
from halo.mga import porkchop
from halo.models import TwoBody
from halo.propagate import propagate
from halo.smallbody import JD_J2000, hohmann_proxy, mjd_to_mjd2000

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("sid", ["101955", "162173", "65803"])
def test_porkchop_reproduces_jpl_mode_m(sid, tmp_path):
    d = np.load(DATA / f"mode_m_{sid}.npz")
    # refinement-level target ephemeris: Horizons vectors -> local SPK (type 13)
    et = (d["jd"] - JD_J2000) * C.DAY
    spk = export.write_spk(tmp_path / f"{sid}.bsp", int(d["spkid"]), 10, "ECLIPJ2000", et, d["X"])
    spice.load(str(spk))
    target = lambda e: spice.state(str(d["spkid"]), e, "SUN", "ECLIPJ2000")  # noqa: E731
    pc = porkchop("EARTH", target, mjd_to_mjd2000(d["dep_mjd"]), d["tof_days"], maxrev=2)
    J = d["vinf_dep"] + d["vinf_arr"]
    M = pc["vinf_dep"] + pc["vinf_arr"]
    ij = np.unravel_index(np.argmin(np.where(J > 0, J, np.inf)), J.shape)
    im = np.unravel_index(np.nanargmin(M), M.shape)
    assert ij == im                                  # same minimum-v_inf cell
    assert abs(M[im] - J[ij]) < 2e-3                 # km/s
    assert np.nanmedian(np.abs(np.where(J > 0, M - J, np.nan))) < 2e-3


def test_hohmann_proxy_limits():
    d1, d2 = hohmann_proxy(1.0, 0.0, 0.0)
    assert d1 < 1e-9 and d2 < 1e-9
    d1, d2 = hohmann_proxy(1.524, 0.0, 0.0)          # Earth -> Mars-like circular
    assert abs(d1 - 2.94) < 0.05 and abs(d2 - 2.65) < 0.05


@pytest.fixture(scope="module")
def lunar_orbiter(tmp_path_factory):
    """A 2-day polar lunar orbit written to an SPK (body -999 about the Moon)."""
    et0 = spice.utc2et("2026-06-01T00:00:00")
    mu = C.GM["MOON"]
    r = 1737.4 + 2000.0
    # orbit plane containing the Earth direction, so the orbiter is occulted every revolution
    e1 = spice.position("EARTH", et0, "MOON", "J2000")
    e1 /= np.linalg.norm(e1)
    e2 = np.cross([0, 0, 1.0], e1)
    e2 /= np.linalg.norm(e2)
    e2 = 0.3 * e2 + 0.954 * np.cross(e1, e2)
    e2 /= np.linalg.norm(e2)
    x0 = np.r_[r * e1, np.sqrt(mu / r) * e2]
    m = TwoBody(mu=mu, center="MOON", frame="J2000")
    tt = np.linspace(0, 2 * 86400, 2881)
    sol = propagate(m, x0, 0, tt[-1], t_eval=tt, rtol=1e-13, atol=1e-13)
    X = np.array([np.r_[sol.x[k]] for k in range(len(tt))])
    V = np.array([m.f(0, X[k])[:3] for k in range(len(tt))])
    states = np.hstack([X[:, :3], V])
    p = export.write_spk(tmp_path_factory.mktemp("spk") / "orb.bsp", -999, 301, "J2000", et0 + tt, states)
    spice.load(str(p))
    return et0, et0 + tt[-1], cov.Ephem(et0 + tt, states, "MOON")


def _gf_windows(cnfine_res):
    return [sp.wnfetd(cnfine_res, i) for i in range(sp.wncard(cnfine_res))]


def test_range_windows_match_spice_gf(lunar_orbiter):
    et0, et1, eph = lunar_orbiter
    earth = cov.body_position("EARTH", "MOON")
    tt = np.linspace(et0, et1, 500)
    rmax = float(np.median(np.linalg.norm(eph(tt)[:, :3] - earth(tt), axis=1)))
    mine = cov.access_windows([cov.range_limits(eph, earth, rmax=rmax)], et0, et1, step=120)
    cnf = sp.cell_double(2)
    sp.wninsd(et0, et1, cnf)
    res = sp.cell_double(2000)
    sp.gfdist("-999", "NONE", "EARTH", "<", rmax, 0.0, 120.0, 1000, cnf, res)
    ref = _gf_windows(res)
    assert len(mine) == len(ref) and len(ref) > 2
    for (a, b), (c, d) in zip(mine, ref):
        for x, y in ((a, c), (b, d)):
            if et0 < y < et1:
                assert abs(x - y) < 1.0


def test_occultation_windows_match_spice_gf(lunar_orbiter):
    et0, et1, eph = lunar_orbiter
    earth = cov.body_position("EARTH", "MOON")
    R = float(sp.bodvrd("MOON", "RADII", 3)[1][0])
    vis = cov.access_windows([cov.line_of_sight(earth, lambda t: eph(t)[:, :3], R)], et0, et1, step=60)
    cnf = sp.cell_double(2)
    sp.wninsd(et0, et1, cnf)
    res = sp.cell_double(2000)
    sp.gfoclt("ANY", "MOON", "ELLIPSOID", "IAU_MOON", "-999", "POINT", " ", "NONE", "EARTH", 60.0, cnf, res)
    occ = _gf_windows(res)
    # occultation intervals are the gaps between visibility windows
    gaps = [(b, c) for (a, b), (c, d) in zip(vis[:-1], vis[1:])]
    inner = [w for w in occ if w[0] > et0 + 1 and w[1] < et1 - 1]
    assert len(inner) >= 6
    for w in inner:
        g = min(gaps, key=lambda x: abs(x[0] - w[0]))
        assert abs(g[0] - w[0]) < 1.0 and abs(g[1] - w[1]) < 1.0


def test_metrics_and_union():
    w1 = [(0.0, 10.0), (50.0, 60.0)]
    w2 = [(5.0, 20.0)]
    u = cov.union(w1, w2)
    assert u == [(0.0, 20.0), (50.0, 60.0)]
    m = cov.metrics(u, 0.0, 100.0)
    assert m["percent"] == 30.0 and m["max_gap"] == 40.0
    assert abs(m["mean_response"] - (30**2 + 40**2) / 2 / 100) < 1e-12


def test_elevation_windows_match_spice_gf(lunar_orbiter, tmp_path):
    """Station on the Moon as an SPK in IAU_MOON plus a topocentric TK frame
    defined in the kernel pool; GF latitude of the orbiter in that frame is
    the elevation."""
    et0, et1, eph = lunar_orbiter
    lat, lon = -60.0, 30.0
    site = cov.GroundTarget("site", lat, lon, body="MOON")
    st = np.tile(np.r_[site.r_fixed, 0, 0, 0], (3, 1))
    ets = np.array([et0 - 3600, 0.5 * (et0 + et1), et1 + 3600])
    spk = export.write_spk(tmp_path / "station.bsp", -999101, 301, "IAU_MOON", ets, st, degree=1)
    spice.load(str(spk))
    fid = 1999101
    sp.pipool("FRAME_HALO_TOPO", [fid])
    sp.pcpool(f"FRAME_{fid}_NAME", ["HALO_TOPO"])
    sp.pipool(f"FRAME_{fid}_CLASS", [4])
    sp.pipool(f"FRAME_{fid}_CLASS_ID", [fid])
    sp.pipool(f"FRAME_{fid}_CENTER", [-999101])
    sp.pcpool(f"TKFRAME_{fid}_RELATIVE", ["IAU_MOON"])
    sp.pcpool(f"TKFRAME_{fid}_SPEC", ["ANGLES"])
    sp.pcpool(f"TKFRAME_{fid}_UNITS", ["DEGREES"])
    sp.pdpool(f"TKFRAME_{fid}_ANGLES", [-lon, -(90.0 - lat), 180.0])
    sp.pipool(f"TKFRAME_{fid}_AXES", [3, 2, 3])
    el_min = 10.0
    mine = cov.access_windows([cov.elevation(site, eph, el_min)], et0, et1, step=60)
    cnf = sp.cell_double(2)
    sp.wninsd(et0, et1, cnf)
    res = sp.cell_double(2000)
    sp.gfposc("-999", "HALO_TOPO", "NONE", "-999101", "LATITUDINAL", "LATITUDE", ">", np.radians(el_min), 0.0,
              60.0, 1000, cnf, res)
    ref = [sp.wnfetd(res, i) for i in range(sp.wncard(res))]
    assert len(ref) >= 3 and len(mine) == len(ref)
    for (a, b), (c, d) in zip(mine, ref):
        for x, y in ((a, c), (b, d)):
            if et0 + 1 < y < et1 - 1:
                assert abs(x - y) < 1.0


@pytest.mark.network
def test_screening_pipeline_against_mode_a():
    from halo import smallbody as sb
    rep = sb.screen({"AND": ["a|LT|1.3", "a|GT|0.8", "e|LT|0.2", "i|LT|4", "H|LT|26"]}, 2030, limit=300,
                    n_porkchop=40)
    # porkchop-level ranking reproduces JPL's; the analytic proxy alone is a weak screen
    assert rep["porkchop_vs_mode_a"]["rho"] > 0.9
    assert rep["mode_a"]["rho"] < rep["porkchop_vs_mode_a"]["rho"]


def test_target_covariance_mapping():
    import json
    from halo import smallbody as sb
    cov = json.loads((DATA / "sbdb_covariance.json").read_text(encoding="utf-8"))
    et = spice.utc2et(["2030-07-22", "2032-04-07"])
    out = {}
    for k, c in cov.items():
        c = dict(c, nominal=np.array(c["nominal"]), P=np.array(c["P"]))
        out[k] = sb.position_uncertainty(c, et)
    # condition code 6 object: of order 1e6 km; well-determined Bennu: kilometres
    assert out["2022 GA2"][0]["sigma_max_km"] > 1e5
    assert out["101955"][0]["sigma_max_km"] < 100.0
    # uncertainty grows away from the covariance epoch
    assert out["2022 GA2"][1]["sigma_max_km"] > out["2022 GA2"][0]["sigma_max_km"]
