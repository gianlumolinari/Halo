"""Recommended additions: periapsis maps, FTLE, covariance, eclipses
(against SPICE GF), station keeping, launch-vehicle curves."""
import json
from pathlib import Path

import numpy as np
import spiceypy as sp

from halo import analysis as an
from halo import constants as C
from halo import coverage as cov
from halo import cr3bp, export, spice
from halo.models import CR3BP, TwoBody
from halo.propagate import propagate

EM = CR3BP.system("earth-moon")
CAT = json.loads((Path(__file__).parent / "data" / "jpl_periodic_subset.json").read_text(encoding="utf-8"))


def test_periapsis_map_states_are_periapses_at_fixed_energy():
    pm = an.periapsis_map(EM, 3.1, np.linspace(0.01, 0.05, 6), np.linspace(0, 2 * np.pi, 12, endpoint=False),
                          n_peri=3, t_max=10.0, impact_radius=1737.4 / EM.lstar)
    c = np.array([1 - EM.mu, 0, 0])
    x = pm.x[np.isfinite(pm.t)]
    assert len(x) > 50
    assert np.abs(np.einsum("ij,ij->i", x[:, :3] - c, x[:, 3:])).max() < 1e-10
    assert np.abs(EM.jacobi(x) - 3.1).max() < 1e-9


def test_ftle_matches_single_stm_svd():
    X = np.array([[0.83, 0, 0, 0, 0.12, 0], [0.9, 0.05, 0, 0.01, 0.1, 0]])
    f = an.ftle(EM, X, 0.0, 3.0)
    for i in range(2):
        s = propagate(EM, X[i], 0, 3.0, stm=True)
        assert abs(f[i] - np.log(np.linalg.svd(s.stm, compute_uv=False)[0]) / 3.0) < 1e-10


def test_unscented_matches_linear_for_small_covariance():
    x0 = np.array([0.83, 0, 0, 0, 0.12, 0])
    P0 = np.diag([1e-12] * 6)        # small: second-order terms scale with P
    (xl, Pl), = an.covariance_linear(EM, x0, P0, 0.0, 1.0)
    xm, Pu = an.covariance_unscented(EM, x0, P0, 0.0, 1.0)
    assert np.abs(xm - xl).max() < 5e-8     # second-order mean shift, scales with P (1.7e-4 at P = 1e-8)
    assert np.abs(Pu - Pl).max() / np.abs(Pl).max() < 1e-3


def test_eclipse_windows_match_spice_gf(tmp_path):
    et0 = spice.utc2et("2026-06-01T00:00:00")
    mu = C.GM["MOON"]
    r = 1737.4 + 300.0
    e1 = spice.position("SUN", et0, "MOON", "J2000")
    e1 /= np.linalg.norm(e1)
    e2 = np.cross([0, 0, 1.0], e1)
    e2 /= np.linalg.norm(e2)
    x0 = np.r_[r * e1, np.sqrt(mu / r) * e2]
    m = TwoBody(mu=mu, center="MOON", frame="J2000")
    tt = np.linspace(0, 86400.0, 1441)
    s = propagate(m, x0, 0, tt[-1], t_eval=tt, rtol=1e-13, atol=1e-13)
    V = np.array([m.f(0, s.x[k])[:3] for k in range(len(tt))])
    states = np.hstack([s.x[:, :3], V])
    p = export.write_spk(tmp_path / "ecl.bsp", -998, 301, "J2000", et0 + tt, states)
    spice.load(str(p))
    eph = cov.Ephem(et0 + tt, states, "MOON")
    mine = an.eclipse_windows(eph, bodies=("MOON",), step=30.0)["MOON"]
    cnf = sp.cell_double(2)
    sp.wninsd(et0, et0 + tt[-1], cnf)
    res = sp.cell_double(1000)
    sp.gfoclt("ANY", "MOON", "ELLIPSOID", "IAU_MOON", "SUN", "ELLIPSOID", "IAU_SUN", "NONE", "-998", 30.0, cnf, res)
    ref = [sp.wnfetd(res, i) for i in range(sp.wncard(res))]
    inner = [w for w in ref if w[0] > et0 + 1 and w[1] < et0 + tt[-1] - 1]
    assert len(inner) >= 5
    for a, b in inner:
        w = min(mine, key=lambda x: abs(x[0] - a))
        assert abs(w[0] - a) < 1.0 and abs(w[1] - b) < 1.0


def test_stationkeeping_grows_with_navigation_error():
    v = [float(s) for s in CAT["halo-1-N"]["data"][8]]
    po = cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])
    lo = an.stationkeeping_mc(EM, po.x0, po.period, revs=6, nav_sigma_pos=0.1, nav_sigma_vel=1e-6, trials=10)
    hi = an.stationkeeping_mc(EM, po.x0, po.period, revs=6, nav_sigma_pos=1.0, nav_sigma_vel=1e-5, trials=10)
    assert 0 < lo["mean_m_s_per_year"] < hi["mean_m_s_per_year"]


def test_launch_vehicle_interpolation():
    lv = an.LaunchVehicle("table", [0, 10, 20], [3000, 2500, 2000])
    assert lv(5.0) == 2750 and np.isnan(lv(30))
    assert lv.objective(np.sqrt(10.0), 0.0) == 2500


def test_tisserand_parameter_approximates_jacobi_far_from_secondary():
    je = CR3BP.from_bodies("JUPITER", "EUROPA")
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-2.5, 2.5, 400), rng.uniform(-2.5, 2.5, 400), np.zeros(400),
                         rng.uniform(-0.3, 0.3, 400), rng.uniform(-0.3, 0.3, 400), np.zeros(400)])
    r2 = np.linalg.norm(X[:, :3] - [1 - je.mu, 0, 0], axis=1)
    rp, ra = an.osculating_rp_ra(je, X)
    ok = (r2 > 0.5) & np.isfinite(ra) & (ra > 0) & (rp > 0.05)
    T = an.tisserand_from_rp_ra(rp[ok], ra[ok], je.mu)
    # C - T is O(mu) (the secondary's potential and the mu^2 terms)
    assert np.abs(T - je.jacobi(X[ok])).max() < 20 * je.mu
