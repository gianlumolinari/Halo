"""M2 validation: periodic orbits against the JPL Three-Body Periodic Orbits
catalogue; manifolds and planar heteroclinic connections."""
import json
from pathlib import Path

import numpy as np
import pytest

from halo import cr3bp
from halo.models import CR3BP
from halo.propagate import section

EM = CR3BP.system("earth-moon")
CAT = json.loads((Path(__file__).parent / "data" / "jpl_periodic_subset.json").read_text(encoding="utf-8"))


def _rows(key):
    return [[float(s) for s in r] for r in CAT[key]["data"]]


@pytest.mark.parametrize("key", ["halo-1-N", "halo-2-S", "lyapunov-1-None", "dro-None-None"])
def test_catalogue_members_are_fixed_points_of_the_corrector(key):
    sysd = CAT[key]["system"]
    assert float(sysd["mass_ratio"]) == EM.mu
    for v in _rows(key):
        x0, C, T, stab = np.array(v[:6]), v[6], v[7], v[8]
        if stab > 5e4:                 # extremely unstable members: skip the period check
            continue
        po = cr3bp.correct_symmetric(EM, x0, T / 2, fix="jacobi", jacobi=C)
        assert np.abs(po.x0 - x0).max() < 1e-9
        assert abs(po.period - T) < 1e-9 * T
        assert abs(po.stability - stab) / stab < 1e-6


def test_lyapunov_family_and_halo_bifurcation():
    ly = cr3bp.lyapunov_family(EM, "L1", n=40)
    tang = [b for b in ly.bifurcations if "tangent" in b[1]]
    assert tang
    C_bif = tang[0][3].jacobi
    # the catalogue's L1 halo family starts at C = 3.17434351933012
    assert abs(C_bif - 3.17434351933012) < 2e-5
    halo = cr3bp.halo_family(EM, "L1", from_family=ly, n=30)
    assert halo[-1].x0[2] > 0.05 and all(o.periodicity_error() < 1e-9 for o in halo.orbits[::10])


def test_l1_l2_heteroclinic_connection_planar():
    C = 3.15
    a = cr3bp.lyapunov_family(EM, "L1", n=30).at_jacobi(C)
    b = cr3bp.lyapunov_family(EM, "L2", n=30).at_jacobi(C)
    sec = section(0, 1 - EM.mu, 0, terminal=1)
    Wu = cr3bp.manifold(a, stable=False, branch=-1, n=300, eps_km=30, t_max=8, events=[sec])
    Ws = cr3bp.manifold(b, stable=True, branch=-1, n=300, eps_km=30, t_max=8, events=[sec])
    cs = cr3bp.heteroclinic(Wu, Ws)
    assert len(cs) >= 2
    for c in cs:
        assert c.converged
        assert c.dv < 1e-6                     # km/s: a natural connection
        assert abs(EM.jacobi(c.x_patch_a) - C) < 1e-6
    tr = cs[0].to_trajectory()
    assert len(tr.segments) == 2 and tr.total_dv() < 1e-6


def test_spatial_halo_connection_with_reported_dv():
    C = 3.10
    a = cr3bp.halo_family(EM, "L1", n=40).at_jacobi(C)
    b = cr3bp.halo_family(EM, "L2", n=40).at_jacobi(C)
    sec = section(0, 1 - EM.mu, 0, terminal=1)
    moon = (1 - EM.mu, 0, 0)
    Wu = cr3bp.manifold_toward(a, stable=False, point=moon, events=[sec], n=300, eps_km=30, t_max=8)
    Ws = cr3bp.manifold_toward(b, stable=True, point=moon, events=[sec], n=300, eps_km=30, t_max=8)
    cs = [c for c in cr3bp.heteroclinic(Wu, Ws, planar=False) if c.converged]
    assert cs
    best = min(cs, key=lambda c: c.dv)
    assert np.linalg.norm(best.x_patch_a[:3] - best.x_patch_b[:3]) * EM.lstar < 1e-3      # km
    assert 0.0 < best.dv < 1.0                                                              # km/s, reported


def test_two_impulse_bridge_closes_non_intersecting_traces():
    from halo.propagate import propagate
    C = 3.10
    a = cr3bp.halo_family(EM, "L1", n=40).at_jacobi(C)
    b = cr3bp.halo_family(EM, "L2", n=40).at_jacobi(C)
    sec = section(0, 1 - EM.mu, 0, terminal=1)
    Wu = cr3bp.manifold(a, stable=False, branch=1, n=200, eps_km=30, t_max=8, events=[sec])
    Ws = cr3bp.manifold(b, stable=True, branch=1, n=200, eps_km=30, t_max=8, events=[sec])   # exterior branch
    br = cr3bp.bridge(Wu, Ws)
    end = propagate(EM, np.r_[br.x_dep[:3], br.v_dep], 0.0, br.t_transfer).xf
    assert np.linalg.norm(end[:3] - br.x_arr[:3]) * EM.lstar < 1e-3          # km: arc lands on W^s(B)
    assert 0.0 < br.dv < 2.0                                                  # km/s


def test_klmr_sun_jupiter_2_2_heteroclinic_points():
    """Koon-Lo-Marsden-Ross (Chaos 2000, Sec. 3.5, Fig. 3.13(b); book 2022,
    Sec. 3.5, Fig. 3.5.1(b)): Sun-Jupiter, C = 3.037 in their convention
    (C_halo = C - mu(1 - mu)). The first transversal intersection on
    x = 1 - mu is (q, p) = (2, 2), two points near y = 0.042; the points and
    the four section curves are compared with values digitised from the
    figure (tests/data/klmr_sun_jupiter_c3037.json)."""
    ref = json.loads((Path(__file__).parent / "data" / "klmr_sun_jupiter_c3037.json").read_text(encoding="utf-8"))
    mu = ref["mu"]
    m = CR3BP(mu=mu, lstar=7.785e8, tstar=float(np.sqrt(7.785e8**3 / 1.26713e11)), primaries=("SUN", "JUPITER"))
    Cm = ref["C_klmr"] - mu * (1 - mu)
    a = cr3bp.lyapunov_family(m, "L1", n=60).at_jacobi(Cm)
    b = cr3bp.lyapunov_family(m, "L2", n=60).at_jacobi(Cm)
    sec, pt = section(0, 1 - mu, 0), (1 - mu, 0.0, 0.0)
    Wu = cr3bp.manifold_toward(a, stable=False, point=pt, events=[sec], n=400, t_max=8.0, max_events=3)
    Ws = cr3bp.manifold_toward(b, stable=True, point=pt, events=[sec], n=400, t_max=8.0, max_events=3)
    dig, tol = ref["digitised"], ref["digitised"]["uncertainty"]
    for key, W, k in (("u1", Wu, 1), ("u2", Wu, 2), ("s1", Ws, 1), ("s2", Ws, 2)):
        x = W.crossings(k)[2]
        e = dig["extents"][key]
        assert np.allclose([x[:, 1].min(), x[:, 1].max()], e["y"], atol=3e-4), key
        assert np.allclose([x[:, 4].min(), x[:, 4].max()], e["ydot"], atol=6e-3), key
    for q, p in ((1, 1), (1, 2), (2, 1)):                     # no earlier intersection
        assert not cr3bp.heteroclinic(Wu, Ws, k_u=q, k_s=p), (q, p)
    cs = cr3bp.heteroclinic(Wu, Ws, k_u=2, k_s=2)
    assert len(cs) == 2 and all(c.converged and c.dv < 1e-6 for c in cs)
    got = sorted((c.x_patch_a[1], c.x_patch_a[4]) for c in cs)
    for (y, yd), (yr, ydr) in zip(got, sorted(map(tuple, dig["points"]))):
        assert abs(y - yr) < tol["y"] and abs(yd - ydr) < tol["ydot"]
    for c in cs:
        assert abs(m.jacobi(c.x_patch_a) + mu * (1 - mu) - ref["C_klmr"]) < 1e-9


@pytest.mark.parametrize("L,branch", [("L1", "N"), ("L1", "S"), ("L2", "N"), ("L2", "S")])
def test_halo_branch_follows_the_jpl_convention(L, branch):
    """North means the largest excursion is towards +z, at L1 and at L2 (JPL catalogue)."""
    fam = cr3bp.halo_family(EM, L, n=25, branch=branch)
    assert cr3bp.is_north(fam[-1]) == (branch == "N")
    assert fam[-1].periodicity_error() < 1e-8
    key = f"halo-{L[1]}-{branch}"
    if key in CAT:                                         # the catalogue's own members, same test
        row = [float(v) for v in CAT[key]["data"][len(CAT[key]["data"]) // 2]]
        assert cr3bp.is_north(cr3bp.PeriodicOrbit(EM, np.array(row[:6]), row[7])) == (branch == "N")


def test_mirror_image_keeps_the_stability_index():
    o = cr3bp.halo_family(EM, "L2", n=12, branch="S")[-1]
    q = cr3bp.mirror_z(o)
    assert cr3bp.is_north(q) and abs(q.jacobi - o.jacobi) < 1e-13 and abs(q.stability - o.stability) < 1e-6 * o.stability
