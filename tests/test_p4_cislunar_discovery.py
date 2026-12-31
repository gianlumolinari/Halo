"""Tests for Phase P4: NRHO & cislunar workbench, homoclinic & general connections,
inertial-velocity cycler fix + interplanetary cyclers + break-even, and Orbit Discovery Studio."""
from __future__ import annotations

import numpy as np
import pytest

from halo import cislunar as cl, cr3bp as C3, cyclers, discovery as disc, time as mdtime
from halo.models import CR3BP


def test_cislunar_catalog_resonance_eclipse_sk_and_elfo():
    nrho = cl.get_catalog_orbit("NRHO L2 S 9:2", refine=True)
    met = cl.orbit_metrics(nrho)
    assert 6.3 < met["period_days"] < 6.8
    assert 1000.0 < met["perilune_alt_km"] < 3500.0
    assert 60000.0 < met["apolune_alt_km"] < 75000.0
    assert met["closure_km"] < 1e-3

    # Eclipse phasing scan (short 0.15 yr, 6 phases)
    et0 = mdtime.Epoch.parse("2028-10-01T00:00:00 UTC").et
    ecl = cl.eclipse_phasing_scan(nrho, et0, years=0.15, n_phases=6, step_hours=6.0)
    assert len(ecl["phases"]) == 6 and ecl["best_total_min"] >= 0.0

    # DE440 ephemeris stacking (2 revs, 3 nodes/rev)
    st = cl.stack_ephemeris(nrho, et0, revs=2, nodes_per_rev=3, max_iter=6)
    assert st["nodes"] == 7 and st["max_pos_gap_km"] < 1000.0

    # NRHO x-axis-crossing SK (2 revs x 2 MC)
    sk = cl.station_keeping_nrho(nrho, revs=2, n_mc=2, nav_sigma_km=0.5, min_burn_mms=1.0, seed=1)
    assert np.isfinite(sk["mean_dv_ms_yr"]) and sk["mean_dv_ms_yr"] >= 0.0

    # ELFO
    elfo = cl.elfo_design()
    assert elfo["safe"] and 10.0 < elfo["period_hr"] < 30.0
    assert 0.5 < elfo["south_pole_cov_frac"] <= 1.0


@pytest.mark.parametrize("p,q", [(9, 2), (4, 1), (3, 1), (5, 1)])
def test_synodic_resonance_has_the_period_asked_for(p, q):
    r = cl.find_synodic_resonance(p, q)
    po = r["orbit"]
    assert p * po.period / (2 * np.pi) * 27.321661 == pytest.approx(q * 29.530588853, rel=1e-9)
    assert po.periodicity_error() * po.model.lstar < 1e-3 and r["metrics"]["synodic_ratio"] == pytest.approx(p / q, rel=1e-9)
    assert po.states(50).x[:, 2].min() < -0.1                    # it reaches far below the plane of the Moon's orbit


def test_listed_resonant_orbits_have_the_period_of_their_name():
    for name, ratio in (("NRHO L2 S 9:2", 4.5), ("NRHO L2 S 4:1", 4.0), ("NRHO L2 S 3:1", 3.0)):
        assert cl.orbit_metrics(cl.get_catalog_orbit(name))["synodic_ratio"] == pytest.approx(ratio, rel=2e-3)


def test_synodic_resonance_in_a_family():
    from halo import manifold_links
    fam = manifold_links.family(CR3BP.system("earth-moon"), "L2", "halo (south)")
    r = cl.find_synodic_resonance(5, 2, fam)
    assert abs(fam.period - r["target_period"]).argmin() == r["index"] and r["period_error_days"] < 0.15


def test_homoclinic_and_connect_orbits():
    m = CR3BP.system("earth-moon")
    po = C3.lyapunov_seed(m, "L1", ax_km=3000.0)
    # Branch +1 toward Moon, section at x = 1 - mu
    res = C3.connect_orbits(po, po, branch_u=1, branch_s=1, section_kind="x", n=40, t_max=8.0)
    assert res["kind"] in ("homoclinic", "bridge", "none")
    # Different-energy bridge between L1 and L2
    po2 = C3.lyapunov_seed(m, "L2", ax_km=3000.0)
    res2 = C3.connect_orbits(po, po2, branch_u=1, branch_s=-1, section_kind="apsis", n=40, t_max=8.0)
    assert "Wu" in res2 and "Ws" in res2


def test_cyclers_inertial_speed_and_interplanetary():
    # Verify inertial body-relative speed fix differs from rotating speed when off-body
    m = CR3BP.system("earth-moon")
    dro = C3.dro_seed(m, d_km=70000.0)
    ch = cyclers.characterise(dro, n_samples=400)
    assert ch["perilunes"]
    p0 = ch["perilunes"][0]
    assert "speed_rot_kms" in p0 and abs(p0["speed_rel_kms"] - p0["speed_rot_kms"]) > 0.05

    # Interplanetary Aldrin cycler & break-even
    ald = cyclers.interplanetary_cycler("aldrin")
    assert 760 < ald["synodic_period_days"] < 800
    assert ald["taxi_dv_origin_kms"] > 3.5
    be = cyclers.fleet_and_breakeven(ald, habitat_mass_t=40.0, taxi_mass_t=8.0, n_missions=15)
    assert be["setup_imleo_t"] > 0 and len(be["missions"]) == 15
    assert be["breakeven_mission"] is not None and be["breakeven_mission"] <= 15


def test_discovery_presets_scorecard_novelty_and_export(tmp_path):
    assert len(disc.MISSION_PRESETS) == 8
    m = CR3BP.system("earth-moon")
    orbs = disc.discover(m, C=[3.10], n=80, t_max=5.0, progress=lambda *_: None)
    uniq = disc.deduplicate_orbits(orbs + orbs[:1])
    assert len(uniq) == len(disc.deduplicate_orbits(orbs))
    if uniq:
        sc = disc.score_orbit_suitability(uniq[0])
        assert sc["grade"] in ("A", "B", "C", "D", "F")
        nov = disc.classify_novelty(uniq[0])
        assert "Known" in nov or "Novel" in nov
    for fmt in ("csv", "json", "tex"):
        p = disc.export_catalog(uniq[:5], tmp_path / f"cat.{fmt}", fmt=fmt)
        assert p.is_file()
