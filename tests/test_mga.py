"""M3 validation: Lambert, flybys, approximate ephemerides and MGA fitness
against pykep (independent implementation); optimiser against pygmo's result
on the same problem; porkchop and Tisserand consistency."""
import numpy as np
import pytest

import halo._kernels as K
from halo import constants as C
from halo.mga import Body, MGAProblem, jpl_lp_state, porkchop, tisserand_curves, tisserand_parameter
from halo.optimise import optimise

pk = pytest.importorskip("pykep")
MU = pk.MU_SUN / 1e9


def pk_source(body, et):
    pl = pk.planet.jpl_lp(body.lower())
    return np.array([np.r_[pl.eph(pk.epoch(float(e / 86400 + 0.5)))] for e in np.atleast_1d(et)]).reshape(-1, 6) / 1000


def pk_bodies(seq):
    out = []
    for s in seq:
        p = pk.planet.jpl_lp(s.lower())
        out.append(Body(s, p.mu_self / 1e9, p.radius / 1e3, p.safe_radius / 1e3))
    return out


def cassini1():
    seq = ["EARTH", "VENUS", "VENUS", "EARTH", "JUPITER", "SATURN"]
    return MGAProblem(seq, t0=(-1000, 0), tof=[(30, 400), (100, 470), (30, 400), (400, 2000), (1000, 6000)],
                      encoding="mga", vinf_free=3.0, arrival="orbit", rp_target=108950.0, e_target=0.98,
                      ephemeris=pk_source, bodies=pk_bodies(seq), mu_sun=MU, slot=4)


def eve():
    seq = ["EARTH", "VENUS", "EARTH"]
    return MGAProblem(seq, t0=(0, 3000), tof=[(10, 500), (10, 500)], encoding="mga-1dsm", vinf=(0.5, 2.5),
                      eta=(0.1, 0.9), arrival="rendezvous", ephemeris=pk_source, bodies=pk_bodies(seq),
                      mu_sun=MU, slot=5)


def test_lambert_vs_pykep_multirev():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(300):
        r1 = rng.normal(size=3) * 1.5e8
        r2 = rng.normal(size=3) * 2e8
        tof = rng.uniform(50, 1500) * 86400
        lp = pk.lambert_problem(r1.tolist(), r2.tolist(), tof, MU, False, 5)
        v1, v2, nsol, ierr = K.md_lambert(r1, r2, tof, MU, 0, 5)
        assert nsol == len(lp.get_v1())
        worst = max(worst, np.abs(v1[:, :nsol].T - np.array(lp.get_v1())).max(),
                    np.abs(v2[:, :nsol].T - np.array(lp.get_v2())).max())
    assert worst < 1e-10


def test_lambert_satisfies_kepler():
    from halo.propagate import kepler
    r1, r2, tof = np.array([1.5e8, 0, 0]), np.array([0, 2.2e8, 1e7]), 400 * 86400.0
    v1, v2, nsol, _ = K.md_lambert(r1, r2, tof, C.GM["SUN"], 0, 2)
    for k in range(nsol):
        r, v = kepler(r1, v1[:, k], tof, C.GM["SUN"])
        assert np.linalg.norm(r[0] - r2) < 1e-3 and np.linalg.norm(v[0] - v2[:, k]) < 1e-9


def test_flybys_vs_pykep():
    rng = np.random.default_rng(2)
    pl = pk.planet.jpl_lp("venus")
    for _ in range(20):
        vin, vout = rng.normal(size=3) * 5, rng.normal(size=3) * 5
        ref = pk.fb_vel((vin * 1e3).tolist(), (vout * 1e3).tolist(), pl) / 1e3
        assert abs(K.md_flyby(2, vin, vout, np.zeros(3), pl.mu_self / 1e9, 0, 0, pl.safe_radius / 1e3)[1] - ref) < 1e-12
    vpl = np.array([0, 35.0, 0])
    vin = vpl + rng.normal(size=3) * 5
    ref = np.array(pk.fb_prop((vin * 1e3).tolist(), (vpl * 1e3).tolist(), 1.5 * pl.radius, 0.7, pl.mu_self)) / 1e3
    out = K.md_flyby(1, vin, np.zeros(3), vpl, pl.mu_self / 1e9, 1.5 * pl.radius / 1e3, 0.7, 0)[0]
    assert np.abs(out - ref).max() < 1e-12
    # periapsis-burn model: zero Delta-v when |vin| = |vout| and the turn is reachable
    v = np.array([5.0, 0, 0])
    w = np.array([5 * np.cos(0.5), 5 * np.sin(0.5), 0])
    dv, rp = K.md_flyby(3, v, w, np.zeros(3), 324859.0, 0, 0, 0)[1:]
    assert dv < 1e-12 and abs(2 * np.arcsin(1 / (1 + rp * 25 / 324859.0)) - 0.5) < 1e-12


def test_jpl_lp_vs_pykep():
    for p in ["earth", "venus", "mars", "jupiter", "saturn"]:
        r, v = pk.planet.jpl_lp(p).eph(pk.epoch(1234.5))
        rr, vv = jpl_lp_state(p, 1234.5)
        # differences come only from the AU value (pykep 149597870.691 km)
        assert np.abs(rr - np.array(r) / 1e3).max() < 1e-9 * np.linalg.norm(rr) * 1e3
        assert np.abs(vv - np.array(v) / 1e3).max() < 1e-8


@pytest.mark.parametrize("make,udp", [(cassini1, "cassini1"), (eve, "eve_mga1dsm")])
def test_mga_fitness_matches_pykep_gym(make, udp):
    from pykep.trajopt import gym
    prob = make()
    ref = getattr(gym, udp)
    lb, ub = prob.bounds()
    X = lb + np.random.default_rng(0).random((200, lb.size)) * (ub - lb)
    f = prob.fitness(X)
    Xp = X.copy()
    if prob.encoding == "mga-1dsm":
        Xp[:, 3] *= 1000.0
    fr = np.array([ref.fitness(x)[0] / 1000 for x in Xp])
    assert np.abs(f - fr).max() < 1e-8


@pytest.mark.slow
def test_optimiser_reaches_pygmo_best_on_cassini1():
    # pygmo SADE (3 x 150k evaluations) on pykep's cassini1 gives 2.718458 km/s
    r = optimise(cassini1(), "jde", pop=60, gens=3000, restarts=4, seed=1)
    assert r.f < 2.7185 + 1e-3


def test_porkchop_cell_equals_direct_lambert():
    pc = porkchop("EARTH", "MARS", np.array([7300.0, 7310.0]), np.array([200.0, 250.0]), maxrev=0)
    from halo import spice
    et1 = spice.mjd2000_to_et(7310.0)
    s1 = spice.state("EARTH", et1, "SUN", "ECLIPJ2000")
    s2 = spice.state("MARS", et1 + 250 * 86400, "SUN", "ECLIPJ2000")
    v1, v2, n, _ = K.md_lambert(s1[:3], s2[:3], 250 * 86400.0, C.GM["SUN"], 0, 0)
    assert abs(pc["vinf_dep"][1, 1] - np.linalg.norm(v1[:, 0] - s1[3:])) < 1e-10
    assert abs(pc["vinf_arr"][1, 1] - np.linalg.norm(v2[:, 0] - s2[3:])) < 1e-10


def test_tisserand_contour_is_constant_T():
    cur = tisserand_curves(["EARTH"], [3.0, 6.0])["EARTH"]
    ap = C.SMA["EARTH"]
    vp = np.sqrt(C.GM["SUN"] / ap)
    for V, rp, ra, _ in cur:
        ok = np.isfinite(rp)
        a = 0.5 * (rp[ok] + ra[ok]) * C.AU
        e = (ra[ok] - rp[ok]) / (ra[ok] + rp[ok])
        T = tisserand_parameter(a, e, 0.0, ap)
        assert np.allclose(T, 3 - (V / vp) ** 2, atol=1e-10)


def test_bplane_consistency():
    from halo.mga import bplane
    mu = 324859.0
    vi = np.array([5.0, 1.0, 0.5])
    ang = 0.6
    k = np.cross(vi, [0, 0, 1.0])
    k /= np.linalg.norm(k)
    vo = vi * np.cos(ang) + np.cross(k, vi) * np.sin(ang)
    b = bplane(vi, vo, mu)
    V = np.linalg.norm(vi)
    assert abs(b["turn_deg"] - np.degrees(ang)) < 1e-9
    assert abs(b["B"] - b["rp"] * np.sqrt(1 + 2 * mu / (b["rp"] * V**2))) < 1e-6
    assert abs(np.hypot(b["BT"], b["BR"]) - b["B"]) < 1e-6


def test_pareto_front_is_monotone_and_sequence_search_ranks():
    from halo import spice
    from halo.mga import pareto_front, sequence_search
    mj = spice.et_to_mjd2000(spice.utc2et(["2030-01-01", "2032-12-31"]))
    t0 = (float(mj[0]), float(mj[1]))
    prob = MGAProblem(["EARTH", "VENUS", "EARTH", "JUPITER"], t0=t0, tof=[(80, 400), (300, 700), (600, 1500)],
                      encoding="mga-1dsm", arrival="orbit", rp_target=12 * C.RADIUS["JUPITER"], e_target=0.9,
                      vinf=(0.0, 4.0), slot=6)
    tof, dv, xs = pareto_front(prob, [1300, 1500, 1700], gens=400)
    assert np.all(np.diff(tof) > 0) and np.all(np.diff(dv) < 0)
    seqs = sequence_search("EARTH", "JUPITER", ["VENUS", "EARTH", "MARS"], 2, t0, encoding="mga", arrival="orbit",
                           rp_target=12 * C.RADIUS["JUPITER"], e_target=0.9, vinf_free=4.0, gens=300)
    # cheapest first; the jDE runs are short, so the exact order of close sequences
    # changes with the platform's floating point: only require EVEJ among those returned
    dvs = [s[1] for s in seqs]
    assert dvs == sorted(dvs) and np.isfinite(dvs[0])
    assert ["EARTH", "VENUS", "EARTH", "JUPITER"] in [s[0] for s in seqs]
