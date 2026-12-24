"""Regression tests for Phase P0 correctness, security, and numerical fixes."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from halo import _kernels as K
from halo import analysis as an
from halo import cache
from halo import constants as C
from halo import coverage as cov
from halo import export, mission, safe_io, spice
from halo.gui import results as gui_results
from halo.models import CR3BP, EphemerisNBody, TwoBody
from halo.propagate import kepler, propagate, propagate_taylor, section
from halo.trajectory import Segment, Trajectory


def test_safe_io_roundtrip_and_no_pickle_rce():
    m = CR3BP.system("earth-moon")
    payload = {
        "arr": np.linspace(0, 1, 17).reshape(17),
        "nan": float("nan"),
        "inf": float("inf"),
        "c": 1.5 - 2.25j,
        "tup": (1, "a", {3, 4}),
        "model": m,
        "__t__": "literal-key",
    }
    blob = safe_io.dumps(payload)
    out = safe_io.loads(blob)
    assert np.array_equal(out["arr"], payload["arr"])
    assert np.isnan(out["nan"]) and np.isinf(out["inf"])
    assert out["c"] == payload["c"]
    assert out["tup"] == (1, "a", {3, 4})
    assert out["model"].to_dict() == m.to_dict()
    assert out["__t__"] == "literal-key"


def test_results_rejects_path_traversal_keys():
    for bad in ("../evil", "../../tmp/pwn", "abc/def", "not-hex!", "", "1234", "a" * 100):
        assert gui_results.exists(bad) is False
        with pytest.raises(ValueError):
            gui_results.load(bad)
        with pytest.raises(ValueError):
            cache.validate_key(bad)


def test_cache_memo_and_prune(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    calls = []

    def build():
        calls.append(1)
        return {"x": np.arange(1000, dtype=float)}

    a = cache.memo("unit", {"k": 1}, build, kernels=False)
    b = cache.memo("unit", {"k": 1}, build, kernels=False)
    assert len(calls) == 1 and np.array_equal(a["x"], b["x"])
    # Prune aggressively
    cache.memo("unit", {"k": 2}, build, kernels=False)
    removed = cache.prune(tmp_path, max_bytes=100)
    assert removed >= 2


def test_j2_analytic_hessian_exact_and_traceless():
    R = C.RADIUS["EARTH"]
    et0 = 8.5e8
    eph = EphemerisNBody(center="EARTH", bodies=("MOON",), et_ref=et0, lstar=R, span=(-1, 2), eps=0.0,
                         j2=1.08262668e-3, j2_radius=R, pole=(0.2, -0.3, 0.93), slot=5)
    x = np.array([1.2, -0.7, 0.85, 0.3, 0.6, -0.4])
    A = eph.A(0.0, x)
    G = A[3:6, 0:3]
    # Symmetric and Laplace-traceless outside body
    assert np.allclose(G, G.T, atol=1e-15, rtol=1e-14)
    assert abs(np.trace(G)) < 1e-13
    # Match central FD to high precision (1e-10 relative)
    h = 1e-6
    FD = np.zeros((3, 3))
    for j in range(3):
        dx = np.zeros(6)
        dx[j] = h
        FD[:, j] = (eph.f(0.0, x + dx)[3:6] - eph.f(0.0, x - dx)[3:6]) / (2 * h)
    assert np.max(np.abs(G - FD)) / np.max(np.abs(FD)) < 1e-9


def test_battin_fq_matches_direct_without_cancellation():
    # LEO perturbed by Sun: r / r_sun ~ 5e-5
    et0 = 8.5e8
    R = C.RADIUS["EARTH"]
    eph = EphemerisNBody(center="EARTH", bodies=("SUN",), et_ref=et0, lstar=R, span=(-1, 2), slot=5)
    tb = TwoBody(mu=C.GM["EARTH"], lstar=R, tstar=eph.tstar)
    x = np.array([1.1, 0.0, 0.0, 0.0, 0.95, 0.0])
    a_tot = eph.f(0.0, x)[3:6]
    a_2b = tb.f(0.0, x)[3:6]
    a_3b = a_tot - a_2b
    # Analytic tidal approximation: mu_s / r_s^3 * (3 (r.u) u - r)
    rs = eph.body_state("SUN", 0.0)[0, :3]
    rn = np.linalg.norm(rs)
    u = rs / rn
    mu_s = C.GM["SUN"] * eph.tstar**2 / R**3
    r = x[:3]
    a_tidal = (mu_s / rn**3) * (3.0 * np.dot(r, u) * u - r)
    assert np.linalg.norm(a_3b - a_tidal) / np.linalg.norm(a_tidal) < 1e-3


def test_integrator_handles_nan_and_singularity_without_hanging():
    tb = TwoBody(mu=1.0)
    # NaN initial state
    s = propagate(tb, np.array([np.nan, 0, 0, 0, 1, 0]), 0.0, 1.0)
    assert s.status < 0
    # Zero radius initial state
    s0 = propagate(tb, np.array([0.0, 0, 0, 0, 1, 0]), 0.0, 1.0)
    assert s0.status < 0
    # Taylor integrator guards zero radius / NaN
    with pytest.raises(RuntimeError):
        propagate_taylor(tb, np.array([0.0, 0, 0, 0, 1, 0]), 0.0, 1.0)
    with pytest.raises(RuntimeError):
        propagate_taylor(tb, np.array([np.nan, 0, 0, 0, 1, 0]), 0.0, 1.0)


def test_integrator_reports_truncation_flags():
    tb = TwoBody(mu=1.0)
    x0 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    s = propagate(tb, x0, 0.0, 20.0, max_records=3)
    assert s.truncated_records is True and s.truncated is True
    s2 = propagate(tb, x0, 0.0, 20.0, events=[section(1, 0.0, direction=1)], max_events=1)
    assert s2.truncated_events is True and s2.truncated is True


def test_ephem_bounds_and_oob_detection():
    et0 = 8.5e8
    eph = EphemerisNBody(center="EARTH", bodies=("MOON",), et_ref=et0, lstar=6378.1366, span=(0.0, 1.0), slot=5)
    x0 = np.array([1.2, 0, 0, 0, 0.9, 0])
    with pytest.raises(ValueError):
        propagate(eph, x0, 0.0, float(eph.tau(et0 + 5.0 * 86400.0)), strict_bounds=True)
    # Out-of-range Fortran slot returns NaN instead of crashing
    rv = K.md_ephem_eval(99, 1, np.array([0.0]))
    assert np.all(np.isnan(rv))


def test_stumpff_accuracy_and_kepler_ierr_and_flyby_guards():
    # Near-parabolic orbit exercises Stumpff near z = 0 (former cancellation region z ~ 1e-6)
    r0 = np.array([7000.0, 0.0, 0.0])
    v_esc = np.sqrt(2.0 * C.GM["EARTH"] / 7000.0)
    v0 = np.array([0.0, v_esc * 0.999999, 0.0])
    r, v, ierr = kepler(r0, v0, 1200.0, C.GM["EARTH"], return_err=True)
    assert ierr[0] == 0
    # Energy conserved to machine precision
    e0 = 0.5 * np.dot(v0, v0) - C.GM["EARTH"] / np.linalg.norm(r0)
    e1 = 0.5 * np.dot(v[0], v[0]) - C.GM["EARTH"] / np.linalg.norm(r[0])
    assert abs(e1 - e0) / (C.GM["EARTH"] / 7000.0) < 1e-13
    # Invalid zero-radius Kepler sets ierr and warns
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        kepler(np.zeros(3), v0, 100.0, C.GM["EARTH"])
        assert any("did not converge" in str(w.message) for w in rec)
    # Collinear flyby v_inf || v_pla does not produce NaN
    vout, dv, rp = K.md_flyby(1, np.array([0.0, 35.0, 0.0]), np.zeros(3), np.array([0.0, 30.0, 0.0]),
                              C.GM["EARTH"], 7000.0, 0.5, 6600.0)
    assert np.all(np.isfinite(vout))
    # Zero-turn powered flyby does not divide by zero
    _, dv2, rp2 = K.md_flyby(3, np.array([3.0, 0.0, 0.0]), np.array([4.0, 0.0, 0.0]), np.zeros(3),
                             C.GM["EARTH"], 0.0, 0.0, 6600.0)
    assert np.isclose(dv2, 1.0) and np.isfinite(rp2)


def test_models_srp_homotopy_and_body_state_before_table():
    et0 = 8.5e8
    eph = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), et_ref=et0, span=(-1, 2),
                         eps=0.0, eps_bodies=("MOON",), srp_k=1.0e-5, slot=5)
    # body_state works before params()/propagate()
    s = eph.body_state("MOON", 0.0)
    assert s.shape == (1, 6) and np.all(np.isfinite(s))
    # SRP is NOT zeroed when eps_bodies only includes MOON
    p = eph.params()
    nb = int(p[2])
    assert p[4 + nb] != 0.0


def test_spice_clear_resets_active_and_gm_reads_pool():
    spice.load_default()
    spice._active[999999] = "/nonexistent.bsp"
    spice.clear()
    assert 999999 not in spice._active
    assert spice.loaded() == []
    spice.load_default()
    # pck00011 defines Earth RADII = 6378.1366
    assert abs(spice.radius("EARTH") - 6378.1366) < 1e-3


def test_covariance_linear_chained_matches_direct():
    m = CR3BP.system("earth-moon")
    x0 = np.array([0.83, 0.0, 0.0, 0.0, 0.12, 0.0])
    P0 = np.diag([1e-8] * 6)
    ts = np.array([0.2, 0.6, 1.1, 1.5])
    chained = an.covariance_linear(m, x0, P0, 0.0, 1.5, times=ts)
    for t, (xc, Pc) in zip(ts, chained):
        s = propagate(m, x0, 0.0, float(t), stm=True)
        Pd = s.stm @ P0 @ s.stm.T
        assert np.allclose(xc, s.xf, atol=1e-11, rtol=1e-11)
        assert np.allclose(Pc, Pd, atol=1e-14, rtol=1e-8)


def test_ephem_from_trajectory_rotates_eclipj2000_to_j2000():
    import spiceypy as sp
    spice.load_default()
    et0 = 8.5e8
    m = TwoBody(mu=C.GM["SUN"], center="SUN", frame="ECLIPJ2000")
    x0 = np.array([C.AU, 0.0, 0.0, 0.0, 29.78, 0.0])
    seg = Segment(m, et0, et0 + 10 * 86400.0, x0, kind="kepler", frame="ECLIPJ2000")
    seg.propagate(n=50)
    tr = Trajectory.chain([seg])
    eph = cov.Ephem.from_trajectory(tr, center="SUN", n_per_seg=50)
    R = np.asarray(sp.pxform("ECLIPJ2000", "J2000", 0.0))
    got = eph(et0)[0]
    assert np.allclose(got[:3], R @ x0[:3], atol=1e-6)
    assert np.allclose(got[3:], R @ x0[3:], atol=1e-9)


def test_trajectory_to_spk_preserves_burn_discontinuity(tmp_path):
    import spiceypy as sp
    et0 = 8.5e8
    tm = et0 + 10 * 86400.0
    m = TwoBody(mu=C.GM["SUN"], center="SUN", frame="J2000")
    x0 = np.array([C.AU, 0.0, 0.0, 0.0, 29.78, 0.0])
    s1 = Segment(m, et0, tm, x0, kind="kepler", frame="J2000")
    s1.propagate(n=100)
    x1 = s1.xf.copy()
    x1[3] += 2.5  # 2.5 km/s radial impulse
    s2 = Segment(m, tm, tm + 10 * 86400.0, x1, kind="kepler", frame="J2000")
    s2.propagate(n=100)
    tr = Trajectory.chain([s1, s2])
    p = export.trajectory_to_spk(tr, tmp_path / "burn.bsp", body=-991)
    spice.load(str(p))
    vb = np.array(sp.spkezr("-991", tm - 1e-2, "J2000", "NONE", "SUN")[0][3:])
    va = np.array(sp.spkezr("-991", tm + 1e-2, "J2000", "NONE", "SUN")[0][3:])
    assert abs(np.linalg.norm(va - vb) - 2.5) < 1e-3


def test_mission_budget_no_arrival_double_count_and_oem_utc(tmp_path):
    spice.load_default()
    et0 = spice.utc2et("2030-01-01T00:00:00")
    et1 = et0 + 200 * 86400.0
    m = TwoBody(mu=C.GM["SUN"], center="SUN", frame="ECLIPJ2000")
    x0 = np.array([C.AU, 0.0, 0.0, 0.0, 32.0, 0.0])
    tt = np.linspace(et0, et1, 40)
    s = propagate(m, x0, et0, et1, t_eval=tt)
    sol = dict(
        sequence=["EARTH", "MARS"],
        x=[0.0, 200.0],
        dv_total=3.0,
        mission="one way",
        arrival_kind="rendezvous",
        arcs=[dict(et=tt, x=s.x, kind="lambert")],
        nodes=[
            dict(body="EARTH", mjd=float(spice.et_to_mjd2000(et0)), kind="launch", vinf_out=2.0, dv=0.5),
            dict(body="MARS", mjd=float(spice.et_to_mjd2000(et1)), kind="arrival", vinf_in=2.5, dv=2.5),
        ],
        refined=dict(parts=[dict(
            ok=True, perturbers=["EARTH", "MARS"], arc_et=[tt], arc_x=[s.x],
            vinf_dep=2.1, dv_arr=2.4, launch_excess=0.4, arrival="rendezvous", note="",
        )]),
    )
    tr = mission.build_trajectory(sol, lambda k, et: spice.state(k, et), fidelity="ephemeris")
    # Model is EphemerisNBody, not TwoBody
    assert isinstance(tr.segments[0].model, EphemerisNBody)
    # Onboard total should be 0.4 + 2.4 = 2.8 (NOT 0.5 + 2.5 + 2.4 = 5.4!)
    assert tr.meta["budget"]["onboard_total"] == pytest.approx(2.8, abs=1e-9)
    # OEM roundtrip in UTC & version 3.0
    p = mission.write_oem(tr, tmp_path / "u.oem", version="3.0", time_system="UTC")
    txt = p.read_text(encoding="utf-8")
    assert "CCSDS_OEM_VERS = 3.0" in txt and "TIME_SYSTEM = UTC" in txt and "INTERPOLATION = HERMITE" in txt
    back = mission.read_oem(p)
    assert len(back) == 1 and abs(back[0]["et"][0] - et0) < 1e-3


def test_kepler_near_parabolic_steps_from_periapsis_converge():
    # e = 0.991 ellipse of the ballistic-lunar-transfer preset (200 km perigee, 1.45e6 km apogee): the kernel's
    # unsafeguarded Newton iteration used to fail on some steps from perigee (fixed in md_kepler.f90, 19 Dec 2026)
    mu = C.GM["EARTH"]
    rp, ra = 6578.1366, 1.45e6
    a = 0.5 * (rp + ra)
    r0, v0 = np.array([rp, 0.0, 0.0]), np.array([0.0, np.sqrt(mu * (2.0 / rp - 1.0 / a)), 0.0])
    per = 2.0 * np.pi * np.sqrt(a**3 / mu)
    dt = np.linspace(0.0, 1.5 * per, 4001)[1:]
    _, _, raw = K.md_kepler_batch(np.asfortranarray(np.tile(r0, (dt.size, 1)).T),
                                  np.asfortranarray(np.tile(v0, (dt.size, 1)).T), dt.copy(), mu)
    assert np.count_nonzero(raw) == 0                      # safeguarded Newton in the kernel: no failed step
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r, v = kepler(r0, v0, dt, mu)
    # against Kepler's equation solved by bisection
    e, n = 1.0 - rp / a, 2.0 * np.pi / per
    M = np.mod(n * dt, 2.0 * np.pi)
    lo, hi = np.zeros_like(M), np.full_like(M, 2.0 * np.pi)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        below = mid - e * np.sin(mid) < M
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    E = 0.5 * (lo + hi)
    ref = np.c_[a * (np.cos(E) - e), a * np.sqrt(1.0 - e * e) * np.sin(E)]
    err = np.linalg.norm(r[:, :2] - ref, axis=1) / np.linalg.norm(ref, axis=1)
    assert err.max() < 1e-9 and np.all(r[:, 2] == 0.0)
    # near-parabolic hyperbola from periapsis (e = 1.001): energy and angular momentum kept on every step
    vh = np.array([0.0, np.sqrt(mu * 2.001 / rp), 0.0])
    r, v, ierr = kepler(r0, vh, np.linspace(0.0, 100.0 * 86400.0, 2001)[1:], mu, return_err=True)
    assert not ierr.any()
    en = 0.5 * np.einsum("ij,ij->i", v, v) - mu / np.linalg.norm(r, axis=1)
    assert np.allclose(en, 0.5 * vh @ vh - mu / rp, rtol=1e-8)
    assert np.allclose(np.cross(r, v)[:, 2], rp * vh[1], rtol=1e-9)
