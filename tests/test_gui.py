"""Desktop app: services (Qt-free), the worker process, and the window's
display code driven headless (offscreen Qt; the OpenGL views are created
but not rendered)."""
from pathlib import Path

import numpy as np
import pytest

from halo import workflows as S

EVM = ["EARTH", "VENUS", "MARS"]


def _spec(seq, **kw):
    b = S.BodySet()
    kw.setdefault("gens", 300)
    kw.setdefault("restarts", 1)
    return b, S.MGASpec(seq[0], seq[1:-1], seq[-1], (S.date_to_mjd2000("2030-01-01"), S.date_to_mjd2000("2032-12-31")),
                        S.suggest_tof(b, seq), **kw)


def test_suggest_tof_and_dates():
    b = S.BodySet()
    tof = S.suggest_tof(b, ["EARTH", "MARS", "MARS"])
    assert 60 <= tof[0][0] < 259 < tof[0][1]          # Hohmann Earth-Mars ~ 259 d inside the bounds
    assert tof[1][0] > 400                             # resonant Mars-Mars leg: about one Mars period or more
    assert S.mjd2000_to_date(S.date_to_mjd2000("2031-07-04")) == "2031-07-04"


def test_mga_unpowered_flyby_geometry():
    """MGA-1DSM: flybys are unpowered, above the minimum altitude, and the
    periapsis of the drawn hyperbola matches rp; one polyline per leg."""
    b, spec = _spec(EVM)
    r = S.design_mga(spec, b, progress=lambda *_: None, top=2)
    sol = r["solutions"][0]
    assert len(sol["legs"]) == 2
    fb = [n for n in sol["nodes"] if n["kind"] == "flyby"]
    assert len(fb) == 1 and fb[0]["body"] == "VENUS"
    n = fb[0]
    assert n["dv"] < 1e-6 and n["safe"] and n["altitude"] > 0
    assert abs(n["vinf_in"] - n["vinf_out"]) < 1e-6
    a, c = S.flyby_hyperbola(n)
    assert np.hypot(*a[-1]) == pytest.approx(n["rp"], rel=1e-9)
    assert np.hypot(*c[0]) == pytest.approx(n["rp"], rel=1e-9)
    # legs connect: end of leg 1 is Venus at the flyby epoch
    rv = b.state("VENUS", S.spice.mjd2000_to_et(n["mjd"]))[0, :3]
    assert np.linalg.norm(sol["legs"][0][-1] - rv) < 1e3


def test_powered_flyby_model_uses_periapsis_radius():
    """The powered model reports rp from the turn angle (not zero) and the
    periapsis Delta-v; the budget sums DSMs and node Delta-v."""
    b, spec = _spec(EVM, encoding="mga")
    sol = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
    n = [n for n in sol["nodes"] if n["kind"] == "flyby"][0]
    assert n["rp"] > n["radius"] * 1.0001
    assert sol["dsm"] == []
    # launch v_inf above the limit is paid by the spacecraft (node 0)
    assert sol["dv_total"] == pytest.approx(sum(nd["dv"] for nd in sol["nodes"]), rel=1e-6, abs=1e-6)
    assert sol["nodes"][0]["dv"] == pytest.approx(max(0.0, sol["launch_vinf"] - spec.vinf_max), abs=1e-6)


def test_worker_process_roundtrip():
    import time
    from halo.gui.worker import JobServer
    js = JobServer()
    try:
        jid = js.submit("family", system="earth-moon", point="L2", kind="lyapunov", n=10)
        got, t0 = None, time.time()
        while got is None and time.time() - t0 < 120:
            for kind, j, p in js.poll():
                if j == jid and kind in ("done", "error"):
                    got = (kind, p)
            time.sleep(0.05)
        assert got and got[0] == "done" and len(got[1]) == 10
        assert not js.busy
        js.submit("family", system="earth-moon", point="L2", kind="lyapunov", n=400)
        js.cancel()                                            # kills the worker, a new one starts
        assert not js.busy and js.proc.is_alive()
    finally:
        js.close()





def test_session_load_rejects_unknown_schema_headless(window, tmp_path):
    from halo.gui import session
    bad = tmp_path / "x.json"
    bad.write_text('{"pages": {}}')
    info = session.load(window, bad)
    assert any("not a mission-design session" in w for w in info["warnings"])


def test_export_oem_is_equatorial(tmp_path):
    """The OEM is written in EME2000: the first state is the Earth's
    heliocentric J2000 position at launch (the transfer is computed in
    ECLIPJ2000)."""
    b, spec = _spec(EVM, gens=150)
    sol = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
    p = S.export_mga(spec, b, sol["x"], tmp_path / "evm", fmt="oem", progress=lambda *_: None)
    text = open(p).read()
    assert "REF_FRAME = EME2000" in text
    first = [ln for ln in text.splitlines() if ln[:2] == "20"][0].split()
    r = np.array([float(v) for v in first[1:4]])
    et = S.spice.mjd2000_to_et(sol["launch_mjd"])
    earth = np.atleast_2d(S.spice.state("EARTH", et, "SUN", "J2000"))[0, :3]
    assert np.linalg.norm(r - earth) < 1e3


def test_flyby_path_and_animation_frames():
    """3D flyby: periapsis at rp, asymptotic velocities equal to the
    solution's v_inf vectors, energy constant on each branch. Transfer
    frames start at the Earth and end at the target."""
    from halo import departure as D
    b, spec = _spec(EVM, gens=200)
    sol = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
    n = [q for q in sol["nodes"] if q["kind"] == "flyby"][0]
    f = S.flyby_path(n)
    i0 = int(np.argmin(np.abs(f["t"])))
    assert f["t"][i0] == 0.0 and np.linalg.norm(f["r"][i0]) == pytest.approx(n["rp"], rel=1e-12)
    assert np.linalg.norm(-D.vinf_of(f["r"][0], -f["v"][0], n["mu"]) - n["v_in_rel"]) < 1e-9
    assert np.linalg.norm(D.vinf_of(f["r"][-1], f["v"][-1], n["mu"]) - n["v_out_rel"]) < 1e-9
    E = 0.5 * np.sum(f["v"] ** 2, axis=1) - n["mu"] / np.linalg.norm(f["r"], axis=1)
    assert np.ptp(E[f["t"] < 0]) < 1e-9 * n["vinf_in"] ** 2 + 1e-12
    a = S.transfer_animation(sol, b)
    et = S.spice.mjd2000_to_et(a["t"][[0, -1]])
    assert np.linalg.norm(a["sc"][0] - b.state("EARTH", et[0])[0, :3]) < 1e3
    assert np.linalg.norm(a["sc"][-1] - b.state("MARS", et[1])[0, :3]) < 1e3


def test_lunar_flyby_departure_and_return():
    """Departure: the path starts in LEO and its escape asymptote is the
    launch v_inf vector. Return (time-reversed problem): the path ends in LEO
    and its incoming asymptote is the arrival v_inf vector; time increases."""
    from halo import constants as C
    from halo import departure as D
    b = S.BodySet()
    tg = S.catalog_target(S.find_in_catalog("2000 SG344"))
    b.add(tg)
    w = tg_w = S.find_in_catalog("2000 SG344")["rendezvous_windows"][0]
    del tg_w
    r = S.design_sample_return(tg.key, b, (w["dep_mjd"] - 60, w["dep_mjd"] + 60), (0.6 * w["tof"], 1.5 * w["tof"]),
                               gens=300, restarts=2, top=1, progress=lambda *_: None)
    sol = r["solutions"][0]
    mu = C.GM["EARTH"]
    for mode in ("departure", "return"):
        L = S.lunar_flyby(sol, mode, progress=lambda *_: None)
        assert L["ok"] and L["node"]["altitude"] >= 100.0 - 1e-6 and L["verification"]["ok"]
        assert np.all(np.diff(L["path_t"]) > 0)
        p, v = L["path"], L["path_v"]
        if mode == "departure":
            assert np.linalg.norm(p[0]) == pytest.approx(L["r_leo"], rel=1e-6)
            assert np.linalg.norm(D.vinf_of(p[-1], v[-1], mu) - sol["nodes"][0]["vinf_vec_out"]) < 1e-6
        else:
            assert np.linalg.norm(p[-1]) == pytest.approx(L["r_leo"], rel=1e-6)
            assert np.linalg.norm(-D.vinf_of(p[0], -v[0], mu) - sol["nodes"][-1]["vinf_vec_in"]) < 1e-6
        assert L["direct_dv"] == pytest.approx(np.sqrt(np.linalg.norm(
            sol["nodes"][0 if mode == "departure" else -1]["vinf_vec_out" if mode == "departure" else "vinf_vec_in"]) ** 2
            + 2 * mu / L["r_leo"]) - np.sqrt(mu / L["r_leo"]), rel=1e-9)


def test_sample_return_mission():
    b = S.BodySet()
    tg = S.catalog_target(S.find_in_catalog("2000 SG344"))
    b.add(tg)
    w = S.find_in_catalog("2000 SG344")["rendezvous_windows"][0]
    r = S.design_sample_return(tg.key, b, (w["dep_mjd"] - 60, w["dep_mjd"] + 60), (0.6 * w["tof"], 1.5 * w["tof"]),
                               stay=(60.0, 400.0), vinf_entry_max=4.0, gens=300, restarts=2, top=1,
                               progress=lambda *_: None)
    m = r["solutions"][0]
    kinds = [n["kind"] for n in m["nodes"]]
    assert kinds == ["launch", "rendezvous", "target departure", "earth return"]
    assert 60.0 - 1e-6 <= m["stay_days"] <= 400.0 + 1e-6
    assert m["entry_vinf"] <= 4.0 + 1e-3
    assert m["dv_total"] == pytest.approx(m["outbound"]["dv_total"] + m["inbound"]["dv_total"])
    assert m["leg_t"][0][-1] == pytest.approx(m["nodes"][1]["mjd"]) and m["leg_t"][1][0] == pytest.approx(m["nodes"][2]["mjd"])


def test_neo_catalog_offline(monkeypatch):
    """The bundled catalogue resolves targets without the network, on its
    bundled Horizons kernels, which cover every stored launch window."""
    from halo import jpl

    def no_network(*a, **k):
        raise RuntimeError("network disabled in this test")
    monkeypatch.setattr(jpl, "get", no_network)
    cat = S.neo_catalog()
    names = {e["name"] for e in cat}
    assert {"Apophis", "Bennu", "Ryugu", "Didymos", "Itokawa", "Eros", "Kamo'oalewa", "1998 KY26",
            "2008 EV5"} <= names
    for e in cat:
        tg = S.resolve_target(e["name"])
        assert tg.small is not None and tg.small.elements["a"] == pytest.approx(e["elements"]["a"])
        assert e["rendezvous_windows"]
    ap = S.find_in_catalog("apophis")
    assert any(abs(c["dist_km"] - 38000) < 1000 and c["date"].startswith("2029-04-13") for c in ap["close_approaches"])
    # the bundled Horizons ephemeris holds across the 2029 encounter and covers every stored window
    cov = [S.spice.et_to_mjd2000(t) for t in ap["ephemeris"]["coverage"]]
    assert ap["valid_until"] is None
    for e in cat:
        c_ = [S.spice.et_to_mjd2000(t) for t in e["ephemeris"]["coverage"]]
        assert all(c_[0] <= w["dep_mjd"] and w["dep_mjd"] + w["tof"] <= c_[1]
                   for w in e["rendezvous_windows"] + e["flyby_windows"])
    del cov


def test_launch_window_scan_and_tradeoff():
    """Scan: one solution per launch-date bin, launched inside its bin.
    Trade-off: non-dominated (TOF up, Delta-v down), TOF within the bounds."""
    b, spec = _spec(EVM, gens=200)
    spec.launch = (S.date_to_mjd2000("2030-01-01"), S.date_to_mjd2000("2030-12-31"))
    W = S.launch_window_scan(spec, b, bin_days=60.0, progress=lambda *_: None)
    assert len(W["solutions"]) == len(W["edges"]) - 1 >= 3
    for sol, lo, hi in zip(W["solutions"], W["edges"][:-1], W["edges"][1:]):
        assert lo - 1e-6 <= sol["launch_mjd"] <= hi + 1e-6
    P = S.dv_tof_tradeoff(spec, b, n=5, progress=lambda *_: None)
    tof = [q["tof_days"] for q in P["solutions"]]
    dv = [q["dv_total"] for q in P["solutions"]]
    assert np.all(np.diff(tof) > 0) and np.all(np.diff(dv) < 0)
    assert sum(t[0] for t in spec.tof) - 1e-6 <= tof[0] and tof[-1] <= sum(t[1] for t in spec.tof) + 1e-6


def test_cost_is_delta_v_plus_priced_launch_energy():
    b, spec = _spec(EVM, gens=100)
    prob = S.mga_problem(spec, b)
    lb, ub = prob.bounds()
    X = lb + np.random.default_rng(1).random((40, len(lb))) * (ub - lb)
    c3 = np.array([prob.decode(x)["vinf_out"][0] ** 2 for x in X])
    f = prob.fitness(X)
    ok = f < 1e6
    assert ok.sum() > 5
    np.testing.assert_allclose((S.mga_cost(prob, spec)(X) - f)[ok], spec.c3_price * c3[ok], rtol=1e-6)


def test_launch_energy_has_a_price():
    """With free launch energy the optimiser uses what helps; at a high price it asks the rocket for less."""
    b = S.BodySet()
    spec = S.MGASpec("EARTH", [], "MARS", (S.date_to_mjd2000("2028-09-01"), S.date_to_mjd2000("2029-03-01")), [(150, 400)],
                     gens=300, restarts=1)
    got = {}
    for price in (0.0, 0.06, 0.3):
        spec.c3_price = price
        sol = got[price] = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
        assert sol["dv_total"] == pytest.approx(sum(d["dv"] for d in sol["dsm"]) + sum(n["dv"] for n in sol["nodes"][1:]), rel=1e-6)
    assert got[0.0]["dv_total"] <= got[0.06]["dv_total"] + 1e-3 <= got[0.3]["dv_total"] + 2e-3
    assert got[0.0]["c3"] >= got[0.06]["c3"] - 1e-2 >= got[0.3]["c3"] - 2e-2


def test_refine_transfer_in_de440():
    """Multiple shooting in the DE440 point-mass model: a small-body
    rendezvous (target through a generated SPK) stays within 0.05 km/s of the
    patched conics; a planet rendezvous is refined as a circular capture and
    keeps its flyby above the minimum altitude."""
    b = S.BodySet()
    e = S.find_in_catalog("Bennu")
    tg = S.catalog_target(e)
    b.add(tg)
    w = e["rendezvous_windows"][0]
    spec = S.MGASpec("EARTH", [], tg.key, (w["dep_mjd"] - 60, w["dep_mjd"] + 60), [(0.6 * w["tof"], 1.5 * w["tof"])],
                     gens=300, restarts=2)
    sol = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
    p = S.refine_transfer(spec, b, sol["x"], progress=lambda *_: None)["parts"][0]
    assert p["ok"] and p["residuals"][-1] < 1e-9
    assert abs(p["total"] - p["patched_conic"]["total"]) < 0.05
    assert abs(p["vinf_arr"] - sol["arrival_vinf"]) < 0.05
    b2, spec2 = _spec(EVM, gens=300, restarts=2)
    sol2 = S.design_mga(spec2, b2, progress=lambda *_: None, top=1)["solutions"][0]
    p2 = S.refine_transfer(spec2, b2, sol2["x"], progress=lambda *_: None)["parts"][0]
    assert p2["ok"] and p2["arrival"] == "orbit" and "capture" in p2["note"]
    assert p2["flyby_altitudes"]["VENUS"] >= S.Body.planet("VENUS").safe_radius - S.Body.planet("VENUS").radius - 1.0
    assert abs(p2["total"] - p2["patched_conic"]["total"]) < 0.3


def test_ephemeris_orbit_transition():
    fam = S.family("earth-moon", "L1", "halo-N", n=30, progress=lambda *_: None)
    r = S.ephemeris_orbit(fam[10], "earth-moon", revs=4, progress=lambda *_: None)
    assert r["ok"] and r["residuals"][-1] < 1e-9 and r["max_dev_km"] < 2e4
    with pytest.raises((ValueError, KeyError)):
        S.ephemeris_orbit(fam[10], "sun-pluto", revs=2, progress=lambda *_: None)                       # not one of the 14 systems


def test_optimisation_and_refinement_headless(window):
    w = window
    tp, cr = w.page["TransferPage"], w.page["CR3BPPage"]
    tp.configure("Mars", flybys=["Venus"], launch=(S.date_to_mjd2000("2030-01-01"), S.date_to_mjd2000("2030-12-31")),
                 arrival="Rendezvous")
    tp.SEARCH = (dict(gens=200, restarts=1, hops=6),) * 2
    tp.objective.setCurrentIndex(1)
    tp.bin.setValue(60.0)
    tp.suggest()
    tp.design()
    assert tp.result["mode"] == "window" and tp.results.rowCount() == len(tp.result["edges"]) - 1
    tp.refine()
    sol = tp.selected()
    assert sol["refined"]["parts"][0]["ok"]
    assert "Ephemeris model" in tp.eph_text.toPlainText() or "DE440" in tp.eph_text.toPlainText()
    assert tp.anim_view.findText("Heliocentric, ephemeris model (multiple shooting)") >= 0
    cr.n.setValue(20)
    cr.compute_family()
    cr.to_ephemeris()
    assert "Converged" in cr.eph_info.text()


def _sg344_sample_return(gens=300):
    b = S.BodySet()
    e = S.find_in_catalog("2000 SG344")
    tg = S.catalog_target(e)
    b.add(tg)
    w = e["rendezvous_windows"][0]
    r = S.design_sample_return(tg.key, b, (w["dep_mjd"] - 60, w["dep_mjd"] + 60), (0.6 * w["tof"], 1.5 * w["tof"]),
                               gens=gens, restarts=2, top=1, progress=lambda *_: None)
    return b, r["spec"], r["solutions"][0]


def test_round_trip_export_covers_the_whole_mission(tmp_path):
    """2000 SG344 sample return (review case: the OEM used to stop at the
    rendezvous): the exported OEM and SPK run from launch to Earth arrival,
    with the stay sampled from the target ephemeris; samples, both sides of a
    manoeuvre and the key epochs read back."""
    import spiceypy as sp
    from halo import mission as M
    b, spec, sol = _sg344_sample_return()
    tr = M.build_trajectory(sol, lambda k, et: b.state(k, et))
    et = [S.spice.mjd2000_to_et(n["mjd"]) for n in sol["nodes"]]       # launch, rendezvous, departure, Earth
    segs = sorted(tr.segments, key=lambda s: s.t0)
    assert abs(segs[0].t0 - et[0]) < 1.0 and abs(segs[-1].tf - et[3]) < 1.0
    stay = [s for s in segs if s.provenance["label"].startswith("stay")]
    assert len(stay) == 1 and abs(stay[0].t0 - et[1]) < 1.0 and abs(stay[0].tf - et[2]) < 1.0
    tgt = b.state(sol["sequence"][1], stay[0].samples[:, 0])
    assert np.abs(stay[0].samples[:, 1:7] - tgt).max() < 1e-6
    assert tr.meta["gaps"] == []
    assert tr.meta["budget"]["onboard_total"] == pytest.approx(sol["dv_total"], abs=1e-6)
    # OEM read-back (EME2000)
    R = np.asarray(sp.pxform("ECLIPJ2000", "J2000", 0.0))
    o = M.read_oem(M.write_oem(tr, tmp_path / "sr.oem"))
    assert len(o) == len(segs)
    for s_, q in zip(segs, o):
        X = s_.samples[:, 1:7]
        assert np.abs(q["et"] - s_.samples[:, 0]).max() < 1e-3
        assert np.abs(q["x"][:, :3] - X[:, :3] @ R.T).max() < 1e-3                       # km
        assert np.abs(q["x"][:, 3:] - X[:, 3:] @ R.T).max() < 1e-9                       # km/s
    assert abs(o[0]["et"][0] - et[0]) < 1.0 and abs(o[-1]["et"][-1] - et[3]) < 1.0
    # SPK read-back: interior samples and both sides of the rendezvous burn
    spk = M.write_spk(tr, tmp_path / "sr.bsp")
    S.spice.load(str(spk))
    for s_ in segs:
        k = len(s_.samples) // 2
        x = sp.spkezr(str(M.BODY_ID), float(s_.samples[k, 0]), "ECLIPJ2000", "NONE", "SUN")[0]
        assert np.abs(np.array(x[:3]) - s_.samples[k, 1:4]).max() < 1e-3
    before = sp.spkezr(str(M.BODY_ID), float(et[1]) - 1e-3, "ECLIPJ2000", "NONE", "SUN")[0]
    after = sp.spkezr(str(M.BODY_ID), float(et[1]) + 1e-3, "ECLIPJ2000", "NONE", "SUN")[0]
    burn = np.linalg.norm(np.array(after[3:]) - np.array(before[3:]))
    assert burn == pytest.approx(sol["nodes"][1]["vinf_in"], abs=1e-6)
    final = sp.spkezr(str(M.BODY_ID), float(et[3]) - 1.0, "ECLIPJ2000", "NONE", "SUN")[0]
    assert np.linalg.norm(np.array(final[:3]) - b.state("EARTH", float(et[3]) - 1.0)[0, :3]) < 1e3


def test_one_way_export_and_mission_file(tmp_path):
    """One-way transfer: OEM/SPK coverage equals the trajectory; a saved
    mission reopens with the same candidate, fidelity and budget."""
    from halo import mission as M
    b, spec = _spec(EVM, gens=200)
    sol = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
    sol["refined"] = S.refine_transfer(spec, b, sol["x"], progress=lambda *_: None)
    trs = {f: M.build_trajectory(sol, lambda k, et: b.state(k, et), fidelity=f) for f in ("patched", "ephemeris")}
    p = trs["patched"]
    o = M.read_oem(M.write_oem(p, tmp_path / "evm.oem"))
    assert abs(o[0]["et"][0] - min(s.t0 for s in p.segments)) < 1e-3
    assert abs(o[-1]["et"][-1] - max(s.tf for s in p.segments)) < 1e-3
    e = trs["ephemeris"]
    assert any("Earth escape not modelled" in g["reason"] for g in e.meta["gaps"])      # refined arcs start on the asymptote
    path = M.save_mission(tmp_path / "evm.h5", trs, dict(candidate=p.meta["candidate"], fidelity="ephemeris",
                                                         sequence=EVM))
    meta, back = M.load_mission(path)
    assert meta["fidelity"] == "ephemeris" and set(back) == {"patched", "ephemeris"}
    assert back["ephemeris"].meta["budget"]["onboard_total"] == pytest.approx(e.meta["budget"]["onboard_total"])
    assert back["ephemeris"].meta["candidate"] == M.candidate_id(sol)
    s0, s1 = sorted(e.segments, key=lambda s: s.t0)[0], sorted(back["ephemeris"].segments, key=lambda s: s.t0)[0]
    assert np.array_equal(s0.samples, s1.samples)








def test_orbit_page_branch_labels(window):
    w = window
    cr = w.page["CR3BPPage"]
    cr.n.setValue(30)
    cr.compute_family()
    cr.Cj.setValue(3.15)
    cr.at_jacobi()
    lab = S.branch_labels(cr.orbit())
    assert {lab[(False, 1)], lab[(False, -1)]} == {"departs to the Moon side", "departs to the Earth side"}
    assert cr.b_out.text().startswith("Branch −1") and lab[(False, -1)].split(" the ")[-1] in cr.b_out.text()


def test_family_browser_bifurcation_to_halo_headless(window):
    """Package 8, second delivery: the Earth-Moon L1 Lyapunov family shows its
    refined tangent bifurcation near C = 3.17435; continuing onto the
    northern halo branch and selecting a member gives the catalogue orbit
    (corrected at the catalogue's C) and its stability; closure and
    multipliers are shown for the selected member."""
    w = window
    cr = w.page["CR3BPPage"]
    cr.n.setValue(40)
    cr.compute_family()
    tang = [b for b in cr.fam.bifurcations if "tangent" in b[1] and b[3] is not None]
    assert tang and abs(tang[0][3].jacobi - 3.17434351933012) < 2e-5
    assert cr.halo_n.isEnabled() and cr.halo_s.isEnabled()
    cr.member.setValue(5)
    rows = dict(cr.result_rows())
    assert "TU" in rows["Period"] and " d " in rows["Period"] and "km" in rows["Amplitude x"]
    assert "One-period closure" in cr.stab_info.text() and "Stability indices" in cr.stab_info.text()
    cr.pin_orbit()
    assert cr.pinned is cr.orbit()
    cr.continue_halo("N")
    assert "halo" in cr.fam.name.lower() and cr.kind.currentData() == "halo-N"
    import json
    from pathlib import Path
    cat = json.loads((Path(S.__file__).resolve().parent / "data" / "jpl_periodic_subset.json").read_text(encoding="utf-8"))
    C_cat = float(cat["halo-1-N"]["data"][len(cat["halo-1-N"]["data"]) // 2][6])
    if cr.Cj.minimum() <= C_cat <= cr.Cj.maximum():
        cr.Cj.setValue(C_cat)
        cr.at_jacobi()
    c = S.catalogue_comparison(cr.orbit())
    assert c is not None and c["key"] == "halo-1-N" and c["dx0"] < 1e-8 and c["dT"] < 1e-8
    assert abs(c["stability"] - c["stability_catalogue"]) / c["stability_catalogue"] < 1e-6
    assert "Catalogue (halo-1-N)" in cr.stab_info.text()
    cr.kind.setCurrentText("dro")                            # a family about the Moon
    assert cr.point.currentText() == "Moon" and cr.kind.currentData() == "dro"


def test_lunar_flyby_timeline_order():
    """Departure: perigee burn, then the lunar flyby, then the heliocentric
    leg (flyby not after the patched-conic departure epoch). Return: the
    heliocentric leg ends, then the flyby, then the capture burn. The former
    search allowed the departure flyby up to 6 days after the heliocentric
    departure epoch."""
    b, spec, sol = _sg344_sample_return()
    for mode in ("departure", "return"):
        L = S.lunar_flyby(sol, mode, progress=lambda *_: None)
        assert L["ok"]
        tl = L["timeline"]
        et_node = S.spice.mjd2000_to_et(sol["nodes"][0 if mode == "departure" else -1]["mjd"])
        if mode == "departure":
            assert tl["perigee_epoch"] < tl["flyby_epoch"] <= et_node + 1.0
        else:
            assert et_node - 1.0 <= tl["flyby_epoch"] < tl["perigee_epoch"]
        assert tl["ordered"] and tl["geocentric_days"] > 1.0
        assert np.all(np.diff(S.spice.mjd2000_to_et(L["path_t"])) > 0)


def test_cyclers_page_in_several_systems(window):
    """Limits follow the system; a search lists orbits, hands the selected one
    to the animation, and its family sweeps and can be picked from."""
    w = window
    cy = w.page["CyclersPage"]
    assert cy.system.count() == 14
    seen = set()
    for system, kind in (("jupiter-europa", "resonant"), ("saturn-titan", "k1k2"), ("earth-moon", "resonant")):
        cy.system.setCurrentIndex(cy.system.findData(system))
        cy.kind.setCurrentIndex(cy.kind.findData(kind))
        cy.nC.setValue(2)
        seen.add(cy.a2max.value())
        cy.compute()
        assert cy.hits and cy.table.rowCount() == len(cy.hits)
        assert tuple(p.lower() for p in cy.hits[0]["model"].primaries) == tuple(system.split("-"))
        pl = cy.player
        assert pl.m is cy.hits[0]["model"] and pl.orbit is not None and pl.mode.currentIndex() == 0
        pl._build()
        for i in (0, pl._n // 2, pl._n - 1):
            pl.set_frame(i)
        pl._cycle = 3                                        # later periods: the inertial view keeps turning
        pl.set_frame(5)
        assert "altitude" in pl.overlay.text()
    assert len(seen) > 1                                     # the default limit follows the system
    cy.fam_n.setValue(10)
    cy.continue_family()
    assert len(cy.fam["members"]) > 10 and cy.player.mode.currentIndex() == 1
    cy.player._build()
    cy.player.set_frame(3)
    assert "member 4 of" in cy.player.overlay.text()
    cy.fly_member(2)
    assert cy.player.mode.currentIndex() == 0 and cy.hit["C"] == cy.fam["members"][2]["C"]
    cy.system.setCurrentIndex(cy.system.findData("sun-earth"))
    assert cy.hits == [] and cy.player.orbit is None         # nothing of the old system stays on screen
    assert not cy.kind.model().item(2).isEnabled()           # the JPL catalogue type is Earth-Moon only


def test_libration_page_animations(window):
    w = window
    cr = w.page["CR3BPPage"]
    cr.system.setCurrentText("jupiter-europa")
    cr.n.setValue(20)
    cr.compute_family()
    pl = cr.player
    assert len(pl.family) == 20 and pl.orbit is not None
    for k in (0, 1):
        pl.mode.setCurrentIndex(k)
        pl._build()
        pl.set_frame(4)
    cr.narc.setValue(10)
    cr.compute_manifolds()
    assert pl.flow is not None and pl.mode.currentIndex() == 2
    pl._build()
    pl.set_frame(50)
    assert "along the manifolds" in pl.overlay.text()


























def test_cycler_pins_compare_orbits(window):
    w = window
    cy = w.page["CyclersPage"]
    cy.system.setCurrentIndex(cy.system.findData("jupiter-europa"))
    cy.kind.setCurrentIndex(cy.kind.findData("resonant"))
    cy.nC.setValue(2)
    cy.compute()
    assert len(cy.hits) >= 2
    cy.table.selectRow(0)
    cy.pin()
    cy.table.selectRow(1)
    txt = cy.inspect.toHtml()
    assert "Pinned for comparison" in txt and "Period ratio" in txt
    cy.clear_pins()
    assert "Pinned for comparison" not in cy.inspect.toHtml()


def test_session_keeps_manifold_tubes(window, tmp_path, monkeypatch):
    """Converted callbacks (manifolds, ephemeris orbit, low thrust, manifold
    departure) are page methods, so their results come back with a session."""
    from halo.gui import session
    w = window
    cr = w.page["CR3BPPage"]
    cr.n.setValue(30)
    cr.compute_family()
    cr.narc.setValue(10)
    cr.tmax.setValue(1.0)
    cr.compute_manifolds()
    assert cr.tubes
    assert cr._jobs["manifold_tubes"]["key"]
    path = session.save(w, tmp_path / "m.halo.json")
    w.new_session()
    cr.tubes = []
    monkeypatch.setattr(S, "manifold_tubes", lambda **_: (_ for _ in ()).throw(AssertionError("recomputed")))
    session.load(w, path)
    assert cr.tubes

















def test_orbit_basics_markdown_summary(window):
    ob = window.page["OrbitBasicsPage"]
    ob.preset.setCurrentText("GEO")
    ob.update_views()
    md = ob.copy_summary()
    assert md.startswith("| Quantity | Value |") and "| Period [min] | 1,436.0" in md and ob.raan.toolTip()





def test_session_keeps_a_refined_transfer(window, tmp_path, monkeypatch):
    """The design result is saved with what was added to it (here a mark
    standing for a DE440 refinement) and the spec, so refinement can resume."""
    from halo.gui import session
    w = window
    tp = w.page["TransferPage"]
    tp.configure("Mars", arrival="Rendezvous")
    tp.SEARCH = (dict(gens=150, restarts=1, hops=6),) * 2
    tp.suggest()
    tp.design()
    tp.result["solutions"][0]["refined_mark"] = 42
    path = session.save(w, tmp_path / "t.halo.json")
    w.new_session()
    tp.result, tp.spec = None, None
    monkeypatch.setattr(S, "design_mga", lambda **_: (_ for _ in ()).throw(AssertionError("recomputed")))
    session.load(w, path)
    assert tp.result["solutions"][0]["refined_mark"] == 42 and tp.spec is not None
    assert tp.results.rowCount() >= 1


def test_orbit_basics_from_tle(window):
    from tests_tle import ISS
    ob = window.page["OrbitBasicsPage"]
    ok, msg = ob.load_tle(ISS)
    assert ok and "TLE ISS" in msg
    el = ob.elements()
    assert np.degrees(el.i) == pytest.approx(51.6416, abs=1e-4) and ob.date.date().toString("yyyy-MM-dd") == "2008-09-20"
    assert not ob.load_tle("1 garbage")[0]


def test_open_file_by_extension(window, tmp_path):
    from halo.gui import session
    w = window
    w.page["OrbitBasicsPage"].inc.setValue(33.0)
    p = session.save(w, tmp_path / "x.halo.json")
    w.new_session()
    w.open_file(str(p))
    assert w.page["OrbitBasicsPage"].inc.value() == pytest.approx(33.0)
    w.open_file(str(tmp_path / "nothing.txt"))                     # logged, no exception



































def test_manoeuvres_earth_to_moon(window):
    ob = window.page["OrbitBasicsPage"]
    ob.clear_pins()
    ob.preset.setCurrentText("ISS-like LEO (420 km, 51.64°)")
    ob.update_views()
    ob.pin()
    ob.preset.setCurrentText("Low lunar orbit (100 km, polar)")
    ob.update_views()
    txt = ob.man_text.toPlainText()
    assert "Trans-lunar injection" in txt and "Lunar orbit insertion" in txt


def test_transfer_page_says_how_many_searches_agree(window):
    tp = window.page["TransferPage"]
    tp.show_agreement(dict(agree=4, of=4))
    assert "4 of 4 searches" in tp.solutions_label.text() and "Search longer" in tp.solutions_label.text() and "does not prove" in tp.solutions_label.toolTip()
    tp.show_agreement(None)
    assert tp.solutions_label.text() == tp.SOLUTIONS
    tp.SEARCH = (dict(gens=60, restarts=2, hops=3), dict(gens=60, restarts=3, hops=6))
    tp.configure("Mars", arrival="Rendezvous")
    tp.suggest()
    tp.design()
    assert "of 2 searches" in tp.solutions_label.text() and tp.spec.hops == 3
    tp.solutions_label.linkActivated.emit("longer")
    assert "of 3 searches" in tp.solutions_label.text() and "Search longer" not in tp.solutions_label.text() and tp.spec.hops == 6
    tp.design()
    assert tp.spec.hops == 3                                  # only that once


def test_transfer_details_show_the_launch_asymptote(window):
    tp = window.page["TransferPage"]
    tp.configure("Mars", arrival="Rendezvous")
    tp.SEARCH = (dict(gens=150, restarts=1, hops=6),) * 2
    tp.suggest()
    tp.design()
    html_ = tp.details_html(tp.selected())
    assert "DLA" in html_ and "RLA" in html_ and "Cape Canaveral" in html_


def test_job_queue_runs_jobs_in_order(window):
    """MainWindow.run queues a job submitted while another runs and starts
    it when the first finishes (a stub JobServer stands in for the worker)."""
    from halo.gui import app as A
    w = window

    class Stub:
        def __init__(self):
            self.current, self.done, self.n = None, [], 0

        @property
        def busy(self):
            return self.current is not None

        def submit(self, name, **kw):
            self.n += 1
            self.current = self.n
            return self.n

        def poll(self):
            out = [("done", self.current, f"r{self.current}")] if self.current else []
            self.current = None
            return out

        def cancel(self):
            j, self.current = self.current, None
            return j

        def close(self):
            pass
    w.jobs = Stub()
    got = []
    A.MainWindow.run(w, "a", got.append)
    A.MainWindow.run(w, "b", got.append)
    assert len(w._queue) == 1
    A.MainWindow.poll(w)                      # a finishes, b starts
    assert got == ["r1"] and w.jobs.busy
    A.MainWindow.poll(w)                      # b finishes
    assert got == ["r1", "r2"] and not w._queue
    A.MainWindow.run(w, "c", got.append)
    A.MainWindow.run(w, "d", got.append)
    A.MainWindow.cancel(w)
    assert not w._queue


def test_session_round_trip(window, tmp_path):
    """Inputs of several pages (number, box, choice) saved, reset with a new session, and read back."""
    from halo.gui import session
    w = window
    tp, cn = w.page["TransferPage"], w.page["ConnectionsPage"]
    default = tp.vinf.value()
    tp.vinf.setValue(5.5)
    tp.effort.setCurrentIndex(1)
    tp.lga_dep.setChecked(True)
    cn.kind.setCurrentIndex(1)
    cn.size.setValue(35.0)
    w.show_page(cn)
    path = tmp_path / "s.halo.json"
    assert Path(session.save(w, path)).is_file()
    w.new_session()
    assert tp.vinf.value() == default and tp.effort.currentIndex() == 0 and not tp.lga_dep.isChecked() and cn.size.value() != 35.0
    info = session.load(w, path)
    assert info["missing"] == [] and info["warnings"] == []
    assert tp.vinf.value() == 5.5 and tp.effort.currentIndex() == 1 and tp.lga_dep.isChecked()
    assert cn.kind.currentIndex() == 1 and cn.size.value() == 35.0
    assert w.current_page() is cn


def test_stale_results_are_discarded(window):
    """A system change while a job runs: the old result is not drawn."""
    w = window
    cr = w.page["CR3BPPage"]
    w._defer = True
    cr.n.setValue(10)
    cr.compute_family()
    cr.system.setCurrentText("sun-earth")
    w._defer = False
    w.flush()
    assert cr.fam is None and any("discarded" in m for m in w._log)


def test_a_job_can_wait_for_the_running_one(window):
    seen = []
    window.when_idle(lambda: seen.append(1))
    assert seen == [1]


def test_cyclers_in_the_sun_earth_system(window):
    w = window
    cy = w.page["CyclersPage"]
    cy.system.setCurrentIndex(cy.system.findData("sun-earth"))
    cy.kind.setCurrentIndex(cy.kind.findData("resonant"))
    cy.nC.setValue(2)
    cy.compute()
    assert len(cy.hits) >= 1
    cy.table.selectRow(0)
    cy.player._build()
    cy.player.set_frame(10)


def test_orbit_basics_page(window):
    """Presets, size modes and the three jobs of the page."""
    p = window.page["OrbitBasicsPage"]
    p.preset.setCurrentText("Sun-synchronous 700 km")
    p.update_views()
    assert np.degrees(p.elements().i) == pytest.approx(98.19, abs=0.01)
    a = p.elements().a
    for m in (1, 2, 0):
        p.mode.setCurrentIndex(m)
        assert p.elements().a == pytest.approx(a, abs=1e-3)
    p.inc.setValue(51.6)
    assert p.preset.currentText() == "Custom"
    p.num_days.setValue(1.0)
    p.run_numerical()
    assert "Numerical model over 1.0 d" in p.drift_text.text()
    p.tl_days.setValue(1.0)
    p.run_timeline()
    assert p.tl_table.rowCount() >= 14
    p.y0.setValue(2026)
    p.y1.setValue(2028)
    p.run_moon()
    assert p.ecl_table.rowCount() == 9                             # 2026-2027: 4 solar + 5 lunar


def test_eclipse_season_is_drawn_when_its_tab_is_shown(window):
    ob = window.page["OrbitBasicsPage"]
    ob.tabs.show_name("Orbit")
    ob.preset.setCurrentText("GEO")
    ob.update_views()
    assert ob._season_done is None
    ob.tabs.show_name("Eclipses")
    assert ob._season_done is ob._season_args and len(ob.p_beta.getPlotItem().listDataItems()) >= 1


def test_plot_export_with_its_inputs(window, tmp_path):
    import json
    from PIL import Image
    from halo.gui import provenance
    ob = window.page["OrbitBasicsPage"]
    ob.preset.setCurrentText("GEO")
    ob.update_views()
    ob.tabs.show_name("Eclipses")
    p = ob.p_beta
    files = provenance.export_plot(p, tmp_path / "beta.csv")
    assert files[0].read_text(encoding="utf-8").count("\n") > 100
    rec = json.loads(files[1].read_text(encoding="utf-8"))
    assert rec["page"] == "OrbitBasicsPage" and rec["inputs"] and rec["figure"]["series"]
    assert any(k["name"] == "de440s.bsp" and len(k.get("sha256", "")) == 64 for k in rec["kernels"])
    bg = p.backgroundBrush().color().name()
    light = provenance.export_plot(p, tmp_path / "beta_light.png", light=True)
    assert Image.open(light[0]).convert("RGB").getpixel((2, 2))[0] > 240        # white corner
    assert p.backgroundBrush().color().name() == bg                             # the plot on screen keeps its colours
    acts = [a.text() for a in p.getPlotItem().getViewBox().menu.actions()]
    assert "Export with provenance…" in acts and "Export for print (light)…" in acts


def test_command_palette_and_units(window):
    from halo.gui.palette import CommandPalette
    w = window

    def choose(text):
        pal = CommandPalette(w, w.palette_entries())
        pal.edit.setText(text)
        n = pal.list.count()
        pal.accept_current()
        return n
    assert choose("preset geo") == 1
    ob = w.page["OrbitBasicsPage"]
    assert w.current_page() is ob and ob.preset.currentText() == "GEO"
    assert choose("manifolds connections") >= 1 and w.current_page() is w.page["ConnectionsPage"]
    assert choose("field orbit basics inclination") == 1 and w.current_page() is ob
    assert choose("halo") >= 1 and w.current_page() is w.page["CR3BPPage"]          # pages are found by what they are about
    assert choose("body  europa") >= 1 and w.page["SolarSystemAtlasPage"].selection() == "europa"
    assert choose("cassini") >= 1 and w.page["MissionsPage"].selection()["mission"] == "cassini"
    cr = w.page["CR3BPPage"]
    ax = cr.top.getPlotItem().getAxis("bottom")
    w.set_units(True)
    assert "[10³ km]" in ax.labelText and ax.scale == pytest.approx(cr.unit_model().lstar / 1e3)
    w.set_units(False)
    assert "[LU]" in ax.labelText and ax.scale == 1.0
    w._running = dict(name="family", t0=__import__("time").monotonic() - 10.0, frac=0.25)
    w._tick_elapsed()
    assert "left" in w.elapsed.text()


def test_input_checks(window):
    """The inputs a page opens with are valid; a wrong one is named on the page."""
    w = window
    for p in w.pages:
        assert p.check_inputs() == [], type(p).__name__
    tp = w.page["TransferPage"]
    tp.target.setText("")
    assert any("target" in m for m in tp.check_inputs()) and tp.banner.isVisibleTo(tp)
    tp.target.setText("Mars")
    assert tp.check_inputs() == []


def test_orbit_basics_manoeuvres_history_and_run_shortcut(window, tmp_path):
    w = window
    ob = w.page["OrbitBasicsPage"]
    w.show_page(ob)
    ob.preset.setCurrentText("ISS-like LEO (420 km, 51.64°)")
    ob.update_views()
    ob.pin()
    ob.preset.setCurrentText("GEO")
    ob.update_views()
    txt = ob.man_text.toPlainText()
    assert "Hohmann with the plane change" in txt and "Plane angle" in txt
    assert ob.export_ephemeris(str(tmp_path / "o.oem"))
    lines = (tmp_path / "o.oem").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("CCSDS_OEM_VERS") and len(lines) > 1000
    cr = w.page["CR3BPPage"]
    w.show_page(cr)
    w.history_step(-1)
    assert w.current_page() is ob
    w.history_step(+1)
    assert w.current_page() is cr
    w.show_page(ob)
    ob.tabs.show_name("Eclipses")                               # its button is the timeline
    ob.tl_days.setValue(0.5)
    assert w.run_primary().startswith("Eclipse timeline")


def test_hohmann_transfer_from_earth_to_mars(window):
    """2.94 + 2.65 km/s over 259 days between circular orbits at the two semi-major axes."""
    from halo import orbit as O
    ob = window.page["OrbitBasicsPage"]
    ob.preset.setCurrentText("Heliocentric: Earth's orbit (1 AU, ecliptic)")
    ob.update_views()
    ob.pin()
    ob.preset.setCurrentText("Heliocentric: Mars's orbit (1.524 AU, 1.85°)")
    ob.update_views()
    body = ob.central()
    d1, d2, _, tof = O.transfer_summary(ob.pins[-1]["el"], ob.elements(body), body)["hohmann"]
    assert d1 == pytest.approx(2.94, abs=0.02) and d2 == pytest.approx(2.65, abs=0.02)
    assert tof / 86400 == pytest.approx(259, abs=2)
    assert "Hohmann, coplanar" in ob.man_text.toPlainText()


def test_table_copy_and_csv(window, tmp_path):
    ob = window.page["OrbitBasicsPage"]
    ob.y0.setValue(2026)
    ob.y1.setValue(2028)
    ob.run_moon()
    txt = ob.ecl_table.copy_all()
    assert len(txt.splitlines()) == 10
    p = ob.ecl_table.export_csv(str(tmp_path / "c.csv"))
    assert Path(p).read_text(encoding="utf-8").count("\n") == 10


def test_notebook_holds_scripts_that_run(window, tmp_path):
    import json
    ob = window.page["OrbitBasicsPage"]
    window.show_page(ob)
    ob.preset.setCurrentText("Sun-synchronous 700 km")
    ob.update_views()
    path = tmp_path / "s.ipynb"
    window.export_notebook(str(path))
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert nb["nbformat"] == 4 and code
    compile(code[0], "<nb>", "exec")


# --------------------------------------------------------------------------- body, trajectory, rocket
@pytest.mark.parametrize("key, page", [("mars", "TransferPage"), ("bennu", "TransferPage"), ("halley", "TransferPage"), ("3i_atlas", "TransferPage"),
                                       ("moon", "TransferPage"), ("europa", "MoonToursPage"), ("enceladus", "MoonToursPage")])
def test_from_a_body_to_a_rocket(window, key, page):
    """The atlas opens the page for the body with inputs that give a solution, and the rockets take its launch energy."""
    w = window
    at = w.page["SolarSystemAtlasPage"]
    w.show_page(at)
    at.select_body(key)
    at.open_in_designer()
    p = w.current_page()
    assert type(p).__name__ == page
    w.run_primary()
    if page == "MoonToursPage":
        assert p.kpis is not None and p.check_inputs() == []
        return
    s = p.selected()
    assert s is not None and s["c3"] < 40.0
    p.to_rockets()
    r = w.current_page()
    assert type(r).__name__ == "LaunchVehiclePage"
    assert r.c3_sp.value() == pytest.approx(s.get("best", s)["c3"], abs=0.01)             # to the Moon: the integrated one


# --------------------------------------------------------------------------- Vary
def test_vary_the_inclination(window):
    """The drift of the node is zero for a polar orbit, and a click takes the value to the page."""
    w = window
    ob = w.page["OrbitBasicsPage"]
    w.show_page(ob)
    d = w.open_vary()
    q, x, out = d.data
    assert q.key == "i" and abs(out["raan_dot"][np.argmin(abs(x - 90.0))]) < 1e-9
    d.choose(int(np.argmin(abs(x - 90.0))))
    d.use()
    assert ob.inc.value() == pytest.approx(90.0)


def test_vary_the_launch_date(window):
    """At the date of the solution the curve gives the solution; away from it the cost is not lower."""
    w = window
    at = w.page["SolarSystemAtlasPage"]
    at.select_body("mars")
    at.open_in_designer()
    w.run_primary()
    s = w.current_page().selected()
    r = S.vary_transfer(w.current_page().spec, w.bodies, s["x"], "launch", s["launch_mjd"] + np.array([-20.0, 0.0, 20.0]), progress=lambda *_: None)
    cost = r["outputs"]["dv"] + 0.06 * r["outputs"]["c3"]
    assert r["outputs"]["dv"][1] == pytest.approx(s["dv_total"], abs=0.01)
    assert cost[1] <= cost.min() + 1e-3


def test_vary_opens_the_family_of_the_page(window):
    w = window
    cr = w.page["CR3BPPage"]
    cr.n.setValue(15)
    w.show_page(cr)
    assert w.open_vary() is None
    assert cr.fam is not None and cr.tabs.shown_name() == "Family"


def test_exercises_open_and_solve(window):
    from halo.gui.exercises import EXERCISES, open_exercise
    for e in EXERCISES:
        if e.key == "mars":
            continue                                             # its scan is in test_exercises
        d = open_exercise(window, e.key)
        d.hint()
        d.answer()
        assert type(window.current_page()).__name__ == e.page
        assert d.b_code.isVisibleTo(d)
        d.close()


@pytest.mark.parametrize("point, kind, least", [("L1", "halo-N", 40), ("L2", "halo-S", 80), ("L1", "lyapunov", 95), ("L1", "dro", 95)])
def test_catalogue_comparison_over_whole_families(point, kind, least):
    """Every orbit of a family can be opened, and wherever a member of the JPL catalogue is near, both agree."""
    from halo import workflows as S
    found = [c for c in map(S.catalogue_comparison, S.family("earth-moon", point, kind, 100).orbits) if c]
    assert len(found) >= least
    assert max(c["dx0"] for c in found) < 1e-7 and max(c["dT"] for c in found) < 1e-7


def test_a_change_of_theme_reaches_formulas_legends_and_labels(window):
    """Orbit basics and the atlas are drawn in the dark theme; in the light one their text must be dark on light."""
    import pyqtgraph as pg

    from halo.gui.theme import THEMES
    ob, atlas = window.page["OrbitBasicsPage"], window.page["SolarSystemAtlasPage"]
    window.show_page(ob)
    from PySide6 import QtWidgets
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
    before = dict(ob.frames_text._tex)
    try:
        window.set_theme("light")
        ink = pg.mkColor(pg.getConfigOption("foreground"))
        assert ink.lightness() < 100
        labels = [lab for _s, lab in ob.p_energy.getPlotItem().legend.items]
        assert labels and all(pg.mkColor(lab.opts["color"]) == ink and ink.name() in lab.item.toHtml() for lab in labels)
        texts = [i for i in atlas.comp_plot.getPlotItem().items if isinstance(i, pg.TextItem)]
        assert all(i.color.lightness() < 100 for i in texts)
        assert THEMES["light"]["accent"] in ob.frames_text.source() and THEMES["dark"]["accent"] not in ob.frames_text.source()
        assert THEMES["light"]["accent"] in atlas.dossier.toHtml()
        assert ob.frames_text._tex.keys().isdisjoint(before) or not before
    finally:
        window.set_theme("dark")


def test_orbit_basics_matrix_turns_the_position(window):
    """The numbers of the tab Rotation matrix: C takes the inertial position to the perifocal one."""
    import re

    import numpy as np

    from halo import rotations as R
    from halo.orbit import coe2rv
    p = window.page["OrbitBasicsPage"]
    window.show_page(p)
    el = p._frames_el
    C = R.Sequence.of("313", ("Ω", "i", "ω")).matrix((el.raan, el.i, el.argp))
    text = p.frames_text.source()
    shown = re.findall(r"\\mathbf\{r\}_\{\\mathrm\{inertial\}\}.*?bmatrix\}(.*?)\\end", text)[0]
    r = np.array([float(q) for q in shown.split(r"\\")])
    r2, _v = coe2rv(el.a, el.e, el.i, el.raan, el.argp, el.nu, p.body_obj().mu if hasattr(p, "body_obj") else 398600.435507)
    assert np.allclose(r, np.ravel(r2), atol=2e-3)
    assert abs((C @ r)[2]) < 2e-3


def test_start_page_leads_to_the_pages(window):
    from halo.gui import registry
    from halo.gui.welcome import CARDS, GALLERY
    assert all((GALLERY / c[0]).is_file() for c in CARDS)
    pages = [c[3] for c in CARDS]
    assert len(set(pages)) == len(pages) and {"FramesPage", "CorrectionPage", "PapersPage"} <= set(pages)
    assert [n for n in registry.names() if n in pages] == pages, "the cards follow the list of pages"


@pytest.mark.parametrize("wrapped", [False, True])
def test_results_row_shows_every_card(wrapped):
    """The row of results is as high as its cards need when the window gets narrower or wider, and when the cards change."""
    from PySide6 import QtCore, QtWidgets
    from halo.gui.common import _RightSplitter
    from halo.gui.theme import KpiStrip
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    right, strip, below = _RightSplitter(QtCore.Qt.Vertical), KpiStrip(), QtWidgets.QTextEdit()
    right.addWidget(below)
    box = strip
    if wrapped:                                                    # as on the atlas page
        box = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(strip)
    right.insertWidget(0, box)
    right.resize(1400, 700)
    right.show()
    rows = {}
    for n, width in ((6, 1400), (6, 500), (9, 500), (9, 1400), (3, 1400)):
        strip.set_metrics([(f"Quantity {i}", "12,345.6 km/s") for i in range(n)])
        right.resize(width, 700)
        for _ in range(5):
            app.processEvents()
        low = max(card.geometry().bottom() for card, _ in strip._cards.values())
        assert low < strip.height() == box.height(), (n, width)
        assert strip.height() - low < 12 and below.y() - box.height() < 12, (n, width)      # and no empty band under it
        rows[n, width] = strip.height()
    right.close()
    assert rows[9, 500] > rows[6, 500] > rows[6, 1400] == rows[3, 1400]


def test_the_headings_of_the_sidebar_are_complete(window):
    """The item of a heading is as high as its text needs, in the colour of the theme for headings."""
    from halo.gui import theme
    seen = 0
    for k in range(window.nav.count()):
        item = window.nav.item(k)
        label = window.nav.itemWidget(item)
        if label is None or label.objectName() != "nav_head":
            continue
        seen += 1
        assert label.font().bold() and item.sizeHint().height() >= label.sizeHint().height()
    assert seen >= 5
    assert all(t["nav_head"] != t["nav"] for t in theme.THEMES.values())


def test_results_card_has_room_for_its_rows_at_once(window):
    from PySide6 import QtWidgets
    from halo.gui.stage import FactsCard
    class Parent(QtWidgets.QWidget):
        pass
    parent = Parent()
    parent.show()
    card = FactsCard(parent)
    card.show()
    card.set_rows([("Duration", "9.000 d")])
    one = card.sizeHint().height()
    card.set_rows([("Duration", "9.000 d"), ("Model", "Sun, Moon")])
    assert one > 28 and card.sizeHint().height() > one + 8               # measured before the event loop runs
    parent.close()
