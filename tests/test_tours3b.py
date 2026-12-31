"""Three-body moon-tour tools (halo.tours3b)."""
import numpy as np
import pytest

from halo import tours, tours3b as B
from halo.propagate import apsis, propagate, propagate_batch, range_event

J = tours.MoonSystem.system("JUPITER")


def test_planet_centred_round_trip_and_tisserand():
    eu = J["EUROPA"]
    model = eu.cr3bp()
    x = np.array([-1.4, 0.2, 0.0, 0.1, 0.55, 0.0])
    y = B.planet_centred(model, x, 0.7)[0]
    assert np.allclose(B.from_planet_centred(model, y, 0.7), x, atol=1e-14)
    a, e, _, _ = B.planet_elements(model, x, 0.7)
    # elements do not depend on the frame angle
    a2, e2, _, _ = B.planet_elements(model, x, 2.1)
    assert a[0] == pytest.approx(a2[0]) and e[0] == pytest.approx(e2[0])
    assert B.ecc_from_tisserand(1.5874, tours.tisserand(eu, 1.5874 * eu.sma, 0.3)) == pytest.approx(0.3, abs=1e-12)


@pytest.mark.parametrize("name,a,T", [("EUROPA", 1.5874, 3.02), ("GANYMEDE", 1.5874, 3.03), ("EUROPA", 0.7631, 3.02)])
def test_kick_against_propagation(name, a, T):
    """First-order energy kick against the CR3BP, exterior and interior orbits
    whose near apsis is 3.5 to 4 Hill radii from the moon's orbit."""
    moon = J[name]
    kf = B.kick_function(moon, a, tisserand=T, n=37)
    assert kf["apsis_hill"] > 3.0
    direct = B.kick_direct(moon, a, kf["e"], kf["omega"])
    peak = np.abs(direct).max()
    assert np.max(np.abs(kf["dK"] - direct)) < 0.03 * peak
    # the kick is odd in omega: equal gain and loss, none when the moon is at the apsis
    assert kf["da_max"] == pytest.approx(-kf["da_min"], rel=1e-6)
    assert abs(B.kick(moon, a, kf["e"], 0.0)) < 1e-3 * np.abs(kf["dK"]).max()


def test_keplerian_map_follows_the_cr3bp():
    """Four revolutions of the map against direct propagation."""
    eu = J["EUROPA"]
    model = eu.cr3bp()
    a0, T, w0 = 1.5874, 3.02, -0.2
    km = B.keplerian_map(eu, a0, w0, T, n=4)
    e0 = B.ecc_from_tisserand(a0, T)
    _, x0, half = B._start_state(eu, a0, e0, w0)
    t_end = float(km["time"][-1] * 2.0 * np.pi)
    sol = propagate(model, x0, 0.0, t_end)
    a_end = B.planet_elements(model, sol.xf, -half + t_end)[0][0]
    total = a_end - a0
    assert abs(total) > 20.0 * model.mu                      # a real change, well above the osculating noise
    assert km["a"][-1] - a0 == pytest.approx(total, rel=0.15)
    # the map keeps the Tisserand parameter by construction
    assert np.all(np.isfinite(km["a"])) and len(km["a"]) == 5


@pytest.mark.parametrize("name,a0,w0", [("EUROPA", 1.5874, -0.2), ("CALLISTO", 1.5, -0.15), ("GANYMEDE", 1.6, 0.12), ("CALLISTO", 0.72, 0.15)])
def test_keplerian_map_has_the_angles_of_the_cr3bp(name, a0, w0):
    """The angle from the moon at five passages of the near apsis, integrated and from the map."""
    moon, T = J[name], 3.02
    model, x0, half = B._start_state(moon, a0, B.ecc_from_tisserand(a0, T), w0)
    near = apsis((-model.mu, 0, 0), direction=1 if a0 > 1 else -1)
    r = propagate_batch(model, x0[None], 0.0, 12 * half, events=[near], max_events=8, rtol=1e-12, atol=1e-12)
    x = r.ev_x[0][:5]
    off = np.arctan2(x[:, 1], x[:, 0] + model.mu) - B.keplerian_map(moon, a0, w0, T, n=4)["omega"]
    assert np.abs((off + np.pi) % (2 * np.pi) - np.pi).max() < 0.01


def test_capture_map_energy_thresholds():
    eu = J["EUROPA"]
    lv = B.jacobi_levels(eu)
    d = lv["C_L1"] - 3.0
    # above the L1 energy both necks are closed: nothing comes from outside
    closed = B.capture_map(eu, 3.0 + 1.05 * d, n_r=16, n_theta=36)
    assert closed["fraction_from_outside"] == 0.0 and closed["fraction_captured"] == 0.0
    # just below the L2 energy some low periapses are ballistic captures, through both necks
    op = B.capture_map(eu, 3.0 + 0.97 * d, n_r=30, n_theta=72)
    cap = op["captured"]
    assert 0.01 < op["fraction_captured"] < 0.15
    assert (op["side"][cap] > 0).any() and (op["side"][cap] < 0).any()
    # the seeds are closest points: the mean of the distances just before and just after is larger
    model = eu.cr3bp()
    moon = np.array([1.0 - model.mu, 0.0, 0.0])
    dist = lambda h: np.linalg.norm(propagate_batch(model, op["seeds"], 0.0, h).xf[:, :3] - moon, axis=1)
    assert np.all(dist(1e-3) + dist(-1e-3) > 2.0 * np.linalg.norm(op["seeds"][:, :3] - moon, axis=1))
    # and no captured one leaves the sphere, however many closest points it has
    hill = 2.0 * (model.mu / 3.0) ** (1.0 / 3.0)
    late = propagate_batch(model, op["seeds"][cap], 0.0, 40.0, events=[range_event(center=moon, radius=eu.radius / eu.sma, direction=-1, terminal=1),
                                                                       range_event(center=moon, radius=hill, direction=1, terminal=1)])
    assert np.all(np.linalg.norm(late.xf[:, :3] - moon, axis=1) < 0.999 * hill)
    # they arrive on planet-centred orbits just inside or just outside the moon's
    ratio = op["a_in"][cap] / eu.sma
    assert np.all((ratio > 0.85) & (ratio < 1.2))
    # well below the L2 energy trajectories still come in but no longer stay
    fast = B.capture_map(eu, 3.0 + 0.5 * d, n_r=16, n_theta=36)
    assert fast["fraction_from_outside"] > 0.8 and fast["fraction_captured"] < 0.01
    # retrograde periapses at the capture energy are not reached from outside
    retro = B.capture_map(eu, 3.0 + 0.97 * d, n_r=16, n_theta=36, prograde=False)
    assert retro["fraction_from_outside"] < 0.01


def test_capture_insertion_dv():
    eu = J["EUROPA"]
    lv = B.jacobi_levels(eu)
    k = B.capture_insertion_dv(eu, lv["C_L2"], 100.0, vinf=1.0)
    assert k["dv_hyperbola"] == pytest.approx(tours.insertion_dv(eu, 1.0, 100.0), rel=1e-12)
    # at the L2 energy the spacecraft is slightly bound to the moon: cheaper than from a parabola
    assert k["dv_max"] < k["dv_parabola"] < k["dv_hyperbola"]
    # two-body check of the size: energy about the moon is (3 - C)/2 + h - r^2/2 in the Hill
    # approximation (h the angular momentum about the moon), negative here, so the apoapsis is
    # inside the Hill sphere and the saving over a parabola is of order 0.15 km/s at Europa
    assert 0.10 < k["dv_parabola"] - k["dv"] < 0.20
    # at C = 3 (zero excess speed in the Tisserand sense) it is close to parabolic
    assert B.capture_insertion_dv(eu, 3.0, 100.0)["dv"] == pytest.approx(k["dv_parabola"], abs=0.05)


def test_tube_orbits_and_transfer_ganymede_europa():
    g, eu = J["GANYMEDE"], J["EUROPA"]
    t1 = B.tube_orbits(g, "L1", stable=False, n=60)
    t2 = B.tube_orbits(eu, "L2", stable=True, n=60)
    ok1, ok2 = np.isfinite(t1["a"]), np.isfinite(t2["a"])
    assert ok1.sum() > 100 and ok2.sum() > 100
    # the L1 tube lies inside the moon's orbit and the L2 tube outside
    assert np.all(t1["ra"][ok1] < 1.02 * g.sma) and np.all(t2["rp"][ok2] > 0.98 * eu.sma)
    # samples keep the orbit's Jacobi constant as their Tisserand parameter (first order in mu)
    assert np.allclose(t1["tisserand"][ok1], t1["jacobi"], atol=2e-3)
    r = B.tube_transfer(J, "GANYMEDE", "EUROPA", n=60)
    # Hohmann excess speeds between the two orbits: 2822 m/s, the figure Koon et al. (2002) quote
    assert r["hohmann_vinf_sum"] == pytest.approx(2.822, abs=0.005)
    assert 1.0 < r["dv"] < 1.6 and r["dv"] < 0.5 * r["hohmann_vinf_sum"]
    assert r["dv"] == pytest.approx(r["dv_first"] + r["dv_second"])
    # larger Lyapunov orbits (lower Jacobi constant) reach further and cost less
    big = B.tube_transfer(J, "GANYMEDE", "EUROPA", C_from=3.005, C_to=3.002, n=60)
    assert big["dv"] < r["dv"]
    # the reverse transfer costs the same in this model
    back = B.tube_transfer(J, "EUROPA", "GANYMEDE", C_from=3.002, C_to=3.005, n=60)
    assert back["dv"] == pytest.approx(big["dv"], rel=0.02)


def test_jacobi_change_dv_and_low_energy_endgame():
    eu = J["EUROPA"]
    model = eu.cr3bp()
    vstar = model.lstar / model.tstar
    # a burn at the far apsis changes the Jacobi constant by the requested amount
    a, e, dC = 1.25 * eu.sma, 0.18, 2.0e-3
    b = B.jacobi_change_dv(eu, a, e, dC)
    gm = 1.0 - model.mu
    an = a / eu.sma
    ra = an * (1.0 + e)
    va = np.sqrt(gm * (2.0 / ra - 1.0 / an))
    C0 = float(model.jacobi(B.from_planet_centred(model, [ra, 0, 0, 0, va, 0])))
    C1 = float(model.jacobi(B.from_planet_centred(model, [ra, 0, 0, 0, va + b["dv"] / vstar, 0])))
    assert C1 - C0 == pytest.approx(dC, rel=2e-3)
    # the endgame to a ballistic capture costs less than the classical one, which costs less than direct
    r = B.low_energy_endgame(eu, 1.8, [(4, 3, 1.6), (5, 4, 1.4), (6, 5, 1.2), (7, 6, 1.0)], altitude=100.0)
    assert r["dv_total"] < r["dv_classical"] < r["dv_direct"]
    assert r["dv_total"] == pytest.approx(r["dv_leveraging"] + r["dv_to_capture"] + r["dv_insertion"])
    assert r["C_target"] > 3.0 > r["tisserand_last"]


def test_moon_tours_page_three_body_methods():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from halo.gui.app import MainWindow
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    try:
        p = w.page["MoonToursPage"]
        w.show_page(p)
        p.moon.setCurrentText("Europa")
        p.vinf.setValue(1.8); p.alt_min.setValue(100.0)
        p.method.setCurrentText("Endgame (leveraging)")
        assert p.check_inputs() == [] and not p.p_target.isEnabled()
        p.run()
        assert len(p.result["rows"]) >= 3
        p.method.setCurrentText("Distant flyby kick (3-body)")
        p.p_start.setValue(7.1); p.jacobi.setValue(3.02)
        p.run()
        assert p.tabs.currentWidget() is p.tb_plot and len(p.result["rows"]) == 1
        p.method.setCurrentText("Ballistic capture (3-body)")
        p._moon_changed()
        p.run()
        assert len(p.result["rows"]) > 10
        p.method.setCurrentText("Manifold transfer (3-body)")
        p.moon2.setCurrentText("Europa")
        assert p.check_inputs() and not p.b_run.isEnabled()        # same moon at both ends
        p.moon.setCurrentText("Ganymede")
        p.moon2.setCurrentText("Europa")
        assert p.check_inputs() == []
        p.run()
        assert len(p.result["rows"]) == 2
    finally:
        w.close()


def test_tube_paths_follow_the_manifold():
    """Drawn tube trajectories: start at the Lyapunov orbit, keep the Jacobi constant, leave on the right side."""
    s = tours.MoonSystem.system("jupiter")
    g = s["ganymede"]
    lv = B.jacobi_levels(g)
    C = 3.0 + 0.8 * (lv["C_L1"] - 3.0)
    tb = B.tube_paths(g, "L1", C=C, stable=False, n=24, samples=200)
    rot, ine = tb["rotating"], tb["inertial"]
    assert rot.shape == (24, 200, 2) and np.all(np.isfinite(rot))
    assert tb["t"][0] == 0.0 and tb["t"][-1] > 0.0                      # unstable tube runs forward
    # each trajectory starts on the Lyapunov orbit (to the 50 km offset)
    d0 = np.min(np.linalg.norm(rot[:, 0, None, :] - tb["orbit"][None], axis=2), axis=1)
    assert d0.max() < 0.02 * g.hill_radius()
    # the L1 tube goes inward: it ends well inside the moon's orbit; the two frames agree on distance
    r_end = np.linalg.norm(rot[:, -1], axis=1)
    assert np.all(r_end < g.sma) and np.min(np.linalg.norm(rot, axis=2)) < 0.85 * g.sma
    assert np.allclose(np.linalg.norm(rot, axis=2), np.linalg.norm(ine, axis=2), rtol=1e-12)
    assert abs(tb["jacobi"] - C) < 2e-4
    # the stable tube of Europa's L2 orbit runs backward in time and stays outside Europa's orbit at its far end
    e = s["europa"]
    tb2 = B.tube_paths(e, "L2", stable=True, n=12, samples=120)
    assert tb2["t"][-1] < 0.0 and np.all(np.linalg.norm(tb2["rotating"][:, -1], axis=1) > e.sma)
