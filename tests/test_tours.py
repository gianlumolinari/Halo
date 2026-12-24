"""Moon tours (halo.tours): identities of the v_inf sphere, flybys and
resonances, the pump sequences, the moon-to-moon Tisserand graph, and the
patched flyby against the CR3BP propagator at Ganymede."""
import numpy as np
import pytest

from halo import bodies, tours
from halo.propagate import propagate

DAY = 86400.0
JUP = tours.MoonSystem.system("jupiter")
SAT = tours.MoonSystem.system("saturn")
GAN = JUP["GANYMEDE"]


def test_systems_and_periods():
    assert set(tours.systems()) >= {"JUPITER", "SATURN", "URANUS", "NEPTUNE", "MARS", "EARTH"}
    assert JUP.names() == ["IO", "EUROPA", "GANYMEDE", "CALLISTO"]
    assert SAT.names()[-2:] == ["TITAN", "IAPETUS"]
    # circular period from GM and semi-major axis against the catalogued rotation (synchronous moons)
    for sysm, name in ((JUP, "IO"), (JUP, "EUROPA"), (JUP, "GANYMEDE"), (JUP, "CALLISTO"), (SAT, "TITAN")):
        assert sysm[name].period == pytest.approx(bodies.get(name).rotation_period_s, rel=2e-3)
    with pytest.raises(ValueError):
        tours.MoonSystem.system("venus")


def test_vinf_sphere_roundtrip_and_tisserand():
    rng = np.random.default_rng(3)
    n = 0
    for _ in range(400):
        V = rng.uniform(0.3, 8.0)
        pump = rng.uniform(0.02, np.pi - 0.02)
        crank = rng.uniform(-np.pi, np.pi)
        o = tours.vinf_to_orbit(GAN, V, pump, crank)
        if not np.isfinite(o["ra"]):
            continue
        n += 1
        # the encounter is on the orbit: rp <= a_moon <= ra
        assert o["rp"] <= GAN.sma * (1 + 1e-12) <= o["ra"] * (1 + 1e-12) ** 2
        back = tours.orbit_to_vinf(GAN, o["a"], o["e"], o["inc"], outbound=o["vr"] >= 0)
        assert back["vinf"] == pytest.approx(V, rel=1e-9)
        assert back["pump"] == pytest.approx(pump, abs=1e-7)
        # orbit_to_vinf returns the crank of the ascending-side encounter (vn >= 0)
        assert np.cos(back["crank"]) == pytest.approx(np.cos(crank), abs=1e-7)
        assert abs(np.sin(back["crank"])) == pytest.approx(abs(np.sin(crank)), abs=1e-7)
        # v_inf = v_moon sqrt(3 - T)
        T = tours.tisserand(GAN, o["a"], o["e"], o["inc"])
        assert GAN.speed * np.sqrt(3.0 - T) == pytest.approx(V, rel=1e-9)
    assert n > 150
    with pytest.raises(ValueError):
        tours.orbit_to_vinf(GAN, 2.0 * GAN.sma, 0.1)        # periapsis above the moon


def test_flyby_turn_and_altitude():
    V, alt = 5.0, 400.0
    dmax = tours.max_turn(GAN, V, alt)
    # eccentricity of the flyby hyperbola: 1/sin(delta/2) = 1 + rp V^2 / mu
    assert 1.0 / np.sin(dmax / 2) == pytest.approx(1.0 + (GAN.radius + alt) * V**2 / GAN.gm, rel=1e-13)
    fb = tours.flyby(GAN, V, (1.0, 0.0), (1.0 + dmax, 0.0), alt_min=alt)
    assert fb["turn"] == pytest.approx(dmax, rel=1e-12) and fb["altitude"] == pytest.approx(alt, abs=1e-6)
    assert fb["feasible"]
    assert not tours.flyby(GAN, V, (1.0, 0.0), (1.0 + 1.01 * dmax, 0.0), alt_min=alt)["feasible"]
    # pure crank at pump = 90 deg turns by the crank difference; no turn needs no flyby
    assert tours.turn_between(np.pi / 2, 0.2, np.pi / 2, 0.9) == pytest.approx(0.7, abs=1e-12)
    assert tours.flyby(GAN, V, (1.0, 0.3), (1.0, 0.3))["rp"] == np.inf
    # a slower flyby turns more
    assert tours.max_turn(GAN, 2.0, alt) > dmax


def test_resonances():
    V = 5.0
    res = tours.resonances(GAN, V, n_max=6, m_max=4, planet_radius=JUP.radius)
    assert res and all(np.gcd(r["n"], r["m"]) == 1 for r in res)
    for r in res:
        assert r["period"] == pytest.approx(r["n"] / r["m"] * GAN.period, rel=1e-13)
        o = tours.vinf_to_orbit(GAN, V, r["pump"])
        assert o["period"] == pytest.approx(r["period"], rel=1e-10)
        assert o["rp"] >= JUP.radius
    # 1:1: the spacecraft speed equals the moon's, so cos(pump) = -V / (2 v_moon)
    one = next(r for r in res if (r["n"], r["m"]) == (1, 1))
    assert np.cos(one["pump"]) == pytest.approx(-V / (2 * GAN.speed), rel=1e-12)
    # a longer period needs a smaller pump angle
    pumps = [r["pump"] for r in res]
    assert all(a < b for a, b in zip(pumps[:-1], pumps[1:]))
    assert tours.pump_for_period(GAN, 0.5, 30 * GAN.period) is None     # out of reach at low v_inf


@pytest.mark.parametrize("sysm,name,V,T0,Tt,alt", [
    (JUP, "GANYMEDE", 6.0, 200.0, 14.4, 300.0),
    (SAT, "TITAN", 5.5, 150.0, 16.5, 1000.0),
])
def test_pump_down_sequence(sysm, name, V, T0, Tt, alt):
    moon = sysm[name]
    seq = tours.pump_sequence(moon, V, T0 * DAY, Tt * DAY, alt_min=alt, n_max=30, m_max=6,
                              planet_radius=sysm.radius)
    assert seq["found"] and 2 <= seq["flybys"] <= 8
    periods = [T0 * DAY] + [leg["period"] for leg in seq["legs"]]
    assert all(b < a for a, b in zip(periods[:-1], periods[1:]))
    assert periods[-1] <= Tt * DAY < periods[-2]
    for leg in seq["legs"]:
        assert leg["flyby_altitude"] >= alt - 1e-6 and leg["turn"] <= seq["max_turn"] + 1e-12
        assert leg["rp"] >= sysm.radius
    assert seq["total_time"] == pytest.approx(sum(leg["n"] for leg in seq["legs"]) * moon.period)
    # a higher flyby floor cannot shorten the tour
    hi = tours.pump_sequence(moon, V, T0 * DAY, Tt * DAY, alt_min=4 * alt, n_max=30, m_max=6,
                             planet_radius=sysm.radius)
    assert (not hi["found"]) or hi["total_time"] >= seq["total_time"] - 1e-6


def test_pump_up_and_a_moon_too_small_to_pump():
    up = tours.pump_sequence(GAN, 6.0, 14.4 * DAY, 28.0 * DAY, alt_min=300.0, n_max=12, m_max=6)
    assert up["found"] and up["legs"][-1]["period"] >= 28.0 * DAY
    # Enceladus turns v_inf by a fraction of a degree: no chain on this resonance grid
    enc = SAT["ENCELADUS"]
    assert np.degrees(tours.max_turn(enc, 4.0, 50.0)) < 0.5
    assert not tours.pump_sequence(enc, 4.0, 10 * DAY, 2.9 * DAY, alt_min=50.0, n_max=30, m_max=6)["found"]


def test_tisserand_graph_and_intersections():
    gan, cal = JUP["GANYMEDE"], JUP["CALLISTO"]
    # an orbit crossing both moons; its v_inf at each defines two contours that must cross there
    rp, ra = 0.8 * gan.sma, 1.3 * cal.sma
    a, e = 0.5 * (rp + ra), (ra - rp) / (ra + rp)
    v1 = tours.orbit_to_vinf(gan, a, e)
    v2 = tours.orbit_to_vinf(cal, a, e)
    g = tours.tisserand_graph(JUP, [v1["vinf"]], moons=["GANYMEDE"], n=721)
    g.update(tours.tisserand_graph(JUP, [v2["vinf"]], moons=["CALLISTO"], n=721))
    hits = tours.tisserand_intersections(JUP, g, "GANYMEDE", "CALLISTO")
    best = min(hits, key=lambda h: abs(h["rp"] - rp) + abs(h["ra"] - ra))
    assert best["rp"] == pytest.approx(rp, rel=2e-3) and best["ra"] == pytest.approx(ra, rel=2e-3)
    assert best["pump1"] == pytest.approx(v1["pump"], abs=5e-3)
    assert best["pump2"] == pytest.approx(v2["pump"], abs=5e-3)
    # contour end points: pump = 0 has the moon at periapsis, pump = pi at apoapsis
    c = tours.tisserand_graph(JUP, [1.0], moons=["GANYMEDE"])["GANYMEDE"][0]
    assert c["rp"][0] == pytest.approx(gan.sma, rel=1e-12) and c["ra"][-1] == pytest.approx(gan.sma, rel=1e-12)


def test_hohmann_vinf():
    h = tours.hohmann_vinf(JUP, "GANYMEDE", "CALLISTO")
    gan, cal = JUP["GANYMEDE"], JUP["CALLISTO"]
    v1 = tours.orbit_to_vinf(gan, h["a"], h["e"])
    v2 = tours.orbit_to_vinf(cal, h["a"], h["e"])
    assert v1["vinf"] == pytest.approx(h["vinf1"], rel=1e-9) and v1["pump"] == pytest.approx(0.0, abs=1e-6)
    assert v2["vinf"] == pytest.approx(h["vinf2"], rel=1e-9) and v2["pump"] == pytest.approx(np.pi, abs=1e-6)
    assert h["tof"] == pytest.approx(np.pi * np.sqrt(h["a"] ** 3 / JUP.gm))


def _jovicentric_elements(model, x):
    """Osculating (a [km], e) about the primary from a rotating-frame state."""
    r = np.asarray(x[:3]) - np.array([-model.mu, 0.0, 0.0])
    v = np.asarray(x[3:6]) + np.cross([0.0, 0.0, 1.0], r)
    mu1 = 1.0 - model.mu
    energy = 0.5 * v @ v - mu1 / np.linalg.norm(r)
    h = np.linalg.norm(np.cross(r, v))
    return -mu1 / (2 * energy) * model.lstar, float(np.sqrt(1 + 2 * energy * h * h / mu1**2))


@pytest.mark.parametrize("V,alt,ang", [(5.0, 400.0, 2.2), (6.0, 300.0, 2.6), (4.0, 2000.0, 1.6)])
def test_patched_flyby_against_cr3bp(V, alt, ang):
    """A Ganymede flyby set up at periapsis of the moon-centred hyperbola and
    propagated 2.5 days each way in the Jupiter-Ganymede CR3BP. The
    Jupiter-centred orbits before and after are mapped back to the v_inf
    sphere and compared with the patched-conic prediction. The patched model
    is biased by the planet's tide across the moon's sphere of influence:
    v_inf from the orbit is 30-50 m/s below the hyperbola's and the pump
    angle differs by up to about 1 deg (measured 18 Dec 2026)."""
    m = GAN.cr3bp()
    VU = m.lstar / m.tstar
    rp = GAN.radius + alt
    delta = tours.max_turn(GAN, V, alt)
    p = np.array([np.cos(ang), np.sin(ang), 0.0])            # periapsis direction (x: radial, y: along track)
    q = np.array([-np.sin(ang), np.cos(ang), 0.0])           # velocity direction at periapsis
    d_in = np.sin(delta / 2) * p + np.cos(delta / 2) * q     # incoming asymptote
    d_out = -np.sin(delta / 2) * p + np.cos(delta / 2) * q   # outgoing asymptote
    R = np.array([1 - m.mu, 0.0, 0.0]) + p * rp / m.lstar
    v_inertial = np.sqrt(V**2 + 2 * GAN.gm / rp) * q / VU + np.array([0.0, 1 - m.mu, 0.0])
    x0 = np.r_[R, v_inertial - np.cross([0.0, 0.0, 1.0], R)]
    dt = 2.5 * DAY / m.tstar
    pumps = []
    for d, sign in ((d_in, -1.0), (d_out, 1.0)):
        a, e = _jovicentric_elements(m, propagate(m, x0, 0.0, sign * dt).xf)
        rec = tours.orbit_to_vinf(GAN, a, e)
        assert abs(rec["vinf"] - V) < 0.06                              # km/s
        assert abs(np.degrees(rec["pump"] - np.arccos(d[1]))) < 1.5
        pumps.append(rec["pump"])
    # the turn itself
    assert abs(np.degrees(pumps[1] - pumps[0] - delta)) < 1.0


# ------------------------------------------------ D6-D8: cranking, pi transfers, leveraging, capture

def _kepler(mu, r, v, t):
    """Independent two-body propagation (SciPy DOP853), km and s."""
    from scipy.integrate import solve_ivp
    f = lambda _t, y: np.r_[y[3:], -mu * y[:3] / np.linalg.norm(y[:3]) ** 3]
    s = solve_ivp(f, (0.0, t), np.r_[r, v], rtol=1e-12, atol=1e-9, method="DOP853")
    return s.y[:3, -1], s.y[3:, -1]


def _moon_state(moon, t):
    th = 2.0 * np.pi * t / moon.period
    return (moon.sma * np.array([np.cos(th), np.sin(th), 0.0]),
            moon.speed * np.array([-np.sin(th), np.cos(th), 0.0]))


def test_crank_sequence_titan():
    titan = tours.MoonSystem.system("SATURN")["TITAN"]
    c = tours.crank_sequence(titan, 5.5, 1, 1, 0.0, np.pi, alt_min=1000.0)
    assert c["found"] and c["flybys"] == len(c["legs"])
    assert all(l["flyby_altitude"] >= 1000.0 - 1e-6 for l in c["legs"])
    # each step turns v_inf by no more than the flyby limit, and the period is kept
    assert max(l["turn"] for l in c["legs"]) <= tours.max_turn(titan, 5.5, 1000.0) + 1e-12
    o = tours.vinf_to_orbit(titan, 5.5, c["pump"], c["legs"][3]["crank"])
    assert o["period"] == pytest.approx(titan.period, rel=1e-12)
    # largest inclination is at crank = 90 deg
    assert max(l["inc"] for l in c["legs"]) <= c["inc_max"] + 1e-12
    assert c["legs"][-1]["crank"] == pytest.approx(np.pi)
    # one flyby fewer cannot do it
    assert (c["flybys"] - 1) * c["crank_step_max"] < np.pi


def test_pi_transfers_meet_the_moon_at_the_opposite_node():
    g = tours.MoonSystem.system("JUPITER")["GANYMEDE"]
    sols = tours.pi_transfers(g, 5.0)
    assert len(sols) >= 6 and any(s["via"] == "apoapsis" for s in sols) and any(s["via"] == "periapsis" for s in sols)
    for s in sols[:8]:
        o = tours.vinf_to_orbit(g, 5.0, s["pump"], s["crank_depart"])
        r, v = _kepler(g.planet_gm, np.array([g.sma, 0.0, 0.0]), np.array([o["vr"], o["vt"], o["vn"]]), s["tof"])
        rm, vm = _moon_state(g, s["tof"])
        assert np.linalg.norm(r - rm) < 0.01                       # km
        assert np.linalg.norm(v - vm) == pytest.approx(5.0, abs=1e-6)
        # the crank angle is reversed on arrival
        e_r, e_t, e_n = rm / g.sma, vm / g.speed, np.array([0.0, 0.0, 1.0])
        w = v - vm
        assert np.arctan2(w @ e_n, w @ e_r) == pytest.approx(s["crank_arrive"], abs=1e-6)


@pytest.mark.parametrize("exterior,n,m,dv,burn_rev", [
    (True, 2, 1, -0.05, 0), (True, 2, 1, 0.05, 0), (True, 3, 1, 0.03, 0),
    (True, 3, 2, 0.02, 1), (False, 2, 3, -0.02, 0), (False, 2, 3, -0.02, 2)])
def test_leveraging_phasing_closes(exterior, n, m, dv, burn_rev):
    g = tours.MoonSystem.system("JUPITER")["GANYMEDE"]
    L = tours.leveraging(g, 3.0, n, m, dv, exterior=exterior, burn_rev=burn_rev)
    o = tours.vinf_to_orbit(g, 3.0, L["pump"], L["crank"])
    r, v = _kepler(g.planet_gm, np.array([g.sma, 0.0, 0.0]), np.array([o["vr"], o["vt"], 0.0]), L["t_burn"])
    v = v + dv * v / np.linalg.norm(v)
    r, v = _kepler(g.planet_gm, r, v, L["tof"] - L["t_burn"])
    rm, vm = _moon_state(g, L["tof"])
    assert np.linalg.norm(r - rm) < 0.01
    assert np.linalg.norm(v - vm) == pytest.approx(L["vinf_out"], abs=1e-6)
    # the manoeuvre is leveraged: v_inf changes by several times dv
    assert abs(L["gain"]) > 3.0
    # raising the far apsis speed raises the near apsis and lowers v_inf (exterior); the reverse inside
    assert np.sign(L["vinf_out"] - 3.0) == (-np.sign(dv) if exterior else np.sign(dv))


def test_leveraging_zero_dv_is_the_resonance():
    g = tours.MoonSystem.system("JUPITER")["GANYMEDE"]
    L = tours.leveraging(g, 3.0, 2, 1, 0.0)
    assert L["vinf_out"] == pytest.approx(3.0, abs=1e-9)
    assert L["tof"] == pytest.approx(2 * g.period, rel=1e-9)
    assert L["pump"] == pytest.approx(tours.pump_for_period(g, 3.0, 2 * g.period), abs=1e-9)


def test_endgame_europa():
    eu = tours.MoonSystem.system("JUPITER")["EUROPA"]
    e = tours.endgame(eu, 1.8, [(4, 3, 1.6), (5, 4, 1.4), (6, 5, 1.2), (7, 6, 1.0)], altitude=100.0)
    assert e["feasible"] and len(e["legs"]) == 4
    assert e["legs"][-1]["vinf_out"] == pytest.approx(1.0, abs=1e-9)
    assert e["dv_insertion"] == pytest.approx(tours.insertion_dv(eu, 1.0, 100.0), rel=1e-12)
    # leveraging pays: the chain plus insertion costs less than direct insertion
    assert e["dv_total"] < e["dv_direct"]
    assert 0.1 < e["dv_leveraging"] < 0.25


def test_capture_with_io_flyby_galileo():
    """Galileo: Io flyby at 892 km before insertion at about 4 Jupiter radii
    into a roughly 200 day orbit. The saving usually quoted is about
    175 m/s; the in-plane patched model gives 0.17 km/s."""
    io = tours.MoonSystem.system("JUPITER")["IO"]
    k = tours.capture(io, 5.6, 4.0 * 71492.0, 200.0 * 86400.0, alt_min=892.0)
    assert k["flyby_altitude"] == pytest.approx(892.0, abs=1e-3)
    assert 0.15 < k["saving"] < 0.20
    assert k["energy_change"] < 0.0
    # with a flyby too high to matter the burn tends to the no-flyby value
    far = tours.capture(io, 5.6, 4.0 * 71492.0, 200.0 * 86400.0, alt_min=5.0e7)
    assert far["dv"] == pytest.approx(far["dv_no_flyby"], abs=2e-3)


# ------------------------------------------------ D11: Tisserand-Poincare graph

def test_tisserand_poincare_graph():
    J = tours.MoonSystem.system("JUPITER")
    eu = J["EUROPA"]
    g = tours.tisserand_poincare_graph(J, moons=["EUROPA"])["EUROPA"]
    # L1 and L2 Jacobi constants sit just above 3: 3 + 9 (mu/3)^(2/3) to leading order
    mu = eu.gm / (eu.gm + eu.planet_gm)
    assert g["C_L1"] > g["C_L2"] > 3.0
    assert g["C_L1"] - 3.0 == pytest.approx(9.0 * (mu / 3.0) ** (2.0 / 3.0), rel=0.05)
    for c in g["curves"]:
        ok = np.isfinite(c["rp"])
        a, e = 0.5 * (c["rp"][ok] + c["ra"][ok]), (c["ra"][ok] - c["rp"][ok]) / (c["ra"][ok] + c["rp"][ok])
        assert np.allclose(tours.tisserand(eu, a, e), c["T"], atol=1e-10)
        if c["T"] > 3.0:
            # no orbit on these contours crosses the moon's orbit: no patched flyby
            assert np.isnan(c["vinf"]) and not np.any((c["rp"][ok] < eu.sma) & (c["ra"][ok] > eu.sma))
            # two branches with a gap between them, each ending on a circular orbit
            valid = np.flatnonzero(ok)
            gap = np.flatnonzero(~ok[:valid[-1]])
            gap = gap[gap > valid[0]]                    # not the points with no orbit at the short end of the range
            assert len(gap) and np.all(np.diff(gap) == 1)
            assert all(c["rp"][k] / c["ra"][k] > 0.999 for k in (gap[0] - 1, gap[-1] + 1))
        elif c["T"] < 3.0:
            assert c["vinf"] == pytest.approx(eu.speed * np.sqrt(3.0 - c["T"]))
            assert np.any((c["rp"][ok] < eu.sma) & (c["ra"][ok] > eu.sma))


def test_jacobi_matches_tisserand_far_from_the_moon():
    """The CR3BP Jacobi constant of a planet-centred orbit equals its
    Tisserand parameter to first order in the mass ratio."""
    eu = tours.MoonSystem.system("JUPITER")["EUROPA"]
    model = eu.cr3bp()
    mu = model.mu
    for a, e in ((1.6, 0.3), (0.7, 0.2), (2.5, 0.55)):
        # apoapsis on the far side of the planet, rotating frame, nondimensional
        ra = a * (1.0 + e)
        va = np.sqrt((1.0 - mu) * (2.0 / ra - 1.0 / a))
        x = np.array([-mu - ra, 0.0, 0.0, 0.0, -va + ra, 0.0])
        assert float(model.jacobi(x)) == pytest.approx(tours.tisserand(eu, a * eu.sma, e), abs=10.0 * mu)


def test_moon_tours_page(qapp_offscreen=None):
    """The Moon tours page computes each method and fills its table."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from halo.gui.app import MainWindow
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    try:
        p = w.page["MoonToursPage"]
        w.show_page(p)
        assert p.check_inputs() == []
        p.run()
        assert [r[1] for r in p.result["rows"]] == ["7:1", "4:1", "3:1", "2:1"]
        p.planet.setCurrentText("Saturn")
        p.moon.setCurrentText("Titan")
        p.vinf.setValue(5.5); p.p_start.setValue(16.0); p.alt_min.setValue(1000.0)
        for method, n in (("Cranking", 18), ("Non-resonant returns", 1)):
            p.method.setCurrentText(method)
            assert p.check_inputs() == []
            p.run()
            assert len(p.result["rows"]) >= n
        # a start period off the v_inf sphere is reported and blocks the button
        p.method.setCurrentText("Resonance hopping")
        p.p_start.setValue(2.0)
        assert p.check_inputs() and not p.b_run.isEnabled()
    finally:
        w.close()


def test_multi_moon_tour_reaches_each_moon_tangentially():
    s = tours.MoonSystem.system("jupiter")
    r = tours.multi_moon_tour(s, ["callisto", "ganymede", "europa"], 6.0, 100.0 * 86400.0, alt_min=100.0)
    assert r["found"] and r["legs"][-1]["kind"] == "transfer"
    transfers = [l for l in r["legs"] if l["kind"] == "transfer"]
    assert abs(transfers[0]["rp"] / s["ganymede"].sma - 1.0) < 1e-6      # tangent at the next moon
    assert abs(transfers[1]["rp"] / s["europa"].sma - 1.0) < 1e-6
    # flybys keep v_inf at one moon; the Tisserand parameter of each leg gives it back
    for l in r["legs"]:
        m = s[l["moon"]]
        assert abs(m.speed * np.sqrt(3.0 - tours.tisserand(m, l["a"], l["e"])) - l["vinf"]) < 1e-6
        assert not np.isfinite(l["flyby_altitude"]) or l["flyby_altitude"] >= 100.0 - 1e-6
    # arrival v_inf at Europa from the last orbit, by vis-viva
    o = transfers[1]
    v = np.sqrt(s.gm * (2.0 / s["europa"].sma - 1.0 / o["a"]))
    assert abs((v - s["europa"].speed) - r["vinf_final"]) < 1e-6
    assert np.all(np.diff([l["t_cumulative"] for l in r["legs"]]) > 0)


def test_multi_moon_tour_reports_why_it_stops():
    s = tours.MoonSystem.system("saturn")
    r = tours.multi_moon_tour(s, ["titan", "rhea", "dione"], 4.0, 60.0 * 86400.0)
    assert not r["found"] and "Dione" in r["reason"] and len(r["legs"]) == 1
    r = tours.multi_moon_tour(tours.MoonSystem.system("jupiter"), ["callisto", "ganymede"], 0.5, 17.0 * 86400.0)
    assert not r["found"] and "too low" in r["reason"]


def test_moon_tours_page_multi_moon_and_capture():
    """Multi-moon tour, planet capture, the 3D tab and the Python snippet."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from halo.gui.app import MainWindow
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    try:
        p = w.page["MoonToursPage"]
        w.show_page(p)
        p.moon.setCurrentText("Callisto"); p.moon2.setCurrentText("Europa")
        p.method.setCurrentText("Multi-moon tour")
        p.vinf.setValue(6.0); p.p_start.setValue(100.0); p.alt_min.setValue(100.0)
        assert p.check_inputs() == []
        assert p._sequence(p.system()) == ["CALLISTO", "GANYMEDE", "EUROPA"]
        p.run()
        assert p.result["rows"][-1][1].startswith("Ganymede to Europa")
        ns = {}
        exec(p.library_code(), ns)                        # the library version reproduces the tour
        assert abs(ns["res"]["total_time"] - p.result["total_time"]) < 1e-6
        p.moon2.setCurrentText("Callisto")
        assert p.check_inputs() and not p.b_run.isEnabled()
        p.moon.setCurrentText("Io")
        p.method.setCurrentText("Planet capture with flyby")
        p.vinf.setValue(5.6); p.p_target.setValue(200.0); p.alt_min.setValue(500.0)
        assert p.check_inputs() == []
        p.run()
        assert len(p.result["rows"]) >= 5 and "saved" in p.out_txt.toPlainText()
        p.moon.setCurrentText("Ganymede"); p.vinf.setValue(6.0); p.p_target.setValue(14.4); p.alt_min.setValue(300.0)
        p.run()                                           # the best case has no flyby: no "inf km", no "0 m/s saved"
        text = p.out_txt.toPlainText()
        assert "without a flyby" in text and "inf" not in text and "saved" not in text
        assert not any("inf" in str(cell) for row in p.result["rows"] for cell in row)
        p.moon.setCurrentText("Ganymede"); p.vinf.setValue(6.0); p.p_start.setValue(200.0); p.p_target.setValue(14.4)
        for method in ("Resonance hopping", "Cranking", "Non-resonant returns", "Endgame (leveraging)"):
            p.method.setCurrentText(method)
            exec(p.library_code(), {})
    finally:
        w.close()


def test_a_rounded_target_period_gives_its_resonance():
    """Europa, 3.4 km/s, target 7.10 days: the 2:1 orbit of 7.104 days is the target, not one leg more."""
    m = JUP["EUROPA"]
    for target in (7.10, 7.104, 7.11):
        q = tours.pump_sequence(m, 3.4, 11.41 * DAY, target * DAY, alt_min=300.0, planet_radius=JUP.radius)
        assert q["found"] and (q["legs"][-1]["n"], q["legs"][-1]["m"]) == (2, 1)
