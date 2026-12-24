"""Cost of staying on an orbit. The published costs are in halo.checks; here the pieces, against SciPy and against theory."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import orbit_transfer as ot
from halo import station_keeping as SK
from halo.cislunar import get_catalog_orbit


def crossing(mu, x, near, side):
    """vx at the crossing of y = 0 closest to the time `near`, by SciPy's DOP853."""
    def f(_t, s):
        x, y, z, u, v, w = s
        a, b = (1 - mu) / ((x + mu) ** 2 + y * y + z * z) ** 1.5, mu / ((x - 1 + mu) ** 2 + y * y + z * z) ** 1.5
        return [u, v, w, 2 * v + x - a * (x + mu) - b * (x - 1 + mu), -2 * u + y - (a + b) * y, -(a + b) * z]

    def plane(_t, s):
        return s[1]
    plane.direction = side
    r = solve_ivp(f, (0.0, near + 0.3), x, method="DOP853", rtol=1e-13, atol=1e-13, events=plane)
    return r.y_events[0][int(np.argmin(np.abs(r.t_events[0] - near)))][3]


@pytest.fixture(scope="module")
def nrho():
    return get_catalog_orbit("NRHO L2 S 9:2")


@pytest.fixture(scope="module")
def halo():
    return ot.target_orbit("earth-moon", "L2 halo (south)", 10_000.0)


@pytest.mark.parametrize("which,ahead", [("nrho", 2.5), ("halo", 1.0)])
def test_burn_reaches_the_crossing_and_is_the_smallest(which, ahead, request):
    o = request.getfixturevalue(which)
    m, T = o.model, o.period
    x0 = SK.start(o)
    assert abs(x0[1]) + abs(x0[3]) + abs(x0[5]) == 0.0 and np.linalg.norm(x0[:3] - [1 - m.mu, 0, 0]) * m.lstar > 40_000
    rng = np.random.default_rng(4)
    x = x0 + np.hstack([rng.normal(0, 1.0 / m.lstar, (3, 3)), rng.normal(0, 1e-5 / m.vstar, (3, 3))])
    side = 1 if (x0[4] > 0) == (round(2 * ahead) % 2 == 0) else -1
    dv, ok, trace = SK.aim(m, x, ahead * T, side, T)
    assert ok.all()
    ms = m.vstar * 1e3
    for q, d in zip(x, dv):
        s = q.copy()
        assert abs(crossing(m.mu, s, ahead * T, side)) * ms > 0.05     # it matters
        s[3:] += d
        assert abs(crossing(m.mu, s, ahead * T, side)) * ms < 2e-3
        # any part at a right angle to the gradient only adds to the burn: other solutions are larger
        a = np.array([(crossing(m.mu, s + np.r_[0, 0, 0, h], ahead * T, side) - crossing(m.mu, s - np.r_[0, 0, 0, h], ahead * T, side)) / 2e-7
                      for h in 1e-7 * np.eye(3)])
        assert np.linalg.norm(np.cross(a, d)) < 1e-2 * np.linalg.norm(a) * np.linalg.norm(d)
    # the derivative used in the first step
    q = trace[0]
    a = np.array([(crossing(m.mu, x[0] + np.r_[0, 0, 0, h], ahead * T, side) - crossing(m.mu, x[0] - np.r_[0, 0, 0, h], ahead * T, side)) / 2e-7
                  for h in 1e-7 * np.eye(3)])
    assert np.allclose(a, q["a"], rtol=2e-2, atol=1e-2 * np.abs(q["a"]).max())
    assert q["miss"] == pytest.approx(crossing(m.mu, x[0], ahead * T, side), rel=1e-4)


def test_no_errors_no_cost(halo):
    r = SK.simulate(halo, position_km=0.0, velocity_cms=0.0, burn_percent=0.0, trials=2, days=60)
    assert r["kept"] == 2 and r["mean"] < 2e-3 and np.nanmax(r["off_km"]) < 5.0


def test_cost_grows_with_the_errors(halo):
    a, b = (SK.simulate(halo, position_km=s, velocity_cms=s, burn_percent=0.0, trials=30, days=180) for s in (0.1, 0.2))
    assert a["kept"] == b["kept"] == 30
    assert b["mean"] == pytest.approx(2 * a["mean"], rel=0.05)      # small errors: linear, and the same random numbers
    assert a["p95"] > a["mean"] and a["error"] < 0.2 * a["mean"]
    assert a["cost"][0] == pytest.approx(a["burns"][:, 0].sum() / a["years"])


def test_more_burns_cost_less_on_an_unstable_orbit():
    o = ot.target_orbit("sun-earth", "L1 halo (north)")
    kw = dict(position_km=2.0, velocity_cms=0.1, trials=30, days=1100)
    two, four = (SK.simulate(o, look_ahead=1.0, burns_per_rev=k, **kw) for k in (2, 4))
    assert two["kept"] == four["kept"] == 30 and four["mean"] < 0.5 * two["mean"]


def test_a_look_ahead_that_does_not_hold(nrho):
    r = SK.simulate(nrho, look_ahead=1.5, burns_per_rev=1, trials=20, days=240)
    assert r["kept"] < 5 and not r["alive"].all()
    s = SK.compare(nrho, (0.5, 1.5, 2.0), burns_per_rev=1, trials=10, days=120)
    assert [q[0] for q in s] == [0.5, 1.5, 2.0] and s[2][3] == 1.0


def test_defaults(nrho, halo):
    assert (SK.suggested_burns(nrho), SK.suggested_look_ahead(nrho)) == (1, 6.5)
    assert (SK.suggested_burns(halo), SK.suggested_look_ahead(halo)) == (2, 1.0)
    with pytest.raises(ValueError, match="one half"):
        SK.simulate(halo, look_ahead=0.7)


def test_an_orbit_without_the_symmetry_is_refused(halo):
    from halo.cr3bp import PeriodicOrbit
    from halo.propagate import propagate
    x = propagate(halo.model, halo.x0, 0.0, 0.3 * halo.period).xf
    # a phase on the way is fine, the crossing is found; a tilted state is not periodic with a right angle anywhere
    assert np.allclose(SK.start(PeriodicOrbit(halo.model, x, halo.period, family="", symmetry="xz")), SK.start(halo), atol=1e-6)
    with pytest.raises(ValueError, match="right angle"):
        SK.start(PeriodicOrbit(halo.model, x + [0, 0, 0, 0.05, 0, 0.02], halo.period, family="", symmetry="xz"))


def test_tab(window, halo, monkeypatch):
    from test_frames_page import _check_arithmetic

    from halo import workflows
    from halo.gui.station_text import station_html
    p = window.page["CR3BPPage"]
    window.show_page(p)
    s = p.station_tab
    real, asked = SK.simulate, []

    def quick(po, **kw):
        asked.append(kw)
        return real(po, **{**kw, "trials": 6, "days": 40})
    monkeypatch.setattr(workflows, "Cancelled", workflows.Cancelled)
    monkeypatch.setattr(SK, "simulate", quick)
    s.compute()                                                     # no orbit yet
    assert not asked
    p._po = halo
    s.orbit_changed()
    assert (s.burns.value(), s.ahead.value()) == (2, 1.0)
    s.pos.setValue(0.5)
    s.compute()
    assert asked[0]["position_km"] == 0.5 and asked[0]["look_ahead"] == 1.0 and len(asked) > 4
    assert s._r["kept"] == 6 and len(s._r["sweep"]) == 6
    assert _check_arithmetic(station_html(s._r)) >= 4
    # the values typed stay for this orbit, and change with a new one
    s.ahead.setValue(2.0)
    s.orbit_changed()
    assert s.ahead.value() == 2.0
    p._po = ot.target_orbit("sun-earth", "L1 halo (north)")
    s.orbit_changed()
    assert s.ahead.value() == 1.0
    # an orbit it is not for
    monkeypatch.setattr(SK, "start", lambda o: (_ for _ in ()).throw(ValueError("no right angle")))
    s.compute()
    assert "Not for this orbit" in s.text.source()
