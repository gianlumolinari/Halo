"""Transfers to periodic orbits. The published numbers are in halo.checks; here every transfer is flown again by SciPy."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import constants as C
from halo import orbit_transfer as ot
from halo.models import CR3BP

DAY = 86400.0


def flown(m, x, days):
    """Equations of motion written out here, integrated by SciPy's DOP853."""
    mu = m.mu

    def f(_t, s):
        x, y, z, u, v, w = s
        a, b = (1 - mu) / ((x + mu) ** 2 + y * y + z * z) ** 1.5, mu / ((x - 1 + mu) ** 2 + y * y + z * z) ** 1.5
        return [u, v, w, 2 * v + x - a * (x + mu) - b * (x - 1 + mu), -2 * u + y - (a + b) * y, -(a + b) * z]
    return solve_ivp(f, (0.0, days * DAY / m.tstar), x, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1]


def check_transfer(t, h_km):
    """Circular orbit, burn, coast, ... , orbit: with the numbers a user reads, and none of Halo's propagation."""
    m, home = t.orbit.model, ot.Home(t.orbit.model)
    x = t.burns[0]["x"].copy()
    r, v = home.relative(x)
    d, speed = np.linalg.norm(r) * m.lstar, np.linalg.norm(v) * m.vstar
    assert abs(d - C.RADIUS["EARTH"] - h_km) < 0.02 and abs(r @ v) < 1e-9
    # in the parking orbit before the burn; the Sun-Earth model needs a slightly different burn, because the Earth is heavier in it
    p = t.arcs[0][0]
    vp = np.linalg.norm(home.relative(p)[1]) * m.vstar
    v_out = np.sqrt(vp**2 - 2 * (home.gm_model - C.GM["EARTH"]) / d)
    assert t.dv_departure == pytest.approx(1e3 * (v_out - np.sqrt(C.GM["EARTH"] / d)), abs=1e-6)
    if home.index == 0:
        assert speed == pytest.approx(np.sqrt(C.GM["EARTH"] / d), abs=1e-6)
    x = p.copy()
    ends = [b["day"] for b in t.burns[1:]]
    for b, before in zip(t.burns[1:], [0.0, *ends]):
        x = flown(m, x, b["day"] - before)
        assert np.linalg.norm(x[:3] - b["x"][:3]) * m.lstar < 0.5, b["name"]
        x[3:] += b["dv"] / m.vstar
    x = flown(m, x, t.days - ends[-1]) if t.side else x
    goal = t.notes["reached"]
    assert np.linalg.norm(x[:3] - goal[:3]) * m.lstar < (5.0 if t.side else 0.5)
    assert np.linalg.norm(x[3:] - goal[3:]) * m.vstar < 1e-4
    on = flown(m, t.orbit.x0, t.phase * t.orbit.period * m.tstar / DAY)
    assert np.linalg.norm(goal[:3] - on[:3]) * m.lstar == pytest.approx(t.notes["eps_km"] if t.side else 0.0, abs=0.05)


@pytest.fixture(scope="module")
def halo_l1():
    return ot.target_orbit("earth-moon", "L1 halo (north)", 30_000.0)


@pytest.fixture(scope="module")
def direct(halo_l1):
    return ot.direct(halo_l1, h_km=185.0, t_max_days=14.0, n=3)


@pytest.fixture(scope="module")
def powered():
    return ot.flyby(ot.target_orbit("earth-moon", "NRHO in 9:2 resonance (south)"), h_km=200.0, t_max_days=6.0, count=4, step_days=1.0)


def test_direct_transfers_fly(direct):
    assert len(direct) >= 2
    for t in direct:
        check_transfer(t, 185.0)
    assert np.all(np.diff([t.days for t in direct]) > 0) and np.all(np.diff([t.total_ms for t in direct]) < 0)


def test_transfers_with_a_burn_at_the_moon_fly(powered):
    assert len(powered) >= 2
    for t in powered:
        check_transfer(t, 200.0)
        assert [b["name"] for b in t.burns] == ["Departure", "Flyby", "Arrival"] and t.closest > 79.0 and t.days < 6.01
    assert min(t.dv_after for t in powered) < 420.0


def test_a_sun_earth_transfer_flies():
    t = ot.direct(ot.target_orbit("sun-earth", "L2 halo (north)", 300_000.0), h_km=200.0, t_max_days=60.0, n=1)[-1]
    check_transfer(t, 200.0)


def test_an_inclination_is_kept(powered):
    q = ot.flyby(powered[0].orbit, h_km=200.0, t_max_days=6.0, inclination=28.5, count=3, faster=False)
    assert q and q[-1].inclination == pytest.approx(28.5, abs=1e-3)
    check_transfer(q[-1], 200.0)


def test_freeing_the_direction_saves(halo_l1, direct):
    g = ot.scan(halo_l1, h_km=185.0, t_max_days=14.0)
    best = min(t.total_ms for t in direct)
    assert best <= g["total"].min() + 1e-6
    # one point of the scan again, alone
    i = int(np.argmin(g["total"]))
    r = ot.along_velocity(halo_l1, g["phase"][i], g["coast"][i], g["side"][i], h_km=185.0, t_max_days=14.0)
    assert r["total"][0] == pytest.approx(g["total"][i], abs=1e-3)


@pytest.mark.parametrize("system,name", [(s, n) for s in ot.TARGETS for n in ot.TARGETS[s]])
def test_orbits_to_reach(system, name):
    kind, point, side, size = ot.TARGETS[system][name]
    o = ot.target_orbit(system, name)
    assert np.linalg.norm(flown(o.model, o.x0, o.period * o.model.tstar / DAY) - o.x0) < 1e-6
    if size:
        assert ot.orbit_size(o, kind) == pytest.approx(size, abs=0.2)
    if kind == "halo":
        z = o.states(400).x[:, 2]
        assert (z.max() > -z.min()) == (side == "N")
        mean = o.states(400).x[:, 0].mean()
        assert (mean < 1 - o.model.mu) == (point == "L1")


def test_a_size_outside_the_family_is_refused():
    with pytest.raises(ValueError, match="choose a size between"):
        ot.target_orbit("earth-moon", "L1 halo (north)", 1_500_000.0)


def test_front_keeps_the_cheapest():
    d, c = np.array([3.0, 1.0, 2.0, 5.0, 4.0]), np.array([90.0, 100.0, 99.0, 87.0, 88.0])
    assert ot.front(d, c) == [1, 3]
    assert ot.front(d, c, gain=0.5) == [1, 2, 0, 4, 3]


def test_velocity_in_axes_that_do_not_turn():
    """A point at rest on a circular orbit of the still axes, seen from the turning ones."""
    m = CR3BP.system("earth-moon")
    home = ot.Home(m)
    r = np.array([0.1, 0.0, 0.0])
    w = 3.0                                                      # turns three times as fast as the axes
    x = np.r_[home.center + r, 0.0, (w - 1.0) * 0.1, 0.0]
    assert np.allclose(home.relative(x)[1], [0.0, w * 0.1, 0.0])


# ---- the page
def test_page(window, powered, direct, monkeypatch):
    from halo import workflows
    from test_frames_page import _check_arithmetic

    from halo.gui.transfer_text import transfer_html
    w = window
    p = w.page["OrbitTransferPage"]
    w.show_page(p)
    asked = []

    def job(progress=None, **kw):
        asked.append(kw)
        t = powered if kw["route"] == "flyby" else direct
        g = None if kw["route"] == "flyby" else ot.scan(direct[0].orbit, t_max_days=8.0, phases=10)
        return dict(system=kw["system"], target=kw.get("target", "orbit"), orbit=t[0].orbit, route=kw["route"], h_km=kw["h_km"],
                    t_max_days=kw["t_max_days"], scan=g, transfers=t)
    monkeypatch.setattr(workflows, "orbit_transfer_job", job)
    assert not p.size.isVisibleTo(p)                              # one orbit only: no size to choose
    p.target.setCurrentText("L1 halo (north)")
    assert p.size.isVisibleTo(p) and p.size.value() == 30_000
    p.compute()
    assert asked[-1]["size_km"] == 30_000 and p.table.rowCount() == len(direct) and p.table.isColumnHidden(2)
    p.target.setCurrentIndex(0)
    p.route.setCurrentIndex(1)
    p.compute()
    assert "size_km" not in asked[-1] and asked[-1]["inclination"] is None and not p.table.isColumnHidden(2)
    for i in range(4):
        p.tabs.setCurrentIndex(i)
    assert "smallest" in p.maths.source()
    p.table.selectRow(0)
    assert p.selection() == 0 and f"{powered[0].days:.2f} days" in p.maths.source()
    # every sum written out for the reader
    for t in (powered[-1], direct[0], direct[-1]):
        assert _check_arithmetic(transfer_html(t)) >= 6
    # Sun-Earth has no burn at the Moon; an orbit from the other page needs one there
    p.system.setCurrentIndex(1)
    assert p.route.currentIndex() == 0 and not p.route.isEnabled()
    p.target.setCurrentText("Orbit shown in Periodic orbits")
    assert any("Periodic orbits" in q for q in p.problems())
