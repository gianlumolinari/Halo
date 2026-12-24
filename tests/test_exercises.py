"""The numbers written in the answers of the guided exercises, computed again."""
import re

import numpy as np
import pytest

from halo import cr3bp, orbit, tours
from halo.models import CR3BP

pytest.importorskip("PySide6")
from halo.gui.exercises import EXERCISES  # noqa: E402

ANSWER = {e.key: e.answer for e in EXERCISES}
DAY = 86400.0


def stated(key, before, after=""):
    """The number between two pieces of text of an answer."""
    m = re.search(re.escape(before) + r"\s*([−-]?[\d,]*\.?\d+)" + re.escape(after), ANSWER[key])
    assert m, (key, before)
    return float(m[1].replace("−", "-").replace(",", ""))


def test_sun_synchronous_orbit():
    b = orbit.Body.get("EARTH", 0.0)
    a = b.R + 600.0
    i = orbit.sso_inclination(a, 0.0, b)
    assert np.degrees(i) == pytest.approx(stated("sso", "i =", "°"), abs=0.005)
    assert a == pytest.approx(stated("sso", "a =", " km"), abs=0.05)
    n = np.degrees(np.sqrt(b.mu / a**3)) * DAY
    assert -1.5 * b.J2 * (b.R / a) ** 2 * n == pytest.approx(stated("sso", "this is", "° cos i"), abs=0.001)
    assert np.cos(i) == pytest.approx(stated("sso", "cos i =", "."), abs=1e-4)


def test_synodic_period_of_mars():
    assert 1 / (1 / 365.256 - 1 / 686.980) == pytest.approx(stated("mars", "686.980) =", " days"), abs=0.05)


@pytest.mark.slow
def test_mars_launch_windows():
    """The four best launch dates, each searched in its own year."""
    from halo import workflows as S
    from halo.route import preset
    mars, found = preset("mars"), []
    for lo, hi in ((9750, 9860), (10500, 10610), (11240, 11380), (12080, 12200)):      # MJD2000
        spec = S.MGASpec("EARTH", [], "MARS", (float(lo), float(hi)), [tuple(t) for t in mars["tof"]], arrival="orbit",
                         rp_target=mars["rp"], e_target=mars["ecc"], gens=600)
        best = min(S.design_mga(spec, S.BodySet(), progress=lambda *_: None)["solutions"], key=lambda s: s["dv_total"] + 0.06 * s["c3"])
        found.append(S.mjd2000_to_date(best["launch_mjd"])[:7])
    assert found == ["2026-11", "2028-11", "2030-12", "2033-04"]


def test_gateway_orbit():
    m = CR3BP.system("earth-moon")
    T = 2 * 2 * np.pi * 29.5306 / 27.3217 / 9
    assert T == pytest.approx(stated("nrho", "/ 9 =", ","), abs=0.0005)
    f = cr3bp.halo_family(m, "L2", branch="S", n=150)
    k = int(np.argmin(abs(np.asarray(f.period) - T)))
    o = f[k]
    assert o.jacobi == pytest.approx(stated("nrho", "Jacobi constant of", "."), abs=2e-4)
    assert o.min_altitudes_km()[1] == pytest.approx(stated("nrho", "passes about", " km"), abs=15)
    assert o.stability == pytest.approx(stated("nrho", "stability index is", "."), abs=0.05)
    high = [q.min_altitudes_km()[1] for q in f.orbits[:k] if q.stability <= 1.0 + 1e-6]        # the question at the end: 12,000 to 16,400 km
    assert high and 11500 < min(high) and max(high) < 17000


def test_connection_between_l1_and_l2():
    from halo import manifold_links as ML
    r = ML.search("earth-moon", "L1 Lyapunov", "L2 Lyapunov", 0.15, None, "secondary", False, 160, 2, progress=lambda *_: None)["res"]
    c = r["connections"]
    assert len(c) == 2 and all(q.dv < 1e-6 for q in c)
    assert c[0].orbit_a.jacobi == pytest.approx(stated("heteroclinic", "C =", " the"), abs=1e-4)
    days = [q.tof * c[0].orbit_a.model.tstar / DAY for q in c]
    assert days == pytest.approx([stated("heteroclinic", "flight time of", " days")] * 2, abs=0.06)


def test_ganymede_tour():
    s = tours.MoonSystem.system("jupiter")
    g = s["ganymede"]

    def tour(v):
        return tours.pump_sequence(g, v, 200 * DAY, 14.4 * DAY, alt_min=100.0, planet_radius=s.radius)
    a, b = tour(6.0), tour(5.0)
    assert (a["flybys"], b["flybys"]) == (3, 3) and "Three flybys" in ANSWER["ganymede"]
    assert a["total_time"] / DAY == pytest.approx(stated("ganymede", "flybys, in", " days"), abs=0.6)
    assert b["total_time"] / DAY == pytest.approx(stated("ganymede", "tour takes", " days"), abs=0.6)
    assert [(q["n"], q["m"]) for q in a["legs"]] == [(7, 1), (7, 2), (2, 1)]
    assert np.degrees(a["max_turn"]) == pytest.approx(stated("ganymede", "by at most", "°"), abs=0.05)
    assert np.degrees(b["max_turn"]) == pytest.approx(stated("ganymede", "limit is", "°"), abs=0.05)
    assert tour(6.5)["flybys"] == 4
