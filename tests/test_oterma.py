"""Comet Oterma: the real path against JPL's own numbers, the three-body trajectory against an independent integration, and the page."""
import re

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import constants as C
from halo import oterma as O
from halo.mission_kernels import load_mission_kernel


def test_the_real_passages_are_those_in_the_events_from_jpl():
    ev = load_mission_kernel("oterma").phases[0].events
    assert [e["utc"][:7] for e in ev] == ["1937-10", "1963-04"]                         # JPL, centred on Jupiter itself
    r = O.summary()["real"]
    for (year, _), au, e in zip(r["passages"], r["distance_au"], ev):
        assert abs(year - (2000 + e["et"] / O.YEAR)) < 0.02
        assert au * C.AU == pytest.approx(e["alt_km"] + 71492.0, rel=2e-3)


def test_resonances_before_between_and_after():
    d = O.summary()
    assert d["real"]["before"] == pytest.approx(1.531, abs=0.01)
    assert d["real"]["between"] == pytest.approx(2 / 3, abs=0.002)
    assert d["real"]["after"] == pytest.approx(1.636, abs=0.01)
    for k in ("before", "between", "after"):
        assert d["model"][k] == pytest.approx(d["real"][k], abs=0.03)
    for a, b in zip(d["real"]["passages"], d["model"]["passages"]):
        assert abs(a[0] - b[0]) < 0.5                                                   # half a year
    L = d["lagrange"]
    assert L["L3"] < d["model"]["C"][1] < L["L2"] < L["L1"]


def test_three_body_path_against_an_independent_integration():
    m, x0, mu = O.model(), np.array(O.fit()["x0"]), O.model().mu

    def f(_, s):                                                                        # inertial axes, two bodies on circles
        th = _
        p = [np.array([-mu * np.cos(th), -mu * np.sin(th), 0]), np.array([(1 - mu) * np.cos(th), (1 - mu) * np.sin(th), 0])]
        a = sum(-g * (s[:3] - q) / np.linalg.norm(s[:3] - q) ** 3 for g, q in zip((1 - mu, mu), p))
        return np.r_[s[3:], a]
    X0 = np.r_[x0[:3], x0[3] - x0[1], x0[4] + x0[0], x0[5]]
    for year in (O.SPAN[0], O.SPAN[1]):
        t = float((year - O.fit()["epoch"]) * O.YEAR / m.tstar)
        s = solve_ivp(f, (0, t), X0, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1]
        c, q = np.cos(t), np.sin(t)
        r = np.array([c * s[0] + q * s[1], -q * s[0] + c * s[1], s[2]])
        assert np.linalg.norm(r - O.three_body(year)[0, :3]) < 1e-6


def test_the_frame_keeps_jupiter_in_its_place():
    y = np.array([1920.0, 1950.0, 1980.0])
    J = O._heliocentric(y)[2]
    x = O.to_rotating(J, J, O.model().mu)
    assert np.allclose(x[:, :3], [1 - O.model().mu, 0, 0], atol=1e-12) and np.allclose(x[:, 3:], 0, atol=1e-12)
    # and back to the axes of the ecliptic
    X = O._heliocentric(y)[1][:, :3] / np.linalg.norm(J[:, :3], axis=1)[:, None]
    assert np.allclose(O.about_the_sun(y, O.real(y)), X, atol=1e-10)


def test_the_page(window):
    from halo.gui.oterma_tab import text_html
    p = window.page["SolarSystemAtlasPage"]
    window.show_page(p)
    p.select_body("oterma")
    t = p.past_jupiter
    i = p.tabs.indexOf(t)
    assert p.tabs.isTabVisible(i)
    p.tabs.setCurrentWidget(t)
    t.compute()
    t.anim.set_frame(1290)                                 # the two pictures and the line in the plot show the same date
    assert t.now.value() == pytest.approx(t.y[1290])
    assert t.sun.slider.value() == 1290 and t.sun.when.text() == t.anim.when.text()
    a = t.sun.sc[1290] - t.sun._body_meta[0]["pos"][1290]
    b = t.anim.sc[1290] - t.anim._body_meta[0]["pos"]
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(b), rel=1e-9)
    t.model.setChecked(False)
    assert len(t.sun._bodies) == 1
    t.model.setChecked(True)
    t.tubes.setChecked(True)
    assert p.current_live() is t.text and "resonances" in t.text.source()
    html = re.sub(r"<[^>]*>", " ", text_html(t.info, "dark"))
    assert "1937" in html and "0.165" in html and "nan" not in html.lower().split()
    p.select_body("earth")
    assert not p.tabs.isTabVisible(i) and p.tabs.currentIndex() == 0


def test_oterma_in_the_atlas_says_that_its_shape_is_not_known():
    from halo.atlas_data import ATLAS_BY_KEY
    b = ATLAS_BY_KEY["oterma"]
    assert "unknown" in b.structure and "Illustrative" in b.provenance
