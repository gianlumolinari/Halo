"""The gravity-assist lesson: its numbers against an integrated flyby, against the flown orbits, and on the screen."""
import re

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import constants as C
from halo import flyby_steps as F

KEYS = list(F.flown())
OTHER = [("galileo-earth", 2500.0, 40.0), ("voyager2-jupiter", 2.0e5, 200.0), ("solo-venus", 5000.0, 310.0)]


def _build(key, altitude=None, theta=None):
    c = F.flown()[key]
    return F.build(c["planet"], c["r_planet"], c["v_planet"], c["vinf_in"], altitude or c["altitude"], np.radians(c["theta_deg"] if theta is None else theta))


def _on_the_asymptote(b, far=2e4):
    """A state far away on the incoming asymptote through B, with the energy v_inf^2/2 and the angular momentum B x v_inf."""
    D = far * max(b["mu"] / b["vinf"] ** 2, b["b"])
    r0 = b["B"] - D * b["S"]
    v = np.sqrt(b["vinf"] ** 2 + 2 * b["mu"] / np.linalg.norm(r0))
    # v = p S + q Bh with b p + D q = b v_inf and p^2 + q^2 = v^2
    p = b["vinf"]
    for _ in range(50):
        q = b["b"] * (b["vinf"] - p) / D
        p = np.sqrt(v * v - q * q)
    return r0, p * b["S"] + q * b["Bh"]


@pytest.mark.parametrize("case", [(k, None, None) for k in KEYS] + OTHER)
def test_the_point_of_aim_leads_to_that_flyby(case):
    """Start far away on the asymptote through B and integrate the two-body motion: closest point, turn and speed must come out."""
    b = _build(*case)
    S, B = b["S"], b["B"]
    assert abs(B @ S) < 1e-9 * b["b"]
    r0, v0 = _on_the_asymptote(b)
    near = lambda t, y: y[:3] @ y[3:]                                        # noqa: E731
    near.direction = 1
    T = 2.2 * np.linalg.norm(r0) / b["vinf"]
    s = solve_ivp(lambda t, y: np.r_[y[3:], -b["mu"] * y[:3] / np.linalg.norm(y[:3]) ** 3], (0, T), np.r_[r0, v0], method="DOP853", rtol=1e-12, atol=1e-9, events=near)
    q = s.y_events[0][0]
    assert np.linalg.norm(q[:3]) == pytest.approx(b["rp"], rel=1e-6)
    out = s.y[3:, -1] / np.linalg.norm(s.y[3:, -1])
    assert np.degrees(np.arccos(np.clip(out @ b["vinf_out"] / b["vinf"], -1, 1))) < 0.05
    # the spacecraft passes on the side to which B points
    assert q[:3] @ b["Bh"] > 0


@pytest.mark.parametrize("key", KEYS)
def test_against_the_orbit_that_was_flown(key):
    """The patched conics of the lesson against JPL's trajectory, weeks after the flyby. Looser at Jupiter, whose sphere of influence is wide."""
    b, real = _build(key), F.flown()[key]["real"]["after"]
    far = key.endswith("jupiter")
    assert 1 / b["after"]["a"] * C.AU == pytest.approx(1 / real["a_au"], abs=0.01 if far else 0.002)
    assert b["after"]["e"] == pytest.approx(real["e"], abs=0.03 if far else 0.001)
    assert b["after"]["i"] == pytest.approx(real["i_deg"], abs=0.3 if far else 0.03)


def test_energy_and_resonances():
    for key, h, th in [(k, None, None) for k in KEYS] + OTHER:
        b = _build(key, h, th)
        assert b["dE"] == pytest.approx(b["after"]["E"] - b["before"]["E"], rel=1e-9, abs=1e-9)
        assert np.linalg.norm(b["vinf_out"]) == pytest.approx(b["vinf"], rel=1e-12)
        for p, q, theta in b["resonances"]:
            c = _build(key, h or None, np.degrees(theta))
            assert c["after"]["period"] / c["own"]["period"] == pytest.approx(p / q, abs=2e-3), (key, p, q)


def test_the_table_of_flybys_gives_the_same_b_plane():
    from halo import mga
    for key in KEYS:
        b = _build(key)
        q = mga.bplane(b["vinf_in"], b["vinf_out"], b["mu"])
        assert q["BT"] == pytest.approx(b["B"] @ b["T"], rel=1e-6, abs=1e-3)
        assert q["BR"] == pytest.approx(b["B"] @ b["Rh"], rel=1e-6, abs=1e-3)


@pytest.fixture
def tab(window):
    p = window.page["TransferPage"]
    window.show_page(p)
    p.tabs.setCurrentWidget(p.lesson)
    return p.lesson


def test_every_step_draws_and_prints_the_numbers(tab):
    from halo.gui.flyby_text import STEPS, step_html
    for key in KEYS:
        tab.flyby.setCurrentIndex(tab.flyby.findData(key))
        tab.as_flown()
        for k in range(len(STEPS)):
            tab.go(k)
            html = step_html(tab._b, k, "dark")
            assert "nan" not in re.sub(r"<[^>]*>", " ", html).lower().split(), (key, k)
        assert tab.flown_here()
    b = tab._b
    text = step_html(b, 2, "dark")
    assert f"{np.degrees(b['turn']):.2f}" in text


def test_a_click_in_the_b_plane_aims_there(tab):
    tab.flyby.setCurrentIndex(tab.flyby.findData("galileo-earth"))
    tab.as_flown()
    tab.go(4)
    tab.aim(12.0, 9.0)                                                         # B.T = 12,000 km, B.R = 9,000 km
    b = tab._b
    assert b["b"] == pytest.approx(15000.0, rel=2e-4)
    assert np.degrees(b["theta"]) == pytest.approx(np.degrees(np.arctan2(9, 12)), abs=0.06)
    assert not tab.flown_here() and "real" not in b
    tab.aim(1.0, 1.0)                                                          # inside the impact circle: refused
    assert tab._b["b"] == b["b"]
    tab.as_flown()
    assert tab.flown_here() and "real" in tab._b
    tab.go(7)
    p, q, th = tab._b["resonances"][0]
    tab.aim(np.degrees(th) + 3.0, p / q)
    assert tab._b["after"]["period"] / tab._b["own"]["period"] == pytest.approx(p / q, abs=5e-3)


def test_the_controls_of_the_mission_are_put_away(tab):
    page = tab.page
    page.tabs.setCurrentWidget(page.lesson)
    assert page.controls_scroll.isHidden()
    page.tabs.setCurrentIndex(0)
    assert not page.controls_scroll.isHidden()
    page.tabs.setCurrentWidget(page.lesson)


def test_a_flyby_of_the_own_mission(window):
    """A designed mission with flybys: the picture in Flybys has B where the table says (0.8.0 drew it on the opposite side), and the lesson takes it over."""
    from test_code_export import _body
    _body("jupiter")(window)
    p = window.page["TransferPage"]
    nodes = [n for n in p._fb if n["kind"] == "flyby"]
    assert nodes
    for row, n in enumerate(p._fb):
        if n["kind"] != "flyby":
            continue
        p.fbtable.selectRow(row)
        text = re.sub(r"<[^>]*>|,", "", p.fb_bplane_lbl.text()).replace("−", "-")
        printed = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]
        for v in (n["bplane"]["BT"], n["bplane"]["BR"]):
            assert min(abs(x - v) for x in printed) < max(1.0, 1e-4 * abs(v)), (v, text)
        p.explain_flyby()
        b = p.lesson._b
        assert p.tabs.currentWidget() is p.lesson and p.lesson.case()["planet"] == n["body"].upper()
        assert b["B"] @ b["T"] == pytest.approx(n["bplane"]["BT"], rel=2e-3, abs=20)
        assert b["B"] @ b["Rh"] == pytest.approx(n["bplane"]["BR"], rel=2e-3, abs=20)
        assert "real" not in b
        if abs(n.get("dv", 0.0)) < 1e-6:                                       # without a burn at the flyby the lesson gives the leg that follows
            assert np.allclose(b["vinf_out"], n["v_out_rel"], atol=5e-3)
        p.tabs.setCurrentWidget(p.fbtable.parentWidget())
