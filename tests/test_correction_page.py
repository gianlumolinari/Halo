"""The page "Differential correction": what it prints is recomputed here from the equations of motion with SciPy."""
import re
import time

import numpy as np
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip("PySide6")

FAMILIES = range(5)


@pytest.fixture
def page(window):
    p = window.page["CorrectionPage"]
    window.show_page(p)
    p.tabs.setCurrentIndex(0)
    p.system.setCurrentIndex(0)
    p.family.setCurrentIndex(0)
    p.suggest()
    p.compute()
    return p


def _end(mu, x0, t):
    """The state after t, from the equations of motion written out again."""
    def f(_t, s):
        x, y, z, u, v, w = s
        a, b = (1 - mu) / ((x + mu)**2 + y * y + z * z)**1.5, mu / ((x - 1 + mu)**2 + y * y + z * z)**1.5
        return [u, v, w, x + 2 * v - a * (x + mu) - b * (x - 1 + mu), y - 2 * u - (a + b) * y, -(a + b) * z]
    return solve_ivp(f, (0, t), x0, method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_matrix_is_the_derivative_of_the_miss(page, family):
    """F, DF and the step of the first two iterations against central differences of an independent integration."""
    page.family.setCurrentIndex(family)
    dc = page._dc
    mu, spatial = dc["model"].mu, dc["is_3d"]
    rows, free = ([1, 3, 5], [0, 4]) if spatial else ([1, 3], [4])
    for it in dc["iterations"][:2]:
        x, Th = it["x0"], it["Th"]
        assert np.allclose(it["F"], _end(mu, x, Th)[rows], atol=1e-9)
        DF, h = np.empty((len(rows), len(free) + 1)), 1e-6
        for c, j in enumerate(free):
            d = np.eye(6)[j] * h
            DF[:, c] = (_end(mu, x + d, Th) - _end(mu, x - d, Th))[rows] / (2 * h)
        DF[:, -1] = (_end(mu, x, Th + h) - _end(mu, x, Th - h))[rows] / (2 * h)
        assert np.allclose(it["DF"], DF, atol=1e-5 * max(1.0, np.abs(DF).max()))
        assert np.allclose(it["DF"] @ it["step"], -it["F"], atol=1e-10)


@pytest.mark.parametrize("system", range(3))
def test_every_family_converges_from_the_suggested_guess(page, system):
    page.system.setCurrentIndex(system)
    for k in FAMILIES:
        page.family.setCurrentIndex(k)
        dc = page._dc
        assert dc["converged"], (page.system.currentText(), page.family.currentText())
        assert dc["iterations"][0]["residual"] > 1e3 * dc["iterations"][-1]["residual"]
        last = dc["iterations"][-1]
        gap = _end(dc["model"].mu, last["x0"], 2 * last["Th"]) - last["x0"]
        assert np.linalg.norm(gap) < 1e-6, gap


def test_own_guess_is_used_and_the_held_number_stays(page):
    page.z0.setValue(0.025)
    page.compute()
    its = page._dc["iterations"]
    assert its[0]["x0"][2] == its[-1]["x0"][2] == 0.025 and its[0]["x0"][0] == page.x0.value()
    assert page.b_open.isEnabled() and "Periodic after" in page.info.text()
    assert repr(float(its[-1]["x0"][0])) in page.orbit_text()


def test_a_hopeless_guess_is_reported(page):
    page.x0.setValue(3.0)
    page.compute()
    assert not page._dc["converged"] and page.orbit() is None and not page.b_open.isEnabled()
    assert "does not converge" in page.info.text()
    page.newton["slider"].setValue(page.newton["slider"].maximum())
    assert "No convergence" in page.newton["text"].source()
    mu = page._dc["model"].mu
    page.z0.setValue(0.0)
    for x, words in ((1.0 - mu, "inside Moon"), (-mu, "inside Earth"), (1.0 - mu + 0.0047, "centre of a body")):
        page.x0.setValue(x)
        page.vy0.setValue(0.0)
        t = time.perf_counter()
        page.compute()                                                      # refused at once, without a long integration
        assert time.perf_counter() - t < 2.0
        assert words in page.info.text() and not page.b_open.isEnabled(), page.info.text()


def test_guess_is_corrected_while_it_is_typed_and_comes_back_with_a_session(page, window):
    from PySide6 import QtTest

    from halo.gui import session
    page.vy0.setValue(page.vy0.value() + 0.003)
    QtTest.QTest.qWait(400)
    assert page._dc["iterations"][0]["x0"][4] == page.vy0.value()
    state, guess = session.collect_page_state(page), page.guess()
    page.system.setCurrentIndex(1)
    session.apply_page_state(page, state)
    QtTest.QTest.qWait(400)
    assert page.guess() == guess and page._dc["system"] == "earth-moon" and page._dc["iterations"][0]["Th"] == guess[3]


def test_text_shows_the_numbers_of_the_iteration(page):
    from halo.gui.correction_page import sci
    s = page.newton["slider"]
    for k in range(s.maximum() + 1):
        s.setValue(k)
        text, it = page.newton["text"].source(), page._dc["iterations"][k]
        assert f"Iteration {k} of" in text and all(sci(v) in text for v in it["F"])
        if it["step"] is not None:
            assert all(sci(v) in text for v in np.ravel(it["DF"])) and all(sci(v) in text for v in it["step"])
    assert "Converged solution" in text


@pytest.mark.parametrize("family", FAMILIES)
def test_continuation_text_and_members(page, family):
    page.family.setCurrentIndex(family)
    page.tabs.setCurrentIndex(1)
    pa = page._pa
    assert pa["key"][1] == page.family.currentData() and len(pa["members"]) >= 4
    for k, q in enumerate(pa["members"]):
        page.follow["slider"].setValue(k)
        assert f"Member {k + 1} of" in page.follow["text"].source()
        assert abs(np.linalg.norm(q["tangent"]) - 1.0) < 1e-9
    a, b = pa["members"][:2]
    assert abs((b["U"] - a["U"]) @ a["tangent"] - a["step"]) < 1e-9         # the condition of the arclength


@pytest.mark.parametrize("family", FAMILIES)
def test_orbit_opens_in_periodic_orbits_with_its_family(page, window, family):
    page.family.setCurrentIndex(family)
    po = page.orbit()
    page.b_open.click()
    q = window.page["CR3BPPage"]
    assert window.current_page() is q and len(q.fam) > 15
    assert abs(q._po.jacobi - po.jacobi) < 1e-7 and abs(q._po.period - po.period) < 1e-6
    kind = page.family.currentData()
    assert q.kind.currentData().startswith("halo" if "halo" in kind else kind.rpartition("_")[2])
    assert "_" not in kind or q.point.currentText() == kind[:2]


def test_every_formula_of_the_page_can_be_typeset(page):
    from halo.gui import correction_page as cp
    from halo.gui import tex
    texts = [cp.mathematics_html()]
    for family in (0, 2):
        page.family.setCurrentIndex(family)
        page.tabs.setCurrentIndex(1)
        texts += [cp.newton_html(page._dc, k) for k in range(len(page._dc["iterations"]))]
        texts += [cp.continuation_html(page._pa, k) for k in range(3)]
        page.tabs.setCurrentIndex(0)
    for t in texts:
        assert t.count("$") % 2 == 0
        for display, inline in tex._MATH.findall(t):
            assert tex.layout(display or inline).width > 0


# ------------------------------------------------------------------ multiple shooting
def test_multiple_shooting_closes_where_one_arc_fails():
    from scipy.integrate import solve_ivp

    from halo.cr3bp_advanced import multiple_shooting_steps
    one, five = (multiple_shooting_steps("earth-moon", "L2_halo", arcs=n, error_km=620.0) for n in (1, 5))
    assert not one["converged"] and five["converged"] and len(five["iterations"]) <= 5
    a, b = one["iterations"][0], five["iterations"][0]
    assert np.allclose(a["X"][0], b["X"][0])                                  # the same first point
    assert a["growth"] > 100 * b["growth"]
    m, last = five["model"], five["iterations"][-1]
    s = solve_ivp(lambda t, y: m.f(t, y), (0, last["T"]), last["X"][0], method="DOP853", rtol=1e-13, atol=1e-13)
    assert np.abs(s.y[:, -1] - last["X"][0]).max() < 1e-7                      # one closed orbit


def test_matrix_of_multiple_shooting_and_its_shortest_step():
    from halo.cr3bp_advanced import multiple_shooting_steps
    from halo.propagate import propagate
    r = multiple_shooting_steps("earth-moon", "L1_lyapunov", arcs=3, error_km=500.0)
    it, m, n, h = r["iterations"][0], r["model"], 3, 1e-6

    def F(X, T):
        ends = np.array([propagate(m, x, 0.0, T / n, rtol=1e-13, atol=1e-13).xf for x in X])
        return (ends - np.roll(X, -1, axis=0)).ravel()
    J = np.zeros_like(it["J"])
    for k in range(6 * n):
        d = np.zeros(6 * n)
        d[k] = h
        J[:, k] = (F(it["X"] + d.reshape(n, 6), it["T"]) - F(it["X"] - d.reshape(n, 6), it["T"])) / (2 * h)
    J[:, -1] = (F(it["X"], it["T"] + h) - F(it["X"], it["T"] - h)) / (2 * h)
    assert np.abs(J - it["J"]).max() < 1e-4 * np.abs(it["J"]).max()
    D, G = it["J"], it["gaps"].ravel()
    assert np.allclose(it["step"], -D.T @ np.linalg.solve(D @ D.T, G), atol=1e-8)          # the formula of the text


def test_multiple_shooting_tab(window):
    from halo.gui.shooting_tab import shooting_html
    p = window.page["CorrectionPage"]
    window.show_page(p)
    p.system.setCurrentIndex(0)
    p.family.setCurrentIndex(1)
    p.tabs.setCurrentWidget(p.shooting)
    p.shooting.update_for_page()
    many, one = p.shooting.runs
    assert many["converged"] and "Unknowns and conditions" in p.pieces["text"].toPlainText()
    p.pieces["slider"].setValue(p.pieces["slider"].maximum())
    assert "one closed orbit" in p.pieces["text"].toPlainText()
    for theme in ("dark", "light"):
        for k in range(len(many["iterations"])):
            assert not re.search(r"\bnan\b", shooting_html(many, one, k, theme))
    p.shooting.error.setValue(0.0)
    p.shooting.compute()                                                                   # no error: nothing to correct
    p.tabs.setCurrentWidget(p.newton["widget"])
