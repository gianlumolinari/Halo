"""The pages Poincaré map and Optimising a manoeuvre."""
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def window():
    from PySide6 import QtWidgets

    from halo.gui.app import MainWindow, dark_palette
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dark_palette(app)
    w = MainWindow()
    yield w
    w.close()


def _wait(w, until, limit=60):
    from PySide6 import QtWidgets
    end = time.time() + limit
    while (w.jobs.busy or w._running is not None or not until()) and time.time() < end:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.01)
    assert until()


@pytest.fixture(scope="module")
def poincare(window):
    p = window.page["PoincarePage"]
    window.show_page(p)
    p.orbits.setValue(20)
    p.crossings.setValue(80)
    p.compute()
    _wait(window, lambda: p.map is not None and p.res is not None and p.chosen is not None)
    return p


def test_the_map_shows_the_resonant_orbits_and_their_manifolds(poincare):
    p = poincare
    assert len(p.map["regular"]) == 20 and p.map["start"][-1] == len(p.map["u"])
    kinds = [r[1] for r in p.table.as_rows()[1]]
    assert kinds == ["stable", "unstable"] and p.res["orbits"][1]["manifold"].shape[1] == 2
    assert p.chosen["resonant"] == (3, 1)
    names = [label.text for _s, label in p.plot.getPlotItem().legend.items]
    assert len(names) == len(set(names)) and "unstable manifold" in names
    assert "3:1 resonance" in p.text.source()


def test_a_click_flies_an_orbit(poincare):
    p = poincare
    p.choose(60.0, 0.485)
    assert p.chosen["resonant"] is None and "ordered" in p.hint
    assert abs(p.model().jacobi(p.chosen["x"][-1]) - p.C.value()) < 1e-9
    before = p.chosen
    p.choose(60.0, 0.9)
    assert p.chosen is before and "No motion" in p.hint
    p.table.selectRow(0)
    assert p.chosen["resonant"] == (3, 1) and p.chosen["period"] == p.res["orbits"][0]["period"]


def test_units_and_labels_follow_the_section(window, poincare):
    p = poincare
    p.section.setCurrentIndex(1)
    _wait(window, lambda: p.map["section"] == "up" and p.res["section"] == "up")
    axis = p.plot.getPlotItem().getAxis("bottom")
    assert axis.labelText == "x [LU]"
    p.section.setCurrentIndex(0)
    _wait(window, lambda: p.map["section"] == "periapsis" and p.res["section"] == "periapsis")
    window.apply_units()
    assert "longitude of the periapsis" in axis.labelText


def test_the_system_sets_a_jacobi_constant_with_an_open_way(window, poincare):
    p = poincare
    p.system.setCurrentText("jupiter-europa")
    assert p.C.value() < p._gate_values()[0] and p.gates.text().startswith("Open")
    _wait(window, lambda: p.map["system"] == "jupiter-europa" and p.res["system"] == "jupiter-europa")
    p.system.setCurrentText("earth-moon")
    _wait(window, lambda: p.map["system"] == "earth-moon")


def test_the_search_ends_in_the_nearer_valley(window):
    p = window.page["BurnSearchPage"]
    window.show_page(p)
    p._task()
    assert p.k == 0 and len(p.steps) > 5
    p.one_step()
    assert p.k == 1 and p.table.rowCount() == 2
    p.k = len(p.steps) - 1
    p.draw()
    assert "a local minimum" in p.hint
    x = p.p.state(0.1)[0]
    at = p._plane(x[None])[0]
    p.ship.setPos(*at)                                     # drag the spacecraft
    assert p.t0.value() == pytest.approx(0.1, abs=1e-3) and p.k == 0
    p.k = len(p.steps) - 1
    p.draw()
    assert "the smallest value found" in p.hint


@pytest.mark.parametrize("method", [0, 1, 2])
@pytest.mark.parametrize("free", [0, 1])
def test_every_method_and_direction_draws_and_explains_itself(window, method, free):
    p = window.page["BurnSearchPage"]
    p.mode.setCurrentIndex(free)
    p.method.setCurrentIndex(method)
    p._task()                                              # the page computes when it is first shown
    for k in (0, len(p.steps) - 1):
        p.k = k
        p.draw()
        assert "nan" not in p.text.source()
    assert np.isclose(p.steps[-1]["cost"], p.best["cost"], rtol=0.02)


def test_inputs_that_make_no_sense_are_named(window):
    p = window.page["BurnSearchPage"]
    p.target.setValue(6900)
    assert any("larger" in q for q in p.problems())
    p.target.setValue(7200)
    p.e.setValue(0.2)
    assert any("altitude" in q for q in p.problems())
    p.e.setValue(0.02)
    assert not p.problems()
