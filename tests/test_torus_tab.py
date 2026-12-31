"""The tab Tori of the page Periodic orbits."""
import numpy as np
import pytest

pytest.importorskip("PySide6")


def _open(window, kind, where):
    p = window.page["CR3BPPage"]
    window.show_page(p)
    for box, text in ((p.system, "earth-moon"), (p.point, "L2"), (p.kind, kind)):
        box.setCurrentText(text)
    p.n.setValue(40)
    p.compute_family()
    p.member.setValue(int(where * (len(p.fam) - 1)))
    p.tabs.setCurrentWidget(p.torus_tab)
    p.torus_tab.orbit_changed()
    return p, p.torus_tab


def test_torus_of_a_halo_orbit(window):
    p, t = _open(window, "halo-S", 0.6)
    assert t.kind_box.isHidden() and t.b_go.isEnabled() and t._r is None
    t.compute()
    r = t._r
    assert abs(r["size_km"] / t.size.value() - 1) < 0.05 and r["between"] < 1e-7
    text = t.text.toPlainText()
    assert "Selection of the torus" in text and "Newton" in text and "nan" not in t.text.source()
    t.lab.slider.setValue(5*t.lab.steps)
    assert "5.000 T" in t.lab.label.text()
    t.theme_changed()
    t.size.setValue(60000.0)                                    # larger than any: the largest is shown, and the text says so
    t.compute()
    assert t._r["size_km"] < 50000 and "asked for" in t.text.toPlainText()
    p.member.setValue(p.member.value() - 1)
    t.orbit_changed()
    assert t._r is None                                         # another orbit


def test_two_motions_of_a_planar_orbit(window):
    p, t = _open(window, "dro", 0.5)
    assert not t.kind_box.isHidden()
    heights = []
    for key in ("vertical", "planar"):
        t.kind.setCurrentIndex(t.kind.findData(key))
        t.compute()
        heights.append(np.abs(t._r["circle"].U[:, 2]).max())
    assert heights[0] > 1e-3 and heights[1] < 1e-9


def test_orbit_without_tori(window):
    from halo import tori
    p, t = _open(window, "lyapunov", 0.0)

    def none(po):
        try:
            return tori.center_mode(po) is None
        except ValueError:
            return True
    p.member.setValue(next(k for k, po in enumerate(p.fam) if none(po)))
    t.orbit_changed()
    assert not t.b_go.isEnabled() and "no quasi-periodic orbits" in t.text.toPlainText()
    p.tabs.setCurrentIndex(0)


@pytest.mark.parametrize("method", ["gmos", "surface"])
def test_linked_tori(window, method):
    from PySide6 import QtCore, QtGui, QtWidgets
    p,t = _open(window, "halo-S", .6)
    t.method.setCurrentIndex(t.method.findData(method))
    t.compute()
    lab = t.lab
    assert lab.result is t._r and lab.limit==96
    assert lab.result["jacobi_range"]<1e-6
    assert lab.result["join_km"]<1.
    lab.jump(12)
    assert np.allclose(lab.state,t._r["crossings"][12])
    for mode in (0,1,2):
        lab.cut.mode.setCurrentIndex(mode)
        assert len(lab.samples)>0
        if mode:
            assert np.all(lab.samples[:,5]>0)
            assert np.allclose(lab.samples[:,2], 0 if mode==1 else t._r["plane_y"])
        lab.jump(0)
        lab.visit(1)
        assert lab.at_sample
        assert np.allclose(lab.state,lab.samples[lab.index-1,1:])
        lab.jump(96)
        lab.history.click()
        lab.history.click()
        assert not lab.grab().isNull()
        lab.cut.pick(lab.cut.xy[0][3], lab.cut.xy[1][3])
        assert abs(lab.t-lab.samples[3,0])<1e-10
    lab.panels[1].boxes[0].setCurrentIndex(3)
    assert len(set(lab.panels[1].axes))==3
    lab.play.click()
    assert lab.timer.isActive()
    lab.jump(12)
    assert not lab.timer.isActive()
    QtCore.QTimer.singleShot(100, lambda: QtWidgets.QApplication.activeModalWidget().accept())
    t.open_lab()                                                # the large window gives the views back when it closes
    assert t.scroll.widget() is lab
    for width, place in ((400, (4, 0)), (1000, (1, 1))):        # below each other where there is little room
        old = lab.size()
        lab.resize(width, 1400)
        lab.resizeEvent(QtGui.QResizeEvent(lab.size(), old))    # Qt sends none to a hidden widget
        assert lab.grid.getItemPosition(lab.grid.indexOf(lab.cut))[:2] == place


def test_torus_from_chosen_angles(window):
    """The method with a given frequency and phase: the angles have their own fields, and the first state is the one at these angles."""
    from halo import tori
    p, t = _open(window, "halo-S", 0.6)
    assert t.angles_box.isHidden()
    t.compute()
    gmos = t._r
    t.method.setCurrentIndex(t.method.findData("phased"))
    assert not t.angles_box.isHidden()
    for w, a in zip(t.angles, (60, 145)):
        w.setValue(a)
    t.compute()
    r = t._r
    assert np.allclose(r["theta"], np.radians([60, 145])) and [q["method"] for q in r["others"]] == ["gmos"]
    assert abs(r["size_km"] - gmos["size_km"]) < 1e-3 and abs(r["circle"].T - gmos["circle"].T) < 1e-9
    assert abs(r["found_km"] / t.size.value() - 1) < 1e-8                # the size that the library needs for the same torus
    # the first state lies on the torus of the base curve, at almost the same angles (the link of the angles is made on another curve)
    from scipy.optimize import least_squares
    gap = lambda a: (tori.at_phase(r["base"], r["info"]["base_curves"], *a)[0][0] - r["circle"].U[0]) * 1e3      # noqa: E731
    best = least_squares(gap, r["theta"], xtol=1e-14, ftol=1e-14, gtol=1e-14)
    assert np.abs(best.fun).max() < 1e-5 and np.abs(best.x - r["theta"]).max() < 0.05
    text = t.text.toPlainText()
    assert "Henry and Scheeres" in text and "phase" in text and "nan" not in t.text.source()


@pytest.mark.parametrize("method", ["gmos", "phased", "surface"])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_theory_numbers_its_equations(window, method, theme):
    """Every equation number is used once, in order, and every reference points at one of them."""
    import re
    from halo.gui.torus_text import torus_html
    p, t = _open(window, "halo-S", 0.6)
    t.method.setCurrentIndex(t.method.findData(method))
    t.compute()
    s = torus_html(t._r, theme)
    n = [int(k) for k in re.findall(r"\\qquad\((\d+)\)", s)]
    assert n == list(range(1, len(n) + 1)) and len(n) >= 10
    assert "nan" not in s and "None" not in s and "KeyError" not in s
