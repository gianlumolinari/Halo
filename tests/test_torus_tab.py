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
    assert "Which torus" in text and "Newton" in text and "nan" not in t.text.source()
    t.revs.setValue(5)
    assert "5 revolutions" in t.label.text()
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
