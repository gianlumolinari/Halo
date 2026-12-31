"""The background text of every page, the coloured crossings of the Poincaré map, and the ephemeris view of the cyclers."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from halo.gui.background import BACKGROUND  # noqa: E402


def test_every_page_says_what_it_shows(window):
    from halo.gui.theory import THEORY
    assert set(BACKGROUND) >= set(THEORY)
    for name in BACKGROUND:
        p = window.page[name]
        assert p.form.indexOf(p.background_box) in (1, 2, 3) and p.background.text()
        assert not p.background_box.isHidden() and len(p.background.text()) < 480


def test_crossings_have_the_colours_of_the_path(window):
    p = window.page["PoincarePage"]
    window.show_page(p)
    p.compute()
    assert p.chosen["resonant"] and len(p.chosen["at"]) == len(p._marks) == 3
    c = p.chosen
    for k, t in enumerate(c["at"]):                       # the marked place of the path gives the marked point of the map
        from halo import poincare as P
        x = np.array([np.interp(t, c["t"], c["x"][:, j]) for j in range(6)])
        u, v = P.coordinates(p.model(), p.section.currentData(), x)
        assert abs((u - c["u"][k] + 180) % 360 - 180) < 0.5 and abs(v - c["v"][k]) < 0.01


def test_real_ephemeris_in_two_frames_and_every_system(window):
    from halo.ephemeris_system import SYSTEMS
    from halo.gui.common import SYSTEMS as ALL
    assert set(SYSTEMS) == set(ALL)
    p = window.page["CyclersPage"]
    window.show_page(p)
    p.load_ross_preset()
    p.table.selectRow(3)
    p.player.mode.setCurrentIndex(2)                       # a stable orbit: a message instead of manifolds
    assert "stable" in p.player._notice.text() and p.player.flow is None
    p.to_ephemeris()
    r = p.eph.r
    assert r["ok"] and r["gap_km"] < 1e-3 and p.tabs.shown() is p.eph
    assert p.background_box.isHidden() and not p.eph.group.isHidden()
    assert "multiple shooting" in p.eph.text.toPlainText().lower()
    for k in (1, 0):
        p.eph.frame.setCurrentIndex(k)
        assert len(p.eph.t) == len(r["t"])
    p.tabs.setCurrentWidget(p.player)
    assert not p.background_box.isHidden() and p.eph.group.isHidden()
