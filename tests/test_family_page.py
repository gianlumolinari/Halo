"""The families of the page Periodic orbits: the selector by libration point, the names, the theory of each family and the layout."""
import pytest

pytest.importorskip("PySide6")

from halo import special_orbits as SO  # noqa: E402
from halo import workflows as S  # noqa: E402


@pytest.fixture
def page(window):
    p = window.page["CR3BPPage"]
    window.show_page(p)
    p.choose("earth-moon", "L1", "lyapunov")
    return p


def offered(p):
    return [p.kind.itemData(i) for i in range(p.kind.count())]


def test_selector_follows_the_libration_point(page):
    for system in ("earth-moon", "jupiter-europa"):
        page.system.setCurrentText(system)
        assert [page.point.itemText(i) for i in range(page.point.count())] == S.family_places(system)
        for place in S.family_places(system):
            page.point.setCurrentText(place)
            assert offered(page) == list(S.family_choices(system, place))
            assert [page.kind.itemText(i) for i in range(page.kind.count())] == list(S.family_choices(system, place).values())
    page.choose("earth-moon", "L1", "lyapunov")
    assert not {"short4", "long4", "axial4", "vertical4", "butterfly", "dro"} & set(offered(page))


def test_the_kind_of_family_stays_when_the_point_changes(page):
    page.choose("earth-moon", "L1", "halo-S")
    page.point.setCurrentText("L2")
    assert page.kind.currentData() == "halo-S"
    page.choose("earth-moon", "L1", "axial1")
    page.point.setCurrentText("L3")
    assert page.kind.currentData() == "axial3"
    page.choose("earth-moon", "Moon", "dro")
    page.system.setCurrentText("jupiter-europa")
    assert page.point.currentText() == "Europa" and page.kind.currentData() == "dro"


@pytest.mark.parametrize("text, point, key", [("dro", "Moon", "dro"), ("halo-S", "L2", "halo-S"), ("Butterfly", "L2", "butterfly"),
                                              ("Vertical, L4", "L4", "vertical4"), ("Cage, six turns", "Moon", "p6dro")])
def test_a_session_of_an_earlier_version_finds_its_family(page, text, point, key):
    from halo.gui import session
    page.choose("earth-moon", "L2", "lyapunov")
    session._set(page.kind, {"index": 99, "text": text})
    assert (page.point.currentText(), page.kind.currentData()) == (point, key)


def test_a_family_that_no_longer_exists_changes_nothing(page):
    from halo.gui import session
    session._set(page.kind, {"index": 3, "text": "Crown"})
    assert (page.point.currentText(), page.kind.currentData()) == ("L1", "lyapunov")


def test_theory_of_every_family(page):
    """Each text names its sources, has no number left undefined, and every formula in it can be typeset."""
    from halo.gui import tex
    from halo.gui.family_theory import family_html
    made = []
    for system in ("earth-moon", "sun-earth"):
        seen = set()
        for place in S.family_places(system):
            for key in S.family_choices(system, place):
                h = family_html(system, place, key)
                assert "Sources: " in h and "nan" not in h and h not in seen, (place, key)
                seen.add(h)
                tex.typeset(h, lambda *a: made.append(a) or f"f{len(made)}", 400)
                assert h.count("$$") % 2 == 0
    assert len(made) > 150
    for key in ("quasihalo", "lissajous1", "lissajous2"):
        assert "Gómez" in family_html("earth-moon", SO.entry(key)["point"], key)


def test_theory_follows_the_selected_family(page):
    page.choose("earth-moon", "L2", "butterfly")
    page.tabs.setCurrentWidget(page.scene)
    t = page.current_live()
    assert t is page.family_text and t.title.endswith("L2 butterfly (P2HO1)") and "period-doubling" in t.source()
    page.choose("earth-moon", "L4", "long4")
    assert t.title.endswith("L4 long-period") and "quadrupling" in t.source()
    page.tabs.setCurrentWidget(page.special_tab)
    page.special_tab.show_family("lissajous1")
    assert page.current_live() is page.stored_text and page.stored_text.title.endswith("L1 Lissajous")
    page.tabs.setCurrentWidget(page.torus_tab)
    assert page.current_live() not in (page.family_text, page.stored_text)
    assert page.tabs.tabText(page.tabs.indexOf(page.torus_tab)) == "Quasi-periodic orbits"


def test_halo_from_the_bifurcation_changes_the_theory(page):
    page.n.setValue(40)
    page.compute_family()
    page.continue_halo("S")
    assert page.kind.currentData() == "halo-S" and "southern" in page.family_text.title


@pytest.mark.parametrize("key", SO.names(periodic=True))
def test_every_stored_family_opens_from_more_families(page, key):
    page.special_tab.show_family(key)
    page.special_tab.slider.setValue(3)
    page.special_tab.b_open.click()
    page.win.flush()
    assert (page.point.currentText(), page.kind.currentData()) == (SO.entry(key)["point"], key)
    assert page.fam is not None and page.member.value() == 3


def test_legend_and_results_do_not_overlap_in_a_narrow_window(page, window):
    size = window.size()
    try:
        window.resize(1000, 760)
        page.choose("earth-moon", "L2", "halo-S")
        page.n.setValue(20)
        page.compute_family()
        page.forbidden.setChecked(True)
        page.tabs.setCurrentWidget(page.scene)
        page.stage.arrange()
        s, facts = page.scene, page.stage.facts
        legend = s._legend.geometry().translated(s.mapTo(page.stage, s.rect().topLeft()))
        assert not legend.intersects(facts.geometry())
        assert legend.right() <= page.stage.width() and s.free_size()[0] > 250
    finally:
        page.forbidden.setChecked(False)
        window.resize(size)
