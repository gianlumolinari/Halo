"""Cyclers in the real ephemeris, the zero-velocity surface, the live Solar System and the layout of the pages."""
import numpy as np
import pytest

from halo import constants as C
from halo import cr3bp, spice
from halo import workflows as S


def test_cycler_is_continuous_in_space_and_time():
    h = S.ross_benchmarks_job(classes=[(1, 1)], progress=lambda *_: None)["hits"][0]
    r = S.cycler_ephemeris_job(h.model, h.state, h.period, "earth-moon", dates=4, progress=lambda *_: None)
    good = [t for t in r["trials"] if t["ok"]]
    assert r["ok"] and good
    assert all(t["gap_km"] < 1e-3 and t["gap_s"] < 1e-3 and min(t["altitude_km"]) > 0 for t in good)
    assert r["days"] == pytest.approx(3 * h.period * h.model.tstar / 86400, rel=0.02)
    assert r["max_dev_km"] < 80_000


def test_one_integration_follows_the_cycler():
    """The whole path in one integration from its first state, without the patch points."""
    from halo.models import EphemerisNBody
    from halo.propagate import propagate
    h = S.ross_benchmarks_job(classes=[(1, 1)], progress=lambda *_: None)["hits"][0]
    m = h.model
    r = S.cycler_ephemeris_job(m, h.state, h.period, "earth-moon", dates=4, progress=lambda *_: None)
    eph = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), et_ref=r["et0"], lstar=m.lstar, span=(-5.0, r["days"] + 5))
    x0 = np.r_[r["x0"][:3] / eph.lstar, r["x0"][3:] / (eph.lstar / eph.tstar)]
    T = h.period * m.tstar / eph.tstar
    s = propagate(eph, x0, 0.0, T, t_eval=np.linspace(0, T, 200))
    from halo.shooting import ephemeris_to_synodic
    X = ephemeris_to_synodic(eph, s.x, s.t, "EARTH", "MOON")
    gap = [np.min(np.linalg.norm(r["synodic"][:, :3] - q[:3], axis=1)) for q in X]
    assert max(gap) * m.lstar < 0.02 * m.lstar             # the samples of the path are about this far apart


def test_zero_velocity_surface():
    m = S.cr3bp_model("earth-moon")
    for C in (3.21, 3.18, 3.15, 3.0):                       # closed at L1, open at L1, open at L2, open at L3
        q = cr3bp.zero_velocity_surface(m, C)
        V = q["vertices"]
        r1 = np.linalg.norm(V - [-m.mu, 0, 0], axis=1)
        r2 = np.linalg.norm(V - [1 - m.mu, 0, 0], axis=1)
        J = V[:, 0] ** 2 + V[:, 1] ** 2 + 2 * (1 - m.mu) / r1 + 2 * m.mu / r2
        assert len(q["faces"]) > 500 and q["faces"].max() < len(V)
        assert np.abs(J - C).max() < 1e-9                   # every vertex is on the surface
        end, pole = V[:, 2].max(), V[r1 < 0.8, 2].max()     # both halves; the wall reaches past the surface around the Earth
        assert np.isclose(V[:, 2].min(), -end) and end > 1.05 * pole
        half = cr3bp.zero_velocity_surface(m, C, both=False)["vertices"]
        assert half[:, 2].max() < 1e-9 and 2 * len(half) == len(V)
        P = q["plane_vertices"]
        inside = P[q["plane_faces"]].mean(1)                # the middle of each triangle of the plane part cannot be reached
        J = (inside[:, 0] ** 2 + inside[:, 1] ** 2 + 2 * (1 - m.mu) / np.linalg.norm(inside - [-m.mu, 0, 0], axis=1)
             + 2 * m.mu / np.linalg.norm(inside - [1 - m.mu, 0, 0], axis=1))
        assert (J < C + 1e-3).mean() > 0.99
        # one mesh without seams: an edge that belongs to one triangle only lies in the plane or on an end of the outer wall
        F = q["faces"]
        e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        e, times = np.unique(e, axis=0, return_counts=True)
        z = V[e[times == 1].ravel(), 2]
        assert times.max() == 2 and (np.isclose(z, 0.0, atol=1e-12) | np.isclose(np.abs(z), end, atol=1e-9)).all()
    assert cr3bp.zero_velocity_surface(m, 2.5)["plane_faces"] is None              # the whole plane is open


@pytest.fixture(scope="module")
def window():
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets
    from halo.gui import app as A
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    A.dark_palette(app)
    w = A.MainWindow()
    w.run = lambda name, on_done, guard=None, **kw: on_done(getattr(S, name)(**kw, progress=lambda *_: None))
    w.resize(1400, 860)
    w.show()
    app.processEvents()
    yield w
    w.hide()


def test_live_system_positions(window):
    p = window.page["SolarSystemAtlasPage"]
    window.show_page(p)
    p.select_body("mars")
    p.tabs.setCurrentWidget(p.sky)
    p.sky.go(9000.0)
    x = spice.state("MARS BARYCENTER", spice.mjd2000_to_et(9000.0), "SUN", "ECLIPJ2000").ravel()
    e = spice.state("EARTH", spice.mjd2000_to_et(9000.0), "SUN", "ECLIPJ2000").ravel()
    rows = dict(p.sky.rows())
    assert rows["Body"] == "Mars"
    assert rows["From the Sun"] == f"{np.linalg.norm(x[:3]) / C.AU:.4f} au"
    assert rows["From the Earth"] == f"{np.linalg.norm(x[:3] - e[:3]) / C.AU:.4f} au"
    assert p.result_rows() == p.sky.rows()
    p.select_body("moon")
    assert 356_000 < float(dict(p.sky.rows())["From the Earth"].split()[0].replace(",", "")) < 407_000
    p.sky.go(1e9)                                           # stays inside DE440
    assert p.sky.mjd < 55_000


def test_time_runs_at_the_chosen_speed(window):
    import time
    from PySide6 import QtWidgets
    sky = window.page["SolarSystemAtlasPage"].sky
    sky.go(9000.0)
    sky.speed.setCurrentIndex(3)                            # 10 days per second
    t0 = time.monotonic()
    sky.toggle()
    while time.monotonic() - t0 < 1.0:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.01)
    sky.stop()
    assert sky.mjd - 9000.0 == pytest.approx(10 * (time.monotonic() - t0), abs=3.0)


def test_inputs_float_over_3d_and_stand_beside_plots(window):
    from PySide6 import QtWidgets
    p = window.page["CR3BPPage"]
    window.show_page(p)
    p.n.setValue(20)
    p.compute_family()
    p.tabs.setCurrentWidget(p.scene)
    p.stage.arrange()
    QtWidgets.QApplication.processEvents()
    st = p.stage
    assert st.right.geometry() == st.rect()
    assert p.scene.insets[0] > st.card.width() and p.scene.insets[2] > st.facts.width()
    assert not st.facts.isHidden() and not st.facts.geometry().intersects(st.card.geometry())
    assert dict(p.result_rows())["Jacobi constant"] == f"{p.orbit().jacobi:.6f}"
    p.tabs.setCurrentWidget(p.top)
    st.arrange()
    QtWidgets.QApplication.processEvents()
    assert p.top.mapTo(st, p.top.rect().topLeft()).x() >= st.card.geometry().right()
    p.forbidden.setChecked(True)
    assert p._zvs and all(q in p.scene.items for q in p._zvs)
    p.forbidden.setChecked(False)
    assert p._zvs == []


def test_centre_of_the_scene_is_in_the_free_part():
    pytest.importorskip("PySide6")
    from PySide6 import QtGui, QtWidgets
    from halo.gui.views import Scene3D
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    s = Scene3D()
    s.resize(1000, 600)
    s.set_insets(300, 0, 100, 60)
    v = (0, 0, s.width(), s.height())
    q = (s.projectionMatrix(v, v) * s.viewMatrix()).map(QtGui.QVector4D(*s.opts["center"], 1.0))
    x, y = (q.x() / q.w() * 0.5 + 0.5) * 1000, (0.5 - q.y() / q.w() * 0.5) * 600
    assert x == pytest.approx(600, abs=1) and y == pytest.approx(270, abs=1)


def test_find_the_flybys_fills_the_form(window):
    from halo import route
    p = window.page["TransferPage"]
    window.show_page(p)
    p.open_target(route.to_body("jupiter"))
    p.flybys.clear()
    keep = S.star_search_job
    S.star_search_job = lambda star, bodies, progress=print: keep(star, bodies, refine=2, hops=5, progress=progress)
    try:
        p.find_flybys()
    finally:
        S.star_search_job = keep
    sol = p.result["solutions"][0]
    assert p.result["mode"] == "star" and p.sequence() == list(sol["sequence"]) and len(sol["sequence"]) > 2
    assert p.make_spec().guess == sol["spec"].guess and p.spec is sol["spec"]


def test_controls_that_do_not_fit_go_behind_view():
    pytest.importorskip("PySide6")
    from PySide6 import QtCore, QtWidgets
    from halo.gui.stage import TimeBar
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    host = QtWidgets.QWidget()
    a, b = QtWidgets.QCheckBox("Turns by itself"), QtWidgets.QCheckBox("Compared with the Earth")
    bar = TimeBar(host, [(QtWidgets.QSlider(QtCore.Qt.Horizontal), 1), (a, 0), (b, 0)], [])
    order = [bar.layout().itemAt(i).widget() for i in range(4)]
    bar.place(0, 0, 900, 400)
    assert bar.b_more.isHidden() and b.parent() is bar
    bar.place(0, 0, 330, 400)
    assert not bar.b_more.isHidden() and b.parent() is bar.more
    bar.place(0, 0, 900, 400)
    assert [bar.layout().itemAt(i).widget() for i in range(4)] == order and bar.b_more.isHidden()


def test_a_tab_with_its_own_values_has_no_results_card(window):
    """The card shows the result of the page; it would cover a tab that is about another orbit or tour."""
    from PySide6 import QtWidgets
    orbits, tours = window.page["CR3BPPage"], window.page["MoonToursPage"]
    window.show_page(tours)
    tours.kpis.set_metrics([("Flybys", "3")])
    for p, tab in ((orbits, orbits.special_tab), (tours, tours.encounters)):
        window.show_page(p)
        p.tabs.setCurrentWidget(tab)
        p.stage.arrange()
        QtWidgets.QApplication.processEvents()
        assert p.stage.facts.isHidden() and p.result_rows() == []
        p.tabs.setCurrentIndex(0)
        p.stage.arrange()
        assert not p.stage.facts.isHidden()
