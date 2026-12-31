"""The scripts behind the "Code" button: computed on the page, run on their own, and the printed numbers compared.

The Python scripts run in every test session. The MATLAB scripts run when MATLAB is installed (marker slow).
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")


def _orbit(preset):
    def go(w):
        p = w.page["OrbitBasicsPage"]
        w.show_page(p)
        p.preset.setCurrentText(preset)
        p.update_views()
    return go


def _periodic(system, point, kind, where):
    def go(w):
        p = w.page["CR3BPPage"]
        w.show_page(p)
        p.system.setCurrentText(system)
        p.point.setCurrentText(point)
        p.kind.setCurrentText(kind)
        p.n.setValue(40)
        p.compute_family()
        p.member.setValue(int(where * (len(p.fam) - 1)))
    return go


def _into_ephemeris(system, resonance=None):
    """The ephemeris tab: of a halo orbit, or of the first resonant orbit of a system."""
    def go(w):
        if resonance is None:
            _periodic(system, "L2", "halo-S", 0.4)(w)
            p = w.page["CR3BPPage"]
            p.eph.revs.setValue(2)
            p.to_ephemeris()
            return
        p = w.page["CyclersPage"]
        w.show_page(p)
        p.system.setCurrentIndex(p.system.findData(system))
        from halo import workflows as W
        p._computed(W.cyclers_job(system=system, kind="resonant", resonances=[resonance], progress=lambda *_: None))
        p.table.selectRow(0)
        p.to_ephemeris()
    return go


def _connection(kind, a, b):
    def go(w):
        p = w.page["ConnectionsPage"]
        w.show_page(p)
        p.kind.setCurrentIndex(kind)
        p.orbit.setCurrentText(a)
        p.orbit_b.setCurrentText(b)
        p.compute()
    return go


def _body(key, design=True, rockets=False):
    def go(w):
        at = w.page["SolarSystemAtlasPage"]
        w.show_page(at)
        at.select_body(key)
        if design:
            at.open_in_designer()
            w.run_primary()
        if rockets:
            w.current_page().to_rockets()
    return go


def _page(name, row=None):
    def go(w):
        p = w.page[name]
        w.show_page(p)
        w.run_primary()
        if row is not None:
            p.table.selectRow(row)
    return go


def _correction(family, z0=None, system=0):
    def go(w):
        p = w.page["CorrectionPage"]
        w.show_page(p)
        p.system.setCurrentIndex(system)
        p.family.setCurrentIndex(family)
        p.suggest()
        if z0 is not None:
            p.z0.setValue(z0)
        p.compute()
    return go


def _shooting(family, arcs, system=0, error=None):
    def go(w):
        p = w.page["CorrectionPage"]
        w.show_page(p)
        p.system.setCurrentIndex(system)
        p.family.setCurrentIndex(family)
        p.tabs.setCurrentWidget(p.shooting)
        p.shooting.arcs.setValue(arcs)
        p.shooting.suggest()
        if error is not None:
            p.shooting.error.setValue(error)
        p.shooting.compute()
    return go


def _torus(system, point, kind, where, motion=None, method="gmos", size=None, phase=(0, 0)):
    def go(w):
        _periodic(system, point, kind, where)(w)
        p = w.page["CR3BPPage"]
        p.tabs.setCurrentWidget(p.torus_tab)
        p.torus_tab.orbit_changed()
        if motion:
            p.torus_tab.kind.setCurrentIndex(p.torus_tab.kind.findData(motion))
        p.torus_tab.method.setCurrentIndex(p.torus_tab.method.findData(method))
        if size:
            p.torus_tab.size.setValue(size)
        for w_, a in zip(p.torus_tab.angles, phase):
            w_.setValue(a)
        p.torus_tab.compute()
    return go


def _frames(key):
    def go(w):
        p = w.page["FramesPage"]
        w.show_page(p)
        p.tabs.setCurrentIndex(0)
        p.which.setCurrentIndex(p.which.findData(key))
        p.angle_rows[0][2].setValue(p.angle_rows[0][2].value() + 7.25)
    return go


def _synodic(old, new):
    def go(w):
        p = w.page["FramesPage"]
        w.show_page(p)
        p.tabs.setCurrentIndex(0)
        p.which.setCurrentIndex(p.which.findData("date"))
        p.old.setCurrentIndex(p.old.findData(old))
        p.new.setCurrentIndex(p.new.findData(new))
    return go


def _reach(target, system=0, route=0, days=None, row=0, size=None):
    def go(w):
        p = w.page["OrbitTransferPage"]
        w.show_page(p)
        p.system.setCurrentIndex(system)
        p.target.setCurrentText(target)
        if size:
            p.size.setValue(size)
        p.route.setCurrentIndex(route)
        if days:
            p.days.setValue(days)
        p.compute()
        p.table.selectRow(row % p.table.rowCount())
    return go


def _manifold(orbit, stable, way=0, system=0):
    def go(w):
        p = w.page["ManifoldStepsPage"]
        w.show_page(p)
        p.system.setCurrentIndex(system)
        p.orbit.setCurrentText(orbit)
        p.kind.setCurrentIndex(p.kind.findData(stable))
        p.way.setCurrentIndex(way)
        p.compute()
    return go


def _keeping(system, point, kind, where, monkey=dict(trials=4, sweep=False, days=60.0)):
    def go(w):
        _periodic(system, point, kind, where)(w)
        p = w.page["CR3BPPage"]
        p.tabs.setCurrentWidget(p.station_tab)
        s = p.station_tab
        s.orbit_changed()
        p.run("station_keeping_job", s.show_result, po=p.orbit(), **{**s.inputs(), **monkey})
    return go


def _own(view, at=100):
    def go(w):
        from halo.gui.own_page import EXAMPLE
        p = w.page["OwnTrajectoryPage"]
        w.show_page(p)
        p.open(EXAMPLE)
        p.view.setCurrentIndex(p.view.findData(view))
        p.slider.setValue(at)
    return go


def _assist(key, altitude=None, theta=None):
    def go(w):
        p = w.page["TransferPage"]
        w.show_page(p)
        p.tabs.setCurrentWidget(p.lesson)
        p.lesson.flyby.setCurrentIndex(p.lesson.flyby.findData(key))
        p.lesson.as_flown()
        if altitude:
            p.lesson.altitude.setValue(altitude)
            p.lesson.angle.setValue(theta)
    return go


def _poincare(section=0, resonance=1, point=None, system=None):
    def go(w):
        import time

        from PySide6 import QtWidgets
        p = w.page["PoincarePage"]
        p.orbits.setValue(10)
        p.crossings.setValue(60)
        w.show_page(p)
        if system:
            p.system.setCurrentText(system)
        p.section.setCurrentIndex(section)
        p.which.setCurrentIndex(resonance)
        p.chosen = None
        p.compute()
        end = time.time() + 60
        while (w.jobs.busy or w._running is not None or p.chosen is None or p.chosen["key"] != p.key()) and time.time() < end:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.01)
        if point:
            p.choose(*point)
    return go


def _burn(free=0, start=(0.45, 35.0), e=0.02):
    def go(w):
        p = w.page["BurnSearchPage"]
        w.show_page(p)
        p.a.setValue(9000 if e > 0.05 else 7000)
        p.target.setValue(12000 if e > 0.05 else 7200)
        p.e.setValue(e)
        p.mode.setCurrentIndex(free)
        p.t0.setValue(start[0])
        p.al0.setValue(start[1])
        p._task()
    return go


def _integrators(key, revolutions=30, evaluations=400):
    def go(w):
        p = w.page["IntegratorsPage"]
        w.show_page(p)
        p.which.setCurrentIndex(p.which.findData(key))
        p.revs.setValue(revolutions)
        p.cost.setValue(evaluations)
        p.compute()
    return go


def _paper(key):
    def go(w):
        p = w.page["PapersPage"]
        w.show_page(p)
        p.show_paper(key)
        p.compute()
    return go


def _changed(first, change):
    """A result, and then something else is chosen on the page: the code stays that of the result."""
    def go(w):
        first(w)
        change(w)
    return go


def _published_connection(w):
    p = w.page["ConnectionsPage"]
    w.show_page(p)
    p.run_klmr_preset()


def _two_systems(w):
    p = w.page["ConnectionsPage"]
    w.show_page(p)
    p.kind.setCurrentIndex(2)
    p.system.setCurrentIndex(p.system.findData("earth-moon"))
    p.system_b.setCurrentIndex(p.system_b.findData("sun-earth"))
    p.orbit.setCurrentText("L2 Lyapunov")
    p.orbit_b.setCurrentText("L2 Lyapunov")
    p.compute()


def _low_flyby(w):
    """Venus and the Earth on the way to Jupiter, with powered flybys: the turn at the Earth asks for a pass below its surface."""
    p = w.page["TransferPage"]
    w.show_page(p)
    p.tabs.setCurrentIndex(0)
    p.model.setCurrentIndex(1)
    p.configure("Jupiter", mission=0, flybys=["Venus", "Earth"], launch=(10227.0, 11322.75), tof=[(100.0, 250.0), (250.0, 450.0), (700.0, 1500.0)], arrival="Flyby")
    p.objective.setCurrentIndex(0)
    p.design()


def _launch_above_the_limit(w):
    """To Bennu with powered flybys as the model: the launch needs more than the launcher gives, and the spacecraft adds the rest."""
    _body("bennu", design=False)(w)
    p = w.page["TransferPage"]
    w.page["SolarSystemAtlasPage"].open_in_designer()
    p.model.setCurrentIndex(1)
    w.run_primary()
    assert p.selected()["nodes"][0]["dv"] > 0.1


def _hopping(planet, moon, vinf, start, target, altitude):
    def go(w):
        p = w.page["MoonToursPage"]
        w.show_page(p)
        p.planet.setCurrentText(planet)
        p.moon.setCurrentText(moon)
        p.method.setCurrentText("Resonance hopping")
        for box, v in ((p.vinf, vinf), (p.p_start, start), (p.p_target, target), (p.alt_min, altitude)):
            box.setValue(v)
        p.run()
    return go


def _cycler_in_the_ephemeris(key):
    def go(w):
        p = w.page["CyclersPage"]
        w.show_page(p)
        p.preset_cb.setCurrentIndex(p.preset_cb.findData(key))
        p.load_ross_preset()
        p.table.selectRow(0)
        p.tabs.setCurrentWidget(p.eph)
        p.to_ephemeris()
    return go


CASES = {
    "low_flyby": _low_flyby,
    "launch_above_the_limit": _launch_above_the_limit,
    "connection_published": _published_connection,
    "connection_other_size_chosen": _changed(_connection(0, "L1 Lyapunov", "L2 Lyapunov"), lambda w: w.page["ConnectionsPage"].size.setValue(35)),
    "hopping_ganymede": _hopping("Jupiter", "Ganymede", 6.0, 50.0, 10.0, 200.0),
    "hopping_other_speed_chosen": _changed(_hopping("Jupiter", "Europa", 3.5, 5.0, 20.0, 100.0), lambda w: w.page["MoonToursPage"].vinf.setValue(0.3)),
    "cycler_in_the_ephemeris": _cycler_in_the_ephemeris("ross_31"),
    "charon_in_the_ephemeris": _cycler_in_the_ephemeris("k1k2:pluto-charon:2:2"),
    "atlas_charon": _body("charon", design=False),
    "orbit_geo": _orbit("GEO"),
    "orbit_sso": _orbit("Sun-synchronous 700 km"),
    "halo": _periodic("earth-moon", "L2", "halo-S", 0.6),
    "lyapunov": _periodic("earth-moon", "L1", "lyapunov", 0.3),
    "vertical": _periodic("earth-moon", "L1", "vertical", 0.4),
    "dro": _periodic("earth-moon", "L1", "dro", 0.5),
    "sun_earth_halo": _periodic("sun-earth", "L1", "halo-N", 0.4),
    "heteroclinic": _connection(0, "L1 Lyapunov", "L2 Lyapunov"),
    "homoclinic": _connection(1, "L1 Lyapunov", "L1 Lyapunov"),
    "halo_to_halo": _connection(0, "L1 halo (north)", "L2 halo (north)"),
    "cycler": _page("CyclersPage", 0),
    "fidelity": _page("ModelFidelityPage"),
    "halo_in_the_ephemeris": _into_ephemeris("earth-moon"),
    "europa_in_the_ephemeris": _into_ephemeris("jupiter-europa", (2, 1)),
    "earth_in_the_ephemeris": _into_ephemeris("sun-earth", (2, 1)),
    "mars": _body("mars"),
    "bennu": _body("bennu"),
    "halley": _body("halley"),
    "jupiter": _body("jupiter"),
    "to_the_moon": _body("moon"),
    "europa": _body("europa"),
    "rockets_for_mars": _body("mars", rockets=True),
    "atlas_mars": _body("mars", design=False),
    "atlas_europa": _body("europa", design=False),
    "correction_halo": _correction(1),
    "shooting_halo": _shooting(1, 5),
    "shooting_sun_earth": _shooting(0, 7, 1),
    "shooting_exact_guess": _shooting(1, 4, error=0.0),
    "torus_halo": _torus("earth-moon", "L2", "halo-S", 0.6),
    "torus_halo_surface": _torus("earth-moon", "L2", "halo-S", 0.6, None, "surface"),
    "torus_dro": _torus("earth-moon", "L2", "dro", 0.5, "vertical"),
    "torus_halo_large": _torus("earth-moon", "L1", "halo-S", 0.55, None, "gmos", 8000),
    "torus_halo_phased": _torus("earth-moon", "L1", "halo-S", 0.55, None, "phased", 6000, (60, 145)),
    "torus_halo_phased_l2": _torus("earth-moon", "L2", "halo-S", 0.6, None, "phased"),
    "torus_dro_phased": _torus("earth-moon", "L2", "dro", 0.5, "vertical", "phased", None, (210, 300)),
    "correction_lyapunov": _correction(2),
    "correction_dro": _correction(4),
    "correction_own_guess": _correction(0, z0=0.02),
    "correction_sun_earth": _correction(0, system=1),
    **{f"frames_{k}": _frames(k) for k in ("perifocal", "ecliptic", "earthfixed", "enu", "rotating", "em_se", "euler")},
    "frames_em_to_se": _synodic("EM", "SE"),
    "frames_ecliptic_to_em": _synodic("ECLIPJ2000/EARTH", "EM"),
    "frames_se_to_j2000": _synodic("SE*", "J2000/EARTH"),
    "frames_j2000_to_ecliptic": _synodic("J2000/EARTH", "ECLIPJ2000/SUN"),
    "reach_nrho": _reach("NRHO in 9:2 resonance (south)", days=8.0),
    "reach_halo_by_manifold": _reach("L1 halo (south)", days=25.0, row=-1),
    "reach_dro_past_the_moon": _reach("Distant retrograde", route=1, days=7.0),
    "reach_sun_earth": _reach("L1 halo (north)", system=1, row=-1),
    "manifold_unstable": _manifold("L1 Lyapunov", False),
    "manifold_stable_halo": _manifold("L2 halo (north)", True),
    "manifold_outside": _manifold("L2 Lyapunov", False, way=1),
    "manifold_sun_earth": _manifold("L1 halo (north)", True, system=1, way=1),
    "keeping_halo": _keeping("earth-moon", "L2", "halo-S", 0.3),
    "keeping_nrho": _keeping("earth-moon", "L2", "halo-S", 1.0),
    "own_to_moon": _own("J2000/MOON"),
    "own_to_earth_moon": _own("EM", 170),
    "integrators_asteroid": _integrators("hilda"),
    "poincare_3_1": _poincare(),
    "poincare_2_1_line": _poincare(1, 0),
    "poincare_point": _poincare(0, 1, (20.0, 0.62)),
    "poincare_other_resonance_chosen": _changed(_poincare(0, 1), lambda w: w.page["PoincarePage"].which.setCurrentIndex(w.page["PoincarePage"].which.count() - 1)),
    "poincare_down_europa": _poincare(2, 3, None, "jupiter-europa"),
    "burn_esa": _burn(),
    "burn_free": _burn(1),
    "burn_eccentric": _burn(1, (0.3, -50.0), 0.25),
    "integrators_two_bodies": _integrators("kepler"),
    "integrators_dro": _integrators("dro", 50),
    "integrators_uneven_steps": _integrators("kepler", 30, 402),
    "assist_voyager": _assist("voyager2-jupiter"),
    "assist_solar_orbiter": _assist("solo-venus"),
    "assist_own_aim": _assist("galileo-earth", 2500.0, 40.0),
    **{f"paper_{k}": _paper(k) for k in ("klmr", "ross", "campagnola", "zimovan", "broucke")},
}


def _code(window, name):
    from halo.gui.code_export import code_for
    CASES[name](window)
    c = code_for(window.current_page())
    assert c.python and c.matlab and c.expect
    return c


def _compare(c, printed, all_of_them=True):
    got = {}
    for m in re.finditer(r"^(\w+) = (\S+)$", printed, re.M):
        got.setdefault(m[1], float(m[2]))
    for k, (v, tol) in c.expect.items():
        if not all_of_them and k not in got:
            continue
        assert k in got, (k, printed[-800:])
        assert abs(got[k] - v) <= tol, (k, got[k], v, tol)


@pytest.mark.parametrize("name", CASES)
def test_python_script_gives_the_values_of_the_page(window, tmp_path, name):
    c = _code(window, name)
    f = tmp_path / "script.py"
    f.write_text(c.python, encoding="utf-8")
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, encoding="utf-8", env=env, cwd=tmp_path, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    _compare(c, r.stdout)


@pytest.mark.parametrize("name", ["halo", "heteroclinic", "low_flyby", "connection_published", "connection_other_size_chosen", "hopping_other_speed_chosen", "cycler_in_the_ephemeris", "charon_in_the_ephemeris", "atlas_charon", "shooting_exact_guess",
                                  "poincare_other_resonance_chosen", "cycler", "fidelity", "halo_in_the_ephemeris", "europa_in_the_ephemeris", "mars", "to_the_moon", "europa", "rockets_for_mars", "atlas_mars",
                                  "correction_halo", "shooting_halo", "torus_halo", "torus_halo_large", "torus_halo_surface", "torus_halo_phased", "torus_dro_phased", "frames_perifocal", "frames_euler", "frames_em_se", "frames_em_to_se", "reach_halo_by_manifold", "manifold_outside", "keeping_halo", "own_to_earth_moon", "assist_own_aim", "integrators_asteroid", "poincare_3_1", "burn_esa", "paper_klmr", "paper_ross", "paper_campagnola"])
def test_halo_script_runs(window, tmp_path, name):
    c = _code(window, name)
    if not c.halo:
        pytest.skip("this page has no library version")
    f = tmp_path / "script.py"
    f.write_text(c.halo, encoding="utf-8")
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}, cwd=tmp_path, timeout=200)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.strip()
    _compare(c, r.stdout, all_of_them=False)


def _matlab():
    m = shutil.which("matlab")
    return m or next((str(p) for p in sorted(Path("/Applications").glob("MATLAB_R*.app/bin/matlab"), reverse=True)), None)


def _mice():
    """The folder of Mice, SPICE for MATLAB (variable MICE, or a copy in Downloads)."""
    return next((str(p) for p in (Path(os.environ.get("MICE", "/none")), Path.home() / "Downloads/mice") if (p / "src/mice").is_dir()), None)


@pytest.mark.slow
@pytest.mark.skipif(_matlab() is None, reason="MATLAB is not installed")
@pytest.mark.parametrize("part", range(6))
def test_matlab_scripts_give_the_values_of_the_page(window, tmp_path, part):
    """A sixth of the scripts in one MATLAB session, each in its own workspace."""
    mice = _mice()
    codes = {n: _code(window, n) for n in list(CASES)[part::6] if mice or "ephemeris" not in n}
    (tmp_path / "runone.m").write_text(
        "function s = runone(f)\ntry\n  s = evalc('run(f)');\ncatch e\n  s = ['CRASH ' e.message];\nend\nend\n", encoding="utf-8")
    body = "set(0,'DefaultFigureVisible','off');\n"
    for n, c in codes.items():
        (tmp_path / f"case_{n}.m").write_text(c.matlab.replace("'mice/", f"'{mice}/"), encoding="utf-8")
        body += f"s = runone('case_{n}.m'); f = fopen('{n}.out','w'); fprintf(f,'%s',s); fclose(f); close all\n"
    (tmp_path / "all_cases.m").write_text(body, encoding="utf-8")
    r = subprocess.run([_matlab(), "-batch", "all_cases"], capture_output=True, text=True, cwd=tmp_path, timeout=900)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-500:]
    for n, c in codes.items():
        out = (tmp_path / f"{n}.out").read_text(encoding="utf-8")
        assert not out.startswith("CRASH"), (n, out[:300])
        _compare(c, out)


def test_the_library_script_repeats_the_search_that_was_made(window, tmp_path):
    """The published example is not made from the fields of the page, and a connection of two systems has a record of its own."""
    from halo.gui.code_export import code_for
    p = window.page["ConnectionsPage"]
    for case, want in ((_published_connection, lambda: [c.tof * p._last_res["model"].tstar / 86400 for c in p._last_res["res"]["connections"]]),
                       (_two_systems, lambda: [(p._last_res["res"]["tof_a"] + p._last_res["res"]["tof_b"]) / 86400])):
        case(window)
        f = tmp_path / "script.py"
        f.write_text(code_for(p).halo, encoding="utf-8")
        r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, encoding="utf-8", cwd=tmp_path, timeout=200)
        assert r.returncode == 0, r.stderr[-1500:]
        days = [float(q) for q in re.findall(r"^([\d.]+) days", r.stdout, re.M)]
        assert days == pytest.approx(want(), abs=2e-3) and days


def test_the_dialog_shows_the_versions(window):
    from halo.gui.code_export import show_code_export_dialog
    CASES["orbit_geo"](window)
    d = show_code_export_dialog(window, window.current_page())
    assert d is not None
    assert [d.tabs.tabText(i) for i in range(d.tabs.count())] == ["Python", "MATLAB", "Python with Halo", "NASA GMAT", "Python, whole page"]
    d.close()


def test_a_page_without_a_result_says_what_to_do(window):
    from halo.gui.code_export import NothingToShow, code_for
    window.show_page(window.page["TransferPage"])
    with pytest.raises(NothingToShow):
        code_for(window.current_page())
