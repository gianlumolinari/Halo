"""Bundled data: shapes, textures, bodies, rockets, spacecraft models, mission trajectories, special orbits."""
from pathlib import Path

import numpy as np
import pytest

from halo import cr3bp, proximity
from halo import cr3bp_advanced as CA
from halo import launch_vehicles as LV
from halo.models import CR3BP
from halo.propagate import propagate


def test_shapes_of_small_bodies():
    names = proximity.list_shape_models()
    assert {"67p", "bennu", "ryugu", "didymos", "dimorphos", "itokawa", "eros", "vesta", "psyche", "phobos", "deimos"} <= set(names)
    for name in names:
        v, f, r_km = proximity.load_shape_model(name)
        assert v.ndim == 2 and v.shape[1] == 3 and len(v) >= 500 and np.all(np.isfinite(v))
        assert f.ndim == 2 and f.shape[1] == 3 and f.min() >= 0 and f.max() < len(v)
        assert abs(float(np.linalg.norm(v, axis=1).max()) - r_km) / r_km < 1e-3


def test_surface_maps_of_planets_and_moons():
    folder = Path(proximity.__file__).resolve().parent / "data" / "textures"
    stems = {p.stem.lower() for p in folder.glob("*") if p.is_file()}
    for body in ("earth", "moon", "mars", "jupiter", "saturn", "europa", "ganymede", "callisto", "titan", "enceladus", "pluto"):
        assert any(body in s for s in stems), body


def test_atlas_bodies():
    pytest.importorskip("PySide6")
    from halo.gui.atlas_page import ATLAS_BODIES, ATLAS_BY_KEY, _kepler_orbit_points
    from halo.gui.planets import canonical_body, load_minor_body_mesh
    assert len(ATLAS_BODIES) >= 85
    for b in ATLAS_BODIES:
        assert b.radius_km > 0 and b.gm_km3s2 > 0 and b.density_gcm3 > 0, b.key
        assert 98.0 <= sum(c[1] for c in b.composition) <= 102.0, b.key
        if b.render_kind == "planet":
            assert canonical_body(b.key) is not None or b.provenance.startswith("Illustrative globe"), b.key
        else:                                                         # a generated shape is not credited to a mission
            assert load_minor_body_mesh(b.key)[4] or b.provenance.startswith("Illustrative shape"), b.key
    for key in ("oumuamua", "borisov", "3i_atlas"):
        b = ATLAS_BY_KEY[key]
        assert b.e > 1.0 and b.a_km < 0.0
        pts, _, r = _kepler_orbit_points(b.a_km / 149597870.7, b.e, b.inc_deg, b.raan_deg, b.argp_deg)
        assert np.all(np.isfinite(pts)) and np.all(r > 0.0)
    pts, _, r = _kepler_orbit_points(1.0, 0.2, 5.0, 40.0, 90.0, n=120)
    assert pts.shape == (120, 3) and abs(r[0] - 0.8) < 1e-6 and abs(r[60] - 1.2) < 1e-3


def test_atlas_search_and_selection(window):
    from halo.gui.atlas_page import ATLAS_BY_KEY
    at = window.page["SolarSystemAtlasPage"]
    window.show_page(at)
    for key in ("sun", "earth", "saturn", "europa", "67p", "didymos", "bennu", "apophis"):
        at.select_body(key)
        assert at._current is ATLAS_BY_KEY[key]
    at.search_ed.setText("bennu")
    assert [b.key for b in at._filtered] == ["bennu"]


def test_rocket_models(window):
    from halo.gui.rockets import GLLaunchVehicleItem, _vehicle_family
    for name, s in LV.LAUNCH_VEHICLE_SPECS.items():
        it = GLLaunchVehicleItem(name, height_m=s.height_m, fairing_diam_m=s.fairing_diam_m, fairing_total_h_m=s.fairing_total_h_m,
                                 fairing_cyl_h_m=s.fairing_cyl_h_m, cutaway=True, payload_diam_m=2.5, payload_height_m=4.0, payload_fits=True)
        assert it.family == _vehicle_family(name) and it.height_m == s.height_m
    p = window.page["LaunchVehiclePage"]
    window.show_page(p)
    assert p.check_inputs() == []


def test_mission_trajectories_and_their_spacecraft():
    """Every bundled trajectory loads, runs forward in time, and belongs to a listed spacecraft."""
    pytest.importorskip("PySide6")
    from halo.gui.missions_page import SPACECRAFT, model_source
    from halo.mission_kernels import list_mission_kernels, load_mission_kernel
    names = list_mission_kernels()
    assert {"juice", "hera", "hayabusa2", "capstone", "genesis", "artemis_themis", "gaia", "voyager1", "voyager2", "cassini"} <= set(names)
    for k in names:
        b = load_mission_kernel(k)
        assert b is not None and len(b.phases) >= 1, k
        for ph in b.phases:
            et = np.asarray(ph.ets)
            assert len(et) > 10 and np.all(np.diff(et) > 0), (k, ph.title)
        assert k in SPACECRAFT or k == "oterma", k            # the comet is in the atlas
    assert sum(model_source(k) is not None for k in names) >= 29


# --------------------------------------------------------------------------- the lessons
@pytest.mark.parametrize("system", ["earth-moon", "sun-earth", "jupiter-europa", "saturn-enceladus", "pluto-charon"])
@pytest.mark.parametrize("family", ["L1_halo", "L2_halo", "L1_lyapunov", "L2_lyapunov", "dro"])
def test_correction_and_continuation_step_by_step(system, family):
    """The correction ends on an orbit of the family (not on the libration point, which also meets the conditions),
    and the continuation gives different, periodic and growing orbits."""
    dc = CA.differential_correction_trace(system, family)
    m, h = dc["model"], CA.hill_radius(dc["model"])
    res = [q["residual"] for q in dc["iterations"]]
    assert dc["converged"] and len(res) >= 4
    assert res[-2] < 1e-3 and res[-1] < 1e-11
    size = lambda arc: float(np.ptp(np.asarray(arc)[:, :3], axis=0).max()) / h  # noqa: E731
    last = dc["iterations"][-1]
    if dc["is_3d"]:                                         # the orbit with this z0 is the one the guess was made from
        assert np.linalg.norm(last["x0"] - dc["reference_x0"]) < 1e-7 * h
    assert 0.6 < size(last["arc"]) / size(dc["reference_arc"]) < 1.6
    pa = CA.pseudo_arclength_continuation_demo(system, family, n_steps=8)["members"]
    assert len(pa) == 8
    for rec in [last] + pa:
        T = float(rec["period_days"]) * 86400.0 / m.tstar
        end = propagate(m, np.asarray(rec["x0"], float), 0.0, T, t_eval=[T]).x[-1]
        assert np.linalg.norm(end - rec["x0"]) < 1e-6
    U = np.array([q["U"] for q in pa])
    assert np.linalg.norm(np.diff(U, axis=0), axis=1).min() > 0.005            # no member twice
    reach = lambda q: np.abs(q["arc"][:, 2] if dc["is_3d"] else q["arc"][:, 1]).max()  # noqa: E731
    assert all(reach(b) > reach(a) for a, b in zip(pa, pa[1:]))


def test_jacobi_constant_of_koon_et_al():
    m = CR3BP.system("sun-jupiter")
    c = m.klmr_to_halo_jacobi(3.037)
    assert abs(c - (3.037 - m.mu * (1.0 - m.mu))) < 1e-15 and abs(m.halo_to_klmr_jacobi(c) - 3.037) < 1e-15


def test_orbits_that_hit_a_body_are_left_out():
    m = CR3BP.system("earth-moon")
    r1, r2 = m.primary_radii_km()
    assert r1 > 6000.0 and r2 > 1700.0
    clean = cr3bp.lyapunov_family(m, "L1", n=25).filter_non_impacting(min_alt_km=0.0, n=100)
    assert len(clean) >= 10 and not any(po.impacts_body(min_alt_km=0.0, n=100) for po in clean)


def test_diagnostics_hide_the_home_folder(window):
    txt = window.copy_diagnostics()
    assert str(Path.home()) not in txt and "Halo version" in txt


def test_periods_of_the_atlas_follow_from_distance_and_mass():
    """Kepler's third law with the mass of both bodies. Charon needs its own mass: without it the period is 5.9 % too long."""
    import math

    from halo.atlas_data import _PARENT_GM, ATLAS_BODIES
    seen = 0
    for b in ATLAS_BODIES:
        if not b.a_km or b.parent not in _PARENT_GM or not 0 <= b.e < 1 or b.period_days <= 0:
            continue
        days = 2 * math.pi * math.sqrt(b.a_km**3 / (_PARENT_GM[b.parent] + b.gm_km3s2)) / 86400
        assert abs(days / b.period_days - 1) < (0.01 if b.key in ("dimorphos", "miranda") else 0.002), (b.name, days, b.period_days)
        seen += 1
    assert seen > 50
