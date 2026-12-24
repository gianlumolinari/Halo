"""halo's propagators against ESA GODOT 1.20.1 (reference states stored in
tests/data/godot_reference.json by tools/godot_compare/run_godot.py; both
codes read the same DE440s file and GMs). The tests need neither GODOT nor
the mission kernels: the cases carry their initial states."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"
TOOLS = Path(__file__).resolve().parents[1] / "tools" / "godot_compare"
pytestmark = pytest.mark.skipif(not (DATA / "godot_reference.json").is_file(), reason="no GODOT reference")
sys.path.insert(0, str(TOOLS))

# largest position difference [m] and velocity difference [mm/s] allowed over the case
BOUND_M = {"kepler_leo": 0.005, "j2_leo": 0.01, "geo_moon_sun": 0.01, "nrho_capstone": 0.01,
           "helio_earth_mars": 1.0, "geo_full": 0.01}
BOUND_MMS = {"kepler_leo": 0.01, "j2_leo": 0.02, "geo_moon_sun": 0.005, "nrho_capstone": 0.005,
             "helio_earth_mars": 0.01, "geo_full": 0.005}


def _cases():
    return json.loads((DATA / "godot_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("name", list(BOUND_M))
def test_halo_matches_godot(name):
    import compare as Cm
    cases, ref = Cm.load()
    case = next(c for c in cases["cases"] if c["name"] == name)
    t, dr, dv, X, G = Cm.differences(case, ref["cases"][name])
    assert len(t) == len(ref["cases"][name]["t"])
    assert dr.max() * 1e3 < BOUND_M[name], (name, "pos_m", dr.max() * 1e3)
    assert dv.max() * 1e6 < BOUND_MMS[name], (name, "vel_mms", dv.max() * 1e6)


def test_godot_reference_matches_cases_manifest():
    ref = json.loads((DATA / "godot_reference.json").read_text(encoding="utf-8"))
    if "cases_sha256" in ref:
        digest = hashlib.sha256((DATA / "godot_cases.json").read_bytes()).hexdigest()
        assert ref["cases_sha256"] == digest


def test_kepler_case_against_the_analytic_solution():
    """Both codes against universal-variable Kepler: halo to 0.1 mm at its
    tolerance; GODOT at 1e-12 to about 1 mm (0.08 mm at 1e-13)."""
    import compare as Cm
    cases, ref = Cm.load()
    case = next(c for c in cases["cases"] if c["name"] == "kepler_leo")
    t, dr, dv, X, G = Cm.differences(case, ref["cases"]["kepler_leo"])
    K = Cm.kepler_reference(case, t)
    assert np.max(np.linalg.norm(X[:, :3] - K[:, :3], axis=1)) < 1e-7      # km
    assert np.max(np.linalg.norm(G[:, :3] - K[:, :3], axis=1)) < 2e-6


def test_figure_term_matches_godot_and_an_independent_reference():
    """With J2 and third bodies, halo includes the third bodies' pull on the
    central body's J2 field (acceleration of the centre), as GODOT does:
    without it geo_full is 0.6 m from GODOT, with it millimetres, and an
    independent SciPy reference reproduces each variant to millimetres."""
    import compare as Cm
    import reference_scipy as RS
    cases, ref = Cm.load()
    case = next(c for c in cases["cases"] if c["name"] == "geo_full")
    _, dr1, _, X1, G = Cm.differences(case, ref["cases"]["geo_full"], figure=True)
    _, dr0, _, X0, _ = Cm.differences(case, ref["cases"]["geo_full"], figure=False)
    _, P0 = RS.propagate(case, figure_term=False)
    _, P1 = RS.propagate(case, figure_term=True)
    assert dr1.max() < 1e-5 and dr0.max() > 3e-4                          # km: 1 cm with, > 0.3 m without
    assert np.max(np.linalg.norm(X0[:, :3] - P0[:, :3], axis=1)) < 1e-5
    assert np.max(np.linalg.norm(X1[:, :3] - P1[:, :3], axis=1)) < 1e-5


def test_figure_term_leaves_the_stm_exact():
    """The term depends only on time, so the variational equations are
    unchanged: the STM still matches central differences."""
    from halo import orbit as O
    from halo import spice
    from halo.models import EphemerisNBody
    from halo.propagate import propagate
    E = O.Body.get("EARTH")
    et0 = spice.utc2et("2027-03-20T00:00:00")
    m = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), et_ref=et0, lstar=E.R, span=(-1, 3), j2=E.J2,
                       j2_radius=E.R_ref, pole=(0, 0, 1), slot=8)
    y0 = m.from_dim(O.Elements(42164.17, 0.0, 0.001, 0.3, 0, 0).state(E.mu))
    tf = float(m.tau(et0 + 86400.0))
    Phi = propagate(m, y0, 0.0, tf, stm=True).stm
    FD = np.zeros((6, 6))
    for j in range(6):
        d = np.zeros(6)
        d[j] = 1e-7
        FD[:, j] = (propagate(m, y0 + d, 0, tf).xf - propagate(m, y0 - d, 0, tf).xf) / 2e-7
    assert np.max(np.abs(Phi - FD)) / np.max(np.abs(FD)) < 1e-6
