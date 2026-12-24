"""Halo against NASA's General Mission Analysis Tool.

The stored answers in tests/data/gmat_reference.json were written by GMAT
R2026a (tools/gmat_compare/run_gmat.py). The tests that fly a script run only
where GMAT is installed; HALO_GMAT names its folder if it is in another place.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from halo import gmat

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
sys.path.insert(0, str(ROOT / "tools" / "gmat_compare"))

# largest distance [m] and difference in velocity [mm/s] allowed during the flight, about twice what is found
BOUND = {"kepler_leo": (5e-5, 5e-5), "j2_leo": (2e-4, 2e-4), "geo_moon_sun": (0.02, 0.002), "geo_full": (0.05, 0.005),
         "nrho_capstone": (0.03, 0.01), "helio_earth_mars": (6.0, 0.001), "moon_flyby": (0.3, 0.2), "cycler_31": (1.5, 0.05), "geo_sunlight": (0.005, 0.0005), "geo_shadow": (0.01, 0.001),
         "leo_field_4": (0.15, 0.2)}                    # the last: 0.03 mm when the field does not turn; GMAT's own turning body costs 5 cm


def _load():
    return tuple(json.loads((DATA / f"gmat_{k}.json").read_text(encoding="utf-8")) for k in ("cases", "reference"))


@pytest.mark.parametrize("name", BOUND)
def test_halo_flies_as_gmat_does(name):
    import compare_gmat as Cm
    cases, ref = _load()
    case = next(c for c in cases["cases"] if c["name"] == name)
    t, dr, dv, *_ = Cm.differences(case, ref)
    assert t[-1] == pytest.approx(case["days"] * 86400.0, abs=1.0) and len(t) > 190
    assert dr.max() < BOUND[name][0] and dv.max() < BOUND[name][1], (dr.max(), dv.max())


def test_the_stored_answers_belong_to_the_stored_cases():
    cases, ref = _load()
    assert set(ref["cases"]) == set(BOUND) == {c["name"] for c in cases["cases"]}
    assert ref["cases_sha256"] == hashlib.sha256((DATA / "gmat_cases.json").read_bytes()).hexdigest()
    assert ref["gmat_version"].startswith("R20")


def test_gmat_leaves_out_the_pull_on_the_j2_field():
    """ESA's GODOT and Halo add the third bodies' pull on the oblate Earth; GMAT does not. The difference is 0.6 m in ten
    days on a geostationary orbit, and Halo gives each program's answer with the matching switch."""
    import compare_gmat as Cm
    cases, ref = _load()
    case = next(c for c in cases["cases"] if c["name"] == "geo_full")
    assert Cm.differences(case, ref, figure=False)[1].max() < 0.05
    assert 0.3 < Cm.differences(case, ref, figure=True)[1].max() < 1.0


def test_the_shadow_of_the_earth():
    """In March the geostationary orbit crosses the shadow every day. Without the shadow the flight ends 80 m away."""
    import compare_gmat as Cm
    cases, ref = _load()
    case = next(c for c in cases["cases"] if c["name"] == "geo_shadow")
    assert Cm.differences(case, ref, shadow="none")[1].max() > 50.0
    assert Cm.differences(case, ref, shadow="cylindrical")[1].max() < 2.0


def test_the_other_ephemeris_is_gone_after_the_comparison():
    from halo import spice
    from halo.checks import de421
    spice.load_default()
    et = json.loads((DATA / "gmat_cases.json").read_text(encoding="utf-8"))["cases"][-1]["et0"] + 1e5
    a = spice.state("MOON", et, "EARTH", "J2000")
    with de421():
        b = spice.state("MOON", et, "EARTH", "J2000")
    assert np.array_equal(a, spice.state("MOON", et, "EARTH", "J2000"))
    assert 1e-4 < np.linalg.norm((a - b)[..., :3]) < 0.1          # km: the two solutions differ by metres


# ------------------------------------------------------------------- the writer
LEO = dict(center="EARTH", x0=[7000.0, 0, 0, 0, 7.5, 1.0], et0=946728000.0, days=1.0)


def test_script_is_plain_ascii_with_one_statement_in_a_line():
    text = gmat.script(**LEO, bodies=("MOON", "SUN"), title="Earth–Moon, Δv 1 × 2 → 3", notes=("a – b",))
    assert text.isascii() and "Earth-Moon" in text
    for line in text.splitlines():
        if line and not line.startswith("%"):
            assert line.count(";") == 1 and line.endswith(";"), line
    assert "Sat.Epoch = '32502.5';" in text or re.search(r"Sat\.Epoch = '3\d{4}\.\d+';", text)
    assert "Forces.PointMasses = {Earth, Luna, Sun};" in text


def test_burns_are_flown_in_the_order_of_their_dates():
    text = gmat.script(**LEO, burns=[(0.75, [0, 0.2, 0]), (0.25, [0.1, 0, 0])], step=3600.0)
    seq = text.split("BeginMissionSequence;")[1]
    assert seq.index("Maneuver Burn1") < seq.index("Maneuver Burn2")
    assert "Burn1.Element1 = 0.1;" in text and "Burn2.Element2 = 0.2;" in text
    assert [int(n) for n in re.findall(r"For i = 1:(\d+);", seq)] == [6, 12, 6]


@pytest.mark.parametrize("change, says", [
    (dict(center="EUROPA"), "not one of GMAT's own bodies"), (dict(days=0.0), "must be positive"),
    (dict(x0=[1, 2, 3]), "six finite numbers"), (dict(x0=[np.nan] * 6), "six finite numbers"),
    (dict(burns=[(2.0, [0, 0, 1])]), "within the time of flight"),
    (dict(j2=dict(value=1e-3, radius=6378.0, file="a.cof")), "needs an SPK file")])
def test_what_gmat_could_not_fly_is_refused(change, says):
    with pytest.raises(ValueError, match=says):
        gmat.script(**(LEO | change))


def test_last_state_of_a_kepler_orbit_with_two_burns():
    from halo.constants import GM
    from halo.propagate import kepler
    dv1, dv2 = np.array([0.1, 0, 0]), np.array([0, 0.05, 0.02])
    x = gmat.last_state(**LEO, burns=[(0.5, dv2), (0.2, dv1)])
    r, v = np.array(LEO["x0"][:3]), np.array(LEO["x0"][3:])
    for dt, dv in ((0.2, dv1), (0.3, dv2), (0.5, 0.0)):
        r, v = (np.asarray(q)[0] for q in kepler(r, v, dt * 86400.0, GM["EARTH"]))
        v = v + dv
    assert np.allclose(x, np.r_[r, v], rtol=0, atol=1e-6)


# --------------------------------------------------------------- with GMAT itself
def _console():
    named = os.environ.get("HALO_GMAT")
    where = [Path(named)] if named else [*Path.home().glob("Applications/GMAT*"), *Path("/Applications").glob("GMAT*"), *Path.home().glob("GMAT*")]
    found = [p / "bin" / n for p in where for n in ("GmatConsole", "GmatConsole.exe") if (p / "bin" / n).exists()]
    return found[0] if found else None


needs_gmat = pytest.mark.skipif(_console() is None, reason="GMAT is not installed")


def _fly(text, folder):
    """Run a script; GMAT's states [km, km/s], one row for each report."""
    report = re.search(r"States\.Filename = '(.+)';", text).group(1)
    (folder / "flight.script").write_text(text.replace(f"'{report}'", f"'{folder / 'flight.txt'}'"), encoding="ascii")
    r = subprocess.run([str(_console()), "--logfile", str(folder / "log.txt"), "--run", str(folder / "flight.script")], cwd=_console().parent,
                       capture_output=True, text=True, errors="replace", timeout=300)
    assert r.returncode == 0 and (folder / "flight.txt").is_file(), (folder / "log.txt").read_text(errors="replace")[-1500:]
    return gmat.read_report(folder / "flight.txt")[1]


@needs_gmat
def test_burns_in_gmat(tmp_path):
    kw = LEO | dict(burns=[(0.2, [0.1, 0, 0]), (0.5, [0, 0.05, 0.02])])
    x = _fly(gmat.script(**kw, step=900.0), tmp_path)
    e = gmat.last_state(**kw)
    d, v = x[-1, :3] - e[:3], e[3:] / np.linalg.norm(e[3:])
    assert np.linalg.norm(d) < 2e-4                                # km: GMAT stops within some microseconds of the time asked for
    assert np.linalg.norm(d - (d @ v) * v) < 1e-6                  # and that is all: across the path it is a millimetre


# the exported flights: how far apart the ends may be [km]. The planets differ (DE424 and DE440), and a flight past the Moon magnifies it.
EXPORTS = {"orbit_geo": 1e-4, "orbit_sso": 1e-4, "halo": 0.1, "lyapunov": 0.3, "vertical": 3.0, "dro": 0.03, "sun_earth_halo": 15.0, "cycler": 0.3,
           "fidelity": 0.1, "mars": 0.01, "bennu": 0.01, "jupiter": 0.03, "to_the_moon": 0.02, "correction_halo": 0.3, "correction_sun_earth": 15.0}


@needs_gmat
@pytest.mark.parametrize("name", EXPORTS)
def test_the_exported_flight_ends_where_halo_says(window, tmp_path, name):
    from test_code_export import _code
    c = _code(window, name)
    assert c.gmat and c.gmat.isascii()
    x = _fly(c.gmat, tmp_path)
    d = np.linalg.norm(x[-1, :3] - c.gmat_end[:3])
    assert d < EXPORTS[name], d


@needs_gmat
def test_an_orbit_corrected_in_the_ephemeris_flies_in_gmat(window, tmp_path):
    """The start that Halo corrects with the ephemeris stays a halo orbit in GMAT, turn after turn, without a burn."""
    from halo import spice
    from halo.gui.code_export import code_for
    from test_code_export import _periodic
    _periodic("earth-moon", "L2", "halo-S", 0.97)(window)          # near the Moon: nearly stable
    p = window.current_page()
    p.eph_revs.setValue(3)
    p.to_ephemeris()
    c = code_for(p)
    assert "corrected in the ephemeris model" in c.gmat and "Maneuver" not in c.gmat
    x = _fly(c.gmat, tmp_path)
    assert np.linalg.norm(x[-1, :3] - c.gmat_end[:3]) < 5.0
    r = p._eph[1]
    et = r["et0"] + np.linspace(0.0, r["days"] * 86400.0, len(x))
    turns = int(re.search(r"(\d+) of its 3 revolutions", c.gmat).group(1))
    et = r["et0"] + (et - r["et0"]) * turns / 3
    syn = np.array([spice.inertial_to_synodic(q, e, "EARTH", "MOON", "J2000") for q, e in zip(x[:, :6], et)])
    gap = np.array([np.linalg.norm(r["cr3bp"][:, :3] - q[:3], axis=1).min() for q in syn]) * r["model"].lstar
    assert gap.max() < 1.2 * r["max_dev_km"] + 500.0, gap.max()


def test_a_perturbing_planet_carries_the_mass_of_its_moons():
    """Jupiter as a perturbing body is at the barycentre of its system; as a central body it is the planet."""
    from halo import constants as C
    from halo.models import EphemerisNBody
    m = EphemerisNBody(center="SUN", bodies=("EARTH", "JUPITER", "SATURN"))
    assert m.gm["JUPITER"] == C.GM["JUPITER_BARYCENTER"] > C.GM["JUPITER"] and m.gm["SATURN"] == C.GM["SATURN_BARYCENTER"]
    assert m.gm["EARTH"] == C.GM["EARTH"]                          # its Moon is a body of its own
    assert EphemerisNBody(center="JUPITER", bodies=("SUN",)).gm["JUPITER"] == C.GM["JUPITER"]
    assert f"Jupiter.Mu = {C.GM['JUPITER_BARYCENTER']!r};" in gmat.script(**LEO, bodies=("MOON", "SUN", "JUPITER"))
