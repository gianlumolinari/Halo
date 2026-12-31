"""Trajectories from files: reading, frames, the comparison with Halo's models. The flight with a burn was written by NASA GMAT."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import checks, export, model_change, spice, synodic
from halo import own_trajectory as OWN
from halo.models import EphemerisNBody
from halo.propagate import propagate

DATA = Path(__file__).parent / "data"
EXAMPLE = Path(OWN.__file__).parent / "data" / "example_flight.oem"
Q = ("X", "Y", "Z", "VX", "VY", "VZ")
R = [(0, 7000, 0, 0, 0, 7.5, 0), (60, 6985.4, 449.6, 0, -.485, 7.484, 0), (120, 6941.8, 897.3, 0, -.968, 7.437, 0), (180, 6869.3, 1341.3, 0, -1.45, 7.36, 0)]
DATES = [f"2028-03-01T00:0{k}:00" for k in range(4)]


@pytest.fixture(scope="module")
def gmat():
    d = json.loads((DATA / "gmat_flight.json").read_text(encoding="utf-8"))
    c = d["columns"]
    d["get"] = lambda f: np.array([[float(r[c.index(f"Sat.{f}.{q}")]) for q in Q] for r in d["rows"]])
    d["et"] = d["et0"] + np.array(d["index"]) * d["step"]
    return d


def text(path, rows, head="", sep=","):
    path.write_text(head + "\n".join(sep.join(str(q) for q in r) for r in rows) + "\n", encoding="utf-8")
    return path


# ---- dates
@pytest.mark.parametrize("date,scale,et", [
    ("2000-01-01T12:00:00", "TDB", 0.0), ("2000-001T12:00:00.0", "TDB", 0.0), ("2000-01-01 12:00", "TT", 0.0), ("2000-01-01T11:59:27.816", "TAI", 0.0),
    ("2000-01-01T11:59:08.816", "GPS", 0.0), ("2000-01-01T11:58:55.816Z", "UTC", 0.0), ("01 Jan 2000 11:58:55.816", "UTC", 0.0),
    ("2016-12-31T23:59:60", "UTC", 536500868.184), ("2017-01-01", "UTC", 536500869.184)])
def test_dates_in_every_scale(date, scale, et):
    assert spice.epoch(date, scale) == pytest.approx(et, abs=2e-3)


@pytest.mark.parametrize("date", ["2028-13-01", "2028-02-30", "2028-01-01T25:00", "2028-400", "yesterday"])
def test_dates_that_are_none(date):
    with pytest.raises(ValueError, match="is not a date"):
        spice.epoch(date)


# ---- frames
def test_many_states_at_once_are_the_same_as_one_by_one():
    rng = np.random.default_rng(1)
    et = spice.utc2et("2028-03-01") + rng.uniform(0, 4e7, 5)
    start = rng.normal(0, 0.1, (5, 6)) + [1, 0, 0, 0, 0.1, 0]
    for a in OWN.VIEWS.values():
        X = synodic.convert_many(start, et, "EM", a)
        for b in OWN.VIEWS.values():
            one = np.array([synodic.convert(x, t, a, b) for x, t in zip(X, et)])
            assert np.abs(synodic.convert_many(X, et, a, b) - one).max() < 1e-11 * np.abs(one).max()


def test_the_angle_a_pair_turns_and_its_inverse():
    et0 = spice.utc2et("2028-03-01")
    t = synodic.Turned("EM", et0, et0 + 60 * 86400.0)
    r = np.linspace(et0, et0 + 60 * 86400.0, 40)
    a = t.angle(r)
    assert np.abs(t.time(a) - r).max() < 1e-4
    def rate(q):
        return synodic.axes_of("EM", q).omega[2]
    s = solve_ivp(lambda q, y: [rate(q)], (et0, r[-1]), [0.0], rtol=1e-10, atol=1e-12, t_eval=[r[7], r[-1]], max_step=43200.0)
    assert np.abs(s.y[0] - a[[7, -1]]).max() < 1e-7


def test_frames_against_gmat(gmat):
    """GMAT's states relative to the Moon, and in its axes that turn with the Moon. GMAT leaves out omega_x, the tilt of the plane."""
    E, L, T = (gmat["get"](f) for f in ("EarthMJ2000Eq", "LunaMJ2000Eq", "Turning"))
    with checks.de421():
        d = synodic.convert_many(E, gmat["et"], "J2000/EARTH", OWN.VIEWS["J2000/MOON"]) - L
        assert np.abs(d[:, :3]).max() < 1e-3 and np.abs(d[:, 3:]).max() < 1e-8                   # 1 m
        worst = 0.0
        for x, g, et in zip(E, T, gmat["et"]):
            c = synodic.conversion(x, et, "J2000/EARTH", "EM")
            q, qd = c.qb
            assert np.abs(q - g[:3]).max() < 1e-3
            tilt = np.cross([c.b.omega[0], 0, 0], q)
            assert np.abs(qd + tilt - g[3:]).max() < 1e-8
            worst = max(worst, np.abs(tilt).max())
        assert 3e-4 < worst < 1e-3                                                                # km/s: not negligible
        # and which one is the slope of the position
        m = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), et_ref=gmat["et0"], lstar=1.0, tstar=1.0, span=(-1, 11), gm=gmat["gm"], slot=5)
        t0, x0 = gmat["et"][20] - gmat["et0"], E[20]
        pos = lambda h: synodic.conversion(propagate(m, x0, t0, t0 + h).xf, gmat["et"][20] + h, "J2000/EARTH", "EM").qb[0]  # noqa: E731
        slope = (8 * (pos(60.0) - pos(-60.0)) - (pos(120.0) - pos(-120.0))) / 720.0
        assert np.abs(slope - synodic.conversion(x0, gmat["et"][20], "J2000/EARTH", "EM").qb[1]).max() < 1e-10
        assert np.abs(slope - T[20, 3:]).max() > 1e-4


# ---- reading
@pytest.mark.parametrize("clock", ["A1ModJulian", "UTCModJulian", "TDBModJulian", "UTCGregorian", "TAIGregorian"])
@pytest.mark.parametrize("frame,key", [("EarthMJ2000Eq", "J2000/EARTH"), ("LunaMJ2000Eq", "J2000/MOON")])
def test_reports_of_gmat(gmat, tmp_path, clock, frame, key):
    use = [f"Sat.{clock}", *(f"Sat.{frame}.{q}" for q in Q)]
    k = [gmat["columns"].index(u) for u in use]
    rows = [[r[j] for j in k] for r in gmat["rows"]]
    rows.insert(3, use)                                                # GMAT repeats the header with every Report command
    own = OWN.read(text(tmp_path / "report.txt", rows, "   ".join(use) + "\n", sep="   "))
    assert own.frame.key == key and np.abs(own.et - gmat["et"]).max() < 1e-3
    assert np.array_equal(own.x, gmat["get"](frame))


@pytest.mark.parametrize("head,rows,kw", [
    ("t [s],x [km],y [km],z [km],vx [km/s],vy [km/s],vz [km/s]\n", R, {}),
    ("", R, {}),
    ("date,x_m,y_m,z_m,vx_m/s,vy_m/s,vz_m/s\n", [(d, *(1000 * q for q in r[1:])) for d, r in zip(DATES, R)], {}),
    ("# made by a program\n# epoch,x,y,z,xdot,ydot,zdot\n", [(d, *r[1:]) for d, r in zip(DATES, R)], {}),
    ("elapsed_days,x,y,z,vx,vy,vz\n", [(r[0] / 86400, *r[1:]) for r in R], {}),
    ("mjd,x,y,z,vx,vy,vz\n", [(61831 + r[0] / 86400, *r[1:]) for r in R], {}),
    ("mjd_tai,x,y,z,vx,vy,vz\n", [(61831 + (r[0] + 37) / 86400, *r[1:]) for r in R], {}),
    ("et,x,y,z,vx,vy,vz\n", [(888753669.185385 + r[0], *r[1:]) for r in R], {}),
    ("t_utc,x_au,y_au,z_au,vx_au/d,vy_au/d,vz_au/d\n", [(d, *(q / 149597870.7 for q in r[1:4]), *(q * 86400 / 149597870.7 for q in r[4:])) for d, r in zip(DATES, R)], {}),
    ("jd,x,y,z,vx,vy,vz\n", [(2461831.5 + (r[0] + 69.184) / 86400, *r[1:]) for r in R], {}),
    ("vz,vy,vx,z,y,x,t\n", [r[::-1] for r in R], {}),
    ("a,x,y,z,vx,vy,vz,time\n", [(9, *r[1:], r[0]) for r in R], {}),
    ("t,x,y,z,vx,vy,vz\n", R[::-1], {})])
def test_tables(tmp_path, head, rows, kw):
    own = OWN.read(text(tmp_path / "t.csv", rows, head), **kw)
    assert np.abs(own.x - np.array(R)[:, 1:]).max() < 1e-9
    assert np.abs(own.et - spice.epoch(DATES[0]) - [0, 60, 120, 180]).max() < 2e-3                 # a Julian date is TDB, 1.4 ms from TT here
    assert own.frame.key == "J2000/EARTH"


def test_other_separators(tmp_path):
    a = OWN.read(text(tmp_path / "a.csv", [[str(q).replace(".", ",") for q in r] for r in R], "t;x;y;z;vx;vy;vz\n", sep=";"))
    b = OWN.read(text(tmp_path / "b.txt", [(d.replace("T", " "), *r[1:]) for d, r in zip(DATES, R)], "# date x y z vx vy vz\n", sep=" "))
    assert np.array_equal(a.x, b.x) and np.abs(a.et - b.et).max() < 1e-6


@pytest.mark.parametrize("body,says", [
    ("t,x,y,z,vx,vy,vz\n0,7000,2,3,4,5,6\n1,2000,3,foo,4,5,6\n", "line 3.*'foo'"), ("t,x,y,z,vx,vy,vz\n0,7000,2,3,4,5,6\n1,2,3\n", "line 3 has 3 columns"),
    ("a,b,c,d\nfoo,bar,1,2\n", "a time and x, y, z are needed"), ("1,2\n3,4\n", "7 are expected"), ("", "no numbers"),
    ("t,x,y,z,vx,vy,vz\n0,7000,2,3,4,5,6\n2,7000,2,3,4,5,6\n1,7000,2,3,4,5,6\n3,7000,2,3,4,5,6\n", "go back after state 2"),
    ("t,x,y,z,vx,vy,vz\n0,7000,2,3,4,5,6\n", "fewer than two"), ("t,x,y,z\n0,7000,2,3\n1,7000,2,3\n", "at least four"),
    ("date,x,y,z,vx,vy,vz\n1700-01-01,7000,2,3,4,5,6\n1700-01-02,7000,2,3,4,5,6\n", "outside the ephemeris")])
def test_tables_that_cannot_be_read(tmp_path, body, says):
    p = tmp_path / "bad.csv"
    p.write_text(body)
    with pytest.raises(ValueError, match=says):
        OWN.read(p)


def oem(center="EARTH", frame="EME2000", scale="UTC", dates=DATES, more=""):
    return (f"CCSDS_OEM_VERS = 2.0\nCREATION_DATE = 2028-01-01T00:00:00\nORIGINATOR = X\n\nMETA_START\nOBJECT_NAME = A\nOBJECT_ID = 2028-001A\nCENTER_NAME = {center}\n"
            f"REF_FRAME = {frame}\nTIME_SYSTEM = {scale}\nSTART_TIME = {dates[0]}\nSTOP_TIME = {dates[-1]}\nMETA_STOP\nCOMMENT hello\n" +
            "\n".join(d + " " + " ".join(map(str, r[1:])) + more for d, r in zip(dates, R)) +
            "\nCOVARIANCE_START\nEPOCH = 2028-03-01T00:00:00\n3.3e-4\n4.6e-4 6.7e-4\nCOVARIANCE_STOP\n")


def test_oem(tmp_path):
    p = tmp_path / "a.oem"
    for kw, key, first in ((dict(), "J2000/EARTH", 0.0), (dict(center="Moon", frame="ICRF", scale="TAI"), "J2000/MOON", -37.0), (dict(scale="GPS", more=" 0 0 0"), "J2000/EARTH", -18.0),
                           (dict(dates=[d.replace("-03-01", "-061") for d in DATES]), "J2000/EARTH", 0.0)):
        p.write_text(oem(**kw))
        own = OWN.read(p)
        assert own.frame.key == key and np.array_equal(own.x, np.array(R)[:, 1:])
        assert own.et[0] == pytest.approx(spice.epoch(DATES[0]) + first, abs=2e-3)
    p.write_text(oem(center="EARTH-MOON BARYCENTER"))                    # no mass there: taken to the Earth
    own = OWN.read(p)
    assert own.frame.centre == "EARTH" and np.allclose(own.view(own.source), np.array(R)[:, 1:], atol=1e-8)


@pytest.mark.parametrize("kw,says", [(dict(frame="ITRF2000"), "ITRF2000.*do not turn"), (dict(center="VOYAGER 9"), "VOYAGER 9 is not in"), (dict(scale="UT1"), "line 15.*UT1")])
def test_oem_that_cannot_be_read(tmp_path, kw, says):
    p = tmp_path / "a.oem"
    p.write_text(oem(**kw))
    with pytest.raises(ValueError, match=says):
        OWN.read(p)
    p.write_text(oem().replace("TIME_SYSTEM = UTC\n", ""))
    with pytest.raises(ValueError, match="no TIME_SYSTEM"):
        OWN.read(p)
    p.write_text('<?xml version="1.0"?>\n<oem/>')
    with pytest.raises(ValueError, match="XML"):
        OWN.read(p)


def test_written_and_read_again(tmp_path):
    own = OWN.read(EXAMPLE)
    for name, frame, tol in (("a.oem", "J2000/EARTH", 1e-3), ("b.csv", "J2000/MOON", 1e-3), ("c.csv", "EM", 1e-3), ("d.csv", "SE", 1e-3), ("e.oem", "ECLIPJ2000/SUN", 1e-3)):
        p = OWN.write(own, tmp_path / name, frame)
        back = OWN.read(p) if name.endswith("oem") else OWN.read_table(p, frame=frame)
        x = synodic.convert_many(back.x, back.et, back.frame, own.frame)
        assert len(back) == len(own) and np.abs(back.et - own.et).max() < 1e-5
        assert np.abs(x[:, :3] - own.x[:, :3]).max() < tol, name
    with pytest.raises(ValueError, match="do not turn"):
        OWN.write(own, tmp_path / "f.oem", "EM")


# ---- against Halo's models
def test_the_burn_in_the_flight_of_gmat(gmat):
    own = OWN.read(EXAMPLE)
    assert len(own.starts) == 2
    with checks.de421():
        r = OWN.intervals(own)
        assert r["best"] == "nbody"                                     # GMAT flew without J2, and the file shows it
        assert r["models"]["nbody"]["unexplained"] < 1e-6 < 1e-3 < r["models"]["circular"]["unexplained"] < r["models"]["two"]["unexplained"]
        (b,) = r["burns"]
        assert np.allclose(b.dv, gmat["burn_ms"], atol=1e-6) and b.et - gmat["et0"] == pytest.approx(gmat["t_burn"], abs=2e-3)
        without, with_ = (OWN.compare(own, burns=q)[-1].km[-1] for q in ((), r["burns"]))
        assert without > 50_000 and with_ < 2.0                        # the dates of the file are rounded to 1 ms


def test_a_burn_between_two_points(gmat, tmp_path):
    """The report has no state at the burn: Halo finds the moment."""
    use = ["Sat.TDBModJulian", *(f"Sat.EarthMJ2000Eq.{q}" for q in Q)]
    k = [gmat["columns"].index(u) for u in use]
    own = OWN.read(text(tmp_path / "r.txt", [[r[j] for j in k] for r in gmat["rows"]], "   ".join(use) + "\n", sep="   "))
    own = OWN.replace(own, et=gmat["et"])                              # GMAT's clock column gathers rounding
    with checks.de421():
        r = OWN.intervals(own)
    (b,) = r["burns"]
    assert np.allclose(b.dv, gmat["burn_ms"], atol=2e-3) and b.et - gmat["et0"] == pytest.approx(gmat["t_burn"], abs=0.2)
    assert b.gap_km < 1e-3 and (own.et[b.first], own.et[b.last]) == (gmat["et0"] + 90 * 1200, gmat["et0"] + 91 * 1200)


def test_a_table_of_the_circular_problem(tmp_path):
    from halo.cislunar import get_catalog_orbit
    o = get_catalog_orbit("NRHO L2 S 9:2")
    m = o.model
    t = np.linspace(0, 2 * o.period, 300)
    X = propagate(m, o.x0, 0.0, t[-1], t_eval=t).x
    p = text(tmp_path / "o.csv", np.c_[t, X], "t [TU],x [LU],y [LU],z [LU],vx,vy,vz\n")
    own = OWN.read(p)
    assert own.source.key == "EM" and np.abs(own.view("EM") - X).max() < 1e-12
    r = OWN.intervals(own)
    assert r["best"] == "circular" and not r["burns"] and r["models"]["circular"]["unexplained"] < 1e-7
    f = {q.key: q for q in OWN.compare(own)}
    assert f["circular"].km.max() < 1e-4 and f["nbody"].km[-1] > 1000
    # kilometres and days of the same program are the same trajectory
    D = m.to_dim(X)
    p = text(tmp_path / "km.csv", np.c_[t * m.tstar / 86400, D], "days,x_km,y_km,z_km,vx_km_s,vy_km_s,vz_km_s\n")
    same = OWN.read_table(p, frame="EM")
    assert np.abs(same.et - own.et).max() < 1e-4 and np.abs(same.x - own.x).max() < 1e-5
    # without velocities
    p = text(tmp_path / "x.csv", np.c_[t, X[:, :3]], "t [TU],x,y,z\n")
    bare = OWN.read(p)
    assert "cubic spline" in bare.notes[0] and np.median(np.abs(bare.x[:, 3:] - own.x[:, 3:])) < 1e-4
    # the velocities are the slopes of the positions on the dates
    from scipy.interpolate import CubicSpline
    v = CubicSpline(own.et - own.et[0], own.x[:, :3])(own.et - own.et[0], 1)
    assert np.median(np.linalg.norm(v - own.x[:, 3:], axis=1)) < 1e-4


def test_the_wrong_frame_or_unit_is_noticed(tmp_path):
    own = OWN.read(EXAMPLE)
    p = OWN.write(own, tmp_path / "x.csv", "J2000/EARTH")
    for kw in (dict(frame="J2000/MOON"), dict(frame="EM", length="km"), dict(length="m")):
        r = OWN.intervals(OWN.read_table(p, **kw))
        assert min(m["unexplained"] for m in r["models"].values()) > OWN.WRONG, kw
        assert r["burns"] == []


def test_other_axes_are_doubtful(tmp_path):
    p = OWN.write(OWN.read(EXAMPLE), tmp_path / "x.csv", "J2000/EARTH")
    r = OWN.intervals(OWN.read_table(p, frame="ECLIPJ2000/EARTH"))
    assert OWN.DOUBTFUL < r["models"][r["best"]]["unexplained"] < OWN.WRONG


def test_j2_is_taken_from_the_file():
    et0 = spice.utc2et("2028-03-05")
    t = np.arange(0, 86400.0, 300.0)
    for j2 in (0.0, 1.08262668e-3):
        m = EphemerisNBody(center="EARTH", bodies=("SUN", "MOON"), et_ref=et0, lstar=1.0, tstar=1.0, span=(-1, 3), slot=5, j2=j2, j2_radius=6378.137)
        own = OWN.Own(et0 + t, propagate(m, [8000.0, 0, 0, 0.3, 6.9, 3.0], 0.0, t[-1], t_eval=t).x, OWN.VIEWS["J2000/EARTH"])
        assert OWN.has_j2(own) == bool(j2)
        r = OWN.intervals(own)
        assert r["best"] == ("nbody+j2" if j2 else "nbody") and not r["burns"]


def test_the_circle_starts_with_the_true_attraction():
    """Halo's circular model on a date, against the same equations in axes that do not turn (SciPy)."""
    own = OWN.read(EXAMPLE)
    part = OWN.replace(own, et=own.et[60:110], x=own.x[60:110], starts=[0])
    f = next(q for q in OWN.compare(part) if q.key == "circular")
    s = spice.state("MOON", part.et[0], "EARTH", "J2000")
    ge, gm = spice.gm("EARTH"), spice.gm("MOON")
    L, h = np.linalg.norm(s[:3]), np.cross(s[:3], s[3:])
    i, k = s[:3] / L, h / np.linalg.norm(h)
    n = np.sqrt((ge + gm) / L**3)

    def rhs(t, y):
        moon = L * (np.cos(n * t) * i + np.sin(n * t) * np.cross(k, i))
        r, d = y[:3], y[:3] - moon
        return np.r_[y[3:], -ge * r / np.linalg.norm(r) ** 3 - gm * d / np.linalg.norm(d) ** 3 - gm * moon / L**3]
    y = solve_ivp(rhs, (0, part.et[-1] - part.et[0]), part.x[0], method="DOP853", rtol=1e-12, atol=1e-9).y[:, -1]
    assert np.abs(y[:3] - f.x[-1, :3]).max() < 1e-3


def test_bodies_near():
    own = OWN.read(EXAMPLE).thin(200)
    b = OWN.bodies_near(own, "EM")
    assert set(b) == {"EARTH", "MOON"} and np.abs(b["MOON"] - [1 - synodic.pair_mu("EM"), 0, 0]).max() < 1e-9
    assert set(OWN.bodies_near(own, "J2000/EARTH")) == {"EARTH", "MOON"}


# ---- the page
def test_page(window, tmp_path, monkeypatch):
    from test_frames_page import _check_arithmetic

    from halo.gui.own_page import EXAMPLE as SHOWN
    from halo.gui.own_text import own_html
    w = window
    p = w.page["OwnTrajectoryPage"]
    w.show_page(p)
    p.open(SHOWN)
    assert p.result["follows"] == "nbody" and np.allclose(p.result["burns_ms"], [[12, -10, -5]], atol=1e-3)
    assert "GMAT" in p.what.text() and p.table_box.isHidden() and p.also.count() == 4
    assert _check_arithmetic(own_html(p._r)) >= 2
    for k in range(p.tabs.count()):
        p.tabs.setCurrentIndex(k)
        p._tab()
    assert p.states.rowCount() > 200
    for key in OWN.VIEWS:
        p.view.setCurrentIndex(p.view.findData(key))
        for j in range(p.also.count()):
            p.also.setCurrentIndex(j)
        p.slider.setValue(170)
        assert "km from" in p.now.text()
    p.view.setCurrentIndex(p.view.findData("EM"))
    assert p.save(str(tmp_path / "em.oem")) is None                    # not in axes that turn
    out = p.save(str(tmp_path / "em.csv"))
    # what was saved is a table: opened again, with the right frame, it is the same flight
    w.open_file(out)
    assert not p.table_box.isHidden() and p.frame.currentData() == "EM" and p.times.currentData() == "date"
    assert p.result["follows"] == "nbody" and len(p.result["burns_ms"]) == 1
    p.scale.setCurrentIndex(p.scale.findData("TAI"))
    p.frame.setCurrentIndex(p.frame.findData("SE"))
    assert p.result["follows"] is None and "No model reproduces" in p.hint
    # units of the frame need a synodic frame: the setting is taken back and the trajectory stays
    before = p.own
    assert not p.frame.model().item(p.frame.findData("J2000/EARTH")).isEnabled()
    p.frame.setCurrentIndex(p.frame.findData("J2000/EARTH"))
    assert p.own is before and p.frame.currentData() == "SE" and "taken back" in p.hint and p.b_run.isEnabled()
    assert p.length.model().item(p.length.findData("LU")).isEnabled()
    assert p.selection() == out
    bad = tmp_path / "bad.csv"
    bad.write_text("1,2\n3,4\n")
    p.open(bad)
    assert "7 are expected" in p.what.text()
    p.play.setChecked(True)
    p._tick()
    p.play.setChecked(False)
    p.open(SHOWN)
    assert p.result["follows"] == "nbody"


def _nrho(path, turns=1, n=300):
    from halo.cislunar import get_catalog_orbit
    o = get_catalog_orbit("NRHO L2 S 9:2")
    t = np.linspace(0, turns * o.period, n)
    return text(path, np.c_[t, propagate(o.model, o.x0, 0.0, t[-1], t_eval=t).x], "t,x,y,z,vx,vy,vz\n")


def test_the_orbit_stays_in_every_frame(window, tmp_path):
    """Neither the frame that is shown nor the settings of the table may make the trajectory disappear."""
    w = window
    p = w.page["OwnTrajectoryPage"]
    w.show_page(p)
    p.open(_nrho(tmp_path / "o.csv"))
    assert p.result["follows"] == "circular" and p.frame.currentData() == "EM"
    for box in (p.view, p.frame, p.length, p.times, p.also):
        for k in range(box.count()):
            box.setCurrentIndex(k)
            assert p.own is not None and p._data is not None and np.isfinite(p._data["X"]).all()
            q = p._place(p._data["X"][:, :3])
            assert np.abs(q).max() == pytest.approx(1.0) and np.ptp(q, axis=0).max() == pytest.approx(2.0)
    # settings kept with a session are put back together, not one by one
    p.open(_nrho(tmp_path / "o.csv"))
    p.length.setCurrentIndex(p.length.findData("km"))
    p.times.setCurrentIndex(p.times.findData("s"))
    p.frame.setCurrentIndex(p.frame.findData("J2000/MOON"))
    assert p.frame.currentData() == "J2000/MOON" and p.own is not None
    p.restore_selection(str(tmp_path / "o.csv"))
    assert [b.currentData() for b in (p.frame, p.length, p.times)] == ["J2000/MOON", "km", "s"]


def test_the_page_refines(window, tmp_path):
    from halo.gui import tex
    from halo.gui.own_text import own_html
    w = window
    p = w.page["OwnTrajectoryPage"]
    w.show_page(p)
    p.open(_nrho(tmp_path / "o.csv"))
    for key in model_change.NAMES:
        p.target.setCurrentIndex(p.target.findData(key))
        p.refine()
        assert p.hint.startswith("Refined") and p.also.currentData() == f"refined {key}" and p.refined().key == key
        html = own_html(p._r, refined=p.refined())
        assert "Refined: " + model_change.NAMES[key] in html and html.count("$") % 2 == 0
        for display, inline in tex._MATH.findall(html):
            assert tex.layout(display or inline).width > 0
        assert p.kpis.metrics()
    out = p.save(str(tmp_path / "refined.csv"))
    back = OWN.read_table(out, frame="EM")
    assert np.abs(back.x - p.refined().x).max() < 1e-3
    p.also.setCurrentIndex(0)
    assert p.refined() is None and p.b_save.text() == "Save in this frame…"
    p.open(EXAMPLE)
    assert not p._refined and not p.target.model().item(p.target.findData("hill")).isEnabled()


def test_export_reader_is_the_one_mission_uses():
    from halo import mission
    assert mission.read_oem is export.read_oem
