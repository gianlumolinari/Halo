"""Tests for Phase P2: bodies, time scales and orbit elements."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from halo import bodies, elements, time as mdtime


def test_bodies_catalog():
    earth = bodies.get("EARTH")
    moon = bodies.get("moon")
    europa = bodies.get("Europa")
    assert abs(earth.gm - 398600.435436) < 0.01
    assert moon.parent == "EARTH"
    assert europa.parent == "JUPITER"
    assert earth.hill_radius() > 1.4e6
    assert bodies.get_body("NONEXISTENT") is None


def test_time_scales_roundtrip():
    ep = mdtime.Epoch.parse("2028-10-01T12:30:45.125")
    assert ep.scale == "UTC"
    assert mdtime.tai_minus_utc(ep.mjd) == pytest.approx(37.0, abs=1e-9)
    tt = ep.to_scale("TT")
    tai = ep.to_scale("TAI")
    assert (tt.mjd - tai.mjd) * 86400.0 == pytest.approx(32.184, abs=1e-6)
    gps = ep.to_scale("GPS")
    assert (tai.mjd - gps.mjd) * 86400.0 == pytest.approx(19.0, abs=1e-6)
    tdb = ep.to_scale("TDB")
    assert abs((tdb.mjd - tt.mjd) * 86400.0) < 0.002
    back = tdb.to_scale("UTC")
    assert abs(back.et - ep.et) < 1e-6
    tcg = tt.to_scale("TCG")
    tcb = tdb.to_scale("TCB")
    assert (tcg.mjd - tt.mjd) * 86400.0 > 0.5
    assert (tcb.mjd - tdb.mjd) * 86400.0 > 20.0
    assert 0.0 <= ep.era() < 2.0 * np.pi
    assert 0.0 <= ep.gmst() < 2.0 * np.pi
    ser = mdtime.offset_series(ep, ep + 86400.0 * 30, n=10)
    assert len(next(iter(ser.values()))) == 10


def test_time_vs_spice():
    from halo import spice
    spice.load_default()
    iso = "2028-10-01T12:30:45.000"
    ep = mdtime.Epoch.parse(iso)
    et_sp = float(spice.utc2et(iso))
    assert abs(ep.et - et_sp) < 2e-5


def test_elements_roundtrip_and_brouwer():
    mu = 398600.4418
    x_cart = np.array([6524.834, 6862.875, 6448.296, 4.901327, 5.533756, -1.976341])
    for kind in ("keplerian", "mee", "spherical", "cylindrical", "delaunay"):
        y = elements.convert(x_cart, "cartesian", kind, mu)
        back = elements.convert(y, kind, "cartesian", mu)
        assert np.allclose(back, x_cart, rtol=1e-10, atol=1e-8), kind
    # Retrograde MEE roundtrip
    x_ret = np.array([7000.0, 0.0, 0.0, 0.0, -7.2, 1.5])
    y_ret = elements.rv_to_mee(x_ret, mu, retrograde=True)
    assert np.allclose(elements.mee_to_rv(y_ret, mu, retrograde=True), x_ret, atol=1e-9)
    # Jacobian cart -> kep -> cart = I
    J1 = elements.jacobian(x_cart, "cartesian", "keplerian", mu)
    yk = elements.convert(x_cart, "cartesian", "keplerian", mu)
    J2 = elements.jacobian(yk, "keplerian", "cartesian", mu)
    assert np.allclose(J2 @ J1, np.eye(6), atol=1e-4)
    # Brouwer-Lyddane first-order J2 mean <-> osculating roundtrip to O(J2^2)
    coe = np.array([7078.0, 0.01, np.radians(51.6), 0.7, 1.2, 0.4])
    osc = elements.brouwer_mean_to_osculating(coe)
    mean_back = elements.osculating_to_brouwer_mean(osc)
    assert abs(osc[0] - coe[0]) > 1.0
    assert abs(mean_back[0] - coe[0]) < 0.05
    assert abs(mean_back[1] - coe[1]) < 1e-5
    assert abs(mean_back[2] - coe[2]) < 1e-5


def test_time_vs_godot():
    spacefd_py = Path("/opt/homebrew/Caskroom/miniconda/base/envs/spacefd/bin/python")
    if not spacefd_py.is_file():
        pytest.skip("spacefd GODOT env not present")
    code = """
import json
from godot.core import tempo
ep = tempo.Epoch("2028-10-01T12:00:00.000 UTC")
print(json.dumps({
    "mjd2000_tt": (ep.convertTo(tempo.TimeScale.TT) - tempo.Epoch("2000-01-01T00:00:00 TT")) / 86400.0,
    "mjd2000_tai": (ep.convertTo(tempo.TimeScale.TAI) - tempo.Epoch("2000-01-01T00:00:00 TAI")) / 86400.0,
    "et_tdb": ep.convertTo(tempo.TimeScale.TDB) - tempo.Epoch("2000-01-01T12:00:00 TDB"),
}))
"""
    res = subprocess.run([str(spacefd_py), "-c", code], capture_output=True, text=True, check=True)
    ref = json.loads(res.stdout.strip().splitlines()[-1])
    ep = mdtime.Epoch.parse("2028-10-01T12:00:00.000 UTC")
    assert abs((ep.to_scale("TT").mjd2000 - ref["mjd2000_tt"]) * 86400.0) < 1e-6
    assert abs((ep.to_scale("TAI").mjd2000 - ref["mjd2000_tai"]) * 86400.0) < 1e-6
    assert abs(ep.et - ref["et_tdb"]) < 2e-5
