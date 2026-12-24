"""Classical tour tools against the JUICE reference tour (CReMA 5.2, ESA SPICE
kernels). Skipped when the kernels are not in kernels/tours/ (fetch with
``halo kernels fetch tours/juice_crema_5_2_v01.bsp
tours/noe-5-2023_20200101_20500101.bsp``)."""
from pathlib import Path

import numpy as np
import pytest

from halo import tours

K = Path(__file__).resolve().parents[1] / "kernels"
KERNELS = [K / "naif0012.tls", K / "tours" / "noe-5-2023_20200101_20500101.bsp",
           K / "tours" / "juice_crema_5_2_v01.bsp"]
pytestmark = pytest.mark.skipif(not all(k.is_file() for k in KERNELS), reason="JUICE tour kernels not present")
DEG = np.degrees


@pytest.fixture(scope="module")
def fl():
    return tours.classify_legs(tours.flybys_from_spk(KERNELS, -28, "JUPITER", "2031-07-01", "2034-12-01",
                                                     alt_max=60000.0))


def test_tour_flyby_counts_and_altitudes(fl):
    count = {m: sum(f["moon"] == m for f in fl) for m in ("GANYMEDE", "EUROPA", "CALLISTO")}
    assert count == {"GANYMEDE": 10, "EUROPA": 2, "CALLISTO": 23}
    europa = [f for f in fl if f["moon"] == "EUROPA"]
    assert all(f["altitude"] == pytest.approx(400.0, abs=5.0) for f in europa)
    assert min(f["altitude"] for f in fl if f["moon"] == "CALLISTO") == pytest.approx(200.0, abs=2.0)
    assert fl[0]["moon"] == "GANYMEDE" and fl[0]["utc"].startswith("2031-07-21")


def test_patched_period_after_each_flyby(fl):
    """Planet-centred period after the flyby: patched model against the
    kernel, for flybys with v_inf above 5 km/s and below 10 000 km."""
    sel = [f for f in fl if f["vinf"] > 5.0 and f["altitude"] < 10000.0 and np.isfinite(f["period_patched"])]
    assert len(sel) >= 20
    err = np.array([f["period_patched"] / f["period_spk"] - 1.0 for f in sel])
    assert np.max(np.abs(err)) < 0.015
    assert np.median(np.abs(err)) < 0.003


def test_callisto_cranking_phase(fl):
    """The 200 km Callisto flybys on the 1:1 resonance: pump angle of the
    resonance and the crank change per flyby at the altitude limit."""
    callisto = tours.MoonSystem.system("JUPITER")["CALLISTO"]
    seq = [f for f in fl if f["utc"][:10] in ("2032-09-10", "2032-09-27", "2032-10-14", "2032-10-30")]
    assert len(seq) == 4 and all(f["leg"] == "1:1" for f in seq[:3])
    V = float(np.mean([f["vinf"] for f in seq]))
    pump = tours.pump_for_period(callisto, V, callisto.period)
    assert all(abs(DEG(f["pump_out"] - pump)) < 0.5 for f in seq)
    steps = DEG(np.diff([f["crank_out"] for f in seq]))
    assert np.allclose(steps, DEG(tours.max_crank_step(callisto, V, pump, 200.0)), atol=0.15)
    for f in seq:
        assert DEG(f["turn"]) == pytest.approx(DEG(tours.max_turn(callisto, f["vinf"], f["altitude"])), abs=1e-6)


def test_callisto_pi_transfers(fl):
    """Two non-resonant Callisto returns of the tour against ``pi_transfers``."""
    callisto = tours.MoonSystem.system("JUPITER")["CALLISTO"]
    for day, k, via in (("2032-11-16", 2, "apoapsis"), ("2033-05-10", 1, "periapsis")):
        f = next(x for x in fl if x["utc"].startswith(day))
        assert f["leg"] == f"pi {k}"
        s = next(x for x in tours.pi_transfers(callisto, f["vinf"]) if x["k"] == k and x["via"] == via)
        assert s["period"] == pytest.approx(f["period_spk"], rel=0.01)
        assert DEG(s["pump"]) == pytest.approx(DEG(f["pump_out"]), abs=1.0)
        # crank up to the mirror solution
        assert abs(DEG(s["crank_depart"])) == pytest.approx(abs(DEG(f["crank_out"])), abs=2.0)
        # and the crank is reversed at the next encounter
        nxt = fl[fl.index(f) + 1]
        d = (nxt["crank_in"] - f["crank_out"] + np.pi) % (2.0 * np.pi) - np.pi
        assert abs(abs(DEG(d)) - 180.0) < 3.0


def test_resonant_legs_pump_angles(fl):
    """For every resonant leg at v_inf above 3 km/s the pump angle of that
    resonance in the circular coplanar model is within 1 deg of the tour's."""
    J = tours.MoonSystem.system("JUPITER")
    n_checked = 0
    for f in fl:
        # the first flyby is followed by the insertion burn, so its leg is not ballistic
        if ":" not in f["leg"] or f["vinf"] < 3.0 or not np.isfinite(f["period_patched"]):
            continue
        # the Europa pair is at the edge of the v_inf sphere (pump near 0), where the
        # period is stationary in the pump angle and the angle is not determined by it
        if f["moon"] == "EUROPA":
            continue
        n, m = (int(x) for x in f["leg"].split(":"))
        if m == 0:
            continue
        pump = tours.pump_for_period(J[f["moon"]], f["vinf"], n / m * f["moon_period"])
        assert pump is not None and abs(DEG(pump - f["pump_out"])) < 1.0, f["utc"]
        n_checked += 1
    assert n_checked >= 10
