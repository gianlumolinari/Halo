"""Terminal encounter conditions in the ephemeris refinement (improvement
plan, package 3): a specified planetary flyby, a missed aim point, direct
Earth entry against an outbound crossing of the same radius, a departure from
an asteroid below the former 0.5 km/s cutoff; feasibility and minimum-Delta-v
paths; continuity, terminal condition and optimizer status reported apart."""
import numpy as np
import pytest

from halo import constants as C
from halo import workflows as S
from halo.refine import Terminal, crossing_conditions, entry_interface_state, refine_mga, terminal_report

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(scope="module")
def mars_flyby():
    b = S.BodySet()
    spec = S.MGASpec("EARTH", [], "MARS", (S.date_to_mjd2000("2030-09-01"), S.date_to_mjd2000("2031-03-01")),
                     [(150, 400)], arrival="flyby", gens=300, restarts=2)
    sol = S.design_mga(spec, b, progress=lambda *_: None, top=1)["solutions"][0]
    prob, _ = S._spice_problem(spec.sequence, b, spec.launch, spec.tof, span=(spec.launch[0] - 30, spec.launch[1] + 460),
                               encoding="mga-1dsm", vinf=(0, 4), vinf_free=4, arrival="flyby", flyby_model="periapsis")
    return prob, sol


@pytest.fixture(scope="module")
def sg344_return():
    b = S.BodySet()
    e = S.find_in_catalog("2000 SG344")
    tg = S.catalog_target(e)
    b.add(tg)
    w = e["rendezvous_windows"][0]
    r = S.design_sample_return(tg.key, b, (w["dep_mjd"] - 60, w["dep_mjd"] + 60), (0.6 * w["tof"], 1.5 * w["tof"]),
                               gens=300, restarts=2, top=1, progress=lambda *_: None)
    m = r["solutions"][0]
    rp_ = m["return_problem"]
    prob, _ = S._spice_problem([tg.key, "EARTH"], b, rp_["t0"], [rp_["tof"]],
                               span=(rp_["t0"][0] - 30, rp_["t0"][1] + rp_["tof"][1] + 60), encoding="mga-1dsm",
                               vinf=(0, rp_["vinf_dep_max"]), add_vinf_dep=True, arrival="flyby",
                               flyby_model="periapsis", add_vinf_arr=False)
    return prob, m


@pytest.mark.parametrize("mode", ["feasibility", "min-dv"])
def test_specified_mars_flyby(mars_flyby, mode):
    prob, sol = mars_flyby
    term = Terminal(kind="flyby", rp=C.RADIUS["MARS"] + 1000.0, beta=np.radians(30.0))
    res, info = refine_mga(prob, sol["x"], terminal=term, mode=mode, nlp="ipopt")
    T = info["terminal"]
    assert res.converged and info["accepted"] and T["ok"]
    assert abs(T["rp_error_km"]) <= term.tol_rp_km and abs(T["beta_error_deg"]) <= term.tol_beta_deg
    assert info["repropagation"]["max_position_error_km"] < 1.0
    assert info["optimizer"]["converged"]


def test_missed_aim_point_fails_acceptance(mars_flyby):
    """A converged leg checked against a different declared aim: kept for
    diagnosis, but the terminal condition (and so acceptance) fails."""
    prob, sol = mars_flyby
    res, info = refine_mga(prob, sol["x"], terminal=Terminal(kind="flyby", rp=C.RADIUS["MARS"] + 1000.0, beta=0.5))
    assert info["accepted"]
    other = Terminal(kind="flyby", rp=C.RADIUS["MARS"] + 3000.0, beta=0.5)
    T = terminal_report(prob, res, info["eph"], other)
    assert not T["ok"] and abs(T["rp_error_km"] + 2000.0) < 5.0


@pytest.mark.parametrize("mode", ["feasibility", "min-dv"])
def test_direct_earth_entry_after_asteroid_departure(sg344_return, mode):
    """Return leg from 2000 SG344 (departure v_inf below the former 0.5 km/s
    cutoff, from the asteroid's state after the stay) to the inbound 125 km
    entry interface at the declared flight-path angle."""
    prob, m = sg344_return
    assert m["nodes"][2]["vinf_out"] < 0.5
    term = Terminal(kind="entry", gamma_deg=-8.2)
    res, info = refine_mga(prob, m["return_problem"]["x_return"], terminal=term, mode=mode, nlp="ipopt")
    T = info["terminal"]
    assert res.converged and info["accepted"] and T["inbound"]
    assert abs(T["altitude_km"] - 125.0) <= term.tol_alt_km and abs(T["gamma_deg"] + 8.2) <= term.tol_gamma_deg
    assert T["speed"] == pytest.approx(np.sqrt(m["entry_vinf"]**2 + 2 * C.GM["EARTH"] / (C.RADIUS["EARTH"] + 125)), abs=0.1)
    assert info["repropagation"]["max_position_error_km"] < 1.0 and info["vinf_dep"] < 0.5


def test_outbound_crossing_is_not_an_entry():
    mu = C.GM["EARTH"]
    ei, _, _ = entry_interface_state(np.array([1.0, -0.8, 0.6]), C.RADIUS["EARTH"] + 125.0, -8.2, 0.3, mu)
    inbound = crossing_conditions(ei, mu, C.RADIUS["EARTH"])
    outbound = crossing_conditions(np.r_[ei[:3], -ei[3:]], mu, C.RADIUS["EARTH"])
    assert inbound["inbound"] and abs(inbound["gamma_deg"] + 8.2) < 1e-9
    assert not outbound["inbound"] and abs(outbound["gamma_deg"] - 8.2) < 1e-9
    assert abs(outbound["altitude_km"] - 125.0) < 1e-6          # same radius, opposite direction


def test_app_refinement_reports_checks_separately(sg344_return):
    """The app's refinement of the sample return: outbound rendezvous and
    return entry, each with continuity, terminal and optimizer fields."""
    prob, m = sg344_return
    b = S.BodySet()
    tg = S.catalog_target(S.find_in_catalog("2000 SG344"))
    b.add(tg)
    e = S.find_in_catalog("2000 SG344")
    w = e["rendezvous_windows"][0]
    r = S.design_sample_return(tg.key, b, (w["dep_mjd"] - 60, w["dep_mjd"] + 60), (0.6 * w["tof"], 1.5 * w["tof"]),
                               gens=300, restarts=2, top=1, progress=lambda *_: None)
    sol = r["solutions"][0]
    R = S.refine_transfer(r["spec"], b, sol["x"], sample_return=sol["return_problem"], progress=lambda *_: None)
    out, ret = R["parts"]
    assert out["terminal"]["kind"] == "rendezvous" and out["terminal"]["position_error_km"] < 1.0
    assert ret["terminal"]["kind"] == "entry" and ret["terminal"]["inbound"] and ret["accepted"]
    for p in (out, ret):
        assert set(p["continuity"]) == {"residual", "reprop_position_km", "reprop_velocity_ms"}
        assert "converged" in p["optimizer"]
