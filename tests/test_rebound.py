"""Halo against the N-body code REBOUND. Its answers are stored (tools/rebound_compare); REBOUND itself is not needed."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from halo import checks

DATA = Path(__file__).parent / "data"
SAME_STEPS = {"kepler_2": 5e-11, "kepler_4": 5e-11, "kepler_6": 5e-11, "kepler_8": 5e-11, "hilda": 5e-9}     # rounding only


def _stored():
    return json.loads((DATA / "rebound_cases.json").read_text(encoding="utf-8")), json.loads((DATA / "rebound_reference.json").read_text(encoding="utf-8"))


def test_the_stored_answers_belong_to_the_stored_cases():
    cases, ref = _stored()
    assert ref["cases_sha256"] == hashlib.sha256((DATA / "rebound_cases.json").read_bytes()).hexdigest()
    shown = json.loads((checks.DATA / "checks_rebound.json").read_text(encoding="utf-8"))
    assert shown["version"] == ref["version"] and set(shown["cases"]) == set(ref["cases"]) == {c["name"] for c in cases}
    for c in cases:
        assert shown["cases"][c["name"]]["answer"] == ref["cases"][c["name"]][-1] and shown["cases"][c["name"]]["x0"] == c["x0"]


@pytest.mark.parametrize("name", SAME_STEPS)
def test_the_same_steps_give_the_same_numbers(name):
    assert checks.rebound_differences()[name][2] < SAME_STEPS[name]


@pytest.mark.parametrize("name", ["dro", "halo"])
def test_three_body_problem_against_ias15(name):
    assert checks.rebound_differences()[name][2] < 2e-11


def test_oterma_past_jupiter():
    """Planets from DE440 in Halo, integrated in REBOUND. Both stay near JPL's path of the real comet, which also feels its own gas."""
    from halo import constants as C
    from halo import oterma
    cases, ref = _stored()
    c = next(c for c in cases if c["name"] == "oterma")
    assert checks.rebound_differences()["oterma"][2] < 1000.0                                          # km after 20 years
    et = c["et0"] + np.array(c["years"]) * oterma.YEAR
    _, real, jupiter = oterma._heliocentric(et / oterma.YEAR + 2000.0)
    assert np.linalg.norm(real[:, :3] - jupiter[:, :3], axis=1).min() < 0.5 * C.AU
    assert np.linalg.norm(np.array(ref["cases"]["oterma"])[:, :3] - real[:, :3], axis=1).max() < 3e4


def test_rows_of_the_page():
    rows = checks.run("rebound")
    assert len(rows) == 8 and all(r.ok for r in rows)
