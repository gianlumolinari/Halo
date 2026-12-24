"""Propagate the comparison cases with ESA GODOT and store the reference states.

    conda run -n spacefd python tools/godot_compare/run_godot.py

Reads tests/data/godot_cases.json (written by make_cases.py in the halo
environment), builds one GODOT universe per case from the same ephemeris file
and GMs (Newtonian point masses in BCRS, no relativity; J2 from GODOT's
eigen05c field at degree 2, order 0, on ICRF axes), propagates with
cosmos.BallisticPropagator and writes tests/data/godot_reference.json.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import godot
from godot import cosmos
from godot.core import tempo, util

util.suppressLogger()
ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tests" / "data" / "godot_cases.json"
OUT = ROOT / "tests" / "data" / "godot_reference.json"
GODOT_TEST = Path(godot.__file__).parent / "share" / "test"
POINT = {"EARTH": "Earth", "MOON": "Moon", "SUN": "Sun", "VENUS": "Venus", "MARS_BARYCENTER": "MarsBarycenter",
         "JUPITER_BARYCENTER": "JupiterBarycenter"}
TOL = 1e-13


def universe(case, ephem):
    names = [case["center"]] + list(case["bodies"])
    data = {f"{POINT[b]}GM": f"{case['gm'][b]!r} km^3/s^2" for b in names}
    bodies, grav = [], []
    for b in names:
        if b == case["center"] and case.get("j2"):
            bodies.append({"name": "CentreJ2", "point": POINT[b], "gravity": ["CentreField"], "gm": "CentreField"})
            grav.append("CentreJ2")
        else:
            bodies.append({"name": f"{POINT[b]}Body", "point": POINT[b], "gm": f"{POINT[b]}GM"})
            grav.append(f"{POINT[b]}Body")
    cfg = {
        "version": "3.0",
        "spacetime": {"system": "BCRS", "ephem": "de"},
        "ephemeris": [{"name": "de", "files": [ephem]}],
        "frames": [{"name": "de", "type": "Ephem", "config": {"source": "de"}}],
        "constants": {"data": data},
        "bodies": bodies,
        "gravity": [{"name": "model", "bodies": grav}],
        "dynamics": [{"name": "dyn", "type": "SystemGravity", "config": {"model": "model"}}],
        "spacecraft": [{"name": "SC", "mass": "1000 kg"}],
    }
    if case.get("j2"):
        cfg["sphericalHarmonics"] = [{"name": "CentreField", "type": "File",
                                      "config": {"point": POINT[case["center"]], "axes": "ICRF", "degree": 2,
                                                 "order": 0, "file": str(GODOT_TEST / "eigen05c_80_sha.tab")}}]
    return cosmos.Universe(cfg)


def main():
    raw_cases = CASES.read_bytes()
    spec = json.loads(raw_cases)
    ephem = spec["meta"]["ephemeris"]
    out = dict(godot_version=getattr(godot, "__version__", "?"), tolerance=TOL, propagator="cosmos.BallisticPropagator",
               cases_sha256=hashlib.sha256(raw_cases).hexdigest(), cases={})
    for case in spec["cases"]:
        t_start = time.perf_counter()
        uni = universe(case, ephem)
        t0 = tempo.Epoch(case["epoch"])
        t1 = t0 + case["days"] * 86400.0
        prop = cosmos.BallisticPropagator(uni, "SC", "dyn", t0, POINT[case["center"]], tol=TOL)
        prop.setMaxSteps(5_000_000)
        prop.compute(np.array(case["x0"], float), 0.0, t1)
        ts = np.arange(0.0, case["days"] * 86400.0 + 0.5, case["step"])
        X = np.array([uni.frames.vector6(POINT[case["center"]], "SC", "ICRF", t0 + float(s)) for s in ts])
        out["cases"][case["name"]] = dict(t=ts.tolist(), x=X.tolist(), seconds=time.perf_counter() - t_start)
        print(f"{case['name']:18s} {len(ts):5d} states  {time.perf_counter() - t_start:6.2f} s  "
              f"|r_end| {np.linalg.norm(X[-1, :3]):,.3f} km")
        del prop, uni
    OUT.write_text(json.dumps(out))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
