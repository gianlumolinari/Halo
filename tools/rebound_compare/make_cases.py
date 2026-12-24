"""Initial states for the comparison with REBOUND, in full precision, and the numbers that the app shows."""
import json
import sys
from pathlib import Path

import numpy as np

from halo import constants as C
from halo import oterma, spice
from halo import steppers as S

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"
# The weights of REBOUND's leapfrog of order 6 and 8 (Blanes and Casas, A Concise Introduction to Geometric Numerical Integration, 2016).
# Halo's own methods of these orders have others, so Halo takes these for the comparison.
LF6 = (0.1867, 0.5554970237124784, 0.1294669489134754, -0.843265623387734)
LF8 = (0.128865979381443, 0.581514087105251, -0.410175371469850, 0.1851469357165877, -0.4095523434208514, 0.1444059410800120, 0.2783355003936797, 0.3149566839162949)
PLANETS = ("MERCURY", "VENUS", "EARTH_BARYCENTER", "MARS_BARYCENTER", "JUPITER_BARYCENTER", "SATURN_BARYCENTER", "URANUS_BARYCENTER", "NEPTUNE_BARYCENTER")


def cases():
    out = []
    p = S.kepler(0.5)
    for order, n, weights in ((2, 500, S.METHODS["leapfrog"].weights), (4, 200, S.METHODS["yoshida4"].weights), (6, 60, S._mirror(LF6)), (8, 40, S._mirror(LF8))):
        out.append(dict(name=f"kepler_{order}", kind="leapfrog", weights=weights, order=order, gm1=p.gm1, x0=p.x0.tolist(), period=p.period, steps=n, revolutions=20))
    p = S.hilda()
    out.append(dict(name="hilda", kind="whfast", method="wisdom_holman", gm1=p.gm1, gm2=p.gm2, x0=p.x0.tolist(), period=p.period, steps=60, revolutions=200))
    for key, n in (("dro", 5), ("halo", 1)):
        p = S.PROBLEMS[key]()
        out.append(dict(name=key, kind="ias15", gm1=p.gm1, gm2=p.gm2, x0=p.x0.tolist(), period=p.period, revolutions=n))
    et = _node(1950.0)
    _, x, _ = oterma._heliocentric(et / oterma.YEAR + 2000.0)
    bodies = {b: dict(gm=C.GM[b], x=spice.state(b, np.array([et]), "SUN", "ECLIPJ2000").ravel().tolist()) for b in PLANETS}
    out.append(dict(name="oterma", kind="planets", et0=et, gm_sun=C.GM["SUN"], x0=x[0].tolist(), planets=bodies, years=[2.5 * k for k in range(1, 9)]))
    return out


def _node(year):
    """The stored epoch closest to a year: there the state is JPL's own, without interpolation."""
    t = oterma.load_mission_kernel("oterma").phases[0].states[0]
    return float(t[np.argmin(np.abs(t - oterma.et_of(year)))])


if __name__ == "__main__":
    spice.load_default()
    if "--checks" in sys.argv:
        ref = json.loads((DATA / "rebound_reference.json").read_text(encoding="utf-8"))
        out = {c["name"]: {**c, "answer": ref["cases"][c["name"]][-1]} for c in json.loads((DATA / "rebound_cases.json").read_text(encoding="utf-8"))}
        (ROOT / "src" / "halo" / "data" / "checks_rebound.json").write_text(json.dumps(dict(version=ref["version"], cases=out), indent=1), encoding="utf-8")
    else:
        (DATA / "rebound_cases.json").write_text(json.dumps(cases(), indent=1), encoding="utf-8")
