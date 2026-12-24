"""Write the propagation cases compared between halo and ESA GODOT.

    python tools/godot_compare/make_cases.py          (halo environment)

Each case fixes the centre, the point-mass bodies, their GMs, an optional
zonal J2 about the ICRF z axis, the initial state (km, km/s, ICRF = SPICE
J2000), the TDB epoch, the duration and the output step. Both codes read the
same ephemeris file (halo's kernels/de440s.bsp) and use the GMs written here,
so the comparison isolates the integrators and the force-model code.
Output: tests/data/godot_cases.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import spiceypy as sp

from halo import constants as C
from halo import missions as MS
from halo import orbit as O
from halo import spice

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "data" / "godot_cases.json"

# GODOT's Earth field file (share/test/eigen05c_80_sha.tab): header and C20 (normalised)
EIGEN05C = dict(radius=6378.1363, gm=398600.4415, c20_normalised=-0.484165270522e-3)
J2_EIGEN05C = -np.sqrt(5.0) * EIGEN05C["c20_normalised"]


def tdb(et):
    return sp.timout(float(et), "YYYY-MM-DDTHR:MN:SC.###### ::TDB") + " TDB"


def main():
    spice.load_default()
    cases = []
    kep = np.array([7000.0, 0.02, np.radians(50.0), 0.2, 0.3, 0.1])          # GODOT tutorial orbit
    mu_t = 398600.4418
    el = O.Elements(kep[0], kep[1], kep[2], kep[3], kep[4], float(O.mean_to_true(kep[5], kep[1])))
    et_t = float(sp.str2et("2030-01-01 00:00:00 TDB"))
    cases.append(dict(name="kepler_leo", title="Two-body LEO (7,000 km, e 0.02), 1 day", center="EARTH",
                      bodies=[], gm={"EARTH": mu_t}, j2=None, x0=list(el.state(mu_t)), et0=et_t, epoch=tdb(et_t),
                      days=1.0, step=60.0))
    mu_j = EIGEN05C["gm"]
    cases.append(dict(name="j2_leo", title="LEO with J2 about ICRF z (eigen05c C20), 2 days", center="EARTH",
                      bodies=[], gm={"EARTH": mu_j},
                      j2=dict(value=float(J2_EIGEN05C), radius=EIGEN05C["radius"]), x0=list(el.state(mu_j)),
                      et0=et_t, epoch=tdb(et_t), days=2.0, step=60.0))
    et_g = float(sp.str2et("2027-03-20 00:00:00 TDB"))
    g = O.Elements(42164.17, 0.0002, np.radians(0.05), 0.3, 0.0, 0.0)
    gm3 = {b: C.GM[b] for b in ("EARTH", "MOON", "SUN")}
    cases.append(dict(name="geo_moon_sun", title="GEO with Moon and Sun point masses (DE440), 10 days", center="EARTH",
                      bodies=["MOON", "SUN"], gm=gm3, j2=None, x0=list(g.state(gm3["EARTH"])), et0=et_g,
                      epoch=tdb(et_g), days=10.0, step=600.0))
    cases.append(dict(name="geo_full", title="GEO with J2, Moon and Sun, 10 days", center="EARTH",
                      bodies=["MOON", "SUN"], gm=dict(gm3, EARTH=mu_j),
                      j2=dict(value=float(J2_EIGEN05C), radius=EIGEN05C["radius"]), x0=list(g.state(mu_j)),
                      et0=et_g, epoch=tdb(et_g), days=10.0, step=600.0))
    e = MS.entry("CAPSTONE")
    if e is not None and e["available"]:
        MS.load(e)
        et_c = float(spice.utc2et("2024-12-08T19:12:28"))
        xc = np.asarray(spice.state(str(e["id"]), et_c, "MOON", "J2000"))
    else:
        raise SystemExit("CAPSTONE kernel needed (python tools/fetch_mission_kernels.py)")
    gmm = {b: C.GM[b] for b in ("MOON", "EARTH", "SUN")}
    cases.append(dict(name="nrho_capstone", title="CAPSTONE NRHO about the Moon (Earth, Sun), one period 6.5 days",
                      center="MOON", bodies=["EARTH", "SUN"], gm=gmm, j2=None, x0=list(xc), et0=et_c,
                      epoch=tdb(et_c), days=6.5, step=600.0))
    et_h = float(sp.str2et("2026-10-31 00:00:00 TDB"))
    xe = np.asarray(spice.state("EARTH", et_h, "SUN", "J2000"))
    xm = np.asarray(spice.state("MARS", et_h + 312 * C.DAY, "SUN", "J2000"))
    sol = O.lambert_between(xe, et_h, xm, et_h + 312 * C.DAY, C.GM["SUN"], maxrev=0)[0]
    from halo.propagate import kepler
    r10, v10 = kepler(xe[:3], sol["v1"], 10 * C.DAY, C.GM["SUN"])      # 10 days along the arc: clear of the Earth
    xh = np.r_[r10[0], v10[0]]
    et_h = et_h + 10 * C.DAY
    gmh = {"SUN": C.GM["SUN"], "EARTH": C.GM["EARTH"], "MOON": C.GM["MOON"], "VENUS": C.GM["VENUS"],
           "JUPITER_BARYCENTER": C.GM["JUPITER_BARYCENTER"], "MARS_BARYCENTER": C.GM["MARS_BARYCENTER"]}
    cases.append(dict(name="helio_earth_mars", title="Heliocentric Earth–Mars arc 10 d after departure (Earth, Moon, "
                                                     "Venus, Mars, Jupiter), 200 days",
                      center="SUN", bodies=["EARTH", "MOON", "VENUS", "MARS_BARYCENTER", "JUPITER_BARYCENTER"],
                      gm=gmh, j2=None, x0=list(xh),
                      et0=et_h, epoch=tdb(et_h), days=200.0, step=6 * 3600.0))
    meta = dict(ephemeris=str((ROOT / "kernels" / "de440s.bsp").resolve()),
                leapseconds=str((ROOT / "kernels" / "naif0012.tls").resolve()),
                note="ICRF = SPICE J2000; TDB epochs; GMs in km^3/s^2; J2 about ICRF z")
    OUT.write_text(json.dumps(dict(meta=meta, cases=cases), indent=1))
    print(f"wrote {OUT}: {len(cases)} cases")


if __name__ == "__main__":
    main()
