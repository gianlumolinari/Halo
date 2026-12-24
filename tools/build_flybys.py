"""Write src/halo/data/flybys.json: flybys that took place, for the lesson on gravity assists.

    python tools/build_flybys.py

For each one: the spacecraft about the planet at the closest point, from JPL Horizons (Voyager 2: NAIF kernel), and
from it the hyperbola there (v_inf, altitude, direction of B); the planet about the Sun from DE440; and the orbit
about the Sun that the spacecraft really had some weeks before and after, to compare the result of the lesson with.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from halo import constants as C
from halo import flyby_steps as F
from halo import spice
from halo.refine import bplane_from_state

spec = importlib.util.spec_from_file_location("build_mission_data", Path(__file__).with_name("build_mission_data.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

# key: name, Horizons target, planet, day of the flyby, days before and after at which the orbit about the Sun is taken, what it was for
FLYBYS = {
    "voyager2-jupiter": ("Voyager 2 at Jupiter, 1979", -32, "jupiter", "1979-07-09", 300, "on to Saturn"),
    "ulysses-jupiter": ("Ulysses at Jupiter, 1992", -55, "jupiter", "1992-02-08", 300, "out of the ecliptic, over the poles of the Sun"),
    "galileo-earth": ("Galileo at the Earth, 1990", -77, "earth", "1990-12-08", 30, "a larger orbit, towards a second flyby two years later"),
    "cassini-earth": ("Cassini at the Earth, 1999", -82, "earth", "1999-08-18", 30, "on to Jupiter and Saturn"),
    "juno-earth": ("Juno at the Earth, 2013", -61, "earth", "2013-10-09", 30, "on to Jupiter"),
    "rosetta-mars": ("Rosetta at Mars, 2007", -226, "mars", "2007-02-25", 30, "back to the Earth for the next flyby"),
    "solo-venus": ("Solar Orbiter at Venus, 2025", -144, "venus", "2025-02-18", 30, "a tilted orbit, to see the poles of the Sun"),
}


def closest(target, planet, day):
    """(et, state about the planet) at the closest point: a day in minutes, then the hyperbola of the closest minute."""
    from scipy.optimize import minimize_scalar

    from halo.propagate import kepler
    t0 = M.seconds(day) - 0.5 * C.DAY
    et, X = M.horizons(target, planet)(t0, t0 + 2 * C.DAY, 2880)
    k = int(np.argmin(np.linalg.norm(X[:, :3], axis=1)))
    mu = C.GM[planet.upper()]
    q = minimize_scalar(lambda s: np.linalg.norm(np.ravel(kepler(X[k, :3], X[k, 3:], s, mu))[:3]), bounds=(-90, 90), method="bounded",
                        options=dict(xatol=1e-6))
    return et[k] + q.x, np.ravel(kepler(X[k, :3], X[k, 3:], q.x, mu))


def main():
    spice.load_default()
    out = {}
    for key, (name, target, planet, day, days, why) in FLYBYS.items():
        et, x = closest(target, planet, day)
        P = planet.upper()
        vinf, rp, beta = bplane_from_state(x, C.GM[P])
        pl = spice.state("EARTH" if P == "EARTH" else P if P == "VENUS" else P + " BARYCENTER", et, "SUN", "ECLIPJ2000")
        pl = np.ravel(pl)
        real = {}
        for w, d in (("before", -days), ("after", days)):
            _, X = M.horizons(target, "sun")(et + d * C.DAY, et + (d + 1) * C.DAY, 1)
            o = F.orbit(X[0, :3], X[0, 3:])
            real[w] = dict(days=d, a_au=float(o["a"]) / C.AU, e=float(o["e"]), i_deg=float(o["i"]))
        b = F.build(P, pl[:3], pl[3:], vinf, rp - C.RADIUS[P], beta)
        out[key] = dict(name=name, planet=P, utc=spice.et2utc(et, "ISOC", 0)[:16].replace("T", " "), why=why, r_planet=[round(float(q), 3) for q in pl[:3]],
                        v_planet=[round(float(q), 9) for q in pl[3:]], vinf_in=[round(float(q), 9) for q in vinf], altitude=round(float(rp - C.RADIUS[P]), 3),
                        theta_deg=round(float(np.degrees(beta)) % 360, 6), real=real,
                        source="NAIF kernels of Voyager 2" if target == -32 else f"JPL Horizons, target {target}; planet: DE440")
        print(f"{name}: altitude {rp - C.RADIUS[P]:,.0f} km, v_inf {np.linalg.norm(vinf):.3f} km/s, turn {np.degrees(b['turn']):.1f} deg")
        for w in ("before", "after"):
            q = b[w]
            print(f"   {w:6s} lesson a {q['a'] / C.AU:8.3f} au e {q['e']:.4f} i {q['i']:6.2f} | flown a {real[w]['a_au']:8.3f} e {real[w]['e']:.4f} i {real[w]['i_deg']:6.2f}")
    F.DATA.write_text(json.dumps(dict(about=__doc__.split("\n\n")[2].strip(), flybys=out), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
