"""Write the flights compared between Halo and NASA GMAT.

    python tools/gmat_compare/make_cases.py --gmat "~/Applications/GMAT R2026a"

Six cases are those already flown in ESA GODOT (tests/data/godot_cases.json).
Five are added: a transfer from low Earth orbit past the Moon at 100 km, the
(3,1) Earth-Moon cycler of AAS 25-621 flown for one period, two geostationary
orbits with the pressure of the sunlight, one of them through the Earth's
shadow, and a low orbit in a gravity field of degree and order 4 that turns.

The planets come from DE421, because GMAT ships it in both forms: GMAT reads
its own binary file, Halo reads JPL's de421.bsp. GMAT also reads SPK files, but
then turns them from ICRF to its J2000 axes by an angle that changes with
time, which moves its Moon by up to 80 m and its Sun by 17 km.
Output: tests/data/gmat_cases.json and src/halo/data/spk/de421_excerpt.bsp.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import spiceypy as sp

from halo import constants as C
from halo import fidelity, moon_transfer, spice
from halo.gravity import GravityField

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"
KERNEL = ROOT / "src" / "halo" / "data" / "spk" / "de421_excerpt.bsp"
BODIES = (1, 2, 3, 4, 5, 10, 301, 399, 199, 299)


def moon_flyby() -> dict:
    et0 = float(sp.str2et("2028-10-01 00:00:00 TDB"))
    s = moon_transfer.integrate(moon_transfer.search(et0, et0 + 10 * C.DAY)["solutions"][0])
    x0 = np.asarray(s["integrated"]["states"][0])
    return dict(name="moon_flyby", title="Low Earth orbit to the Moon, past it at 100 km, and three days on", center="EARTH",
                bodies=["MOON", "SUN"], gm={b: C.GM[b] for b in ("EARTH", "MOON", "SUN")}, j2=None, x0=x0.tolist(),
                et0=s["et_dep"], days=float(np.ceil(s["tof"] / C.DAY + 3.0)), step=600.0)


def cycler() -> dict:
    a = fidelity.MISSION_ARCHETYPES["(3,1) cycler, Earth–Moon"]
    et0 = float(spice.utc2et(a.epoch_utc))
    x0 = spice.synodic_to_inertial(np.array(a.seed_data[:6]), et0, "EARTH", "MOON", "J2000")
    return dict(name="cycler_31", title="Earth-Moon (3,1) cycler, one period of 64 days", center="EARTH", bodies=["MOON", "SUN"],
                gm={b: C.GM[b] for b in ("EARTH", "MOON", "SUN")}, j2=None, x0=x0.tolist(), et0=et0, days=64.0, step=3600.0)


SRP = dict(cr=1.3, area_m2=20.0, mass_kg=1000.0, flux=1367.0)


def sunlight(name: str, title: str, date: str, days: float) -> dict:
    """A geostationary spacecraft with the pressure of the sunlight. In March it passes through the Earth's shadow every day, in June never."""
    return dict(name=name, title=title, center="EARTH", bodies=["MOON", "SUN"], gm={b: C.GM[b] for b in ("EARTH", "MOON", "SUN")}, j2=None, srp=SRP,
                shadow_radius=6378.1363, x0=[42164.17, 0.0, 0.0, 0.0, 3.074661, 0.0], et0=float(spice.utc2et(date)), days=days, step=900.0)


def field() -> dict:
    """The Earth's field of degree and order 4 (EIGEN-6S), turning about J2000 z."""
    g = GravityField.from_file(ROOT / "kernels" / "eigen-6s.gfc", degree=4)
    return dict(name="leo_field_4", title="Low orbit in the turning gravity field of degree and order 4", center="EARTH", bodies=[], gm={"EARTH": g.mu}, j2=None,
                field=dict(degree=4, radius=g.radius, C=g.C.tolist(), S=g.S.tolist(), turn=[190.147, 360.9856235]),
                x0=[6778.0, 0.0, 0.0, 0.0, 4.78, 5.95], et0=float(spice.utc2et("2028-10-01T00:00:00")), days=1.0, step=60.0)


def excerpt(source: Path, out: Path, cases: list[dict]):
    """The records of DE421 that the cases need, copied unchanged."""
    spans = []
    for a, b in sorted((c["et0"] - 3 * C.DAY, c["et0"] + (c["days"] + 3) * C.DAY) for c in cases):
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    out.unlink(missing_ok=True)
    old = sp.spklef(str(source))
    new = sp.spkopn(str(out), "DE421 excerpt", 0)
    sp.dafbfs(old)
    segments = []
    while sp.daffna():
        s = sp.dafgs(5)
        dc, ic = sp.dafus(s, 2, 6)
        if ic[0] in BODIES:
            segments.append((s.copy(), dc, ic, sp.dafgn(40)))
    for s, dc, ic, name in segments:
        for a, b in spans:
            a_, b_ = max(a, dc[0]), min(b, dc[1])
            if a_ < b_:
                sp.spksub(old, s, name, a_, b_, new)
    sp.spkcls(new)
    sp.spkuef(old)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gmat", default="~/Applications/GMAT R2026a")
    a = ap.parse_args()
    spice.load_default()
    keep = ("name", "title", "center", "bodies", "gm", "j2", "x0", "et0", "days", "step")
    old = json.loads((DATA / "godot_cases.json").read_text(encoding="utf-8"))["cases"]
    cases = [{k: c[k] for k in keep} for c in old] + [
        moon_flyby(), cycler(), sunlight("geo_sunlight", "Geostationary orbit with the pressure of the sunlight, in June", "2028-06-21T00:00:00", 5.0),
        sunlight("geo_shadow", "Geostationary orbit with the pressure of the sunlight and the Earth's shadow, in March", "2028-03-20T00:00:00", 3.0), field()]
    for c in cases:
        c["title"] = c["title"].replace("–", "-").replace("DE440", "DE421")
    source = Path(a.gmat).expanduser() / "data" / "planetary_ephem" / "spk" / "de421.bsp"
    excerpt(source, KERNEL, cases)
    meta = dict(ephemeris="DE421", kernel="de421_excerpt.bsp",
                note="J2000 axes, TDB, km, km/s, km^3/s^2; J2 about a fixed axis along J2000 z")
    (DATA / "gmat_cases.json").write_text(json.dumps(dict(meta=meta, cases=cases), indent=1), encoding="utf-8")
    print(f"{len(cases)} cases, excerpt {KERNEL.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
