"""From a body of the atlas to the page that designs a mission to it.

    from halo import route
    route.to_body("europa")     # Route(page="MoonToursPage", ...)

Bodies are addressed by their JPL designation, never by their name: "Halley"
is also an asteroid, "Europa" is also asteroid 52. The launch window, flyby
sequence and arrival suggested for each minor body are in data/targets.json,
written by tools/make_targets.py from JPL Horizons data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
PLANETS = ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune")
TOUR_MOONS = {"jupiter": ("io", "europa", "ganymede", "callisto"),
              "saturn": ("mimas", "enceladus", "tethys", "dione", "rhea", "titan", "iapetus"),
              "uranus": ("miranda", "ariel", "umbriel", "titania", "oberon"), "neptune": ("triton",)}


@dataclass(frozen=True)
class Route:
    body: str                              # atlas key
    page: str | None                       # page class, None when there is nothing to design
    target: str = ""                       # planet name or JPL designation
    name: str = ""                         # how to show it
    planet: str = ""                       # moons: the planet they orbit
    preset: dict = field(default_factory=dict)      # launch, tof, flybys, arrival
    note: str = ""


@lru_cache(maxsize=1)
def presets() -> dict:
    p = DATA / "targets.json"
    return json.loads(p.read_text(encoding="utf-8"))["targets"] if p.is_file() else {}


def preset(key: str) -> dict:
    """Launch window, flybys and arrival to start from; empty when there is none."""
    return presets().get(key, {}).get("preset", {})


# July 2028; the launch window may be moved freely, every month has good dates
MOON = dict(launch=[10409.0, 10439.0], arrival="Orbit insertion", rp=1837.4, ecc=0.0)


def to_body(key: str) -> Route:
    from .atlas_data import ATLAS_BY_KEY, JPL_ID
    key = key.lower()
    b = ATLAS_BY_KEY[key]
    parent = b.parent.lower()
    if key == "sun":
        return Route(key, None, note="The Sun is not a target: getting close to it is a matter of Venus flybys, as Parker Solar "
                                     "Probe did. See its trajectory under Missions.")
    if key == "earth":
        return Route(key, "OrbitBasicsPage", "Earth", "Earth")
    if key == "moon":
        return Route(key, "TransferPage", "MOON", "Moon", "Earth", MOON)
    if key in PLANETS:
        return Route(key, "TransferPage", b.name, b.name, preset=preset(key))
    if key in TOUR_MOONS.get(parent, ()):
        return Route(key, "MoonToursPage", key.upper(), b.name.split(" (")[0], b.parent, preset(parent),
                     f"The tour starts after arrival at {b.parent}; Interplanetary designs the flight there.")
    if parent in PLANETS or parent == "pluto":
        host = "pluto" if parent == "pluto" else parent
        return Route(key, "TransferPage", JPL_ID.get(host, b.parent), b.parent, b.parent, preset(host),
                     f"{b.name.split(' (')[0]} orbits {b.parent}: this is the flight to {b.parent}.")
    host = "didymos" if key == "dimorphos" else key
    return Route(key, "TransferPage", JPL_ID[host], ATLAS_BY_KEY[host].name.split(" (")[0], preset=preset(host))
