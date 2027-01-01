"""The motion of the primaries of a three-body system from ephemerides, for the transition of orbits from the CR3BP to an ephemeris model.

System            centre    other bodies                      ephemeris
Sun-planet        Sun       the planet and its strong neighbours   DE440 (barycentres of the planetary systems)
Earth-Moon        Earth     Moon, Sun                          DE440
Jupiter-moon      Jupiter   the four large moons, Sun          NOE-5-2023 (IMCCE) when it is installed, else JPL Horizons
Saturn-, Neptune-, Pluto-moon: the moons that matter, Sun      JPL Horizons vectors, fetched once and kept in the cache

A planet with moons is the centre itself, not the barycentre of its system. The oblateness J2 of Jupiter, Saturn and Neptune
is part of the model: near Enceladus it changes the period by more than the Sun does.
"""
from __future__ import annotations

import datetime as _dt
from contextlib import contextmanager

import numpy as np
import spiceypy as sp

from . import constants as C
from . import spice

# J2 and its reference radius [km]: Jupiter Iess et al. (2018), Saturn Iess et al. (2019), Neptune Jacobson (2009)
OBLATENESS = {"JUPITER": (0.014696572, 71492.0), "SATURN": (0.016290573, 60330.0), "NEPTUNE": (0.00340843, 25225.0)}

SYSTEMS = {
    "earth-moon": dict(center="EARTH", bodies=("MOON", "SUN")),
    "sun-venus": dict(center="SUN", bodies=("VENUS", "EARTH", "JUPITER")),
    "sun-earth": dict(center="SUN", bodies=("EARTH", "MOON", "JUPITER")),
    "sun-mars": dict(center="SUN", bodies=("MARS", "JUPITER")),
    "sun-jupiter": dict(center="SUN", bodies=("JUPITER", "SATURN")),
    "sun-saturn": dict(center="SUN", bodies=("SATURN", "JUPITER")),
    "jupiter-io": dict(center="JUPITER", bodies=("IO", "EUROPA", "GANYMEDE", "CALLISTO", "SUN")),
    "jupiter-europa": dict(center="JUPITER", bodies=("EUROPA", "IO", "GANYMEDE", "CALLISTO", "SUN")),
    "jupiter-ganymede": dict(center="JUPITER", bodies=("GANYMEDE", "IO", "EUROPA", "CALLISTO", "SUN")),
    "jupiter-callisto": dict(center="JUPITER", bodies=("CALLISTO", "IO", "EUROPA", "GANYMEDE", "SUN")),
    "saturn-titan": dict(center="SATURN", bodies=("TITAN", "SUN")),
    "saturn-enceladus": dict(center="SATURN", bodies=("ENCELADUS", "DIONE", "TITAN", "SUN")),
    "neptune-triton": dict(center="NEPTUNE", bodies=("TRITON", "SUN")),
    "pluto-charon": dict(center="PLUTO", bodies=("CHARON", "SUN")),
}
CENTRES = {"JUPITER": 599, "SATURN": 699, "NEPTUNE": 899, "PLUTO": 999}
MOONS = {"IO": 501, "EUROPA": 502, "GANYMEDE": 503, "CALLISTO": 504, "ENCELADUS": 602, "DIONE": 604, "TITAN": 606,
         "TRITON": 801, "CHARON": 901}
MOON_DAYS = {"IO": 1.769, "EUROPA": 3.551, "GANYMEDE": 7.155, "CALLISTO": 16.689, "ENCELADUS": 1.370, "DIONE": 2.737,
             "TITAN": 15.945, "TRITON": 5.877, "CHARON": 6.387}
NOE5 = "noe-5-2023_20200101_20500101.bsp"
DE440_SPAN = (-4734072000.0, 4735368000.0)           # de440s: 1849 to 2150 [s past J2000, TDB]
NOE5_SPAN = (631152000.0 + 2 * 86400.0, 1577880000.0 - 2 * 86400.0)      # 2020 to 2050
_loaded: dict[str, tuple[float, float]] = {}


def time_unit(m) -> float:
    """Seconds per unit of time of a CR3BP when its orbits are placed in an ephemeris: the inverse of the mean motion of the primaries.

    For the Earth and the Moon this is the sidereal month over 2 pi, 4.348 days. The `tstar` of the model, 4.433 days, belongs to the unit
    of length of the JPL catalogue (389,703 km), which is longer than the mean distance of the Moon; with it an orbit falls behind the Moon
    by 2 % of every revolution. For the other systems of this module `tstar` agrees with the ephemerides to better than 0.1 %."""
    if tuple(p.upper() for p in m.primaries) == ("EARTH", "MOON"):
        return C.SIDEREAL_MONTH * C.DAY / (2 * np.pi)
    return float(m.tstar)


def from_horizons(system, et0=NOE5_SPAN[0], et1=NOE5_SPAN[1]) -> bool:
    """True when the positions of the moon have to come from JPL Horizons."""
    c = SYSTEMS[system]["center"]
    here = c == "JUPITER" and (spice.KERNEL_DIR / "tours" / NOE5).is_file() and NOE5_SPAN[0] <= et0 and et1 <= NOE5_SPAN[1]
    return c in CENTRES and not here


def prepare(system, et0, et1, progress=print):
    """Load the ephemerides of a system for a span of time; fetches the moons from Horizons where no file has them."""
    spice.load_default()
    cfg = SYSTEMS[system]
    c = cfg["center"]
    if et0 < DE440_SPAN[0] or et1 > DE440_SPAN[1]:
        y0, y1 = (int(sp.timout(float(e), "YYYY ::TDB")) for e in (et0, et1))
        raise ValueError(f"these periods last from {y0} to {y1}, and the ephemeris covers 1850 to 2149: choose fewer periods or an earlier date")
    if c not in CENTRES:
        return
    if not from_horizons(system, et0, et1):
        f = str(spice.KERNEL_DIR / "tours" / NOE5)
        if f not in _loaded:
            sp.furnsh(f)
            _loaded[f] = (0.0, 0.0)
        return
    from . import export, jpl
    have = _loaded.get(system)
    if have and have[0] <= et0 and et1 <= have[1]:
        return
    # half a year at a time, so that another start date finds the file of the last one
    block = 182.625 * C.DAY
    e0, e1 = np.floor((et0 - C.DAY) / block) * block, np.ceil((et1 + C.DAY) / block) * block
    if e1 - e0 > 12 * block:
        raise ValueError("more than six years: too long to fetch from Horizons")
    moons = [b for b in cfg["bodies"] if b in MOONS]
    date = lambda e: sp.timout(float(e), "YYYY-MM-DD ::TDB")  # noqa: E731
    folder = jpl.CACHE_DIR / "moons"
    for name, code in [(c, CENTRES[c])] + [(b, MOONS[b]) for b in moons]:
        q = folder / f"{name.lower()}_{date(e0)}_{date(e1)}.bsp"
        if not q.is_file():
            days = min(MOON_DAYS[b] for b in moons) if name == c else MOON_DAYS[name]
            minutes = max(int(days * 1440 / 60), 10)                 # sixty states per turn, joined by Hermite polynomials
            progress(f"{name.title()}: positions from JPL Horizons, {date(e0)} to {date(e1)}")
            centre = CENTRES[c] // 100
            JD, X = [], []
            a = e0
            while a < e1:                                            # Horizons gives at most about 90,000 lines at a time
                b = min(a + 40000 * minutes * 60.0, e1 + minutes * 60.0)
                jd, x = jpl.horizons_vectors(str(code), date(a), date(b + C.DAY), f"{minutes} m", center=f"500@{centre}", ref_plane="FRAME")
                keep = np.ones(len(jd), bool) if not JD else jd > JD[-1][-1] + 1e-6
                JD.append(jd[keep])
                X.append(x[keep])
                a = b
            jd, x = np.concatenate(JD), np.vstack(X)
            export.write_spk(q, code, centre, "J2000", (jd - 2451545.0) * C.DAY, x, degree=11,
                             comment=f"JPL Horizons vectors of {name.title()} about the barycentre of its system, every {minutes} min")
        sp.furnsh(str(q))
    _loaded[system] = (e0, e1)


def kernels(system, et0, et1):
    """The ephemeris files (SPK) that hold the bodies of a system for a span of time; prepare() has fetched them."""
    out = []
    if SYSTEMS[system]["center"] in CENTRES:
        if not from_horizons(system, et0, et1):
            out.append(spice.KERNEL_DIR / "tours" / NOE5)
        else:
            from . import jpl
            names = {SYSTEMS[system]["center"].lower()} | {b.lower() for b in SYSTEMS[system]["bodies"] if b in MOONS}
            for q in sorted((jpl.CACHE_DIR / "moons").glob("*.bsp")):
                name, a, b = q.stem.split("_")
                if name in names and _tdb(a) <= et0 and et1 <= _tdb(b) + 1:
                    out.append(q)
                    names.discard(name)
            if names:
                raise FileNotFoundError(f"no positions of {', '.join(sorted(names))} for these dates")
    return [str(q) for q in [*out, spice.kernel_path("de440s.bsp")]]


def _tdb(day):
    y, m, d = (int(q) for q in day.split("-"))
    return (_dt.date(y, m, d).toordinal() - _dt.date(2000, 1, 1).toordinal() - 0.5) * C.DAY


@contextmanager
def planet_centres(system):
    """Within it, the name of a planet with moons means the planet, not the barycentre of its system."""
    c = SYSTEMS[system]["center"]
    old = spice._ALIASES.get(c)
    try:
        if c in CENTRES:
            spice._ALIASES[c] = str(CENTRES[c])
        yield
    finally:
        if old is not None:
            spice._ALIASES[c] = old


def model(system, cr3bp, et0, days):
    """Point masses of DE440 or of the moons' ephemeris, with the J2 of the planet, from et0 for a number of days."""
    from .models import EphemerisNBody
    cfg = SYSTEMS[system]
    c = cfg["center"]
    kw = {}
    if c in OBLATENESS:
        j2, radius = OBLATENESS[c]
        pole = np.array(sp.pxform(f"IAU_{c}", "J2000", float(et0)))[:, 2]          # the z axis of the body, in J2000
        kw = dict(j2=j2, j2_radius=radius, pole=tuple(pole))
    turn = 2 * np.pi * cr3bp.tstar / C.DAY
    margin = max(5.0, 0.05 * days) if c not in CENTRES else max(1.0, 0.02 * days)
    fastest = min([turn] + [MOON_DAYS[b] for b in cfg["bodies"] if b in MOONS])
    seg = float(np.clip(fastest / 20.0, 0.05, 16.0)) if c in CENTRES else 1.0 if system in ("earth-moon", "sun-earth") else 8.0
    gm = {b: C.GM[b] if b in MOONS else (C.gm_of_system(b) if f"{b}_BARYCENTER" in C.GM else spice.gm(b)) for b in cfg["bodies"]}
    gm[c] = spice.gm(c)
    return EphemerisNBody(center=c, bodies=cfg["bodies"], et_ref=float(et0), lstar=cr3bp.lstar, span=(-margin, days + margin),
                          seg_days=seg, gm=gm, eps_bodies=tuple(b for b in cfg["bodies"] if b not in cr3bp.primaries), **kw)


def rotating(eph, x, t, p1, p2, mu):
    """Positions in the frame that turns with the two bodies, divided by their distance at each time; (n, 3)."""
    et = eph.et(np.atleast_1d(t))
    r = eph.to_dim(np.atleast_2d(x))[:, :3]
    s = spice.state(p2, et, p1, eph.frame)
    if p1 != eph.center:
        r = r - spice.state(p1, et, eph.center, eph.frame)[:, :3]
    d = np.linalg.norm(s[:, :3], axis=1)[:, None]
    ex = s[:, :3] / d
    h = np.cross(s[:, :3], s[:, 3:])
    ez = h / np.linalg.norm(h, axis=1)[:, None]
    ey = np.cross(ez, ex)
    return np.column_stack([(r * ex).sum(1), (r * ey).sum(1), (r * ez).sum(1)]) / d - [mu, 0.0, 0.0]
