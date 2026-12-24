"""Unified physical body catalog for halo.

Consolidates constants previously split across ``halo.constants``,
``halo.orbit.BODIES``, ``halo.mga.Body``, and ``halo.cyclers``.
GM follows DE440; radii and flattening follow IAU 2015 / WGS-84; zonal/sectoral
harmonics follow EGM96 (Earth), GRAIL GL0660B (Moon), MRO110C (Mars), and Juno
(Jupiter).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from . import constants as C

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class BodyData:
    name: str
    naif_id: int
    gm: float                   # km^3/s^2
    radius: float               # equatorial radius, km
    flattening: float = 0.0     # (a - b) / a
    j2: float = 0.0             # unnormalised J2
    j3: float = 0.0             # unnormalised J3
    j22: float = 0.0            # unnormalised J22 = sqrt(C22^2 + S22^2)
    lambda22_deg: float = 0.0   # principal equatorial axis longitude [deg E]
    r_ref: float = 0.0          # gravity-field reference radius [km] (0 -> radius)
    omega: float = 0.0          # sidereal rotation rate [rad/s]
    sma: float = 0.0            # mean semi-major axis about parent [km]
    parent: str = "SUN"
    year_days: float = 365.2421897
    body_fixed: str = ""        # default IAU body-fixed frame
    safe_factor: float = 1.05

    @property
    def radius_eq(self) -> float:
        return self.radius

    @property
    def rotation_period_s(self) -> float:
        return TWO_PI / self.omega if abs(self.omega) > 0.0 else 0.0

    def hill_radius(self) -> float:
        if not self.parent or self.sma <= 0.0:
            return 0.0
        mp = C.GM.get(self.parent, C.GM.get(f"{self.parent}_BARYCENTER", 0.0))
        if mp <= 0.0:
            return 0.0
        return float(self.sma * (self.gm / (3.0 * mp)) ** (1.0 / 3.0))

    @property
    def r_polar(self) -> float:
        return self.radius * (1.0 - self.flattening)

    @property
    def r_mean(self) -> float:
        return self.radius * (1.0 - self.flattening / 3.0)

    @property
    def ref_radius(self) -> float:
        return self.r_ref if self.r_ref > 0.0 else self.radius

    @property
    def safe_radius(self) -> float:
        return self.radius * self.safe_factor

    @property
    def frame(self) -> str:
        return self.body_fixed or f"IAU_{self.name}"

    @property
    def ecc2(self) -> float:
        """First eccentricity squared of the reference ellipsoid."""
        return self.flattening * (2.0 - self.flattening)


_CATALOG: Dict[str, BodyData] = {
    "SUN": BodyData("SUN", 10, C.GM["SUN"], C.RADIUS["SUN"], 9e-6, 2.2e-7, 0.0, 0.0, 0.0,
                    C.RADIUS["SUN"], TWO_PI / (25.38 * C.DAY), 0.0, "SSB", 0.0, "IAU_SUN", 2.0),
    "MERCURY": BodyData("MERCURY", 199, C.GM["MERCURY"], C.RADIUS["MERCURY"], 0.0009, 5.03e-5, 0.0, 0.0, 0.0,
                        2440.0, TWO_PI / (58.6462 * C.DAY), C.SMA["MERCURY"], "SUN", 87.969, "IAU_MERCURY", 1.1),
    "VENUS": BodyData("VENUS", 299, C.GM["VENUS"], C.RADIUS["VENUS"], 0.0, 4.458e-6, -2.1e-6, 0.0, 0.0,
                      6051.8, -TWO_PI / (243.0226 * C.DAY), C.SMA["VENUS"], "SUN", 224.701, "IAU_VENUS", 1.05),
    "EARTH": BodyData("EARTH", 399, C.GM["EARTH"], C.RADIUS["EARTH"], C.FLATTENING["EARTH"],
                      1.08262668e-3, -2.53265649e-6, 1.8155e-6, -14.93, 6378.1363,
                      7.292115e-5, C.SMA["EARTH"], "SUN", 365.2421897, "IAU_EARTH", 1.05),
    "MOON": BodyData("MOON", 301, C.GM["MOON"], C.RADIUS["MOON"], C.FLATTENING["MOON"],
                     2.0330e-4, 8.476e-6, 2.24e-5, 0.0, 1738.0,
                     TWO_PI / (27.321661 * C.DAY), C.SMA["MOON"], "EARTH", 365.2421897, "IAU_MOON", 1.05),
    "MARS": BodyData("MARS", 499, C.GM["MARS"], C.RADIUS["MARS"], C.FLATTENING["MARS"],
                     1.96045e-3, 3.1450e-5, 0.0, 0.0, 3396.0,
                     7.088218e-5, C.SMA["MARS"], "SUN", 686.980, "IAU_MARS", 1.1),
    "JUPITER": BodyData("JUPITER", 599, C.GM["JUPITER"], C.RADIUS["JUPITER"], C.FLATTENING["JUPITER"],
                        1.46965e-2, -4.0e-8, 0.0, 0.0, 71492.0,
                        TWO_PI / 35729.7, C.SMA["JUPITER"], "SUN", 4332.589, "IAU_JUPITER", 9.0),
    "SATURN": BodyData("SATURN", 699, C.GM["SATURN"], C.RADIUS["SATURN"], C.FLATTENING["SATURN"],
                       1.62907e-2, 0.0, 0.0, 0.0, 60330.0,
                       TWO_PI / 38052.0, C.SMA["SATURN"], "SUN", 10759.22, "IAU_SATURN", 1.1),
    "URANUS": BodyData("URANUS", 799, C.GM["URANUS"], C.RADIUS["URANUS"], C.FLATTENING["URANUS"],
                       3.34343e-3, 0.0, 0.0, 0.0, 26200.0,
                       -TWO_PI / 62064.0, C.SMA["URANUS"], "SUN", 30688.5, "IAU_URANUS", 1.1),
    "NEPTUNE": BodyData("NEPTUNE", 899, C.GM["NEPTUNE"], C.RADIUS["NEPTUNE"], C.FLATTENING["NEPTUNE"],
                        3.411e-3, 0.0, 0.0, 0.0, 25225.0,
                        TWO_PI / 57996.0, C.SMA["NEPTUNE"], "SUN", 60195.0, "IAU_NEPTUNE", 1.1),
    "PLUTO": BodyData("PLUTO", 999, C.GM["PLUTO"], C.RADIUS["PLUTO"], 0.0, 0.0, 0.0, 0.0, 0.0,
                      1188.3, -TWO_PI / (6.38723 * C.DAY), C.SMA.get("PLUTO", 39.482 * C.AU), "SUN", 90560.0, "IAU_PLUTO", 1.1),
    "IO": BodyData("IO", 501, C.GM["IO"], C.RADIUS["IO"], 0.0, 1.8459e-3, 0.0, 0.0, 0.0,
                   1821.6, TWO_PI / (1.769138 * C.DAY), C.SMA["IO"], "JUPITER", 4332.589, "IAU_IO", 1.05),
    "EUROPA": BodyData("EUROPA", 502, C.GM["EUROPA"], C.RADIUS["EUROPA"], 0.0, 4.355e-4, 0.0, 0.0, 0.0,
                       1560.8, TWO_PI / (3.551181 * C.DAY), C.SMA["EUROPA"], "JUPITER", 4332.589, "IAU_EUROPA", 1.05),
    "GANYMEDE": BodyData("GANYMEDE", 503, C.GM["GANYMEDE"], C.RADIUS["GANYMEDE"], 0.0, 1.278e-4, 0.0, 0.0, 0.0,
                         2631.2, TWO_PI / (7.154553 * C.DAY), C.SMA["GANYMEDE"], "JUPITER", 4332.589, "IAU_GANYMEDE", 1.05),
    "CALLISTO": BodyData("CALLISTO", 504, C.GM["CALLISTO"], C.RADIUS["CALLISTO"], 0.0, 3.27e-5, 0.0, 0.0, 0.0,
                         2410.3, TWO_PI / (16.689018 * C.DAY), C.SMA["CALLISTO"], "JUPITER", 4332.589, "IAU_CALLISTO", 1.05),
    "TITAN": BodyData("TITAN", 606, C.GM["TITAN"], C.RADIUS["TITAN"], 0.0, 3.346e-5, 0.0, 0.0, 0.0,
                      2574.73, TWO_PI / (15.945421 * C.DAY), C.SMA["TITAN"], "SATURN", 10759.22, "IAU_TITAN", 1.15),
    "ENCELADUS": BodyData("ENCELADUS", 602, C.GM["ENCELADUS"], C.RADIUS["ENCELADUS"], 0.0, 5.435e-3, 0.0, 0.0, 0.0,
                          252.1, TWO_PI / (1.370218 * C.DAY), C.SMA["ENCELADUS"], "SATURN", 10759.22, "IAU_ENCELADUS", 1.05),
    "TRITON": BodyData("TRITON", 801, C.GM["TRITON"], C.RADIUS["TRITON"], 0.0, 0.0, 0.0, 0.0, 0.0,
                       1352.6, -TWO_PI / (5.876854 * C.DAY), C.SMA["TRITON"], "NEPTUNE", 60195.0, "IAU_TRITON", 1.05),
    "CHARON": BodyData("CHARON", 901, C.GM["CHARON"], C.RADIUS["CHARON"], 0.0, 0.0, 0.0, 0.0, 0.0,
                       606.0, TWO_PI / (6.38723 * C.DAY), C.SMA["CHARON"], "PLUTO", 90560.0, "IAU_CHARON", 1.05),
}


def get(name: str) -> BodyData:
    key = name.upper().replace(" ", "_")
    if key == "LUNA":
        key = "MOON"
    if key.endswith("_BARYCENTER"):
        base = key[: -len("_BARYCENTER")]
        if base in _CATALOG:
            b = _CATALOG[base]
            return BodyData(key, b.naif_id // 100, C.GM.get(key, b.gm), b.radius, b.flattening,
                            0.0, 0.0, 0.0, 0.0, b.radius, 0.0, b.sma, b.parent, b.year_days, b.body_fixed, b.safe_factor)
    if key in _CATALOG:
        return _CATALOG[key]
    raise KeyError(f"unknown body {name!r}")


def get_body(name: str) -> BodyData | None:
    try:
        return get(name)
    except KeyError:
        return None


def names() -> list[str]:
    return list(_CATALOG.keys())


def register(body: BodyData) -> None:
    _CATALOG[body.name.upper()] = body
