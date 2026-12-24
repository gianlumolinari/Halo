"""Cost limits of v-infinity-leveraging transfers between moons.

After Campagnola and Russell, "Endgame Problem Part 1: V-Infinity-Leveraging
Technique and the Leveraging Graph", J. Guid. Control Dyn. 33(2), 463-475 (2010).

A leveraging manoeuvre (VILM) changes the speed relative to a moon, v_inf, with
a small burn at the far apse of a near-resonant orbit. Splitting the change into
many small manoeuvres costs least; one large manoeuvre (a Hohmann transfer)
costs most. The two limits are the paper's Eqs. (13) and (14).

Speeds are in units of the moon's orbital speed unless a name ends in _kms.
"exterior" manoeuvres raise the apoapsis outside the moon's orbit, "interior"
ones lower the periapsis inside it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def gamma(v, exterior=True):
    """Gamma(v_inf): r_A - V_A (exterior) or V_A - r_A (interior), the apse radius
    and speed of the orbit tangent to the moon's (Eqs. A9 and B2-B3)."""
    vl = 1.0 + v if exterior else 1.0 - v               # spacecraft speed at the moon
    ra = vl**2 / (2.0 - vl**2)                          # the other apse
    va = vl / ra
    return ra - va if exterior else va - ra


def dv_min(v_low, v_high, exterior=True):
    """Least cost between two v_inf: many small manoeuvres, Eq. (12)."""
    return quad(lambda v: v / gamma(v, exterior), max(v_low, 1e-12), v_high, epsabs=1e-13)[0]


def dv_max(v_low, v_high, exterior=True):
    """Cost of one manoeuvre between two v_inf, Eq. (14)."""
    if v_low <= 0.0:
        return v_high
    g = gamma(v_low, exterior)
    return -g + np.sqrt(g**2 + v_high**2 - v_low**2)


@dataclass(frozen=True)
class MoonData:
    mu: float           # km^3/s^2
    a: float            # km, orbit radius
    v: float            # km/s, orbital speed
    r_orbit: float      # km, radius of the circular orbit about the moon


# Table A2 of the paper. Orbits at 100 km altitude, Titan 1500 km.
TABLE_A2 = {
    "Io": MoonData(5960, 421800, 17.330, 1922), "Europa": MoonData(3203, 671100, 13.739, 1661),
    "Ganymede": MoonData(9888, 1070400, 10.879, 2731), "Callisto": MoonData(7179, 1882700, 8.203, 2510),
    "Enceladus": MoonData(7, 238040, 12.624, 352), "Tethys": MoonData(41, 294670, 11.346, 633),
    "Dione": MoonData(73, 377420, 10.025, 662), "Rhea": MoonData(154, 527070, 8.484, 864),
    "Titan": MoonData(8978, 1221870, 5.572, 4076),
}

# Table 1 of the paper, km/s: outer moon, inner moon: dv_min, dv_max, escape, begin, end, capture.
TABLE_1 = {
    ("Callisto", "Ganymede"): (1.81, 2.13, 0.73, 0.13, 0.13, 0.81),
    ("Callisto", "Europa"): (1.94, 3.75, 0.73, 0.30, 0.31, 0.59),
    ("Callisto", "Io"): (2.43, 6.00, 0.73, 0.46, 0.48, 0.75),
    ("Ganymede", "Europa"): (1.71, 2.18, 0.82, 0.14, 0.16, 0.59),
    ("Ganymede", "Io"): (2.30, 4.38, 0.82, 0.36, 0.37, 0.75),
    ("Europa", "Io"): (1.76, 2.54, 0.60, 0.21, 0.20, 0.75),
    ("Titan", "Rhea"): (1.15, 2.19, 0.64, 0.15, 0.18, 0.18),
    ("Titan", "Dione"): (1.28, 3.33, 0.64, 0.23, 0.27, 0.14),
    ("Titan", "Tethys"): (1.37, 4.31, 0.64, 0.29, 0.33, 0.11),
    ("Titan", "Enceladus"): (1.43, 5.27, 0.64, 0.33, 0.40, 0.06),
    ("Rhea", "Dione"): (0.52, 1.12, 0.18, 0.10, 0.10, 0.14),
    ("Rhea", "Tethys"): (0.66, 2.30, 0.18, 0.19, 0.19, 0.11),
    ("Rhea", "Enceladus"): (0.78, 3.53, 0.18, 0.27, 0.27, 0.06),
    ("Dione", "Tethys"): (0.42, 0.97, 0.14, 0.08, 0.09, 0.11),
    ("Dione", "Enceladus"): (0.55, 2.19, 0.14, 0.17, 0.18, 0.06),
    ("Tethys", "Enceladus"): (0.34, 1.00, 0.11, 0.08, 0.09, 0.06),
}


def efficient_vinf(m: MoonData, exterior=True):
    """v_inf above which leveraging is cheaper than a larger burn close to the
    moon: Gamma(v) equals the speed at the periapsis of the hyperbola."""
    k = 2.0 * m.mu / m.r_orbit / m.v**2
    hi = 0.41 if exterior else 0.99
    return brentq(lambda v: gamma(v, exterior) - np.sqrt(v * v + k), 1e-6, hi, xtol=1e-14)


def transfer_costs(outer: MoonData, inner: MoonData) -> dict:
    """Least and largest cost [km/s] from a circular orbit about the outer moon to
    one about the inner moon, with the four parts of the least cost (Eq. 16)."""
    ratio = outer.a / inner.a
    vh_in = np.sqrt(2.0 * ratio / (1.0 + ratio)) - 1.0              # Eq. (15), at the inner moon
    vh_out = 1.0 - np.sqrt(2.0 / ratio / (1.0 / ratio + 1.0))       # at the outer moon
    out = {}
    for m, vh, ext, burn, lev in ((outer, vh_out, False, "escape", "begin"), (inner, vh_in, True, "capture", "end")):
        vc = np.sqrt(m.mu / m.r_orbit) / m.v
        vb = efficient_vinf(m, ext)
        vb = min(vb, vh)
        out[burn] = (np.sqrt(vb**2 + 2.0 * vc**2) - vc) * m.v
        out[lev] = dv_min(vb, vh, ext) * m.v
        out[burn + "_direct"] = (np.sqrt(vh**2 + 2.0 * vc**2) - vc) * m.v
        out[f"vinf_{burn}"] = vb * m.v
    out["dv_min"] = out["escape"] + out["begin"] + out["end"] + out["capture"]
    out["dv_max"] = out["escape_direct"] + out["capture_direct"]
    return out


def vilm(v_high, n, m, k=None, *, exterior=True, long=True) -> dict:
    """One phased leveraging manoeuvre from ``v_high`` on the n:m resonance (n
    moon revolutions, m spacecraft revolutions), solved as in the paper's
    algorithm: the flight-path angle at the first encounter H is adjusted until
    the moon is at the tangent point L when the spacecraft gets there.

    k: full spacecraft revolutions between H and the burn's apse (default m-1,
    the most efficient). long: leave H away from the burn's apse ("+") or
    towards it. Returns v_low, dv, tof (moon orbit radius = speed = 1)."""
    k = m - 1 if k is None else k
    two_pi = 2.0 * np.pi

    def leg(g):
        # speed at H from v_inf and the flight-path angle: v^2 - 2 v cos g + 1 = v_high^2
        disc = np.cos(g) ** 2 - 1.0 + v_high**2
        if disc < 0.0:
            return None
        v = np.cos(g) + (np.sqrt(disc) if exterior else -np.sqrt(disc))
        en = 0.5 * v * v - 1.0
        if en >= 0.0 or v <= 0.0:
            return None
        a, h = -0.5 / en, v * np.cos(g)
        e = np.sqrt(max(0.0, 1.0 - h * h / a))
        if e < 1e-12:
            return None
        ra = a * (1.0 + e) if exterior else a * (1.0 - e)
        cosE = np.clip((1.0 - 1.0 / a) / e, -1.0, 1.0)
        E = np.arccos(cosE)
        th = 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
        M = E - e * np.sin(E)
        # from H to the burn's apse; H is before (long) or after the other apse
        if exterior:
            dth, dM = (np.pi + th, np.pi + M) if long else (np.pi - th, np.pi - M)
        else:
            dth, dM = (two_pi - th, two_pi - M) if long else (th, M)
        t1 = (dM + two_pi * k) * a**1.5
        va = np.sqrt(2.0 / ra - 1.0 / a)
        a2 = 0.5 * (1.0 + ra)
        va2, vl = np.sqrt(2.0 / ra - 1.0 / a2), np.sqrt(2.0 - 1.0 / a2)
        t2 = (np.pi + two_pi * (m - 1 - k)) * a2**1.5
        sweep = dth + np.pi + two_pi * (m - 1)
        return dict(miss=t1 + t2 - sweep - two_pi * (n - m), tof=t1 + t2, dv=abs(va2 - va),
                    v_low=abs(vl - 1.0), r_apse=ra, gamma=g)

    grid = np.linspace(1e-5, np.pi / 2, 1500)
    legs = [leg(g) for g in grid]
    for g0, g1, l0, l1 in zip(grid, grid[1:], legs, legs[1:]):
        if l0 and l1 and l0["miss"] * l1["miss"] <= 0.0 and abs(l0["miss"] - l1["miss"]) < 1.0:
            return leg(brentq(lambda g: leg(g)["miss"], g0, g1, xtol=1e-14))
    raise ValueError(f"no {n}:{m} leveraging manoeuvre from v_inf = {v_high:.4f}")
