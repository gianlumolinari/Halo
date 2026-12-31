"""A gravity assist: from the velocity of arrival at the planet to the new orbit about the Sun.

    from halo import flyby_steps as F
    b = F.build("VENUS", r_planet, v_planet, vinf_in, altitude=2000.0, theta=np.radians(30))
    b["dE"], b["after"]["a"], b["B"]

Patched conics: near the planet only its gravity acts (a hyperbola), far from
it only that of the Sun. The flyby itself takes no time and no distance on the
scale of the orbit about the Sun. Vectors are in ecliptic J2000 axes, in km and
km/s. The B-plane contains the centre of the planet and is perpendicular to the
incoming asymptote (Walter, Astronautics, section 9.5.3). The axes in this plane
depend on a reference direction, here the pole of the ecliptic, k:

    S = v_inf,in / v_inf,    T = S x k / |S x k|,    R = S x T.

`FLOWN` has flybys that took place, from tools/build_flybys.py.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import constants as C

POLE = np.array([0.0, 0.0, 1.0])
MU_SUN = C.GM["SUN"]
DATA = Path(__file__).resolve().parent / "data" / "flybys.json"
RATIOS = sorted({Fraction(p, q) for p in range(1, 8) for q in range(1, 8) if p + q <= 9})


def flown() -> dict:
    """Flybys that took place: key -> dict(name, planet, utc, r_planet, v_planet, vinf_in, altitude, theta_deg, ...)."""
    return json.loads(DATA.read_text(encoding="utf-8"))["flybys"] if DATA.is_file() else {}


def axes(vinf_in):
    """S, T and R of the B-plane."""
    S = np.asarray(vinf_in, float) / np.linalg.norm(vinf_in)
    T = np.cross(S, POLE)
    T /= np.linalg.norm(T)
    return S, T, np.cross(S, T)


def hyperbola(vinf, rp, mu):
    """Shape of the path at the planet: a, e, turn [rad], b = |B|, speed at the closest point."""
    e = 1.0 + rp * vinf**2 / mu
    return dict(a=-mu / vinf**2, e=e, turn=2.0 * np.arcsin(1.0 / e), b=rp * np.sqrt(1.0 + 2.0 * mu / (rp * vinf**2)),
                vp=np.sqrt(vinf**2 + 2.0 * mu / rp))


def rp_of_b(b, vinf, mu):
    """Distance of the closest point from |B|: the inverse of b² = rp² + 2 mu rp / v_inf²."""
    k = mu / vinf**2
    return np.sqrt(k * k + np.asarray(b, float) ** 2) - k


def outgoing(vinf_in, turn, theta):
    """v_inf after the flyby. theta: angle of B in the B-plane, from T towards R; one row for each theta if it is an array."""
    S, T, R = axes(vinf_in)
    th = np.asarray(theta, float)[..., None]
    B = np.cos(th) * T + np.sin(th) * R
    return np.linalg.norm(vinf_in) * (np.cos(turn) * S - np.sin(turn) * B)


def orbit(r, v, mu=MU_SUN):
    """Elements of the orbit about the Sun; one set for each row of v if it is an array."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    rn, v2 = np.linalg.norm(r), np.sum(v * v, -1)
    E = v2 / 2.0 - mu / rn
    h = np.cross(np.broadcast_to(r, v.shape), v)
    hn = np.linalg.norm(h, axis=-1)
    e = np.sqrt(np.maximum(0.0, 1.0 + 2.0 * E * hn**2 / mu**2))
    a = -mu / (2.0 * E)
    p = hn**2 / mu
    with np.errstate(invalid="ignore", divide="ignore"):
        T = np.where(a > 0, 2.0 * np.pi * np.sqrt(np.abs(a) ** 3 / mu), np.inf)
    return dict(E=E, a=a, e=e, i=np.degrees(np.arccos(np.clip(h[..., 2] / hn, -1, 1))), rp=p / (1.0 + e),
                ra=np.where(e < 1.0, a * (1.0 + e), np.inf), period=T, speed=np.sqrt(v2), h=h)


def orbit_points(r, v, mu=MU_SUN, n=721, r_max=None):
    """Points of the orbit through (r, v); an open one up to the distance r_max."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    h = np.cross(r, v)
    ev = np.cross(v, h) / mu - r / np.linalg.norm(r)
    e, p = np.linalg.norm(ev), h @ h / mu
    x = ev / e if e > 1e-9 else r / np.linalg.norm(r)
    y = np.cross(h / np.linalg.norm(h), x)
    lim = np.pi
    if r_max is not None and p / max(1e-12, 1.0 - e) > r_max or e >= 1.0:
        lim = float(np.arccos(np.clip((p / (r_max or 40.0 * p) - 1.0) / e, -1.0, 1.0)))
    f = np.linspace(-lim, lim, n)
    return (p / (1.0 + e * np.cos(f)))[:, None] * (np.cos(f)[:, None] * x + np.sin(f)[:, None] * y)


def path(vinf_in, rp, theta, mu, r_max, n=401):
    """The hyperbola near the planet, from the distance r_max to r_max: (seconds from the closest point, r [km], speed [km/s])."""
    S, T, R = axes(vinf_in)
    vinf = np.linalg.norm(vinf_in)
    q = hyperbola(vinf, rp, mu)
    e, s = q["e"], 1.0 / q["e"]
    c = np.sqrt(1.0 - s * s)
    Bh = np.cos(theta) * T + np.sin(theta) * R
    x, y = s * S + c * Bh, c * S - s * Bh                 # to the periapsis, and the direction of motion there
    k = mu / vinf**2
    H = np.arccosh((r_max / k + 1.0) / e)
    H = np.linspace(-H, H, n)
    r = k * (e * np.cosh(H) - 1.0)
    pos = (k * (e - np.cosh(H)))[:, None] * x + (k * np.sqrt(e * e - 1.0) * np.sinh(H))[:, None] * y
    return np.sqrt(k**3 / mu) * (e * np.sinh(H) - H), pos, np.sqrt(vinf**2 + 2.0 * mu / r)


def tisserand(a, e, i_deg, r_planet):
    """Tisserand's parameter with respect to a planet on a circle of radius r_planet."""
    return r_planet / a + 2.0 * np.cos(np.radians(i_deg)) * np.sqrt(np.maximum(0.0, a / r_planet * (1.0 - e**2)))


def build(planet, r_planet, v_planet, vinf_in, altitude, theta, *, min_altitude=None):
    """Everything about one flyby without a burn. theta [rad]: direction of B in the B-plane, from T towards R."""
    planet = planet.upper()
    mu, R = C.GM[planet], C.RADIUS[planet]
    rP, vP, vi = (np.asarray(q, float) for q in (r_planet, v_planet, vinf_in))
    vinf, rp = float(np.linalg.norm(vi)), R + float(altitude)
    S, T, Rh = axes(vi)
    q = hyperbola(vinf, rp, mu)
    Bh = np.cos(theta) * T + np.sin(theta) * Rh
    vo = outgoing(vi, q["turn"], theta)
    V1, V2 = vP + vi, vP + vo
    before, after, own = orbit(rP, V1), orbit(rP, V2), orbit(rP, vP)
    r_min = R + (min_altitude if min_altitude is not None else SAFE.get(planet, 0.1 * R))
    k = mu / vinf**2
    # what an error of 1 km in B does
    drp = q["b"] / (rp + k)                                              # km of altitude per km of B
    dturn = 2.0 * (vinf**2 / mu) / (q["e"] * np.sqrt(q["e"] ** 2 - 1.0)) * drp        # rad per km of B
    # all directions of B at this altitude
    th = np.radians(np.arange(0.0, 360.5, 0.5))
    sweep = orbit(rP, vP + outgoing(vi, q["turn"], th))
    # most energy at this altitude: B opposite to the part of the planet's velocity in the B-plane
    side = vP - (vP @ S) * S
    sn = float(np.linalg.norm(side))
    best = float(np.arctan2(-side @ Rh, -side @ T)) % (2 * np.pi)
    gain = lambda sign: float(vinf * ((np.cos(q["turn"]) - 1.0) * (S @ vP) + sign * np.sin(q["turn"]) * sn))  # noqa: E731
    out = dict(planet=planet, mu=mu, R=R, r_planet=rP, v_planet=vP, vinf_in=vi, vinf_out=vo, vinf=vinf, rp=rp, altitude=float(altitude), theta=float(theta),
               S=S, T=T, Rh=Rh, Bh=Bh, B=q["b"] * Bh, **{n: q[n] for n in ("a", "e", "turn", "b", "vp")}, r_min=r_min, b_impact=hyperbola(vinf, R, mu)["b"],
               b_min=hyperbola(vinf, r_min, mu)["b"], turn_max=hyperbola(vinf, r_min, mu)["turn"], V_in=V1, V_out=V2, dv=vo - vi, before=before, after=after,
               own=own, dE=float(vP @ (vo - vi)), drp_db=drp, dturn_db=dturn, dv_db=vinf * dturn, thetas=th, sweep=sweep, dE_max=gain(1.0),
               dE_min=gain(-1.0), theta_best=best, theta_worst=(best + np.pi) % (2 * np.pi), pump_in=_angle(vi, vP), pump_out=_angle(vo, vP))
    out["tisserand"] = tuple(float(tisserand(o["a"], o["e"], _tilt(o, own), np.linalg.norm(rP))) for o in (before, after))
    out["resonances"] = resonances(out)
    return out


SAFE = {"MERCURY": 200.0, "VENUS": 300.0, "EARTH": 300.0, "MARS": 200.0, "JUPITER": 0.05 * 71492.0, "SATURN": 0.1 * 60268.0}     # km, usual limits


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def _tilt(o, planet):
    """Inclination with respect to the orbit of the planet."""
    return _angle(np.asarray(o["h"]), np.asarray(planet["h"]))


def resonances(b, limit=5):
    """[(revolutions of the planet, revolutions of the spacecraft, theta)]: with these directions of B, at the same altitude, the
    spacecraft meets the planet again at the same place."""
    T, th, P = b["sweep"]["period"], b["thetas"], b["own"]["period"]
    out = []
    ok = np.isfinite(T)
    if ok.sum() < 10:
        return out
    lo, hi = np.min(T[ok]) / P, np.max(T[ok]) / P
    for f in sorted((f for f in RATIOS if lo < float(f) < hi), key=lambda f: (f.numerator + f.denominator, f)):
        d = np.where(ok, T, 1e30) / P - float(f)
        for i in np.flatnonzero(d[:-1] * d[1:] < 0):
            if ok[i] and ok[i + 1]:
                x = brent(lambda q: float(orbit(b["r_planet"], b["v_planet"] + outgoing(b["vinf_in"], b["turn"], q))["period"]) / P - float(f),
                          th[i], th[i + 1])
                out.append((f.numerator, f.denominator, x))
        if len({q[:2] for q in out}) >= limit:
            break
    return out


def brent(f, a, b):
    from scipy.optimize import brentq
    return float(brentq(f, a, b, xtol=1e-12))


def state_far(b, days):
    """The spacecraft `days` after (or before, if negative) the flyby on its orbit about the Sun, planet's gravity left out."""
    from .propagate import kepler
    return np.ravel(kepler(b["r_planet"], b["V_out"] if days > 0 else b["V_in"], days * C.DAY, MU_SUN))
