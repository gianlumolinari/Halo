"""Direct transfer from a low Earth orbit to a circular orbit about the Moon.

    from halo import moon_transfer, spice
    spice.load_default()
    s = moon_transfer.search(et0, et0 + 30 * 86400.0)[0]
    s = moon_transfer.integrate(s)

`transfer` is a patched conic: an ellipse with perigee in the parking orbit
that meets the centre of the Moon after the chosen time of flight, then a
hyperbola about the Moon. `integrate` corrects the injection speed and the
position of the perigee so that the path integrated with the Earth, the Moon
and the Sun as point masses (DE440) reaches the wanted altitude at the Moon.
"""
from __future__ import annotations

import numpy as np

from . import constants as C
from . import spice

MU_E, MU_M, MU_S = C.GM["EARTH"], C.GM["MOON"], C.GM["SUN"]
R_E, R_M = C.RADIUS["EARTH"], C.RADIUS["MOON"]
DAY = 86400.0


def time_to_radius(c3, rp, r):
    """Time [s] from perigee rp to radius r on the outbound branch of the conic with energy c3/2."""
    a = -MU_E / c3
    e = 1.0 - rp / a
    if c3 < 0:
        x = (1.0 - r / a) / e
        if abs(x) > 1.0:
            return np.inf
        E = np.arccos(x)
        return float(np.sqrt(a**3 / MU_E) * (E - e * np.sin(E)))
    H = np.arccosh((1.0 - r / a) / e)
    return float(np.sqrt(-(a**3) / MU_E) * (e * np.sinh(H) - H))


def c3_for(rp, r, tof):
    """C3 [km²/s²] of the transfer that takes `tof` seconds from perigee rp to radius r."""
    from scipy.optimize import brentq
    lo = -2.0 * MU_E / (r + rp) * (1.0 - 1e-12)                  # apogee at r: the slowest direct transfer
    if tof >= time_to_radius(lo, rp, r):
        return None
    f = lambda c: time_to_radius(c, rp, r) - tof                 # noqa: E731
    if f(-1e-6) < 0:
        return float(brentq(f, lo, -1e-6, xtol=1e-12))
    return float(brentq(f, 1e-6, 60.0, xtol=1e-12))


def _insertion(vinf, rp):
    """Δv [km/s] from the hyperbola to a circular orbit of radius rp."""
    return float(np.sqrt(vinf**2 + 2 * MU_M / rp) - np.sqrt(MU_M / rp))


def transfer(et_arr, tof, h_leo=185.0, inc_deg=28.5, h_moon=100.0, node=1):
    """One patched-conic transfer. node = ±1 chooses one of the two planes of
    inclination `inc_deg` through the Moon; when the declination of the Moon is
    larger than the inclination, the plane is as inclined as the declination.
    Vectors are geocentric J2000. Returns None when the flight time is too long."""
    rp = R_E + h_leo
    X = spice.state("MOON", et_arr, "EARTH", "J2000").ravel()
    rM, vM = X[:3], X[3:]
    r = float(np.linalg.norm(rM))
    c3 = c3_for(rp, r, tof)
    if c3 is None:
        return None
    u = rM / r
    dec = np.arcsin(u[2])
    inc = max(np.radians(inc_deg), abs(dec) + 1e-9)
    east = np.cross([0.0, 0.0, 1.0], u)
    east /= np.linalg.norm(east)
    north = np.cross(u, east)
    ca = np.clip(np.cos(inc) / np.cos(dec), -1.0, 1.0)           # azimuth of the motion at the Moon
    t = ca * east + node * np.sqrt(1.0 - ca**2) * north
    h = np.cross(u, t)
    a, vp = -MU_E / c3, float(np.sqrt(c3 + 2 * MU_E / rp))
    e = 1.0 - rp / a
    p = rp * (1.0 + e)
    nu = np.arccos(np.clip((p / r - 1.0) / e, -1.0, 1.0))
    peri = np.cos(nu) * u - np.sin(nu) * t
    q = np.cross(h, peri)
    v = np.sqrt(MU_E / p) * (-np.sin(nu) * peri + (e + np.cos(nu)) * q)
    vinf = float(np.linalg.norm(v - vM))
    rm = R_M + h_moon
    dv1, dv2 = vp - float(np.sqrt(MU_E / rp)), _insertion(vinf, rm)
    return dict(et_dep=float(et_arr - tof), et_arr=float(et_arr), tof=float(tof), c3=float(c3), inc_deg=float(np.degrees(inc)),
                vinf=vinf, dv_tli=dv1, dv_loi=dv2, total=dv1 + dv2, r0=rp * peri, v0=vp * q, h=h, h_leo=h_leo, h_moon=h_moon,
                moon_declination=float(np.degrees(dec)))


def conic_path(s, t):
    """Geocentric positions [km] on the patched conic at the times t [s] after injection."""
    from .propagate import kepler
    n = len(t)
    r, _ = kepler(np.tile(s["r0"], (n, 1)), np.tile(s["v0"], (n, 1)), np.asarray(t, float), MU_E)
    return np.asarray(r)


def search(et0, et1, tof_days=(2.5, 6.0), h_leo=185.0, inc_deg=28.5, h_moon=100.0, n=5, step=0.25):
    """Cheapest transfers leaving between et0 and et1, at least a day apart, and the grid behind them."""
    tofs = np.arange(tof_days[0], tof_days[1] + 1e-9, 0.25) * DAY
    dep = np.arange(et0, et1 + 1.0, step * DAY)
    grid = np.full((len(dep), len(tofs)), np.nan)
    all_ = []
    for i, d in enumerate(dep):
        for j, t in enumerate(tofs):
            c = [s for s in (transfer(d + t, t, h_leo, inc_deg, h_moon, k) for k in (1, -1)) if s]
            if c:
                b = min(c, key=lambda s: s["total"])
                grid[i, j] = b["total"]
                all_.append(b)
    out = []
    for s in sorted(all_, key=lambda s: s["total"]):
        if all(abs(s["et_dep"] - o["et_dep"]) > DAY for o in out):
            out.append(s)
        if len(out) == n:
            break
    return dict(solutions=out, dep=dep, tof=tofs, total=grid)


def _rhs(t, y, moon, sun):
    r = y[:3]
    rm, rs = moon(t), sun(t)
    a = -MU_E * r / np.linalg.norm(r) ** 3
    for mu, b in ((MU_M, rm), (MU_S, rs)):
        d = b - r
        a = a + mu * (d / np.linalg.norm(d) ** 3 - b / np.linalg.norm(b) ** 3)
    return np.r_[y[3:], a]


def _fly(s, x, moon, sun, dense=False):
    """Integrate from the perigee turned by x[1] [rad] in the plane, with injection speed + x[0] [km/s], to perilune."""
    from scipy.integrate import solve_ivp
    c, sn, h = np.cos(x[1]), np.sin(x[1]), s["h"]
    turn = lambda w: c * w + sn * np.cross(h, w)                 # noqa: E731  (w is perpendicular to h)
    r0, v0 = turn(s["r0"]), turn(s["v0"])
    v0 = v0 * (1.0 + x[0] / np.linalg.norm(v0))

    def perilune(t, y):
        d = y[:3] - moon(t)
        return float(d @ (y[3:] - moon(t, 1))) if np.linalg.norm(d) < 1.2e5 else -1.0
    perilune.terminal, perilune.direction = True, 1
    return solve_ivp(lambda t, y: _rhs(t, y, moon, sun), (0.0, s["tof"] + 3 * DAY), np.r_[r0, v0], method="DOP853", rtol=1e-11,
                     atol=1e-8, events=perilune, dense_output=dense)


def integrate(s, tol_km=1.0):
    """The transfer in the point-mass model of the Earth, the Moon and the Sun (DE440).

    Two corrections, injection speed and position of the perigee, against two
    conditions: altitude at perilune, and perilune at the planned time.
    """
    from scipy.interpolate import CubicSpline
    span = np.linspace(-3600.0, s["tof"] + 3.2 * DAY, 1200)
    et = s["et_dep"] + span
    moon = CubicSpline(span, spice.state("MOON", et, "EARTH", "J2000")[:, :3])
    sun = CubicSpline(span, spice.state("SUN", et, "EARTH", "J2000")[:, :3])
    want = R_M + s["h_moon"]

    def miss(x):
        f = _fly(s, x, moon, sun)
        t = f.t_events[0]
        if not len(t):
            return np.array([1e5, 1e5])
        y = f.y_events[0][0]
        d = y[:3] - moon(t[0])
        side = np.sign(np.dot(np.cross(d, y[3:] - moon(t[0], 1)), s["h"]))      # which side of the Moon
        b = side * np.linalg.norm(d)
        return np.array([b, (t[0] - s["tof"])])
    # Newton iteration for both ways round the Moon; the smaller change of speed wins
    best = None
    for side in (-1.0, 1.0):
        x = np.zeros(2)
        for k in range(40):
            F = miss(x) - np.array([side * want, 0.0])
            if abs(F[0]) < tol_km and abs(F[1]) < 30.0:
                break
            J = np.empty((2, 2))
            for j, dx in enumerate((1e-6, 1e-6)):
                xp = x.copy()
                xp[j] += dx
                J[:, j] = (miss(xp) - side * np.array([want, 0.0]) - F) / dx
            try:
                step = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                break
            step *= min(1.0, 0.02 / max(abs(step[0]), 1e-12), 0.05 / max(abs(step[1]), 1e-12))
            x = x + step
        F = miss(x) - np.array([side * want, 0.0])
        if abs(F[0]) < 5.0 and (best is None or abs(x[0]) < abs(best[0][0])):
            best = (x, F)
    if best is None:
        return dict(s, integrated=None)
    x, F = best
    f = _fly(s, x, moon, sun, dense=True)
    te = float(f.t_events[0][0])
    y = f.y_events[0][0]
    d, w = y[:3] - moon(te), y[3:] - moon(te, 1)
    dn, wn = float(np.linalg.norm(d)), float(np.linalg.norm(w))
    t = np.linspace(0.0, te, 600)
    X = f.sol(t).T
    path = X[:, :3]
    dv1 = s["dv_tli"] + float(x[0])
    dv2 = wn - float(np.sqrt(MU_M / dn))
    return dict(s, integrated=dict(t=t, path=path, states=X, moon=moon(t), dv_tli=dv1, dv_loi=dv2, total=dv1 + dv2, tof=te,
                                   h_moon=dn - R_M, speed_perilune=wn, vinf=float(np.sqrt(max(wn**2 - 2 * MU_M / dn, 0.0))),
                                   c3=float((np.linalg.norm(s["v0"]) + x[0]) ** 2 - 2 * MU_E / np.linalg.norm(s["r0"])),
                                   miss_km=float(F[0]), direction="same sense as the transfer" if F[0] + want > 0 else "opposite"))
