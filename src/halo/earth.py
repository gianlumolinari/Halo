"""Which way the Earth is turned at a given time.

    from halo.earth import earth_fixed, body_fixed
    R = earth_fixed(et)              # (n, 3, 3): J2000 (ICRF) -> Earth-fixed axes (ITRS)
    r_fixed = R[0] @ r_inertial

Precession of the IAU 2006 model, the ten largest terms of the IAU 2000B nutation, and sidereal time. SPICE's IAU_EARTH, which
Halo used before, is 7 to 12 km away at the Earth's surface between 2010 and 2035; NAIF's precise frame ITRF93 needs a kernel
that has to be renewed. With the same UT1 this model is within 2 m of the full IAU 2006/2000A one from 1995 to 2050. Without any
file UT1 is taken as UTC; they have been kept within 0.9 s, which is 0.42 km at the equator. With an IERS table,
`halo.time.set_default_eop(EOPTable.from_finals2000a(path))`, UT1 and the motion of the pole are included.

Capitaine, Wallace and Chapront, Astron. Astrophys. 412 (2003) 567, for the precession; McCarthy and Luzum, Celest. Mech. Dyn.
Astron. 85 (2003) 37, for the nutation; IERS Conventions (2010), IERS Technical Note 36, chapter 5, for the rest.
"""
from __future__ import annotations

import numpy as np

AS = np.pi / 648000.0                          # one second of arc, rad
CENTURY = 36525.0 * 86400.0

# l, l', F, D, Omega | longitude: sin, t sin, cos | obliquity: cos, t cos, sin (1e-7 seconds of arc)
_NUTATION = np.array([
    [0, 0, 0, 0, 1, -172064161, -174666, 33386, 92052331, 9086, 15377],
    [0, 0, 2, -2, 2, -13170906, -1675, -13696, 5730336, -3015, -4587],
    [0, 0, 2, 0, 2, -2276413, -234, 2796, 978459, -485, 1374],
    [0, 0, 0, 0, 2, 2074554, 207, -698, -897492, 470, -291],
    [0, 1, 0, 0, 0, 1475877, -3633, 11817, 73871, -184, -1924],
    [0, 1, 2, -2, 2, -516821, 1226, -524, 224386, -677, -174],
    [1, 0, 0, 0, 0, 711159, 73, -872, -6750, 0, 358],
    [0, 0, 2, 0, 1, -387298, -367, 380, 200728, 18, 318],
    [1, 0, 2, 0, 2, -301461, -36, 816, 129025, -63, 367],
    [0, -1, 2, -2, 2, 215829, -494, 111, -95929, 299, 132]], float)
_ARGUMENTS = np.array([[485868.249036, 1717915923.2178], [1287104.79305, 129596581.0481], [335779.526232, 1739527262.8478],
                       [1072260.70369, 1602961601.2090], [450160.398036, -6962890.5431]])


def _turn(axis: int, a) -> np.ndarray:
    """Matrices to axes turned by the angles a about axis 1, 2 or 3."""
    a = np.atleast_1d(a)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    i, j, k = axis - 1, axis % 3, (axis + 1) % 3
    R[:, i, i] = 1.0
    R[:, j, j], R[:, k, k], R[:, j, k], R[:, k, j] = c, c, s, -s
    return R


def _poly(t, *c):
    return np.polyval(c[::-1], t) * AS


def earth_fixed(et, eop=None) -> np.ndarray:
    """(n, 3, 3) rotations from J2000 (ICRF) to the axes fixed to the Earth, at `et` (TDB seconds past J2000)."""
    import spiceypy as sp

    from . import spice
    from .time import default_eop
    spice.load_default()
    et = np.atleast_1d(np.asarray(et, float))
    eop = eop if eop is not None else default_eop()
    t = et / CENTURY
    utc = (et - np.array([sp.deltet(float(e), "ET") for e in et])) / 86400.0       # days of UTC since J2000
    orient = [eop.at(51544.5 + d) for d in utc] if eop is not None else None
    ut1 = utc + (np.array([o.ut1_utc for o in orient]) / 86400.0 if orient else 0.0)
    # precession
    zeta = _poly(t, 2.650545, 2306.083227, 0.2988499, 0.01801828, -5.971e-6)
    z = _poly(t, -2.650545, 2306.077181, 1.0927348, 0.01826837, -2.8596e-5)
    theta = _poly(t, 0.0, 2004.191903, -0.4294934, -0.04182264, -7.089e-6)
    P = _turn(3, -z) @ _turn(2, theta) @ _turn(3, -zeta)
    # nutation
    eps = _poly(t, 84381.406, -46.836769, -0.0001831, 0.00200340)
    arg = _NUTATION[:, :5] @ np.array([_poly(t, *a) for a in _ARGUMENTS])
    ps, pt, pc, ec, et_, es = _NUTATION[:, 5:].T[:, :, None] * 1e-7 * AS
    s, c = np.sin(arg), np.cos(arg)
    dpsi, deps = ((ps + pt * t) * s + pc * c).sum(axis=0), ((ec + et_ * t) * c + es * s).sum(axis=0)
    N = _turn(1, -eps - deps) @ _turn(3, -dpsi) @ _turn(1, eps)
    # rotation about the axis: Earth rotation angle, precession in right ascension, equation of the equinoxes
    era = 2.0 * np.pi * ((0.7790572732640 + 0.00273781191135448 * ut1 + ut1 % 1.0) % 1.0)
    gst = era + _poly(t, 0.014506, 4612.156534, 1.3915817, -4.4e-7) + dpsi * np.cos(eps) + 0.00264 * AS * np.sin(arg[0])
    R = _turn(3, gst) @ N @ P
    if orient:                                                 # motion of the pole
        R = _turn(2, -np.array([o.xp_rad for o in orient])) @ _turn(1, -np.array([o.yp_rad for o in orient])) @ R
    return R


def body_fixed(body: str, et, frame: str = "J2000") -> np.ndarray:
    """(n, 3, 3) rotations from the inertial `frame` to the axes fixed to `body`: `earth_fixed` for the Earth and the IAU
    model of SPICE for the others. `body` may also be the name of a frame, such as ITRF93 or MOON_ME, if its kernel is loaded."""
    import spiceypy as sp

    from . import spice
    spice.load_default()
    et = np.atleast_1d(np.asarray(et, float))
    name = body.upper().removeprefix("IAU_")
    if name == "EARTH":
        R = earth_fixed(et)
        return R if frame == "J2000" else R @ np.asarray(sp.pxform(frame, "J2000", 0.0))
    from .constants import RADIUS
    fixed = f"IAU_{name}" if name in RADIUS or body.upper().startswith("IAU_") else body
    return np.array([sp.pxform(frame, fixed, float(t)) for t in et])
