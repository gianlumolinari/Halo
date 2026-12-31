"""Orbits about one body: Keplerian elements, secular J2 drift, eclipses and
the Moon's nodal and apsidal cycles.

Frames. Elements are referred to the central body's equator: for the Earth
this is J2000 (EME2000) itself; for other bodies, the body's mean equator at
the chosen epoch (z along the IAU pole of pck00011 at that epoch, x along the
ascending node of that equator on the J2000 equator, the IAU convention).
`Body.R_eq` rotates equator-frame vectors into J2000.

References
    Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed. (2014): ch. 4 (elements <-> state), eqs. (4.52),
        (4.53) (secular J2 rates), §7.4 (Clohessy-Wiltshire).
    Walter, *Astronautics*, 3rd ed. (2018), eq. (12.3.23) (secular J2 rates of Ω, ω and M).
    Vallado, *Fundamentals of Astrodynamics and Applications* (Sun-synchronous and repeat orbits, shadow, β angle).
    Montenbruck and Gill, *Satellite Orbits* (2000), §3.4.2 (conical shadow).
    Meeus, *Astronomical Algorithms*, 2nd ed. (1998), ch. 47 (mean lunar
        arguments), ch. 54 (eclipses).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import constants as C

TWO_PI = 2.0 * np.pi
DEG = np.pi / 180.0

# Zonal harmonics (unnormalised) and their reference radii.
#   Earth: EGM96 (J2 = 1.08262668e-3, J3 = -2.53265649e-6), R = 6378.1363 km.
#   Moon:  GRAIL GL0660B (Konopliv et al. 2013), J2 = 2.0330e-4, J3 = 8.476e-6,
#          R = 1738.0 km. J2/J3 theory is a poor model of real lunar orbits
#          (the higher harmonics dominate below ~1,000 km); shown for scale.
#   Mars:  MRO110C (Konopliv et al. 2011), J2 = 1.96045e-3, J3 = 3.1450e-5,
#          R = 3396.0 km.
# Rotation rates: Earth 7.292115e-5 rad/s (sidereal), Moon synchronous
# (27.321661 d), Mars 7.088218e-5 rad/s.
BODIES = {
    "EARTH": dict(J2=1.08262668e-3, J3=-2.53265649e-6, R_ref=6378.1363, omega=7.292115e-5),
    "MOON": dict(J2=2.0330e-4, J3=8.476e-6, R_ref=1738.0, omega=TWO_PI / (27.321661 * C.DAY)),
    "MARS": dict(J2=1.96045e-3, J3=3.1450e-5, R_ref=3396.0, omega=7.088218e-5),
    "VENUS": dict(J2=4.458e-6, J3=-2.1e-6, R_ref=6051.8, omega=-TWO_PI / (243.0226 * C.DAY)),
    "MERCURY": dict(J2=5.03e-5, J3=0.0, R_ref=2440.0, omega=TWO_PI / (58.6462 * C.DAY)),
    # Jupiter: Juno gravity field (Iess et al. 2018), unnormalised J2 = 14696.5e-6, J3 = -0.04e-6, R = 71492 km;
    # System III rotation 9 h 55 min 29.7 s
    "JUPITER": dict(J2=1.46965e-2, J3=-4.0e-8, R_ref=71492.0, omega=TWO_PI / 35729.7),
}
# Length of the body's year (days): the period a Sun-synchronous orbit's node must follow.
# The Moon follows the Earth's year.
YEAR_DAYS = {"EARTH": 365.2421897, "MOON": 365.2421897, "MARS": 686.980, "VENUS": 224.701, "MERCURY": 87.969,
             "JUPITER": 4332.589}
SOLAR_RATE = TWO_PI / (365.2421897 * C.DAY)     # mean motion of the mean Sun, rad/s (tropical year)


# =================================================================== bodies
@dataclass
class Body:
    name: str = "EARTH"
    mu: float = 0.0
    R: float = 0.0                     # mean equatorial radius (surface), km
    J2: float = 0.0
    J3: float = 0.0
    R_ref: float = 0.0                 # reference radius of the harmonics, km
    omega: float = 0.0                 # rotation rate, rad/s
    R_eq: np.ndarray = field(default_factory=lambda: np.eye(3))   # equator frame -> J2000

    @classmethod
    def get(cls, name="EARTH", et=0.0, zonal=True):
        n = name.upper()
        d = BODIES.get(n, dict(J2=0.0, J3=0.0, R_ref=C.RADIUS.get(n, 1.0), omega=0.0))
        b = cls(n, C.GM[n], C.RADIUS[n], d["J2"] if zonal else 0.0, d["J3"] if zonal else 0.0,
                d["R_ref"], d["omega"])
        if n == "SUN":
            b.R_eq = ecliptic_frame()                  # heliocentric elements: ecliptic and equinox of J2000
        elif n != "EARTH":
            b.R_eq = equator_frame(n, et)
        return b


def ecliptic_frame():
    """Rotation, ecliptic J2000 -> J2000 (EME2000)."""
    import spiceypy as sp
    from . import spice
    spice.load_default()
    return np.array(sp.pxform("ECLIPJ2000", "J2000", 0.0))


def equator_frame(body, et):
    """Rotation, body mean-equator frame at `et` -> J2000 (IAU node convention)."""
    from . import spice
    import spiceypy as sp
    spice.load_default()
    pole = np.array(sp.pxform(f"IAU_{body.upper()}", "J2000", float(et)))[:, 2]
    x = np.cross([0.0, 0.0, 1.0], pole)
    x /= np.linalg.norm(x)
    y = np.cross(pole, x)
    return np.column_stack([x, y, pole])


# ============================================================ elements
def true_to_ecc(nu, e):
    return 2.0 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))


def ecc_to_true(E, e):
    return 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


def mean_to_ecc(M, e, tol=1e-14):
    """Kepler's equation (elliptic), vectorised Newton from a Danby start."""
    M = np.mod(np.asarray(M, float), TWO_PI)
    e = np.asarray(e, float)
    E = M + 0.85 * e * np.sign(np.sin(M))
    for _ in range(50):
        f = E - e * np.sin(E) - M
        dE = f / (1 - e * np.cos(E))
        E = E - dE
        if np.all(np.abs(dE) < tol):
            break
    return E


def mean_to_true(M, e):
    return ecc_to_true(mean_to_ecc(M, e), e)


def true_to_mean(nu, e):
    E = true_to_ecc(nu, e)
    return np.mod(E - e * np.sin(E), TWO_PI)


def coe2rv(a, e, i, raan, argp, nu, mu):
    """Elliptic elements (rad) -> r, v in the elements' frame; vectorised."""
    a, e, i, raan, argp, nu = np.broadcast_arrays(*(np.asarray(v, float) for v in (a, e, i, raan, argp, nu)))
    p = a * (1 - e * e)
    r = p / (1 + e * np.cos(nu))
    rp = np.stack([r * np.cos(nu), r * np.sin(nu), np.zeros_like(r)], -1)
    vp = np.sqrt(mu / p)[..., None] * np.stack([-np.sin(nu), e + np.cos(nu), np.zeros_like(r)], -1)
    cO, sO, cw, sw, ci, si = np.cos(raan), np.sin(raan), np.cos(argp), np.sin(argp), np.cos(i), np.sin(i)
    Q = np.stack([np.stack([cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si], -1),
                  np.stack([sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si], -1),
                  np.stack([sw * si, cw * si, ci], -1)], -2)
    return np.einsum("...ij,...j->...i", Q, rp), np.einsum("...ij,...j->...i", Q, vp)


def rv2coe(r, v, mu):
    """State -> (a, e, i, raan, argp, nu), rad, for one state. Circular or
    equatorial orbits: raan = 0 (equatorial) and argp = 0 (circular), so nu
    becomes the argument of latitude or the true longitude."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    h = np.cross(r, v)
    hn, rn, vn = np.linalg.norm(h), np.linalg.norm(r), np.linalg.norm(v)
    nvec = np.cross([0.0, 0.0, 1.0], h)
    nn = np.linalg.norm(nvec)
    ev = ((vn**2 - mu / rn) * r - np.dot(r, v) * v) / mu
    e = np.linalg.norm(ev)
    a = 1.0 / (2.0 / rn - vn**2 / mu)
    i = np.arccos(np.clip(h[2] / hn, -1, 1))
    eps = 1e-11
    raan = np.arctan2(nvec[1], nvec[0]) if nn > eps * hn else 0.0
    xnode = nvec / nn if nn > eps * hn else np.array([1.0, 0.0, 0.0])
    hh = h / hn
    if e > eps:
        argp = np.arctan2(np.dot(np.cross(xnode, ev), hh), np.dot(xnode, ev))
        nu = np.arctan2(np.dot(np.cross(ev, r), hh), np.dot(ev, r))
    else:
        argp = 0.0
        nu = np.arctan2(np.dot(np.cross(xnode, r), hh), np.dot(xnode, r))
    return a, e, i, raan % TWO_PI, argp % TWO_PI, nu % TWO_PI


@dataclass
class Elements:
    """Osculating (or mean) elements; angles in rad, a in km."""
    a: float
    e: float
    i: float
    raan: float
    argp: float
    nu: float

    @classmethod
    def from_rp_ra(cls, rp, ra, i, raan, argp, nu):
        return cls((rp + ra) / 2, (ra - rp) / (ra + rp), i, raan, argp, nu)

    @classmethod
    def from_period(cls, period_s, e, mu, i, raan, argp, nu):
        return cls((mu * (period_s / TWO_PI) ** 2) ** (1 / 3), e, i, raan, argp, nu)

    @property
    def rp(self):
        return self.a * (1 - self.e)

    @property
    def ra(self):
        return self.a * (1 + self.e)

    @property
    def M(self):
        return true_to_mean(self.nu, self.e)

    def state(self, mu):
        r, v = coe2rv(self.a, self.e, self.i, self.raan, self.argp, self.nu, mu)
        return np.concatenate([r, v])

    @classmethod
    def from_state(cls, x, mu):
        return cls(*rv2coe(x[:3], x[3:6], mu))

    def as_deg(self):
        return dict(a=self.a, e=self.e, i=self.i / DEG, raan=self.raan / DEG, argp=self.argp / DEG, nu=self.nu / DEG)


def derived(el: Elements, body: Body):
    """Scalar quantities of an elliptic orbit (km, s, km/s, deg)."""
    mu, a, e = body.mu, el.a, el.e
    p = a * (1 - e * e)
    n = np.sqrt(mu / a**3)
    r = p / (1 + e * np.cos(el.nu))
    v = np.sqrt(mu * (2 / r - 1 / a))
    fpa = np.arctan2(e * np.sin(el.nu), 1 + e * np.cos(el.nu))
    x = el.state(mu)
    return dict(
        period=TWO_PI / n, n=n, p=p, energy=-mu / (2 * a), h=np.sqrt(mu * p),
        rp=el.rp, ra=el.ra, hp=el.rp - body.R, ha=el.ra - body.R,
        vp=np.sqrt(mu * (1 + e) / el.rp), va=np.sqrt(mu * (1 - e) / el.ra),
        r=r, v=v, alt=r - body.R, v_circ=np.sqrt(mu / r), v_esc=np.sqrt(2 * mu / r),
        fpa_deg=fpa / DEG, M_deg=el.M / DEG, E_deg=(true_to_ecc(el.nu, e) % TWO_PI) / DEG,
        state=x, state_j2000=np.concatenate([body.R_eq @ x[:3], body.R_eq @ x[3:]]),
    )


# ============================================================ secular J2
def secular_rates(a, e, i, body: Body):
    """Secular rates of Ω, ω, M (rad/s) from J2: Curtis, 3rd ed., eqs. (4.52), (4.53); Walter, 3rd ed.,
    eq. (12.3.23), first order, also for M."""
    n = np.sqrt(body.mu / a**3)
    p = a * (1 - e * e)
    k = n * body.J2 * (body.R_ref / p) ** 2
    ci = np.cos(i)
    raan_dot = -1.5 * k * ci
    argp_dot = 0.75 * k * (5 * ci**2 - 1)
    M_dot = n + 0.75 * k * np.sqrt(1 - e * e) * (3 * ci**2 - 1)
    return raan_dot, argp_dot, M_dot


def drift_summary(el: Elements, body: Body):
    """Secular J2 rates in deg/day and the derived periods (days)."""
    Od, wd, Md = secular_rates(el.a, el.e, el.i, body)
    day = C.DAY
    out = dict(raan_dot=Od / DEG * day, argp_dot=wd / DEG * day, M_dot=Md / DEG * day,
               nodal_period_orbit=TWO_PI / (Md + wd) / 60.0,           # min: node to node
               raan_cycle=abs(TWO_PI / Od) / day if Od else np.inf,
               argp_cycle=abs(TWO_PI / wd) / day if wd else np.inf)
    if body.name == "EARTH":
        rel = Od - SOLAR_RATE
        out["sun_relative_cycle"] = abs(TWO_PI / rel) / day if rel else np.inf   # days for the node to lap the Sun
    return out


def sso_inclination(a, e, body: Body):
    """Inclination (rad) whose nodal regression follows the body's mean Sun
    (the node turns once per body year); nan if none or no J2."""
    if not body.J2:
        return float("nan")
    n = np.sqrt(body.mu / a**3)
    p = a * (1 - e * e)
    rate = TWO_PI / (YEAR_DAYS.get(body.name, 365.2421897) * C.DAY)
    c = -rate / (1.5 * n * body.J2 * (body.R_ref / p) ** 2)
    return float(np.arccos(c)) if abs(c) <= 1 else float("nan")


CRITICAL_INCLINATIONS = (np.arccos(np.sqrt(0.2)), np.pi - np.arccos(np.sqrt(0.2)))   # 63.43°, 116.57°


def frozen_eccentricity(a, i, body: Body):
    """J2-J3 frozen orbit: (e, ω) with de/dt = dω/dt = 0 to first order in e
    : e = -(J3 R / (2 J2 a)) sin i at ω = 90°; a negative
    value means ω = 270°."""
    if not body.J2:
        return float("nan"), float("nan")
    ef = -body.J3 * body.R_ref / (2 * body.J2 * a) * np.sin(i)
    return (abs(ef), np.pi / 2 if ef >= 0 else 1.5 * np.pi)


def repeat_ground_track(k_revs, d_days, e, i, body: Body):
    """Semi-major axis (km) for a ground track that repeats after k_revs nodal
    revolutions in d_days node-relative days (secular J2 included):
    k (ω_b − Ω̇) = d (Ṁ + ω̇)."""
    from scipy.optimize import brentq
    if not body.omega:
        return float("nan")

    def f(a):
        Od, wd, Md = secular_rates(a, e, i, body)
        return k_revs * (body.omega - Od) - d_days * (Md + wd)

    n0 = k_revs / d_days * body.omega
    a0 = (body.mu / n0**2) ** (1 / 3)
    lo, hi = max(body.R * (1 + 1e-3) / (1 - e), 0.7 * a0), 1.4 * a0
    try:
        return float(brentq(f, lo, hi, xtol=1e-6))
    except ValueError:
        return float("nan")


# ===================================================== propagation
def mean_elements_at(el: Elements, body: Body, t):
    """Mean elements at times t (s from epoch) under secular J2 (two-body
    when body.J2 == 0). Returns arrays a, e, i, raan, argp, nu."""
    t = np.asarray(t, float)
    Od, wd, Md = secular_rates(el.a, el.e, el.i, body)
    raan = el.raan + Od * t
    argp = el.argp + wd * t
    M = el.M + Md * t
    nu = mean_to_true(M, el.e)
    one = np.ones_like(t)
    return el.a * one, el.e * one, el.i * one, raan % TWO_PI, argp % TWO_PI, nu


def states_analytic(el: Elements, body: Body, t, frame="equator"):
    """(n, 6) states at t under secular J2; frame 'equator' or 'J2000'."""
    a, e, i, O, w, nu = mean_elements_at(el, body, t)
    r, v = coe2rv(a, e, i, O, w, nu, body.mu)
    if frame.upper() == "J2000":
        r, v = r @ body.R_eq.T, v @ body.R_eq.T
    return np.hstack([r, v])


def propagate_numerical(el: Elements, body: Body, et0, days, n_out=2000, third_bodies=True, zonal=True):
    """Osculating states from the ephemeris model: central point mass + J2
    (pole of the equator frame) + Sun and Moon/Earth point masses from DE440.
    Returns t (s), states in the equator frame (n, 6)."""
    from .models import EphemerisNBody
    from .propagate import propagate
    others = {"EARTH": ("MOON", "SUN"), "MOON": ("EARTH", "SUN"), "SUN": ("JUPITER", "EARTH")}.get(
        body.name, ("SUN",)) if third_bodies else ()                    # never the centre itself
    pole = body.R_eq[:, 2]
    model = EphemerisNBody(center=body.name, bodies=tuple(others) or ("SUN",), et_ref=float(et0), lstar=body.R,
                           span=(-1.0, days + 1.0), eps=1.0 if others else 0.0,
                           j2=body.J2 if zonal else 0.0, j2_radius=body.R_ref, pole=tuple(pole), slot=6)
    x0 = el.state(body.mu)
    x0 = np.concatenate([body.R_eq @ x0[:3], body.R_eq @ x0[3:]])
    t = np.linspace(0.0, days * C.DAY, n_out)
    s = propagate(model, model.from_dim(x0), 0.0, float(model.tau(et0 + t[-1])), t_eval=model.tau(et0 + t),
                  rtol=1e-11, atol=1e-11)
    X = np.array([model.to_dim(x) for x in s.x])
    X = np.hstack([X[:, :3] @ body.R_eq, X[:, 3:] @ body.R_eq])        # back to the equator frame
    return t[: len(X)], X


def elements_history(X, mu):
    """(n, 6) states -> (n, 6) osculating elements (a, e, i, Ω, ω, ν)."""
    return np.array([rv2coe(x[:3], x[3:], mu) for x in X])


def ground_track(el: Elements, body: Body, et0, t):
    """Planetocentric longitude and latitude (deg) of the sub-satellite point."""
    from .earth import body_fixed
    r = np.einsum("nij,nj->ni", body_fixed(body.name, et0 + np.asarray(t, float)), states_analytic(el, body, t, frame="J2000")[:, :3])
    return np.degrees(np.arctan2(r[:, 1], r[:, 0])), np.degrees(np.arcsin(r[:, 2] / np.linalg.norm(r, axis=1)))


# ============================================================ eclipses
def _shadow_fraction(r_sc, r_sun, r_body, R_body, R_sun=C.RADIUS["SUN"]):
    from .analysis import shadow_fraction
    return shadow_fraction(r_sc, r_sun, r_body, R_body, R_sun)


def occulters(body: Body):
    """Bodies that can shadow an orbiter of `body`: itself and its big neighbour."""
    return {"EARTH": ("EARTH", "MOON"), "MOON": ("MOON", "EARTH")}.get(body.name, (body.name,))


def beta_angle(el: Elements, body: Body, et0, t):
    """β (deg): angle between the orbit plane and the Sun direction, with the
    node moving under secular J2."""
    from . import spice
    _, _, i, O, _, _ = mean_elements_at(el, body, t)
    h = np.stack([np.sin(O) * np.sin(i), -np.cos(O) * np.sin(i), np.cos(i)], -1) @ body.R_eq.T
    s = spice.position("SUN", et0 + np.asarray(t, float), body.name, "J2000")
    s = np.atleast_2d(s)
    return np.degrees(np.arcsin(np.sum(h * s, axis=1) / np.linalg.norm(s, axis=1)))


@dataclass
class Eclipse:
    body: str            # occulting body
    start: float         # s from epoch (penumbra entry)
    end: float           # penumbra exit
    umbra_start: float   # nan if no umbra (or antumbra only)
    umbra_end: float
    depth: float         # largest fraction of the solar disc hidden

    @property
    def duration(self):
        return self.end - self.start

    @property
    def umbra_duration(self):
        return 0.0 if np.isnan(self.umbra_start) else self.umbra_end - self.umbra_start


def shadow_along(el: Elements, body: Body, et0, t, occ=None):
    """Shadow fraction per occulting body at times t: {name: (n,) array}."""
    from . import spice
    t = np.asarray(t, float)
    ets = et0 + t
    rsc = states_analytic(el, body, t, frame="J2000")[:, :3]
    rsun = np.atleast_2d(spice.position("SUN", ets, body.name, "J2000"))
    out = {}
    for ob in occ or occulters(body):
        rb = np.zeros_like(rsc) if ob == body.name else np.atleast_2d(spice.position(ob, ets, body.name, "J2000"))
        out[ob] = _shadow_fraction(rsc, rsun, rb, C.RADIUS[ob])
    return out


def _edges(t, f, level):
    """Index pairs (k, k+1) where f crosses `level`, and the sign of the crossing."""
    above = f > level
    k = np.nonzero(above[1:] != above[:-1])[0]
    return k, np.where(above[k + 1], 1, -1)


def eclipses(el: Elements, body: Body, et0, days, step=None, occ=None, iters=40):
    """Eclipse intervals over `days` (penumbra and umbra, each edge located to
    ~1 ms by bisection on the analytic secular-J2 orbit). `step` defaults to
    1/400 of the orbital period (capped at 120 s) so a short eclipse is not missed."""
    period = TWO_PI * np.sqrt(el.a**3 / body.mu)
    step = step or min(period / 400.0, 120.0)
    t = np.arange(0.0, days * C.DAY + step, step)
    fr = shadow_along(el, body, et0, t, occ)
    found = []
    for ob, f in fr.items():
        def frac(tt, ob=ob):
            return shadow_along(el, body, et0, tt, (ob,))[ob]

        def refine(k, level):
            lo, hi = t[k].copy(), t[k + 1].copy()
            flo = frac(lo) > level
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                fm = frac(mid) > level
                same = fm == flo
                lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
                if np.max(hi - lo) < 1e-3:
                    break
            return 0.5 * (lo + hi)

        kp, sp_ = _edges(t, f, 0.0)
        ku, su = _edges(t, f, 1.0 - 1e-9)
        tp = refine(kp, 0.0) if len(kp) else np.array([])
        tu = refine(ku, 1.0 - 1e-9) if len(ku) else np.array([])
        # pair entries and exits (an eclipse in progress at the ends is clipped)
        ent = list(tp[sp_ > 0])
        ext = list(tp[sp_ < 0])
        if f[0] > 0:
            ent.insert(0, t[0])
        if f[-1] > 0:
            ext.append(t[-1])
        uent, uext = tu[su > 0], tu[su < 0]
        for a, b in zip(ent, ext):
            m = (t >= a) & (t <= b)
            depth = float(f[m].max()) if np.any(m) else float(frac(np.array([(a + b) / 2]))[0])
            ua = uent[(uent >= a) & (uent <= b)]
            ub = uext[(uext >= a) & (uext <= b)]
            us = float(ua[0]) if len(ua) else (a if depth >= 1 - 1e-9 and f[0] >= 1 - 1e-9 and a == t[0] else np.nan)
            ue = float(ub[-1]) if len(ub) else (b if not np.isnan(us) else np.nan)
            found.append(Eclipse(ob, float(a), float(b), us, ue, min(depth, 1.0)))
    found.sort(key=lambda e: e.start)
    return found


def eclipse_summary(ecl, days, period):
    tot = sum(e.duration for e in ecl)
    return dict(count=len(ecl), by_body={b: sum(1 for e in ecl if e.body == b) for b in sorted({e.body for e in ecl})},
                longest=max((e.duration for e in ecl), default=0.0),
                longest_umbra=max((e.umbra_duration for e in ecl), default=0.0),
                shadow_fraction=tot / (days * C.DAY), orbits=days * C.DAY / period)


def eclipse_season(el: Elements, body: Body, et0, days, step_days=1.0, n_orbit=720):
    """β angle and eclipse duration per orbit, day by day, from the central
    body's shadow (conical, Sun held fixed over one orbit). Returns dict of
    arrays: t (days), beta (deg), duration (min, penumbra), umbra (min),
    beta_star (deg, circular-orbit limit asin(R/a))."""
    from . import spice
    td = np.arange(0.0, days + 1e-9, step_days)
    ts = td * C.DAY
    a, e, i, O, w, _ = mean_elements_at(el, body, ts)
    period = TWO_PI * np.sqrt(el.a**3 / body.mu)
    E = np.linspace(0, TWO_PI, n_orbit, endpoint=False)
    nu = ecc_to_true(E, el.e)
    dtw = (1 - el.e * np.cos(E)) * period / n_orbit        # time weight of each eccentric-anomaly sample
    r, _ = coe2rv(a[:, None], e[:, None], i[:, None], O[:, None], w[:, None], nu[None, :], body.mu)
    r = r @ body.R_eq.T
    sun = np.atleast_2d(spice.position("SUN", et0 + ts, body.name, "J2000"))
    sunb = np.broadcast_to(sun[:, None, :], r.shape)
    f = _shadow_fraction(r.reshape(-1, 3), sunb.reshape(-1, 3), np.zeros((r.size // 3, 3)),
                         body.R).reshape(len(td), n_orbit)
    dur = _covered(f > 0, f, 0.0) @ dtw / 60.0
    umb = _covered(f >= 1 - 1e-9, f, 1.0 - 1e-9) @ dtw / 60.0
    beta = beta_angle(el, body, et0, ts)
    return dict(t=td, beta=beta, duration=dur, umbra=umb, period_min=period / 60.0,
                beta_star=np.degrees(np.arcsin(min(body.R / el.a, 1.0))))


def _covered(inside, f, level):
    """Per-sample weight of a periodic sampled indicator, with each boundary
    sample weighted by the linearly interpolated crossing (removes the
    staircase of a plain count)."""
    w = inside.astype(float)
    nxt, prv = np.roll(f, -1, axis=-1), np.roll(f, 1, axis=-1)
    ins_n, ins_p = np.roll(inside, -1, axis=-1), np.roll(inside, 1, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        exit_ = inside & ~ins_n                       # last inside sample: covered up to the crossing
        w = np.where(exit_, 0.5 + np.clip((f - level) / (f - nxt), 0, 1), w)
        entry = inside & ~ins_p                       # first inside sample: covered from the crossing
        w = np.where(entry, w - 0.5 + np.clip((f - level) / (f - prv), 0, 1), w)
    return np.clip(w, 0.0, 1.0)


def cylindrical_eclipse_minutes(a, beta_deg, body: Body):
    """Eclipse duration (min) of a circular orbit in a cylindrical shadow:
    T/π · acos(sqrt(h² + 2Rh) / (a cos β))."""
    h = a - body.R
    period = TWO_PI * np.sqrt(a**3 / body.mu)
    c = np.sqrt(h * h + 2 * body.R * h) / (a * np.cos(np.radians(beta_deg)))
    return np.where(c < 1, period / np.pi * np.arccos(np.clip(c, -1, 1)), 0.0) / 60.0


# ============================================================ Moon cycles
def _T(et):
    return np.asarray(et, float) / (36525.0 * C.DAY)


# Mean lunar arguments, Meeus eq. 47.1-47.7 (deg, T in Julian centuries TT from J2000;
# quadratic and higher terms kept for the node and perigee).
_PREC = 5029.0966 / 3600.0      # general precession in longitude, deg/century (IAU 2006, leading term)


def moon_mean_node(et):
    """Mean longitude of the Moon's ascending node, deg, referred to the
    ecliptic and equinox of J2000 (Meeus 47.7 minus the general precession)."""
    T = _T(et)
    om = 125.0445479 - 1934.1362891 * T + 0.0020754 * T**2 + T**3 / 467441 - T**4 / 60616000
    return np.mod(om - _PREC * T, 360.0)


def moon_mean_perigee(et):
    """Mean longitude of the Moon's perigee (L' − M'), deg, J2000 ecliptic."""
    T = _T(et)
    Lp = 218.3164477 + 481267.88123421 * T - 0.0015786 * T**2 + T**3 / 538841 - T**4 / 65194000
    Mp = 134.9633964 + 477198.8675055 * T + 0.0087414 * T**2 + T**3 / 69699 - T**4 / 14712000
    return np.mod(Lp - Mp - _PREC * T, 360.0)


def lunar_periods():
    """Periods from the linear rates of Meeus ch. 47 (deg per Julian century):
    (value in days, formula)."""
    cy = 36525.0
    rates = dict(L=481267.88123421, D=445267.1114034, Mp=477198.8675055, F=483202.0175233,
                 Om=1934.1362891, Sun=36000.76983)
    peri = rates["L"] - rates["Mp"]
    synodic = 360 * cy / rates["D"]
    return {
        "sidereal month": (360 * cy / rates["L"], "360° / L̇ (Moon's mean longitude)"),
        "synodic month": (synodic, "360° / Ḋ (mean elongation)"),
        "draconic month": (360 * cy / rates["F"], "360° / Ḟ (argument of latitude: node to node)"),
        "anomalistic month": (360 * cy / rates["Mp"], "360° / Ṁ' (perigee to perigee)"),
        "nodal regression": (360 * cy / rates["Om"], "360° / |Ω̇| (node retrograde)"),
        "apsidal precession": (360 * cy / peri, "360° / (L̇ − Ṁ') (perigee prograde)"),
        "eclipse year": (360 * cy / (rates["Sun"] + rates["Om"]), "360° / (L̇☉ + |Ω̇|) (Sun node to node)"),
        "eclipse season spacing": (180 * cy / (rates["Sun"] + rates["Om"]), "half the eclipse year"),
        "Saros": (223 * synodic, "223 synodic months ≈ 242 draconic ≈ 239 anomalistic"),
    }


def moon_osculating(ets):
    """Osculating geocentric elements of the Moon from DE440, J2000 ecliptic:
    dict of arrays node (deg), perigee longitude ϖ = Ω + ω (deg), i (deg), e, a (km)."""
    from . import spice
    X = np.atleast_2d(spice.state("MOON", np.asarray(ets, float), "EARTH", "ECLIPJ2000"))
    mu = C.GM["EARTH"] + C.GM["MOON"]
    E = elements_history(X, mu)
    return dict(node=np.degrees(E[:, 3]), perigee=np.degrees((E[:, 3] + E[:, 4]) % TWO_PI),
                i=np.degrees(E[:, 2]), e=E[:, 1], a=E[:, 0])


# ------------------------------------------------------- eclipse finder
R_EARTH_EQ = 6378.137
FLATTENING = 1.0 / 298.257
DANJON = 1.0 + 1.0 / 85.0          # enlargement of the Earth's shadow (Danjon)


def _apparent(target, et):
    """Apparent geocentric J2000 position (light time and stellar aberration)."""
    import spiceypy as sp
    from . import spice
    spice.load_default()
    return np.array(sp.spkpos(spice.naif(target), float(et), "J2000", "LT+S", "EARTH")[0])


def _fundamental(et, kind):
    """Closest approach of the shadow axis, in the fundamental plane.
    Solar: axis Sun -> Moon, Earth centre offset. Lunar: axis Sun -> Earth
    (anti-solar), Moon centre offset. Returns (x, y) in km (y towards the
    north celestial pole), S, M."""
    S, M = _apparent("SUN", et), _apparent("MOON", et)
    if kind == "solar":
        u = (M - S) / np.linalg.norm(M - S)
        p = -M - np.dot(-M, u) * u                 # Earth centre relative to the axis point nearest it
        p = -p                                     # axis relative to Earth centre
    else:
        u = -S / np.linalg.norm(S)
        p = M - np.dot(M, u) * u                   # Moon centre relative to the axis
    yv = np.array([0.0, 0.0, 1.0]) - u[2] * u
    yv /= np.linalg.norm(yv)
    xv = np.cross(yv, u)
    return np.dot(p, xv), np.dot(p, yv), S, M, u


def _greatest(et_guess, kind):
    from scipy.optimize import minimize_scalar

    def d(et):
        x, y, *_ = _fundamental(et, kind)
        return np.hypot(x, y)
    res = minimize_scalar(d, bounds=(et_guess - 0.6 * C.DAY, et_guess + 0.6 * C.DAY), method="bounded",
                          options=dict(xatol=0.5))
    return float(res.x)


def _syzygies(et0, et1):
    """New and full Moons in [et0, et1]: list of (et, 'new' | 'full')."""
    from scipy.optimize import brentq
    from . import spice

    def elong(et):
        s = spice.position("SUN", et, "EARTH", "ECLIPJ2000")
        m = spice.position("MOON", et, "EARTH", "ECLIPJ2000")
        s, m = np.atleast_2d(s), np.atleast_2d(m)
        return np.mod(np.arctan2(m[:, 1], m[:, 0]) - np.arctan2(s[:, 1], s[:, 0]) + np.pi, TWO_PI) - np.pi

    t = np.arange(et0 - C.DAY, et1 + C.DAY, 0.25 * C.DAY)
    g = elong(t)
    out = []
    for k in range(len(t) - 1):
        a, b = g[k], g[k + 1]
        if a < 0 <= b:                                           # new Moon (elongation through 0)
            out.append((brentq(lambda x: elong(x)[0], t[k], t[k + 1], xtol=1.0), "new"))
        if a > 0 and b < 0 and a - b > np.pi:                    # wrap at ±π: full Moon
            out.append((brentq(lambda x: np.mod(elong(x)[0], TWO_PI) - np.pi, t[k], t[k + 1], xtol=1.0), "full"))
    return [(e, k) for e, k in out if et0 <= e <= et1]


@dataclass
class EclipseEvent:
    kind: str           # "solar" | "lunar"
    type: str           # total, annular, partial, penumbral, ...
    et: float           # TDB of greatest eclipse (closest axis approach)
    gamma: float        # signed axis distance, Earth equatorial radii (north positive)
    node_angle: float   # Sun's angular distance from the nearer lunar node at the event (deg)

    @property
    def tdb(self):
        from . import spice
        import spiceypy as sp
        spice.load_default()
        return sp.timout(self.et, "YYYY-MM-DD HR:MN:SC ::TDB")

    @property
    def utc(self):
        from . import spice
        return spice.et2utc(self.et, "ISOC", 0)


def find_eclipses(et0, et1, kinds=("solar", "lunar")):
    """Solar and lunar eclipses between et0 and et1 from DE440 geometry.
    Greatest eclipse is the closest approach of the shadow axis to the Earth's
    centre (solar) or of the Moon's centre to the shadow axis (lunar).
    Solar types: central if the axis meets the (flattened) Earth, total or
    annular from the umbra radius at that surface point; partial if the
    penumbra touches the Earth. Lunar: umbral shadow enlarged by 1/85 (Danjon)."""
    Rs, Rm = C.RADIUS["SUN"], C.RADIUS["MOON"]
    events = []
    for et_s, phase in _syzygies(et0, et1):
        kind = "solar" if phase == "new" else "lunar"
        if kind not in kinds:
            continue
        # quick rejection: the Moon's ecliptic latitude must be small
        m = _apparent("MOON", et_s)
        from . import spice
        mec = np.asarray(spice.xform("J2000", "ECLIPJ2000", et_s))[:3, :3] @ m
        if abs(np.degrees(np.arcsin(mec[2] / np.linalg.norm(mec)))) > 1.8:
            continue
        et = _greatest(et_s, kind)
        x, y, S, M, u = _fundamental(et, kind)
        y_f = y / (1 - FLATTENING)                      # flattening: stretch y onto a spherical Earth
        d = np.hypot(x, y)
        d_f = np.hypot(x, y_f)
        gamma = np.sign(y) * d / R_EARTH_EQ
        typ = None
        if kind == "solar":
            D = np.linalg.norm(M - S)
            L0 = -np.dot(M, u)                          # Moon -> fundamental plane through the Earth centre
            r_pen = Rm + L0 * (Rs + Rm) / D
            r_umb = Rm - L0 * (Rs - Rm) / D             # < 0: antumbra (annular)
            if d_f < R_EARTH_EQ:
                L = L0 - np.sqrt(R_EARTH_EQ**2 - d_f**2)
                typ = "total" if Rm - L * (Rs - Rm) / D > 0 else "annular"
            elif d_f < R_EARTH_EQ + abs(r_umb):
                typ = ("total" if r_umb > 0 else "annular") + " (non-central)"
            elif d_f < R_EARTH_EQ + r_pen:
                typ = "partial"
        else:
            Re = R_EARTH_EQ * (1 - FLATTENING / 2) * DANJON
            Dse = np.linalg.norm(S)
            L = np.dot(M, u)
            r_umb = Re - L * (Rs - Re) / Dse
            r_pen = Re + L * (Rs + Re) / Dse
            if d + Rm < r_umb:
                typ = "total"
            elif d - Rm < r_umb:
                typ = "partial"
            elif d - Rm < r_pen:
                typ = "penumbral"
        if typ is None:
            continue
        sun_lon = np.degrees(np.arctan2(*(np.asarray(spice.position("SUN", et, "EARTH", "ECLIPJ2000"))[[1, 0]])))
        node = float(moon_osculating([et])["node"][0])
        dn = (sun_lon - node + 90.0) % 180.0 - 90.0
        events.append(EclipseEvent(kind, typ, et, float(gamma), float(dn)))
    return events


# ============================================================ ground stations
# Approximate geodetic positions (deg, deg east, km); used as planetocentric on a
# sphere of the body's equatorial radius, so elevations carry the latitude
# difference (< 0.2°) of the oblate Earth.
STATIONS = {
    "Kiruna (ESTRACK)": (67.857, 20.964, 0.40),
    "Redu (ESTRACK)": (50.002, 5.146, 0.38),
    "Cebreros (ESTRACK)": (40.453, -4.368, 0.79),
    "Kourou (ESTRACK)": (5.251, -52.805, 0.01),
    "New Norcia (ESTRACK)": (-31.048, 116.191, 0.25),
    "Malargüe (ESTRACK)": (-35.776, -69.398, 1.55),
    "Goldstone (DSN)": (35.426, -116.890, 1.00),
    "Madrid (DSN)": (40.431, -4.248, 0.83),
    "Canberra (DSN)": (-35.401, 148.982, 0.69),
}


NETWORKS = {"All ESTRACK": [k for k in STATIONS if "ESTRACK" in k], "All DSN": [k for k in STATIONS if "DSN" in k]}


def union_intervals(iv):
    """Merge overlapping (start, end) intervals."""
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def station_vectors(lat, lon, alt, body: Body, ets):
    """Station position and local vertical in J2000 at each et (planetocentric sphere)."""
    from .earth import body_fixed
    la, lo = np.radians(lat), np.radians(lon)
    n_f = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    n = n_f @ body_fixed(body.name, ets)                       # the transpose of each matrix times n_f
    return (body.R + alt) * n, n


def elevation(el: Elements, body: Body, et0, t, station):
    """Elevation (deg) of the spacecraft seen from `station` = (lat, lon, alt)."""
    t = np.atleast_1d(np.asarray(t, float))
    r = states_analytic(el, body, t, frame="J2000")[:, :3]
    rs, n = station_vectors(*station, body, et0 + t)
    rho = r - rs
    return np.degrees(np.arcsin(np.einsum("ij,ij->i", rho, n) / np.linalg.norm(rho, axis=1)))


@dataclass
class Pass:
    aos: float          # s from epoch
    los: float
    max_el: float       # deg
    t_max: float

    @property
    def duration(self):
        return self.los - self.aos


def passes(el: Elements, body: Body, et0, days, station, min_el=5.0, step=None, iters=40):
    """Station passes above `min_el` over `days`: AOS/LOS by bisection on the
    analytic secular-J2 orbit (edges to ~1 ms), maximum elevation by a
    parabolic refinement of the sampled peak."""
    period = TWO_PI * np.sqrt(el.a**3 / body.mu)
    step = step or min(period / 200.0, 60.0)
    t = np.arange(0.0, days * C.DAY + step, step)
    e = elevation(el, body, et0, t, station) - min_el
    up = e > 0
    k = np.nonzero(up[1:] != up[:-1])[0]

    def refine(k):
        lo, hi = t[k].copy(), t[k + 1].copy()
        flo = elevation(el, body, et0, lo, station) - min_el > 0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            fm = elevation(el, body, et0, mid, station) - min_el > 0
            same = fm == flo
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
            if np.max(hi - lo) < 1e-3:
                break
        return 0.5 * (lo + hi)

    edges = refine(k) if len(k) else np.array([])
    rising = up[k + 1] if len(k) else np.array([], bool)
    aos = list(edges[rising])
    los = list(edges[~rising])
    if up[0]:
        aos.insert(0, t[0])
    if up[-1]:
        los.append(t[-1])
    out = []
    for a, b in zip(aos, los):
        m = (t >= a) & (t <= b)
        if np.any(m):
            j = np.nonzero(m)[0][np.argmax(e[m])]
            tm, em = t[j], e[j] + min_el
            if 0 < j < len(t) - 1:                         # parabola through the peak and its neighbours
                y0, y1, y2 = e[j - 1], e[j], e[j + 1]
                den = y0 - 2 * y1 + y2
                if den < 0:
                    d = 0.5 * (y0 - y2) / den
                    tm = t[j] + d * step
                    em = float(elevation(el, body, et0, tm, station)[0])
        else:
            tm = 0.5 * (a + b)
            em = float(elevation(el, body, et0, tm, station)[0])
        out.append(Pass(float(a), float(b), float(em), float(tm)))
    return out


# ============================================================ covariance
def ric_frame(x):
    """Rows: radial, in-track (along h × r), cross-track unit vectors."""
    r, v = np.asarray(x[:3]), np.asarray(x[3:6])
    R = r / np.linalg.norm(r)
    Cc = np.cross(r, v)
    Cc /= np.linalg.norm(Cc)
    I = np.cross(Cc, R)
    return np.vstack([R, I, Cc])


def covariance_ric(el: Elements, body: Body, sig_pos_km, sig_vel_ms, hours, n_out=200, unscented=True,
                   model="two-body", et0=0.0):
    """Propagate a diagonal initial covariance (σ_r per axis in km, σ_v per
    axis in m/s) with the linear map (STM) at each output time, and the
    unscented transform at the end as a check of the linear assumption.
    model 'two-body' (equator frame) or 'ephemeris' (the body's J2 and DE440
    point masses, J2000, from et0; the STM of that model agrees with finite
    differences to 2e-8). Returns t (s), 1σ radial/in-track/cross-track
    position (km), the RSS position σ (km), and the unscented RSS at the end."""
    from .analysis import covariance_linear, covariance_unscented
    from .models import EphemerisNBody, TwoBody
    x0 = el.state(body.mu)
    P0 = np.diag([sig_pos_km**2] * 3 + [(sig_vel_ms * 1e-3) ** 2] * 3)
    t = np.linspace(0.0, hours * 3600.0, n_out)
    if model == "ephemeris":
        others = {"EARTH": ("MOON", "SUN"), "MOON": ("EARTH", "SUN"), "SUN": ("JUPITER", "EARTH")}.get(
            body.name, ("SUN",))
        m = EphemerisNBody(center=body.name, bodies=others, et_ref=float(et0), lstar=body.R,
                           span=(-1.0, hours / 24.0 + 1.0), j2=body.J2, j2_radius=body.R_ref,
                           pole=tuple(body.R_eq[:, 2]), slot=6)          # one model per job: shares the slot
        x0 = np.r_[body.R_eq @ x0[:3], body.R_eq @ x0[3:]]
        D = np.diag([1 / m.lstar] * 3 + [m.tstar / m.lstar] * 3)          # dimensional -> model units
        Di = np.linalg.inv(D)
        y0, Q0 = m.from_dim(x0), D @ P0 @ D
        taus = np.asarray(m.tau(et0 + t))
        out = [(m.to_dim(xf), Di @ P @ Di) for xf, P in covariance_linear(m, y0, Q0, 0.0, taus[-1], times=taus[1:])]
    else:
        m = TwoBody(mu=body.mu, center=body.name, frame="equator")
        out = covariance_linear(m, x0, P0, 0.0, t[-1], times=t[1:])
    ric = np.zeros((n_out, 3))
    rss = np.zeros(n_out)
    ric[0] = sig_pos_km
    rss[0] = np.sqrt(3) * sig_pos_km
    for k, (xf, P) in enumerate(out, start=1):
        Q = ric_frame(xf)
        Pr = Q @ P[:3, :3] @ Q.T
        ric[k] = np.sqrt(np.maximum(np.diag(Pr), 0))
        rss[k] = np.sqrt(np.trace(P[:3, :3]))
    res = dict(t=t, ric=ric, rss=rss, model=model)
    if unscented:
        if model == "ephemeris":
            mean, Pu = covariance_unscented(m, y0, Q0, 0.0, taus[-1])
            mean, Pu = m.to_dim(mean), Di @ Pu @ Di
        else:
            mean, Pu = covariance_unscented(m, x0, P0, 0.0, t[-1])
        Q = ric_frame(mean)
        res["ut_ric"] = np.sqrt(np.maximum(np.diag(Q @ Pu[:3, :3] @ Q.T), 0))
        res["ut_rss"] = float(np.sqrt(np.trace(Pu[:3, :3])))
    return res


# ============================================================ sweeps
SWEEP_INPUTS = {
    "perigee altitude [km]": "hp", "apogee altitude [km]": "ha", "both altitudes (circular) [km]": "h",
    "eccentricity": "e", "inclination [deg]": "i", "RAAN [deg]": "raan", "argument of periapsis [deg]": "argp",
    "epoch [days from the page epoch]": "epoch",
}
SWEEP_OUTPUTS = {
    "period [min]": "period", "nodal regression Ω̇ [deg/day]": "raan_dot", "apsidal rate ω̇ [deg/day]": "argp_dot",
    "longest eclipse per orbit over the span [min]": "ecl_max",
    "time in the central body's shadow over the span [%]": "ecl_frac",
    "days with eclipses over the span": "ecl_days", "largest |β| over the span [deg]": "beta_max",
    "Sun-synchronous inclination [deg]": "sso_i",
}


def _with(el: Elements, body: Body, var, v):
    hp, ha = el.rp - body.R, el.ra - body.R
    a, e, i, O, w = el.a, el.e, el.i, el.raan, el.argp
    if var in ("hp", "ha", "h"):
        hp, ha = (v, ha) if var == "hp" else (hp, v) if var == "ha" else (v, v)
        rp, ra = body.R + min(hp, ha), body.R + max(hp, ha)
        a, e = (rp + ra) / 2, (ra - rp) / (ra + rp)
    elif var == "e":
        e = v
    elif var == "i":
        i = np.radians(v)
    elif var == "raan":
        O = np.radians(v)
    elif var == "argp":
        w = np.radians(v)
    return Elements(a, e, i, O, w, el.nu)


def sweep(el: Elements, body: Body, et0, span_days, var, values, outputs, progress=None):
    """Scalar outputs of the orbit as one input varies. Returns {output: array}."""
    res = {o: np.full(len(values), np.nan) for o in outputs}
    need_season = body.name != "SUN" and any(o.startswith("ecl") or o == "beta_max" for o in outputs)
    for k, v in enumerate(values):
        e2 = el if var == "epoch" else _with(el, body, var, v)
        t0 = et0 + (v * C.DAY if var == "epoch" else 0.0)
        if not (0 <= e2.e < 1) or e2.rp <= body.R:
            continue
        d = drift_summary(e2, body)
        vals = dict(period=TWO_PI * np.sqrt(e2.a**3 / body.mu) / 60.0, raan_dot=d["raan_dot"],
                    argp_dot=d["argp_dot"], sso_i=np.degrees(sso_inclination(e2.a, e2.e, body)))
        if need_season:
            s = eclipse_season(e2, body, t0, span_days, step_days=max(span_days / 300.0, 0.05), n_orbit=1440)
            vals.update(ecl_max=float(s["duration"].max()),
                        ecl_frac=float(np.mean(s["duration"]) / s["period_min"] * 100.0),
                        ecl_days=float(np.sum(s["duration"] > 0) * (s["t"][1] - s["t"][0]) if len(s["t"]) > 1 else 0),
                        beta_max=float(np.max(np.abs(s["beta"]))))
        for o in outputs:
            res[o][k] = vals.get(o, np.nan)                   # eclipse outputs are undefined about the Sun
        if progress and (k + 1) % max(1, len(values) // 20) == 0:
            progress(f"sweep {k + 1}/{len(values)}")
    return res



# ============================================================ manoeuvres
def hohmann(r1, r2, mu):
    """Coplanar Hohmann transfer between circular orbits of radius r1, r2:
    (Δv1, Δv2, time of flight [s]); Δv > 0 means speed increase."""
    at = 0.5 * (r1 + r2)
    v1, v2 = np.sqrt(mu / r1), np.sqrt(mu / r2)
    vp, va = np.sqrt(mu * (2 / r1 - 1 / at)), np.sqrt(mu * (2 / r2 - 1 / at))
    return vp - v1, v2 - va, np.pi * np.sqrt(at**3 / mu)


def bielliptic(r1, r2, rb, mu):
    """Bi-elliptic transfer through the intermediate radius rb:
    (Δv1, Δv2, Δv3, time of flight [s]), magnitudes."""
    a1, a2 = 0.5 * (r1 + rb), 0.5 * (r2 + rb)
    dv1 = np.sqrt(mu * (2 / r1 - 1 / a1)) - np.sqrt(mu / r1)
    dv2 = abs(np.sqrt(mu * (2 / rb - 1 / a2)) - np.sqrt(mu * (2 / rb - 1 / a1)))
    dv3 = abs(np.sqrt(mu * (2 / r2 - 1 / a2)) - np.sqrt(mu / r2))
    return dv1, dv2, dv3, np.pi * (np.sqrt(a1**3 / mu) + np.sqrt(a2**3 / mu))


def plane_change(v, di):
    """Δv of a pure plane change by di (rad) at speed v."""
    return 2 * v * np.sin(abs(di) / 2)


def combined_burn(va, vb, di):
    """Δv of one burn that changes speed va -> vb and the plane by di."""
    return np.sqrt(va * va + vb * vb - 2 * va * vb * np.cos(di))


def hohmann_with_plane_change(r1, r2, di, mu, n=2001):
    """Hohmann transfer with the plane change split between the two burns;
    the split s (fraction done at the first burn) minimises the total.
    Returns dict(dv1, dv2, total, split, tof, dv_plane_only_at_end)."""
    at = 0.5 * (r1 + r2)
    v1, v2 = np.sqrt(mu / r1), np.sqrt(mu / r2)
    vp, va = np.sqrt(mu * (2 / r1 - 1 / at)), np.sqrt(mu * (2 / r2 - 1 / at))
    s = np.linspace(0.0, 1.0, n)
    tot = combined_burn(v1, vp, s * di) + combined_burn(va, v2, (1 - s) * di)
    k = int(np.argmin(tot))
    lo, hi = s[max(k - 1, 0)], s[min(k + 1, n - 1)]
    from scipy.optimize import minimize_scalar
    f = lambda x: combined_burn(v1, vp, x * di) + combined_burn(va, v2, (1 - x) * di)   # noqa: E731
    best = minimize_scalar(f, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10)) if hi > lo else None
    sb = float(best.x) if best is not None else float(s[k])
    d1, d2 = combined_burn(v1, vp, sb * di), combined_burn(va, v2, (1 - sb) * di)
    return dict(dv1=float(d1), dv2=float(d2), total=float(d1 + d2), split=sb, tof=np.pi * np.sqrt(at**3 / mu),
                dv_plane_only_at_end=float(abs(vp - v1) + combined_burn(va, v2, di)))


def plane_angle(e1: Elements, e2: Elements):
    """Angle between two orbit planes (rad), from their normals."""
    def nrm(e):
        return np.array([np.sin(e.raan) * np.sin(e.i), -np.cos(e.raan) * np.sin(e.i), np.cos(e.i)])
    return float(np.arccos(np.clip(np.dot(nrm(e1), nrm(e2)), -1, 1)))


def node_drift_wait(e1: Elements, e2: Elements, body: Body):
    """Days for the J2 drift difference between orbit 1 (a parking orbit) and
    orbit 2 to close their RAAN difference (inf if the rates are equal)."""
    O1, _, _ = secular_rates(e1.a, e1.e, e1.i, body)
    O2, _, _ = secular_rates(e2.a, e2.e, e2.i, body)
    d = (e2.raan - e1.raan) % TWO_PI
    rel = O1 - O2
    if abs(rel) < 1e-20:
        return float("inf")
    if rel < 0:
        d = TWO_PI - d
    return float(d / abs(rel) / C.DAY)


def transfer_summary(e1: Elements, e2: Elements, body: Body, rb=None):
    """Manoeuvres from orbit 1 to orbit 2, both treated as circular at their
    semi-major axes: Hohmann, Hohmann with the optimal plane-change split,
    bi-elliptic through rb (default 3 × the larger radius), the pure plane
    change at each radius, and the J2 node-drift wait that replaces an
    explicit RAAN change."""
    r1, r2 = e1.a, e2.a
    di = plane_angle(e1, e2)
    h1, h2, tof = hohmann(r1, r2, body.mu)
    hp = hohmann_with_plane_change(r1, r2, di, body.mu)
    rb = rb or 3.0 * max(r1, r2)
    b = bielliptic(r1, r2, rb, body.mu)
    return dict(r1=r1, r2=r2, di_deg=np.degrees(di), hohmann=(abs(h1), abs(h2), abs(h1) + abs(h2), tof),
                hohmann_plane=hp, bielliptic=(*b[:3], sum(b[:3]), b[3], rb),
                plane_only=(plane_change(np.sqrt(body.mu / r1), di), plane_change(np.sqrt(body.mu / r2), di)),
                edelbaum=edelbaum(r1, r2, di, body.mu),
                d_inc_deg=np.degrees(e2.i - e1.i), d_raan_deg=(np.degrees(e2.raan - e1.raan) + 180) % 360 - 180,
                drift_wait_days=node_drift_wait(e1, e2, body) if body.J2 else float("inf"))


# ============================================================ Lambert between two states
def lambert_between(x1, et1, x2, et2, mu, maxrev=1):
    """Transfers from state x1 at et1 to the position of x2 at et2 (Izzo's
    Lambert solver, prograde and retrograde, up to `maxrev` revolutions).
    Returns a list of dicts sorted by total Δv: departure and arrival Δv
    (km/s) to leave x1 and to match x2's velocity, transfer velocities."""
    from . import _kernels as K
    tof = float(et2 - et1)
    if tof <= 0:
        raise ValueError("the second state must be later than the first")
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    out = []
    for cw in (0, 1):
        v1, v2, nsol, ierr = K.md_lambert(x1[:3], x2[:3], tof, mu, cw, maxrev)
        for k in range(int(nsol)):
            a, b = np.asarray(v1)[:, k], np.asarray(v2)[:, k]
            d1, d2 = float(np.linalg.norm(a - x1[3:])), float(np.linalg.norm(x2[3:] - b))
            out.append(dict(direction="retrograde" if cw else "prograde", revs=(k + 1) // 2,
                            branch=("single" if k == 0 else ("left" if k % 2 else "right")),
                            dv1=d1, dv2=d2, total=d1 + d2, v1=a, v2=b, tof=tof))
    out.sort(key=lambda r: r["total"])
    return out


# ============================================================ launch from a site
LAUNCH_SITES = {   # approximate geodetic latitude, longitude east (deg)
    "Cape Canaveral (SLC-40)": (28.562, -80.577),
    "Kourou (ELA-4)": (5.236, -52.769),
    "Baikonur (LC-1)": (45.965, 63.305),
    "Vandenberg (SLC-4E)": (34.632, -120.611),
    "Tanegashima (Yoshinobu)": (30.400, 130.975),
    "Jiuquan": (40.958, 100.291),
    "Wenchang": (19.614, 110.951),
    "Sriharikota (SDSC)": (13.733, 80.235),
    "Mahia (Rocket Lab LC-1)": (-39.262, 177.865),
}


def launch_azimuth(lat_deg, inc_deg):
    """Inertial launch azimuths (deg from north) into inclination i from
    latitude φ: sin Az = cos i / cos φ; (ascending-node pass, descending-node
    pass); nan if |φ| > i (no direct ascent)."""
    c = np.cos(np.radians(inc_deg)) / np.cos(np.radians(lat_deg))
    if abs(c) > 1:
        return float("nan"), float("nan")
    az = np.degrees(np.arcsin(c))
    return float(az % 360.0), float((180.0 - az) % 360.0)


def rotation_assisted_azimuth(lat_deg, inc_deg, v_orbit, omega=7.292115e-5, R=6378.1366):
    """Azimuth relative to the rotating Earth (deg) and the speed to add
    (km/s) for a circular-orbit speed v_orbit, ascending pass."""
    az, _ = launch_azimuth(lat_deg, inc_deg)
    if np.isnan(az):
        return float("nan"), float("nan")
    a = np.radians(az)
    v_rot = omega * R * np.cos(np.radians(lat_deg))
    vx, vy = v_orbit * np.sin(a) - v_rot, v_orbit * np.cos(a)      # east, north components
    return float(np.degrees(np.arctan2(vx, vy)) % 360.0), float(np.hypot(vx, vy))


def launch_windows(el: Elements, body: Body, et0, lat_deg, lon_deg, days=1.0, step=60.0):
    """Times (s from et0) when the site lies in the orbit plane (node moving
    with secular J2): list of dicts t, kind ('ascending' when the orbit passes
    the site going north), azimuth (deg)."""
    t = np.arange(0.0, days * C.DAY + step, step)

    def g(tt):
        tt = np.atleast_1d(tt)
        _, _, i, O, _, _ = mean_elements_at(el, body, tt)
        h = np.stack([np.sin(O) * np.sin(i), -np.cos(O) * np.sin(i), np.cos(i)], -1)
        rs, _ = station_vectors(lat_deg, lon_deg, 0.0, body, et0 + tt)
        return np.einsum("ij,ij->i", h, rs / np.linalg.norm(rs, axis=1)[:, None])

    f = g(t)
    k = np.nonzero(np.sign(f[1:]) != np.sign(f[:-1]))[0]
    out = []
    for j in k:
        lo, hi = t[j], t[j + 1]
        flo = g(lo)[0]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            fm = g(mid)[0]
            if np.sign(fm) == np.sign(flo):
                lo, flo = mid, fm
            else:
                hi = mid
        tc = 0.5 * (lo + hi)
        _, _, i, O, _, _ = mean_elements_at(el, body, np.array([tc]))
        node = np.array([np.cos(O[0]), np.sin(O[0]), 0.0])
        rs, _ = station_vectors(lat_deg, lon_deg, 0.0, body, np.array([et0 + tc]))
        asc = float(np.dot(rs[0], node)) > 0                         # on the ascending half of the orbit
        az_a, az_d = launch_azimuth(lat_deg, np.degrees(i[0]))
        out.append(dict(t=float(tc), kind="ascending" if asc else "descending", azimuth=az_a if asc else az_d))
    return out


# ============================================================ drag lifetime (Earth)
# Exponential atmosphere, Vallado Table 8-4 (static, no solar or geomagnetic
# activity): base altitude [km], density at the base [kg/m^3], scale height [km].
_ATM = np.array([
    (0, 1.225, 7.249), (25, 3.899e-2, 6.349), (30, 1.774e-2, 6.682), (40, 3.972e-3, 7.554), (50, 1.057e-3, 8.382),
    (60, 3.206e-4, 7.714), (70, 8.770e-5, 6.549), (80, 1.905e-5, 5.799), (90, 3.396e-6, 5.382), (100, 5.297e-7, 5.877),
    (110, 9.661e-8, 7.263), (120, 2.438e-8, 9.473), (130, 8.484e-9, 12.636), (140, 3.845e-9, 16.149),
    (150, 2.070e-9, 22.523), (180, 5.464e-10, 29.740), (200, 2.789e-10, 37.105), (250, 7.248e-11, 45.546),
    (300, 2.418e-11, 53.628), (350, 9.518e-12, 53.298), (400, 3.725e-12, 58.515), (450, 1.585e-12, 60.828),
    (500, 6.967e-13, 63.822), (600, 1.454e-13, 71.835), (700, 3.614e-14, 88.667), (800, 1.170e-14, 124.64),
    (900, 5.245e-15, 181.05), (1000, 3.019e-15, 268.00)])


def density(h_km):
    """Atmospheric density [kg/m^3] at altitude h (exponential model)."""
    h = np.asarray(h_km, float)
    k = np.clip(np.searchsorted(_ATM[:, 0], h, side="right") - 1, 0, len(_ATM) - 1)
    h0, r0, H = _ATM[k, 0], _ATM[k, 1], _ATM[k, 2]
    return r0 * np.exp(-(h - h0) / H)


def decay(h0_km, cd, area_to_mass, body: Body | None = None, h_end=120.0, max_years=200.0):
    """Orbit-averaged decay of a near-circular orbit under drag:
    da/dt = -B ρ(a) sqrt(μ a), B = Cd A/m. Integrated in altitude with the
    time per km dt = -1/(da/dt), on a fine log grid (exact for this ODE: it
    is a quadrature). Returns dict t_days (array), h_km (array), lifetime_days
    (to h_end, inf beyond max_years)."""
    body = body or Body.get("EARTH")
    B = cd * area_to_mass * 1e-6                     # m^2/kg -> km^2/kg
    hs = np.linspace(h0_km, h_end, max(400, int((h0_km - h_end) * 4)))
    a = body.R + hs
    rate = B * density(hs) * 1e9 * np.sqrt(body.mu * a)    # km/s (ρ in kg/km^3)
    dt = np.r_[0.0, 0.5 * (1 / rate[1:] + 1 / rate[:-1]) * np.abs(np.diff(hs))]
    t = np.cumsum(dt) / C.DAY
    life = float(t[-1])
    if life > max_years * 365.25:
        keep = t <= max_years * 365.25
        return dict(t_days=t[keep], h_km=hs[keep], lifetime_days=float("inf"), B=B)
    return dict(t_days=t, h_km=hs, lifetime_days=life, B=B)


# ============================================================ TLE (mean elements, not SGP4)
def tle_checksum_ok(line):
    """Modulo-10 checksum of a TLE line (digits add their value, '-' adds 1)."""
    s = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68])
    return len(line) >= 69 and s % 10 == int(line[68])


def parse_tle(text):
    """Two-line element set -> dict(name, norad, et (TDB s), Elements in TEME≈J2000 equator, n_rev_day, bstar).
    The TLE's Kozai mean motion is converted to the Brouwer mean semi-major axis
    as SGP4's initialisation does (WGS-72 constants); the mean elements are then
    used as osculating ones. This is not SGP4: the state differs from SGP4's by
    a few km to tens of km (short-period terms, drag, TEME vs J2000)."""
    from . import spice
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    name = ""
    if len(lines) == 3:
        name = lines[0].lstrip("0 ").strip()
        lines = lines[1:]
    if len(lines) != 2 or not lines[0].startswith("1 ") or not lines[1].startswith("2 "):
        raise ValueError("paste two TLE lines (optionally a name line above them)")
    l1, l2 = lines
    for k, ln in enumerate((l1, l2), start=1):
        if not tle_checksum_ok(ln):
            raise ValueError(f"line {k}: checksum does not match")
    yy, doy = int(l1[18:20]), float(l1[20:32])
    year = 2000 + yy if yy < 57 else 1900 + yy
    et = float(spice.utc2et(f"{year}-001T00:00:00")) + (doy - 1.0) * C.DAY
    bstar_txt = l1[53:61].strip()
    bstar = float(f"{bstar_txt[0] if bstar_txt[0] in '+-' else ''}0.{bstar_txt.lstrip('+-')[:5]}e{bstar_txt[-2:]}") \
        if bstar_txt else 0.0
    i = np.radians(float(l2[8:16]))
    raan = np.radians(float(l2[17:25]))
    e = float("0." + l2[26:33].strip())
    argp = np.radians(float(l2[34:42]))
    M = np.radians(float(l2[43:51]))
    n_rev = float(l2[52:63])
    # WGS-72 (SGP4) constants
    mu72, R72, J2_72 = 398600.8, 6378.135, 0.001082616
    ke = 60.0 / np.sqrt(R72**3 / mu72)                 # earth radii^1.5 per minute
    k2 = 0.5 * J2_72
    n0 = n_rev * TWO_PI / 1440.0                       # rad/min (Kozai)
    ci2 = np.cos(i) ** 2
    beta3 = (1 - e * e) ** 1.5
    a1 = (ke / n0) ** (2.0 / 3.0)
    d1 = 1.5 * k2 * (3 * ci2 - 1) / (a1 * a1 * beta3)
    a0 = a1 * (1 - d1 / 3 - d1 * d1 - 134.0 / 81.0 * d1**3)
    d0 = 1.5 * k2 * (3 * ci2 - 1) / (a0 * a0 * beta3)
    a = a0 / (1 - d0) * R72                            # Brouwer mean semi-major axis [km]
    return dict(name=name, norad=l1[2:7].strip(), et=et, n_rev_day=n_rev, bstar=bstar,
                elements=Elements(float(a), e, float(i), float(raan), float(argp), float(mean_to_true(M, e))))



def visibility_circle(lat_deg, lon_deg, alt_km, min_el_deg, R, n=181):
    """Sub-satellite points from which a spacecraft at altitude alt_km is seen
    above min_el from the station: a small circle of Earth central angle
    λ = acos(R cos ε / (R + h)) − ε (spherical Earth). Returns lon, lat [deg]
    (longitudes wrapped to ±180) and λ [deg]."""
    eps = np.radians(min_el_deg)
    lam = np.arccos(np.clip(R * np.cos(eps) / (R + alt_km), -1, 1)) - eps
    la0, lo0 = np.radians(lat_deg), np.radians(lon_deg)
    az = np.linspace(0, TWO_PI, n)
    la = np.arcsin(np.sin(la0) * np.cos(lam) + np.cos(la0) * np.sin(lam) * np.cos(az))
    lo = lo0 + np.arctan2(np.sin(az) * np.sin(lam) * np.cos(la0), np.cos(lam) - np.sin(la0) * np.sin(la))
    return (np.degrees(lo) + 180) % 360 - 180, np.degrees(la), float(np.degrees(lam))


def lambert_scan(xa, eta, xb, etb, mu, delays, tofs, maxrev=1):
    """Porkchop between two two-body states: leave orbit A after `delays` [s]
    from eta, arrive on orbit B after `tofs` [s]; both orbits propagated by
    Kepler (universal variables). Total Δv (km/s) = |v1 − v_A| + |v_B − v2|,
    best Lambert branch per cell (Izzo, up to `maxrev` revolutions).
    Returns dict(delays, tofs, dv (n_delay, n_tof), best=(i, j, dv1, dv2, v1, et_dep, et_arr))."""
    from . import _kernels as K
    from .propagate import kepler
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    delays, tofs = np.asarray(delays, float), np.asarray(tofs, float)
    D, T = np.meshgrid(delays, tofs, indexing="ij")
    tdep = eta + D.ravel()
    tarr = tdep + T.ravel()
    ra, va = kepler(xa[:3], xa[3:], tdep - eta, mu)
    rb, vb = kepler(xb[:3], xb[3:], tarr - etb, mu)
    F = np.asfortranarray
    w1, w2, isol, cost = K.md_lambert_batch(F(ra.T), F(va.T), F(rb.T), F(vb.T), T.ravel().copy(), float(mu),
                                            int(maxrev), 1.0, 1.0)
    cost = np.where(np.asarray(isol) >= 0, np.asarray(cost), np.nan).reshape(D.shape)
    k = int(np.nanargmin(cost))
    i, j = np.unravel_index(k, cost.shape)
    v1 = np.asarray(w1)[:, k]
    v2 = np.asarray(w2)[:, k]
    dv1 = float(np.linalg.norm(v1 - va[k]))
    dv2 = float(np.linalg.norm(vb[k] - v2))
    return dict(delays=delays, tofs=tofs, dv=cost,
                best=dict(i=int(i), j=int(j), dv1=dv1, dv2=dv2, total=dv1 + dv2, v1=v1, r1=ra[k],
                          et_dep=float(tdep[k]), et_arr=float(tarr[k])))


def sun_elevation(lat_deg, lon_deg, body: Body, ets):
    """Elevation of the Sun's centre (deg) at a station (geometric, no refraction)."""
    from . import spice
    ets = np.atleast_1d(np.asarray(ets, float))
    rs, n = station_vectors(lat_deg, lon_deg, 0.0, body, ets)
    sun = np.atleast_2d(spice.position("SUN", ets, body.name, "J2000"))
    d = sun - rs
    return np.degrees(np.arcsin(np.einsum("ij,ij->i", d, n) / np.linalg.norm(d, axis=1)))


def optical_minutes(el: Elements, body: Body, et0, station, aos, los, sun_max_deg=-12.0, step=10.0):
    """Minutes of a pass during which the spacecraft is fully sunlit (outside
    the central body's penumbra) and the station's Sun is below sun_max_deg."""
    t = np.arange(aos, los + step, step)
    if len(t) < 2:
        return 0.0
    lit = shadow_along(el, body, et0, t, (body.name,))[body.name] <= 0.0
    dark = sun_elevation(station[0], station[1], body, et0 + t) < sun_max_deg
    ok = lit & dark
    return float(np.sum(ok[:-1]) * step / 60.0)


# ============================================================ relative motion
def relative_ric(xc, xd):
    """Deputy relative to chief in the chief's rotating radial/in-track/
    cross-track frame: position (km) and velocity (km/s) seen in that frame."""
    xc, xd = np.atleast_2d(xc), np.atleast_2d(xd)
    out = np.zeros((len(xc), 6))
    for k in range(len(xc)):
        r, v = xc[k, :3], xc[k, 3:]
        Q = ric_frame(xc[k])
        h = np.cross(r, v)
        w = h / (r @ r)                                    # angular velocity of the frame (instantaneous)
        dr, dv = xd[k, :3] - r, xd[k, 3:] - v
        out[k, :3] = Q @ dr
        out[k, 3:] = Q @ (dv - np.cross(w, dr))
    return out


def cw_propagate(x0, n, t):
    """Clohessy–Wiltshire (Hill) solution about a circular chief orbit of mean
    motion n; x0 = (x radial, y in-track, z cross-track, and their rates).
    Curtis, 3rd ed., eqs. (7.51a), (7.51b), with x radial. Returns (len(t), 6)."""
    x, y, z, xd, yd, zd = np.asarray(x0, float)
    t = np.atleast_1d(np.asarray(t, float))
    s, c = np.sin(n * t), np.cos(n * t)
    X = (4 - 3 * c) * x + s / n * xd + 2 / n * (1 - c) * yd
    Y = 6 * (s - n * t) * x + y - 2 / n * (1 - c) * xd + (4 * s - 3 * n * t) / n * yd
    Z = c * z + s / n * zd
    Xd = 3 * n * s * x + c * xd + 2 * s * yd
    Yd = 6 * n * (c - 1) * x - 2 * s * xd + (4 * c - 3) * yd
    Zd = -n * s * z + c * zd
    return np.stack([X, Y, Z, Xd, Yd, Zd], -1)


def relative_motion(xc, etc, xd, etd, mu, hours, n_out=600):
    """Two-body propagation of chief and deputy from the later of their epochs
    and the relative motion in the chief's RIC frame, with the CW prediction
    from the initial relative state. Returns dict(t [s], ric (n,6), cw (n,6),
    range [km], min_range, t_min)."""
    from .propagate import kepler
    xc, xd = np.asarray(xc, float), np.asarray(xd, float)
    et0 = max(etc, etd)
    rc, vc = kepler(xc[:3], xc[3:], et0 - etc, mu)
    rd, vd = kepler(xd[:3], xd[3:], et0 - etd, mu)
    xc0, xd0 = np.r_[rc[0], vc[0]], np.r_[rd[0], vd[0]]
    t = np.linspace(0.0, hours * 3600.0, n_out)
    rc, vc = kepler(xc0[:3], xc0[3:], t, mu)
    rd, vd = kepler(xd0[:3], xd0[3:], t, mu)
    ric = relative_ric(np.hstack([rc, vc]), np.hstack([rd, vd]))
    a = 1 / (2 / np.linalg.norm(xc0[:3]) - xc0[3:] @ xc0[3:] / mu)
    n = np.sqrt(mu / abs(a) ** 3)
    cw = cw_propagate(ric[0], n, t)
    rng = np.linalg.norm(ric[:, :3], axis=1)
    k = int(np.argmin(rng))
    return dict(t=t, ric=ric, cw=cw, range=rng, min_range=float(rng[k]), t_min=float(t[k]), et0=float(et0), n=n)


# ============================================================ GEO north-south station keeping
def geo_inclination_drift(et0, days=365.25, n_out=800):
    """Yearly growth of a GEO inclination vector from i = 0 under the Sun, the
    Moon and Earth J2 (ephemeris model). Returns dict(di_deg_per_year,
    dv_ms_per_year (north–south, v_GEO · Δi), ivec (n, 2) [deg], t [days])."""
    E = Body.get("EARTH", et0)
    g = Elements(42164.17, 0.0, 1e-7, 0.0, 0.0, 0.0)
    t, X = propagate_numerical(g, E, et0, days, n_out=n_out)
    h = np.cross(X[:, :3], X[:, 3:])
    hn = h / np.linalg.norm(h, axis=1)[:, None]
    ivec = np.degrees(np.c_[hn[:, 0], -hn[:, 1]])          # ≈ i (sin Ω, cos Ω), small angles
    di = float(np.linalg.norm(ivec[-1] - ivec[0]) * 365.25 / days)
    v = np.sqrt(E.mu / 42164.17)
    return dict(di_deg_per_year=di, dv_ms_per_year=1000 * v * np.radians(di), ivec=ivec, t=t / C.DAY,
                moon_node=float(moon_mean_node(et0)))


def geo_ns_budget(years):
    """North–south budget for each calendar year (from 1 January)."""
    from . import spice
    out = []
    for y in years:
        r = geo_inclination_drift(float(spice.utc2et(f"{int(y)}-01-01T00:00:00")))
        out.append(dict(year=int(y), di=r["di_deg_per_year"], dv=r["dv_ms_per_year"], node=r["moon_node"]))
    return out


# ============================================================ solar conjunctions (Sun-Earth-Probe angle)
def sep_angle(target, ets):
    """Sun–Earth–Probe angle (deg) of a body or NAIF id seen from the Earth."""
    from . import spice
    ets = np.atleast_1d(np.asarray(ets, float))
    s = np.atleast_2d(spice.position("SUN", ets, "EARTH", "J2000"))
    p = np.atleast_2d(spice.position(target, ets, "EARTH", "J2000"))
    c = np.einsum("ij,ij->i", s, p) / (np.linalg.norm(s, axis=1) * np.linalg.norm(p, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def solar_conjunctions(target, et0, et1, sep_max_deg=3.0, step_days=0.25):
    """Intervals with SEP < sep_max (communications degrade near the Sun),
    each with its minimum SEP and date, and the oppositions (SEP maxima above
    170°; superior planets only). Returns dict(t (et), sep, windows, oppositions)."""
    t = np.arange(et0, et1 + step_days * C.DAY, step_days * C.DAY)
    s = sep_angle(target, t)
    low = s < sep_max_deg
    win = []
    k = 0
    while k < len(t):
        if low[k]:
            j = k
            while j + 1 < len(t) and low[j + 1]:
                j += 1
            m = k + int(np.argmin(s[k:j + 1]))
            win.append(dict(start=float(t[k]), end=float(t[j]), min_sep=float(s[m]), t_min=float(t[m])))
            k = j + 1
        else:
            k += 1
    opp = []
    for i in range(1, len(t) - 1):
        if s[i] > 170 and s[i] >= s[i - 1] and s[i] >= s[i + 1]:
            opp.append(dict(t=float(t[i]), sep=float(s[i])))
    return dict(t=t, sep=s, windows=win, oppositions=opp)


# J22 of the Earth (EGM96, unnormalised: sqrt(C22² + S22²)) and its longitude
J22_EARTH, LAMBDA22_DEG = 1.8155e-6, -14.929


def geo_east_west(lon_deg, a=42164.17):
    """Longitude acceleration from the Earth's triaxiality (J22) at a GEO
    longitude: λ̈ = 18 ω² J22 (R/a)² sin 2(λ − λ22) (stable points at
    λ22 ± 90°, i.e. 75.1°E and 104.9°W), and the east–west Δv per year that
    cancels it: Δv = a |λ̈| / 3 per unit time (from dλ̇/dt = −3 f_t / a).
    Returns dict(accel_deg_day2, dv_ms_per_year)."""
    E = Body.get("EARTH")
    w = E.omega
    k = 18 * w * w * J22_EARTH * (E.R / a) ** 2                          # rad/s^2
    acc = k * np.sin(2 * np.radians(np.asarray(lon_deg, float) - LAMBDA22_DEG))
    dv = 1000 * a * np.abs(acc) / 3 * 365.25 * C.DAY
    return dict(accel_deg_day2=np.degrees(acc) * C.DAY**2, dv_ms_per_year=dv)


def edelbaum(r1, r2, di, mu):
    """Edelbaum's low-thrust transfer between circular orbits with a plane
    change di (rad), constant acceleration with optimal yaw:
    Δv = sqrt(v1² + v2² − 2 v1 v2 cos(π/2 · di)); T. N. Edelbaum, ARS Journal 31 (1961) 1079. From di = 2 rad (114.6°)
    on it is cheapest to go through infinity, and Δv stays at v1 + v2."""
    v1, v2 = np.sqrt(mu / r1), np.sqrt(mu / r2)
    return float(np.sqrt(v1 * v1 + v2 * v2 - 2 * v1 * v2 * np.cos(min(0.5 * np.pi * di, np.pi))))


def earth_moon_transfer(r_park, rp_moon, ra_moon=None, d_moon=384400.0):
    """Patched-conic Hohmann transfer from a circular Earth parking orbit
    (radius r_park) to the Moon's mean distance, then insertion at periapsis
    rp_moon into a lunar orbit with apoapsis ra_moon (default circular).
    Returns dict(tli, v_inf, loi, total [km/s], tof [s])."""
    mu_e, mu_m = C.GM["EARTH"], C.GM["MOON"]
    at = 0.5 * (r_park + d_moon)
    tli = np.sqrt(mu_e * (2 / r_park - 1 / at)) - np.sqrt(mu_e / r_park)
    v_apo = np.sqrt(mu_e * (2 / d_moon - 1 / at))
    v_moon = np.sqrt((mu_e + mu_m) / d_moon)
    v_inf = abs(v_moon - v_apo)
    ra = rp_moon if ra_moon is None else ra_moon
    a_l = 0.5 * (rp_moon + ra)
    loi = np.sqrt(v_inf**2 + 2 * mu_m / rp_moon) - np.sqrt(mu_m * (2 / rp_moon - 1 / a_l))
    return dict(tli=float(tli), v_inf=float(v_inf), loi=float(loi), total=float(tli + loi),
                tof=float(np.pi * np.sqrt(at**3 / mu_e)))


def sweep2(el: Elements, body: Body, et0, span_days, var1, values1, var2, values2, output, progress=None):
    """Two-input sweep of one output: grid (len(values1), len(values2))."""
    Z = np.full((len(values1), len(values2)), np.nan)
    for i, v1 in enumerate(values1):
        e1 = el if var1 == "epoch" else _with(el, body, var1, v1)
        t1 = et0 + (v1 * C.DAY if var1 == "epoch" else 0.0)
        Z[i] = sweep(e1, body, t1, span_days, var2, values2, [output])[output]
        if progress:
            progress(f"sweep {i + 1}/{len(values1)}")
    return Z


def launch_asymptote(vinf_ecl):
    """Declination and right ascension (deg) of an outgoing asymptote given in
    ecliptic J2000 (km/s), in EME2000 (the DLA/RLA convention of launch
    providers), and C3 (km²/s²)."""
    v = ecliptic_frame() @ np.asarray(vinf_ecl, float)
    s = np.linalg.norm(v)
    return dict(dla=float(np.degrees(np.arcsin(v[2] / s))), rla=float(np.degrees(np.arctan2(v[1], v[0])) % 360),
                c3=float(s * s))


def moon_at(et):
    """The Moon seen from the Earth's centre at et: distance (km), phase angle
    (deg, Sun–Moon–Earth), illuminated fraction, elongation from the Sun (deg),
    declination (deg, EME2000) and whether it is waxing."""
    from . import spice
    m = np.asarray(spice.position("MOON", et, "EARTH", "J2000"))
    s = np.asarray(spice.position("SUN", et, "EARTH", "J2000"))
    elong = np.degrees(np.arccos(np.clip(m @ s / np.linalg.norm(m) / np.linalg.norm(s), -1, 1)))
    ms = s - m
    phase = np.degrees(np.arccos(np.clip((-m) @ ms / np.linalg.norm(m) / np.linalg.norm(ms), -1, 1)))
    mec = ecliptic_frame().T @ m
    sec = ecliptic_frame().T @ s
    waxing = ((np.degrees(np.arctan2(mec[1], mec[0]) - np.arctan2(sec[1], sec[0])) % 360) < 180)
    return dict(distance=float(np.linalg.norm(m)), phase_angle=float(phase),
                illuminated=float((1 + np.cos(np.radians(phase))) / 2), elongation=float(elong),
                declination=float(np.degrees(np.arcsin(m[2] / np.linalg.norm(m)))), waxing=bool(waxing))


def arrival(vinf, el: Elements, body: Body):
    """Arrival on a hyperbola with excess speed vinf (km/s) and periapsis at
    the orbit's periapsis radius: insertion Δv into the orbit there, the
    flyby turn angle if no burn is made, and the B-plane impact parameter.
    Returns dict(dv_capture, v_peri_hyp, turn_deg, b_km)."""
    rp, mu = el.rp, body.mu
    vph = np.sqrt(vinf * vinf + 2 * mu / rp)
    vpo = np.sqrt(mu * (1 + el.e) / rp)
    turn = 2 * np.degrees(np.arcsin(1 / (1 + rp * vinf * vinf / mu)))
    b = rp * np.sqrt(1 + 2 * mu / (rp * vinf * vinf))
    return dict(dv_capture=float(vph - vpo), v_peri_hyp=float(vph), turn_deg=float(turn), b_km=float(b))


def body_elevation(target, lat_deg, lon_deg, body: Body, ets):
    """Elevation (deg) of a target body's centre seen from a surface site of
    `body` (sphere of the mean equatorial radius, IAU body-fixed frame)."""
    from . import spice
    ets = np.atleast_1d(np.asarray(ets, float))
    rs, n = station_vectors(lat_deg, lon_deg, 0.0, body, ets)
    p = np.atleast_2d(spice.position(target, ets, body.name, "J2000"))
    d = p - rs
    return np.degrees(np.arcsin(np.einsum("ij,ij->i", d, n) / np.linalg.norm(d, axis=1)))


def lunar_site(lat_deg, lon_deg, et0, days, step_hours=1.0):
    """Sun and Earth seen from a lunar surface site (no terrain): elevations,
    share of time with the Sun's centre above the horizon, the longest
    continuous night, and the share of time with the Earth above it."""
    M = Body.get("MOON", et0)
    t = np.arange(0.0, days * C.DAY + 1.0, step_hours * 3600.0)
    sun = body_elevation("SUN", lat_deg, lon_deg, M, et0 + t)
    earth = body_elevation("EARTH", lat_deg, lon_deg, M, et0 + t)
    dark = sun <= 0
    longest, run = 0.0, 0
    for d in dark:
        run = run + 1 if d else 0
        longest = max(longest, run)
    return dict(t=t / C.DAY, sun=sun, earth=earth, lit=float(np.mean(~dark)), earth_up=float(np.mean(earth > 0)),
                longest_night_days=float(longest * step_hours / 24.0))


def synchronous_radius(body: Body):
    """Radius (km) of the circular equatorial orbit whose period equals the
    body's rotation period (GEO for the Earth, areostationary for Mars)."""
    return float((body.mu / body.omega**2) ** (1 / 3))


def geo_graveyard(cr=1.5, area_to_mass=0.02, r_geo=42164.17):
    """IADC re-orbit altitude above GEO, ΔH = 235 km + 1000 · Cr · A/m [m²/kg],
    and the Δv of a two-burn Hohmann raise from GEO to a circular orbit there."""
    dh = 235.0 + 1000.0 * cr * area_to_mass
    d1, d2, _ = hohmann(r_geo, r_geo + dh, C.GM["EARTH"])
    return dict(delta_h_km=float(dh), dv_ms=float(1000 * (abs(d1) + abs(d2))))
