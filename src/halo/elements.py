"""Orbital element representations, conversions, Jacobians, and Brouwer-Lyddane
first-order J2 mean <-> osculating transformations.

Supported element sets (km, s, rad):
  * ``cartesian``: ``[x, y, z, vx, vy, vz]``
  * ``keplerian``: ``[a, e, i, raan, argp, nu]`` (elliptic ``a > 0`` & hyperbolic ``a < 0``)
  * ``mee``: modified equinoctial ``[p, f, g, h, k, L]`` (Walker 1985; posigrade default)
  * ``spherical``: ``[r, ra, dec, v, fpa, az]`` (right ascension, declination, flight-path angle, azimuth)
  * ``cylindrical``: ``[rho, phi, z, vrho, vphi, vz]``
  * ``delaunay``: ``[l, g, h, L, G, H]`` (elliptic only)
  * ``roe``: D'Amico quasi-nonsingular relative orbital elements ``[da, dlambda, dex, dey, dix, diy]``
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------- Keplerian
def coe_to_rv(coe, mu: float) -> np.ndarray:
    a, e, inc, raan, argp, nu = [float(v) for v in coe]
    p = a * (1.0 - e * e)
    cnu, snu = np.cos(nu), np.sin(nu)
    r = p / (1.0 + e * cnu)
    rp = np.array([r * cnu, r * snu, 0.0])
    vp = np.sqrt(mu / p) * np.array([-snu, e + cnu, 0.0])
    cO, sO = np.cos(raan), np.sin(raan)
    cw, sw = np.cos(argp), np.sin(argp)
    ci, si = np.cos(inc), np.sin(inc)
    Q = np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci],
    ])
    return np.r_[Q @ rp, Q @ vp]


def rv_to_coe(rv, mu: float) -> np.ndarray:
    rv = np.asarray(rv, float)
    r, v = rv[:3], rv[3:6]
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    rn = np.linalg.norm(r)
    vn = np.linalg.norm(v)
    nvec = np.cross([0.0, 0.0, 1.0], h)
    nn = np.linalg.norm(nvec)
    ev = ((vn * vn - mu / rn) * r - np.dot(r, v) * v) / mu
    e = float(np.linalg.norm(ev))
    alpha = 2.0 / rn - vn * vn / mu
    a = 1.0 / alpha if abs(alpha) > 1e-15 else np.inf
    inc = float(np.arccos(np.clip(h[2] / hn, -1.0, 1.0)))
    eps = 1e-11
    if nn > eps * hn:
        raan = float(np.arctan2(nvec[1], nvec[0])) % TWO_PI
        xnode = nvec / nn
    else:
        raan = 0.0
        xnode = np.array([1.0, 0.0, 0.0])
    hh = h / hn
    if e > eps:
        argp = float(np.arctan2(np.dot(np.cross(xnode, ev), hh), np.dot(xnode, ev))) % TWO_PI
        nu = float(np.arctan2(np.dot(np.cross(ev, r), hh), np.dot(ev, r)))
        if e < 1.0:
            nu %= TWO_PI
    else:
        argp = 0.0
        nu = float(np.arctan2(np.dot(np.cross(xnode, r), hh), np.dot(xnode, r))) % TWO_PI
    return np.array([a, e, inc, raan, argp, nu])


def pqw_to_eci_dcm(raan: float, inc: float, argp: float) -> np.ndarray:
    cO, sO = np.cos(raan), np.sin(raan)
    cw, sw = np.cos(argp), np.sin(argp)
    ci, si = np.cos(inc), np.sin(inc)
    return np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci],
    ])


# --------------------------------------------------- Modified Equinoctial
def rv_to_mee(rv, mu: float, *, retrograde: bool = False) -> np.ndarray:
    """Cartesian -> Modified Equinoctial ``[p, f, g, h, k, L]`` (Walker 1985)."""
    rv = np.asarray(rv, float)
    r, v = rv[:3], rv[3:6]
    rn = np.linalg.norm(r)
    hv = np.cross(r, v)
    hn = np.linalg.norm(hv)
    p = hn * hn / mu
    w = hv / hn
    I = -1.0 if retrograde else 1.0
    denom = 1.0 + I * w[2]
    h = -w[1] / denom
    k = w[0] / denom
    s2 = 1.0 + h * h + k * k
    a2 = h * h - k * k
    fhat = np.array([1.0 - k * k + h * h, 2.0 * h * k, -2.0 * I * k]) / s2
    ghat = np.array([2.0 * I * h * k, (1.0 + k * k - h * h) * I, 2.0 * h]) / s2
    del a2
    ev = np.cross(v, hv) / mu - r / rn
    f = float(np.dot(ev, fhat))
    g = float(np.dot(ev, ghat))
    L = float(np.arctan2(np.dot(r, ghat), np.dot(r, fhat))) % TWO_PI
    return np.array([p, f, g, h, k, L])


def mee_to_rv(mee, mu: float, *, retrograde: bool = False) -> np.ndarray:
    """Modified Equinoctial ``[p, f, g, h, k, L]`` -> Cartesian."""
    p, f, g, h, k, L = [float(v) for v in mee]
    I = -1.0 if retrograde else 1.0
    a2 = h * h - k * k
    s2 = 1.0 + h * h + k * k
    cL, sL = np.cos(L), np.sin(L)
    w = 1.0 + f * cL + g * sL
    rm = p / w
    fhat = np.array([1.0 + a2, 2.0 * h * k, -2.0 * I * k]) / s2
    ghat = np.array([2.0 * I * h * k, (1.0 - a2) * I, 2.0 * h]) / s2
    r = rm * (cL * fhat + sL * ghat)
    v = np.sqrt(mu / p) * (-(sL + g) * fhat + (cL + f) * ghat)
    return np.r_[r, v]


# -------------------------------------------------------------- Spherical
def rv_to_spherical(rv) -> np.ndarray:
    """Cartesian -> ``[r, ra, dec, v, fpa, az]`` (rad; azimuth clockwise from north)."""
    rv = np.asarray(rv, float)
    r, v = rv[:3], rv[3:6]
    rn = np.linalg.norm(r)
    vn = np.linalg.norm(v)
    ra = np.arctan2(r[1], r[0]) % TWO_PI
    dec = np.arcsin(np.clip(r[2] / rn, -1.0, 1.0))
    fpa = np.arcsin(np.clip(np.dot(r, v) / (rn * vn), -1.0, 1.0))
    # Local SEZ/ENU frame
    u_r = r / rn
    u_e = np.array([-np.sin(ra), np.cos(ra), 0.0])
    u_n = np.cross(u_r, u_e)
    az = np.arctan2(np.dot(v, u_e), np.dot(v, u_n)) % TWO_PI
    return np.array([rn, ra, dec, vn, fpa, az])


def spherical_to_rv(sph) -> np.ndarray:
    rn, ra, dec, vn, fpa, az = [float(v) for v in sph]
    cd, sd = np.cos(dec), np.sin(dec)
    ca, sa = np.cos(ra), np.sin(ra)
    u_r = np.array([cd * ca, cd * sa, sd])
    u_e = np.array([-sa, ca, 0.0])
    u_n = np.cross(u_r, u_e)
    r = rn * u_r
    v = vn * (np.sin(fpa) * u_r + np.cos(fpa) * (np.cos(az) * u_n + np.sin(az) * u_e))
    return np.r_[r, v]


# ------------------------------------------------------------- Cylindrical
def rv_to_cylindrical(rv) -> np.ndarray:
    x, y, z, vx, vy, vz = [float(v) for v in rv]
    rho = np.hypot(x, y)
    phi = np.arctan2(y, x) % TWO_PI
    cp, sp = (x / rho, y / rho) if rho > 1e-15 else (1.0, 0.0)
    return np.array([rho, phi, z, vx * cp + vy * sp, -vx * sp + vy * cp, vz])


def cylindrical_to_rv(cyl) -> np.ndarray:
    rho, phi, z, vrho, vphi, vz = [float(v) for v in cyl]
    cp, sp = np.cos(phi), np.sin(phi)
    return np.array([rho * cp, rho * sp, z, vrho * cp - vphi * sp, vrho * sp + vphi * cp, vz])


# --------------------------------------------------------------- Delaunay
def rv_to_delaunay(rv, mu: float) -> np.ndarray:
    a, e, inc, raan, argp, nu = rv_to_coe(rv, mu)
    if a <= 0.0 or e >= 1.0:
        raise ValueError("Delaunay elements require an elliptic orbit")
    E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(nu / 2.0), np.sqrt(1.0 + e) * np.cos(nu / 2.0))
    M = (E - e * np.sin(E)) % TWO_PI
    L = np.sqrt(mu * a)
    G = L * np.sqrt(1.0 - e * e)
    H = G * np.cos(inc)
    return np.array([M, argp, raan, L, G, H])


def delaunay_to_rv(del_, mu: float) -> np.ndarray:
    M, g, h, L, G, H = [float(v) for v in del_]
    a = L * L / mu
    e = np.sqrt(max(0.0, 1.0 - (G / L) ** 2))
    inc = np.arccos(np.clip(H / G, -1.0, 1.0))
    from .orbit import mean_to_true
    nu = float(mean_to_true(M, e))
    return coe_to_rv([a, e, inc, h, g, nu], mu)


# ----------------------------------------------- D'Amico Quasi-Nonsingular ROE
def roe_from_states(x_chief, x_deputy, mu: float) -> np.ndarray:
    """D'Amico quasi-nonsingular ROE ``[da, dlambda, dex, dey, dix, diy]``
    (dimensionless; multiply by ``a_c`` for meters/km)."""
    ac, ec, ic, Oc, wc, nuc = rv_to_coe(x_chief, mu)
    ad, ed, id_, Od, wd, nud = rv_to_coe(x_deputy, mu)
    from .orbit import true_to_mean
    uc = (wc + float(true_to_mean(nuc, ec))) % TWO_PI
    ud = (wd + float(true_to_mean(nud, ed))) % TWO_PI
    dO = ((Od - Oc + np.pi) % TWO_PI) - np.pi
    du = ((ud - uc + np.pi) % TWO_PI) - np.pi
    da = (ad - ac) / ac
    dlam = du + dO * np.cos(ic)
    dex = ed * np.cos(wd) - ec * np.cos(wc)
    dey = ed * np.sin(wd) - ec * np.sin(wc)
    dix = id_ - ic
    diy = dO * np.sin(ic)
    return np.array([da, dlam, dex, dey, dix, diy])


def deputy_state_from_roe(x_chief, roe, mu: float) -> np.ndarray:
    ac, ec, ic, Oc, wc, nuc = rv_to_coe(x_chief, mu)
    da, dlam, dex, dey, dix, diy = [float(v) for v in roe]
    from .orbit import mean_to_true, true_to_mean
    uc = wc + float(true_to_mean(nuc, ec))
    ad = ac * (1.0 + da)
    id_ = ic + dix
    dO = diy / np.sin(ic) if abs(np.sin(ic)) > 1e-12 else 0.0
    Od = (Oc + dO) % TWO_PI
    exd = ec * np.cos(wc) + dex
    eyd = ec * np.sin(wc) + dey
    ed = float(np.hypot(exd, eyd))
    wd = float(np.arctan2(eyd, exd)) % TWO_PI if ed > 1e-12 else 0.0
    ud = uc + dlam - dO * np.cos(ic)
    Md = (ud - wd) % TWO_PI
    nud = float(mean_to_true(Md, ed))
    return coe_to_rv([ad, ed, id_, Od, wd, nud], mu)


# ------------------------------------------- Generic converter & Jacobian
def convert(state, src: str, dst: str, mu: float = 398600.435507) -> np.ndarray:
    s, d = src.lower(), dst.lower()
    x = np.asarray(state, float)
    if s == d:
        return x.copy()
    if s == "cartesian":
        rv = x
    elif s == "keplerian":
        rv = coe_to_rv(x, mu)
    elif s == "mee":
        rv = mee_to_rv(x, mu)
    elif s == "spherical":
        rv = spherical_to_rv(x)
    elif s == "cylindrical":
        rv = cylindrical_to_rv(x)
    elif s == "delaunay":
        rv = delaunay_to_rv(x, mu)
    else:
        raise ValueError(f"unknown source element set {src!r}")

    if d == "cartesian":
        return rv
    if d == "keplerian":
        return rv_to_coe(rv, mu)
    if d == "mee":
        return rv_to_mee(rv, mu)
    if d == "spherical":
        return rv_to_spherical(rv)
    if d == "cylindrical":
        return rv_to_cylindrical(rv)
    if d == "delaunay":
        return rv_to_delaunay(rv, mu)
    raise ValueError(f"unknown target element set {dst!r}")


def jacobian(state, src: str, dst: str, mu: float = 398600.435507, rel_step: float = 1e-7) -> np.ndarray:
    """6x6 Jacobian ``d(dst)/d(src)`` via central differences with angle unwrapping."""
    x = np.asarray(state, float)
    J = np.zeros((6, 6))
    for j in range(6):
        h = rel_step * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        diff = convert(xp, src, dst, mu) - convert(xm, src, dst, mu)
        if dst.lower() in ("keplerian", "mee", "spherical", "cylindrical", "delaunay"):
            ang_idx = {"keplerian": (2, 3, 4, 5), "mee": (5,), "spherical": (1, 2, 4, 5),
                       "cylindrical": (1,), "delaunay": (0, 1, 2)}[dst.lower()]
            for k in ang_idx:
                diff[k] = ((diff[k] + np.pi) % TWO_PI) - np.pi
        J[:, j] = diff / (2.0 * h)
    return J


# ------------------------------------ First-order J2 Brouwer-Lyddane (Schaub & Junkins, App. G of the 2002 edition,
#                                      with one term of Brouwer 1959, p. 395, that is absent from their Eq. G.306)
def _brouwer_map(a, e, inc, raan, argp, M, j2: float, r_eq: float, *, sign: float) -> np.ndarray:
    """First-order Brouwer-Lyddane mapping (sign = +1: mean->osc; -1: osc->mean)."""
    from .orbit import mean_to_true
    g2 = sign * 0.5 * j2 * (r_eq / a) ** 2
    eta = np.sqrt(max(1e-12, 1.0 - e * e))
    g2p = g2 / (eta**4)
    f = float(mean_to_true(M, e))
    ar = (1.0 + e * np.cos(f)) / (eta * eta)
    ci = np.cos(inc)
    si = np.sin(inc)
    c2 = ci * ci
    denom = 1.0 - 5.0 * c2
    if abs(denom) < 1e-6:
        denom = np.copysign(1e-6, denom if denom != 0 else 1.0)
    c2gf = np.cos(2.0 * argp + f)
    c2g2f = np.cos(2.0 * argp + 2.0 * f)
    c2g3f = np.cos(2.0 * argp + 3.0 * f)
    s2gf = np.sin(2.0 * argp + f)
    s2g2f = np.sin(2.0 * argp + 2.0 * f)
    s2g3f = np.sin(2.0 * argp + 3.0 * f)
    cf, sf = np.cos(f), np.sin(f)

    ap = a + a * g2 * ((3.0 * c2 - 1.0) * (ar**3 - 1.0 / eta**3) + 3.0 * (1.0 - c2) * ar**3 * c2g2f)
    de1 = g2p / 8.0 * e * eta**2 * (1.0 - 11.0 * c2 - 40.0 * c2**2 / denom) * np.cos(2.0 * argp)
    de = de1 + eta**2 / 2.0 * (
        g2 * ((3.0 * c2 - 1.0) / eta**6 * (e * eta + e / (1.0 + eta) + 3.0 * cf + 3.0 * e * cf**2 + e**2 * cf**3)
              + 3.0 * (1.0 - c2) / eta**6 * (e + 3.0 * cf + 3.0 * e * cf**2 + e**2 * cf**3) * c2g2f)
        - g2p * (1.0 - c2) * (3.0 * c2gf + c2g3f)
    )
    di = -e * de1 / (eta**2 * np.tan(inc)) if abs(np.tan(inc)) > 1e-8 else 0.0
    di += 0.5 * g2p * ci * si * (3.0 * c2g2f + 3.0 * e * c2gf + e * c2g3f)
    # The short-period terms of l and g on p. 395 of Brouwer (1959) contain this bracket with the factors -eta^3/(4e) and
    # +eta^2/(4e); their sum is eta^2 e/(4(1 + eta)) times the bracket and belongs to l + g + h.
    bracket = 2.0 * (3.0 * c2 - 1.0) * ((ar * eta)**2 + ar + 1.0) * sf \
        + 3.0 * (1.0 - c2) * ((-(ar * eta)**2 - ar + 1.0) * s2gf + ((ar * eta)**2 + ar + 1.0 / 3.0) * s2g3f)
    lmh = M + argp + raan + g2p / 8.0 * eta**3 * (1.0 - 11.0 * c2 - 40.0 * c2**2 / denom) * np.sin(2.0 * argp) \
        - g2p / 16.0 * (2.0 + e**2 - 11.0 * (2.0 + 3.0 * e**2) * c2
                        - 40.0 * (2.0 + 5.0 * e**2) * c2**2 / denom
                        - 400.0 * e**2 * c2**3 / denom**2) * np.sin(2.0 * argp) \
        + g2p / 4.0 * (-6.0 * (1.0 - 5.0 * c2) * (f - M + e * sf)
                       + (3.0 - 5.0 * c2) * (3.0 * s2g2f + 3.0 * e * s2gf + e * s2g3f)) \
        - g2p / 8.0 * e**2 * ci * (11.0 + 80.0 * c2 / denom + 200.0 * c2**2 / denom**2) * np.sin(2.0 * argp) \
        - g2p / 2.0 * ci * (6.0 * (f - M + e * sf) - 3.0 * s2g2f - 3.0 * e * s2gf - e * s2g3f) \
        + g2p / 4.0 * eta**2 * e / (1.0 + eta) * bracket

    edl = g2p / 8.0 * e * eta**3 * (1.0 - 11.0 * c2 - 40.0 * c2**2 / denom) * np.sin(2.0 * argp) \
        - g2p / 4.0 * eta**3 * bracket
    dh = -g2p / 8.0 * e**2 * ci * (11.0 + 80.0 * c2 / denom + 200.0 * c2**2 / denom**2) * np.sin(2.0 * argp) \
        - g2p / 2.0 * ci * (6.0 * (f - M + e * sf) - 3.0 * s2g2f - 3.0 * e * s2gf - e * s2g3f)
    d1 = (e + de) * np.sin(M) + edl * np.cos(M)
    d2 = (e + de) * np.cos(M) - edl * np.sin(M)
    Mp = float(np.arctan2(d1, d2)) % TWO_PI
    ep = float(np.hypot(d1, d2))
    d3 = (np.sin(inc / 2.0) + np.cos(inc / 2.0) * di / 2.0) * np.sin(raan) + np.sin(inc / 2.0) * dh * np.cos(raan)
    d4 = (np.sin(inc / 2.0) + np.cos(inc / 2.0) * di / 2.0) * np.cos(raan) - np.sin(inc / 2.0) * dh * np.sin(raan)
    ip = 2.0 * float(np.arcsin(np.clip(np.hypot(d3, d4), 0.0, 1.0)))
    Op = float(np.arctan2(d3, d4)) % TWO_PI
    wp = (lmh - Mp - Op) % TWO_PI
    return np.array([ap, ep, ip, Op, wp, Mp])


def brouwer_mean_to_osculating(coe_mean_M, j2: float = 1.08262668e-3, r_eq: float = 6378.1363) -> np.ndarray:
    """First-order J2 Brouwer-Lyddane mean ``[a, e, i, raan, argp, M]`` -> osculating."""
    return _brouwer_map(*coe_mean_M, j2, r_eq, sign=+1.0)


def osculating_to_brouwer_mean(coe_osc_M, j2: float = 1.08262668e-3, r_eq: float = 6378.1363) -> np.ndarray:
    """First-order J2 Brouwer-Lyddane osculating ``[a, e, i, raan, argp, M]`` -> mean."""
    return _brouwer_map(*coe_osc_M, j2, r_eq, sign=-1.0)
