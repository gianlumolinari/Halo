"""Low-energy departure options that feed the interplanetary search.

* lga_departure: a lunar gravity-assist departure node (patched conics,
  Earth-centred). Given the heliocentric v_inf vector an interplanetary leg
  needs at Earth, it searches the flyby epoch, the trans-lunar energy and the
  approach azimuth so that a LEO perigee burn plus an (optionally powered)
  lunar flyby delivers that v_inf, and compares with a direct departure.

* manifold_porkchop: departures along the unstable manifold of a Sun-Earth
  libration orbit as an extra launch dimension of the Lambert grid: for each
  departure epoch the manifold exit states (mapped to the heliocentric frame
  with the instantaneous Sun-EMB rotating basis) are Lambert-linked to the
  target and the cheapest departure impulse is kept.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import _kernels as K
from . import constants as C
from . import spice
from .propagate import range_event

MU_E = C.GM["EARTH"]
MU_M = C.GM["MOON"]


# ---------------------------------------------------------- hyperbolas
def hyperbola_through_point(r, vinf, mu=MU_E):
    """Velocity at position r on the hyperbola whose outgoing asymptotic velocity is `vinf` (vector), as a list with one
    element; an empty list when r is parallel to vinf, because the plane is not defined then.

    With the angle theta in (0, pi) from r to the asymptote and a = mu/V^2, the conic r (1 + e cos f) = a (e^2 - 1) at
    f = f_inf - theta, cos f_inf = -1/e, is a (e^2 - 1) - r sin(theta) sqrt(e^2 - 1) - r (1 - cos(theta)) = 0.
    The spacecraft moves from r to the asymptote through theta. The other hyperbola in the plane, which turns the long
    way round through 2 pi - theta, is not considered."""
    r = np.asarray(r, float)
    s = np.asarray(vinf, float)
    V = np.linalg.norm(s)
    rn = np.linalg.norm(r)
    rhat, sh = r / rn, s / V
    h_dir = np.cross(rhat, sh)
    sn, cs = np.linalg.norm(h_dir), float(rhat @ sh)
    if sn < 1e-12:
        return []
    a = mu / V**2                                                 # |a|
    q = 1.0 - cs if cs < 0 else sn * sn / (1.0 + cs)              # 1 - cos(theta) without loss of digits
    b = (rn * sn + np.sqrt((rn * sn) ** 2 + 4.0 * a * rn * q)) / (2.0 * a)                # sqrt(e^2 - 1)
    # e cos f = b sin(theta) - cos(theta), e sin f = b cos(theta) + sin(theta)
    k = np.sqrt(mu / a) / b                                       # sqrt(mu/p)
    return [k * ((b * cs + sn) * rhat + (1.0 + b * sn - cs) * np.cross(h_dir / sn, rhat))]


def vinf_of(r, v, mu=MU_E):
    """Outgoing asymptotic velocity vector of a hyperbolic state."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    rn = np.linalg.norm(r)
    eps = 0.5 * v @ v - mu / rn
    if eps <= 0:
        return None
    V = np.sqrt(2 * eps)
    h = np.cross(r, v)
    evec = np.cross(v, h) / mu - r / rn
    e = np.linalg.norm(evec)
    finf = np.arccos(-1 / e)
    eh = evec / e
    qh = np.cross(h / np.linalg.norm(h), eh)
    return V * (np.cos(finf) * eh + np.sin(finf) * qh)


# ------------------------------------------------------- LGA departure
def tli_radial_speed_sq(r, C3, r_leo, mu=MU_E):
    """Radial speed squared at radius r on the conic of energy C3 with perigee
    r_leo, and a scale-aware roundoff tolerance. vr^2 < -tol: the radius lies
    beyond apogee (unreachable); |vr^2| <= tol: tangent at apogee."""
    r = np.asarray(r, float)
    C3 = np.asarray(C3, float)
    h2 = r_leo**2 * (C3 + 2 * mu / r_leo)
    v2 = C3 + 2 * mu / r
    vt2 = h2 / r**2
    vr2 = v2 - vt2
    tol = 64 * np.finfo(float).eps * np.maximum(np.abs(v2), vt2)
    return vr2, tol


def tli_reachable(r, C3, r_leo, mu=MU_E):
    vr2, tol = tli_radial_speed_sq(r, C3, r_leo, mu)
    return vr2 >= -tol


def _tli_velocity_at(rM, C3, psi, r_leo, mu=MU_E):
    """Geocentric velocity at the Moon's position for a trans-lunar orbit of
    energy C3 with perigee at r_leo (outbound leg), plane rotated by psi about
    rM; None when the Moon's distance lies beyond the orbit's apogee."""
    rn = np.linalg.norm(rM)
    vr2, tol = tli_radial_speed_sq(rn, C3, r_leo, mu)
    if vr2 < -tol:
        return None
    vt = r_leo * np.sqrt(C3 + 2 * mu / r_leo) / rn
    vr = np.sqrt(max(float(vr2), 0.0))
    rh = rM / rn
    e1 = np.cross([0, 0, 1.0], rh)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(rh, e1)
    return vr * rh + vt * (np.cos(psi) * e1 + np.sin(psi) * e2)


def verify_lga(info, vinf_E, *, r_leo, moon_state, mu=MU_E, tol_km=1.0, tol_kms=1e-6):
    """Independent reconstruction of a lunar-assist candidate in the declared
    two-body model: rebuild the trans-lunar state at the encounter, propagate
    it back to perigee (radius r_leo, energy C3/2) and forward again to the
    Moon's position at the encounter epoch, and check the outgoing asymptote.
    Returns a dict of errors and ok."""
    from .propagate import kepler
    t = info["et_flyby"]
    sM = np.atleast_2d(moon_state(t))[0]
    rM, vM = sM[:3], sM[3:]
    out = dict(ok=False, moon_position_error_km=float(np.linalg.norm(rM - np.asarray(info["r_moon"]))))
    vin = _tli_velocity_at(rM, info["C3_tli"], info["psi"], r_leo, mu)
    if vin is None:
        out["reason"] = "Moon beyond the apogee of the trans-lunar orbit"
        return out
    rn = np.linalg.norm(rM)
    energy = 0.5 * vin @ vin - mu / rn
    h = np.cross(rM, vin)
    ev = np.cross(vin, h) / mu - rM / rn
    e = np.linalg.norm(ev)
    a = -mu / (2 * energy)
    rp = a * (1 - e)
    # eccentric anomaly from both its sine and cosine: arccos alone loses half the digits near
    # apogee (E = pi), which is where the cheapest candidates often lie
    E = float(np.arctan2((rM @ vin) / (e * np.sqrt(mu * a)), (1 - rn / a) / e))
    # inbound at the encounter: not a departure leg. With the Moon at the apogee of the trans-lunar
    # orbit the radial speed is zero and its sign is rounding noise, hence the tolerance.
    if rM @ vin < -1e-9 * rn * np.linalg.norm(vin):
        out["reason"] = "spacecraft inbound at the lunar encounter"
        return out
    tp = np.sqrt(a**3 / mu) * (E - e * np.sin(E))
    r0, v0 = kepler(rM[None], vin[None], -tp, mu)
    r1, v1 = kepler(r0, v0, tp, mu)
    vout = np.asarray(info["v_out"], float)
    asym = vinf_of(rM, vout, mu)
    out.update(perigee_radius_error_km=float(abs(np.linalg.norm(r0[0]) - r_leo)),
               perigee_radial_speed=float(abs(r0[0] @ v0[0]) / np.linalg.norm(r0[0])),
               energy_error=float(abs(energy - info["C3_tli"] / 2)),
               reconstruction_error_km=float(np.linalg.norm(r1[0] - rM)),
               asymptote_error_kms=float(np.inf if asym is None else np.linalg.norm(asym - vinf_E)),
               time_perigee_to_moon_s=float(tp), apogee_km=float(a * (1 + e)), moon_distance_km=float(rn))
    out["ok"] = (out["moon_position_error_km"] < tol_km and out["perigee_radius_error_km"] < tol_km
                 and out["reconstruction_error_km"] < tol_km and out["energy_error"] < 1e-9 * abs(mu / rn)
                 and out["asymptote_error_kms"] < tol_kms and out["perigee_radial_speed"] < tol_kms)
    if not out["ok"]:
        out["reason"] = "reconstruction does not reproduce the candidate"
    return out


def lga_departure(vinf_E, et_dep, *, window_days=6.0, r_leo=C.RADIUS["EARTH"] + 200.0, h_min=100.0,
                  frame="J2000", n_t=121, n_psi=72, c3_range=(-2.2, -0.5), moon_state=None, before_only=False):
    """Search a lunar gravity-assist departure delivering the geocentric
    asymptotic velocity vinf_E [km/s, `frame`] around epoch et_dep.

    The flyby epoch varies within +/- window_days. Cost = TLI impulse from a
    circular orbit of radius r_leo + periapsis impulse at the Moon (powered
    flyby, zero when the v_inf magnitudes match and the turn is reachable).
    moon_state(et) -> (n, 6) geocentric Moon states replaces the SPICE Moon
    (used for the time-reversed problem of a lunar flyby before an Earth
    capture). before_only=True restricts the flyby to [et_dep - window_days,
    et_dep], so that injection, flyby and the heliocentric leg (from et_dep)
    follow each other in time. Returns dict with the best solution and the
    direct-departure cost."""
    lo_w = -window_days
    hi_w = 0.0 if before_only else window_days
    def ms(t):
        if moon_state is None:
            return spice.state("MOON", t, "EARTH", frame)
        return moon_state(t)
    vinf_E = np.asarray(vinf_E, float)
    V = np.linalg.norm(vinf_E)
    direct = np.sqrt(V**2 + 2 * MU_E / r_leo) - np.sqrt(MU_E / r_leo)
    RM = C.RADIUS["MOON"]
    rp_min = RM + h_min

    def cost(t, C3, psi, full=False):
        if not (lo_w * C.DAY <= t - et_dep <= hi_w * C.DAY) or not (c3_range[0] <= C3 <= c3_range[1]):
            return (np.inf, None) if full else np.inf
        sM = np.atleast_2d(ms(t))[0]
        rM, vM = sM[:3], sM[3:]
        outs = hyperbola_through_point(rM, vinf_E)
        if not outs:
            return (np.inf, None) if full else np.inf
        vin = _tli_velocity_at(rM, C3, psi, r_leo)
        if vin is None:                                   # Moon beyond apogee: unreachable
            return (np.inf, None) if full else np.inf
        vinf_in = vin - vM
        best, info = np.inf, None
        for vout in outs:
            vinf_out = vout - vM
            dv_fb = float(K.md_flyby(3, vinf_in, vinf_out, np.zeros(3), MU_M, 0, 0, rp_min)[1])
            rp = float(K.md_flyby(3, vinf_in, vinf_out, np.zeros(3), MU_M, 0, 0, rp_min)[2])
            if rp < rp_min:
                dv_fb = float(K.md_flyby(2, vinf_in, vinf_out, np.zeros(3), MU_M, 0, 0, rp_min)[1])
                rp = rp_min
            dv_tli = np.sqrt(C3 + 2 * MU_E / r_leo) - np.sqrt(MU_E / r_leo)
            tot = dv_tli + dv_fb
            if tot < best:
                best = tot
                info = dict(et_flyby=float(t), C3_tli=float(C3), psi=float(psi), dv_tli=float(dv_tli),
                            dv_flyby=float(dv_fb), rp_moon=rp, vinf_moon_in=float(np.linalg.norm(vinf_in)),
                            vinf_moon_out=float(np.linalg.norm(vinf_out)), v_out=vout, r_moon=rM)
        return (best, info) if full else best

    # ---- vectorised grid with a flyby proxy, then exact polish of the best cells
    ts = et_dep + np.linspace(lo_w, hi_w, n_t) * C.DAY
    psis = np.linspace(0, 2 * np.pi, n_psi, endpoint=False)
    c3s = np.linspace(*c3_range, 8)
    SM = np.atleast_2d(ms(ts))
    CC, PP = np.meshgrid(c3s, psis, indexing="ij")
    CC, PP = CC.ravel(), PP.ravel()
    dv_tli = np.sqrt(CC + 2 * MU_E / r_leo) - np.sqrt(MU_E / r_leo)
    cands = []
    for k, t in enumerate(ts):
        rM, vM = SM[k, :3], SM[k, 3:]
        outs = hyperbola_through_point(rM, vinf_E)
        if not outs:
            continue
        rn = np.linalg.norm(rM)
        vp = np.sqrt(CC + 2 * MU_E / r_leo)
        vt = r_leo * vp / rn
        vr2, vtol = tli_radial_speed_sq(rn, CC, r_leo)
        reach = vr2 >= -vtol                              # same test as the exact cost
        vr = np.sqrt(np.maximum(vr2, 0.0))
        rh = rM / rn
        e1 = np.cross([0, 0, 1.0], rh)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(rh, e1)
        vin = vr[:, None] * rh + vt[:, None] * (np.cos(PP)[:, None] * e1 + np.sin(PP)[:, None] * e2)
        wi = vin - vM
        a = np.linalg.norm(wi, axis=1)
        for vout in outs:
            wo = vout - vM
            b = np.linalg.norm(wo)
            delta = np.arccos(np.clip(wi @ wo / (a * b), -1, 1))
            dmax = np.arcsin(1 / (1 + rp_min * a**2 / MU_M)) + np.arcsin(1 / (1 + rp_min * b**2 / MU_M))
            mag = np.abs(np.sqrt(b**2 + 2 * MU_M / rp_min) - np.sqrt(a**2 + 2 * MU_M / rp_min))
            vec = np.sqrt(np.maximum(a**2 + b**2 - 2 * a * b * np.cos(np.maximum(delta - dmax, 0)), 0))
            proxy = dv_tli + np.where(delta <= dmax, mag, vec)
            proxy = np.where(reach, proxy, np.inf)
            j = [i for i in np.argsort(proxy)[:3] if np.isfinite(proxy[i])]
            cands += [(float(proxy[i]), (t, CC[i], PP[i])) for i in j]
    cands.sort(key=lambda c: c[0])
    best = (np.inf, None)
    for _, x in cands[:6]:
        c = cost(*x)
        if c < best[0]:
            best = (c, x)
    if best[1] is None:
        return dict(direct_dv=float(direct), lga=None)
    x0 = np.array(best[1])
    sc = np.array([C.DAY, 1.0, 1.0])
    r = minimize(lambda z: cost(*(z * sc)), x0 / sc, method="Nelder-Mead",
                 options=dict(xatol=1e-7, fatol=1e-9, maxiter=2000))
    tot, info = cost(*(r.x * sc), full=True)
    if info is None:
        return dict(direct_dv=float(direct), lga=None, rejected=[dict(reason="polished candidate unreachable")])
    info["total_dv"] = float(tot)
    info["saving"] = float(direct - tot)
    chk = verify_lga(info, vinf_E, r_leo=r_leo, moon_state=ms)
    info["verification"] = chk
    if not chk["ok"]:                                     # keep the direct departure; report the rejected candidate
        return dict(direct_dv=float(direct), lga=None, rejected=[dict(candidate=info, reason=chk.get("reason"))])
    return dict(direct_dv=float(direct), lga=info)


# -------------------------------------------------- manifold porkchop
def manifold_exits(orbit, *, branch=1, n=120, exit_radius_km=1.5e6, t_max=12.0):
    """Exit states of the unstable manifold of a Sun-Earth libration orbit at
    distance exit_radius_km from the Earth. Returns (tau_exit, states) in CR3BP units."""
    from .cr3bp import manifold
    m = orbit.model
    ev = range_event(center=(1 - m.mu, 0, 0), radius=exit_radius_km / m.lstar, direction=1, terminal=1, name="exit")
    W = manifold(orbit, stable=False, branch=branch, n=n, eps_km=200.0, t_max=t_max, events=[ev])
    t, x = W.result.crossings(0, 1)
    ok = np.isfinite(t)
    return t[ok], x[ok]


def manifold_porkchop(orbit, target, dep_mjd, tof_days, *, branch=1, n=120, exit_radius_km=1.5e6,
                      maxrev=0, w_arr=1.0, p2="EARTH_BARYCENTER", frame="ECLIPJ2000"):
    """Porkchop where the departure is an exit state of the libration-orbit
    unstable manifold. Cell value = min over manifold members of
    |v_lambert - v_exit| + w_arr |v_inf,arr|. Also returns the direct
    (Earth v_inf) porkchop for comparison and the manifold transit time."""
    from .mga import body_states, porkchop
    m = orbit.model
    tau, X = manifold_exits(orbit, branch=branch, n=n, exit_radius_km=exit_radius_km)
    if len(tau) == 0:
        raise RuntimeError("no manifold arc reached the exit radius")
    dep_mjd = np.asarray(dep_mjd, float)
    tof_days = np.asarray(tof_days, float)
    n1, n2, nm = len(dep_mjd), len(tof_days), len(tau)
    et1 = spice.mjd2000_to_et(dep_mjd)
    dep_states = np.zeros((n1, nm, 6))
    for i, et in enumerate(et1):
        b = spice.synodic_basis("SUN", p2, et, frame)
        dep_states[i] = spice.synodic_to_inertial(X, et, "SUN", p2, frame, center="SUN", basis=b)
    ET2 = (et1[:, None] + tof_days[None, :] * C.DAY).ravel()
    S2 = body_states(target, ET2, frame).reshape(n1, n2, 6)
    R1 = np.repeat(dep_states[:, :, None, :], n2, axis=2).reshape(-1, 6)
    R2 = np.repeat(S2[:, None, :, :], nm, axis=1).reshape(-1, 6)
    tof = np.tile(np.repeat(tof_days * C.DAY, 1)[None, :], (n1 * nm, 1)).ravel()
    v1, v2, isol, cost = K.md_lambert_batch(
        np.asfortranarray(R1[:, :3].T), np.asfortranarray(R1[:, 3:].T),
        np.asfortranarray(R2[:, :3].T), np.asfortranarray(R2[:, 3:].T), tof, C.GM["SUN"], maxrev, 1.0, w_arr)
    cost = np.where(isol > 0, cost, np.nan).reshape(n1, nm, n2)
    best = np.nanmin(cost, axis=1)
    arg = np.nanargmin(np.where(np.isfinite(cost), cost, np.inf), axis=1)
    direct = porkchop("EARTH", target, dep_mjd, tof_days, maxrev=maxrev, w=(1.0, w_arr))
    return dict(dep_mjd=dep_mjd, tof_days=tof_days, manifold_cost=best, member=arg,
                transit_days=tau * m.tstar / C.DAY, direct_cost=direct["vinf_dep"] + w_arr * direct["vinf_arr"],
                direct=direct, exits=X)
