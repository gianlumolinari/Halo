"""Additions from the design document's list: periapsis Poincare maps, FTLE
fields, covariance propagation (linear STM and unscented transform), eclipse
timelines, station-keeping cost estimates and launch-vehicle curves.

All heavy work goes through propagate_batch (one OpenMP Fortran call).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import spice
from .models import CR3BP, Model
from .propagate import apsis, propagate, propagate_batch, range_event

# ------------------------------------------------------- periapsis maps


@dataclass
class PeriapsisMap:
    seeds: np.ndarray        # (m, 6)
    t: np.ndarray            # (m, k) times of the k periapses (NaN if absent)
    x: np.ndarray            # (m, k, 6) states
    fate: np.ndarray         # (m,) 0 still bound at t_max, 1 impact, 2 escape (left radius)


def periapsis_map(model: CR3BP, C: float, rp, theta, *, n_peri=5, t_max=30.0, around=2,
                  prograde=True, escape_radius=None, impact_radius=None, eps_t=None):
    """Planar periapsis map about primary `around` (1 or 2) at Jacobi constant C.

    Seeds are periapses (r . v = 0) at distance rp and angle theta from the
    primary, with the speed fixed by C and the direction set by `prograde`.
    Each seed is followed to its next n_peri periapses. In the BCP pass the
    BCP model and the instantaneous C defines the seeds."""
    mu = model.mu
    c = np.array([1 - mu, 0, 0]) if around == 2 else np.array([-mu, 0, 0])
    R, TH = np.meshgrid(np.atleast_1d(rp), np.atleast_1d(theta), indexing="ij")
    R, TH = R.ravel(), TH.ravel()
    pos = c + np.column_stack([R * np.cos(TH), R * np.sin(TH), np.zeros_like(R)])
    r1 = np.linalg.norm(pos - [-mu, 0, 0], axis=1)
    r2 = np.linalg.norm(pos - [1 - mu, 0, 0], axis=1)
    om = 0.5 * (pos[:, 0] ** 2 + pos[:, 1] ** 2) + (1 - mu) / r1 + mu / r2
    v2 = 2 * om - C
    ok = v2 > 0
    v = np.sqrt(np.where(ok, v2, 0.0))
    s = 1.0 if prograde else -1.0
    # velocity perpendicular to the radius from the primary (rotating frame)
    vel = s * np.column_stack([-np.sin(TH), np.cos(TH), np.zeros_like(TH)]) * v[:, None]
    seeds = np.hstack([pos, vel])[ok]
    events = [apsis(center=c, direction=1, name="periapsis")]
    if impact_radius:
        events.append(range_event(center=c, radius=impact_radius, direction=-1, terminal=1, name="impact"))
    if escape_radius:
        events.append(range_event(center=c, radius=escape_radius, direction=1, terminal=1, name="escape"))
    b = propagate_batch(model, seeds, 0.0, t_max, events=events, max_events=n_peri + 3)
    m = len(seeds)
    T = np.full((m, n_peri), np.nan)
    X = np.full((m, n_peri, 6), np.nan)
    fate = np.zeros(m, int)
    for i in range(m):
        k = 0
        for j in range(b.nev[i]):
            e = b.ev_index[i, j]
            if e == 0 and k < n_peri and b.ev_t[i, j] > 1e-9:
                T[i, k] = b.ev_t[i, j]
                X[i, k] = b.ev_x[i, j]
                k += 1
            elif e == 1 and impact_radius:
                fate[i] = 1
            elif e == len(events) - 1 and escape_radius:
                fate[i] = 2
    return PeriapsisMap(seeds, T, X, fate)


# ------------------------------------------------------------- FTLE


def ftle(model: Model, X0, t0: float, T: float):
    """Finite-time Lyapunov exponent sigma = ln(sqrt(lambda_max(Phi^T Phi)))/|T|
    for every row of X0 (forward for T > 0, backward for T < 0)."""
    b = propagate_batch(model, X0, t0, t0 + T, stm=True)
    s = np.linalg.svd(b.stm, compute_uv=False)[:, 0]
    out = np.log(s) / abs(T)
    out[b.status < 0] = np.nan
    return out


def ftle_grid_planar(model: CR3BP, C: float, x, y, T: float, vdir=+1, t0=0.0):
    """Planar FTLE field on an (x, y) grid at Jacobi constant C, velocity
    direction perpendicular to the x axis (sign vdir) where allowed."""
    Xg, Yg = np.meshgrid(x, y)
    mu = model.mu
    r1 = np.hypot(Xg + mu, Yg)
    r2 = np.hypot(Xg - 1 + mu, Yg)
    v2 = Xg**2 + Yg**2 + 2 * (1 - mu) / r1 + 2 * mu / r2 - C
    ok = v2 > 0
    seeds = np.column_stack([Xg[ok], Yg[ok], 0 * Xg[ok], 0 * Xg[ok], vdir * np.sqrt(v2[ok]), 0 * Xg[ok]])
    F = np.full(Xg.shape, np.nan)
    F[ok] = ftle(model, seeds, t0, T)
    return Xg, Yg, F


# ------------------------------------------------------- covariance


def covariance_linear(model: Model, x0, P0, t0, tf, times=None):
    """Linear covariance mapping P(t) = Phi(t, t0) P0 Phi^T.
    Chains propagation incrementally across sorted times in O(N) instead of
    restarting from t0 at every epoch."""
    times = np.atleast_1d(np.asarray(tf if times is None else times, float))
    P0 = np.asarray(P0, float)
    x0 = np.asarray(x0, float)
    # Chain forward/backward when monotone from t0; fall back to sorting indices
    out: list = [None] * len(times)
    order = np.argsort(np.abs(times - t0))
    # Split into times >= t0 and times < t0 so chaining never reverses over t0
    for mask in (times[order] >= t0, times[order] < t0):
        idxs = order[mask]
        if idxs.size == 0:
            continue
        t_cur = float(t0)
        x_cur = x0.copy()
        phi_cur = np.eye(6)
        for i in idxs:
            t_next = float(times[i])
            if t_next != t_cur:
                s = propagate(model, x_cur, t_cur, t_next, stm=True)
                x_cur = s.xf
                phi_cur = s.stm @ phi_cur
                t_cur = t_next
            P = phi_cur @ P0 @ phi_cur.T
            out[int(i)] = (x_cur.copy(), 0.5 * (P + P.T))
    return out


def covariance_unscented(model: Model, x0, P0, t0, tf, alpha=1.0, beta=2.0, kappa=0.0):
    """Unscented transform through the full non-linear flow (2n+1 sigma points,
    one batched propagation). Returns (mean, covariance) at tf. alpha = 1
    keeps the weights O(1): small alpha amplifies integration error through
    weights of order 1/alpha^2."""
    n = 6
    lam = alpha**2 * (n + kappa) - n
    Lc = np.linalg.cholesky((n + lam) * np.asarray(P0, float))
    sig = np.vstack([x0, x0 + Lc.T, x0 - Lc.T])
    wm = np.full(2 * n + 1, 1 / (2 * (n + lam)))
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = wm[0] + 1 - alpha**2 + beta
    b = propagate_batch(model, sig, t0, tf)
    Y = b.xf
    mean = wm @ Y
    D = Y - mean
    return mean, (wc[:, None] * D).T @ D


# ------------------------------------------------------------ eclipses


def shadow_fraction(r_sc, r_sun, r_body, R_body, R_sun=695700.0):
    """Fraction of the solar disc hidden by a spherical body (0 sunlit, 1
    umbra), conical model with apparent disc overlap (Montenbruck and Gill,
    3.4.2). Positions (n, 3) in any common frame."""
    s = np.asarray(r_sun) - np.asarray(r_sc)
    b = np.asarray(r_body) - np.asarray(r_sc)
    ds, db = np.linalg.norm(s, axis=-1), np.linalg.norm(b, axis=-1)
    a = np.arcsin(np.clip(R_sun / ds, -1, 1))
    bb = np.arcsin(np.clip(R_body / db, -1, 1))
    c = np.arccos(np.clip(np.sum(s * b, axis=-1) / (ds * db), -1, 1))
    frac = np.zeros_like(c)
    full = c <= bb - a
    frac[full] = 1.0
    ann = (c < a - bb)          # annular: body inside the solar disc
    frac[ann] = (bb[ann] / a[ann]) ** 2
    part = (c > np.abs(a - bb)) & (c < a + bb)
    if np.any(part):
        aa, bp, cc = a[part], bb[part], c[part]
        x = (cc**2 + aa**2 - bp**2) / (2 * cc)
        y = np.sqrt(np.maximum(aa**2 - x**2, 0))
        A = aa**2 * np.arccos(np.clip(x / aa, -1, 1)) + bp**2 * np.arccos(np.clip((cc - x) / bp, -1, 1)) - cc * y
        frac[part] = A / (np.pi * aa**2)
    return frac


def eclipse_windows(eph, bodies=("EARTH", "MOON"), et0=None, et1=None, step=30.0, threshold=0.0):
    """Eclipse intervals (shadow fraction > threshold) of an Ephem by any of
    `bodies`; threshold 0 gives penumbra entry/exit, 1 - 1e-9 umbra."""
    from .coverage import access_windows
    et0 = eph.span[0] if et0 is None else et0
    et1 = eph.span[1] if et1 is None else et1

    def make(body):
        R = spice.radius(body)

        def g(et):
            et = np.atleast_1d(et)
            rsc = eph(et)[:, :3]
            rs = spice.position("SUN", et, eph.center, "J2000")
            rb = spice.position(body, et, eph.center, "J2000") if body != eph.center else np.zeros_like(rsc)
            # signed margin: positive when eclipsed (overlap of discs beyond threshold)
            s, bvec = rs - rsc, rb - rsc
            ds = np.linalg.norm(s, axis=1)
            db = np.linalg.norm(bvec, axis=1)
            a = np.arcsin(np.clip(spice.radius("SUN") / ds, -1.0, 1.0))
            bb = np.arcsin(np.clip(R / db, -1.0, 1.0))
            c = np.arccos(np.clip(np.sum(s * bvec, axis=1) / (ds * db), -1.0, 1.0))
            if threshold <= 0:
                return a + bb - c                    # > 0 when discs overlap (penumbra or worse)
            if threshold >= 1.0 - 1e-9:
                return (bb - a) - c                  # > 0 inside the umbra cone
            return shadow_fraction(rsc, rs, rb, R, R_sun=spice.radius("SUN")) - threshold
        return g

    out = {}
    for body in bodies:
        out[body] = access_windows([make(body)], et0, et1, step=step)
    return out


# --------------------------------------------------- station keeping


def stationkeeping_mc(model: Model, ref_x0, period: float, revs: int = 10, nav_sigma_pos=1.0,
                      nav_sigma_vel=1e-5, exec_sigma=0.01, trials=50, seed=0, lead=1):
    """Monte Carlo target-point station keeping: once per revolution the
    spacecraft state (reference + navigation error) receives the minimum-norm
    impulse that re-targets the reference position `lead` revolutions ahead.
    Errors: nav position [km], nav velocity [km/s] (dimensional, 1 sigma),
    execution error as a fraction of the impulse. Returns dict with the mean
    and 95th-percentile Delta-v per year [m/s]."""
    rng = np.random.default_rng(seed)
    L, V = model.lstar, model.vstar
    sol = propagate(model, ref_x0, 0.0, period * (revs + lead), t_eval=np.arange(revs + lead + 1) * period)
    ref = sol.x
    totals = []
    for _ in range(trials):
        x = ref[0].copy()
        dv_sum = 0.0
        for k in range(revs):
            est = x + np.r_[rng.normal(0, nav_sigma_pos / L, 3), rng.normal(0, nav_sigma_vel / V, 3)]
            s = propagate(model, est, k * period, (k + lead) * period, stm=True)
            dr = ref[k + lead, :3] - s.xf[:3]
            Phi_rv = s.stm[:3, 3:]
            dv = np.linalg.lstsq(Phi_rv, dr, rcond=None)[0]
            dv_exec = dv * (1 + rng.normal(0, exec_sigma))
            dv_sum += np.linalg.norm(dv_exec)
            x = x.copy()
            x[3:] += dv_exec
            x = propagate(model, x, k * period, (k + 1) * period).xf
        totals.append(dv_sum * V * 1e3)
    years = revs * period * model.tstar / (365.25 * 86400)
    tot = np.array(totals) / years
    return dict(mean_m_s_per_year=float(tot.mean()), p95_m_s_per_year=float(np.percentile(tot, 95)),
                trials=trials, revs=revs)


# ------------------------------------------------ launch-vehicle curves


class LaunchVehicle:
    """Delivered mass versus C3 from a user-supplied performance table
    (no vehicle data is bundled: use the provider's published curve)."""

    def __init__(self, name, c3, mass):
        o = np.argsort(c3)
        self.name = name
        self.c3 = np.asarray(c3, float)[o]
        self.mass = np.asarray(mass, float)[o]

    def __call__(self, c3):
        return np.interp(c3, self.c3, self.mass, left=np.nan, right=np.nan)

    def objective(self, vinf_dep, dv_sc, isp=320.0):
        """Delivered mass after the spacecraft Delta-v (rocket equation)."""
        from .constants import G0
        m0 = self(np.asarray(vinf_dep) ** 2)
        return m0 * np.exp(-np.asarray(dv_sc) / (isp * G0))


# ------------------------------------------------- Tisserand-Poincare graph


def osculating_rp_ra(model: CR3BP, X, t=0.0):
    """Periapsis and apoapsis radii (LU) of the osculating orbits about the
    larger primary for rotating-frame states X (n, 6) at time t."""
    X = np.atleast_2d(X)
    mu = model.mu
    r = X[:, :3] - np.array([-mu, 0, 0])
    v = X[:, 3:6] + np.column_stack([-X[:, 1], X[:, 0], np.zeros(len(X))])   # + w x r (inertial velocity)
    c, s = np.cos(t), np.sin(t)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    r, v = r @ Rz.T, v @ Rz.T
    gm = 1 - mu
    rn = np.linalg.norm(r, axis=1)
    a = 1 / (2 / rn - np.sum(v * v, axis=1) / gm)
    h = np.linalg.norm(np.cross(r, v), axis=1)
    e = np.sqrt(np.maximum(0, 1 - h**2 / (gm * a)))
    return a * (1 - e), a * (1 + e)


def tisserand_from_rp_ra(rp, ra, mu, inc=0.0):
    """Tisserand parameter w.r.t. the secondary (orbit radius 1) of an orbit
    about the primary with radii rp, ra (LU): T = (1-mu)/a + 2 sqrt((1-mu) a (1-e^2)) cos i.
    Far from the secondary, T approximates the Jacobi constant."""
    a = 0.5 * (rp + ra)
    e = (ra - rp) / (ra + rp)
    return (1 - mu) / a + 2 * np.sqrt((1 - mu) * a * (1 - e**2)) * np.cos(inc)


def tisserand_poincare(model: CR3BP, C_levels, rp=None, ra=None, pmap: PeriapsisMap | None = None):
    """Tisserand-Poincare graph data (Campagnola and Russell 2010): level sets
    of T(rp, ra) = C in the (rp, ra) plane of orbits about the primary, plus
    the osculating (rp, ra) of periapsis-map points when given. Returns
    dict(RP, RA, T grids, levels, points)."""
    rp = np.linspace(0.05, 1.5, 300) if rp is None else rp
    ra = np.linspace(0.5, 4.0, 300) if ra is None else ra
    RP, RA = np.meshgrid(rp, ra)
    T = np.where(RA >= RP, tisserand_from_rp_ra(RP, RA, model.mu), np.nan)
    pts = None
    if pmap is not None:
        ok = np.isfinite(pmap.t)
        # rp and ra are invariant under the frame rotation, so the epoch of each periapsis is not needed
        pts = np.column_stack([*osculating_rp_ra(model, pmap.x[ok]), pmap.t[ok]])
    return dict(RP=RP, RA=RA, T=T, levels=np.atleast_1d(C_levels), points=pts)
