"""Coverage and access for any trajectory against ground targets,
bodies or other spacecraft.

Each constraint is a scalar visibility function g_k(t) >= 0; access is the
set of times where all hold. Window edges are roots of g = min_k g_k, found
by bracketing on a time grid and refining with Brent's method on the dense
(Hermite) trajectory interpolant.

CR3BP trajectories are dimensionalised and rotated into the inertial frame
(and then the body-fixed frame) before any coverage number is computed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from . import spice

# ------------------------------------------------------------ ephemerides


class Ephem:
    """Cubic Hermite interpolant of states relative to a body centre (J2000)."""

    def __init__(self, et, states, center="MOON", frame="J2000"):
        o = np.argsort(et)
        self.et = np.asarray(et, float)[o]
        self.x = np.asarray(states, float)[o]
        self.center, self.frame = center.upper(), frame

    def __call__(self, et):
        et = np.atleast_1d(np.asarray(et, float))
        t, X = self.et, self.x
        k = np.clip(np.searchsorted(t, et) - 1, 0, len(t) - 2)
        h = t[k + 1] - t[k]
        s = ((et - t[k]) / h)[:, None]
        p0, p1 = X[k, :3], X[k + 1, :3]
        m0, m1 = X[k, 3:] * h[:, None], X[k + 1, 3:] * h[:, None]
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        r = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
        d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
        v = (d00 * p0 + d10 * m0 + d01 * p1 + d11 * m1) / h[:, None]
        return np.hstack([r, v])

    @property
    def span(self):
        return float(self.et[0]), float(self.et[-1])

    @classmethod
    def from_spice(cls, target, et0, et1, step=60.0, center="MOON", frame="J2000"):
        et = np.arange(et0, et1 + step, step)
        return cls(et, spice.state(target, et, center, frame), center, frame)

    @classmethod
    def from_trajectory(cls, traj, center="MOON", n_per_seg=400):
        """Dimensional ephemeris-model (or two-body km/s) trajectory, re-centred."""
        ets, xs = [], []
        for s in (traj.ordered() if traj.is_chain() else traj.segments):
            if s.samples is None or len(s.samples) < n_per_seg:
                s.propagate(n=n_per_seg)
            m = s.model
            et = m.et(s.samples[:, 0]) if hasattr(m, "et") else s.samples[:, 0]
            X = m.to_dim(s.samples[:, 1:7])
            c0 = getattr(m, "center", center)
            f0 = (s.frame or getattr(m, "frame", "J2000") or "J2000").upper()
            if c0.upper() != center.upper():
                X = X - spice.state(center, et, c0, f0)
            if f0 not in ("J2000", "ICRF", "EME2000"):
                import spiceypy as sp
                spice.load_default()
                if f0 == "ECLIPJ2000":
                    R = np.asarray(sp.pxform("ECLIPJ2000", "J2000", 0.0))
                    X = np.hstack([X[:, :3] @ R.T, X[:, 3:] @ R.T])
                else:
                    X = np.array([spice.xform(f0, "J2000", float(t)) @ x for t, x in zip(et, X)])
            ets.append(et)
            xs.append(X)
        et = np.concatenate(ets)
        X = np.vstack(xs)
        _, u = np.unique(et, return_index=True)
        return cls(et[u], X[u], center)

    @classmethod
    def from_cr3bp(cls, model, samples, et0, center="MOON"):
        """CR3BP samples (N, 7: tau, state) mapped to inertial J2000 at
        et = et0 + tau T*, relative to `center`; T* is the inverse of the
        mean motion of the primaries."""
        from .ephemeris_system import time_unit
        tau = samples[:, 0]
        et = et0 + tau * time_unit(model)
        p1, p2 = model.primaries
        X = np.array([spice.synodic_to_inertial(samples[k, 1:7], et[k], p1, p2, "J2000", center=p1)
                      for k in range(len(et))])
        if center.upper() != p1.upper():
            X = X - spice.state(center, et, p1, "J2000")
        return cls(et, X, center)


@dataclass
class GroundTarget:
    name: str
    lat: float            # deg, planetocentric
    lon: float            # deg, east
    alt: float = 0.0      # km
    body: str = "MOON"
    frame: str = ""

    def __post_init__(self):
        self.body = self.body.upper()
        self.frame = self.frame or f"IAU_{self.body}"
        R = spice.radius(self.body)
        la, lo = np.radians(self.lat), np.radians(self.lon)
        self.n_fixed = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        self.r_fixed = (R + self.alt) * self.n_fixed

    def rotation(self, et):
        from .earth import body_fixed
        return body_fixed(self.frame, et).transpose(0, 2, 1)

    def position(self, et):
        Rm = self.rotation(et)
        return Rm @ self.r_fixed, Rm @ self.n_fixed


# ------------------------------------------------------------ constraints
# Each returns g(et_array) -> array; access where g >= 0. Angles in degrees.

def _elevation_deg(rho, n):
    """Angle [deg] of the directions rho (n, 3) above the planes with the unit normals n; rounding at the zenith must not leave [-1, 1]."""
    return np.degrees(np.arcsin(np.clip(np.einsum("ij,ij->i", rho, n) / np.linalg.norm(rho, axis=1), -1.0, 1.0)))


def elevation(target: GroundTarget, eph: Ephem, min_deg=0.0):
    def g(et):
        r_t, n = target.position(et)
        rho = eph(et)[:, :3] - r_t
        return _elevation_deg(rho, n) - min_deg
    return g


def sensor_cone(target_pos, eph: Ephem, boresight, half_angle_deg):
    """boresight(et) -> (n, 3) unit vectors; target_pos(et) -> (n, 3)."""
    def g(et):
        los = target_pos(et) - eph(et)[:, :3]
        b = boresight(et)
        c = np.einsum("ij,ij->i", los, b) / np.linalg.norm(los, axis=1)
        return half_angle_deg - np.degrees(np.arccos(np.clip(c, -1, 1)))
    return g


def line_of_sight(p_from, p_to, radius):
    """Clearance of the segment p_from(et) -> p_to(et) from a sphere of
    `radius` at the origin (the ephemeris centre): >= 0 when unobstructed."""
    def g(et):
        a, b = p_from(et), p_to(et)
        d = b - a
        dd = np.einsum("ij,ij->i", d, d)
        s = np.clip(-np.einsum("ij,ij->i", a, d) / np.where(dd > 0.0, dd, 1.0), 0, 1)       # both ends at one point: that point
        closest = a + s[:, None] * d
        return np.linalg.norm(closest, axis=1) - radius
    return g


def range_limits(eph: Ephem, other, rmin=0.0, rmax=np.inf):
    """other(et) -> (n, 3) positions in the same frame and centre."""
    def g(et):
        d = np.linalg.norm(eph(et)[:, :3] - other(et), axis=1)
        return np.minimum(d - rmin, rmax - d) if np.isfinite(rmax) else d - rmin
    return g


def sun_elevation_at(target: GroundTarget, min_deg=0.0):
    def g(et):
        r_t, n = target.position(et)
        s = spice.position("SUN", np.atleast_1d(et), target.body, "J2000") - r_t
        return _elevation_deg(s, n) - min_deg
    return g


def sunlit(eph: Ephem, body_radius=None, *, conical: bool = True):
    """Spacecraft in sunlight (`>= 0` when sunlit). With `conical=True` (default)
    uses the conical penumbra boundary (fully sunlit); with `conical=False` uses
    a point-Sun cylindrical sphere clearance."""
    R = body_radius or spice.radius(eph.center)

    def sun(et):
        return spice.position("SUN", np.atleast_1d(et), eph.center, "J2000")
    if not conical:
        return line_of_sight(lambda et: eph(et)[:, :3], sun, R)
    R_sun = spice.radius("SUN")

    def g(et):
        et = np.atleast_1d(et)
        rsc = eph(et)[:, :3]
        s = sun(et) - rsc
        b = -rsc
        ds, db = np.linalg.norm(s, axis=1), np.linalg.norm(b, axis=1)
        a = np.arcsin(np.clip(R_sun / ds, -1.0, 1.0))
        bb = np.arcsin(np.clip(R / db, -1.0, 1.0))
        c = np.arccos(np.clip(np.einsum("ij,ij->i", s, b) / (ds * db), -1.0, 1.0))
        return np.degrees(c - (a + bb))
    return g


def body_position(name, center="MOON"):
    return lambda et: spice.position(name, np.atleast_1d(et), center, "J2000")


# ------------------------------------------------------------ windows


def access_windows(constraints, et0, et1, step=60.0, xtol=1e-3):
    """Windows [(start, stop)] where every g_k(t) >= 0 on [et0, et1]. A moment at which a condition only touches zero is not a window."""
    grid = np.arange(et0, et1, step)
    grid = np.append(grid, et1)
    G = np.min(np.vstack([g(grid) for g in constraints]), axis=0)

    def gmin(t):
        return float(min(g(np.array([t]))[0] for g in constraints))

    # an edge lies between two points of the grid of which one is inside (g >= 0) and the other is not
    within = G >= 0
    windows, start = [], et0
    for k in np.nonzero(within[:-1] != within[1:])[0]:
        a, b = float(grid[k]), float(grid[k + 1])
        ga, gb = gmin(a), gmin(b)
        e = float(brentq(gmin, a, b, xtol=xtol)) if ga * gb < 0 else (a if abs(ga) <= abs(gb) else b)
        if within[k]:
            windows.append((start, e))
        else:
            start = e
    if within[-1]:
        windows.append((start, et1))
    windows = [w for w in windows if w[1] > w[0]]
    return windows


def metrics(windows, et0, et1):
    w = np.array(windows) if windows else np.zeros((0, 2))
    dur = w[:, 1] - w[:, 0] if len(w) else np.zeros(0)
    gaps = []
    prev = et0
    for a, b in w:
        if a > prev:
            gaps.append(a - prev)
        prev = b
    if prev < et1:
        gaps.append(et1 - prev)
    gaps = np.array(gaps)
    span = et1 - et0
    # expected wait from a uniformly random request time until the next access
    response = float(np.sum(gaps**2) / 2 / span) if gaps.size else 0.0
    return dict(n_windows=len(w), total_access=float(dur.sum()), percent=float(100 * dur.sum() / span),
                max_gap=float(gaps.max()) if gaps.size else 0.0, mean_gap=float(gaps.mean()) if gaps.size else 0.0,
                p95_gap=float(np.percentile(gaps, 95)) if gaps.size else 0.0, mean_response=response,
                windows=windows)


def union(*window_lists):
    iv = sorted(w for wl in window_lists for w in wl)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def nfold(window_lists, n, et0, et1, step=10.0):
    """Windows where at least n of the window lists are in view (sampled)."""
    t = np.arange(et0, et1, step)
    cnt = np.zeros_like(t)
    for wl in window_lists:
        for a, b in wl:
            cnt += (t >= a) & (t <= b)
    ok = cnt >= n
    out, k = [], 0
    while k < len(t):
        if ok[k]:
            j = k
            while j + 1 < len(t) and ok[j + 1]:
                j += 1
            out.append((t[k], t[j]))
            k = j + 1
        else:
            k += 1
    return out


def grid_coverage(ephs, et0, et1, lats, lons, body="MOON", min_el=10.0, step=300.0):
    """Percent coverage and maximum revisit gap on a lat/lon grid for a set
    of spacecraft (union coverage). Sampled at `step` (no root refinement)."""
    t = np.arange(et0, et1, step)
    from .earth import body_fixed
    Rm = body_fixed(body, t).transpose(0, 2, 1)
    R = spice.radius(body)
    pos = [e(t)[:, :3] for e in ephs]
    pct = np.zeros((len(lats), len(lons)))
    gap = np.zeros_like(pct)
    for i, la in enumerate(np.radians(lats)):
        for j, lo in enumerate(np.radians(lons)):
            nf = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
            n = Rm @ nf
            rt = R * n
            vis = np.zeros(len(t), bool)
            for p in pos:
                rho = p - rt
                el = _elevation_deg(rho, n)
                vis |= el >= min_el
            pct[i, j] = 100 * vis.mean()
            run, best = 0, 0
            for v in vis:
                run = 0 if v else run + 1
                best = max(best, run)
            gap[i, j] = best * step
    return pct, gap
