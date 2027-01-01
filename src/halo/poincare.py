"""Poincaré maps of the planar circular restricted three-body problem, and the resonant orbits on them.

    from halo import poincare as P
    from halo.models import CR3BP
    m = CR3BP.system("earth-moon")
    pm = P.compute(m, 3.15, "periapsis")            # many orbits of the same Jacobi constant
    pm.u, pm.v, pm.regular                          # points of each orbit, and whether it is ordered
    orbits = P.resonant_orbits(m, 3.15, 3, 1)       # the 3:1 orbits: three revolutions while the Moon makes one
    curve = P.manifold(orbits[0], "periapsis")      # its unstable manifold on the same section

At a fixed Jacobi constant the planar problem has three dimensions, and a section has two: each orbit is a set of points
in a plane. An ordered orbit fills a curve, a periodic orbit gives single points, a chaotic orbit fills an area.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cr3bp import PeriodicOrbit
from .models import CR3BP
from .propagate import apsis, propagate, propagate_batch, range_event, section

SECTIONS = {"periapsis": "Periapsis", "up": "y = 0, ẏ > 0", "down": "y = 0, ẏ < 0"}
FAR = 4.0                           # LU: an orbit that goes farther from the centre is not followed any longer
ORDERED = 2.0                       # exponent of the growth of the state transition matrix up to which an orbit counts as ordered
STRETCHES = 12
OFF = 1e-5                          # TU


# ------------------------------------------------------------------ coordinates on a section
def _omega2(mu, x, y):
    """2 Ω, so that v² = 2 Ω − C."""
    return x * x + y * y + 2 * (1 - mu) / np.hypot(x + mu, y) + 2 * mu / np.hypot(x - 1 + mu, y)


def coordinates(model: CR3BP, kind: str, states):
    """(u, v) of states on the section: x and ẋ on the line, or the direction of the periapsis from the smaller body [°] and the
    semi-major axis of the ellipse about the larger body [LU]."""
    s = np.asarray(states, float)
    if kind != "periapsis":
        return s[..., 0], s[..., 3]
    X, Y = s[..., 0] + model.mu, s[..., 1]
    r = np.hypot(X, Y)
    vx, vy = s[..., 3] - Y, s[..., 4] + X                         # velocity about the larger body along axes that do not turn
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 1.0 / (2.0 / r - (vx**2 + vy**2) / (1 - model.mu))
    return np.degrees(np.arctan2(Y, X)), a


def state_at(model: CR3BP, kind: str, u, v, C: float, *, apoapsis=False):
    """States (n, 6) at the points (u, v) of the section with Jacobi constant C; NaN where there is none.
    apoapsis=True gives the farthest point of the ellipse with these numbers instead of the closest one."""
    u, v = np.broadcast_arrays(np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float)))
    mu, out = model.mu, np.full((u.size, 6), np.nan)
    if kind != "periapsis":
        with np.errstate(divide="ignore", invalid="ignore"):
            w2 = _omega2(mu, u, 0.0) - C - v**2
        ok = w2 > 0
        out[ok] = 0.0
        out[ok, 0], out[ok, 3] = u[ok], v[ok]
        out[ok, 4] = np.sqrt(w2[ok]) * (1 if kind == "up" else -1)
        return out
    th = np.radians(u)
    side = -1.0 if apoapsis else 1.0
    lo, hi = np.zeros(u.size), np.full(u.size, 0.9999)            # eccentricity: C falls as it grows

    def jac(e):
        r = v * (1 - side * e)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.sqrt((1 - mu) * (1 + side * e) / r) - r               # rotating frame, along the circle
        return _omega2(mu, r * np.cos(th) - mu, r * np.sin(th)) - w * w, r, w
    f0, f1 = jac(lo)[0] - C, jac(hi)[0] - C
    ok = (f0 >= 0) & (f1 <= 0) & (v > 0)
    for _ in range(60):
        e = 0.5 * (lo + hi)
        up = jac(e)[0] > C
        lo, hi = np.where(up, e, lo), np.where(up, hi, e)
    _, r, w = jac(0.5 * (lo + hi))
    st = np.column_stack([r * np.cos(th) - mu, r * np.sin(th), 0 * r, -w * np.sin(th), w * np.cos(th), 0 * r])
    out[ok] = st[ok]
    return out


def _event(model, kind, count=0):
    if kind == "periapsis":
        return apsis((-model.mu, 0.0, 0.0), direction=1, terminal=count)
    return section(1, 0.0, direction=1 if kind == "up" else -1, terminal=count)


def _events(model, kind, count=0):
    mu, ev = model.mu, [_event(model, kind, count)]
    for c, r in zip((-mu, 1 - mu), model.primary_radii_lu()):
        if r > 0:
            ev.append(range_event((c, 0.0, 0.0), r, direction=-1, terminal=1, name="surface"))
    ev.append(range_event((0.0, 0.0, 0.0), FAR, direction=1, terminal=1, name="far"))
    return ev


# ------------------------------------------------------------------ the map
@dataclass
class Map:
    model: CR3BP
    C: float
    kind: str
    seeds: np.ndarray                             # (m, 6)
    u: list = field(default_factory=list)         # one array per orbit
    v: list = field(default_factory=list)
    growth: np.ndarray | None = None              # see follow
    ended: np.ndarray | None = None               # 0 all crossings found, 1 hit a body, 2 stayed away from the section, 3 went farther than FAR

    @property
    def regular(self) -> np.ndarray:
        return (self.growth <= ORDERED) & (self.ended == 0)


def limits(model: CR3BP, C: float, kind: str):
    """Region of the section where the orbits start: ((u0, u1), (v0, v1))."""
    mu = model.mu
    L = model.lagrange_points()
    x1 = float(np.atleast_1d(L["L1"])[0])
    if kind == "periapsis":
        return (-180.0, 180.0), (0.25, 0.85)
    if kind == "up":
        x = np.linspace(-mu + 0.02, x1, 400)
    else:
        x = np.linspace(-1.0, -mu - 0.02, 400)
    top = _omega2(mu, x, 0.0) - C
    x = x[top > 0]
    return (float(x.min()), float(x.max())), (-1.6, 1.6)


def follow(model: CR3BP, kind: str, x0, crossings: int, *, t_max: float | None = None, tol=1e-11, growth=False):
    """Section points of the orbits that start at the states x0: lists u, v, t, and why each one ended (see Map.ended).
    The start itself is not among the points.

    With growth=True there is a fifth item: the exponent p of the growth |Φ| ~ tᵖ of the state transition matrix in the
    plane, fitted at STRETCHES moments. On an ordered orbit |Φ| grows in proportion to the time, so p is about 1; on a
    chaotic one it grows exponentially, and p is large. With fewer crossings there are fewer moments, two at least."""
    x0 = np.atleast_2d(np.asarray(x0, float))
    n = len(x0)
    if growth and crossings < 2:
        raise ValueError("growth=True needs two crossings or more")
    parts = np.diff(np.linspace(0, crossings, min(STRETCHES, crossings) + 1).astype(int)).tolist() if growth else [crossings]
    U, V, T = ([[] for _ in range(n)] for _ in range(3))
    end, plane = np.zeros(n, int), np.ix_(range(n), (0, 1, 3, 4), (0, 1, 3, 4))
    x, t, phi, alive = x0.copy(), np.zeros(n), np.tile(np.eye(6), (n, 1, 1)), np.arange(n)
    log_t, log_phi = [], []
    for part in parts:
        if not alive.size:
            break
        # a short step off the section first: whether a start on it counts as a crossing would depend on the rounding
        off = propagate_batch(model, x[alive], 0.0, OFF, stm=growth, rtol=tol, atol=tol)
        x[alive], t[alive] = off.xf, t[alive] + OFF
        if growth:
            phi[alive] = np.einsum("nij,njk->nik", off.stm, phi[alive])
        ev = _events(model, kind, part)
        b = propagate_batch(model, x[alive], 0.0, t_max or 14.0 * part, stm=growth, events=ev, max_events=part + 2,
                            rtol=tol, atol=tol, max_steps=3_000_000)
        go = np.zeros(alive.size, bool)
        for j, i in enumerate(alive):
            idx = b.ev_index[j, : b.nev[j]]
            k = idx == 0
            u, v = coordinates(model, kind, b.ev_x[j, : b.nev[j]][k])
            U[i].append(u)
            V[i].append(v)
            T[i].append(t[i] + b.ev_t[j, : b.nev[j]][k])
            if k.sum() >= part:
                go[j] = True
            else:
                end[i] = 2 if k.all() else (3 if idx[~k][0] == len(ev) - 1 else 1)
        x[alive], t[alive] = b.xf, t[alive] + b.tf
        if growth:
            phi[alive] = np.einsum("nij,njk->nik", b.stm, phi[alive])
            log_t.append(np.log(t))
            log_phi.append(np.log(np.linalg.norm(phi[plane], axis=(1, 2))))
        alive = alive[go]
    out = tuple([np.concatenate(q) if q else np.zeros(0) for q in Q] for Q in (U, V, T)) + (end,)
    if not growth:
        return out
    p, ok = np.full(n, np.inf), end == 0
    if ok.any():
        a, b = np.array(log_t)[:, ok], np.array(log_phi)[:, ok]
        a = a - a.mean(0)
        p[ok] = np.sum(a * b, axis=0) / np.sum(a * a, axis=0)
    return out + (p,)


def compute(model: CR3BP, C: float, kind: str = "periapsis", *, orbits: int = 90, crossings: int = 300, seed: int = 1, box=None) -> Map:
    """The map at Jacobi constant C from `orbits` orbits that start all over the section, or inside box ((u0, u1), (v0, v1)),
    each followed for `crossings` crossings."""
    (u0, u1), (v0, v1) = box or limits(model, C, kind)
    # a low-discrepancy set covers the region evenly without lining up with it (R2 sequence)
    g = 1.32471795724474602596
    n = np.arange(1, 40 * orbits + 1)
    U = u0 + (u1 - u0) * ((0.5 * seed + n / g) % 1.0)
    V = v0 + (v1 - v0) * ((0.5 * seed + n / g**2) % 1.0)
    x = state_at(model, kind, U, V, C)
    r1, r2 = model.primary_radii_lu()
    peri = np.hypot(x[:, 0] + model.mu, x[:, 1])
    moon = np.hypot(x[:, 0] - 1 + model.mu, x[:, 1])
    x = x[np.isfinite(x[:, 0]) & (peri > 1.05 * r1) & (moon > 1.05 * r2)][:orbits]
    out = Map(model, float(C), kind, x)
    out.u, out.v, out.times, out.ended, out.growth = follow(model, kind, x, crossings, tol=1e-10, growth=True)
    return out


# ------------------------------------------------------------------ resonant orbits
RESONANCES = ((2, 1), (3, 1), (4, 1), (3, 2), (5, 2), (4, 3))      # revolutions of the spacecraft : of the smaller body


def resonant_axis(model: CR3BP, p: int, q: int) -> float:
    """Semi-major axis [LU] of an ellipse with p revolutions while the smaller body makes q."""
    return ((1 - model.mu) * (q / p) ** 2) ** (1 / 3)


@dataclass
class ResonantOrbit:
    orbit: PeriodicOrbit
    p: int
    q: int
    nu: float                                     # half the trace of the map after one period: |ν| < 1 stable

    @property
    def stable(self) -> bool:
        return abs(self.nu) < 1.0

    @property
    def C(self) -> float:
        return self.orbit.jacobi


def _returns(model, X, p, q, apoapsis, tol):
    """For each state of X on an apsis: the p-th return to it (state and time), NaN where the orbit makes another number of
    revolutions or hits a body."""
    ev = [apsis((-model.mu, 0.0, 0.0), direction=-1 if apoapsis else 1), *_events(model, "periapsis")[1:]]
    T = 2 * np.pi * q
    out, time = np.full((len(X), 6), np.nan), np.full(len(X), np.nan)
    ok = np.flatnonzero(np.isfinite(X[:, 0]))
    if not ok.size:
        return out, time
    b = propagate_batch(model, X[ok], 0.0, 1.5 * T, events=ev, max_events=4 * p + 8, rtol=tol, atol=tol)
    for j, i in enumerate(ok):
        k = (b.ev_index[j, : b.nev[j]] == 0) & (b.ev_t[j, : b.nev[j]] > 1e-3)       # the start itself may count as a crossing
        t = b.ev_t[j, : b.nev[j]][k]
        if len(t) >= p and 0.6 * T < t[p - 1] < 1.4 * T:
            out[i], time[i] = b.ev_x[j, : b.nev[j]][k][p - 1], t[p - 1]
    return out, time


def resonant_orbits(model: CR3BP, C: float, p: int, q: int, *, width: float = 0.06, n: int = 61) -> list[ResonantOrbit]:
    """The symmetric p:q orbits of Jacobi constant C, the stable ones first.

    A symmetric orbit crosses the line of the two bodies at a right angle, at its closest or its farthest point. For each
    of the four cases the semi-major axis is searched near that of the resonance until the p-th return comes back to the line.
    The search uses `n` values of the axis, and a strongly unstable orbit between two of them can be missed. `correct_symmetric`
    computes such an orbit from an approximate state."""
    from scipy.optimize import brentq
    a0 = resonant_axis(model, p, q)
    found: list[ResonantOrbit] = []
    grid = a0 + np.linspace(-width, width, n)
    for apo in (False, True):
        for side in (0.0, 180.0):
            def miss(a, tol=1e-13):
                X = state_at(model, "periapsis", side, a, C, apoapsis=apo)
                back, _ = _returns(model, X, p, q, apo, tol)
                th = np.arctan2(back[:, 1], back[:, 0] + model.mu) - np.radians(side)
                return (th + np.pi) % (2 * np.pi) - np.pi
            f = miss(grid, 1e-10)
            for i in np.flatnonzero(f[:-1] * f[1:] < 0):
                if abs(f[i] - f[i + 1]) > 2.0:                     # the jump of the angle at 180°
                    continue
                try:
                    a = brentq(lambda a: float(miss(np.array([a]))[0]), grid[i], grid[i + 1], xtol=1e-15, rtol=1e-14)
                except ValueError:
                    continue
                x0 = state_at(model, "periapsis", side, a, C, apoapsis=apo)
                back, T = _returns(model, x0, p, q, apo, 1e-13)
                if not np.linalg.norm(back[0] - x0[0]) < 1e-6:
                    continue
                po = PeriodicOrbit(model, x0[0], float(T[0]), family=f"{p}:{q} resonant orbit", symmetry="xz")
                w = section_points(po, "periapsis")
                if len(w) != p or np.max(np.abs(w[:, 1] - a0)) > 2 * width:
                    continue                                       # another resonance, or an orbit about the smaller body
                if any(np.min(np.hypot(((w[0, 0] - o[:, 0] + 180) % 360 - 180) / 180, w[0, 1] - o[:, 1])) < 1e-3
                       for o in (section_points(o.orbit, "periapsis") for o in found)):
                    continue
                M = po.monodromy[np.ix_((0, 1, 3, 4), (0, 1, 3, 4))]
                found.append(ResonantOrbit(po, p, q, float(np.trace(M) - 2.0) / 2.0))
    return sorted(found, key=lambda o: (not o.stable, abs(o.nu)))


def section_points(orbit: PeriodicOrbit, kind: str):
    """(u, v) of the crossings of a periodic orbit with the section, once each."""
    s = propagate(orbit.model, orbit.x0, 0.0, 1.02 * orbit.period, events=[_event(orbit.model, kind)], rtol=1e-13, atol=1e-13)
    pts = []
    for e in s.events:
        w = np.array(coordinates(orbit.model, kind, np.asarray(e.x)))
        d = [np.hypot(((w[0] - o[0] + 180) % 360 - 180) / 360 if kind == "periapsis" else w[0] - o[0], w[1] - o[1]) for o in pts]
        if not d or min(d) > 1e-6:
            pts.append(w)
    return np.array(pts).reshape(-1, 2)


def manifold(res: ResonantOrbit, kind: str, *, n: int = 300, eps: float = 1e-4, extra: int = 6):
    """The unstable manifold of an unstable resonant orbit on the section: (u, v) of its points.

    The return map after one period is linearised at one crossing of the orbit; the starting points lie along the unstable
    direction between ε and λ ε, so that their images join up into one curve. The mirror image, (−u, v) for the closest
    points and (u, −v) for the line y = 0, is the stable manifold."""
    if res.stable:
        raise ValueError("a stable orbit has no manifolds")
    m, C = res.orbit.model, res.C
    w0 = section_points(res.orbit, kind)
    if not len(w0):
        raise ValueError("this orbit does not cross the section")
    k, w0 = len(w0), w0[0]
    scale = np.array([180.0, 0.5]) if kind == "periapsis" else np.array([1.0, 1.0])

    def back(z):                                                    # k-th return, in scaled coordinates about the orbit
        x = state_at(m, kind, *(w0 + np.atleast_2d(z) * scale).T, C)
        U, V, T, _ = follow(m, kind, x, k + 2, tol=1e-13)
        out = []
        for u, v, t in zip(U, V, T):
            j = int(np.argmin(np.abs(t - res.orbit.period)))
            du = u[j] - w0[0]
            out.append([((du + 180) % 360 - 180 if kind == "periapsis" else du) / scale[0], (v[j] - w0[1]) / scale[1]])
        return np.array(out)
    h = 1e-6
    d = back(np.array([[h, 0], [-h, 0], [0, h], [0, -h]]))
    J = np.column_stack([(d[0] - d[1]) / (2 * h), (d[2] - d[3]) / (2 * h)])
    lam, vec = np.linalg.eig(J)
    i = int(np.argmax(np.abs(lam)))
    L, e = float(np.real(lam[i])), np.real(vec[:, i])
    steps = int(min(80, np.ceil(np.log(1.0 / eps) / np.log(abs(L))) + extra))
    z = eps * abs(L) ** ((np.arange(n) + 0.5) / n)
    U, V = [], []
    for sign in (1, -1):
        x = state_at(m, kind, *(w0 + sign * z[:, None] * e * scale).T, C)
        u, v, _, _ = follow(m, kind, x[np.isfinite(x[:, 0])], k * steps)
        U += u
        V += v
    return np.concatenate(U), np.concatenate(V)


def mirror(kind: str, u, v):
    """The stable manifold from the unstable one: the motion is the same seen in a mirror, y to −y, with the time reversed."""
    return (-u, v) if kind == "periapsis" else (u, -v)
