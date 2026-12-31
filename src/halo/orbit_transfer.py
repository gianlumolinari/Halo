"""Transfers from a circular parking orbit to a periodic orbit of the three-body problem.

    from halo import cislunar, orbit_transfer as ot
    orbit = cislunar.get_catalog_orbit("NRHO L2 S 9:2")
    r = ot.direct(orbit, h_km=185.0, t_max_days=20.0)
    print(r[0].total_ms, r[0].days)
    f = ot.flyby(orbit, h_km=185.0, t_max_days=8.0)          # with a burn near the Moon

Every transfer is found backwards. It starts from a state on the orbit, or on
its stable manifold; the arrival burn is taken off its velocity, and the arc is
followed back in time to its periapsis at the home body. The transfer exists
when that periapsis has the radius of the parking orbit, because the departure
burn is then along the velocity.

`direct` takes the arrival burn along the velocity first, as Parker and Anderson
do (Low-Energy Lunar Trajectory Design, 2013, section 3.3), for every phase of
the orbit and every time spent on the manifold, and then frees its direction.
`flyby` adds a burn near the second body.

The model is the circular restricted three-body problem: no date, and the
inclination is counted from the orbit plane of the two bodies.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import constants as C
from .propagate import apsis, propagate, propagate_batch, range_event

DAY = 86400.0
Z = np.array([0.0, 0.0, 1.0])
STEPS = 20_000                       # an arc that needs more runs through the centre of a body

# orbits to reach: name -> (family of `cr3bp`, point, side of the plane, usual size [km])
TARGETS = {
    "earth-moon": {
        "NRHO in 9:2 resonance (south)": ("nrho", "L2", "S", None),
        "L2 halo (south)": ("halo", "L2", "S", 30_000.0),
        "L2 halo (north)": ("halo", "L2", "N", 30_000.0),
        "L1 halo (south)": ("halo", "L1", "S", 30_000.0),
        "L1 halo (north)": ("halo", "L1", "N", 30_000.0),
        "L1 Lyapunov": ("lyapunov", "L1", "", 30_000.0),
        "L2 Lyapunov": ("lyapunov", "L2", "", 30_000.0),
        "Distant retrograde": ("dro", "", "", 70_000.0),
    },
    "sun-earth": {
        "L1 halo (north)": ("halo", "L1", "N", 120_000.0),
        "L1 halo (south)": ("halo", "L1", "S", 120_000.0),
        "L2 halo (north)": ("halo", "L2", "N", 300_000.0),
        "L2 halo (south)": ("halo", "L2", "S", 300_000.0),
        "L1 Lyapunov": ("lyapunov", "L1", "", 600_000.0),
        "L2 Lyapunov": ("lyapunov", "L2", "", 600_000.0),
    },
}
SIZES = {"halo": ("Height |z|", "largest distance from the plane of the two bodies"),
         "lyapunov": ("Half width in y", "half the distance between the two ends of the orbit along y"),
         "dro": ("Distance on x", "distance from the second body where the orbit crosses the x axis")}


def orbit_size(orbit, kind) -> float:
    """The size [km] that names an orbit of a family: see SIZES."""
    m = orbit.model
    if kind == "dro":
        return abs(float(orbit.x0[0]) - (1.0 - m.mu)) * m.lstar
    X = orbit.states(1201).x
    if kind == "lyapunov":
        return float(np.ptp(X[:, 1])) / 2 * m.lstar
    return float(np.abs(X[:, 2]).max()) * m.lstar


def target_orbit(system: str, name: str, size_km: float | None = None):
    """An orbit of TARGETS with the wanted size: the first member of the family that has it, corrected to 0.1 km."""
    from . import cislunar, cr3bp
    from .models import CR3BP
    kind, L, side, usual = TARGETS[system][name]
    if kind == "nrho":
        return cislunar.get_catalog_orbit("NRHO L2 S 9:2")
    m, size = CR3BP.system(system), float(size_km or usual)
    if kind == "halo":
        hill = (m.mu / 3.0) ** (1.0 / 3.0)
        fam = cr3bp.halo_family(m, L, branch=side, n=120, z_kick=min(1e-3, 0.01 * hill))
        fix, k = "z", 2
    elif kind == "lyapunov":
        fam, fix, k = cr3bp.lyapunov_family(m, L, n=80), "x", 0
    else:
        fam, fix, k = cr3bp.continue_family(m, cr3bp.dro_seed(m, d_km=20_000.0), n=80), "x", 0
    sizes = [orbit_size(o, kind) for o in fam]
    at = next((i for i in range(len(sizes) - 1) if (sizes[i] - size) * (sizes[i + 1] - size) <= 0), None)
    if at is None:
        raise ValueError(f"The {name} family computed goes from {min(sizes):,.0f} to {max(sizes):,.0f} km: choose a size between them.")
    a, b, fa, fb = fam[at], fam[at + 1], sizes[at] - size, sizes[at + 1] - size
    for _ in range(12):                                          # secant steps along the family
        w = fa / (fa - fb) if fa != fb else 0.0
        o = cr3bp.correct_symmetric(m, a.x0 + w * (b.x0 - a.x0), (a.period + w * (b.period - a.period)) / 2, fix=fix, family=name)
        f = orbit_size(o, kind) - size
        if abs(f) < 0.1:
            break
        if f * fa > 0:
            a, fa = o, f
        else:
            b, fb = o, f
    return o


class Home:
    """The body the transfer leaves from: the planet of a planet-moon pair, the planet of a Sun-planet pair."""

    def __init__(self, model):
        p1, p2 = model.primaries
        self.model = model
        self.index = 1 if p1.upper() == "SUN" else 0
        self.name = (p2 if self.index else p1).upper()
        self.center = model.primary_positions()[self.index]
        self.radius = float(C.RADIUS[self.name])
        self.gm = float(C.GM[self.name])
        gm_all = model.lstar**3 / model.tstar**2
        self.gm_model = gm_all * (model.mu if self.index else 1.0 - model.mu)

    def relative(self, x):
        """Position and velocity from the body in axes that do not turn, in the units of the model.

        The body sits at c in the rotating frame, so it moves with z x c; the
        spacecraft moves with v + z x r. The difference is v + z x (r - c)."""
        x = np.asarray(x, float)
        r = x[..., :3] - self.center
        return r, x[..., 3:6] + np.cross(Z, r)

    def departure(self, r, v):
        """Burn [km/s] from the circular orbit of radius r [km] to the speed v [km/s] at the periapsis.

        In a Sun-Earth model the second body has the mass of the Earth and the
        Moon together. Close to the Earth only the Earth pulls, so the speed is
        changed to keep the energy v²/2 - GM/r of the arc."""
        v2 = v * v - 2.0 * (self.gm_model - self.gm) / r
        return np.sqrt(np.maximum(v2, 0.0)) - np.sqrt(self.gm / r)


@dataclass
class Transfer:
    """Burns, arcs and times of one transfer. Times count from departure."""
    orbit: object
    phase: float                    # where the orbit is reached, as a fraction of its period
    coast_days: float               # time on the stable manifold after the last burn
    side: int                       # branch of the manifold (+1, -1), 0 when the orbit is reached directly
    burns: list                     # dict(name, day, x, dv) with the state before the burn and dv [km/s] in the rotating axes
    arcs: list                      # states of every arc, forward in time (n, 6)
    times: list                     # their times [days]
    days: float
    inclination: float
    altitude: float                 # periapsis at the home body [km]
    flyby_altitude: float | None = None
    closest: float | None = None    # smallest distance from the surface of the second body [km]
    notes: dict = field(default_factory=dict)

    @property
    def dv_departure(self):
        return 1e3 * float(np.linalg.norm(self.burns[0]["dv"]))

    @property
    def dv_after(self):
        """All burns after the departure [m/s]."""
        return 1e3 * float(sum(np.linalg.norm(b["dv"]) for b in self.burns[1:]))

    @property
    def total_ms(self):
        return self.dv_departure + self.dv_after


class _Stable:
    """States on the orbit and on the two branches of its stable manifold, at any phase.

    A table holds the orbit and the direction of the manifold at 720 phases; a
    phase in between is reached from the nearest entry with the equations of
    motion and their state transition matrix."""
    N = 720

    def __init__(self, orbit, eps_km):
        from .cr3bp import manifold_directions
        self.orbit, self.m, self.eps = orbit, orbit.model, eps_km / orbit.model.lstar
        self.multiplier = float(np.max(np.abs(np.linalg.eigvals(orbit.monodromy))))
        self.hyperbolic = self.multiplier > 1.05
        t = np.arange(self.N) / self.N * orbit.period
        b = propagate_batch(self.m, np.tile(orbit.x0, (self.N, 1)), 0.0, t, stm=self.hyperbolic)
        self.x = b.xf.copy()
        self.x[0] = orbit.x0
        self.d = None
        if self.hyperbolic:
            p = b.stm.copy()
            p[0] = np.eye(6)
            d = np.einsum("nij,j->ni", p, manifold_directions(orbit)[2])
            d /= np.linalg.norm(d[:, :3], axis=1)[:, None]
            for i in range(1, self.N):                           # one side all along the orbit
                if d[i] @ d[i - 1] < 0:
                    d[i] = -d[i]
            self.d = d

    def states(self, s, side):
        """States at the phases s (fractions of the period); side 0 is the orbit itself."""
        s = np.mod(np.atleast_1d(np.asarray(s, float)), 1.0) * self.N
        k = np.rint(s).astype(int)
        dt = (s - k) * self.orbit.period / self.N
        k = k % self.N
        off = self.hyperbolic and np.any(side)
        x, d = self.x[k].copy(), self.d[k].copy() if off else None
        go = np.abs(dt) > 1e-14
        if go.any():
            b = propagate_batch(self.m, x[go], 0.0, dt[go], stm=bool(off))
            x[go] = b.xf
            if off:
                d[go] = np.einsum("nij,nj->ni", b.stm, d[go])
        if not off:
            return x
        d /= np.linalg.norm(d[:, :3], axis=1)[:, None]
        return x + (np.broadcast_to(side, k.shape) * self.eps)[:, None] * d


def _back(m, x, t):
    """States a time t [TU] earlier; t may differ from arc to arc."""
    t = np.broadcast_to(np.asarray(t, float), (len(x),))
    y = propagate_batch(m, x, 0.0, -np.maximum(t, 1e-12)).xf.copy()
    y[t <= 1e-12] = x[t <= 1e-12]
    return y


def _periapsis(home, x, t_max, tol=1e-12):
    """First periapsis at the home body going back in time: time before x [TU], radius, speed (both in units), state.

    Arcs that meet the second body on the way, or take longer than t_max, give nan."""
    m = home.model
    other = m.primary_positions()[1 - home.index]
    ev = [apsis(home.center, direction=-1, terminal=1),
          range_event(other, m.primary_radii_lu()[1 - home.index], direction=0, terminal=1)]
    b = propagate_batch(m, x, 0.0, -np.asarray(t_max, float), events=ev, max_events=2, rtol=tol, atol=tol, max_steps=STEPS)
    hit = (b.nev > 0) & (b.ev_index[:, 0] == 0)
    y = np.where(hit[:, None], b.ev_x[:, 0], np.nan)
    t = np.where(hit, -b.ev_t[:, 0], np.nan)
    r, v = home.relative(y)
    return t, np.linalg.norm(r, axis=1), np.linalg.norm(v, axis=1), y


def _tangential(home, x, rp, t_max, dv=(-0.3, 1.2), n=31, cancel=None):
    """Smallest burn along the velocity (in axes that do not turn) that puts the last periapsis before x at the radius rp.

    Returns the burn [units], positive when the spacecraft speeds up, and the time since the periapsis; nan without one."""
    m = home.model
    u = home.relative(x)[1]
    u = u / np.linalg.norm(u, axis=1)[:, None]
    grid = np.linspace(dv[0], dv[1], n) / m.vstar
    N = len(x)
    t_max = np.broadcast_to(np.asarray(t_max, float), (N,))

    def radius(d, who, tol=1e-9):
        y = x[who].copy()
        y[:, 3:] -= d[:, None] * u[who]
        t, r, _, _ = _periapsis(home, y, t_max[who], tol)
        return r - rp, t
    F = np.full((N, n), np.nan)
    for k in range(n):
        if cancel and cancel():
            return None
        F[:, k] = radius(np.full(N, grid[k]), np.arange(N))[0]
    with np.errstate(invalid="ignore"):
        change = F[:, :-1] * F[:, 1:] < 0
    size = np.where(change, np.abs(0.5 * (grid[:-1] + grid[1:])), np.inf)
    k = np.argmin(size, axis=1)
    who = np.nonzero(np.isfinite(size[np.arange(N), k]))[0]
    out_dv, out_t = np.full(N, np.nan), np.full(N, np.nan)
    if not len(who):
        return out_dv, out_t
    a, b = grid[k[who]].copy(), grid[k[who] + 1].copy()
    fa = F[who, k[who]].copy()
    t = np.full(len(who), np.nan)
    f = np.full(len(who), np.nan)
    for k in range(34):
        c = 0.5 * (a + b)
        f, t = radius(c, who, 1e-9 if k < 18 else 1e-12)
        same = np.sign(f) == np.sign(fa)
        a, b = np.where(same, c, a), np.where(same, b, c)
    ok = np.abs(f) < 1e-3 * rp                                   # a jump between two periapses is not a solution
    out_dv[who[ok]], out_t[who[ok]] = 0.5 * (a + b)[ok], t[ok]
    return out_dv, out_t


def scan(orbit, *, h_km=185.0, t_max_days=30.0, phases=60, step_days=None, eps_km=None, cancel=None):
    """Transfers with an arrival burn along the velocity, over the phase of the orbit and the time on its manifold.

    Returns flat arrays: phase, side, coast [days], burn on arrival and at departure [m/s], days in all."""
    m, home = orbit.model, Home(orbit.model)
    day = m.tstar / DAY
    eps_km = eps_km or (100.0 if home.index == 0 else 1000.0)
    step = step_days or t_max_days / 48.0
    st = _Stable(orbit, eps_km)
    s = np.arange(phases) / phases
    P, D, K, X = [s], [np.zeros(phases, int)], [np.zeros(phases)], [st.states(s, 0)]
    if st.hyperbolic:
        sides = np.repeat([1, -1], phases)
        both = np.tile(s, 2)
        x = st.states(both, sides)
        alive = np.ones(len(x), bool)
        ev = [range_event(c, r, direction=0, terminal=1) for c, r in zip(m.primary_positions(), m.primary_radii_lu())]
        for k in range(1, int(t_max_days / step)):
            b = propagate_batch(m, x, 0.0, -step / day, events=ev, max_events=1)
            x = b.xf.copy()
            alive &= b.nev == 0
            P.append(both[alive]), D.append(sides[alive]), K.append(np.full(alive.sum(), k * step)), X.append(x[alive])
    P, D, K, X = np.concatenate(P), np.concatenate(D), np.concatenate(K), np.vstack(X)
    return _along(home, P, D, K, X, h_km, t_max_days, eps_km, cancel)


def along_velocity(orbit, phase, coast_days, side, *, h_km=185.0, t_max_days=60.0, eps_km=None, n=31):
    """The same for given phases, times on the manifold and sides (arrays of one length); cases without a transfer are left out.
    `n` burns between -0.3 and 1.2 km/s are tried before the root is refined: two roots closer than one step are missed."""
    m, home = orbit.model, Home(orbit.model)
    eps_km = eps_km or (100.0 if home.index == 0 else 1000.0)
    P, K, D = np.broadcast_arrays(np.atleast_1d(np.asarray(phase, float)), coast_days, side)
    X = _back(m, _Stable(orbit, eps_km).states(P, D), K * DAY / m.tstar)
    return _along(home, P, D, K, X, h_km, t_max_days, eps_km, n=n)


def _along(home, P, D, K, X, h_km, t_max_days, eps_km, cancel=None, n=31):
    m = home.model
    day, t_max = m.tstar / DAY, t_max_days * DAY / m.tstar
    r = _tangential(home, X, (home.radius + h_km) / m.lstar, t_max - K / day, n=n, cancel=cancel)
    if r is None:
        return None
    dv, tb = r
    ok = np.isfinite(dv)
    P, D, K, X, dv, tb = (a[ok] for a in (P, D, K, X, dv, tb))
    u = home.relative(X)[1]
    u = u / np.linalg.norm(u, axis=1)[:, None]
    y = X.copy()
    y[:, 3:] -= dv[:, None] * u
    vp, p = _periapsis(home, y, t_max)[2:] if len(y) else (np.zeros(0), X)
    dep = home.departure(home.radius + h_km, vp * m.vstar)
    h = np.cross(*home.relative(p))
    return dict(phase=P, side=D, coast=K, arrival=np.abs(dv) * m.vstar * 1e3, departure=dep * 1e3,
                total=(np.abs(dv) * m.vstar + dep) * 1e3, days=tb * day + K,
                inclination=np.degrees(np.arccos(h[:, 2] / np.linalg.norm(h, axis=1))),
                dv=(dv[:, None] * u) * m.vstar, eps_km=eps_km)


def closest_on_manifold(orbit, side, *, t_max_days=300.0, eps_km=None, n=4000):
    """The point of one branch of the stable manifold closest to the home body: distance [km], speed [km/s] in axes that do not
    turn, inclination [deg], time to the orbit [days] and phase. `side` is +1 or -1."""
    m, home = orbit.model, Home(orbit.model)
    s = np.arange(n) / n
    x = _Stable(orbit, eps_km or (100.0 if home.index == 0 else 1000.0)).states(s, side)
    b = propagate_batch(m, x, 0.0, -t_max_days * DAY / m.tstar, events=[apsis(home.center, direction=-1, terminal=False)], max_events=8,
                        max_steps=STEPS)
    r, v = home.relative(b.ev_x)
    d = np.where(np.arange(8) < b.nev[:, None], np.linalg.norm(r, axis=2), np.inf)
    i, k = np.unravel_index(int(np.argmin(d)), d.shape)
    if not np.isfinite(d[i, k]):
        return dict(distance=np.inf, speed=np.nan, inclination=np.nan, days=np.nan, phase=np.nan)
    h = np.cross(r[i, k], v[i, k])
    return dict(distance=float(d[i, k]) * m.lstar, speed=float(np.linalg.norm(v[i, k])) * m.vstar,
                inclination=float(np.degrees(np.arccos(h[2] / np.linalg.norm(h)))), days=float(-b.ev_t[i, k]) * m.tstar / DAY, phase=float(s[i]))


def _optimise(fun, z0, *, lower=None, step=1e-7, rounds=6, inner=30, tol=1e-6, give_up=np.inf):
    """Minimise under constraints (SLSQP). fun(Z) takes the rows of Z together and returns
    the cost (n,), the equalities (n, a) and the inequalities (n, b), which must be >= 0.
    Derivatives are central differences, all propagated in one call.

    The equalities change a thousand times faster along some directions than
    along others. Each round therefore starts with new unknowns w, z = z0 + T w:
    along the right singular vectors of the equality Jacobian, divided by the
    singular values above one. A start that still costs more than `give_up`
    after two rounds is left. The equalities are met by Newton steps at the end."""
    from scipy.optimize import minimize
    n = len(z0)
    lo = np.full(n, -np.inf) if lower is None else np.asarray(lower, float)
    edge = np.nonzero(np.isfinite(lo))[0]
    kept = {}

    def at(z):
        key = z.tobytes()
        if key not in kept:
            if len(kept) > 4:
                kept.clear()
            Z = np.vstack([z, z + step * np.eye(n), z - step * np.eye(n)])
            f, e, g = (np.where(np.isfinite(a), a, 1e3) for a in fun(Z))
            d = lambda a: (a[1:n + 1] - a[n + 1:]).T / (2 * step)            # noqa: E731
            kept[key] = (f[0], d(f), e[0], np.atleast_2d(d(e)), np.r_[g[0], z[edge] - lo[edge]],
                         np.vstack([np.atleast_2d(d(g)), np.eye(n)[edge]]))
        return kept[key]
    z, f_old = np.asarray(z0, float), np.inf
    for k in range(rounds):
        a = at(z)
        if not np.isfinite(a[0]) or a[0] >= 1e3:
            return z, np.inf, False
        _, sv, Vt = np.linalg.svd(a[3])
        scale = np.ones(n)
        scale[:len(sv)] = np.maximum(sv, 1.0)
        T, base = Vt.T / scale, z.copy()
        cons = [dict(type="eq", fun=lambda w: at(base + T @ w)[2], jac=lambda w: at(base + T @ w)[3] @ T),
                dict(type="ineq", fun=lambda w: at(base + T @ w)[4], jac=lambda w: at(base + T @ w)[5] @ T)]
        r = minimize(lambda w: at(base + T @ w)[0], np.zeros(n), jac=lambda w: at(base + T @ w)[1] @ T, method="SLSQP",
                     constraints=cons, options=dict(maxiter=inner, ftol=tol / 10))
        if not np.all(np.isfinite(r.x)):
            break
        z = base + T @ r.x
        f, _, e, _, g, _ = at(z)
        if abs(f_old - f) < tol and np.all(np.abs(e) < 1e-4) and np.all(g > -1e-5):
            break
        if k > 0 and f > give_up:
            return z, float(f), False
        f_old = f
    for _ in range(4):
        _, _, e, J, _, _ = at(z)
        if not np.all(np.isfinite(e)) or np.max(np.abs(e)) < 1e-8 or np.max(np.abs(e)) > 0.1:
            break
        z = z - np.linalg.pinv(J) @ e
    f, _, e, _, g, _ = at(z)
    return z, float(f), bool(np.all(np.abs(e) < 1e-6) and np.all(g > -1e-3))


def _size(v):
    """|v|, rounded off below 1 mm/s so that a burn can vanish."""
    return np.sqrt(np.sum(v * v, axis=-1) + 1e-12)


def _path(m, x, t0, t1, n):
    """States from t0 to t1 [TU] along the arc through x at t0, in the order of increasing time."""
    t = np.linspace(t0, t1, n)
    X = propagate(m, x, t0, t1, t_eval=t).x if abs(t1 - t0) > 1e-12 else np.tile(x, (n, 1))
    return (t, X) if t1 >= t0 else (t[::-1], X[::-1])


def _inclination(home, x):
    r, v = home.relative(x)
    h = np.cross(r, v)
    return float(np.degrees(np.arccos(h[2] / np.linalg.norm(h))))


def _finish(orbit, home, st, h_km, s, side, coast, dv, before=None):
    """Transfer from its numbers, propagated once more. `before` = dict(t, dv): a burn at a time t [TU] before the arrival burn."""
    m, V, day = orbit.model, orbit.model.vstar, orbit.model.tstar / DAY
    seed = st.states([s], side)[0]
    legs, burns = [], []
    x = seed
    if coast > 0:
        t, X = _path(m, seed, 0.0, -coast / day, 400)
        legs.append((t, X, "on the stable manifold"))
        x = X[0]
    t_now = -coast / day
    y = x.copy()
    y[3:] -= np.asarray(dv) / V
    burns.append(dict(name="Arrival" if coast == 0 else "Onto the manifold", t=t_now, x=y, dv=np.asarray(dv, float)))
    if before is not None:
        t, X = _path(m, y, t_now, t_now - before["t"], 500)
        legs.append((t, X, "after the flyby"))
        t_now -= before["t"]
        y = X[0].copy()
        y[3:] -= np.asarray(before["dv"]) / V
        burns.append(dict(name="Flyby", t=t_now, x=y, dv=np.asarray(before["dv"], float)))
    tb = float(_periapsis(home, y[None], 60.0 / day)[0][0])
    t, X = _path(m, y, t_now, t_now - tb, 700)
    legs.append((t, X, "from the parking orbit"))
    p = X[0]
    r, v = home.relative(p)
    rk, vk = float(np.linalg.norm(r)) * m.lstar, float(np.linalg.norm(v)) * V
    dep = float(home.departure(rk, vk))
    q = p.copy()
    q[3:] -= dep / V * v / np.linalg.norm(v)
    burns.append(dict(name="Departure", t=t_now - tb, x=q, dv=dep * v / np.linalg.norm(v)))
    t0 = t_now - tb
    legs, burns = legs[::-1], burns[::-1]
    for b in burns:
        b["day"] = (b.pop("t") - t0) * day
    other = m.primary_positions()[1 - home.index]
    R2 = m.primary_radii_km()[1 - home.index]
    d2 = min(float(np.min(np.linalg.norm(X[:, :3] - other, axis=1))) for _, X, _ in legs) * m.lstar - R2
    fb = next((float(np.linalg.norm(b["x"][:3] - other)) * m.lstar - R2 for b in burns if b["name"] == "Flyby"), None)
    return Transfer(orbit, float(s) % 1.0, float(coast), int(side), burns, [X for _, X, _ in legs], [(t - t0) * day for t, _, _ in legs],
                    -t0 * day, _inclination(home, p), rk - home.radius, fb, d2,
                    dict(legs=[n for _, _, n in legs], h_km=h_km, eps_km=st.eps * m.lstar, multiplier=st.multiplier,
                         on_orbit=st.states([s], 0)[0], reached=seed))


def front(days, total, gain=5.0):
    """Indices of the transfers worth their time, by increasing time: each saves at least `gain` m/s on all the faster ones.
    The cheapest of all is always the last one."""
    out, best = [], np.inf
    for i in np.lexsort((total, days)):
        if total[i] < best - gain:
            out.append(int(i))
            best = total[i]
    if out:
        i = int(np.argmin(total))
        if total[i] < best:
            out[-1] = i
    return out


def direct(orbit, *, h_km=185.0, t_max_days=30.0, n=6, eps_km=None, grid=None, progress=None, cancel=None):
    """Transfers with one burn on arrival, on the orbit itself or on its stable manifold.

    The best ones of `scan` start an optimisation of the phase, the time on the
    manifold and the three components of the burn. Returned by increasing
    flight time; each is cheaper than all the faster ones."""
    m, home = orbit.model, Home(orbit.model)
    day, V = m.tstar / DAY, m.vstar
    g = grid or scan(orbit, h_km=h_km, t_max_days=t_max_days, eps_km=eps_km, cancel=cancel)
    if g is None or not len(g["total"]):
        return []
    st = _Stable(orbit, g["eps_km"])
    rk = home.radius + h_km
    starts, last = [], -np.inf
    edges = np.linspace(g["days"].min(), t_max_days, 2 * n + 1)[1:]
    for e in edges:                                              # the cheapest within each limit of the flight time
        i = int(np.argmin(np.where(g["days"] <= e, g["total"], np.inf)))
        if i != last:
            starts.append((i, e))
            last = i
    out = []
    for j, (i, limit) in enumerate(starts):
        if cancel and cancel():
            return None
        if progress:
            progress(f"improving transfer {j + 1} of {len(starts)}")
        side = int(g["side"][i])

        def fun(Z):
            s, c, dv = Z[:, 0], (Z[:, 1] * 10.0 if side else np.zeros(len(Z))), Z[:, 2:5]
            x = _back(m, st.states(s, side), np.maximum(c, 0.0) / day)
            x[:, 3:] -= dv / V
            t, r, v, _ = _periapsis(home, x, 60.0 / day)
            f = home.departure(rk, v * V) + _size(dv)
            return f, ((r * m.lstar - rk) / 1000.0)[:, None], ((limit - c - t * day) / 10.0)[:, None]
        z0 = np.r_[g["phase"][i], g["coast"][i] / 10.0, g["dv"][i]]
        z, f, ok = _optimise(fun, z0, lower=[-np.inf, 0.0] + [-np.inf] * 3)
        if ok and f < g["total"][i] / 1e3 + 1e-3:
            out.append(_finish(orbit, home, st, h_km, z[0], side, max(z[1], 0.0) * 10.0 if side else 0.0, z[2:5]))
    keep = front(np.array([round(t.days, 2) for t in out]), np.array([round(t.total_ms, 1) for t in out]))
    return [out[i] for i in keep]


def _flyby_starts(orbit, home, rk, h_moon, t_max, count, seed, cancel):
    """Initial guesses for `flyby`: random states close to the second body, followed back to
    the home body and forward to the orbit, joined where the positions nearly agree."""
    from scipy.spatial import cKDTree
    m = orbit.model
    V, L, day = m.vstar, m.lstar, m.tstar / DAY
    k = 1 - home.index
    body, R2 = m.primary_positions()[k], m.primary_radii_km()[k]
    gm2 = m.lstar**3 / m.tstar**2 * (m.mu if k else 1.0 - m.mu)
    rng = np.random.default_rng(seed)

    def unit(n):
        w = rng.normal(size=(n, 3))
        return w / np.linalg.norm(w, axis=1)[:, None]
    # states at the closest approach: radius, direction, direction of the velocity across it, speed at infinity
    n = 60_000
    e = unit(n)
    r = R2 + h_moon + 6000.0 * rng.random(n) ** 2
    q = np.cross(e, unit(n))
    q /= np.linalg.norm(q, axis=1)[:, None]
    v = np.sqrt(rng.uniform(0.6, 1.3, n) ** 2 + 2.0 * gm2 / r)
    x = np.hstack([body + e * r[:, None] / L, v[:, None] * q / V - np.cross(Z, e * r[:, None] / L)])
    tb, rp, vp, _ = _periapsis(home, x, min(8.0 / day, t_max), 1e-9)
    ok = np.isfinite(rp) & (np.abs(rp * L - rk) < 60_000.0)
    x, tb = x[ok], tb[ok]
    if not len(x) or (cancel and cancel()):
        return []
    # onward: a burn along the velocity, then the orbit
    burns = np.arange(0.0, 0.46, 0.05)
    times = np.linspace(0.5, min(t_max * day - 2.5, 8.0), 24) / day
    ph = np.arange(400) / 400
    st = orbit.states(401).x[:-1]
    tree = cKDTree(st[:, :3] * L)
    ev = [range_event(body, R2 / L, terminal=1)]
    y0 = np.repeat(x, len(burns), axis=0)
    u = home.relative(y0)[1] - np.cross(Z, body - home.center)   # velocity from the second body, axes that do not turn
    u /= np.linalg.norm(u, axis=1)[:, None]
    b = np.tile(burns, len(x))
    y = y0.copy()
    y[:, 3:] -= (b / V)[:, None] * u
    src = np.repeat(np.arange(len(x)), len(burns))
    found = []
    t0 = 0.0
    alive = np.ones(len(y), bool)
    for t in times:
        if cancel and cancel():
            return []
        w = propagate_batch(m, y, 0.0, t - t0, events=ev, max_events=1, rtol=1e-9, atol=1e-9)
        y, t0 = w.xf.copy(), t
        alive &= w.nev == 0
        gap, j = tree.query(y[:, :3] * L)
        dv = np.linalg.norm(y[:, 3:] - st[j, 3:], axis=1) * V
        good = alive & (gap < 12_000.0) & (tb[src] + t < t_max)
        for i in np.nonzero(good)[0]:
            found.append((b[i] + dv[i] + gap[i] / 40_000.0, src[i], b[i], t, ph[j[i]], (tb[src[i]] + t) * day))
    found.sort(key=lambda a: a[0])
    out = []
    for c, i, b_, t, s, d in found:                              # different ones only
        z = np.r_[x[i], -b_ * _direction(home, body, x[i]), t, s]
        if all(np.linalg.norm((x[i, :3] - a[0][:3]) * L) > 1500.0 or abs(t - a[0][9]) * day > 0.7
               or abs((s - a[0][10] + 0.5) % 1.0 - 0.5) > 0.08 for a in out):
            out.append((z, c, d))
        if len(out) == count:
            break
    return out


def _low_point(x, body, gm):
    """Closest approach to the second body of the two-body arc through x, all in units of the model."""
    r = x[:, :3] - body
    v = x[:, 3:6] + np.cross(Z, r)
    h2 = np.sum(np.cross(r, v) ** 2, axis=1)
    energy = 0.5 * np.sum(v * v, axis=1) - gm / np.linalg.norm(r, axis=1)
    return h2 / gm / (1.0 + np.sqrt(np.maximum(1.0 + 2.0 * energy * h2 / gm**2, 0.0)))


def _direction(home, body, x):
    """Direction of the velocity seen from the second body, in axes that do not turn."""
    u = x[3:6] + np.cross(Z, x[:3] - body)
    return u / np.linalg.norm(u)


def flyby(orbit, *, h_km=185.0, t_max_days=8.0, h_flyby_km=100.0, inclination=None, count=16, step_days=0.5,
          seed=1, faster=True, progress=None, cancel=None):
    """Transfers with a burn close to the second body and a burn on arrival.

    Unknowns: the state at the flyby (6), the burn there (3), the time from it
    to the orbit and the phase of arrival. Conditions: the path back in time
    has its periapsis on the parking orbit, the path forward meets the orbit,
    the flyby stays above `h_flyby_km`, the whole takes at most `t_max_days`.
    The sum of the three burns is made smallest from `count` initial guesses.
    With `faster`, the best one is then followed to shorter flight times.
    `inclination` [deg] of the parking orbit against the plane of the two
    bodies; None leaves it free."""
    m, home = orbit.model, Home(orbit.model)
    day, V, L = m.tstar / DAY, m.vstar, m.lstar
    k = 1 - home.index
    body, R2 = m.primary_positions()[k], m.primary_radii_km()[k]
    gm2 = m.mu if k else 1.0 - m.mu
    rk = home.radius + h_km
    st = _Stable(orbit, 1.0)
    # variables of similar size: positions in 10 000 km from the body, speeds in km/s, time in days / 5, phase
    pack = lambda z: np.r_[(z[:3] - body) * L / 1e4, z[3:6] * V, z[6:9], z[9] * day / 5.0, z[10]]    # noqa: E731

    def parts(Z):
        x = np.hstack([Z[:, :3] * 1e4 / L + body, Z[:, 3:6] / V])
        y = x.copy()
        y[:, 3:] += Z[:, 6:9] / V
        t = np.clip(Z[:, 9] * 5.0 / day, 1e-3, None)
        return x, y, t, Z[:, 10]

    def fun(Z):
        x, y, t, s = parts(Z)
        tb, rp, vp, p = _periapsis(home, x, 20.0 / day)
        end = propagate_batch(m, y, 0.0, t, max_steps=STEPS).xf
        goal = st.states(s, 0)
        f = home.departure(rk, vp * V) + _size(Z[:, 6:9]) + _size((goal[:, 3:] - end[:, 3:]) * V)
        eq = [(rp * L - rk) / 1000.0] + [(goal[:, i] - end[:, i]) * L / 1000.0 for i in range(3)]
        if inclination is not None:
            a, b = home.relative(p)
            h = np.cross(a, b)
            eq.append(h[:, 2] / np.linalg.norm(h, axis=1) - np.cos(np.radians(inclination)))
        # lowest point of the conics about the second body before and after the burn: h²/(GM (1 + e))
        low = [(_low_point(x_, body, gm2) * L - R2 - h_flyby_km) / 1000.0 for x_ in (x, y)]
        return f, np.stack(eq, axis=1), np.stack(low + [(t_limit - (tb + t) * day) / 10.0], axis=1)

    def solve(z0, limit, give_up=np.inf):
        nonlocal t_limit
        t_limit = limit
        z, f, ok = _optimise(fun, z0, give_up=give_up)
        if not ok:
            return None
        x, y, t, s = parts(z[None])
        end = propagate(m, y[0], 0.0, t[0]).xf
        goal = st.states(s, 0)[0]
        q = _finish(orbit, home, st, h_km, z[10], 0, 0.0, (goal[3:] - end[3:]) * V, before=dict(t=float(t[0]), dv=z[6:9]))
        return (z, q) if q.closest > h_flyby_km - 20.0 else None
    t_limit = t_max_days
    found = []
    say = progress or (lambda *_: None)
    say("paths past the second body")
    starts = _flyby_starts(orbit, home, rk, h_flyby_km, t_max_days / day, count, seed, cancel)
    for j, (z0, _, _) in enumerate(starts):
        if cancel and cancel():
            return None
        say(f"improving path {j + 1} of {len(starts)}")
        a = solve(pack(z0), t_max_days, give_up=min((a[1].total_ms for a in found), default=np.inf) / 1e3 + 0.15)
        if a:
            found.append(a)
    if not found:
        return []
    found.sort(key=lambda a: a[1].total_ms)
    for _ in range(3):                                           # the bottom of the valley is flat: go on from the best one
        a = solve(found[0][0], t_max_days)
        if a is None or a[1].total_ms > found[0][1].total_ms - 0.1:
            break
        found.insert(0, a)
    # shorter flights, each from the one before
    z, q = found[0]
    out = [a[1] for a in found]
    base = q.total_ms
    limit, step = q.days, step_days
    while faster and q.total_ms < base + 400.0 and limit > 2.5 and step > step_days / 5.0:
        if cancel and cancel():
            return None
        say(f"shorter flights: {limit - step:.1f} days")
        a = solve(z, limit - step)
        if a is None or a[1].total_ms > q.total_ms + 200.0:      # lost: a smaller step
            step *= 0.5
            continue
        z, q = a
        limit -= step
        out.append(q)
    keep = front(np.array([round(a.days, 2) for a in out]), np.array([round(a.total_ms, 1) for a in out]))
    return [out[i] for i in keep]


def search(system="earth-moon", target="NRHO in 9:2 resonance (south)", size_km=None, *, x0=None, period=None, route="direct",
           h_km=185.0, t_max_days=20.0, h_flyby_km=100.0, inclination=None, progress=None, cancel=None):
    """Orbit, scan and transfers in one call, for the page of the app: see `target_orbit`, `scan`, `direct` and `flyby`.

    With `x0` and `period` (units of the model) the orbit is the one given. `route` is "direct" or "flyby"."""
    from .cr3bp import PeriodicOrbit
    from .models import CR3BP
    say = progress or (lambda *_: None)
    say("the orbit to reach")
    orbit = target_orbit(system, target, size_km) if x0 is None else PeriodicOrbit(CR3BP.system(system), np.asarray(x0, float), float(period))
    grid = None
    if route == "flyby":
        out = flyby(orbit, h_km=h_km, t_max_days=t_max_days, h_flyby_km=h_flyby_km, inclination=inclination, progress=progress, cancel=cancel)
    else:
        say("arrival burns along the velocity")
        grid = scan(orbit, h_km=h_km, t_max_days=t_max_days, cancel=cancel)
        out = None if grid is None else direct(orbit, h_km=h_km, t_max_days=t_max_days, grid=grid, progress=progress, cancel=cancel)
    return dict(system=system, target=target if x0 is None else "orbit from Periodic orbits", orbit=orbit, route=route, h_km=h_km,
                t_max_days=t_max_days, scan=grid, transfers=out)
