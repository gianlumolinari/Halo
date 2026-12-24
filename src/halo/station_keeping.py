"""What it costs to stay on a periodic orbit: many simulated flights with navigation and burn errors.

    from halo import station_keeping as SK
    from halo.cislunar import get_catalog_orbit
    r = SK.simulate(get_catalog_orbit("NRHO L2 S 9:2"), look_ahead=6.5, position_km=0.33, velocity_cms=0.33)
    print(r["mean"], r["p95"])                      # m/s per year

The control is x-axis crossing control, as in Muralidharan, Stretching directions in cislunar space: stationkeeping and
an application to transfer trajectory design (PhD thesis, Purdue University, 2021), chapter 5. An orbit that is symmetric about the xz plane crosses it at a right angle, so the
velocity along x is zero there. Each burn is the smallest one that makes it zero again at a crossing some revolutions ahead.
"""
from __future__ import annotations

import numpy as np

from .constants import RADIUS
from .propagate import propagate, propagate_batch, range_event, section

DAY, YEAR = 86400.0, 365.25 * 86400.0
TOL = 1e-10                                                      # integration tolerance
LOOK_AHEAD = tuple(0.5 * k for k in range(1, 14))


def start(orbit) -> np.ndarray:
    """State where the orbit crosses the xz plane at a right angle, on the side far from the smaller body."""
    m, T = orbit.model, orbit.period
    b = propagate_batch(m, orbit.x0[None], 0.0, 1.01 * T, events=[section(1, 0.0)], max_events=16)
    X = np.vstack([orbit.x0[None], b.ev_x[0, :b.nev[0]]]) if abs(orbit.x0[1]) < 1e-9 else b.ev_x[0, :b.nev[0]]
    X = X[np.abs(X[:, [3, 5]]).max(axis=1) < 1e-6] if len(X) else X
    if not len(X):
        raise ValueError("this orbit does not cross the xz plane at a right angle, which the control needs")
    s = X[int(np.argmax(np.linalg.norm(X[:, :3] - [1.0 - m.mu, 0.0, 0.0], axis=1)))].copy()
    s[[1, 3, 5]] = 0.0
    return s


def _growth(orbit) -> float:
    """How many times larger an error is after one revolution, in the worst direction that lasts."""
    return max(float(np.abs(orbit.eig()[0]).max()), 1.001)


def suggested_burns(orbit) -> int:
    """Burns per revolution: one where errors grow slowly, one at each crossing of the xz plane otherwise."""
    return 1 if _growth(orbit) < 30.0 else 2


def suggested_look_ahead(orbit) -> float:
    """Revolutions ahead to aim: as long as errors grow less than 1000 times, at least one, at most 6.5."""
    return float(np.clip(np.floor(2.0 * np.log(1e3) / np.log(_growth(orbit))) / 2.0, 1.0, 6.5))


def _hit(model, x, ahead, direction, T):
    """Time of the crossing of the xz plane closest to `ahead`, for each state (NaN where there is none)."""
    b = propagate_batch(model, x, 0.0, ahead + 0.2 * T, events=[section(1, 0.0, direction)], max_events=40, max_steps=20_000, rtol=TOL, atol=TOL)
    t = np.where(b.ev_index == 0, b.ev_t, np.nan)
    d = np.where(np.isfinite(t), np.abs(t - ahead), np.inf)
    k = np.argmin(d, axis=1)
    i = np.arange(len(x))
    return np.where(d[i, k] < 0.2 * T, t[i, k], np.nan)


def aim(model, x, ahead, direction, T, *, before=(), stepwise=False, tol_ms=1e-3, rounds=12):
    """The smallest burn from each state that gives no velocity along x at the crossing near the time `ahead`.

    Newton's method: with a the derivative of that velocity with respect to the burn, the step is -a (velocity) / (a.a);
    Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), equations 6.1 to 6.5. Where it fails, or for all states with
    `stepwise`, the burn is found for the crossings `before` first, [(time, direction)], each result being the start for the
    next one: far ahead on a very unstable orbit there are other, much larger burns that Newton's method can end on.
    Returns (burns, True where it worked, trace of the first state)."""
    if stepwise and before:
        dv, ok, trace = np.zeros((len(x), 3)), np.zeros(len(x), bool), []
    else:
        dv, ok, trace = _newton(model, x, np.zeros((len(x), 3)), ahead, direction, T, tol_ms, rounds)
    i = np.nonzero(~ok)[0]
    if len(i) and before:
        seed, good = np.zeros((len(i), 3)), np.ones(len(i), bool)
        for t, side in (*before, (ahead, direction)):
            j = np.nonzero(good)[0]
            if not len(j):
                break
            seed[j], good[j], tr = _newton(model, x[i[j]], seed[j], t, side, T, tol_ms, rounds)
            if i[0] == 0 and j[0] == 0:
                trace = tr
        dv[i[good]], ok[i[good]] = seed[good], True
    return dv, ok, trace


def _newton(model, x, dv, ahead, direction, T, tol_ms, rounds):
    dv, ok, trace = dv.copy(), np.zeros(len(x), bool), []
    y = x.copy()
    y[:, 3:] += dv
    tc = _hit(model, y, ahead, direction, T)
    live = np.isfinite(tc)
    for _ in range(rounds):
        i = np.nonzero(live)[0]
        if not len(i):
            break
        y = x[i].copy()
        y[:, 3:] += dv[i]
        q = propagate_batch(model, y, 0.0, tc[i], stm=True, max_steps=20_000, rtol=TOL, atol=TOL)
        acc = np.array([model.f(0.0, s)[3] for s in q.xf])
        vy = q.xf[:, 4]
        late = -q.xf[:, 1] / vy                                  # from the end of the arc to the plane
        miss = q.xf[:, 3] + acc * late
        a = q.stm[:, 3, 3:] - (acc / vy)[:, None] * q.stm[:, 1, 3:]
        step = -miss[:, None] * a / np.sum(a * a, axis=1)[:, None]
        if i[0] == 0:
            trace.append(dict(miss=float(miss[0]), a=a[0].copy(), stm=q.stm[0].copy(), end=q.xf[0].copy(), acc=float(acc[0]), time=float(tc[0]),
                              step=step[0].copy(), dv=dv[0].copy()))
        good = np.isfinite(miss) & (np.abs(late) < 0.1 * T)
        done = good & (np.abs(miss) * model.vstar * 1e3 < tol_ms) & (np.abs(late) < 1e-6)
        ok[i[done]] = True
        move = good & ~done
        dv[i[move]] += step[move]
        tc[i[move]] += late[move] + np.einsum("ij,ij->i", -q.stm[move, 1, 3:] / vy[move, None], step[move])
        live[i[~move]] = False
    return dv, ok, trace


def simulate(orbit, *, look_ahead=None, burns_per_rev=None, position_km=1.0, velocity_cms=1.0, burn_percent=1.0, burn_cms=0.0, smallest_cms=0.0,
             days=None, trials=100, estimated=True, limit_km=None, seed=0, progress=None, cancel=None) -> dict:
    """Cost of staying on `orbit`, in m/s per year.

    All errors are standard deviations of each component: `position_km` and `velocity_cms` of the navigation, `burn_percent` of the
    size of a burn and `burn_cms` of any burn. A burn smaller than `smallest_cms` is not made. `look_ahead` is in revolutions, in
    steps of one half; the burns are evenly spaced in time, the first at the crossing of `start`. `days` is one year, or ten
    revolutions where these take longer: the first burns are small, because errors have not grown yet.

    With `estimated` (as in flight) a burn is computed from an estimate, the true state plus the navigation error. Without it,
    the error is added to the true state, which the burn then knows: this is how the published study counts.

    A trial has failed when it ends on a body, when no burn reaches the crossing, or `limit_km` away from the orbit. Its cost is
    not in the averages."""
    m, T = orbit.model, orbit.period
    L, V = m.lstar, m.vstar * 1e5                                # km, cm/s
    look_ahead = suggested_look_ahead(orbit) if look_ahead is None else look_ahead
    burns_per_rev = suggested_burns(orbit) if burns_per_rev is None else int(burns_per_rev)
    N = int(round(2 * look_ahead))
    if N < 1 or abs(2 * look_ahead - N) > 1e-9:
        raise ValueError("look_ahead is a multiple of one half revolution")
    x0 = start(orbit)
    days = max(365.25, 10.0 * T * m.tstar / DAY) if days is None else days
    k = max(2, int(round(days * DAY / (T * m.tstar) * burns_per_rev)))
    path = propagate(m, x0, 0.0, T, t_eval=np.linspace(0.0, T, 2001)).x[:, :3]
    size = float(np.ptp(path, axis=0).max()) * L
    limit = float(limit_km) if limit_km else max(10_000.0, 0.1 * size)
    stepwise = _growth(orbit) ** (N / 2) > 300.0
    sides = [float(np.sign(x0[4])), float(np.sign(propagate(m, x0, 0.0, T / 2).xf[4]))]
    dt = T / burns_per_rev
    walls = [range_event(center=c, radius=RADIUS.get(b.replace("_BARYCENTER", ""), 0.0) / L, direction=-1, terminal=1)
             for b, c in zip(m.primaries, m.primary_positions()) if RADIUS.get(b.replace("_BARYCENTER", ""), 0.0) > 0]
    rng = np.random.default_rng(seed)

    def noise(km, cms):
        return np.hstack([rng.normal(0.0, km / L, (trials, 3)), rng.normal(0.0, cms / V, (trials, 3))])
    x = np.tile(x0, (trials, 1)) + noise(position_km, velocity_cms)
    alive = np.ones(trials, bool)
    burns, off = np.zeros((k, trials)), np.full((k, trials), np.nan)
    vectors, times, first = np.zeros((k, 3)), np.arange(k) * dt, None
    for j in range(k):
        e = noise(position_km, velocity_cms)
        if not estimated:
            x, e = x + (e if j else 0.0), 0.0 * e
        i = np.nonzero(alive)[0]
        phase = (j % burns_per_rev) / burns_per_rev
        target = int(np.floor(2 * phase + 1e-9)) + N             # number of the crossing, from the start of this revolution
        known = x[i] + e[i]
        near = int(np.floor(2 * phase + 1e-9)) + 1               # the first crossing after the burn
        stops = [((q / 2 - phase) * T, int(sides[q % 2])) for q in range(near, target + 1)]
        dv, ok, trace = aim(m, known, *stops[-1], T, before=stops[:-1], stepwise=stepwise)
        if j == 0:
            first = dict(true=x[0].copy(), known=known[0].copy(), dv=dv[0].copy(), trace=trace, ahead=(target / 2 - phase) * T)
        big = np.linalg.norm(dv, axis=1) * V
        dv[big < smallest_cms] = 0.0
        made = np.linalg.norm(dv, axis=1) > 0
        w = noise(0.0, 1.0)[i, 3:]
        real = dv + made[:, None] * w * np.hypot(burn_cms, 0.01 * burn_percent * big)[:, None]
        burns[j, i] = np.linalg.norm(real, axis=1) * V / 100.0
        if i[0] == 0:
            vectors[j] = real[0] * V / 100.0
        y = x[i].copy()
        y[:, 3:] += real
        b = propagate_batch(m, y, 0.0, dt, events=walls or None, max_steps=20_000, rtol=TOL, atol=TOL)
        d = np.linalg.norm(b.xf[:, None, :3] - path[None], axis=2).min(axis=1) * L
        good = ok & np.isfinite(d) & (d < limit) & (b.tf > dt * (1 - 1e-9))
        off[j, i[good]] = d[good]
        x[i] = b.xf
        alive[i[~good]] = False
        if progress:
            progress(j + 1, k)
        if (cancel and cancel()) or not alive.any():
            break
    years = k * dt * m.tstar / YEAR
    cost = burns.sum(axis=0) / years
    c = cost[alive] if alive.any() else np.array([np.nan])
    return dict(orbit=orbit, start=x0, look_ahead=N / 2, burns_per_rev=burns_per_rev, trials=trials, kept=int(alive.sum()), alive=alive, years=years, cost=cost,
                mean=float(c.mean()), error=float(1.96 * c.std(ddof=1) / np.sqrt(len(c))) if len(c) > 1 else float("nan"), p95=float(np.percentile(c, 95)),
                burn_ms=float(burns[:, alive].mean()) if alive.any() else float("nan"),
                burns=burns, times_days=times * m.tstar / DAY, off_km=off, vectors_ms=vectors, first=first, limit_km=limit, complete=j + 1 == k,
                errors=dict(position_km=position_km, velocity_cms=velocity_cms, burn_percent=burn_percent, burn_cms=burn_cms, smallest_cms=smallest_cms), estimated=estimated)


def compare(orbit, looks=LOOK_AHEAD, *, progress=None, cancel=None, **kw) -> list:
    """`simulate` for several look-ahead times: [(look_ahead, mean, 95 % interval of the mean, trials that stayed)]."""
    out = []
    for i, h in enumerate(looks):
        if cancel and cancel():
            break
        r = simulate(orbit, look_ahead=h, cancel=cancel, **kw)
        out.append((h, r["mean"], r["error"], r["kept"] / r["trials"]))
        if progress:
            progress(i + 1, len(looks))
    return out
