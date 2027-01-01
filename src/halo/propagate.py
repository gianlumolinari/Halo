"""Propagation with sensitivities and event detection (Fortran DOP853 core).

    sol = propagate(model, x0, t0, tf, stm=True, events=[section(1, 0.0)])

Events are scalar functions g(t, x); roots are bracketed on the dense output
and located with Brent's method inside the kernel. Each event can record,
stop at its k-th occurrence, or both.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _kernels as K
from .models import Model

NEVCOL = 12


@dataclass
class Event:
    """g(t, x) = 0 with a crossing direction (+1 rising, -1 falling, 0 both).

    kind 1: linear, g = a . x - b
    kind 2: apsis, g = (r - c) . (v - vc)
    kind 3: range, g = |r - c| - R
    A moving centre (kinds 2, 3) is a body of an ephemeris table: slot, body.
    """
    kind: int
    direction: int = 0
    terminal: int = 0
    a: tuple = (0, 0, 0, 0, 0, 0)
    b: float = 0.0
    center: tuple = (0.0, 0.0, 0.0)
    radius: float = 0.0
    slot: int = 0
    body: int = 0
    name: str = ""

    def row(self) -> np.ndarray:
        r = np.zeros(NEVCOL)
        r[0] = self.kind
        r[1] = self.direction
        if self.kind == 1:
            r[2:8] = self.a
            r[8] = self.b
        else:
            r[2:5] = self.center
            r[5] = self.radius
        r[9] = self.terminal
        r[10] = self.slot
        r[11] = self.body
        return r


def section(component: int, value: float = 0.0, direction: int = 0, terminal: int = 0, name="") -> Event:
    """Crossing of x[component] = value (component 0..5)."""
    a = np.zeros(6)
    a[component] = 1.0
    return Event(1, direction, terminal, a=tuple(a), b=value, name=name or f"x{component}={value}")


def plane(normal, offset=0.0, direction=0, terminal=0, name="plane") -> Event:
    """Crossing of n . r = offset (normal is 3-vector) or a . x = offset (6-vector)."""
    n = np.zeros(6)
    normal = np.asarray(normal, float)
    n[: normal.size] = normal
    return Event(1, direction, terminal, a=tuple(n), b=offset, name=name)


def apsis(center=(0, 0, 0), direction=1, terminal=0, slot=0, body=0, name="apsis") -> Event:
    """direction=+1: periapsis (r.v from - to +); -1: apoapsis."""
    return Event(2, direction, terminal, center=tuple(center), slot=slot, body=body, name=name)


def range_event(center=(0, 0, 0), radius=1.0, direction=0, terminal=0, slot=0, body=0, name="range") -> Event:
    """|r - c| = radius: SOI entry/exit (direction -1/+1) or impact."""
    return Event(3, direction, terminal, center=tuple(center), radius=radius, slot=slot, body=body, name=name)


@dataclass
class EventHit:
    index: int
    t: float
    x: np.ndarray
    name: str = ""

    @property
    def stm(self):
        return self.x[6:42].reshape(6, 6, order="F") if self.x.size >= 42 else None


@dataclass
class Solution:
    t: np.ndarray
    x: np.ndarray            # (N, 6) samples
    tf: float
    xf: np.ndarray           # (6,) final state
    stm: np.ndarray | None   # Phi(tf, t0)
    events: list = field(default_factory=list)
    status: int = 0          # 0 reached tf, 1 terminal event, <0 failure
    nfev: int = 0
    truncated_records: bool = False
    truncated_events: bool = False
    out_of_bounds: bool = False

    @property
    def truncated(self) -> bool:
        return self.truncated_records or self.truncated_events

    @property
    def samples(self) -> np.ndarray:
        """N x 7 array: time + state, the Segment.samples layout."""
        return np.column_stack([self.t, self.x])

    def events_named(self, name):
        return [e for e in self.events if e.name == name]


def _evdef(events):
    if not events:
        return np.zeros((NEVCOL, 1), order="F")
    return np.asfortranarray(np.column_stack([e.row() for e in events]))


def _check_ephem_bounds(model, tlo: float, thi: float, strict: bool = False) -> bool:
    if model.kernel_id != 4:
        return False
    slot = int(getattr(model, "slot", 0))
    if slot <= 0:
        return False
    tmin, tmax, nb = K.md_ephem_bounds(slot)
    if nb <= 0:
        return False
    tol = 1e-9 * max(1.0, tmax - tmin)
    if tlo < tmin - tol or thi > tmax + tol:
        msg = f"propagation range [{tlo:.6g}, {thi:.6g}] exceeds ephemeris table [{tmin:.6g}, {tmax:.6g}] (slot {slot})"
        if strict:
            raise ValueError(msg)
        import warnings
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        return True
    return False


def _propagate_python(model: Model, x0: np.ndarray, t0: float, tf: float, *, stm: bool = False,
                      events=None, t_eval=None, rtol: float = 1e-12, atol: float = 1e-12,
                      hmax: float = 0.0, stm0=None) -> Solution:
    """High-order DOP853 Python fallback for models with ``kernel_id == 0`` (ER3BP)."""
    from scipy.integrate import solve_ivp

    evs = list(events or [])
    if abs(tf - t0) < 1e-15:
        phi = (np.eye(6) if stm0 is None else np.asarray(stm0, float).copy()) if stm else None
        te = np.array([float(t0)]) if t_eval is None else np.asarray(t_eval, float)
        xe = np.tile(x0[:6], (te.size, 1))
        return Solution(te, xe, float(tf), x0[:6].copy(), phi, [], 0, 0)

    if stm:
        phi0 = np.eye(6) if stm0 is None else np.asarray(stm0, float)
        y0 = np.concatenate([x0[:6], phi0.ravel(order="F")])

        def rhs(t, y):
            f = model.f(t, y[:6])
            P = y[6:42].reshape(6, 6, order="F")
            dP = model.A(t, y[:6]) @ P
            return np.concatenate([f, dP.ravel(order="F")])
    else:
        y0 = x0[:6].copy()

        def rhs(t, y):
            return model.f(t, y)

    ivp_evs = []
    for e in evs:
        def _make_ev(ev):
            a_vec = np.asarray(ev.a, float)
            ctr = np.asarray(ev.center, float)
            def g(t, y):
                if ev.kind == 1:
                    return float(np.dot(a_vec, y[:6]) - ev.b)
                if ev.kind == 2:
                    return float(np.dot(y[:3] - ctr, y[3:6]))
                return float(np.linalg.norm(y[:3] - ctr) - ev.radius)
            g.direction = float(ev.direction)
            g.terminal = bool(ev.terminal == 1)
            return g
        ivp_evs.append(_make_ev(e))

    kw = dict(method="DOP853", rtol=rtol, atol=atol)
    if hmax and hmax > 0:
        kw["max_step"] = float(hmax)
    if t_eval is not None:
        kw["t_eval"] = np.asarray(t_eval, float)
    if ivp_evs:
        kw["events"] = ivp_evs

    sol = solve_ivp(rhs, (float(t0), float(tf)), y0, **kw)
    t_arr = sol.t.copy()
    x_arr = sol.y[:6].T.copy()
    xf = sol.y[:6, -1].copy() if sol.y.shape[1] else x0[:6].copy()
    phi = sol.y[6:42, -1].reshape(6, 6, order="F").copy() if (stm and sol.y.shape[1]) else None
    hits = []
    if sol.t_events is not None:
        for idx, (te_list, ye_list) in enumerate(zip(sol.t_events, sol.y_events)):
            for th, yh in zip(te_list, ye_list):
                hits.append(EventHit(idx, float(th), np.asarray(yh, float).copy(), evs[idx].name))
        hits.sort(key=lambda h: abs(h.t - t0))
    status = 1 if sol.status == 1 else (0 if sol.success else -1)
    tfin = float(t_arr[-1]) if t_arr.size else float(tf)
    return Solution(t_arr, x_arr, tfin, xf, phi, hits, status, int(sol.nfev))


def propagate(model: Model, x0, t0: float, tf: float, *, stm: bool = False, events=None,
              t_eval=None, rtol: float = 1e-12, atol: float = 1e-12, hmax: float = 0.0,
              max_records: int = 20000, max_events: int = 1000, max_steps: int = 5_000_000,
              stm0=None, strict_bounds: bool = False) -> Solution:
    """Integrate model from (t0, x0) to tf (forward or backward)."""
    if hasattr(model, "ensure"):
        model.ensure()
    if getattr(model, "kernel_id", 0) == 0:
        return _propagate_python(model, np.asarray(x0, float)[:6], float(t0), float(tf),
                                 stm=stm, events=events, t_eval=t_eval, rtol=rtol, atol=atol,
                                 hmax=hmax, stm0=stm0)
    oob = _check_ephem_bounds(model, min(float(t0), float(tf)), max(float(t0), float(tf)), strict=strict_bounds)
    x0 = np.asarray(x0, float)[:6]
    if stm:
        phi0 = np.eye(6) if stm0 is None else np.asarray(stm0, float)
        y0 = np.concatenate([x0, phi0.ravel(order="F")])
    else:
        y0 = x0.copy()
    evs = list(events or [])
    use_tev = 0 if t_eval is None else 1
    tev = np.zeros(1) if t_eval is None else np.asarray(t_eval, float)
    nrecmax = max(1, max_records if t_eval is None else tev.size)
    out = K.md_propagate(model.kernel_id, model.params(), y0, float(t0), float(tf), rtol, atol,
                         hmax, max_steps, _evdef(evs), use_tev, tev, nrecmax, max(1, max_events))
    nrec, trec, xrec, nevf, ievf, tevf, xevf, xf, tfin, nfev, status, trunc = out
    trunc_rec = bool(int(trunc) & 1)
    trunc_ev = bool(int(trunc) & 2)
    hits = []
    for k in range(nevf):
        i = int(ievf[k]) - 1
        hits.append(EventHit(i, float(tevf[k]), xevf[:, k].copy(), evs[i].name if evs else ""))
    phi = xf[6:42].reshape(6, 6, order="F").copy() if stm else None
    return Solution(trec[:nrec].copy(), xrec[:, :nrec].T.copy(), float(tfin), xf[:6].copy(), phi,
                    hits, int(status), int(nfev), trunc_rec, trunc_ev, oob)


@dataclass
class BatchResult:
    xf: np.ndarray           # (m, 6)
    tf: np.ndarray           # (m,)
    stm: np.ndarray | None   # (m, 6, 6)
    status: np.ndarray
    nev: np.ndarray          # (m,)
    ev_index: np.ndarray     # (m, nevmax) zero-based, -1 unused
    ev_t: np.ndarray         # (m, nevmax)
    ev_x: np.ndarray         # (m, nevmax, 6)
    out_of_bounds: bool = False      # an arc leaves the time span of the ephemeris table

    def crossings(self, event_index: int = 0, k: int = 1):
        """States at the k-th occurrence of an event for every arc (NaN if absent)."""
        m = self.xf.shape[0]
        t = np.full(m, np.nan)
        x = np.full((m, 6), np.nan)
        for i in range(m):
            idx = np.nonzero(self.ev_index[i, : self.nev[i]] == event_index)[0]
            if idx.size >= k:
                j = idx[k - 1]
                t[i] = self.ev_t[i, j]
                x[i] = self.ev_x[i, j]
        return t, x


def propagate_batch(model: Model, x0, t0, tf, *, stm=False, events=None, rtol=1e-12, atol=1e-12,
                    hmax=0.0, max_events=8, max_steps=5_000_000, strict_bounds=False) -> BatchResult:
    """Propagate many independent arcs in one OpenMP call. At most `max_events` events are kept for each arc."""
    if hasattr(model, "ensure"):
        model.ensure()
    x0 = np.atleast_2d(np.asarray(x0, float))[:, :6]
    m = x0.shape[0]
    t0 = np.broadcast_to(np.asarray(t0, float), (m,)).copy()
    tf = np.broadcast_to(np.asarray(tf, float), (m,)).copy()
    if stm:
        y0 = np.hstack([x0, np.tile(np.eye(6).ravel(order="F"), (m, 1))])
    else:
        y0 = x0
    evs = list(events or [])
    if getattr(model, "kernel_id", 0) == 0:
        return _batch_python(model, x0, t0, tf, stm, evs, rtol, atol, hmax, max(1, max_events))
    oob = m > 0 and _check_ephem_bounds(model, float(min(t0.min(), tf.min())), float(max(t0.max(), tf.max())), strict=strict_bounds)
    y0 = np.asfortranarray(y0.T)
    xf, tfin, nevf, ievf, tevf, xevf, status = K.md_propagate_batch(
        model.kernel_id, model.params(), y0, t0, tf, rtol, atol, hmax, max_steps,
        _evdef(evs), max(1, max_events))
    phi = None
    if stm:
        phi = np.stack([xf[6:42, i].reshape(6, 6, order="F") for i in range(m)])
    return BatchResult(xf[:6].T.copy(), tfin.copy(), phi, status.copy(), nevf.copy(),
                       (ievf.T - 1).copy(), tevf.T.copy(), np.transpose(xevf, (2, 1, 0)).copy(), oob)


def _batch_python(model, x0, t0, tf, stm, events, rtol, atol, hmax, max_events) -> BatchResult:
    """propagate_batch for a model written in Python (kernel_id 0), one arc after the other."""
    n = len(x0)
    out = BatchResult(np.full((n, 6), np.nan), np.full(n, np.nan), np.full((n, 6, 6), np.nan) if stm else None, np.zeros(n, int),
                      np.zeros(n, int), np.full((n, max_events), -1), np.full((n, max_events), np.nan), np.full((n, max_events, 6), np.nan))
    for i in range(n):
        s = propagate(model, x0[i], t0[i], tf[i], stm=stm, events=events, rtol=rtol, atol=atol, hmax=hmax)
        out.xf[i], out.tf[i], out.status[i], out.nev[i] = s.xf, s.tf, s.status, min(len(s.events), max_events)
        if stm:
            out.stm[i] = s.stm
        for k, h in enumerate(s.events[:max_events]):
            out.ev_index[i, k], out.ev_t[i, k], out.ev_x[i, k] = h.index, h.t, h.x[:6]
    return out


def _kepler_split(r0, v0, dt, mu, depth=0, max_depth=8):
    """md_kepler_batch on rows, with the elements whose Newton iteration fails
    (ierr = 1) repeated as two half steps, recursively.

    The kernel's universal-variable iteration (fortran/md_kepler.f90,
    kepler_uv) is a Newton method safeguarded by a bracket and should not
    fail; before 19 Dec 2026 it had no safeguard and diverged on some steps of
    near-parabolic orbits started close to periapsis. The split is kept as a
    fallback: a failed step is split in two. Invalid input (ierr = 2) is not retried."""
    r, v, ierr = K.md_kepler_batch(np.asfortranarray(r0.T), np.asfortranarray(v0.T), dt.copy(), float(mu))
    r, v, ierr = r.T.copy(), v.T.copy(), ierr.copy()
    bad = np.nonzero(ierr == 1)[0]
    if bad.size and depth < max_depth:
        half = 0.5 * dt[bad]
        r1, v1, e1 = _kepler_split(r0[bad], v0[bad], half, mu, depth + 1, max_depth)
        r2, v2, e2 = _kepler_split(r1, v1, half, mu, depth + 1, max_depth)
        good = (e1 == 0) & (e2 == 0)
        r[bad[good]], v[bad[good]], ierr[bad[good]] = r2[good], v2[good], 0
    return r, v, ierr


def lambert(r1, r2, tof, mu, maxrev=0, cw=False):
    """All orbits from the position r1 to r2 in the time tof (Izzo 2015): velocities (n, 3) at r1 and at r2.

    maxrev  largest number of whole turns; with M of them possible there are n = 2 M + 1 orbits: the one without a whole
            turn, then two for each number of turns
    cw      True: clockwise, seen from the positive z axis
    Units: any consistent ones. r1 and r2 on one line through the centre leave the plane open: ValueError."""
    v1, v2, n, ierr = K.md_lambert(np.asarray(r1, float), np.asarray(r2, float), float(tof), float(mu), int(bool(cw)), int(maxrev))
    if ierr or n < 1:
        raise ValueError("Lambert's problem needs a positive time and two positions that are not on one line with the centre")
    return v1[:, :n].T.copy(), v2[:, :n].T.copy()


def kepler(r0, v0, dt, mu, *, return_err: bool = False):
    """Universal-variable Kepler propagation, vectorised over rows.
    Pass `return_err=True` to receive `(r, v, ierr)`; otherwise emits a warning
    if any element fails to converge. A step on which the kernel's iteration
    does not converge is repeated as two half steps (see _kepler_split)."""
    r0 = np.atleast_2d(np.asarray(r0, float))
    v0 = np.atleast_2d(np.asarray(v0, float))
    m = max(r0.shape[0], v0.shape[0], np.size(dt))
    r0 = np.broadcast_to(r0, (m, 3))
    v0 = np.broadcast_to(v0, (m, 3))
    dt = np.broadcast_to(np.asarray(dt, float), (m,))
    r, v, ierr = _kepler_split(r0, v0, dt, mu)
    r, v = r.T, v.T
    if return_err:
        return r.T.copy(), v.T.copy(), ierr.copy()
    if np.any(ierr != 0):
        import warnings
        n_bad = int(np.count_nonzero(ierr))
        warnings.warn(f"kepler: {n_bad}/{m} propagation(s) did not converge", RuntimeWarning, stacklevel=2)
    return r.T.copy(), v.T.copy()


def propagate_taylor(model: Model, x0, t0: float, tf: float, eps: float = 1e-16, *,
                     stm: bool = False, stm0=None):
    """Taylor-series propagation (order ~ -ln(eps)/2, Jorba-Zou step control)
    for the two-body problem and the CR3BP. For long arcs where DOP853's
    accumulated error is too large. Returns (xf, nsteps), or with stm=True
    (xf, state transition matrix, nsteps)."""
    if model.kernel_id not in (1, 2):
        raise ValueError("Taylor integrator available for two-body and CR3BP models")
    if stm:
        phi0 = np.eye(6, dtype=np.float64) if stm0 is None else np.asarray(stm0, dtype=np.float64)
        xf, phif, n, status = K.md_taylor_stm(
            model.kernel_id, model.params(), np.asarray(x0, float)[:6],
            np.asfortranarray(phi0), float(t0), float(tf), eps,
        )
        if status != 0:
            raise RuntimeError("Taylor STM integration failed")
        return xf, np.asarray(phif, float), int(n)
    xf, n, status = K.md_taylor(model.kernel_id, model.params(), np.asarray(x0, float)[:6], float(t0), float(tf), eps)
    if status != 0:
        raise RuntimeError("Taylor integration failed")
    return xf, int(n)
