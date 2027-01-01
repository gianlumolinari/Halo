"""One multiple-shooting corrector for every model, and
the transition of a solution into a higher-fidelity model.

Free variables for N arcs (arc i starts at (x_i, t_i) and runs for T_i):
    X = [x_1, ..., x_N, T_1, ..., T_N, (t_1, ..., t_N if epoch-dependent), dv...]
Constraints:
    continuity       x_i(t_i + T_i) - x_{i+1} = 0  (velocity part dropped at
                     nodes that allow an impulsive Delta-v)
    epoch continuity t_i + T_i - t_{i+1} = 0        (epoch-dependent models)
    boundary         fixed first/last state or position, periodicity
Jacobian block of arc i: [Phi_i | f(x_f) | f(x_f) - Phi_i f(x_i)] for its
state, duration and epoch. DF is block-bidiagonal and sparse.

Modes: 'feasibility' (minimum-norm Newton, the standard step for moving a
CR3BP solution into the ephemeris model) and 'min-dv' (minimise total Delta-v
subject to F(X) = 0 with SLSQP, using the same Jacobian).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .models import CR3BP, EphemerisNBody, Model
from .propagate import propagate, propagate_batch
from .solvers import newton


@dataclass
class ShootingResult:
    states: np.ndarray        # (N, 6) arc initial states
    epochs: np.ndarray        # (N,)
    durations: np.ndarray     # (N,)
    converged: bool
    residuals: list
    dv: np.ndarray            # (N+1,) velocity jump magnitude per node, model units
    model: Model
    iterations: int = 0
    info: dict = field(default_factory=dict)

    @property
    def total_dv(self):
        return float(self.dv.sum())

    def to_trajectory(self, n=200, scenario="multiple-shooting"):
        from .trajectory import Node, Segment, Trajectory
        tr = Trajectory(scenario=scenario, fidelity=self.model.name,
                        meta=dict(converged=self.converged, residuals=self.residuals))
        nodes = [Node(epoch=float(self.epochs[0]))]
        for i in range(len(self.states)):
            s = Segment(self.model, float(self.epochs[i]), float(self.epochs[i] + self.durations[i]),
                        self.states[i], kind="numerical")
            s.propagate(n=n)
            nd = Node(epoch=float(self.epochs[i] + self.durations[i]))
            if self.dv[i + 1] > 0:
                nd.events.append(dict(type="dv", vector=[float(self.dv[i + 1]), 0, 0], frame="magnitude"))
            tr.add_segment(s, nodes[-1], nd)
            nodes.append(nd)
        return tr


class MultipleShooting:
    def __init__(self, model: Model, states, epochs, durations, *, free_epochs: bool | None = None,
                 dv_nodes=(), fix_first: str | None = None, fix_last: str | None = None,
                 first_target=None, last_target=None, periodic: bool = False, fix_first_epoch: bool = True,
                 rtol=1e-12, atol=1e-12, max_steps: int = 200_000, last_epoch: float | None = None):
        self.model = model
        self.x0 = np.atleast_2d(np.asarray(states, float)).copy()
        self.N = self.x0.shape[0]
        self.t0 = np.asarray(epochs, float).copy()
        self.T0 = np.asarray(durations, float).copy()
        self.free_epochs = model.epoch_dependent if free_epochs is None else free_epochs
        self.dv_nodes = set(dv_nodes)     # interior node k (1..N-1) = start of arc k
        self.fix_first, self.fix_last = fix_first, fix_last
        self.first_target = self.x0[0].copy() if first_target is None else np.asarray(first_target, float)
        self.last_target = None if last_target is None else np.asarray(last_target, float)
        self.periodic = periodic
        self.fix_first_epoch = fix_first_epoch
        self.rtol, self.atol = rtol, atol
        self.max_steps = max_steps
        self.last_epoch = last_epoch      # fixes t_N + T_N when given
        self._arcs = {}

    # ---- packing
    def pack(self, x, T, t):
        parts = [x.ravel(), T]
        if self.free_epochs:
            parts.append(t)
        return np.concatenate(parts)

    def unpack(self, X):
        N = self.N
        x = X[: 6 * N].reshape(N, 6)
        T = X[6 * N: 7 * N]
        t = X[7 * N: 8 * N] if self.free_epochs else self.t0
        return x, T, t

    @property
    def n_free(self):
        return 7 * self.N + (self.N if self.free_epochs else 0)

    # ---- residual and sparse Jacobian
    def _key(self, X, stm):
        return X.tobytes(), stm, getattr(self.model, "eps", None)

    def propagate_arcs(self, X, stm=True):
        key = self._key(X, stm)
        if key not in self._arcs:                            # the cost and the constraints ask for the same arcs
            x, T, t = self.unpack(X)
            self._arcs = {key: propagate_batch(self.model, x, t, t + T, stm=stm, rtol=self.rtol, atol=self.atol,
                                               max_steps=self.max_steps)}
        return self._arcs[key]

    def prepare(self, Xs):
        """Integrate the arcs of several X in one parallel call, each different arc once, for the next propagate_arcs(X)."""
        rows = np.vstack([np.column_stack([x, t, t + T]) for x, T, t in map(self.unpack, Xs)])
        different, which = np.unique(rows, axis=0, return_inverse=True)
        b = propagate_batch(self.model, different[:, :6], different[:, 6], different[:, 7], stm=True, rtol=self.rtol,
                            atol=self.atol, max_steps=self.max_steps)
        which = which.reshape(len(Xs), self.N)
        self._arcs = {self._key(X, True): type(b)(**{f: v[k] if isinstance(v, np.ndarray) else v for f, v in vars(b).items()})
                      for X, k in zip(Xs, which)}

    def residual(self, X, want_jac=True):
        m = self.model
        x, T, t = self.unpack(X)
        b = self.propagate_arcs(X, stm=want_jac)
        N = self.N
        rows, cols, vals = [], [], []
        F = []
        r = 0
        iT = 6 * N
        it = 7 * N

        def add(block, r0, c0):
            n, k = block.shape
            rows.append(np.repeat(np.arange(r0, r0 + n), k))
            cols.append(np.tile(np.arange(c0, c0 + k), n))
            vals.append(np.ravel(block))

        ff = np.array([m.f(t[i] + T[i], b.xf[i]) for i in range(N)]) if want_jac else None
        f0 = np.array([m.f(t[i], x[i]) for i in range(N)]) if (want_jac and self.free_epochs) else None
        if N > 1:
            # the arcs joined to each other, all at once: position and velocity (position only where a burn is allowed), then time
            n, e = N - 1, int(self.free_epochs)
            size = np.array([3 if (i + 1) in self.dv_nodes else 6 for i in range(n)])
            start = np.concatenate([[0], np.cumsum(size + e)[:-1]])
            use = np.arange(6)[None] < size[:, None]
            at = start[:, None] + np.arange(6)[None]                  # rows of the six components of each joint
            r = int((size + e).sum())
            Fj = np.zeros(r)
            Fj[at[use]] = (b.xf[:-1] - x[1:])[use]
            if e:
                Fj[start + size] = t[:-1] + T[:-1] - t[1:]
            F.append(Fj)
            if want_jac:
                i = np.arange(n)
                nc = 14 if e else 13
                B, col = np.zeros((n, 6, nc)), np.zeros((n, nc), int)
                B[:, :, :6], col[:, :6] = b.stm[:-1], 6 * i[:, None] + np.arange(6)
                B[:, :, 6:12], col[:, 6:12] = -np.eye(6), 6 * (i[:, None] + 1) + np.arange(6)
                B[:, :, 12], col[:, 12] = ff[:-1], iT + i
                if e:
                    B[:, :, 13], col[:, 13] = ff[:-1] - np.einsum("nij,nj->ni", b.stm[:-1], f0[:-1]), it + i
                rows.append(np.repeat(at[use], nc))
                cols.append(np.broadcast_to(col[:, None, :], B.shape)[use].ravel())
                vals.append(B[use].ravel())
                if e:
                    q = start + size
                    rows.append(np.concatenate([q, q, q]))
                    cols.append(np.concatenate([iT + i, it + i, it + i + 1]))
                    vals.append(np.concatenate([np.ones(2 * n), -np.ones(n)]))
        if self.fix_first:
            comp = slice(0, 3) if self.fix_first == "position" else slice(0, 6)
            F.append(x[0, comp] - self.first_target[comp])
            if want_jac:
                add(np.eye(6)[comp], r, 0)
            r += comp.stop
        if self.free_epochs and self.fix_first_epoch:
            F.append(np.array([t[0] - self.t0[0]]))
            if want_jac:
                add(np.ones((1, 1)), r, it)
            r += 1
        if self.fix_last and self.last_target is not None:
            comp = slice(0, 3) if self.fix_last == "position" else slice(0, 6)
            F.append(b.xf[N - 1, comp] - self.last_target[comp])
            if want_jac:
                add(b.stm[N - 1][comp], r, 6 * (N - 1))
                add(ff[N - 1][comp, None], r, iT + N - 1)
                if self.free_epochs:
                    add((ff[N - 1] - b.stm[N - 1] @ f0[N - 1])[comp, None], r, it + N - 1)
            r += comp.stop
        if self.last_epoch is not None:
            F.append(np.array([t[N - 1] + T[N - 1] - self.last_epoch]))
            if want_jac:
                add(np.ones((1, 1)), r, iT + N - 1)
                if self.free_epochs:
                    add(np.ones((1, 1)), r, it + N - 1)
            r += 1
        if self.periodic:
            F.append(b.xf[N - 1] - x[0])
            if want_jac:
                add(b.stm[N - 1], r, 6 * (N - 1))
                add(-np.eye(6), r, 0)
                add(ff[N - 1][:, None], r, iT + N - 1)
                if self.free_epochs:
                    add((ff[N - 1] - b.stm[N - 1] @ f0[N - 1])[:, None], r, it + N - 1)
            r += 6
        Fv = np.concatenate(F) if F else np.zeros(0)
        if np.any(b.status < 0):
            # an arc failed (step-size underflow near a body or step limit): reject this point
            Fv = np.full_like(Fv, np.nan)
        if not want_jac:
            return Fv, None, b
        J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, self.n_free))
        return Fv, J, b

    def continuity_rows(self):
        """First residual row of the continuity block ending at each interior node k."""
        rows, r = {}, 0
        for i in range(self.N - 1):
            rows[i + 1] = r
            r += 3 if (i + 1) in self.dv_nodes else 6
            r += 1 if self.free_epochs else 0
        return rows

    def velocity_jumps(self, X, b=None):
        x, T, t = self.unpack(X)
        if b is None:
            b = self.propagate_arcs(X, stm=False)
        dv = np.zeros(self.N + 1)
        for i in range(self.N - 1):
            dv[i + 1] = np.linalg.norm(x[i + 1, 3:] - b.xf[i, 3:])
        return dv

    def trust_box(self, X0, trust):
        """Bounds (lo, hi) around X0 for trust = (d_state, d_duration_fraction, d_epoch)."""
        ds, fT, dt_ = trust
        N = self.N
        lo, hi = X0.copy(), X0.copy()
        lo[: 6 * N] -= ds
        hi[: 6 * N] += ds
        Ts = np.abs(X0[6 * N: 7 * N])
        lo[6 * N: 7 * N] = X0[6 * N: 7 * N] - fT * Ts
        hi[6 * N: 7 * N] = X0[6 * N: 7 * N] + fT * Ts
        if self.free_epochs:
            lo[7 * N:] -= dt_
            hi[7 * N:] += dt_
        return lo, hi

    def _reduced(self, obj, param, eq, gain, maxiter):
        """Minimum of obj over the box of param with the arcs joined and the constraints eq, in variables y of the unit box."""
        from .solvers import reduced_newton
        lo, w = param.lo, param.hi - param.lo
        X_of = lambda y: param.to_X(lo + y * w)  # noqa: E731
        points = {}

        def at(y):                                # the cost and the constraints are asked for the same y
            key = y.tobytes()
            if key not in points:
                points.clear()
                points[key] = X_of(y), param.jac(lo + y * w) * w
            return points[key]

        def con(y):
            X, dX = at(y)
            F, J, _ = self.residual(X)
            return (np.concatenate([F, *(np.atleast_1d(c["fun"](X)) for c in eq)]),
                    np.vstack([J @ dX, *(np.atleast_2d(c["jac"](X)) @ dX for c in eq)]))

        def fun(y):
            X, dX = at(y)
            v, g = obj(X)
            return v, g @ dX

        def curvature(y, m, Z, h=1e-5):
            """Z' H Z, H = second derivatives of f + m . c. The terms of H are huge at a low flyby and cancel along Z only, so the
            gradients are differenced along the columns of Z (a step of 1e-5 gives about three digits)."""
            slope = lambda q: fun(q)[1] + m @ con(q)[1]  # noqa: E731
            moved = [y + h * z for z in Z.T]
            self.prepare([X_of(q) for q in (y, *moved)])
            g = slope(y)
            H = np.array([(slope(q) - g) @ Z for q in moved]) / h
            return 0.5 * (H + H.T)

        r = reduced_newton(fun, con, curvature, np.clip((param.p0 - lo) / w, 0.0, 1.0), 0.0 * lo, 0.0 * lo + 1.0, gain=gain,
                           maxiter=maxiter)
        r.x = X_of(r.x)
        return r

    # ---- solve
    def solve(self, mode="feasibility", tol=1e-10, maxiter=40, verbose=False, max_step=None,
              objective="sumsq", extra_cost=None, ineq=(), nlp="slsqp", trust=None, eq=(), param=None,
              smooth=0.0, gain=1e-9):
        """objective (min-dv): 'sumsq' minimises sum |dv|^2 (smooth, reaches
        zero-Delta-v solutions reliably); 'sum' minimises sum |dv|, or
        sum sqrt(|dv|^2 + smooth^2) - smooth, which has no corner at dv = 0.
        extra_cost(X, b) -> (value, gradient) adds terms such as an insertion
        burn (b: arcs propagated with STMs); ineq is a list of SciPy
        inequality constraints (dicts with fun, jac). trust = (d_state,
        d_duration_fraction, d_epoch) bounds the NLP variables around the
        start point (trust-constr). param (with nlp='reduced', halo.solvers.
        reduced_newton): a reparameterisation with attributes p0, lo, hi
        (finite box) and methods to_X(P), jac(P) -> dX/dP; the minimisation
        then runs over P, e.g. flyby nodes given by (v_inf, r_p, B-plane angle) instead of Cartesian
        states (halo.refine.FlybyChart), until less than `gain` is to be had."""
        X0 = self.pack(self.x0, self.T0, self.t0)
        if mode == "feasibility":
            hist = []

            def fun(X):
                F, J, _ = self.residual(X)
                return F, J
            r = newton(fun, X0, tol=tol, maxiter=maxiter, verbose=verbose, max_step=max_step)
            X, ok, res, its = r.x, r.converged, r.residuals, r.iterations
        elif mode == "min-dv":
            from scipy.optimize import minimize
            nodes = sorted(self.dv_nodes)

            N = self.N
            w = 1e4 if objective == "sumsq" else 1.0

            def obj(X):
                x, T, t = self.unpack(X)
                b = self.propagate_arcs(X, stm=True)
                m = self.model
                val, g = 0.0, np.zeros(X.size)
                for k in nodes:
                    d = x[k, 3:] - b.xf[k - 1, 3:]
                    if objective == "sumsq":
                        val += w * float(d @ d)
                        gd = 2 * w * d
                    else:
                        nd = np.sqrt(d @ d + smooth * smooth)
                        val += nd - smooth
                        gd = d / max(nd, 1e-15)
                    ff = m.f(t[k - 1] + T[k - 1], b.xf[k - 1])
                    g[6 * k + 3: 6 * k + 6] += gd
                    g[6 * (k - 1): 6 * k] -= gd @ b.stm[k - 1][3:6, :]
                    g[6 * N + k - 1] -= gd @ ff[3:6]
                    if self.free_epochs:
                        f0 = m.f(t[k - 1], x[k - 1])
                        g[7 * N + k - 1] -= gd @ (ff - b.stm[k - 1] @ f0)[3:6]
                if extra_cost is not None:
                    ev, eg = extra_cost(X, b)
                    val += ev
                    g += eg
                return val, g

            bounds = None
            if trust is not None:
                bounds = list(zip(*self.trust_box(X0, trust)))
            if (param is not None) != (nlp == "reduced"):
                raise ValueError("nlp='reduced' and a reparameterisation (param) belong together")
            if nlp == "reduced":
                rr = self._reduced(obj, param, eq, gain, maxiter)
            elif nlp == "trust-constr":
                from scipy.optimize import NonlinearConstraint
                ncon = self.residual(X0, want_jac=False)[0].size
                cons_list = [NonlinearConstraint(lambda X: self.residual(X, want_jac=False)[0], np.zeros(ncon),
                                                 np.zeros(ncon), jac=lambda X: self.residual(X)[1])]
                for c in ineq:
                    cons_list.append(NonlinearConstraint(c["fun"], 0.0, np.inf, jac=c.get("jac", "2-point")))
                for c in eq:
                    cons_list.append(NonlinearConstraint(c["fun"], 0.0, 0.0, jac=c.get("jac", "2-point")))
                from scipy.optimize import BFGS
                rr = minimize(obj, X0, jac=True, method="trust-constr", constraints=cons_list, hess=BFGS(), bounds=bounds,
                              options=dict(maxiter=maxiter * 10, gtol=1e-10, xtol=1e-12, verbose=0))
            else:
                cons = dict(type="eq", fun=lambda X: self.residual(X, want_jac=False)[0],
                            jac=lambda X: self.residual(X)[1].toarray())
                rr = minimize(obj, X0, jac=True, method="SLSQP",
                              constraints=[cons, *ineq, *[dict(c, type="eq") for c in eq]],
                              options=dict(maxiter=maxiter * 10, ftol=1e-14))
            self.last_opt = rr
            # restore exact feasibility with a minimum-norm Newton polish (the
            # Delta-v nodes stay free, so the optimised impulses barely move)
            pol = newton(lambda X: self.residual(X)[:2], rr.x, tol=tol, maxiter=maxiter)
            X, its = pol.x, rr.nit + pol.iterations
            res = pol.residuals
            ok = pol.converged
        else:
            raise ValueError(mode)
        x, T, t = self.unpack(X)
        dv = self.velocity_jumps(X)
        out = ShootingResult(x.copy(), np.array(t, float).copy(), T.copy(), ok, res, dv, self.model, its)
        if mode == "min-dv":
            msg = getattr(rr, "message", "")
            out.info["nlp_message"] = msg.decode() if isinstance(msg, bytes) else str(msg)
            out.info["nlp_success"] = bool(getattr(rr, "success", False))
            if nlp == "reduced":
                # multipliers of the constraints (continuity rows first; L = f + lambda^T g)
                out.info["nlp_mult_g"] = rr.multipliers
        return out


# ------------------------------------------------------------- transitions


def patch_points(model: Model, x0, t0, tf, n: int):
    """Evenly spaced patch points along one propagated arc."""
    tt = np.linspace(t0, tf, n + 1)
    sol = propagate(model, x0, t0, tf, t_eval=tt)
    return sol.x[:-1], tt[:-1], np.diff(tt)


HOMOTOPY = (0.0, 0.25, 0.5, 0.75, 1.0)       # factors of the masses of the further bodies, when the direct correction fails


def cr3bp_to_ephemeris(cr3bp: CR3BP, eph: EphemerisNBody, x_syn, tau, et0: float,
                       p1: str | None = None, p2: str | None = None, tstar: float | None = None):
    """Map CR3BP synodic states at nondimensional times tau to the ephemeris
    model: epochs et = et0 + tau T*, states re-expressed in the inertial frame
    with the instantaneous primaries' positions (rotating basis) and their
    instantaneous distance (length unit). T* is `tstar` [s], by default the
    inverse of the mean motion of the primaries (ephemeris_system.time_unit).
    Returns (states, model times)."""
    from . import spice
    from .ephemeris_system import time_unit
    p1 = p1 or cr3bp.primaries[0]
    p2 = p2 or cr3bp.primaries[1]
    x_syn = np.atleast_2d(x_syn)
    tau = np.atleast_1d(tau)
    et = et0 + tau * (tstar or time_unit(cr3bp))
    out = np.zeros((len(tau), 6))
    for k in range(len(tau)):
        b = spice.synodic_basis(p1, p2, et[k], eph.frame)
        out[k] = spice.synodic_to_inertial(x_syn[k], et[k], p1, p2, eph.frame, center=eph.center, basis=b)
    return eph.from_dim(out), eph.tau(et)


def ephemeris_to_synodic(eph: EphemerisNBody, x, t, p1="EARTH", p2="MOON"):
    """Inverse map for plotting an ephemeris solution in the rotating frame."""
    from . import spice
    x = np.atleast_2d(x)
    et = eph.et(np.atleast_1d(t))
    X = eph.to_dim(x)
    return np.array([spice.inertial_to_synodic(X[k], et[k], p1, p2, eph.frame, center=eph.center)
                     for k in range(len(et))])


def _correct(cr3bp, eph, states, times, durations, homotopy, tol, verbose, dv_nodes=()):
    """Minimum-norm multiple shooting with free states, durations and epochs (first epoch fixed), for each factor of `homotopy` in turn:
    it multiplies the masses of the bodies other than the primaries, and every solution is the initial approximation of the next one."""
    steps = [eph.eps]
    if homotopy is not None and len(homotopy):
        others = tuple(b for b in eph.bodies if b not in cr3bp.primaries)
        steps = [float(e) for e in homotopy] if others else [1.0]
        eph.eps_bodies = eph.eps_bodies or others
    gap = res = None
    for e in steps:
        eph.eps = e
        ms = MultipleShooting(eph, states, times, durations, free_epochs=True, dv_nodes=dv_nodes, fix_first_epoch=True)
        if gap is None:
            gap = float(np.linalg.norm(ms.residual(ms.pack(states, durations, times), want_jac=False)[0]))
        res = ms.solve("feasibility", tol=tol, verbose=verbose)
        if not res.converged:
            break
        states, times, durations = res.states, res.epochs, res.durations
    res.info.update(initial_gap=gap, eph=eph, homotopy=steps)
    return res


def transition(cr3bp: CR3BP, x0_syn, period: float, revs: int, et0: float, *, bodies=("MOON", "SUN"),
               center=None, patches_per_rev: int = 8, eph: EphemerisNBody | None = None,
               homotopy: list | None = None, verbose=False, tol=1e-9, tstar: float | None = None):
    """Move a CR3BP (periodic) solution into the ephemeris model.

    The CR3BP orbit is stacked for `revs` revolutions, sampled at patch points,
    mapped to the inertial frame at epoch et0, and corrected by minimum-norm
    multiple shooting with free states, durations and epochs (first epoch
    fixed). `homotopy` is an optional list of eps values for the perturbers in
    eph.eps_bodies (e.g. [0, 0.25, 0.5, 1] for the Sun), continued with the
    previous solution as initial guess. `tstar` [s] relates the epochs to the
    time of the CR3BP; the default is the inverse of the mean motion of the
    primaries."""
    from .ephemeris_system import time_unit
    tstar = float(tstar or time_unit(cr3bp))
    center = center or cr3bp.primaries[0]
    n = revs * patches_per_rev
    tau_all = np.linspace(0.0, revs * period, n + 1)
    sol = propagate(cr3bp, x0_syn, 0.0, period, t_eval=np.linspace(0, period, patches_per_rev + 1))
    xs_one = sol.x[:-1]
    xs = np.vstack([xs_one] * revs)
    if eph is None:
        span = (-5.0, revs * period * tstar / 86400 + 5.0)
        eph = EphemerisNBody(center=center, bodies=tuple(bodies), et_ref=et0, lstar=cr3bp.lstar, span=span,
                             eps_bodies=tuple(b for b in bodies if b not in cr3bp.primaries))
    states, times = cr3bp_to_ephemeris(cr3bp, eph, xs, tau_all[:-1], et0, tstar=tstar)
    durations = np.diff(eph.tau(et0 + tau_all * tstar))
    res = _correct(cr3bp, eph, states, times, durations, homotopy, tol, verbose)
    res.info.update(cr3bp_states=xs, et0=et0, tstar=tstar)
    return res


def epoch_scan(cr3bp, x0_syn, period, revs, epochs, **kw):
    """Run the transition for each candidate epoch; report convergence and the
    maximum position departure from the CR3BP baseline (km)."""
    out = []
    for et0 in epochs:
        try:
            r = transition(cr3bp, x0_syn, period, revs, et0, **kw)
            out.append(dict(et0=et0, converged=r.converged, residual=r.residuals[-1],
                            iterations=r.iterations, initial_gap=r.info["initial_gap"], result=r))
        except Exception as e:  # noqa: BLE001 - report every failure, do not hide it
            out.append(dict(et0=et0, converged=False, error=str(e)))
    return out


def transition_path(cr3bp: CR3BP, segments, et0: float, *, bodies=("MOON", "SUN"), center=None,
                    patch_spacing: float = 0.25, dv_times=(), eph: EphemerisNBody | None = None,
                    homotopy: list | None = None, tol=1e-9, verbose=False, tstar: float | None = None):
    """Move any CR3BP path (a list of (x0, t0, tf) arcs in synodic units, e.g.
    the two manifold arcs of a connection, consecutive in time) into the
    ephemeris model. Patch points every `patch_spacing` TU; impulses allowed
    at patch points nearest to the CR3BP times in dv_times. Epochs are
    et0 + tau T*; first epoch fixed, everything else free. `homotopy` and
    `tstar` as in `transition`."""
    from .ephemeris_system import time_unit
    tstar = float(tstar or time_unit(cr3bp))
    center = center or cr3bp.primaries[0]
    xs, taus = [], []
    for x0, t0, tf in segments:
        n = max(2, int(np.ceil(abs(tf - t0) / patch_spacing)))
        tt = np.linspace(t0, tf, n + 1)
        sol = propagate(cr3bp, x0, t0, tf, t_eval=tt)
        xs.append(sol.x[:-1])
        taus.append(tt[:-1])
    last = propagate(cr3bp, segments[-1][0], segments[-1][1], segments[-1][2]).xf
    xs = np.vstack(xs + [last[None, :]])
    taus = np.concatenate(taus + [[segments[-1][2]]])
    if eph is None:
        span = (-5.0, (taus[-1] - taus[0]) * tstar / 86400 + 5.0)
        eph = EphemerisNBody(center=center, bodies=tuple(bodies), et_ref=et0, lstar=cr3bp.lstar, span=span,
                             eps_bodies=tuple(b for b in bodies if b not in cr3bp.primaries))
    states, times = cr3bp_to_ephemeris(cr3bp, eph, xs, taus - taus[0], et0, tstar=tstar)
    dv_nodes = sorted({int(np.argmin(np.abs(taus - t))) for t in dv_times} - {0, len(taus) - 1})
    res = _correct(cr3bp, eph, states[:-1], times[:-1], np.diff(times), homotopy, tol, verbose, dv_nodes)
    res.info.update(cr3bp_states=xs, taus=taus, dv_nodes=dv_nodes, et0=et0, tstar=tstar)
    return res
