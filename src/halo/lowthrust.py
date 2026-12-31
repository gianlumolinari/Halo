"""Low-thrust legs, Sims-Flanagan transcription; the leg is an ordinary segment
between two nodes.

The leg [t0, t1] is split into N segments of equal duration; each carries one
impulse at its midpoint, bounded by the thrust the engine can deliver over
the segment, |dv_i| <= u_max dt / m. Kepler arcs join the impulses. The
spacecraft is propagated forward from the start and backward from the end to
a match point in the middle; the mismatch in position, velocity and mass is
the constraint vector.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import constants as C
from .propagate import kepler

G0_MS2 = 9.80665


@dataclass
class Spacecraft:
    mass: float          # kg (initial)
    thrust: float        # N
    isp: float           # s

    @property
    def veff(self):      # km/s
        return self.isp * G0_MS2 / 1000.0


@dataclass
class SimsFlanaganLeg:
    t0: float                  # s
    x0: np.ndarray             # (6,) km, km/s
    m0: float                  # kg
    t1: float
    x1: np.ndarray
    sc: Spacecraft
    nseg: int = 10
    mu: float = C.GM["SUN"]

    @property
    def dt(self):
        return (self.t1 - self.t0) / self.nseg

    def _dvmax(self, m):
        return self.sc.thrust / m * self.dt / 1000.0       # km/s

    def propagate(self, throttles, m1, record=False):
        """Forward/backward states at the match point (and the impulse points)."""
        u = np.asarray(throttles, float).reshape(self.nseg, 3)
        nf = (self.nseg + 1) // 2
        dt = self.dt
        r, v, m = self.x0[:3].copy(), self.x0[3:].copy(), self.m0
        path = [(self.t0, np.r_[r, v], m)]
        t = self.t0
        for i in range(nf):
            r, v = (a[0] for a in kepler(r, v, dt / 2, self.mu))
            dv = u[i] * self._dvmax(m)
            v = v + dv
            m = m * np.exp(-np.linalg.norm(dv) / self.sc.veff)
            r, v = (a[0] for a in kepler(r, v, dt / 2, self.mu))
            t += dt
            path.append((t, np.r_[r, v], m))
        fwd = np.r_[r, v, m]
        r, v, m = self.x1[:3].copy(), self.x1[3:].copy(), m1
        back = [(self.t1, np.r_[r, v], m)]
        t = self.t1
        for i in range(self.nseg - 1, nf - 1, -1):
            r, v = (a[0] for a in kepler(r, v, -dt / 2, self.mu))
            dv = u[i] * self._dvmax(m)
            v = v - dv
            m = m * np.exp(np.linalg.norm(dv) / self.sc.veff)
            r, v = (a[0] for a in kepler(r, v, -dt / 2, self.mu))
            t -= dt
            back.append((t, np.r_[r, v], m))
        bwd = np.r_[r, v, m]
        if record:
            return fwd, bwd, path + back[::-1]
        return fwd, bwd

    def mismatch(self, throttles, m1):
        """[dr (km), dv (km/s), dm (kg)] at the match point (Fortran kernel)."""
        from . import _kernels as K
        u = np.asfortranarray(np.asarray(throttles, float).reshape(self.nseg, 3).T)
        return K.md_sf_mismatch(np.asarray(self.x0, float), float(self.m0), np.asarray(self.x1, float), float(m1), u,
                                self.dt, self.sc.thrust, self.sc.veff, self.mu)

    def mismatch_jacobian(self, throttles, m1, taus=None, want_jac=True):
        """Mismatch (7,) and its exact Jacobian (7, 3N + 15) with respect to
        [x0 (6), m0, x1 (6), m1, u (3N), dt] by forward-mode differentiation
        through the chain of half-arc Kepler propagations (STMs from the
        variational equations of the two-body problem, one batched call),
        impulses and mass updates. At a zero throttle the derivative of |dv|
        is taken as 0 (the one-sided value of the kink).

        taus (N,): magnitudes with |u_i| <= tau_i that drive the mass update,
        m -> m exp(-tau_i u_max dt / (m veff)), instead of |u_i| (the smooth
        epigraph form of the mass flow); the Jacobian then has N more columns
        (tau). want_jac=False returns the mismatch only."""
        n, mu, veff = self.nseg, self.mu, self.sc.veff
        u = np.asarray(throttles, float).reshape(n, 3)
        nf = (n + 1) // 2
        dt = self.dt
        h = dt / 2.0
        c = self.sc.thrust * dt / 1000.0                   # dv = u c / m
        tau = None if taus is None else np.asarray(taus, float).ravel()
        nv = 3 * n + 15 + (0 if tau is None else n)
        iX0, iM0, iX1, iM1, iU, iDT, iTAU = 0, 6, 7, 13, 14, 14 + 3 * n, 15 + 3 * n

        def burn(i, m, dv):
            return (np.linalg.norm(dv) if tau is None else tau[i] * c / m) / veff
        # pass 1: states before every half arc (forward then backward)
        starts, signs = [], []
        r, v, m = self.x0[:3].copy(), self.x0[3:].copy(), self.m0
        for i in range(nf):
            starts.append(np.r_[r, v]); signs.append(1.0)
            r, v = (a_[0] for a_ in kepler(r, v, h, mu))
            dv = u[i] * c / m
            v = v + dv
            m = m * np.exp(-burn(i, m, dv))
            starts.append(np.r_[r, v]); signs.append(1.0)
            r, v = (a_[0] for a_ in kepler(r, v, h, mu))
        fwd = np.r_[r, v, m]
        r, v, m = self.x1[:3].copy(), self.x1[3:].copy(), m1
        for i in range(n - 1, nf - 1, -1):
            starts.append(np.r_[r, v]); signs.append(-1.0)
            r, v = (a_[0] for a_ in kepler(r, v, -h, mu))
            dv = u[i] * c / m
            v = v - dv
            m = m * np.exp(burn(i, m, dv))
            starts.append(np.r_[r, v]); signs.append(-1.0)
            r, v = (a_[0] for a_ in kepler(r, v, -h, mu))
        if not want_jac:
            return fwd - np.r_[r, v, m]
        from .kepler_stm import kepler_stm
        S = np.array(starts)
        sg = np.array(signs)
        xf_arr = np.empty_like(S)
        stm_arr = np.empty((len(S), 6, 6))
        for jj in range(len(S)):
            rj, vj, phij = kepler_stm(S[jj, :3], S[jj, 3:], float(sg[jj] * h), float(mu))
            xf_arr[jj] = np.r_[rj, vj]
            stm_arr[jj] = phij

        def fend(x):
            rr = x[:3]
            return np.r_[x[3:], -mu * rr / np.linalg.norm(rr) ** 3]

        def chain(x, m, Jx, Jm, idx, order, sgn):
            k = 0
            for i in order:
                for half in (0, 1):
                    j = idx + k
                    x = xf_arr[j].copy()
                    Jx = stm_arr[j] @ Jx
                    Jx[:, iDT] += fend(x) * (sgn * 0.5)            # d(arc length h)/d(dt) = 1/2
                    k += 1
                    if half == 1:
                        break
                    dv = u[i] * c / m
                    Jdv = np.zeros((3, nv))
                    Jdv[:, iU + 3 * i: iU + 3 * i + 3] = np.eye(3) * c / m
                    Jdv -= np.outer(dv / m, Jm)
                    Jdv[:, iDT] += dv / dt
                    x[3:] += sgn * dv
                    Jx[3:] += sgn * Jdv
                    if tau is None:
                        sn = np.linalg.norm(dv)
                        Js = (dv / sn) @ Jdv if sn > 0 else np.zeros(nv)
                    else:
                        sn = tau[i] * c / m
                        Js = -(sn / m) * Jm
                        Js[iTAU + i] += c / m
                        Js[iDT] += sn / dt
                    e = np.exp(-sgn * sn / veff)
                    Jm = e * Jm - sgn * m * e / veff * Js
                    m = m * e
            return x, m, Jx, Jm

        Jx0 = np.zeros((6, nv)); Jx0[:, iX0:iX0 + 6] = np.eye(6)
        Jm0 = np.zeros(nv); Jm0[iM0] = 1.0
        xf, mf, Jxf, Jmf = chain(self.x0.astype(float), self.m0, Jx0, Jm0, 0, range(nf), 1.0)
        Jx1 = np.zeros((6, nv)); Jx1[:, iX1:iX1 + 6] = np.eye(6)
        Jm1 = np.zeros(nv); Jm1[iM1] = 1.0
        xb, mb, Jxb, Jmb = chain(self.x1.astype(float), m1, Jx1, Jm1, 2 * nf, range(n - 1, nf - 1, -1), -1.0)
        F = np.r_[xf - xb, mf - mb]
        J = np.vstack([Jxf - Jxb, (Jmf - Jmb)[None, :]])
        return F, J

    def solve(self, guess=None, m1_guess=None, maxiter=300):
        """Maximise the final mass subject to zero mismatch and |u_i| <= 1."""
        n = self.nseg
        u0 = np.zeros(3 * n) if guess is None else np.asarray(guess, float).ravel()
        m1 = 0.9 * self.m0 if m1_guess is None else m1_guess
        z0 = np.r_[u0, m1 / self.m0]
        scale = np.r_[np.full(3, 1.0 / C.AU), np.full(3, 1.0 / 30.0), 1.0 / self.m0]

        def cons_eq(z):
            return self.mismatch(z[:-1], z[-1] * self.m0) * scale

        def jac_eq(z):
            _, J = self.mismatch_jacobian(z[:-1], z[-1] * self.m0)
            out = np.empty((7, 3 * n + 1))
            out[:, :3 * n] = J[:, 14:14 + 3 * n]
            out[:, 3 * n] = J[:, 13] * self.m0
            return out * scale[:, None]

        def cons_in(z):
            u = z[:-1].reshape(n, 3)
            return 1.0 - np.sum(u * u, axis=1)

        def jac_in(z):
            u = z[:-1].reshape(n, 3)
            J = np.zeros((n, 3 * n + 1))
            for i in range(n):
                J[i, 3 * i:3 * i + 3] = -2.0 * u[i]
            return J

        r = minimize(lambda z: -z[-1], z0, jac=lambda z: np.r_[np.zeros(3 * n), -1.0], method="SLSQP",
                     constraints=[dict(type="eq", fun=cons_eq, jac=jac_eq), dict(type="ineq", fun=cons_in, jac=jac_in)],
                     bounds=[(-1, 1)] * (3 * n) + [(0.05, 1.0)], options=dict(maxiter=maxiter, ftol=1e-12))
        u = r.x[:-1].reshape(n, 3)
        m1 = r.x[-1] * self.m0
        mm = self.mismatch(u, m1)
        feasible = (np.abs(mm[:3]).max() < 1.0 and np.abs(mm[3:6]).max() < 1e-6 and abs(mm[6]) < 1e-3
                    and np.linalg.norm(u, axis=1).max() <= 1 + 1e-9)
        # success = a feasible leg; optimiser_converged = SLSQP's own optimality flag
        return dict(success=bool(feasible), optimiser_converged=bool(r.success), throttles=u, m_final=float(m1),
                    propellant=float(self.m0 - m1), mismatch=mm, message=r.message)

    def to_trajectory(self, throttles, m1, n_per_arc=20):
        """Segment-node representation: Kepler half-arcs joined at impulse
        nodes (events carry the impulse vector and the mass after it)."""
        from .models import TwoBody
        from .trajectory import Node, Segment, Trajectory
        u = np.asarray(throttles, float).reshape(self.nseg, 3)
        tb = TwoBody(mu=self.mu, center="SUN", frame="ECLIPJ2000")
        tr = Trajectory(scenario="low-thrust:sims-flanagan", fidelity="two-body",
                        meta=dict(nseg=self.nseg, thrust=self.sc.thrust, isp=self.sc.isp, m0=self.m0, m1=float(m1)))
        # burns and masses as in the constraints: with the mass before the burn in the first half of the leg,
        # and, counted back from m1, with the mass after the burn in the second half
        dvs, masses = np.zeros_like(u), np.zeros(self.nseg)
        nf, m = (self.nseg + 1) // 2, self.m0
        for i in range(nf):
            dvs[i] = u[i] * self._dvmax(m)
            m = masses[i] = m * np.exp(-np.linalg.norm(dvs[i]) / self.sc.veff)
        m = float(m1)
        for i in range(self.nseg - 1, nf - 1, -1):
            dvs[i], masses[i] = u[i] * self._dvmax(m), m
            m = m * np.exp(np.linalg.norm(dvs[i]) / self.sc.veff)
        # the chain in the order of time: half arc, impulse, half arc, ...
        r, v = self.x0[:3].copy(), self.x0[3:].copy()
        t = self.t0
        prev = Node(epoch=t)
        for i in range(self.nseg):
            s1 = Segment(tb, t, t + self.dt / 2, np.r_[r, v], kind="kepler")
            s1.propagate(n=n_per_arc)
            r, v = s1.xf[:3], s1.xf[3:]
            dv = dvs[i]
            nd = Node(epoch=t + self.dt / 2, events=[dict(type="dv", vector=dv.tolist(), frame="ECLIPJ2000", mass=float(masses[i]))])
            tr.add_segment(s1, prev, nd)
            v = v + dv
            s2 = Segment(tb, t + self.dt / 2, t + self.dt, np.r_[r, v], kind="kepler")
            s2.propagate(n=n_per_arc)
            r, v = s2.xf[:3], s2.xf[3:]
            end = Node(epoch=t + self.dt)
            tr.add_segment(s2, nd, end)
            prev, t = end, t + self.dt
        return tr


# ------------------------------------------------------------ MGA with low-thrust legs
class MGALowThrust:
    """Multiple gravity assist with Sims-Flanagan low-thrust legs (MGA-LT).

    Decision vector z = [t0, T_1..T_n (days), m_1..m_n (final mass of each leg,
    kg), vinf_dep (3), vinf_in_k / vinf_out_k at each flyby (3 + 3),
    vinf_arr (3, absent for a rendezvous), throttles (3 nseg per leg)].
    Constraints: leg mismatches = 0, |u| <= 1, |vinf_dep| <= vinf_max, unpowered
    flybys (|vinf_in| = |vinf_out|, turn angle <= the turn at rp_min).
    Objective: maximise the final mass. Planet states from SPICE (ECLIPJ2000).
    """

    def __init__(self, sequence, t0, tof, sc: Spacecraft, *, nseg=10, vinf_max=2.0, rendezvous=True,
                 bodies=None, mu=C.GM["SUN"], ephemeris=None, smooth_mass=False):
        from .mga import Body
        self.seq = [s.upper() for s in sequence]
        self.t0b, self.tofb = t0, tof
        self.sc, self.nseg, self.vinf_max, self.rv, self.mu = sc, nseg, vinf_max, rendezvous, mu
        self.bodies = bodies or [Body.planet(s) for s in self.seq]
        self.nl = len(self.seq) - 1
        self.nfb = len(self.seq) - 2
        self._eph = ephemeris
        # smooth_mass: polar throttles u = tau d (tau in [0, 1], |d| = 1); the
        # mass flow is linear in tau, which removes the kink of |u| at coast
        # segments without a degenerate constraint (the "u" slots hold d)
        self.smooth = smooth_mass

    # layout
    def _slices(self):
        n, f = self.nl, self.nfb
        i = 0
        out = {}
        for name, size in (("t0", 1), ("T", n), ("m", n), ("vd", 3), ("vfb", 6 * f), ("va", 0 if self.rv else 3),
                           ("u", 3 * self.nseg * n), ("tau", self.nseg * n if self.smooth else 0)):
            out[name] = slice(i, i + size)
            i += size
        out["n"] = i
        return out

    def state(self, body, mjd):
        from .spice import mjd2000_to_et, state
        if self._eph is not None:
            return np.asarray(self._eph(body, mjd2000_to_et(mjd)))[0]
        return state(body, mjd2000_to_et(mjd), "SUN", "ECLIPJ2000")

    def unpack(self, z):
        S = self._slices()
        T = z[S["T"]]
        ep = z[0] + np.r_[0, np.cumsum(T)]
        vfb = z[S["vfb"]].reshape(self.nfb, 6) if self.nfb else np.zeros((0, 6))
        va = np.zeros(3) if self.rv else z[S["va"]]
        u = z[S["u"]].reshape(self.nl, self.nseg, 3)
        if self.smooth:
            u = z[S["tau"]].reshape(self.nl, self.nseg)[..., None] * u
        return ep, T, z[S["m"]], z[S["vd"]], vfb, va, u

    def legs(self, z):
        ep, T, m, vd, vfb, va, u = self.unpack(z)
        out = []
        for k in range(self.nl):
            p0 = self.state(self.seq[k], ep[k])
            p1 = self.state(self.seq[k + 1], ep[k + 1])
            vout = vd if k == 0 else vfb[k - 1, 3:]
            vin = va if k == self.nl - 1 else vfb[k, :3]
            m0 = self.sc.mass if k == 0 else m[k - 1]
            leg = SimsFlanaganLeg(ep[k] * 86400.0, np.r_[p0[:3], p0[3:] + vout], m0, ep[k + 1] * 86400.0,
                                  np.r_[p1[:3], p1[3:] + vin], self.sc, self.nseg, self.mu)
            out.append((leg, u[k], m[k]))
        return out

    def taus(self, z):
        S = self._slices()
        return z[S["tau"]].reshape(self.nl, self.nseg) if self.smooth else None

    def eq(self, z):
        F = []
        tau = self.taus(z)
        for k, (leg, u, m1) in enumerate(self.legs(z)):
            mm = leg.mismatch(u, m1) if tau is None else leg.mismatch_jacobian(u, m1, tau[k], want_jac=False)
            F.append(np.r_[mm[:3] / C.AU * 100, mm[3:6] / 3.0, mm[6] / self.sc.mass])
        ep, T, m, vd, vfb, va, u = self.unpack(z)
        for k in range(self.nfb):
            F.append([(vfb[k, :3] @ vfb[k, :3] - vfb[k, 3:] @ vfb[k, 3:]) / 25.0])
        if self.smooth:
            d = z[self._slices()["u"]].reshape(-1, 3)
            F.append(np.sum(d * d, axis=1) - 1.0)
        return np.concatenate([np.atleast_1d(f) for f in F])

    def eq_jac(self, z):
        """Exact Jacobian of eq(z): leg mismatches through
        SimsFlanaganLeg.mismatch_jacobian, planet states' time derivatives by
        central differences of the ephemeris (+/- 60 s), flyby rows exact."""
        S = self._slices()
        ep, T, m, vd, vfb, va, u = self.unpack(z)
        n, N = S["n"], self.nseg
        rows = []
        hd = 60.0 / 86400.0

        def pdot(body, mjd):
            return (self.state(body, mjd + hd) - self.state(body, mjd - hd)) / (2 * hd)      # per day
        scale = np.r_[np.full(3, 100.0 / C.AU), np.full(3, 1.0 / 3.0), 1.0 / self.sc.mass]
        tau = self.taus(z)
        for k, (leg, uk, m1) in enumerate(self.legs(z)):
            _, Jl = leg.mismatch_jacobian(uk, m1, None if tau is None else tau[k])
            Jz = np.zeros((7, n))
            # x0 = p0(ep_k) + [0, v_out]; ep_k = t0 + sum T[:k]
            d0 = pdot(self.seq[k], ep[k])
            d1 = pdot(self.seq[k + 1], ep[k + 1])
            A0, A1 = Jl[:, 0:6], Jl[:, 7:13]
            Jz[:, 0] += A0 @ d0 + A1 @ d1
            for j in range(k):
                Jz[:, S["T"].start + j] += A0 @ d0
            for j in range(k + 1):
                Jz[:, S["T"].start + j] += A1 @ d1
            Jz[:, S["T"].start + k] += Jl[:, 14 + 3 * N] * 86400.0 / N   # dt = T_k 86400 / N
            vo = S["vd"] if k == 0 else slice(S["vfb"].start + 6 * (k - 1) + 3, S["vfb"].start + 6 * (k - 1) + 6)
            Jz[:, vo] += A0[:, 3:6]
            if k < self.nl - 1:
                vi = slice(S["vfb"].start + 6 * k, S["vfb"].start + 6 * k + 3)
                Jz[:, vi] += A1[:, 3:6]
            elif not self.rv:
                Jz[:, S["va"]] += A1[:, 3:6]
            if k > 0:
                Jz[:, S["m"].start + k - 1] += Jl[:, 6]
            Jz[:, S["m"].start + k] += Jl[:, 13]
            us = S["u"].start + 3 * N * k
            Ju = Jl[:, 14: 14 + 3 * N]
            if tau is None:
                Jz[:, us: us + 3 * N] += Ju
            else:
                ts = S["tau"].start + N * k
                dk = z[us: us + 3 * N].reshape(N, 3)
                for i in range(N):            # u_i = tau_i d_i
                    Jz[:, us + 3 * i: us + 3 * i + 3] += Ju[:, 3 * i: 3 * i + 3] * tau[k, i]
                    Jz[:, ts + i] += Ju[:, 3 * i: 3 * i + 3] @ dk[i]
                Jz[:, ts: ts + N] += Jl[:, 15 + 3 * N: 15 + 4 * N]
            rows.append(Jz * scale[:, None])
        for k in range(self.nfb):
            g = np.zeros((1, n))
            b0 = S["vfb"].start + 6 * k
            g[0, b0: b0 + 3] = 2 * vfb[k, :3] / 25.0
            g[0, b0 + 3: b0 + 6] = -2 * vfb[k, 3:] / 25.0
            rows.append(g)
        if self.smooth:
            d = z[S["u"]].reshape(-1, 3)
            G = np.zeros((d.shape[0], n))
            for i in range(d.shape[0]):
                G[i, S["u"].start + 3 * i: S["u"].start + 3 * i + 3] = 2 * d[i]
            rows.append(G)
        return np.vstack(rows)

    def ineq_jac(self, z):
        """Jacobian of ineq(z): throttle and launch rows exact, turn-angle rows
        by central differences in the six flyby v_inf components."""
        S = self._slices()
        ep, T, m, vd, vfb, va, u = self.unpack(z)
        n = S["n"]
        g0 = self.ineq(z)
        J = np.zeros((g0.size, n))
        nu = self.nl * self.nseg
        uu = z[S["u"]].reshape(nu, 3)
        for i in range(nu):
            if not self.smooth:
                J[i, S["u"].start + 3 * i: S["u"].start + 3 * i + 3] = -2 * uu[i]
        J[nu, S["vd"]] = -2 * vd
        for k in range(self.nfb):
            b0 = S["vfb"].start + 6 * k
            for j in range(6):
                e = np.zeros(n)
                e[b0 + j] = 1e-7
                J[nu + 1 + k, b0 + j] = (self.ineq(z + e)[nu + 1 + k] - self.ineq(z - e)[nu + 1 + k]) / 2e-7
        return J

    def ineq(self, z):
        ep, T, m, vd, vfb, va, u = self.unpack(z)
        # throttle bound |u| <= 1 (smooth mode: tau <= 1 is a variable bound, rows kept as 0 <= 1)
        thr = np.ones(self.nl * self.nseg) if self.smooth else 1.0 - np.sum(u * u, axis=2).ravel()
        g = [thr, [self.vinf_max**2 - vd @ vd]]
        for k in range(self.nfb):
            b = self.bodies[k + 1]
            vi, vo = vfb[k, :3], vfb[k, 3:]
            V2 = max(vi @ vi, 1e-12)
            dmax = 2 * np.arcsin(1 / (1 + b.safe_radius * V2 / b.mu))
            c = (vi @ vo) / np.sqrt(V2 * max(vo @ vo, 1e-12))
            g.append([c - np.cos(dmax)])                      # turn angle <= dmax
        return np.concatenate([np.atleast_1d(x) for x in g])

    def bounds(self):
        S = self._slices()
        lo, hi = np.full(S["n"], -np.inf), np.full(S["n"], np.inf)
        lo[0], hi[0] = self.t0b
        lo[S["T"]], hi[S["T"]] = [t[0] for t in self.tofb], [t[1] for t in self.tofb]
        lo[S["m"]], hi[S["m"]] = 0.2 * self.sc.mass, self.sc.mass
        for name in ("vd", "vfb", "va"):
            lo[S[name]], hi[S[name]] = -12.0, 12.0
        lo[S["u"]], hi[S["u"]] = -1.0, 1.0
        lo[S["tau"]], hi[S["tau"]] = 0.0, 1.0
        return lo, hi

    def guess(self, t0, tofs, mass_fraction=0.85):
        """Ballistic (Lambert) initial guess with zero throttles."""
        import halo._kernels as K
        S = self._slices()
        z = np.zeros(S["n"])
        z[0] = t0
        z[S["T"]] = tofs
        ep = t0 + np.r_[0, np.cumsum(tofs)]
        z[S["m"]] = self.sc.mass * mass_fraction ** (np.arange(self.nl) + 1)
        vfb = np.zeros((self.nfb, 6))
        for k in range(self.nl):
            p0, p1 = self.state(self.seq[k], ep[k]), self.state(self.seq[k + 1], ep[k + 1])
            v1, v2, nsol, _ = K.md_lambert(p0[:3], p1[:3], tofs[k] * 86400.0, self.mu, 0, 0)
            if k == 0:
                vd = v1[:, 0] - p0[3:]
                z[S["vd"]] = vd * min(1.0, self.vinf_max / max(np.linalg.norm(vd), 1e-9))
            else:
                vfb[k - 1, 3:] = v1[:, 0] - p0[3:]
            if k < self.nl - 1:
                vfb[k, :3] = v2[:, 0] - p1[3:]
            elif not self.rv:
                z[S["va"]] = v2[:, 0] - p1[3:]
        if self.nfb:
            z[S["vfb"]] = vfb.ravel()
        if self.smooth:
            z[S["u"]] = np.tile([1.0, 0.0, 0.0], self.nl * self.nseg)
        return z

    def smooth_from(self, z):
        """Decision vector of this smooth_mass problem from one of the same
        problem with Cartesian throttles: tau = |u|, d = u / |u| (d = x axis
        where u = 0)."""
        if not self.smooth:
            raise ValueError("smooth_from needs smooth_mass=True")
        S = self._slices()
        n_old = S["n"] - (S["tau"].stop - S["tau"].start)
        z = np.asarray(z, float)
        if z.size != n_old:
            raise ValueError("z is not a Cartesian-throttle vector of the same problem")
        out = np.zeros(S["n"])
        out[: S["u"].start] = z[: S["u"].start]
        u = z[S["u"].start: S["u"].stop].reshape(-1, 3)
        tau = np.linalg.norm(u, axis=1)
        d = np.where(tau[:, None] > 1e-12, u / np.maximum(tau, 1e-300)[:, None], [1.0, 0.0, 0.0])
        out[S["u"]] = d.ravel()
        out[S["tau"]] = np.clip(tau, 0.0, 1.0)
        return out

    def cartesian_from(self, z):
        """Inverse of smooth_from: u = tau d."""
        S = self._slices()
        d = z[S["u"]].reshape(-1, 3)
        tau = z[S["tau"]]
        out = np.r_[z[: S["u"].start], (tau[:, None] * d).ravel()]
        return out

    def solve_certified(self, z0, maxiter=3000, history=60):
        """Two stages: the Cartesian-throttle problem (exact Jacobians, best
        feasible iterate, coast phase), then the same problem with polar
        throttles u = tau d (smooth mass flow) started from it, solved by IPOPT
        with an L-BFGS history of `history` pairs. When IPOPT reports a locally
        optimal point the result is a KKT point of the polar problem, which is
        equivalent to the original one (certified = True; a local optimum).
        Returns the polar result plus z_cartesian for this (Cartesian) problem."""
        if self.smooth:
            raise ValueError("call solve_certified on the Cartesian-throttle problem")
        r1 = self.solve(z0, maxiter=maxiter)
        ps = MGALowThrust(self.seq, self.t0b, self.tofb, self.sc, nseg=self.nseg, vinf_max=self.vinf_max,
                          rendezvous=self.rv, bodies=self.bodies, mu=self.mu, ephemeris=self._eph, smooth_mass=True)
        r2 = ps.solve(ps.smooth_from(r1["z"]), maxiter=maxiter,
                      nlp_options=dict(limited_memory_max_history=history))
        if not r2["feasible"] or (not r2["success"] and r2["m_final"] < r1["m_final"]):
            r1.update(certified=False, stage1=None)
            return r1
        r2.update(certified=bool(r2["success"]), z_cartesian=ps.cartesian_from(r2["z"]), stage1_m_final=r1["m_final"],
                  stage1_message=r1["message"])
        return r2

    def guess_from_mga(self, prob, x):
        """Initial guess from a ballistic MGA (direct encoding) solution of the
        same sequence: its epochs and Lambert v_inf, zero throttles."""
        x = np.asarray(x, float)
        return self.guess(float(x[0]), list(x[1:len(self.seq)]))

    def solve(self, z0, maxiter=1000, coast_phase=True, jac="exact", nlp_options=None):
        """IPOPT in normalised coordinates (every variable mapped to [0, 1]
        through its bounds), exact constraint Jacobians (jac='exact', see
        eq_jac / ineq_jac) or forward differences (jac='fd'). When IPOPT
        stops without convergence, the best feasible point evaluated during the
        run is returned if it beats the last iterate (best_feasible_iterate).
        coast_phase: then segments with |u| < 1e-3 are fixed at zero thrust
        and IPOPT runs again; the mass flow ~ |u| has a kink at u = 0 that
        keeps the first run from converging when the optimum has coasts. A
        converged second run is a KKT point for that coast structure."""
        from cyipopt import minimize_ipopt
        from scipy.optimize import approx_fprime
        S = self._slices()
        im = S["m"].stop - 1
        lo, hi = self.bounds()
        w = hi - lo

        def Z(x):
            return lo + x * w

        def fobj(x):
            return -Z(x)[im] / self.sc.mass

        def gobj(x):
            g = np.zeros(x.size)
            g[im] = -w[im] / self.sc.mass
            return g

        best = dict(f=np.inf, x=None)

        def eqx(x):
            F = self.eq(Z(x))
            # remember the best feasible point evaluated: IPOPT returns its last
            # iterate, which after a stall can be worse than earlier ones
            if np.abs(F).max() < 1e-6 and fobj(x) < best["f"] and self.ineq(Z(x)).min() > -1e-7:
                best.update(f=fobj(x), x=x.copy())
            return F

        def inx(x):
            return self.ineq(Z(x))

        jac_mode = jac

        def jac(fun):
            if jac_mode == "exact":
                exact = self.eq_jac if fun is eqx else self.ineq_jac
                return lambda x: exact(Z(x)) * w
            return lambda x: np.atleast_2d(approx_fprime(x, fun, 1e-8))
        def run(x0, bnds):
            return minimize_ipopt(fobj, x0, jac=gobj, bounds=bnds,
                                  constraints=[dict(type="eq", fun=eqx, jac=jac(eqx)),
                                               dict(type="ineq", fun=inx, jac=jac(inx))],
                                  options={"hessian_approximation": "limited-memory", "max_iter": maxiter,
                                           "tol": 1e-8, "constr_viol_tol": 1e-9, "print_level": 0, "sb": "yes",
                                           **(nlp_options or {})})

        def feasible(z):
            # scaled residual 1e-5: ~15 km, 3 cm/s, 0.015 kg for a 1500 kg spacecraft
            return np.abs(self.eq(z)).max() < 1e-5 and self.ineq(z).min() > -1e-6

        def pick(r):
            z = Z(r.x)
            if r.success or best["x"] is None or (feasible(z) and fobj(r.x) <= best["f"]):
                return z, False
            return Z(best["x"]), True

        x0 = np.clip((np.asarray(z0, float) - lo) / w, 0, 1)
        r = run(x0, [(0.0, 1.0)] * x0.size)
        z, from_best = pick(r)
        phase, coasts = 1, []
        if coast_phase and not r.success and not self.smooth:
            u = z[S["u"]].reshape(-1, 3)
            coasts = [int(k) for k in np.nonzero(np.linalg.norm(u, axis=1) < 1e-3)[0]]
            if coasts:
                idx = np.array([S["u"].start + 3 * k + c for k in coasts for c in range(3)])
                zc = z.copy()
                zc[idx] = 0.0
                y0 = (zc - lo) / w
                bnds = [(0.0, 1.0)] * x0.size
                for i in idx:
                    bnds[i] = (y0[i], y0[i])
                f_before = fobj((z - lo) / w)
                r2 = run(np.clip(y0, 0, 1), bnds)
                z2, fb2 = pick(r2)
                if feasible(z2) and (r2.success or fobj((z2 - lo) / w) < f_before):
                    z, from_best, r, phase = z2, fb2, r2, 2
        feas = feasible(z)
        ep, T, m, vd, vfb, va, u = self.unpack(z)
        return dict(z=z, feasible=bool(feas), m_final=float(m[-1]), epochs=ep, tof=T, vinf_dep=float(np.linalg.norm(vd)),
                    message=r.message.decode() if isinstance(r.message, bytes) else str(r.message),
                    success=bool(r.success), max_eq=float(np.abs(self.eq(z)).max()), best_feasible_iterate=from_best,
                    phase=phase, coast_segments=coasts)
