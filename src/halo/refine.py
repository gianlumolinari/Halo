"""Scenario A step 5: refine a patched-conic MGA / MGA-1DSM solution in the
ephemeris N-body model by multiple shooting.

Patch points (heliocentric, ECLIPJ2000):
  * departure: on the launch hyperbola's asymptote at d_dep from the Earth
  * along each leg: samples of the patched-conic Kepler arcs (away from planets)
  * each DSM: a patch point where an impulse is allowed (position continuity)
  * each flyby: the periapsis of the planet-relative hyperbola (from the
    v_inf turn) and two points on the hyperbola at -/+ dt_fb
  * arrival: the periapsis of the capture hyperbola (orbit insertion) or the
    planet-relative hyperbola point at d_arr (flyby / rendezvous)
The Sun-centred model carries every planet of the sequence (and Jupiter,
Saturn) as point masses, so the flybys are integrated, not patched.
"""
from __future__ import annotations

import numpy as np

from . import constants as C
from . import spice
from .models import EphemerisNBody
from .propagate import kepler
from .shooting import MultipleShooting


def _hyperbola_states(vin_inf, vout_inf, mu, rp=None):
    """Planet-relative periapsis state of the flyby turning vin_inf into vout_inf."""
    a, b = np.linalg.norm(vin_inf), np.linalg.norm(vout_inf)
    V = 0.5 * (a + b)
    ui, uo = vin_inf / a, vout_inf / b
    delta = np.arccos(np.clip(ui @ uo, -1, 1))
    if rp is None:
        rp = mu / V**2 * (1 / np.sin(delta / 2) - 1)
    rhat = ui - uo
    rhat /= np.linalg.norm(rhat)
    vhat = ui + uo
    vhat /= np.linalg.norm(vhat)
    vp = np.sqrt(V**2 + 2 * mu / rp)
    return np.r_[rp * rhat, vp * vhat], rp


from dataclasses import dataclass, field  # noqa: E402


@dataclass
class Terminal:
    """Terminal encounter condition of a refined leg, declared before the run.

    kind 'flyby': the leg ends at the periapsis of the hyperbola with the
      patched-conic incoming v_inf, periapsis radius rp [km] and B-plane angle
      beta [rad] (T = S x k, R = S x T); the target's gravity is integrated.
    kind 'entry': the leg ends at the inbound crossing of r_entry [km] around
      the Earth with flight-path angle gamma_deg (< 0) and B-plane angle beta.
    kind 'rendezvous' / 'capture': the patched-conic end point (target
      position / capture periapsis).
    Tolerances: tol_rp_km, tol_beta_deg (flyby), tol_alt_km, tol_gamma_deg
    (entry), tol_pos_km (rendezvous position)."""
    kind: str = "rendezvous"
    rp: float | None = None
    beta: float | None = None          # None: the natural approach plane (from a position-pinned solve)
    r_entry: float = C.RADIUS["EARTH"] + 125.0
    gamma_deg: float = -8.2
    tol_rp_km: float = 1.0
    tol_beta_deg: float = 0.1
    tol_alt_km: float = 1.0
    tol_gamma_deg: float = 0.05
    tol_pos_km: float = 1.0
    tol_vel_ms: float = 1.0
    meta: dict = field(default_factory=dict)


def entry_interface_state(vinf, r_entry, gamma_deg, beta, mu):
    """Planet-relative state at the inbound crossing of r_entry on the
    hyperbola with incoming asymptote vinf, flight-path angle gamma (< 0) at
    r_entry and B-plane angle beta; also returns the time from that crossing
    to periapsis [s]."""
    V = np.linalg.norm(vinf)
    v_e = np.sqrt(V * V + 2 * mu / r_entry)
    h = r_entry * v_e * np.cos(np.radians(gamma_deg))
    p = h * h / mu
    e = np.sqrt(1 + V * V * h * h / mu**2)
    rp = p / (1 + e)
    per = periapsis_from_bplane(vinf, rp, beta, mu)
    a = mu / (V * V)
    F = np.arccosh((r_entry / a + 1) / e)
    t = np.sqrt(a**3 / mu) * (e * np.sinh(F) - F)
    r, v = kepler(per[:3], per[3:], -t, mu)
    return np.r_[r[0], v[0]], float(t), float(rp)


def hyperbolic_lag(V, rp, mu, r):
    """Time from radius r to periapsis on the hyperbola (v_inf V, periapsis rp)
    minus the straight-line time r / V of the patched conic, which reaches the
    planet's centre at the node epoch: the periapsis epoch that keeps the
    approach point at radius r in step with the patched arc is node + lag."""
    e = 1 + rp * V * V / mu
    a = mu / (V * V)
    F = np.arccosh(max((r / a + 1) / e, 1.0))
    return float(np.sqrt(a**3 / mu) * (e * np.sinh(F) - F) - r / V)


def crossing_conditions(rel, mu, R_body):
    """Altitude, radial-velocity sign, speed and flight-path angle of a
    planet-relative state (an entry needs the radial velocity < 0)."""
    r, v = np.asarray(rel[:3], float), np.asarray(rel[3:], float)
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    vr = r @ v / rn
    return dict(altitude_km=float(rn - R_body), radial_velocity=float(vr), inbound=bool(vr < 0), speed=float(vn),
                gamma_deg=float(np.degrees(np.arcsin(np.clip(vr / vn, -1, 1)))))


def mga_patch_points(prob, x, *, per_leg=4, dt_fb_days=None, d_dep=1.0e6, return_flybys=False, terminal=None):
    """Patch states (n, 6) [km, km/s], epochs (n,) [TDB s] and the indices of
    patch points that allow an impulse."""
    d = prob.decode(x)
    et_nodes = spice.mjd2000_to_et(d["epochs"])
    mu_s = prob.mu_sun
    seq = prob.sequence
    bodies = prob.bodies
    pts, ets, dv_idx = [], [], []

    def planet(b, et):
        return spice.state(b, et, "SUN", "ECLIPJ2000")

    # departure on the asymptote (a planet), or from the body itself (a small body: no sphere of influence)
    vinf0 = d["v_out"][0] - d["v_planet"][0]
    V0 = np.linalg.norm(vinf0)
    small_dep = bodies[0].mu < 1.0
    if small_dep:
        dt_dep = 0.0
        pts.append(planet(seq[0], et_nodes[0]) + np.r_[np.zeros(3), vinf0])
        ets.append(et_nodes[0])
    elif V0 < 2.0:
        # slow escape: first patch on the outgoing hyperbola from a 200 km perigee (not on the straight
        # asymptote), near the sphere of influence, in step with the patched arc (hyperbolic time lag)
        mu0 = bodies[0].mu
        if V0 < 1e-3:
            raise ValueError(f"launch v_inf {V0:.4f} km/s: no escape hyperbola")
        soi = C.SMA.get(seq[0], 1.5e8) * (mu0 / C.GM["SUN"]) ** 0.4
        r_dep = 0.9 * soi
        rp0 = bodies[0].radius + 200.0
        per_in = periapsis_from_bplane(-vinf0, rp0, 0.0, mu0)
        per_out = np.r_[per_in[:3], -per_in[3:]]              # time reversal: outgoing asymptote vinf0
        e_h, a_h = 1 + rp0 * V0 * V0 / mu0, mu0 / (V0 * V0)
        F = np.arccosh((r_dep / a_h + 1) / e_h)
        th = np.sqrt(a_h**3 / mu0) * (e_h * np.sinh(F) - F)
        et_per = et_nodes[0] - hyperbolic_lag(V0, rp0, mu0, r_dep)
        r_b, v_b = kepler(per_out[:3], per_out[3:], th, mu0)
        dt_dep = et_per + th - et_nodes[0]
        pts.append(planet(seq[0], et_per + th) + np.r_[r_b[0], v_b[0]])
        ets.append(et_per + th)
    else:
        # departure point on the asymptote, at most 4 days out (slow departures
        # would otherwise start deep in the Earth's well, far from the asymptote)
        dt_dep = min(d_dep / max(V0, 1e-3), 4.0 * C.DAY)
        d_dep = max(V0, 1e-3) * dt_dep
        et0 = et_nodes[0] + dt_dep
        pts.append(planet(seq[0], et0) + np.r_[d_dep * vinf0 / max(V0, 1e-9), vinf0])
        ets.append(et0)
    dt_fb = {}
    for k in range(1, len(seq)):
        mu = bodies[k].mu
        vin = d["v_in"][k] - d["v_planet"][k]
        if dt_fb_days is None:
            # a few hours to days: inside the sphere of influence, scaled by v_inf
            soi = C.SMA.get(seq[k], 1.5e8) * (mu / C.GM["SUN"]) ** 0.4
            dt_fb[k] = 0.3 * soi / max(np.linalg.norm(vin), 0.5)
            if terminal is not None and terminal.kind == "entry" and k == len(seq) - 1:
                dt_fb[k] = soi / max(np.linalg.norm(vin), 0.5)     # approach patches from the sphere of influence
        else:
            dt_fb[k] = dt_fb_days * C.DAY
    fb_dv = set()
    peri = []
    for k in range(len(seq) - 1):
        # leg k: from node k to node k+1 (Kepler arcs of the patched-conic solution)
        t_start = et_nodes[k] + (dt_fb[k] if k > 0 else dt_dep)
        t_end = et_nodes[k + 1] - dt_fb[k + 1]
        r_k, v_k = d["r"][k], d["v_out"][k]
        segs = [(et_nodes[k], r_k, v_k, t_start, t_end, False)]
        if prob.encoding == "mga-1dsm":
            t_dsm = float(spice.mjd2000_to_et(d["t_dsm"][k]))
            import halo._kernels as K
            v1, _, nsol, _ = K.md_lambert(d["r_dsm"][k], d["r"][k + 1], et_nodes[k + 1] - t_dsm, mu_s, 0, prob.maxrev)
            rr, vv = kepler(r_k, v_k, t_dsm - et_nodes[k], mu_s)
            j = int(np.argmin(np.linalg.norm(v1[:, :nsol].T - vv[0], axis=1)))
            v_after = v1[:, j]
            # absorb only DSMs before the departure point or inside a hyperbola window
            margin = dt_fb[k] if k > 0 else (2.0 * C.DAY if small_dep else dt_dep)
            if t_dsm - et_nodes[k] < margin:
                # DSM inside the departure / flyby window: absorbed by the free
                # departure velocity, or by an impulse at the flyby periapsis
                if k > 0:
                    fb_dv.add(k)
                segs = [(t_dsm, d["r_dsm"][k], v_after, max(t_start, t_dsm), t_end, False)]
            elif et_nodes[k + 1] - t_dsm < dt_fb[k + 1]:
                fb_dv.add(k + 1)
                segs = [(et_nodes[k], r_k, v_k, t_start, t_end, False)]
            else:
                segs = [(et_nodes[k], r_k, v_k, t_start, t_dsm, False),
                        (t_dsm, d["r_dsm"][k], v_after, t_dsm, t_end, True)]
        # patch points per arc: equal shares (the validated default), or in proportion to the arcs'
        # durations when a terminal condition is declared (a DSM hours after a small-body departure would
        # otherwise take half of the leg's patch points)
        if terminal is None:
            n_seg = [max(per_leg // len(segs), 1)] * len(segs)
        else:
            durs = np.array([max(tb - ta, 0.0) for (_, _, _, ta, tb, _) in segs])
            n_seg = np.maximum(1, np.round(per_leg * durs / max(durs.sum(), 1e-9)).astype(int))
        for (t_ref, r0, v0, ta, tb, is_dsm), n_each in zip(segs, n_seg):
            ts = list(np.linspace(ta, tb, n_each + 2)[1:-1])
            if is_dsm:
                ts = [ta] + ts
            for t in ts:
                r, v = kepler(r0, v0, t - t_ref, mu_s)
                pts.append(np.r_[r[0], v[0]])
                ets.append(t)
                if is_dsm and t == ta:
                    dv_idx.append(len(pts) - 1)
        # flyby or arrival at node k+1
        kk = k + 1
        mu = bodies[kk].mu
        vin = d["v_in"][kk] - d["v_planet"][kk]
        if kk < len(seq) - 1:
            vout = d["v_out"][kk] - d["v_planet"][kk]
            per, rp = _hyperbola_states(vin, vout, mu)
            powered = prob.encoding == "mga"
        elif terminal is not None and terminal.kind == "flyby":
            rp = terminal.rp or bodies[kk].safe_radius
            per = periapsis_from_bplane(vin, rp, terminal.beta, mu)
            V = np.linalg.norm(vin)
            et_per = et_nodes[kk] + hyperbolic_lag(V, rp, mu, V * dt_fb[kk])
            r_b, v_b = kepler(per[:3], per[3:], (et_nodes[kk] - dt_fb[kk]) - et_per, mu)
            pts.append(planet(seq[kk], et_nodes[kk] - dt_fb[kk]) + np.r_[r_b[0], v_b[0]])
            ets.append(et_nodes[kk] - dt_fb[kk])
            pts.append(planet(seq[kk], et_per) + per)
            ets.append(et_per)
            terminal.meta["periapsis_epoch_patched"] = float(et_per)
            continue
        elif terminal is not None and terminal.kind == "entry":
            ei, t_ei, rp_ei = entry_interface_state(vin, terminal.r_entry, terminal.meta.get("gamma_used", terminal.gamma_deg),
                                                   terminal.beta, mu)
            # approach hyperbola from the sphere of influence inwards, in step with the patched arc at the
            # outer radius (hyperbolic time lag), then the entry interface itself (full state pinned)
            V = np.linalg.norm(vin)
            r_a = V * dt_fb[kk]
            et_per = et_nodes[kk] + hyperbolic_lag(V, rp_ei, mu, r_a)
            per = periapsis_from_bplane(vin, rp_ei, terminal.beta, mu)
            e_h, a_h = 1 + rp_ei * V * V / mu, mu / (V * V)
            for r in (r_a, r_a / 3, r_a / 10, r_a / 30, r_a / 100):
                if r < 3 * terminal.r_entry:
                    continue
                F = np.arccosh((r / a_h + 1) / e_h)
                th = np.sqrt(a_h**3 / mu) * (e_h * np.sinh(F) - F)
                r_b, v_b = kepler(per[:3], per[3:], -th, mu)
                pts.append(planet(seq[kk], et_per - th) + np.r_[r_b[0], v_b[0]])
                ets.append(et_per - th)
            pts.append(planet(seq[kk], et_per - t_ei) + ei)
            ets.append(et_per - t_ei)
            terminal.meta["entry_search_s"] = 3600.0
            terminal.meta["entry_epoch_patched"] = float(et_per - t_ei)
            per = None
            per = None
            continue
        elif prob.arrival == "orbit":
            rp = prob.rp_target
            # incoming hyperbola periapsis in the plane of v_inf and an arbitrary normal
            n_ = np.cross(vin, [0, 0, 1.0])
            n_ /= np.linalg.norm(n_)
            vout = vin * np.cos(0.5) + np.cross(n_, vin) * np.sin(0.5)
            per, _ = _hyperbola_states(vin, vout, mu, rp=rp)
            powered = False
        else:
            per = None
        if per is not None:
            r_b, v_b = kepler(per[:3], per[3:], -dt_fb[kk], mu)
            pts.append(planet(seq[kk], et_nodes[kk] - dt_fb[kk]) + np.r_[r_b[0], v_b[0]])
            ets.append(et_nodes[kk] - dt_fb[kk])
            pts.append(planet(seq[kk], et_nodes[kk]) + per)
            ets.append(et_nodes[kk])
            if kk < len(seq) - 1:
                peri.append((len(pts) - 1, seq[kk], bodies[kk].safe_radius))
            if powered or kk in fb_dv:
                dv_idx.append(len(pts) - 1)
            if kk < len(seq) - 1:
                r_a, v_a = kepler(per[:3], per[3:], dt_fb[kk], mu)
                pts.append(planet(seq[kk], et_nodes[kk] + dt_fb[kk]) + np.r_[r_a[0], v_a[0]])
                ets.append(et_nodes[kk] + dt_fb[kk])
        else:
            pts.append(np.r_[d["r"][kk], d["v_in"][kk]])
            ets.append(et_nodes[kk])
    o = np.argsort(ets)
    pts, ets = np.array(pts)[o], np.array(ets)[o]
    new = {int(i): int(np.nonzero(o == i)[0][0]) for i in range(len(o))}
    dv_new = sorted(new[i] for i in dv_idx)
    peri_new = [(new[i], b, rmin) for i, b, rmin in peri]
    if return_flybys:
        return pts, ets, dv_new, peri_new
    return pts, ets, dv_new


# ------------------------------------------------- flyby nodes in B-plane form
_POLE = np.array([0.0, 0.0, 1.0])      # ECLIPJ2000 pole: B-plane T axis = S x k / |S x k|


def _cross(a, b):
    """np.cross for two single vectors, about ten times faster."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def periapsis_from_bplane(vinf, rp, beta, mu):
    """Planet-relative periapsis state of the hyperbola with incoming asymptote
    vinf (vector), periapsis radius rp and B-plane angle beta (from T towards R,
    T = S x k / |S x k|, R = S x T, k the ecliptic pole)."""
    vinf = np.asarray(vinf, float)
    V = np.sqrt(vinf @ vinf)
    S = vinf / V
    T = _cross(S, _POLE)
    T /= np.sqrt(T @ T)
    R = _cross(S, T)
    B = np.cos(beta) * T + np.sin(beta) * R
    s = 1.0 / (1.0 + rp * V * V / mu)            # sin(delta/2) = 1/e
    c = np.sqrt(1.0 - s * s)
    p = s * S + c * B                             # periapsis direction
    q = c * S - s * B                             # velocity direction at periapsis
    return np.r_[rp * p, np.sqrt(V * V + 2.0 * mu / rp) * q]


def bplane_from_state(rel, mu):
    """Inverse of periapsis_from_bplane for the osculating hyperbola of a
    planet-relative state (exact at periapsis; elsewhere the periapsis of the
    same conic). Returns (vinf vector, rp, beta)."""
    r, v = np.asarray(rel[:3], float), np.asarray(rel[3:], float)
    rn = np.sqrt(r @ r)
    V2 = v @ v - 2.0 * mu / rn
    if V2 <= 0:
        raise ValueError("planet-relative state is not hyperbolic")
    V = np.sqrt(V2)
    evec = ((v @ v - mu / rn) * r - (r @ v) * v) / mu
    e = np.sqrt(evec @ evec)
    p = evec / e
    h = np.cross(r, v)
    q = np.cross(h / np.sqrt(h @ h), p)
    s = 1.0 / e
    c = np.sqrt(1.0 - s * s)
    S = s * p + c * q
    B = c * p - s * q
    T = np.cross(S, _POLE)
    T /= np.sqrt(T @ T)
    R = np.cross(S, T)
    return V * S, mu / V2 * (e - 1.0), float(np.arctan2(B @ R, B @ T))


SMOOTHING_KM_S = (0.1, 0.01, 0.001)       # rounding of |dv| at 0 in the successive minimisations


class FlybyChart:
    """Reparameterisation of a MultipleShooting decision vector X in which the
    state of every flyby periapsis node k is given by (v_inf (3), r_p,
    B-plane angle) relative to the planet at the node epoch t_k:
        x_k = x_planet(t_k) + periapsis_from_bplane(v_inf, r_p, beta)
    The periapsis condition then holds by construction and the minimum flyby
    radius is a simple bound on r_p. P = [X without those states, 5 per flyby];
    the box (lo, hi) is the trust box of X for the kept entries, and for each
    flyby v_inf +/- (0.25 |v_inf| + 0.5 km/s), r_p in [r_min, 3 max(r_p, r_min)],
    beta +/- pi. dX/dP: the chart by central differences, planet motion by
    central differences of the SPICE state (both closed-form, error ~1e-12)."""

    def __init__(self, ms, eph, nodes, X0, lo_X, hi_X):
        if not ms.free_epochs:
            raise ValueError("FlybyChart needs free node epochs")
        self.ms, self.eph, self.nodes = ms, eph, list(nodes)
        N = ms.N
        slots = {i for k, *_ in self.nodes for i in range(6 * k, 6 * k + 6)}
        self.keep = np.array([i for i in range(X0.size) if i not in slots], int)
        self.nk, self.nX = self.keep.size, X0.size
        self.it_pos = {k: int(np.searchsorted(self.keep, 7 * N + k)) for k, *_ in self.nodes}
        pf, lf, hf = [], [], []
        for k, body, mu, rmin in self.nodes:
            rel = X0[6 * k: 6 * k + 6] - self.planet(body, X0[7 * N + k])[0]
            vinf, rp, beta = bplane_from_state(rel, mu)
            dv = 0.25 * np.linalg.norm(vinf) + 0.5 / eph.vstar
            pf += [*vinf, rp, beta]
            lf += [*(vinf - dv), rmin, beta - np.pi]
            hf += [*(vinf + dv), 3.0 * max(rp, rmin), beta + np.pi]
        self.p0 = np.r_[X0[self.keep], pf]
        self.lo = np.r_[lo_X[self.keep], lf]
        self.hi = np.r_[hi_X[self.keep], hf]

    def planet(self, body, tau, h=600.0):
        """Planet state in model units at model time tau and its tau-derivative."""
        eph = self.eph
        et = float(eph.et(tau))
        st = [eph.from_dim(spice.state(body, e, "SUN", "ECLIPJ2000")) for e in (et, et - h, et + h)]
        return st[0], (st[2] - st[1]) / (eph.tau(et + h) - eph.tau(et - h))

    def to_X(self, P):
        X = np.zeros(self.nX)
        X[self.keep] = P[: self.nk]
        N = self.ms.N
        for j, (k, body, mu, _) in enumerate(self.nodes):
            q = P[self.nk + 5 * j: self.nk + 5 * j + 5]
            X[6 * k: 6 * k + 6] = self.planet(body, X[7 * N + k])[0] + periapsis_from_bplane(q[:3], q[3], q[4], mu)
        return X

    def from_X(self, X):
        N = self.ms.N
        pf = []
        for k, body, mu, _ in self.nodes:
            vinf, rp, beta = bplane_from_state(X[6 * k: 6 * k + 6] - self.planet(body, X[7 * N + k])[0], mu)
            pf += [*vinf, rp, beta]
        return np.r_[X[self.keep], pf]

    def jac(self, P):
        J = np.zeros((self.nX, P.size))
        J[self.keep, np.arange(self.nk)] = 1.0
        N = self.ms.N
        for j, (k, body, mu, _) in enumerate(self.nodes):
            c0 = self.nk + 5 * j
            q = P[c0: c0 + 5].copy()
            V = np.linalg.norm(q[:3])
            hs = np.array([1e-6 * V] * 3 + [1e-6 * q[3], 1e-6])
            for m in range(5):
                qp, qm = q.copy(), q.copy()
                qp[m] += hs[m]
                qm[m] -= hs[m]
                J[6 * k: 6 * k + 6, c0 + m] = (periapsis_from_bplane(qp[:3], qp[3], qp[4], mu)
                                               - periapsis_from_bplane(qm[:3], qm[3], qm[4], mu)) / (2 * hs[m])
            J[6 * k: 6 * k + 6, self.it_pos[k]] = self.planet(body, P[self.it_pos[k]])[1]
        return J

    def restore_feasibility(self, tol=1e-10, maxiter=30):
        """Minimum-norm Newton on the continuity residual in the normalised chart
        variables, so that the NLP starts continuous with every flyby node at
        periapsis. Updates p0; returns the Newton result."""
        from .solvers import newton
        lo, w = self.lo, self.hi - self.lo

        def fun(y):
            P = lo + y * w
            F, JF, _ = self.ms.residual(self.to_X(P))
            return F, np.asarray(JF @ self.jac(P)) * w
        r = newton(fun, (self.p0 - lo) / w, tol=tol, maxiter=maxiter)
        if r.converged:
            self.p0 = lo + r.x * w
        return r


def refine_mga(prob, x, *, per_leg=4, bodies=None, tol=1e-9, verbose=False, max_step=None, mode="feasibility",
               vinf_dep_max=None, maxiter=60, nlp="reduced", terminal: Terminal | None = None):
    """Multiple-shooting refinement of an MGA / MGA-1DSM solution in the
    Sun-centred DE440 point-mass model. Returns (ShootingResult, info).

    mode 'feasibility': minimum-norm correction of the patched-conic guess.
    mode 'min-dv': then minimise DSMs + arrival impulse (+ launch v_inf when
    prob.add_vinf_dep, or its excess over vinf_dep_max otherwise) subject to
    continuity, flyby periapsis altitude >= safe radius and the periapsis
    condition at each flyby patch. The NLP end point is accepted when, after a
    feasibility polish, it is continuous, its integrated flybys stay above the
    safe radii and its total Delta-v is lower; otherwise the feasibility
    solution is returned with the diagnostics in res.info["min_dv_rejected"].
    The solver's own message is kept in res.info["nlp_message"].

    nlp (min-dv): 'reduced' (halo.solvers.reduced_newton) gives every flyby
    periapsis node by (v_inf, r_p, B-plane angle) and its epoch (FlybyChart),
    so the periapsis condition holds by construction and the altitude floor is
    a bound on r_p; 'trust-constr' (SciPy) keeps Cartesian patch states with
    the periapsis equality and altitude inequality constraints."""
    if terminal is not None and terminal.kind == "entry" and not terminal.meta.get("_inner"):
        return _refine_entry(prob, x, terminal, dict(per_leg=per_leg, bodies=bodies, tol=tol, verbose=verbose,
                                                     max_step=max_step, mode=mode, vinf_dep_max=vinf_dep_max,
                                                     maxiter=maxiter, nlp=nlp))
    if terminal is not None and terminal.kind in ("flyby", "entry") and terminal.beta is None:
        terminal.beta = _natural_beta(prob, x, per_leg, bodies, tol, maxiter, terminal)
        terminal.meta["beta_source"] = "natural approach plane"
    pts, ets, dv_idx, peri = mga_patch_points(prob, x, per_leg=per_leg, return_flybys=True, terminal=terminal)
    plist = list(dict.fromkeys([s for s in prob.sequence] + ["JUPITER", "SATURN"]))
    if "EARTH" in plist and "MOON" not in plist:
        plist.append("MOON")
    plist = list(bodies or plist)
    # small bodies (no GM in the table, negligible mass) are not perturbers
    plist = [b for b in plist if b in C.GM or b + "_BARYCENTER" in C.GM]
    gm = {b: C.GM.get(b, C.GM.get(b + "_BARYCENTER")) for b in plist}
    for b in ("MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE"):
        if b in gm:
            gm[b] = C.GM[b + "_BARYCENTER"]
    gm["SUN"] = C.GM["SUN"]
    et_ref = ets[0]
    span = (-5.0, (ets[-1] - et_ref) / C.DAY + 5.0)
    eph = EphemerisNBody(center="SUN", bodies=tuple(plist), et_ref=et_ref, lstar=C.AU, frame="ECLIPJ2000",
                         span=span, seg_days=2.0, ncoef=12, gm=gm, slot=8)
    X = eph.from_dim(pts)
    t = eph.tau(ets)
    T = np.diff(t)
    # end point pinned: capture periapsis, target position, or the declared flyby periapsis / entry interface
    capture = prob.arrival in ("orbit", "rendezvous") or (terminal is not None and terminal.kind in ("flyby", "entry"))
    ms = MultipleShooting(eph, X[:-1], t[:-1], T, free_epochs=True, dv_nodes=[i for i in dv_idx if 0 < i < len(T)],
                          fix_first="position", fix_first_epoch=True, rtol=1e-12, atol=1e-13,
                          fix_last=(("state" if terminal is not None and terminal.kind == "flyby"
                                     else "position") if capture else None),
                          last_target=X[-1] if capture else None,
                          last_epoch=float(t[-1]) if capture else None)
    F0 = ms.residual(ms.pack(ms.x0, ms.T0, ms.t0), want_jac=False)[0]
    res = ms.solve("feasibility", tol=tol, verbose=verbose, maxiter=maxiter, max_step=max_step)
    if not res.converged and ms.fix_last == "state":
        # continuation: pin the end position first, then the full terminal state from that solution
        kw_ms = dict(free_epochs=True, dv_nodes=ms.dv_nodes, fix_first="position", fix_first_epoch=True,
                     rtol=1e-12, atol=1e-13, last_target=X[-1], last_epoch=float(t[-1]))
        ms_p = MultipleShooting(eph, X[:-1], t[:-1], T, fix_last="position", **kw_ms)
        r1 = ms_p.solve("feasibility", tol=tol, verbose=verbose, maxiter=maxiter, max_step=max_step)
        if r1.converged:
            ms = MultipleShooting(eph, r1.states, r1.epochs, r1.durations, fix_last="state", **kw_ms)
            res = ms.solve("feasibility", tol=tol, verbose=verbose, maxiter=maxiter, max_step=max_step)
            res.info["continuation"] = "end position first, then the full terminal state"
    if mode == "min-dv" and res.converged:
        res = _min_dv(prob, ms, res, eph, et_ref, vinf_dep_max, tol, maxiter, nlp, peri)
    info = dict(initial_gap=float(np.linalg.norm(F0)), n_patch=len(pts), dv_nodes=dv_idx, eph=eph, flybys=peri,
                dv_km_s=res.dv * eph.vstar, patched_conic=prob.decode(x))
    info.update(summarise(prob, res, eph))
    info["repropagation"] = repropagate(res, eph)
    info["terminal"] = terminal_report(prob, res, eph, terminal, X[-1] if capture else None)
    info["optimizer"] = dict(converged=bool(res.converged), iterations=int(res.iterations),
                             residual=float(res.residuals[-1]) if res.residuals else float("nan"),
                             mode=mode, nlp_message=res.info.get("nlp_message"),
                             min_dv_rejected=bool(res.info.get("min_dv_rejected")))
    rp_ = info["repropagation"]
    info["accepted"] = bool(res.converged and rp_["max_position_error_km"] < (terminal.tol_pos_km if terminal else 1.0)
                            and info["terminal"]["ok"])
    return res, info


def _refine_entry(prob, x, terminal, kw, max_iter=8):
    """Direct entry: the entry-interface position is pinned (velocity free, so
    the v_inf vector is not over-constrained) and the aimed flight-path angle
    is corrected by a secant iteration until the integrated crossing has the
    declared angle within its tolerance."""
    import copy
    g_target = terminal.gamma_deg
    g_used, prev, best = g_target, None, None
    for _ in range(max_iter):
        t_in = copy.deepcopy(terminal)
        t_in.meta = dict(terminal.meta, _inner=True, gamma_used=g_used)
        res, info = refine_mga(prob, x, terminal=t_in, **kw)
        terminal.beta = t_in.beta
        g_act = info["terminal"].get("gamma_deg")
        best = (res, info)
        if g_act is None or not res.converged:
            break
        err = g_target - g_act
        if abs(err) <= terminal.tol_gamma_deg:
            break
        if prev is None:
            g_next = g_used + err
        else:
            g0, a0 = prev
            slope = (g_act - a0) / (g_used - g0) if abs(g_used - g0) > 1e-12 else 1.0
            g_next = g_used + err / (slope if abs(slope) > 1e-3 else 1.0)
        prev, g_used = (g_used, g_act), g_next
    terminal.meta["gamma_used"] = g_used
    best[1]["terminal"]["gamma_aimed_internally"] = float(g_used)
    return best


def _natural_beta(prob, x, per_leg, bodies, tol, maxiter, terminal):
    """B-plane angle of the approach when only the end position is pinned (the
    orientation that costs least to keep); 0 if that solve fails."""
    import copy
    t0 = copy.deepcopy(terminal)
    t0.beta = 0.0
    try:
        pts, ets, dv_idx, _ = mga_patch_points(prob, x, per_leg=per_leg, return_flybys=True, terminal=t0)
        eph = _eph_for(prob, ets, bodies)
        X = eph.from_dim(pts)
        t = eph.tau(ets)
        ms = MultipleShooting(eph, X[:-1], t[:-1], np.diff(t), free_epochs=True,
                              dv_nodes=[i for i in dv_idx if 0 < i < len(t) - 1], fix_first="position",
                              fix_first_epoch=True, rtol=1e-12, atol=1e-13, fix_last="position", last_target=X[-1],
                              last_epoch=float(t[-1]))
        r = ms.solve("feasibility", tol=tol, maxiter=maxiter)
        if not r.converged:
            return 0.0
        # first approach patch inside the sphere of influence
        body = prob.sequence[-1]
        mu = prob.bodies[-1].mu
        for i in range(len(r.states)):
            et = float(eph.et(r.epochs[i]))
            rel = eph.to_dim(r.states[i]) - spice.state(body, et, "SUN", "ECLIPJ2000")
            soi = C.SMA.get(body, 1.5e8) * (mu / C.GM["SUN"]) ** 0.4
            if np.linalg.norm(rel[:3]) < soi * 1.01:
                return float(bplane_from_state(rel, mu)[2])
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _eph_for(prob, ets, bodies=None):
    plist = list(dict.fromkeys([s_ for s_ in prob.sequence] + ["JUPITER", "SATURN"]))
    if "EARTH" in plist and "MOON" not in plist:
        plist.append("MOON")
    plist = list(bodies or plist)
    plist = [b for b in plist if b in C.GM or b + "_BARYCENTER" in C.GM]
    gm = {b: C.GM.get(b, C.GM.get(b + "_BARYCENTER")) for b in plist}
    for b in ("MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE"):
        if b in gm:
            gm[b] = C.GM[b + "_BARYCENTER"]
    gm["SUN"] = C.GM["SUN"]
    return EphemerisNBody(center="SUN", bodies=tuple(plist), et_ref=ets[0], lstar=C.AU, frame="ECLIPJ2000",
                          span=(-5.0, (ets[-1] - ets[0]) / C.DAY + 5.0), seg_days=2.0, ncoef=12, gm=gm, slot=8)


def entry_crossing(eph, x0, t0, t_end, body, r_entry, search_s, n=6000):
    """First crossing of r_entry around `body` after t_end on the trajectory
    integrated from (x0, t0): epoch, inertial and body-relative states. The
    crossing is located on dense output and refined by bisection."""
    from .propagate import propagate
    tt = np.linspace(t0, t_end + search_s / eph.tstar, n)
    s_ = propagate(eph, x0, t0, tt[-1], t_eval=tt, rtol=1e-13, atol=1e-14)
    ets = eph.et(s_.t)
    rel = eph.to_dim(s_.x) - spice.state(body, ets, "SUN", "ECLIPJ2000")
    r = np.linalg.norm(rel[:, :3], axis=1)
    idx = np.nonzero((r[:-1] > r_entry) & (r[1:] <= r_entry))[0]
    if idx.size == 0:
        return None
    a, b = s_.t[idx[0]], s_.t[idx[0] + 1]

    def f(tau):
        xx = eph.to_dim(propagate(eph, x0, t0, tau, rtol=1e-13, atol=1e-14).xf)
        return xx, xx - spice.state(body, float(eph.et(tau)), "SUN", "ECLIPJ2000")
    for _ in range(60):
        m = 0.5 * (a + b)
        _, rm = f(m)
        if np.linalg.norm(rm[:3]) > r_entry:
            a = m
        else:
            b = m
        if (b - a) * eph.tstar < 1e-4:
            break
    x, rl = f(0.5 * (a + b))
    return dict(et=float(eph.et(0.5 * (a + b))), state=x, rel=rl)


def repropagate(res, eph, rtol=1e-13, atol=1e-14):
    """Independent check of a shooting solution: one forward propagation from
    the first patch state with tighter tolerances, applying at each node the
    recorded impulse (the velocity jump of the solution); reports the
    position [km] and velocity [m/s] departures at every patch point."""
    from .propagate import propagate
    x = np.array(res.states[0], float)
    pos, vel = [0.0], [0.0]
    for i in range(len(res.states)):
        t0, T = res.epochs[i], res.durations[i]
        if i > 0:
            prev_end = propagate(eph, res.states[i - 1], res.epochs[i - 1], res.epochs[i - 1] + res.durations[i - 1],
                                 rtol=rtol, atol=atol).xf
            dv = res.states[i][3:] - prev_end[3:]             # recorded impulse (zero where continuous)
            x = np.r_[x[:3], x[3:] + dv]
            pos.append(float(np.linalg.norm(x[:3] - res.states[i][:3]) * eph.lstar))
            vel.append(float(np.linalg.norm(x[3:] - res.states[i][3:]) * eph.vstar * 1e3))
        x = propagate(eph, x, t0, t0 + T, rtol=rtol, atol=atol).xf
    return dict(max_position_error_km=float(max(pos)), max_velocity_error_ms=float(max(vel)),
                position_error_km=pos, velocity_error_ms=vel, final_state=eph.to_dim(x),
                final_epoch=float(eph.et(res.epochs[-1] + res.durations[-1])), rtol=rtol)


def terminal_report(prob, res, eph, terminal, x_target=None):
    """Terminal condition of the refined leg, measured on the integrated
    trajectory (not on the solver's variables): flyby periapsis radius and
    B-plane angle, entry-interface crossing, rendezvous miss and matching burn."""
    from .propagate import propagate
    seq, body = prob.sequence, prob.bodies[-1]
    tN = res.epochs[-1] + res.durations[-1]
    etN = float(eph.et(tN))
    kind = terminal.kind if terminal is not None else prob.arrival
    out = dict(kind=kind, ok=True, epoch=etN)
    if kind == "flyby" and terminal is not None:
        # through the encounter: closest approach of the integrated arc beyond the end point
        span = 0.5 * C.DAY / eph.tstar
        tt = np.linspace(res.epochs[-1], tN + span, 4000)
        s_ = propagate(eph, res.states[-1], res.epochs[-1], tt[-1], t_eval=tt, rtol=1e-13, atol=1e-14)
        X = eph.to_dim(s_.x)
        P = spice.state(seq[-1], eph.et(s_.t), "SUN", "ECLIPJ2000")
        rel = X - P
        i = int(np.argmin(np.linalg.norm(rel[:, :3], axis=1)))
        vinf, rp, beta = bplane_from_state(rel[i], body.mu)
        aim_rp = terminal.rp or body.safe_radius
        dbeta = float(np.degrees((beta - terminal.beta + np.pi) % (2 * np.pi) - np.pi))
        out.update(rp_km=float(rp), rp_aim_km=float(aim_rp), altitude_km=float(rp - body.radius), beta_deg=float(np.degrees(beta)),
                   beta_aim_deg=float(np.degrees(terminal.beta)), rp_error_km=float(rp - aim_rp), beta_error_deg=dbeta,
                   vinf=float(np.linalg.norm(vinf)), epoch=float(eph.et(s_.t[i])),
                   ok=bool(abs(rp - aim_rp) <= terminal.tol_rp_km and abs(dbeta) <= terminal.tol_beta_deg))
    elif kind == "entry" and terminal is not None:
        cr = entry_crossing(eph, res.states[-1], res.epochs[-1], tN, seq[-1], terminal.r_entry,
                            terminal.meta.get("entry_search_s", 3 * C.DAY))
        alt_aim = terminal.r_entry - body.radius
        if cr is None:
            out.update(ok=False, note="the integrated approach does not reach the entry interface")
        else:
            cc = crossing_conditions(cr["rel"], body.mu, body.radius)
            out.update(cc, epoch=cr["et"], altitude_aim_km=float(alt_aim), gamma_aim_deg=float(terminal.gamma_deg),
                       ok=bool(cc["inbound"] and abs(cc["altitude_km"] - alt_aim) <= terminal.tol_alt_km
                               and abs(cc["gamma_deg"] - terminal.gamma_deg) <= terminal.tol_gamma_deg))
    elif kind == "rendezvous":
        xN = eph.to_dim(propagate(eph, res.states[-1], res.epochs[-1], tN, rtol=1e-13, atol=1e-14).xf)
        tgt = spice.state(seq[-1], etN, "SUN", "ECLIPJ2000")
        tol = terminal.tol_pos_km if terminal is not None else 1.0
        miss = float(np.linalg.norm(xN[:3] - tgt[:3]))
        out.update(position_error_km=miss, matching_burn_ms=float(np.linalg.norm(tgt[3:] - xN[3:]) * 1e3),
                   ok=bool(miss <= tol))
    elif kind == "orbit":
        xN = eph.to_dim(propagate(eph, res.states[-1], res.epochs[-1], tN, rtol=1e-13, atol=1e-14).xf)
        rel = xN - spice.state(seq[-1], etN, "SUN", "ECLIPJ2000")
        out.update(periapsis_radius_km=float(np.linalg.norm(rel[:3])), rp_aim_km=float(prob.rp_target),
                   ok=bool(abs(np.linalg.norm(rel[:3]) - prob.rp_target) <= 1.0))
    else:
        out.update(ok=False, note="no terminal condition declared: the encounter is not constrained")
    return out


def _min_dv(prob, ms0, res, eph, et_ref, vinf_dep_max, tol, maxiter, nlp="reduced", peri=()):
    from .shooting import MultipleShooting
    # departure point free on the sphere of the departure radius (first epoch fixed)
    ms = MultipleShooting(eph, res.states, res.epochs, res.durations, free_epochs=True, dv_nodes=sorted(ms0.dv_nodes),
                          fix_first=None, fix_first_epoch=True,
                          rtol=ms0.rtol, atol=ms0.atol, fix_last=ms0.fix_last, last_target=ms0.last_target,
                          last_epoch=ms0.last_epoch)
    N = ms.N
    seq = prob.sequence
    s_et = eph.tstar
    et0 = float(eph.et(res.epochs[0]))
    pl0 = eph.from_dim(spice.state(seq[0], et0, "SUN", "ECLIPJ2000"))
    mu0 = prob.bodies[0].mu * eph.tstar**2 / eph.lstar**3
    muN = prob.bodies[-1].mu * eph.tstar**2 / eph.lstar**3
    plN = None
    if ms.last_epoch is not None:
        plN = eph.from_dim(spice.state(seq[-1], float(eph.et(ms.last_epoch)), "SUN", "ECLIPJ2000"))
    del s_et, et_ref

    def launch(X):
        x = X[:6]
        rel = x - pl0
        rn = np.linalg.norm(rel[:3])
        v2 = rel[3:] @ rel[3:] - 2 * mu0 / rn
        vinf = np.sqrt(max(v2, 1e-30))
        g = np.zeros(X.size)
        g[:3] = mu0 * rel[:3] / (rn**3 * vinf)
        g[3:6] = rel[3:] / vinf
        return vinf, g

    def arrival(X, b):
        g = np.zeros(X.size)
        if plN is None or prob.arrival == "flyby":
            return 0.0, g
        x, T, t = ms.unpack(X)
        xe = b.xf[N - 1]
        vrel = xe[3:] - plN[3:]
        if prob.arrival == "orbit":
            rp = prob.rp_target / eph.lstar
            vt = np.sqrt(muN * (1 + prob.e_target) / rp)
            sp = np.linalg.norm(vrel)
            sgn = 1.0 if sp >= vt else -1.0
            val, dvdv = sgn * (sp - vt), sgn * vrel / sp
        else:
            sp = np.linalg.norm(vrel)
            val, dvdv = sp, vrel / sp
        Phi = b.stm[N - 1]
        ff = eph.f(t[N - 1] + T[N - 1], xe)
        g[6 * (N - 1): 6 * N] = dvdv @ Phi[3:6, :]
        g[6 * N + N - 1] = dvdv @ ff[3:6]
        g[7 * N + N - 1] = dvdv @ (ff - Phi @ eph.f(t[N - 1], x[N - 1]))[3:6]
        return val, g

    vmax = None
    if not prob.add_vinf_dep:
        vmax = (vinf_dep_max if vinf_dep_max is not None else
                (prob.vinf[1] if prob.encoding == "mga-1dsm" else prob.vinf_free)) / eph.vstar

    # the launch limit in the cost: "round" (corner of max(0, v) rounded over `width`), "at" (launch at the limit) or "exact"
    limit = dict(how="exact", width=0.0)

    def extra(X, b):
        v, g = arrival(X, b)
        lv, lg = launch(X)
        if prob.add_vinf_dep:
            v, g = v + lv, g + lg
        elif vmax is not None and limit["how"] == "round":
            d = lv - vmax
            q = np.hypot(d, limit["width"])
            v, g = v + 0.5 * (d + q), g + 0.5 * (1.0 + d / q) * lg
        elif vmax is not None and limit["how"] == "exact" and lv > vmax:
            # launch v_inf above the launcher's capability is paid by the spacecraft
            # (the convention of the MGA objective, max(0, v_inf - v_free))
            v, g = v + (lv - vmax), g + lg
        return v, g

    ineq, eqs, peq = [], [], []
    pl_dep = eph.from_dim(spice.state(seq[0], float(eph.et(res.epochs[0])), "SUN", "ECLIPJ2000"))
    r_dep = float(np.linalg.norm(ms0.first_target[:3] - pl_dep[:3]))

    def g_sphere(X):
        return np.linalg.norm(X[:3] - pl_dep[:3]) / r_dep - 1.0

    def g_sphere_jac(X):
        g = np.zeros(X.size)
        d = X[:3] - pl_dep[:3]
        g[:3] = d / np.linalg.norm(d) / r_dep
        return g
    eqs.append(dict(type="eq", fun=g_sphere, jac=g_sphere_jac))
    # minimum flyby altitude at the periapsis patch points: |r_k - r_planet(t_k)| >= rp_min
    for k, body, rmin in peri:
        if k >= N:
            continue

        def g_alt(X, k=k, body=body, rmin=rmin):
            x, T, t = ms.unpack(X)
            try:
                pl = eph.from_dim(spice.state(body, float(eph.et(t[k])), "SUN", "ECLIPJ2000"))
            except Exception:  # noqa: BLE001 - epoch outside the kernels: treat as violated
                return -1.0
            d = x[k, :3] - pl[:3]
            return np.linalg.norm(d) / (rmin / eph.lstar) - 1.0       # normalised: O(1)

        def g_alt_jac(X, k=k, body=body):
            x, T, t = ms.unpack(X)
            pl = eph.from_dim(spice.state(body, float(eph.et(t[k])), "SUN", "ECLIPJ2000"))
            d = x[k, :3] - pl[:3]
            u = d / np.linalg.norm(d) / (rmin / eph.lstar)
            g = np.zeros(X.size)
            g[6 * k: 6 * k + 3] = u
            g[7 * N + k] = -u @ pl[3:]
            return g
        ineq.append(dict(type="ineq", fun=g_alt, jac=g_alt_jac))

        # keep the patch at periapsis of the planet-relative motion, so that the
        # altitude constraint applies at the actual closest approach
        scale_h = (rmin / eph.lstar) * (10.0 / eph.vstar)      # rp * 10 km/s in model units

        def _rel(X, k=k, body=body):
            x, T, t = ms.unpack(X)
            pl = eph.from_dim(spice.state(body, float(eph.et(t[k])), "SUN", "ECLIPJ2000"))
            return x[k] - pl, pl

        def h_peri(X, k=k):
            try:
                rel, _ = _rel(X)
            except Exception:  # noqa: BLE001
                return 1.0
            return float(rel[:3] @ rel[3:]) / scale_h

        def h_peri_jac(X, k=k):
            rel, pl = _rel(X)
            g = np.zeros(X.size)
            g[6 * k: 6 * k + 3] = rel[3:] / scale_h
            g[6 * k + 3: 6 * k + 6] = rel[:3] / scale_h
            a_pl = -pl[:3] / np.linalg.norm(pl[:3]) ** 3 * (C.GM["SUN"] * eph.tstar**2 / eph.lstar**3)
            g[7 * N + k] = -(rel[3:] @ pl[3:] + rel[:3] @ a_pl) / scale_h
            return g
        peq.append(dict(type="eq", fun=h_peri, jac=h_peri_jac))
    trust = (0.2, 0.3, 12.0 * 86400 / eph.tstar)      # model units: AU, fraction, ~12 days
    if nlp == "reduced":
        mu_of = {b.name: b.mu * eph.tstar**2 / eph.lstar**3 for b in prob.bodies}
        nodes = [(k, body, mu_of[body], rmin / eph.lstar) for k, body, rmin in peri if k < N]
        X0 = ms.pack(res.states, res.durations, res.epochs)
        chart = FlybyChart(ms, eph, nodes, X0, *ms.trust_box(X0, trust))
        pre = chart.restore_feasibility(tol=1e-10)
        # The cost has corners, |dv| at 0 and max(0, v_inf - limit) at the launch limit, and the best route often sits on
        # one, where the solver cannot settle. Start with rounded corners and take the rounding away in steps (the
        # last to about 3 mm/s; the exact problem below is solved to 0.03 mm/s).
        def divided(q):
            """Patch points between two flybys or impulses can slide along the coast without any change of the
            trajectory. Durations in constant proportion remove that freedom, in which the solver would wander."""
            plain = [k for k in range(1, q.N) if k not in q.dv_nodes and k not in {n[0] for n in nodes}]
            A = np.zeros((len(plain), q.n_free))
            for row, k in zip(A, plain):
                row[6 * q.N + k - 1], row[6 * q.N + k] = 1.0 / q.T0[k - 1], -1.0 / q.T0[k]
            return [dict(type="eq", fun=lambda X: A @ X, jac=lambda X: A)] if plain else []
        for eps in SMOOTHING_KM_S:
            limit.update(how="round", width=eps / eph.vstar)
            r2 = ms.solve("min-dv", tol=tol, maxiter=3 * maxiter, objective="sum", extra_cost=extra, nlp=nlp,
                          eq=eqs + divided(ms), param=chart, smooth=eps / eph.vstar,
                          gain=1e-7 if eps == SMOOTHING_KM_S[-1] else 1e-6)
            if not r2.converged:
                break
            chart.p0 = np.clip(chart.from_X(ms.pack(r2.states, r2.durations, r2.epochs)), chart.lo, chart.hi)
        r2.info["chart_feasibility_iterations"] = pre.iterations
        r2.info["chart_feasibility_converged"] = pre.converged
        r2.info["phase"] = 1
        # Now the exact problem. What sits on a corner stays there: a node with |dv| < 5 m/s becomes continuous, a launch
        # within 5 m/s of the limit is held at it. The rest of the cost is smooth, and the multipliers certify the choice:
        # no impulse is optimal iff the multiplier of that node's velocity continuity has norm <= 1 (subgradient of |dv|),
        # the launch at the limit iff its multiplier is between 0 and 1.
        first = dict(nlp_message=r2.info["nlp_message"], total_dv_model=r2.total_dv)
        small, at_limit = set(), False
        for _ in range(3):                    # another round when the route reaches a further corner on the way
            X1 = ms.pack(r2.states, r2.durations, r2.epochs)
            before = (set(small), at_limit)
            small |= {k for k in ms.dv_nodes if r2.dv[k] * eph.vstar < 5e-3}
            at_limit = bool(vmax is not None and not prob.add_vinf_dep and abs(launch(X1)[0] - vmax) * eph.vstar < 5e-3)
            if not r2.converged or (r2.info["phase"] == 2 and (small, at_limit) == before):
                break
            limit.update(how="at" if at_limit else "exact")
            ms2 = MultipleShooting(eph, r2.states, r2.epochs, r2.durations, free_epochs=True,
                                   dv_nodes=sorted(set(ms.dv_nodes) - small), fix_first=None,
                                   fix_first_epoch=True, rtol=ms.rtol, atol=ms.atol, fix_last=ms.fix_last,
                                   last_target=ms.last_target, last_epoch=ms.last_epoch)
            chart2 = FlybyChart(ms2, eph, nodes, X1, *ms2.trust_box(X1, trust))
            pre2 = chart2.restore_feasibility(tol=1e-10)
            held = [dict(type="eq", fun=lambda X: launch(X)[0] - vmax, jac=lambda X: launch(X)[1])] if at_limit else []
            r3 = ms2.solve("min-dv", tol=tol, maxiter=3 * maxiter, objective="sum", extra_cost=extra, nlp=nlp,
                           eq=eqs + divided(ms2) + held, param=chart2)
            if not (pre2.converged and r3.converged):
                break
            rows, lam = ms2.continuity_rows(), r3.info["nlp_mult_g"]
            norms = [float(np.linalg.norm(lam[rows[k] + 3: rows[k] + 6])) for k in sorted(small)]
            r3.info.update(zero_impulse_nodes=sorted(small), zero_impulse_multiplier_norms=norms,
                           launch_limit_multiplier=float(lam[-1]) if at_limit else None, phase=2, phase1=first)
            r3.info["kkt_certified"] = bool(r3.info["nlp_success"] and all(v <= 1.0 + 1e-6 for v in norms)
                                            and (not at_limit or -1e-6 <= lam[-1] <= 1.0 + 1e-6))
            r2, chart = r3, chart2
            if r3.info["nlp_success"]:
                break
        r2.info.setdefault("kkt_certified", False)                    # the rounded problem certifies nothing
        r2.info["flyby_bplane"] = [dict(zip(("vinf", "rp_km", "beta"), (np.linalg.norm(q[:3]) * eph.vstar,
                                                                        q[3] * eph.lstar, q[4])))
                                   for q in chart.from_X(chart.ms.pack(r2.states, r2.durations, r2.epochs))
                                   [chart.nk:].reshape(-1, 5)]
    else:
        r2 = ms.solve("min-dv", tol=tol, maxiter=maxiter, objective="sum", extra_cost=extra, ineq=ineq, nlp=nlp,
                      trust=trust, eq=eqs + peq)
    viol = [c["fun"](ms.pack(r2.states, r2.durations, r2.epochs)) for c in ineq]
    r2.info["altitude_margin_min"] = float(min(viol)) if viol else None      # fraction of rp_min
    # reject if the integrated trajectory goes below a safe radius anywhere
    alts = flyby_altitudes(prob, r2, eph)
    floor = {b.name: b.safe_radius - b.radius for b in prob.bodies}
    ok_alt = all(alts[k] >= floor[k] - 1.0 for k in alts)
    r2.info["flyby_altitudes"] = alts
    # best feasible point: keep the NLP result when, after the feasibility
    # polish, it satisfies continuity, stays above the safe radii and lowers
    # the total, whatever the solver's own termination flag says. A start that
    # passes too low is no flyable route, so its total is no reason to keep it.
    start = flyby_altitudes(prob, res, eph)
    better = (any(start[k] < floor[k] - 1.0 for k in start)
              or summarise(prob, r2, eph)["total"] < summarise(prob, res, eph)["total"] - 1e-6)
    r2.info["accepted_with_solver_flag"] = r2.info.get("nlp_success")
    if r2.converged and ok_alt and better and (not viol or min(viol) > -1e-6):
        return r2
    res.info["min_dv_rejected"] = r2.info
    res.info["min_dv_candidate"] = r2
    return res


def flyby_altitudes(prob, res, eph, n=300):
    """Closest approach altitude [km] to every intermediate body of the
    sequence along the integrated refined trajectory."""
    from .propagate import propagate
    out = {}
    for body in dict.fromkeys(prob.sequence[1:-1]):
        R = next(b.radius for b in prob.bodies if b.name == body)
        dmin = np.inf
        for i in range(len(res.states)):
            tt = np.linspace(res.epochs[i], res.epochs[i] + res.durations[i], n)
            s = propagate(eph, res.states[i], res.epochs[i], tt[-1], t_eval=tt)
            d = np.linalg.norm(eph.to_dim(s.x)[:, :3] - spice.position(body, eph.et(s.t), "SUN", "ECLIPJ2000"), axis=1)
            dmin = min(dmin, float(d.min()))
        out[body] = dmin - R
    return out


def summarise(prob, res, eph):
    """Departure v_inf, impulses and arrival conditions of a refined solution."""
    from .propagate import propagate
    seq = prob.sequence
    x0 = eph.to_dim(res.states[0])
    et0 = float(eph.et(res.epochs[0]))
    rel = x0 - spice.state(seq[0], et0, "SUN", "ECLIPJ2000")
    mu0 = prob.bodies[0].mu
    r0n = np.linalg.norm(rel[:3])
    # a small body (negligible mass, departure from its position): v_inf is the relative speed
    vinf_dep = float(np.linalg.norm(rel[3:]) if r0n < 1.0 or mu0 < 1.0 else
                     np.sqrt(max(rel[3:] @ rel[3:] - 2 * mu0 / r0n, 0.0)))
    tN = res.epochs[-1] + res.durations[-1]
    xN = eph.to_dim(propagate(eph, res.states[-1], res.epochs[-1], tN).xf)
    etN = float(eph.et(tN))
    relN = xN - spice.state(seq[-1], etN, "SUN", "ECLIPJ2000")
    muN = prob.bodies[-1].mu
    rN = np.linalg.norm(relN[:3])
    vinf_arr = float(np.sqrt(max(relN[3:] @ relN[3:] - 2 * muN / rN, 0.0)))
    out = dict(vinf_dep=vinf_dep, vinf_arr=vinf_arr, r_arr=float(rN), dsm_total=float(res.dv.sum() * eph.vstar))
    out["flyby_altitudes"] = flyby_altitudes(prob, res, eph)
    if prob.arrival == "orbit":
        out["dv_arr"] = float(abs(np.linalg.norm(relN[3:]) - np.sqrt(muN * (1 + prob.e_target) / rN)))
    elif prob.arrival == "rendezvous":
        out["dv_arr"] = vinf_arr
    else:
        out["dv_arr"] = 0.0
    if prob.add_vinf_dep:
        out["total"] = out["dsm_total"] + out["dv_arr"] + vinf_dep
    else:
        vfree = prob.vinf[1] if prob.encoding == "mga-1dsm" else prob.vinf_free
        out["launch_excess"] = max(0.0, vinf_dep - vfree) if vfree > 0 else 0.0
        out["total"] = out["dsm_total"] + out["dv_arr"] + out["launch_excess"]
    return out


# -------------------------------------- SOI-switched multi-center propagation
def soi_switched_propagate(
    x0,
    et0: float,
    et1: float,
    *,
    center0: str = "SUN",
    bodies_list: tuple[str, ...] = ("SUN", "MERCURY", "VENUS", "EARTH", "MOON", "MARS", "JUPITER", "SATURN"),
    frame: str = "J2000",
    rtol: float = 1e-13,
    atol: float = 1e-13,
    soi_scale: float = 1.0,
) -> list[dict]:
    """Propagate an N-body arc while automatically switching the integration
    center whenever the spacecraft enters/exits a planet's Laplace SOI
    ``r_SOI = a * (m / M)^(2/5)`` (eliminates catastrophic subtraction during
    close flybys and Earth entry).

    Returns a list of contiguous segment dicts ``{center, frame, t, x}``.
    """
    from . import bodies as B, spice
    from .models import EphemerisNBody
    from .propagate import propagate

    spice.load_default()
    sp_frame = "J2000" if frame.upper() in ("GCRS", "ICRF", "BCRS") else frame.upper()
    blist = [b.upper() for b in bodies_list]

    def _soi_radius(bname: str) -> float:
        bd = B.get_body(bname)
        if bd is None or not bd.parent or bd.sma <= 0.0:
            return np.inf
        mp = B.get(bd.parent).gm
        return float(soi_scale * bd.sma * (bd.gm / mp) ** 0.4)

    def _pick_center(r_abs_sun, et: float) -> str:
        # Check smallest SOIs first (e.g. MOON before EARTH before SUN)
        best = "SUN"
        best_r = np.inf
        for b in blist:
            if b == "SUN":
                continue
            rs = _soi_radius(b)
            rb = np.asarray(spice.state(b, et, "SUN", sp_frame)[:3], float)
            if np.linalg.norm(r_abs_sun - rb) < rs and rs < best_r:
                best, best_r = b, rs
        return best

    def _to_sun(x, ctr: str, et: float) -> np.ndarray:
        if ctr == "SUN":
            return np.asarray(x, float).copy()
        return np.asarray(x, float) + np.asarray(spice.state(ctr, et, "SUN", sp_frame), float)

    def _from_sun(xs, ctr: str, et: float) -> np.ndarray:
        if ctr == "SUN":
            return np.asarray(xs, float).copy()
        return np.asarray(xs, float) - np.asarray(spice.state(ctr, et, "SUN", sp_frame), float)

    # Check SOI transitions in chunks (max 5 days per chunk for flyby capture)
    direction = 1.0 if et1 >= et0 else -1.0
    total = abs(et1 - et0)
    chunk = min(total, 5.0 * 86400.0) if total > 0 else 0.0
    t_cur = float(et0)
    x_sun = _to_sun(x0[:6], center0.upper(), t_cur)
    ctr = _pick_center(x_sun[:3], t_cur)
    out = []
    if total == 0.0:
        return [dict(center=ctr, frame=sp_frame, t=np.array([t_cur]), x=_from_sun(x_sun, ctr, t_cur)[None, :])]
    while direction * (et1 - t_cur) > 1e-6:
        t_nxt = t_cur + direction * min(chunk, abs(et1 - t_cur))
        others = [b for b in blist if b != ctr]
        et_ref = 0.5 * (t_cur + t_nxt)
        half_d = abs(t_nxt - t_cur) / 86400.0 + 2.0
        mdl = EphemerisNBody(center=ctr, bodies=tuple(others), et_ref=et_ref,
                             lstar=1.0, tstar=1.0, frame=sp_frame, span=(-half_d, half_d))
        x_loc = _from_sun(x_sun, ctr, t_cur)
        sol = propagate(mdl, x_loc, t_cur - et_ref, t_nxt - et_ref, rtol=rtol, atol=atol)
        t_abs = sol.t + et_ref
        if out and out[-1]["center"] == ctr:
            out[-1]["t"] = np.concatenate([out[-1]["t"], t_abs[1:]])
            out[-1]["x"] = np.vstack([out[-1]["x"], sol.x[1:]])
        else:
            out.append(dict(center=ctr, frame=sp_frame, t=t_abs.copy(), x=sol.x.copy()))
        t_cur = float(sol.tf) + et_ref
        x_sun = _to_sun(sol.xf, ctr, t_cur)
        ctr = _pick_center(x_sun[:3], t_cur)
    return out
