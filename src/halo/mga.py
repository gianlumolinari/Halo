"""Interplanetary MGA and MGA-1DSM transfers, porkchops and the
Tisserand graph.

    prob = MGAProblem(["EARTH", "VENUS", "EARTH", "EARTH", "JUPITER"],
                      t0=(utc -> mjd2000 bounds), tof=[(80, 400), ...],
                      encoding="mga-1dsm", arrival="orbit", rp_target=..., e_target=...)
    res = optimise(prob, "jde", gens=2000, restarts=4)
    traj = prob.to_trajectory(res.x)

Planet states come from a Chebyshev table fitted once (SPICE by default, or
the JPL approximate elements for broad searches); the fitness of a whole
population is one OpenMP Fortran call.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _kernels as K
from . import constants as C
from .models import TwoBody

# ------------------------------------------------------------------ bodies


@dataclass
class Body:
    name: str
    mu: float               # km^3/s^2
    radius: float           # km
    safe_radius: float      # km, minimum flyby periapsis

    @classmethod
    def planet(cls, name: str, safe_factor: float | None = None) -> "Body":
        n = name.upper()
        mu = C.GM.get(n, C.GM.get(n + "_BARYCENTER"))
        R = C.RADIUS[n]
        f = safe_factor if safe_factor is not None else C.SAFE_FACTOR.get(n, 1.1)
        return cls(n, mu, R, f * R)


# JPL "Keplerian elements for approximate positions of the major planets"
# (Standish), valid 1800-2050: a [AU], e, I, L, long. peri., long. node [deg]
# and rates per Julian century, J2000 ecliptic.
_JPL_LP = {
    "MERCURY": ([0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593],
                [0.00000037, 0.00001906, -0.00594749, 149472.67411175, 0.16047689, -0.12534081]),
    "VENUS": ([0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255],
              [0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418]),
    "EARTH": ([1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0],
              [0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0]),
    "MARS": ([1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891],
             [0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343]),
    "JUPITER": ([5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909],
                [-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106]),
    "SATURN": ([9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448],
               [-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794]),
    "URANUS": ([19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503],
               [-0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589]),
    "NEPTUNE": ([30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574],
                [0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.00508664]),
}


def kep2cart(a, e, i, raan, argp, M, mu):
    """Elliptic elements (angles in rad) to Cartesian; vectorised."""
    a, e, i, raan, argp, M = np.broadcast_arrays(*(np.asarray(v, float) for v in (a, e, i, raan, argp, M)))
    E = M.copy()
    for _ in range(50):
        dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E = E - dE
        if np.all(np.abs(dE) < 1e-15):
            break
    cE, sE = np.cos(E), np.sin(E)
    fac = np.sqrt(1 - e * e)
    x, y = a * (cE - e), a * fac * sE
    rn = a * (1 - e * cE)
    n = np.sqrt(mu / a**3)
    vx, vy = -a * n * sE * a / rn, a * n * fac * cE * a / rn
    cO, sO, cw, sw, ci, si = np.cos(raan), np.sin(raan), np.cos(argp), np.sin(argp), np.cos(i), np.sin(i)
    R11, R12 = cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci
    R21, R22 = sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci
    R31, R32 = sw * si, cw * si
    r = np.stack([R11 * x + R12 * y, R21 * x + R22 * y, R31 * x + R32 * y], -1)
    v = np.stack([R11 * vx + R12 * vy, R21 * vx + R22 * vy, R31 * vx + R32 * vy], -1)
    return r, v


def cart2kep(r, v, mu):
    """Cartesian to (a, e, i, raan, argp, true anomaly); single state."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    h = np.cross(r, v)
    nvec = np.cross([0, 0, 1.0], h)
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    ev = ((vn**2 - mu / rn) * r - np.dot(r, v) * v) / mu
    e = np.linalg.norm(ev)
    a = 1 / (2 / rn - vn**2 / mu)
    i = np.arccos(h[2] / np.linalg.norm(h))
    nn = np.linalg.norm(nvec)
    raan = np.arctan2(nvec[1], nvec[0]) if nn > 1e-12 else 0.0
    argp = (np.arctan2(np.dot(np.cross(nvec, ev), h) / np.linalg.norm(h), np.dot(nvec, ev))
            if nn > 1e-12 else np.arctan2(ev[1], ev[0]))
    nu = np.arctan2(np.dot(np.cross(ev, r), h) / np.linalg.norm(h), np.dot(ev, r))
    return a, e, i, raan % (2 * np.pi), argp % (2 * np.pi), nu % (2 * np.pi)


def jpl_lp_state(name: str, mjd2000, mu_sun=C.GM["SUN"]):
    """Approximate heliocentric state (km, km/s, ECLIPJ2000) from the JPL
    approximate elements. A documented fast approximation for broad searches."""
    el, rate = (np.array(x) for x in _JPL_LP[name.upper()])
    T = (np.asarray(mjd2000, float) - 0.5) / 36525.0
    E = el[:, None] + rate[:, None] * np.atleast_1d(T)[None, :]
    a = E[0] * C.AU
    d = np.pi / 180
    r, v = kep2cart(a, E[1], E[2] * d, E[5] * d, (E[4] - E[5]) * d, (E[3] - E[4]) * d, mu_sun)
    return (r[0], v[0]) if np.ndim(mjd2000) == 0 else (r, v)


def spice_source(frame="ECLIPJ2000"):
    from . import spice

    def src(body, et):
        return spice.position(body, et, "SUN", frame)
    return src


def jpl_lp_source(body, et):
    """(n, 6) states: osculating velocities are fitted separately."""
    from .spice import et_to_mjd2000
    r, v = jpl_lp_state(body, et_to_mjd2000(np.atleast_1d(et)))
    return np.hstack([r, v])


# ------------------------------------------------------------------ problem


@dataclass
class MGAProblem:
    """Patched-conic MGA (powered flybys) or MGA-1DSM (unpowered flybys, one
    deep-space manoeuvre per leg). Epochs in MJD2000 days, durations in days,
    speeds in km/s."""
    sequence: list
    t0: tuple
    tof: list
    encoding: str = "mga"                 # "mga" | "mga-1dsm"
    vinf_free: float = 0.0                # MGA: launch v_inf allowance
    vinf: tuple = (0.0, 5.0)              # 1DSM: launch v_inf bounds
    eta: tuple = (1e-3, 0.999)
    rp: tuple = (1.1, 30.0)               # 1DSM: flyby rp / R bounds
    arrival: str = "rendezvous"           # "flyby" | "rendezvous" | "orbit"
    rp_target: float = 0.0
    e_target: float = 0.0
    flyby_model: str = "max-turn"         # MGA: "max-turn" | "periapsis"
    maxrev: int = 0
    add_vinf_dep: bool = False            # 1DSM: count launch v_inf in the objective
    add_vinf_arr: bool = True             # 1DSM: count arrival in the objective
    ephemeris: object = "spice"           # "spice" | "jpl_lp" | callable(body, et) -> (n, 3)
    mu_sun: float = C.GM["SUN"]
    bodies: list = field(default_factory=list)
    slot: int = 2
    seg_days: float = 8.0
    ncoef: int = 14

    def __post_init__(self):
        self.sequence = [s.upper() for s in self.sequence]
        if not self.bodies:
            self.bodies = [Body.planet(s) for s in self.sequence]
        if self.encoding not in ("mga", "mga-1dsm"):
            raise ValueError(self.encoding)
        if len(self.tof) != len(self.sequence) - 1:
            raise ValueError("one TOF bound pair per leg")
        self._table = None
        self._uniq = list(dict.fromkeys(self.sequence))
        self.time_offset = -0.5 * C.DAY     # MJD2000 -> TDB seconds past J2000

    # ---- ephemeris table
    def _source(self):
        if callable(self.ephemeris):
            return self.ephemeris
        return spice_source() if self.ephemeris == "spice" else jpl_lp_source

    def table(self):
        if self._table is None:
            from .spice import EphemerisTable
            span0 = self.t0[0] - 30
            span1 = self.t0[1] + sum(t[1] for t in self.tof) + 30
            et0 = span0 * C.DAY + self.time_offset
            et1 = span1 * C.DAY + self.time_offset
            src = self._source()
            probe = np.asarray(src(self._uniq[0], np.array([et0])))
            self._table = EphemerisTable(self._uniq, "SUN", et0, et1, self.seg_days * C.DAY, self.ncoef,
                                         frame="ECLIPJ2000", source=src, slot=self.slot,
                                         fit_velocity=probe.shape[-1] == 6)
        self._table.upload()
        return self._table

    # ---- configuration for the Fortran kernel
    def cfg(self) -> np.ndarray:
        arr = {"flyby": 0, "rendezvous": 1, "orbit": 2}[self.arrival]
        c = [1 if self.encoding == "mga" else 2, len(self.sequence), self.mu_sun, self.slot,
             self.time_offset, self.vinf_free, arr, self.rp_target, self.e_target,
             1 if self.flyby_model == "max-turn" else 2, self.maxrev, int(self.add_vinf_dep),
             int(self.add_vinf_arr)]
        for s, b in zip(self.sequence, self.bodies):
            c += [self._uniq.index(s) + 1, b.mu, b.safe_radius, b.radius, 0.0]
        return np.array(c, float)

    def bounds(self):
        if self.encoding == "mga":
            lb = [self.t0[0]] + [t[0] for t in self.tof]
            ub = [self.t0[1]] + [t[1] for t in self.tof]
        else:
            lb = [self.t0[0], 0.0, 0.0, self.vinf[0], self.eta[0], self.tof[0][0]]
            ub = [self.t0[1], 1.0, 1.0, self.vinf[1], self.eta[1], self.tof[0][1]]
            for t in self.tof[1:]:
                lb += [-2 * np.pi, self.rp[0], self.eta[0], t[0]]
                ub += [2 * np.pi, self.rp[1], self.eta[1], t[1]]
        return np.array(lb, float), np.array(ub, float)

    @property
    def dim(self):
        return self.bounds()[0].size

    def fitness(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        self.table()
        return K.md_mga_fitness(self.cfg(), np.asfortranarray(X.T))

    __call__ = fitness

    def tof_total(self, X):
        X = np.atleast_2d(X)
        if self.encoding == "mga":
            return X[:, 1:].sum(1)
        return X[:, 5::4].sum(1)

    def decode(self, x) -> dict:
        self.table()
        n = len(self.sequence)
        f, tn, rn, vin, vout, dvn, rpn, tdsm, rdsm, dvdsm, ok = K.md_mga_decode(
            self.cfg(), np.asarray(x, float), n)
        vp = np.array([self._table.eval(s, t * C.DAY + self.time_offset)[0, 3:] for s, t in zip(self.sequence, tn)])
        bp = [bplane(vin.T[k] - vp[k], vout.T[k] - vp[k], self.bodies[k].mu) if 0 < k < n - 1 else None
              for k in range(n)]
        return dict(f=f, ok=bool(ok), epochs=tn, r=rn.T, v_in=vin.T, v_out=vout.T, v_planet=vp, bplane=bp,
                    vinf_in=np.linalg.norm(vin.T - vp, axis=1), vinf_out=np.linalg.norm(vout.T - vp, axis=1),
                    dv_nodes=dvn, rp=rpn, t_dsm=tdsm[: n - 1], r_dsm=rdsm.T[: n - 1], dv_dsm=dvdsm[: n - 1],
                    tof_days=np.diff(tn), c3=float(np.linalg.norm(vout[:, 0] - vp[0]) ** 2))

    def to_trajectory(self, x):
        from .trajectory import Node, Segment, Trajectory
        d = self.decode(x)
        tb = TwoBody(mu=self.mu_sun, center="SUN", frame="ECLIPJ2000")
        et = lambda days: float(days * C.DAY + self.time_offset)  # noqa: E731
        tr = Trajectory(scenario=f"mga:{'-'.join(self.sequence)}", objective=float(d["f"]),
                        fidelity="patched-conic", meta=dict(encoding=self.encoding, x=list(map(float, x))))
        nodes = [Node(epoch=et(t), body=b) for t, b in zip(d["epochs"], self.sequence)]
        for k, nd in enumerate(nodes):
            nd.events.append(dict(type="dv", vector=[float(d["dv_nodes"][k]), 0.0, 0.0], frame="magnitude",
                                  vinf_in=float(d["vinf_in"][k]), vinf_out=float(d["vinf_out"][k]),
                                  rp=float(d["rp"][k])))
            if 0 < k < len(nodes) - 1:
                nd.constraints.append(dict(type="rp_min", value=self.bodies[k].safe_radius))
        for k in range(len(nodes) - 1):
            x0 = np.r_[d["r"][k], d["v_out"][k]]
            if self.encoding == "mga":
                s = Segment(tb, nodes[k].epoch, nodes[k + 1].epoch, x0, kind="lambert")
                tr.add_segment(s, nodes[k], nodes[k + 1])
            else:
                dsm = Node(epoch=et(d["t_dsm"][k]))
                s1 = Segment(tb, nodes[k].epoch, dsm.epoch, x0, kind="kepler")
                s1.propagate(n=200)
                v_after = None
                s2x = None
                # post-DSM velocity: Lambert from DSM to next node
                rr = d["r_dsm"][k]
                tof = nodes[k + 1].epoch - dsm.epoch
                v1, v2, nsol, ierr = K.md_lambert(rr, d["r"][k + 1], tof, self.mu_sun, 0, self.maxrev)
                vb = s1.xf[3:]
                j = int(np.argmin(np.linalg.norm(v1[:, :nsol].T - vb, axis=1)))
                v_after = v1[:, j]
                s2x = np.r_[rr, v_after]
                dsm.events.append(dict(type="dsm", vector=(v_after - vb).tolist(), frame="ECLIPJ2000"))
                s2 = Segment(tb, dsm.epoch, nodes[k + 1].epoch, s2x, kind="lambert")
                tr.add_segment(s1, nodes[k], dsm)
                tr.add_segment(s2, dsm, nodes[k + 1])
        for s in tr.segments:
            if s.samples is None:
                s.propagate(n=200)
        return tr


def resonant_vinf_out(vinf_in, v_planet, mu_sun, ratio, crank):
    """Outgoing v_inf for an N:M resonant return (spacecraft period =
    ratio * planet period), parameterised by the crank angle. |v_inf| is
    conserved; the pump angle follows from the required period. Returns
    None when the resonance is not reachable with this |v_inf|."""
    vinf_in = np.asarray(vinf_in, float)
    vp = np.asarray(v_planet, float)
    V = np.linalg.norm(vinf_in)
    vpn = np.linalg.norm(vp)
    # circular-planet approximation: r = mu / vp^2
    rpl = mu_sun / vpn**2
    a = rpl * ratio ** (2 / 3)
    vsc = np.sqrt(mu_sun * (2 / rpl - 1 / a))
    cos_pump = (vsc**2 - vpn**2 - V**2) / (2 * vpn * V)
    if abs(cos_pump) > 1:
        return None
    pump = np.arccos(cos_pump)
    xh = vp / vpn
    h = np.cross(vinf_in, vp)
    zh = h / np.linalg.norm(h) if np.linalg.norm(h) > 0 else np.array([0, 0, 1.0])
    yh = np.cross(zh, xh)
    return V * (np.cos(pump) * xh + np.sin(pump) * (np.cos(crank) * yh + np.sin(crank) * zh))


# ------------------------------------------------------------------ porkchop


def body_states(body, et, frame="ECLIPJ2000"):
    """Heliocentric states (n, 6). body: planet name or callable(et) -> (n, 6)."""
    if callable(body):
        return np.asarray(body(np.atleast_1d(et)))
    from . import spice
    return spice.state(body, np.atleast_1d(et), "SUN", frame)


def porkchop(dep, arr, dep_mjd, tof_days, maxrev=0, w=(1.0, 1.0), mu_sun=C.GM["SUN"],
             r_park=None, mu_dep=C.GM["EARTH"]):
    """Lambert grid over departure date x time of flight (best branch per
    cell under w1 |v_inf,dep| + w2 |v_inf,arr|). Returns dict of (n_dep, n_tof)
    arrays: vinf_dep, vinf_arr, c3, dv_total (from a circular parking orbit of
    radius r_park if given, else v_inf,dep + v_inf,arr), rev (branch index)."""
    from .spice import mjd2000_to_et
    dep_mjd = np.asarray(dep_mjd, float)
    tof_days = np.asarray(tof_days, float)
    et1 = mjd2000_to_et(dep_mjd)
    S1 = body_states(dep, et1)
    ET2 = (et1[:, None] + tof_days[None, :] * C.DAY).ravel()
    S2 = body_states(arr, ET2)
    n1, n2 = len(dep_mjd), len(tof_days)
    S1r = np.repeat(S1, n2, axis=0)
    tof = np.tile(tof_days * C.DAY, n1)
    v1, v2, isol, cost = K.md_lambert_batch(
        np.asfortranarray(S1r[:, :3].T), np.asfortranarray(S1r[:, 3:].T),
        np.asfortranarray(S2[:, :3].T), np.asfortranarray(S2[:, 3:].T),
        tof, mu_sun, maxrev, w[0], w[1])
    vd = np.linalg.norm(v1.T - S1r[:, 3:], axis=1).reshape(n1, n2)
    va = np.linalg.norm(v2.T - S2[:, 3:], axis=1).reshape(n1, n2)
    bad = (isol == 0).reshape(n1, n2)
    vd[bad] = np.nan
    va[bad] = np.nan
    if r_park:
        dv_dep = np.sqrt(vd**2 + 2 * mu_dep / r_park) - np.sqrt(mu_dep / r_park)
    else:
        dv_dep = vd
    return dict(dep_mjd=dep_mjd, tof_days=tof_days, vinf_dep=vd, vinf_arr=va, c3=vd**2,
                dv_dep=dv_dep, dv_total=dv_dep + va, rev=isol.reshape(n1, n2) - 1)


# ------------------------------------------------------------------ Tisserand


def tisserand_parameter(a, e, i, a_p):
    return a_p / a + 2 * np.sqrt(a / a_p * (1 - e * e)) * np.cos(i)


def tisserand_curves(planets, vinf_levels, n=181, mu_sun=C.GM["SUN"]):
    """Constant-v_inf contours in (r_p, r_a) [AU] for planets on circular
    coplanar orbits: the spacecraft orbit after a flyby with v_inf at pump
    angle alpha in [0, pi]. Returns {planet: [(vinf, rp, ra, period_days)]}."""
    out = {}
    alpha = np.linspace(0, np.pi, n)
    for p in planets:
        ap = C.SMA[p.upper()]
        vp = np.sqrt(mu_sun / ap)
        curves = []
        for V in vinf_levels:
            vr = V * np.sin(alpha)
            vt = vp + V * np.cos(alpha)
            v2 = vr**2 + vt**2
            a = 1 / (2 / ap - v2 / mu_sun)
            h = ap * vt
            p_ = h**2 / mu_sun
            e = np.sqrt(np.maximum(0, 1 - p_ / a))
            ok = a > 0
            rp = np.where(ok, a * (1 - e), np.nan) / C.AU
            ra = np.where(ok, a * (1 + e), np.nan) / C.AU
            per = np.where(ok, 2 * np.pi * np.sqrt(np.abs(a) ** 3 / mu_sun) / C.DAY, np.nan)
            curves.append((V, rp, ra, per))
        out[p.upper()] = curves
    return out


def tisserand_intersections(curves, p1, p2):
    """Points where contours of planets p1 and p2 cross in (rp, ra): the
    feasible hops of a sequence. Returns list of (vinf1, vinf2, rp, ra, period)."""
    from .cr3bp import _polyline_intersections
    out = []
    for V1, rp1, ra1, per1 in curves[p1.upper()]:
        P = np.column_stack([rp1, ra1])
        P = P[np.all(np.isfinite(P), axis=1)]
        for V2, rp2, ra2, per2 in curves[p2.upper()]:
            Q = np.column_stack([rp2, ra2])
            Q = Q[np.all(np.isfinite(Q), axis=1)]
            for i, s, j, u in _polyline_intersections(P, Q):
                rp, ra = P[i] + s * (P[i + 1] - P[i])
                a = 0.5 * (rp + ra) * C.AU
                out.append((V1, V2, rp, ra, 2 * np.pi * np.sqrt(a**3 / C.GM["SUN"]) / C.DAY))
    return out


def path_to_sequence(path, curves):
    """Turn a Tisserand path [(planet, vinf), ...] into a sequence and leg TOF
    bounds: each hop's transfer orbit (from the contour intersection) gives a
    period P; leg TOF bounds are [0.25 P, 1.25 P] (or around k P for
    same-planet resonant returns)."""
    seq = [path[0][0].upper()]
    tof = []
    for (p1, v1), (p2, v2) in zip(path[:-1], path[1:]):
        if p1.upper() == p2.upper():
            P = 2 * np.pi * np.sqrt(C.SMA[p1.upper()] ** 3 / C.GM["SUN"]) / C.DAY
            tof.append((0.9 * P, 2.1 * P))
        else:
            hops = tisserand_intersections(curves, p1, p2)
            if not hops:
                raise ValueError(f"no contour intersection between {p1} and {p2}")
            best = min(hops, key=lambda h: abs(h[0] - v1) + abs(h[1] - v2))
            P = best[4]
            tof.append((0.25 * P, 1.25 * P))
        seq.append(p2.upper())
    return seq, tof


# ------------------------------------------------------ B-plane, Pareto, sequences


def bplane(vinf_in, vinf_out, mu, k_ref=(0.0, 0.0, 1.0)):
    """B-plane coordinates of a flyby from the incoming and outgoing v_inf
    (planet-relative, km/s). S = incoming asymptote, T = S x k_ref (normalised),
    R = S x T. Returns dict with |B|, B.T, B.R [km], rp [km] and turn angle.
    T is not defined for an asymptote along k_ref: ValueError."""
    vi, vo = np.asarray(vinf_in, float), np.asarray(vinf_out, float)
    V = 0.5 * (np.linalg.norm(vi) + np.linalg.norm(vo))
    S = vi / np.linalg.norm(vi)
    T = np.cross(S, k_ref)
    if np.linalg.norm(T) < 1e-12 * np.linalg.norm(k_ref):
        raise ValueError("the incoming asymptote is along k_ref, which leaves the axis T of the B-plane open: choose another k_ref")
    T /= np.linalg.norm(T)
    R = np.cross(S, T)
    delta = np.arccos(np.clip(S @ (vo / np.linalg.norm(vo)), -1, 1))
    e = 1 / np.sin(delta / 2)
    rp = mu / V**2 * (e - 1)
    Bmag = mu / V**2 * np.sqrt(e**2 - 1)
    # B points from the planet to where the incoming asymptote crosses the B-plane:
    # opposite to the in-plane component of the turn (v_out - v_in)
    d = vo / np.linalg.norm(vo) - S
    d -= (d @ S) * S
    Bhat = -d / np.linalg.norm(d)
    B = Bmag * Bhat
    return dict(B=float(Bmag), BT=float(B @ T), BR=float(B @ R), rp=float(rp), turn_deg=float(np.degrees(delta)))


def pareto_front(prob: MGAProblem, tof_caps, algo="jde", gens=800, restarts=2, seed=0, penalty=10.0):
    """Delta-v versus total time of flight by the epsilon-constraint method:
    for each cap, minimise Delta-v + penalty * max(0, TOF - cap) / 100 d.
    Returns (tof, dv, x) arrays of the non-dominated solutions."""
    from .optimise import optimise

    class Capped:
        def __init__(self, cap):
            self.cap = cap

        def bounds(self):
            return prob.bounds()

        def fitness(self, X):
            X = np.atleast_2d(X)
            return prob.fitness(X) + penalty * np.maximum(0.0, prob.tof_total(X) - self.cap) / 100.0

    pts = []
    for i, cap in enumerate(tof_caps):
        r = optimise(Capped(cap), algo, gens=gens, restarts=restarts, seed=seed + 7 * i)
        pts.append((float(prob.tof_total(r.x)[0]), float(prob.fitness(r.x)[0]), r.x))
    pts.sort(key=lambda p: p[0])
    front, best = [], np.inf
    for tof, dv, x in pts:
        if dv < best - 1e-9:
            front.append((tof, dv, x))
            best = dv
    return (np.array([p[0] for p in front]), np.array([p[1] for p in front]), [p[2] for p in front])


def sequence_search(departure, target, candidates, max_flybys, t0, tof_leg=(40.0, 1500.0), encoding="mga",
                    gens=300, restarts=1, top=10, seed=0, **kw):
    """Enumerate flyby sequences departure -> [candidates]^k -> target with
    k <= max_flybys, optimise each briefly, and return the best `top` as
    (sequence, dv, tof, x), cheapest first. kw go to MGAProblem."""
    import itertools
    from .optimise import optimise
    out = []
    for k in range(max_flybys + 1):
        for mid in itertools.product(candidates, repeat=k):
            seq = [departure, *mid, target]
            try:
                p = MGAProblem(seq, t0=t0, tof=[tof_leg] * (len(seq) - 1), encoding=encoding, **kw)
                r = optimise(p, "jde", gens=gens, restarts=restarts, seed=seed, polish_best=False)
            except Exception as e:  # noqa: BLE001 - record and continue
                out.append((seq, np.inf, np.nan, str(e)))
                continue
            out.append((seq, float(r.f), float(p.tof_total(r.x)[0]), r.x))
    out.sort(key=lambda o: o[1])
    return out[:top]
