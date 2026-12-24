"""Discovery of planar symmetric periodic orbits and cyclers in any CR3BP.

The search uses only the mass parameter and the sizes of the two bodies, so
it runs unchanged in every system (Earth-Moon, Sun-planet, planet-moon).

    m = CR3BP.system("jupiter-europa")
    found = find_cyclers(m, class_=(1, 1))        # (k1, k2)-cyclers
    found = discover(m, C=3.002)                  # every symmetric orbit of the scan
    fam = follow(found[0])                        # continuation in both directions
    spatial = vertical_branches(fam)              # 3D families off the planar one

Method. A symmetric orbit starts perpendicular to the x-axis at (x0, 0) with
the speed fixed by the Jacobi constant and meets the axis perpendicularly
again after half a period. The scan propagates a line of x0 at fixed C,
looks for sign changes of xdot at the k-th axis crossing, bisects them in
batch and polishes with Newton on (x0, T/2). A jump (different crossing
sequence, or a body hit) is not a root and is dropped after the bisection.

Cycler classes follow Ross and Roberts-Tsoukkas (AAS 25-621): k1 and k2 count,
over one period, the prograde crossings of U1 (x < -mu, ydot < 0) and of U2
(1 - mu < x < x_L2, ydot > 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import constants as K
from .cr3bp import PeriodicOrbit, correct_symmetric, continue_family
from .models import CR3BP
from .propagate import apsis, propagate, propagate_batch, range_event, section
from .solvers import null_vector

G6 = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])      # (x, y, z) -> (x, -y, z) with time reversed
_J = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
_S = np.eye(6)
_S[3, 1], _S[4, 0] = -1.0, 1.0                          # px = vx - y, py = vy + x
_Sinv = np.linalg.inv(_S)


# ------------------------------------------------------------- system data
@dataclass
class System:
    """What the search needs to know about a CR3BP."""
    model: CR3BP
    xL: tuple
    C_L: tuple                # Jacobi constants of L1, L2, L3
    r1: float                 # body radii in LU
    r2: float

    @property
    def mu(self):
        return self.model.mu

    @property
    def hill(self):
        return (self.mu / 3.0) ** (1.0 / 3.0)


def system_data(model: CR3BP) -> System:
    pts = model.lagrange_points()
    xL = tuple(float(pts[k][0]) for k in ("L1", "L2", "L3"))
    CL = tuple(float(model.jacobi(np.r_[pts[k], 0, 0, 0])) for k in ("L1", "L2", "L3"))
    rad = [K.RADIUS.get(p, 0.0) / model.lstar for p in model.primaries]
    return System(model, xL, CL, max(rad[0], 1e-6), max(rad[1], 1e-6))


def energy_ladder(sys: System, n=10, lo=0.03, hi=0.45):
    """Jacobi constants below C(L1), at equal fractions of C(L1) - 3: the gap
    scales with mu^(2/3), so one ladder covers every mass ratio."""
    gap = sys.C_L[0] - 3.0
    return sys.C_L[0] - gap * np.linspace(lo, hi, n)


def default_half_period(sys: System):
    """Longest half-period searched [TU]: the rotating-frame drift of an orbit
    just inside the secondary's takes about mu^(-1/3) time units."""
    return float(np.clip(2.4 * sys.mu ** (-1.0 / 3.0), 10.5, 320.0))


# ------------------------------------------------------------- one orbit
@dataclass
class SymOrbit:
    """A planar symmetric periodic orbit with what the pages show about it."""
    model: CR3BP
    x0: float
    vy0: float
    half: float                # T/2 [TU]
    C: float
    k1: int = 0                # prograde crossings of U1 / U2 per period
    k2: int = 0
    r1: int = 0                # retrograde crossings
    r2: int = 0
    ext: bool = False          # leaves through L2 (crosses the axis beyond x_L2)
    w1: int = 0                # winding numbers about the primaries (rotating frame)
    w2: int = 0
    nu: float = np.nan         # planar stability index (|nu| < 1: stable in the plane)
    nu_z: float = np.nan       # vertical stability index
    d1: float = np.nan         # closest distances to the body centres [LU]
    d2: float = np.nan
    impact: bool = False
    defect: float = np.nan     # |(y, vx)| at the second perpendicular crossing
    x1: float = np.nan         # its position
    tag: dict = field(default_factory=dict)

    @property
    def period(self):
        return 2.0 * self.half

    @property
    def period_days(self):
        return self.period * self.model.tstar / K.DAY

    @property
    def state(self):
        return np.array([self.x0, 0.0, 0.0, 0.0, self.vy0, 0.0])

    @property
    def stable(self):
        return abs(self.nu) < 1.0 and abs(self.nu_z) < 1.0

    @property
    def altitude2_km(self):
        return (self.d2 - K.RADIUS.get(self.model.primaries[1], 0.0) / self.model.lstar) * self.model.lstar

    @property
    def altitude1_km(self):
        return (self.d1 - K.RADIUS.get(self.model.primaries[0], 0.0) / self.model.lstar) * self.model.lstar

    @property
    def prograde(self):
        return self.r1 == 0 and self.r2 == 0

    @property
    def is_cycler(self):
        """Goes round both bodies without leaving through L2."""
        return (self.k1 + self.r1) > 0 and (self.k2 + self.r2) > 0 and not self.ext

    @property
    def klass(self):
        return (self.k1 + self.r1, self.k2 + self.r2)

    @property
    def kind(self):
        """Plain description from the winding numbers and crossings."""
        p1, p2 = (p.title() for p in self.model.primaries)
        if "p" in self.tag:
            return f"{self.tag['p']}:{self.tag['q']} resonant, {p2} winding {self.w2}"
        if self.is_cycler:
            turn = "prograde" if self.prograde else ("retrograde" if self.k1 + self.k2 == 0 else "mixed")
            return f"({self.klass[0]},{self.klass[1]}) cycler, {turn}"
        if self.w1 == 0 and self.w2 == 0:
            near = min((abs(self.x0 - x), n) for x, n in zip(system_data(self.model).xL, ("L1", "L2", "L3")))[1]
            return f"about {near}"
        if self.w1 == 0:
            return f"about {p2}, {'retrograde' if self.w2 < 0 else 'prograde'}" + (f" ({abs(self.w2)} turns)" if abs(self.w2) > 1 else "")
        if self.w2 == 0 or self.w1 != self.w2:
            turns = self.period / (2 * np.pi)              # revolutions of the secondary in one period
            q, w2 = int(round(turns)), f", {p2} winding {self.w2}" if self.w2 else ""
            if q >= 1 and abs(turns - q) < 0.12 and self.w1 + q != 0:
                return f"about {p1}, near {abs(self.w1 + q)}:{q} resonance{w2}"
            return f"about {p1}, {'retrograde' if self.w1 < 0 else 'prograde'}" + (f" ({abs(self.w1)} turns)" if abs(self.w1) > 1 else "") + w2
        return f"around both bodies, {'retrograde' if self.w1 < 0 else 'prograde'} ({abs(self.w1)} turns)"

    def orbit(self) -> PeriodicOrbit:
        return PeriodicOrbit(self.model, self.state, self.period, family=self.kind)

    def path(self, n=1200, periods=1):
        """(t, states) of the whole orbit. The second half is the mirror image
        of the first, so the curve closes even when the orbit is very unstable."""
        h = max(n // 2, 60)
        # even samples plus the integrator's own steps, which crowd at the close passes
        steps = propagate(self.model, self.state, 0.0, self.half).t
        t = np.unique(np.r_[np.linspace(0.0, self.half, h), steps[(steps > 0) & (steps < self.half)]])
        a = propagate(self.model, self.state, 0.0, self.half, t_eval=t).x
        b = (a * G6)[::-1]
        T = np.r_[t, self.period - t[::-1][1:]]
        X = np.vstack([a, b[1:]])
        if periods > 1:
            T = np.concatenate([T] + [T[1:] + k * self.period for k in range(1, periods)])
            X = np.vstack([X] + [X[1:]] * (periods - 1))
        return T, X


def _omega(mu, x):
    return 0.5 * x * x + (1 - mu) / np.abs(x + mu) + mu / np.abs(x - 1 + mu)


def _omega_x(mu, x):
    return x - (1 - mu) * np.sign(x + mu) / (x + mu) ** 2 - mu * np.sign(x - 1 + mu) / (x - 1 + mu) ** 2


def speed2(mu, x, C):
    """ydot^2 of a perpendicular crossing at x with Jacobi constant C (planar)."""
    return 2 * _omega(mu, x) - C


def inverse_stm(phi):
    """Symplectic inverse (canonical momenta of the rotating frame)."""
    P = _S @ phi @ _Sinv
    return _Sinv @ (-_J @ P.T @ _J) @ _S


def measure(sys: System, x0, vy0, half) -> SymOrbit:
    """Everything about the symmetric orbit (x0, vy0, T/2) from its first half."""
    m, mu = sys.model, sys.mu
    X0 = np.array([x0, 0, 0, 0, vy0, 0.0])
    ev = [section(1, 0.0), apsis((-mu, 0, 0), 1), apsis((1 - mu, 0, 0), 1)]
    s = propagate(m, X0, 0.0, half, stm=True, events=ev, max_events=4000)
    o = SymOrbit(m, float(x0), float(vy0), float(half), float(m.jacobi(X0)))
    if s.status < 0:
        o.impact = True
        return o
    xf = s.xf
    o.x1, o.defect = float(xf[0]), float(np.hypot(xf[1], xf[3]))
    eps = 1e-7 * max(half, 1.0)
    cr = [(h.x[0], h.x[4], 2) for h in s.events if h.index == 0 and eps < h.t < half - eps]
    cr += [(x0, vy0, 1), (xf[0], xf[4], 1)]
    for x, vy, w in cr:
        if x < -mu:
            if vy < 0:
                o.k1 += w
            else:
                o.r1 += w
        elif x > 1 - mu:
            if x > sys.xL[1]:
                o.ext = True
            elif vy > 0:
                o.k2 += w
            else:
                o.r2 += w
    c1, c2 = np.array([-mu, 0, 0]), np.array([1 - mu, 0, 0])
    ends = np.vstack([X0[:3], xf[:3]])
    o.d1 = float(min(np.linalg.norm(ends - c1, axis=1).min(),
                     *(np.linalg.norm(h.x[:3] - c1) for h in s.events if h.index == 1), np.inf))
    o.d2 = float(min(np.linalg.norm(ends - c2, axis=1).min(),
                     *(np.linalg.norm(h.x[:3] - c2) for h in s.events if h.index == 2), np.inf))
    o.impact = o.d1 < sys.r1 or o.d2 < sys.r2
    P = np.vstack([X0[:3], s.x[:, :3], xf[:3]])
    for name, c in (("w1", c1), ("w2", c2)):
        th = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
        setattr(o, name, int(round((th[-1] - th[0]) / np.pi)))
    M = (G6[:, None] * (inverse_stm(s.stm) * G6[None, :])) @ s.stm      # G Phi^-1 G Phi
    ip, iz = [0, 1, 3, 4], [2, 5]
    o.nu = float(0.5 * (np.trace(M[np.ix_(ip, ip)]) - 2.0))
    o.nu_z = float(0.5 * np.trace(M[np.ix_(iz, iz)]))
    return o


def solve_at_energy(sys: System, x0, C, half, sgn, tol=1e-11, maxiter=14):
    """Newton on (x0, T/2) at fixed C for y = vx = 0 at T/2. None if it fails."""
    m, mu = sys.model, sys.mu
    best = None
    for _ in range(maxiter):
        v2 = speed2(mu, x0, C)
        if v2 <= 0 or half <= 0:
            return None
        vy = sgn * np.sqrt(v2)
        s = propagate(m, [x0, 0, 0, 0, vy, 0], 0.0, half, stm=True)
        if s.status < 0:
            return None
        F = s.xf[[1, 3]]
        r = float(np.hypot(*F))
        if best is None or r < best[0]:
            best = (r, x0, vy, half)
        elif r > 0.5 * best[0] and best[0] < 1e-9:
            break                                         # at the noise floor of this orbit
        if r < tol:
            break
        f = m.f(0.0, s.xf)
        row = s.stm[[1, 3]]
        dx = row[:, 0] + row[:, 4] * _omega_x(mu, x0) / vy
        try:
            d = np.linalg.solve(np.column_stack([dx, f[[1, 3]]]), -F)
        except np.linalg.LinAlgError:
            return None
        if abs(d[1]) > 0.2 * half:
            return None
        x0, half = x0 + d[0], half + d[1]
    return None if best is None or best[0] > 1e-8 else best[1:]


# ------------------------------------------------------------- scan
def _crossings(sys: System, x0, vy, t_max, kmax):
    """Axis crossings of the arcs starting at (x0, 0, 0, vy): arrays (n, kmax)
    of time, x and xdot, NaN beyond the last crossing before t_max or a hit."""
    n = len(x0)
    X0 = np.zeros((n, 6))
    X0[:, 0], X0[:, 4] = x0, vy
    mu = sys.mu
    ev = [section(1, 0.0), range_event((-mu, 0, 0), sys.r1, -1, terminal=1),
          range_event((1 - mu, 0, 0), sys.r2, -1, terminal=1)]
    b = propagate_batch(sys.model, X0, 0.0, t_max, events=ev, max_events=kmax + 2, rtol=1e-11, atol=1e-11)
    k = np.arange(b.ev_t.shape[1])[None, :]
    ok = (k < b.nev[:, None]) & (b.ev_index == 0) & (b.ev_t > 1e-7)
    t = np.where(ok, b.ev_t, np.nan)
    # a crossing recorded at the start itself would shift the count: drop the column for that arc
    first = np.argmax(ok, axis=1)
    x, vx = np.where(ok, b.ev_x[:, :, 0], np.nan), np.where(ok, b.ev_x[:, :, 3], np.nan)
    for i in np.nonzero(first > 0)[0]:
        for a in (t, x, vx):
            a[i] = np.r_[a[i, first[i]:], np.full(first[i], np.nan)]
    return t[:, :kmax], x[:, :kmax], vx[:, :kmax]


def scan_line(sys: System, C, x_range, sgn, *, n=2000, t_max=10.0, kmax=24, end=(-np.inf, np.inf), bisect=13,
              log=False):
    """Symmetric orbits starting perpendicularly in x_range at Jacobi constant
    C with ydot of sign sgn, whose next perpendicular crossing lies in `end`.
    Returns [(x0, vy0, T/2), ...]."""
    mu = sys.mu
    if log:                       # dense near the body at x_range[0] (distances geometric)
        a, b, c = x_range
        x = c + np.sign(a - c) * np.geomspace(abs(a - c), abs(b - c), n)
    else:
        x = np.linspace(x_range[0], x_range[1], n)
    x = np.sort(x[speed2(mu, x, C) > 1e-12])
    if len(x) < 3:
        return []
    vy = sgn * np.sqrt(speed2(mu, x, C))
    t, xc, vx = _crossings(sys, x, vy, t_max, kmax)
    with np.errstate(invalid="ignore"):
        good = (xc > end[0]) & (xc < end[1])
        ch = (vx[:-1] * vx[1:] < 0) & good[:-1] & good[1:] & (np.abs(t[1:] - t[:-1]) < 0.35 + 0.05 * t[1:])
    i, k = np.nonzero(ch)
    if not len(i):
        return []
    xa, xb, fa, tk = x[i].copy(), x[i + 1].copy(), vx[i, k].copy(), np.maximum(t[i, k], t[i + 1, k])
    fl = fb = np.full(len(i), np.nan)
    tl = t[i, k].copy()
    alive = np.ones(len(i), bool)
    fl, fb = fa.copy(), vx[i + 1, k].copy()
    for _ in range(bisect):
        xm = 0.5 * (xa + xb)
        v2 = speed2(mu, xm, C)
        alive &= v2 > 0
        if not alive.any():
            return []
        tm, xcm, vm = _crossings(sys, xm, sgn * np.sqrt(np.maximum(v2, 1e-14)), 1.02 * tk + 0.2, kmax)
        f = vm[np.arange(len(i)), k]
        tt = tm[np.arange(len(i)), k]
        xx = xcm[np.arange(len(i)), k]
        with np.errstate(invalid="ignore"):
            alive &= np.isfinite(f) & (xx > end[0]) & (xx < end[1])
            left = f * fl < 0
        xb = np.where(left, xm, xb)
        fb = np.where(left, f, fb)
        xa, fl = np.where(left, xa, xm), np.where(left, fl, f)
        tl = tt
    out = []
    for j in np.nonzero(alive)[0]:
        r = solve_at_energy(sys, 0.5 * (xa[j] + xb[j]), C, tl[j], sgn)
        if r is None:
            continue
        if not (end[0] < _second(sys, *r) < end[1]):
            continue
        out.append(r)
    return out


def _second(sys, x0, vy, half):
    return float(propagate(sys.model, [x0, 0, 0, 0, vy, 0], 0.0, half).xf[0])


def _unique(sys, raw, keep_multiples=False):
    """Drop repeats: the same start point with the same (or a multiple) period,
    and the same orbit started from its other perpendicular crossing."""
    out = []
    for x0, vy, h in sorted(raw, key=lambda r: r[2]):
        dup = False
        for q in out:
            same = abs(q.x0 - x0) < 2e-7 and q.vy0 * vy > 0
            mirror = abs(q.x1 - x0) < 2e-7 and abs(h / q.half - round(h / q.half)) < 1e-5
            if same and (not keep_multiples or abs(h - q.half) < 1e-5 * h) or mirror:
                dup = True
                break
        if not dup:
            o = measure(sys, x0, vy, h)
            if np.isfinite(o.nu) and o.defect < 1e-7:
                out.append(o)
    return out


# ---------------- Ross & Roberts-Tsoukkas (AAS 25-621) Table 3 Earth–Moon benchmarks
# The nu = 0 orbit of each class's stable window, found by scan and continuation with
# the constants of the paper (mu, l* = 384,400 km, a month of 27.321661 d), so that
# energies and periods can be compared with the table directly: C [-], T [d], width [km].
ROSS_MODEL = dict(mu=1.2150584270572e-2, lstar=384400.0, tstar=27.321661 * 86400.0 / (2.0 * np.pi))
ROSS_AAS_25_621_BENCHMARKS: dict[tuple[int, int], dict] = {
    (1, 1): dict(x0=-0.7682140937315707, vy0=-0.25681543604593166, half=5.146034258261354,
                 paper=dict(C=3.151175879508174, T=10.29206921007976, T_days=44.7538, width_km=0.13), width_km=0.133468),
    (2, 1): dict(x0=0.7237335471371196, vy0=0.4137708237041137, half=9.720080751279708,
                 paper=dict(C=3.129389531088256, T=19.44043166795154, T_days=84.5343, width_km=4.23), width_km=0.004615),
    (3, 1): dict(x0=-0.3209914330251643, vy0=-1.8322011024423852, half=7.394249176356493,
                 paper=dict(C=3.161784147013429, T=14.78849241668140, T_days=64.3059, width_km=253.70), width_km=255.755),
    (3, 2): dict(x0=-0.32144873141444585, vy0=-1.8239547948945363, half=8.950248331817846,
                 paper=dict(C=3.182762663084288, T=17.90058010350006, T_days=77.8385, width_km=42.08), width_km=42.4774),
    (3, 3): dict(x0=-0.3217075726678759, vy0=-1.8240528161362717, half=9.0720257371288,
                 paper=dict(C=3.177224018696528, T=18.14546057589189, T_days=78.9033, width_km=2041.34), width_km=2055.83),
}


def ross_benchmark(klass: tuple[int, int] = (3, 1)) -> SymOrbit:
    """The stable (nu = 0) cycler of one class of AAS 25-621, Table 3, in the
    paper's own constants; `tag["paper"]` holds the published values."""
    kl = (int(klass[0]), int(klass[1]))
    if kl not in ROSS_AAS_25_621_BENCHMARKS:
        raise KeyError(f"unknown AAS 25-621 benchmark {kl}; available: {sorted(ROSS_AAS_25_621_BENCHMARKS)}")
    b = ROSS_AAS_25_621_BENCHMARKS[kl]
    m = CR3BP(primaries=("EARTH", "MOON"), **ROSS_MODEL)
    o = measure(system_data(m), b["x0"], b["vy0"], b["half"])
    o.tag.update(reference="AAS 25-621", note=f"AAS 25-621 Table 3, ({kl[0]},{kl[1]}) stable cycler", paper=dict(b["paper"]),
                 width_km=b["width_km"])
    return o


def find_cyclers(model: CR3BP, *, C=None, n_C=8, klass=None, kmax=(4, 4), n=3000, t_max=None, prograde=True,
                 allow_impact=False, progress=print, cancel=lambda: False):
    """Symmetric cyclers between the two bodies through the L1 neck, over a
    ladder of Jacobi constants below C(L1) (or the values in `C`).

    Each starts perpendicularly on the axis around the primary and meets it
    again perpendicularly in the secondary's realm (x_L1 < x < x_L2)."""
    sys = system_data(model)
    mu = sys.mu
    Cs = np.atleast_1d(np.asarray(C, float)) if C is not None else energy_ladder(sys, n_C)
    tm = t_max or default_half_period(sys)
    end = (sys.xL[0], sys.xL[1])
    out = []
    for q, Cj in enumerate(Cs):
        if cancel():
            break
        raw = []
        h = sys.hill
        for sg in ((1,) if prograde else (1, -1)):
            # U1-: beyond the primary; U1+: between the primary and L1
            a, b = -mu - 1.02 * sys.r1, -mu - 1.15
            if h > 0.015:
                raw += scan_line(sys, Cj, (a, b), -sg, n=n, t_max=tm, kmax=40, end=end)
                raw += scan_line(sys, Cj, (-mu + 1.02 * sys.r1, sys.xL[0]), sg, n=n, t_max=tm, kmax=40, end=end)
            if h < 0.06:
                # small mass ratio: the arcs that reach the neck leave from a strip a few
                # Hill radii wide, and the other end of the orbit resolves them better
                raw += scan_line(sys, Cj, (-1 - 2 * h, -1 + 12 * h), -sg, n=n, t_max=tm, kmax=40, end=end)
                raw += scan_line(sys, Cj, (1 - 12 * h, sys.xL[0]), sg, n=n, t_max=tm, kmax=40, end=end)
                c = 1 - mu
                for z, dz in ((c + 1.02 * sys.r2, sys.xL[1]), (c - 1.02 * sys.r2, sys.xL[0])):
                    raw += scan_line(sys, Cj, (z, dz, c), sg * np.sign(z - c), n=n // 2, t_max=tm, kmax=40,
                                     end=(-1.3, -mu), log=True)
        new = []
        for o in _unique(sys, raw):
            if not o.is_cycler or (prograde and not o.prograde) or (o.impact and not allow_impact):
                continue
            if klass is not None and o.klass != tuple(klass):
                continue
            if klass is None and (o.klass[0] > kmax[0] or o.klass[1] > kmax[1]):
                continue
            new.append(o)
        out += new
        progress(f"C = {Cj:.6f} ({q + 1}/{len(Cs)}): {len(new)} cyclers"
                 + (", classes " + ", ".join(sorted({f'({o.klass[0]},{o.klass[1]})' for o in new})) if new else ""))
    return out


def resonance_energies(sys: System, p, q, n=10, reach=3.0):
    """Jacobi constants of the two-body p:q ellipses (p revolutions of the
    spacecraft in q of the secondary) that come within `reach` Hill radii of
    the secondary's orbit and stay above the primary."""
    a = (q / p) ** (2.0 / 3.0)
    e_hi = min(1.0 - 1.02 * sys.r1 / a, 0.97)
    g = reach * sys.hill
    e_lo = 0.02 if abs(a - 1) < g else ((1 - g) / a - 1 if a < 1 else 1 - (1 + g) / a)
    e_lo = max(e_lo, 0.02)
    if e_lo >= e_hi:
        return a, np.empty(0), np.empty(0)
    e = np.linspace(e_lo, e_hi, n)
    return a, e, 1.0 / a + 2.0 * np.sqrt(a * (1 - e * e))


def find_resonant(model: CR3BP, p: int, q: int, *, n_e=14, n=240, reach=3.0, d2_max=None, width=0.06,
                  allow_impact=False, progress=print, cancel=lambda: False):
    """Symmetric p:q resonant orbits of the CR3BP: p revolutions about the
    primary in about q revolutions of the secondary. The two-body ellipses
    give where each orbit crosses the x-axis perpendicularly (periapsis or
    apoapsis, towards or away from the secondary); the CR3BP is scanned in a
    strip around those points at the same Jacobi constant.

    d2_max [LU]: keep only orbits that pass within this distance of the
    secondary (default `reach` Hill radii)."""
    sys = system_data(model)
    mu = sys.mu
    a, es, Cs = resonance_energies(sys, p, q, n_e, reach)
    d2_max = reach * sys.hill if d2_max is None else d2_max
    tm = np.pi * q * 1.12 + 0.3
    out, raw = [], []
    for e, Cj in zip(es, Cs):
        if cancel():
            break
        raw = []
        for r in (a * (1 - e), a * (1 + e)):
            for side in (1.0, -1.0):
                x = -mu + side * r
                v = np.sqrt(max(2.0 / r - 1.0 / a, 0.0)) - r            # rotating-frame speed at the apsis
                w = max(width * r, 0.4 * sys.hill)
                for sg in {np.sign(side * v) or 1.0}:
                    raw += [z for z in scan_line(sys, Cj, (x - w, x + w), sg, n=n, t_max=tm, kmax=40)
                            if abs(z[2] - np.pi * q) < 0.1 * np.pi * q]
        for o in _unique(sys, raw):
            if o.w1 != p - q or (o.impact and not allow_impact) or o.d2 > d2_max:
                continue
            o.tag.update(p=p, q=q)
            out.append(o)
    progress(f"{p}:{q}: {len(out)} resonant orbits" + ("" if len(es) else " (no such ellipse comes near the secondary's orbit)"))
    return out


def discover(model: CR3BP, *, C=None, n_C=10, C_range=None, n=1500, t_max=8.0, kmax=8, region="all",
             allow_impact=False, progress=print, cancel=lambda: False):
    """Planar symmetric periodic orbits of any kind: scan of the whole x-axis
    (both directions) at each Jacobi constant.

    region: 'all', 'primary', 'secondary' (within two Hill radii) or 'libration'
    (within 0.6 of the L1/L2 distance of those points)."""
    sys = system_data(model)
    mu = sys.mu
    if C is not None:
        Cs = np.atleast_1d(np.asarray(C, float))
    else:
        gap = sys.C_L[0] - 3.0
        lo, hi = C_range or (sys.C_L[0] - 1.2 * gap, sys.C_L[0] + 0.4 * gap)
        Cs = np.linspace(hi, lo, n_C)
    h = sys.hill
    lines = []                                            # (args of scan_line)
    if region in ("all", "primary"):
        lines += [((-mu - 1.02 * sys.r1, -1.6), False, n), ((-mu + 1.02 * sys.r1, sys.xL[0]), False, n)]
    if region in ("all", "secondary"):
        c = 1 - mu
        lines += [((c - 1.02 * sys.r2, c - 2 * h, c), True, n // 2), ((c + 1.02 * sys.r2, c + 2 * h, c), True, n // 2)]
    if region == "all":
        lines += [((sys.xL[1] + h, 1.6), False, n // 2)]
    if region == "libration":
        for x in sys.xL[:2]:
            lines += [((x - 0.6 * h, x + 0.6 * h), False, n)]
        lines += [((sys.xL[2] - 0.3, sys.xL[2] + 0.3), False, n)]
    out = []
    for q, Cj in enumerate(Cs):
        if cancel():
            break
        raw = []
        for rng, lg, nn in lines:
            for sg in (1, -1):
                raw += scan_line(sys, Cj, rng, sg, n=nn, t_max=t_max, kmax=kmax, log=lg)
        new = [o for o in _unique(sys, raw) if allow_impact or not o.impact]
        out += new
        progress(f"C = {Cj:.6f} ({q + 1}/{len(Cs)}): {len(new)} periodic orbits")
    return out


# ------------------------------------------------------------- continuation
@dataclass
class SymFamily:
    model: CR3BP
    members: list
    seed: int = 0                                     # index of the orbit it was started from
    ends: tuple = ("", "")                            # why each end stopped
    marks: list = field(default_factory=list)         # (kind, SymOrbit): refined stability changes
    windows: list = field(default_factory=list)       # stable windows: dict(lo, hi, mid, width_km)

    def __len__(self):
        return len(self.members)

    def __getitem__(self, i):
        return self.members[i]

    def arr(self, name):
        return np.array([getattr(o, name) for o in self.members], float)


class _Planar:
    """Planar symmetric shooting in scaled X = (x0, vy0, tau / s)."""

    def __init__(self, sys: System, s: float):
        self.sys, self.s = sys, s

    def FJ(self, X):
        m = self.sys.model
        tau = X[2] * self.s
        sol = propagate(m, [X[0], 0, 0, 0, X[1], 0], 0.0, tau, stm=True)
        if sol.status < 0 or not np.all(np.isfinite(sol.xf)):
            return None, None
        f = m.f(0.0, sol.xf)
        r = sol.stm[[1, 3]]
        return sol.xf[[1, 3]], np.column_stack([r[:, 0], r[:, 4], f[[1, 3]] * self.s])

    def tangent(self, X, ref=None):
        _, J = self.FJ(X)
        if J is None:
            return None
        t = null_vector(J)
        return -t if ref is not None and np.dot(t, ref) < 0 else t

    def step(self, X, t, ds, maxiter=9):
        """Pseudo-arclength corrector: (X, iterations) or None."""
        Y = X + ds * t
        last = np.inf
        for it in range(1, maxiter + 1):
            F, J = self.FJ(Y)
            if F is None:
                return None
            r = float(np.hypot(*F))
            if r < 1e-11 or (r < 1e-9 and r > 0.3 * last):
                return Y, it
            last = r
            try:
                d = np.linalg.solve(np.vstack([J, t]), -np.r_[F, np.dot(Y - X, t) - ds])
            except np.linalg.LinAlgError:
                return None
            if np.linalg.norm(d) > 3 * abs(ds) + 1e-9 and it > 1:
                return None
            Y = Y + d
        return None


def follow(seed: SymOrbit, *, n=120, ds=2e-4, ds_max=4e-3, ds_min=1e-11, keep_class=True, C_lim=None, d_nu=0.5,
           progress=lambda *_: None, cancel=lambda: False) -> SymFamily:
    """Pseudo-arclength continuation of a planar symmetric orbit in both
    directions, up to n members each way. Stops at a body surface, when the
    cycler class changes (keep_class), outside C_lim, or when the step
    underflows. Stability changes are refined (marks, windows)."""
    sys = system_data(seed.model)
    P = _Planar(sys, max(seed.half, 1.0))
    X0 = np.array([seed.x0, seed.vy0, seed.half / P.s])
    t0 = P.tangent(X0)
    sides, why = [], []
    for sg in (1.0, -1.0):
        X, t, h, mem, reason, cur = X0, t0 * sg, ds, [], "member limit", seed
        while len(mem) < n:
            if cancel():
                reason = "cancelled"
                break
            r = P.step(X, t, h)
            new = measure(sys, r[0][0], r[0][1], r[0][2] * P.s) if r else None
            ok = new is not None and np.isfinite(new.nu)
            if ok:
                jump = abs(np.arcsinh(new.nu) - np.arcsinh(cur.nu)) > d_nu
                close = min(cur.d1 / sys.r1, cur.d2 / sys.r2) < 1.3 and abs(new.d2 - cur.d2) > 0.1 * cur.d2
                ok = not (h > 64 * ds_min and (jump or close)) and abs(new.half - cur.half) < 0.03 * cur.half
            if not ok:
                h *= 0.5
                if h < ds_min:
                    reason = "step underflow"
                    break
                continue
            if new.impact:
                reason = "reaches a body surface"
                break
            if keep_class and seed.is_cycler and "p" not in seed.tag and (new.klass != seed.klass or new.ext != seed.ext):
                reason = "crossing class changes"
                break
            if C_lim is not None and not (C_lim[0] <= new.C <= C_lim[1]):
                reason = "energy limit"
                break
            if mem and len(mem) > 20 and abs(new.x0 - seed.x0) < 0.3 * h and abs(new.half - seed.half) < 0.3 * h * P.s \
                    and new.vy0 * seed.vy0 > 0:
                reason = "closed on itself"
                break
            Xn = r[0]
            tn = P.tangent(Xn, t)
            if tn is None:
                reason = "lost"
                break
            X, t, cur = Xn, tn, new
            mem.append(new)
            if r[1] <= 4:
                h = min(1.5 * h, ds_max)
        sides.append(mem)
        why.append(reason)
        progress(f"continuation {'forward' if sg > 0 else 'backward'}: {len(mem)} members ({reason})")
    fam = SymFamily(seed.model, sides[1][::-1] + [seed] + sides[0], seed=len(sides[1]), ends=(why[1], why[0]))
    _stability(sys, fam)
    return fam


def _between(sys, a: SymOrbit, b: SymOrbit, g, iters=60):
    """Family member between a and b where g(orbit) = 0 (opposite signs at
    the ends): bisection on the chord, corrected normal to it."""
    P = _Planar(sys, max(a.half, 1.0))
    Xa, Xb = (np.array([o.x0, o.vy0, o.half / P.s]) for o in (a, b))
    d = Xb - Xa
    L = np.linalg.norm(d)
    if L == 0:
        return None
    d /= L
    ga, lo, hi, best = g(a), 0.0, 1.0, None
    for _ in range(iters):
        lam = 0.5 * (lo + hi)
        r = P.step(Xa, d, lam * L)
        if r is None:
            return best
        o = measure(sys, r[0][0], r[0][1], r[0][2] * P.s)
        if not np.isfinite(o.nu):
            return best
        best, val = o, g(o)
        if val * ga > 0:
            lo = lam
        else:
            hi = lam
        if abs(val) < 1e-7 or (hi - lo) * L < 1e-13:
            break
    return best


def _stability(sys, fam: SymFamily):
    """Refine the crossings of nu = +1, -1 (planar) and nu_z = +-1 (vertical),
    the energy folds, and the windows in which the orbit is stable in the plane."""
    M = fam.members
    fam.marks, fam.windows = [], []
    edges = []
    for i in range(1, len(M)):
        a, b = M[i - 1], M[i]
        for lev, name in ((1.0, "tangent (ν = +1)"), (-1.0, "period doubling (ν = −1)")):
            if (a.nu - lev) * (b.nu - lev) < 0:
                o = _between(sys, a, b, lambda q, lev=lev: np.arcsinh(q.nu) - np.arcsinh(lev))
                if o is not None:
                    fam.marks.append((name, o, i))
                    edges.append((i + (0.5 if abs(a.nu) < abs(b.nu) else 0.0), lev, o, i))
        for lev, name in ((1.0, "vertical (ν_z = +1)"), (-1.0, "vertical period doubling (ν_z = −1)")):
            if (a.nu_z - lev) * (b.nu_z - lev) < 0:
                o = _between(sys, a, b, lambda q, lev=lev: np.arcsinh(q.nu_z) - np.arcsinh(lev))
                if o is not None:
                    fam.marks.append((name, o, i))
    # stable windows: from one crossing of |nu| = 1 to the next with |nu| < 1 between them
    for i in range(1, len(M)):
        a, b = M[i - 1], M[i]
        if max(a.nu, b.nu) > 1 and min(a.nu, b.nu) < -1:            # whole window between two members
            e = [o for nm, o, k in fam.marks if k == i and not nm.startswith("vertical")]
            z = _between(sys, a, b, lambda q: np.arcsinh(q.nu))
            if len(e) >= 2 and z is not None:
                fam.windows.append(_window(e[0], e[-1], z))
    i = 0
    inside = np.abs(fam.arr("nu")) < 1
    while i < len(M):
        if not inside[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(M) and inside[j + 1]:
            j += 1
        lo = next((o for nm, o, k in fam.marks if k == i and not nm.startswith("vertical")), M[i])
        hi = next((o for nm, o, k in fam.marks if k == j + 1 and not nm.startswith("vertical")), M[j])
        run = [lo, *M[i:j + 1], hi]
        z = None
        Cm = 0.5 * (lo.C + hi.C)
        zs = []
        for p, q in zip(run[:-1], run[1:]):
            if p.nu * q.nu < 0:
                o = _between(sys, p, q, lambda w: np.arcsinh(w.nu))
                if o is not None:
                    zs.append(o)
        z = min(zs, key=lambda o: abs(o.C - Cm)) if zs else min(run, key=lambda o: abs(o.nu))
        fam.windows.append(_window(lo, hi, z))
        i = j + 1


def _window(lo, hi, mid):
    return dict(lo=lo, hi=hi, mid=mid, dC=abs(hi.C - lo.C),
                width_km=abs(hi.altitude2_km - lo.altitude2_km))


def group(orbits, fams):
    """Index of the family (in fams) each found orbit lies on, or -1."""
    out = np.full(len(orbits), -1)
    for q, fam in enumerate(fams):
        x, v, h = fam.arr("x0"), fam.arr("vy0"), fam.arr("half")
        s = max(h[0], 1.0)
        A = np.column_stack([x, v, h / s])
        for i, o in enumerate(orbits):
            if out[i] >= 0:
                continue
            p = np.array([o.x0, o.vy0, o.half / s])
            for a, b in zip(A[:-1], A[1:]):
                d = b - a
                L2 = float(np.dot(d, d)) or 1e-30
                u = np.clip(np.dot(p - a, d) / L2, 0, 1)
                if np.linalg.norm(p - a - u * d) < 0.05 * np.sqrt(L2) + 1e-7:
                    out[i] = q
                    break
    return out


def vertical_branches(fam: SymFamily, *, n=60, kick=1e-3, progress=lambda *_: None):
    """Three-dimensional families at the vertical-critical members (nu_z = +1)
    of a planar family: one symmetric about the x-z plane (halo-like) and one
    about the x-axis (axial-like) per member. Returns cr3bp.OrbitFamily list."""
    sys = system_data(fam.model)
    k = min(kick, 0.02 * sys.hill)
    out = []
    for name, o, _ in fam.marks:
        if not name.startswith("vertical (ν_z = +1"):
            continue
        for start in ("near", "far"):
            x, v = o.x0, o.vy0
            if start == "far":
                x = o.x1
                v = float(propagate(o.model, o.state, 0.0, o.half).xf[4])
            for sym, j, fix, lab in (("xz", 2, "z", "x–z symmetric"), ("x-axis", 5, "vz", "x-axis symmetric")):
                s0 = np.array([x, 0, 0, 0, v, 0.0])
                s0[j] = k
                try:
                    po = correct_symmetric(o.model, s0, o.half, sym=sym, fix=fix, tol=1e-10)
                    if abs(po.x0[j]) < 0.3 * k or abs(po.period - o.period) > 0.05 * o.period:
                        continue
                    d = np.zeros(4)
                    d[1 if sym == "xz" else 2] = 1.0
                    f3 = continue_family(o.model, po, n=n, sym=sym, name=f"{lab} branch at C = {o.C:.5f}", direction=d,
                                         ds=k, ds_max=min(0.02, 0.15 * sys.hill))
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    continue
                if len(f3) > 3:
                    f3.from_planar = o
                    out.append(f3)
                    progress(f"{f3.name}: {len(f3)} members")
    return out


# ------------------------------------------------------------- frames
def inertial(T, X, mu, center="primary"):
    """Rotating states as inertial positions about a body (frames coincide at t = 0)."""
    c = {"primary": -mu, "secondary": 1 - mu, "barycentre": 0.0}[center]
    co, si = np.cos(T), np.sin(T)
    x, y = X[:, 0] - c, X[:, 1]
    return np.column_stack([co * x - si * y, si * x + co * y, X[:, 2]])


# --------------------------- Mission-goal presets, novelty, 3D xz & scorecard
MISSION_PRESETS: dict[str, dict] = {
    "Lunar Gateway / NRHO": dict(
        system="earth-moon", goal="Low-Δv staging orbit with continuous Earth line-of-sight and south-pole visibility",
        C_range=(3.02, 3.12), max_nu=2.0, prefer_stable=True, prefer_3d=True,
        description="Targets low-instability orbits near the Moon (|ν| ≤ 2) suited for long-duration crewed staging.",
    ),
    "Earth–Moon Cargo Cycler": dict(
        system="earth-moon", goal="Repeatable ballistic shuttle between low Earth altitude and low lunar altitude",
        C_range=(2.85, 3.15), max_nu=50.0, prefer_stable=False, prefer_cycler=True,
        description="Ranks periodic orbits visiting both Earth (low perigee) and Moon (low perilune) every cycle.",
    ),
    "Stable Lunar Observation (DRO)": dict(
        system="earth-moon", goal="Linearly stable parking orbit requiring minimal station-keeping",
        C_range=(2.90, 3.05), max_nu=1.05, prefer_stable=True, prefer_3d=False,
        description="Finds linearly stable planar orbits (|ν| ≈ 1) ideal for long-lived depots, telescopes, or relays.",
    ),
    "Lunar Science Low-Pass": dict(
        system="earth-moon", goal="Repeated close lunar passes for gravimetry, imaging, or surface access",
        C_range=(3.05, 3.19), max_nu=15.0, prefer_stable=False, min_alt2_km=100.0, max_alt2_km=3000.0,
        description="Filters for non-impacting orbits skimming within 3,000 km of the Moon without propellant.",
    ),
    "Deep-Space Staging (L2)": dict(
        system="earth-moon", goal="Gateway to interplanetary transfers via low-energy L2 manifolds",
        C_range=(3.08, 3.18), max_nu=200.0, prefer_stable=False, prefer_l2=True,
        description="Selects moderately unstable L1/L2-region orbits with rich hyperbolic escape manifolds.",
    ),
    "Sun–Earth Telescope (L1/L2)": dict(
        system="sun-earth", goal="Thermal/solar-shielding observatory station-keeping",
        C_range=(3.0005, 3.0009), max_nu=1500.0, prefer_stable=False, prefer_l2=True,
        description="Locates Sun–Earth L1/L2-region periodic orbits (JWST / SOHO / Gaia regime).",
    ),
    "Europa Radiation-Dodge": dict(
        system="jupiter-europa", goal="Periodic tour dipping past Europa while spending time outside peak radiation",
        C_range=(3.001, 3.006), max_nu=20.0, prefer_stable=True, prefer_3d=False,
        description="Finds resonant and stable Europa-system orbits balancing close flybys with dwell away from peak flux.",
    ),
    "Titan / Enceladus Plume Sampler": dict(
        system="saturn-enceladus", goal="Repeatable slow close passes through the south-polar plume",
        C_range=(3.00001, 3.0002), max_nu=10.0, prefer_stable=True, prefer_3d=False,
        description="Discovers low-energy resonant orbits repeating close passes over Enceladus.",
    ),
}


def _load_jpl_subset_signatures() -> list[tuple[float, float, float, str]]:
    """Return ``(C, T, x0, label)`` tuples from bundled ``jpl_periodic_subset.json``."""
    import json
    from pathlib import Path
    p = Path(__file__).parent / "data" / "jpl_periodic_subset.json"
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    sigs = []
    if isinstance(raw, dict):
        for k, val in raw.items():
            rows = val.get("data", []) if isinstance(val, dict) else (val if isinstance(val, list) else [])
            for r in rows[:200]:
                if isinstance(r, (list, tuple)) and len(r) >= 8:
                    try:
                        sigs.append((float(r[6]), float(r[7]), float(r[0]), str(k)))
                    except (TypeError, ValueError):
                        pass
                elif isinstance(r, dict) and "x0" in r:
                    sigs.append((float(r.get("C", 0.0)), float(r.get("T", 0.0)), float(r["x0"][0]), str(k)))
    return sigs


def classify_novelty(orb: SymOrbit, sigs: list | None = None, *, c_tol: float = 2e-3, t_tol: float = 0.05) -> str:
    """Return ``'Known JPL (<family>)'`` if close to the bundled JPL subset, else ``'Novel / unclassified'``."""
    sigs = _load_jpl_subset_signatures() if sigs is None else sigs
    for Cj, T, x0, lbl in sigs:
        if abs(orb.C - Cj) < c_tol and abs(orb.period - T) < t_tol and abs(orb.x0 - x0) < 0.03:
            return f"Known JPL ({lbl})"
    return "Novel / unclassified"


def deduplicate_orbits(orbits: list[SymOrbit], *, c_tol: float = 1e-4, t_tol: float = 1e-3, x_tol: float = 1e-3) -> list[SymOrbit]:
    """Remove duplicate periodic orbits up to (C, period, x0) tolerance."""
    kept: list[SymOrbit] = []
    for o in orbits:
        if not any(abs(o.C - k.C) < c_tol and abs(o.period - k.period) < t_tol and abs(o.x0 - k.x0) < x_tol for k in kept):
            kept.append(o)
    return kept


def score_orbit_suitability(orb: SymOrbit, preset_name: str = "") -> dict:
    """Compute a 0–100 plain-English mission suitability scorecard for ``orb``."""
    m = orb.model
    r1_km = K.RADIUS.get(m.primaries[0], 0.0)
    r2_km = K.RADIUS.get(m.primaries[1], 0.0)
    alt1 = orb.d1 * m.lstar - r1_km if np.isfinite(orb.d1) else np.nan
    alt2 = orb.d2 * m.lstar - r2_km if np.isfinite(orb.d2) else np.nan
    nu = abs(orb.nu) if np.isfinite(orb.nu) else 999.0
    nuz = abs(orb.nu_z) if np.isfinite(orb.nu_z) else 1.0
    score = 50.0
    notes = []
    if orb.impact or (np.isfinite(alt2) and alt2 < 0) or (np.isfinite(alt1) and alt1 < 0):
        return dict(score=0.0, grade="F", verdict="Impacts a primary body — unusable without deflection.",
                    alt1_km=alt1, alt2_km=alt2, notes=["Body impact detected"])
    if nu <= 1.01 and nuz <= 1.01:
        score += 30.0
        notes.append("Linearly stable (both in-plane and vertically) — very low station-keeping Δv.")
    elif nu <= 2.5:
        score += 18.0
        notes.append("Nearly stable — inexpensive periodic station-keeping.")
    elif nu <= 50.0:
        score += 8.0
        notes.append("Moderately unstable — supports low-energy manifold transfers.")
    else:
        notes.append("Strongly unstable — fast manifold departure, higher SK demand.")
    if orb.k1 >= 1 and orb.k2 >= 1:
        score += 15.0
        notes.append(f"({orb.k1},{orb.k2}) cycler visiting both {m.primaries[0].title()} and {m.primaries[1].title()}.")
    if np.isfinite(alt2) and alt2 < 10000.0:
        score += 10.0
        notes.append(f"Close secondary pass ({alt2:,.0f} km altitude).")
    score = float(np.clip(score, 0.0, 100.0))
    grade = "A" if score >= 85 else "B" if score >= 70 else "C" if score >= 55 else "D"
    return dict(score=score, grade=grade, verdict=" ".join(notes), alt1_km=alt1, alt2_km=alt2, notes=notes)


def discover_spatial_xz(model: CR3BP, x_grid, z_val: float, C: float, *, t_max: float = 4.0) -> list[PeriodicOrbit]:
    """Scan initial ``(x, 0, z, 0, vy, 0)`` states for 3D ``xz``-symmetric periodic orbits
    (e.g. halo and butterfly seeds) crossing ``y = 0`` with ``vx ≈ 0`` and ``vz ≈ 0``."""
    mu = model.mu
    found: list[PeriodicOrbit] = []
    ev = [section(1, 0.0, direction=0, terminal=1)]
    for x0 in x_grid:
        r1 = np.sqrt((x0 + mu) ** 2 + z_val ** 2)
        r2 = np.sqrt((x0 - 1.0 + mu) ** 2 + z_val ** 2)
        v2 = x0 * x0 + 2.0 * (1.0 - mu) / r1 + 2.0 * mu / r2 - C
        if v2 <= 1e-10:
            continue
        for sgn in (1.0, -1.0):
            vy0 = sgn * np.sqrt(v2)
            ic = np.array([x0, 0.0, z_val, 0.0, vy0, 0.0])
            sol = propagate(model, ic, 0.0, t_max, events=ev, rtol=1e-10, atol=1e-10)
            if not sol.events:
                continue
            xh = sol.events[0].x[:6]
            if np.hypot(xh[3], xh[5]) < 0.08:
                try:
                    po = correct_symmetric(model, ic, float(sol.events[0].t), sym="xz", fix="z", tol=1e-10)
                    if not any(abs(po.period - p.period) < 1e-2 and np.linalg.norm(po.x0 - p.x0) < 1e-2 for p in found):
                        found.append(po)
                except Exception:  # noqa: BLE001
                    pass
    return found


def export_catalog(orbits: list[SymOrbit], path, fmt: str = "csv"):
    """Export discovered orbits to CSV, JSON, or LaTeX table."""
    import csv
    import json
    from pathlib import Path
    p = Path(path)
    rows = [
        dict(i=i + 1, x0=o.x0, vy0=o.vy0, C=o.C, period_tu=o.period, period_days=o.period_days,
             nu=float(o.nu) if np.isfinite(o.nu) else None,
             nu_z=float(o.nu_z) if np.isfinite(o.nu_z) else None,
             k1=o.k1, k2=o.k2, d1_lu=float(o.d1), d2_lu=float(o.d2))
        for i, o in enumerate(orbits)
    ]
    f = fmt.lower()
    if f == "json":
        p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    elif f == "tex":
        lines = [
            "\\begin{tabular}{rrrrrr}",
            "\\hline",
            "\\# & $x_0$ & $v_{y0}$ & $C_J$ & $T$ [d] & $\\nu$ \\\\",
            "\\hline",
        ]
        for r in rows:
            lines.append(f"{r['i']} & {r['x0']:.6f} & {r['vy0']:.6f} & {r['C']:.6f} & {r['period_days']:.2f} & {r['nu'] or 0:.2f} \\\\")
        lines += ["\\hline", "\\end{tabular}\n"]
        p.write_text("\n".join(lines), encoding="utf-8")
    else:
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["i"])
            w.writeheader()
            w.writerows(rows)
    return p
