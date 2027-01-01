"""CR3BP periodic orbits, families, invariant manifolds,
Poincare sections and heteroclinic connections.

Workflow:
    m = CR3BP.system("earth-moon")
    lyap = lyapunov_family(m, "L1", n=80)
    halo = halo_family(m, "L1", from_family=lyap)      # branches at the bifurcation
    po = halo.at_jacobi(3.05)
    W = manifold(po, stable=False, branch=+1, n=200, section=section(0, 1 - m.mu))
    conn = heteroclinic(po_a, po_b, section)            # planar case
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import CR3BP
from .propagate import propagate, propagate_batch
from .solvers import continuation, newton

# -------------------------------------------------------------- orbits


@dataclass
class PeriodicOrbit:
    model: CR3BP
    x0: np.ndarray
    period: float
    family: str = ""
    symmetry: str = "xz"
    _mono: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        self.x0 = np.asarray(self.x0, float)

    @property
    def jacobi(self) -> float:
        return float(self.model.jacobi(self.x0))

    @property
    def monodromy(self) -> np.ndarray:
        if self._mono is None:
            self._mono = propagate(self.model, self.x0, 0.0, self.period, stm=True).stm
        return self._mono

    def eig(self):
        return np.linalg.eig(self.monodromy)

    def stability_indices(self) -> np.ndarray:
        """nu = (lambda + 1/lambda)/2 for the two non-trivial reciprocal pairs,
        sorted by |nu| (descending). |nu| > 1 means unstable."""
        lam = np.linalg.eigvals(self.monodromy)
        # drop the trivial pair closest to 1
        idx = np.argsort(np.abs(lam - 1.0))[:2]
        rest = np.delete(lam, idx)
        nus = []
        used = set()
        for i, li in enumerate(rest):
            if i in used:
                continue
            # partner: closest to 1/li
            j = min((k for k in range(len(rest)) if k != i and k not in used),
                    key=lambda k: abs(rest[k] - 1.0 / li))
            used |= {i, j}
            nus.append(0.5 * (li + 1.0 / li))
        nus = np.array(nus)
        return nus[np.argsort(-np.abs(nus))].real if np.all(np.abs(nus.imag) < 1e-6) else nus

    @property
    def stability(self) -> float:
        """JPL catalogue convention: (|lambda_max| + 1/|lambda_max|)/2."""
        lmax = np.max(np.abs(np.linalg.eigvals(self.monodromy)))
        return 0.5 * (lmax + 1.0 / lmax)

    def periodicity_error(self) -> float:
        xf = propagate(self.model, self.x0, 0.0, self.period).xf
        return float(np.linalg.norm(xf - self.x0))

    def states(self, n=400):
        return propagate(self.model, self.x0, 0.0, self.period, t_eval=np.linspace(0, self.period, n))

    def min_altitudes_km(self, n: int = 200) -> tuple[float, float]:
        """Minimum surface altitude ``(alt_primary_km, alt_secondary_km)`` along this orbit."""
        return self.model.min_altitudes_km(self.states(n).x)

    def impacts_body(self, min_alt_km: float = 0.0, n: int = 200) -> bool:
        """True if this orbit dips below ``min_alt_km`` above either primary's physical radius."""
        a1, a2 = self.min_altitudes_km(n=n)
        return bool(a1 < min_alt_km or a2 < min_alt_km)

    def to_segment(self, n=400):
        from .trajectory import Segment
        s = Segment(self.model, 0.0, self.period, self.x0, kind="periodic-orbit",
                    provenance=dict(family=self.family, jacobi=self.jacobi))
        s.propagate(n=n)
        return s

    def dimensional(self):
        """Period in days, x-amplitude and z-amplitude in km."""
        sol = self.states(800)
        L = self.model.lstar
        return dict(period_days=self.period * self.model.tstar / 86400.0,
                    Ax_km=float(np.ptp(sol.x[:, 0]) / 2 * L), Ay_km=float(np.ptp(sol.x[:, 1]) / 2 * L),
                    Az_km=float(np.max(np.abs(sol.x[:, 2])) * L))


# Free variables / constraints of symmetric single shooting
_SYM = {
    # start (x, 0, z, 0, vy, 0); at T/2: y = vx = vz = 0
    "xz": dict(free=(0, 2, 4), cons=(1, 3, 5)),
    # start (x, 0, 0, 0, vy, vz); at T/2: y = z = vx = 0
    "x-axis": dict(free=(0, 4, 5), cons=(1, 2, 3)),
}


def _sym_residual(model, X, sym):
    """X = [free components..., tau]; returns F (3) and DF (3 x 4)."""
    spec = _SYM[sym]
    x0 = np.zeros(6)
    x0[list(spec["free"])] = X[:3]
    tau = X[3]
    bad = np.full(3, np.nan), np.zeros((3, 4))             # a step the solvers reject and shorten
    if not 0.0 < tau < 400.0:
        return bad
    sol = propagate(model, x0, 0.0, tau, stm=True, max_steps=100_000)
    if sol.status < 0:
        return bad
    xf, phi = sol.xf, sol.stm
    fxf = model.f(tau, xf)
    rows = list(spec["cons"])
    F = xf[rows]
    DF = np.column_stack([phi[np.ix_(rows, list(spec["free"]))], fxf[rows]])
    return F, DF


def correct_symmetric(model: CR3BP, x0, half_period: float, *, sym: str = "xz", fix: str = "z",
                      jacobi: float | None = None, tol: float = 1e-12, maxiter: int = 30,
                      family: str = "") -> PeriodicOrbit:
    """Differential correction of a symmetric periodic orbit.

    fix: which free variable stays at its initial value ('x', 'z', 'vy', 'vz',
    'tau'), or 'jacobi' to impose C(x0) = jacobi. The correction of the
    half-period crossing time is built into the Jacobian (column f(x(T/2)))."""
    spec = _SYM[sym]
    names = {0: "x", 2: "z", 4: "vy", 5: "vz"}
    free_names = [names[i] for i in spec["free"]] + ["tau"]
    x0 = np.asarray(x0, float)
    X = np.append(x0[list(spec["free"])], half_period)

    def residual(X):
        """A corrected orbit keeps roughly its period: a runaway T/2 (which
        would integrate almost for ever) counts as a failed step."""
        if not 0.1 * half_period < X[3] < 4.0 * half_period:
            return np.full(3, np.nan), np.zeros((3, 4))
        return _sym_residual(model, X, sym)

    if fix == "jacobi":
        if jacobi is None:
            jacobi = float(model.jacobi(x0))

        def fun(X):
            F, DF = residual(X)
            xs = np.zeros(6)
            xs[list(spec["free"])] = X[:3]
            # dC/dx0 by the analytic gradient C = 2 Omega - v^2
            gC = _jacobi_grad(model, xs)
            row = np.append(gC[list(spec["free"])], 0.0)
            return np.append(F, model.jacobi(xs) - jacobi), np.vstack([DF, row])
    else:
        k = free_names.index(fix)
        val = X[k]

        def fun(X):
            F, DF = residual(X)
            e = np.zeros(4)
            e[k] = 1.0
            return np.append(F, X[k] - val), np.vstack([DF, e])

    r = newton(fun, X, tol=tol, maxiter=maxiter)
    if not r.converged and not r.residuals[-1] < 1e-10:          # a very unstable orbit cannot be closed to 1e-12 in double precision
        raise RuntimeError(f"symmetric correction did not converge (|F| = {r.residuals[-1]:.2e})")
    xs = np.zeros(6)
    xs[list(spec["free"])] = r.x[:3]
    return PeriodicOrbit(model, xs, 2.0 * r.x[3], family=family, symmetry=sym)


def _jacobi_grad(model, x):
    mu = model.mu
    r = x[:3]
    d1 = r - np.array([-mu, 0, 0])
    d2 = r - np.array([1 - mu, 0, 0])
    r1, r2 = np.linalg.norm(d1), np.linalg.norm(d2)
    gO = np.array([r[0], r[1], 0.0]) - (1 - mu) * d1 / r1**3 - mu * d2 / r2**3
    return np.concatenate([2 * gO, -2 * x[3:6]])


def correct_periodic(model: CR3BP, x0, period: float, tol=1e-11, family="") -> PeriodicOrbit:
    """General (asymmetric) periodic orbit: x(T) - x0 = 0 with the phase
    condition y0 = 0, solved with the minimum-norm / least-squares update."""
    X = np.append(np.asarray(x0, float), period)

    def fun(X):
        sol = propagate(model, X[:6], 0.0, X[6], stm=True)
        F = np.append(sol.xf - X[:6], X[1])
        DF = np.zeros((7, 7))
        DF[:6, :6] = sol.stm - np.eye(6)
        DF[:6, 6] = model.f(X[6], sol.xf)
        DF[6, 1] = 1.0
        return F, DF

    r = newton(fun, X, tol=tol)
    if not r.converged and r.residuals[-1] > 1e-8:      # an unstable orbit cannot be closed to 1e-11 in double precision
        raise RuntimeError(f"periodic correction did not converge (|F| = {r.residuals[-1]:.2e})")
    return PeriodicOrbit(model, r.x[:6], r.x[6], family=family, symmetry="none")


def correct_at_jacobi(model: CR3BP, x0, period: float, jacobi: float | None = None, *, tol=1e-10,
                      family="") -> PeriodicOrbit:
    """Periodic orbit without any symmetry at a given Jacobi constant (that of x0 by default).

    Eight conditions for the seven unknowns (x0, T): x(T) - x0 = 0, the start in the plane through the initial guess
    normal to the motion there, and C(x0) = jacobi. One of them follows from the others because C is an integral, so
    the least-squares step of `newton` solves them all."""
    ref = np.asarray(x0, float).copy()
    C0, f0 = model.jacobi(ref) if jacobi is None else float(jacobi), model.f(0.0, ref)

    def fun(X):
        r = propagate(model, X[:6], 0.0, X[6], stm=True)
        F = np.concatenate([r.xf - X[:6], [f0 @ (X[:6] - ref), model.jacobi(X[:6]) - C0]])
        D = np.zeros((8, 7))
        D[:6, :6], D[:6, 6] = r.stm - np.eye(6), model.f(X[6], r.xf)
        D[6, :6], D[7, :6] = f0, _jacobi_grad(model, X[:6])
        return F, D
    r = newton(fun, np.append(ref, period), tol=tol, maxiter=15)
    if not r.converged:
        raise RuntimeError(f"no periodic orbit near this one at C = {C0:.6f} (|F| = {r.residuals[-1]:.2e})")
    return PeriodicOrbit(model, r.x[:6].copy(), float(r.x[6]), family=family, symmetry="none")


# -------------------------------------------------------------- families


@dataclass
class OrbitFamily:
    model: CR3BP
    name: str
    orbits: list = field(default_factory=list)
    bifurcations: list = field(default_factory=list)   # (index, kind, nu)

    def __len__(self):
        return len(self.orbits)

    def __getitem__(self, i):
        return self.orbits[i]

    @property
    def jacobi(self):
        return np.array([o.jacobi for o in self.orbits])

    @property
    def period(self):
        return np.array([o.period for o in self.orbits])

    @property
    def stability(self):
        return np.array([o.stability for o in self.orbits])

    def indices(self):
        """(n, 2) stability indices per member (real parts)."""
        out = []
        for o in self.orbits:
            nu = o.stability_indices()
            nu = np.real_if_close(nu)
            out.append(np.real(nu[:2]) if nu.size >= 2 else np.r_[np.real(nu), np.nan])
        return np.array(out)

    def jacobi_candidates(self, C):
        """One local seed per bracket, merging duplicate samples at a turning point."""
        cs = self.jacobi
        out = []
        for j in range(len(cs)-1):
            if min(cs[j:j+2]) <= C <= max(cs[j:j+2]):
                i = j + int(abs(cs[j+1]-C) < abs(cs[j]-C))
                if i in out and cs[i] != C:
                    i = j+1
                if i not in out:
                    out.append(i)
        return out or [int(np.argmin(abs(cs-C)))]

    def at_jacobi(self, C: float, sym: str | None = None, *, seed_index=None) -> PeriodicOrbit:
        """Member at Jacobi constant C, re-corrected at fixed energy.

        The guess is interpolated between two neighbouring members that have C between them, one of them the nearest member
        (or `seed_index`), and the result has to be as near to them as they are to each other: where the orbits change fast with C the
        correction can otherwise end on an orbit of another family."""
        Cs = self.jacobi
        i = int(np.argmin(np.abs(Cs - C))) if seed_index is None else seed_index
        o = self.orbits[i]
        sym = sym or o.symmetry

        def correct(x0, period):
            if sym == "none":
                return correct_at_jacobi(self.model, x0, period, C, family=self.name)
            return correct_symmetric(self.model, x0, period / 2, sym=sym, fix="jacobi", jacobi=C, family=self.name)
        pairs = [self.orbits[j] for j in (i + 1, i - 1) if 0 <= j < len(Cs) and Cs[i] != Cs[j] and (Cs[i] - C) * (Cs[j] - C) <= 0]
        for q in pairs:
            s = (C - o.jacobi) / (q.jacobi - o.jacobi)
            va, vb = np.append(o.x0, o.period), np.append(q.x0, q.period)
            room = np.linalg.norm(vb - va) + 1e-4
            guesses = [lambda: ((1 - s) * o.x0 + s * q.x0, (1 - s) * o.period + s * q.period), lambda: (o.x0, o.period)]
            guesses.append(lambda: self._walk(o, q, C, sym))
            for guess in guesses:
                try:
                    r = correct(*guess())
                except RuntimeError:
                    continue
                if np.linalg.norm(np.append(r.x0, r.period) - 0.5 * (va + vb)) < room:
                    return r
        return correct(o.x0, o.period) if not pairs else self._none(C)

    def _none(self, C):
        raise RuntimeError(f"no member of the family was found at C = {C:.6f} between its neighbours")

    def _walk(self, a, b, C, sym):
        """A guess at C between two members, reached from the first one in small steps along the family."""
        if sym == "none":
            for c in np.linspace(a.jacobi, C, 9)[1:-1]:
                a = correct_at_jacobi(self.model, a.x0, a.period, c)
            return a.x0, a.period
        free = list(_SYM[sym]["free"])
        va, vb = (np.append(o.x0[free], o.period / 2) for o in (a, b))
        side, step = np.sign(C - a.jacobi), float(np.linalg.norm(vb - va))

        def passed(X):
            x0 = np.zeros(6)
            x0[free] = X[:3]
            return side * (self.model.jacobi(x0) - C) >= 0
        near = continue_family(self.model, a, n=200, ds=step / 40, ds_max=step / 10, sym=sym, direction=vb - va, stop=passed).orbits
        m = min(near, key=lambda o: abs(o.jacobi - C))
        return m.x0, m.period

    def table(self):
        return np.array([[o.jacobi, o.period, o.stability, *o.x0] for o in self.orbits])

    def filter_non_impacting(self, min_alt_km: float = 0.0, n: int = 160) -> "OrbitFamily":
        """Return a copy of the family containing only members clearing both physical body radii."""
        out = OrbitFamily(self.model, self.name)
        idx_map: dict[int, int] = {}
        for old_i, o in enumerate(self.orbits):
            a1, a2 = self.model.min_altitudes_km(o.states(n).x)
            if a1 >= min_alt_km and a2 >= min_alt_km:
                idx_map[old_i] = len(out.orbits)
                out.orbits.append(o)
        if self.bifurcations:
            preserved = []
            for old_i, bkind, which_idx, orb in self.bifurcations:
                if old_i in idx_map:
                    preserved.append((idx_map[old_i], bkind, which_idx, orb))
                elif (old_i - 1) in idx_map:
                    preserved.append((idx_map[old_i - 1], bkind, which_idx, orb))
            out.bifurcations = preserved
        elif len(out.orbits) >= 2:
            detect_bifurcations(out, refine=False)
        return out


def detect_bifurcations(fam: OrbitFamily, refine: bool = True):
    """Flag members where a stability index crosses +1 (tangent) or -1
    (period-doubling) between consecutive members. With refine=True the
    crossing is located by the secant method on the start coordinate x0
    (re-correcting at fixed x0), and the bifurcating orbit is stored.

    Entries: (index, kind, which_index, orbit_or_None)."""
    nus = fam.indices()
    out = []
    for i in range(1, len(nus)):
        for j in range(nus.shape[1]):
            a, b = nus[i - 1, j], nus[i, j]
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            for target, kind in ((1.0, "tangent (nu=+1)"), (-1.0, "period-doubling (nu=-1)")):
                if (a - target) * (b - target) < 0:
                    orb = _refine_crossing(fam, i, j, target) if refine else None
                    out.append((i, kind, j, orb))
    fam.bifurcations = out
    return out


def _refine_crossing(fam, i, j, target, iters=30):
    o0, o1 = fam[i - 1], fam[i]
    if o0.symmetry not in _SYM:
        return None

    def nu_at(x):
        x0 = o0.x0 + (x - o0.x0[0]) / (o1.x0[0] - o0.x0[0]) * (o1.x0 - o0.x0)
        T = o0.period + (x - o0.x0[0]) / (o1.x0[0] - o0.x0[0]) * (o1.period - o0.period)
        po = correct_symmetric(fam.model, x0, T / 2, sym=o0.symmetry, fix="x", family=fam.name)
        nu = np.real(po.stability_indices())
        return nu[j] - target, po

    try:
        xa, xb = o0.x0[0], o1.x0[0]
        fa, _ = nu_at(xa)
        fb, pb = nu_at(xb)
        po = pb
        for _ in range(iters):
            xc = xb - fb * (xb - xa) / (fb - fa)
            fc, po = nu_at(xc)
            if abs(fc) < 1e-9 or abs(xc - xb) < 1e-14:
                break
            if fa * fc < 0:
                xb, fb = xc, fc
            else:
                xa, fa = xc, fc
        return po
    except RuntimeError:
        return None


def continue_family(model: CR3BP, seed: PeriodicOrbit, *, n=60, ds=1e-3, ds_max=0.02, sym=None,
                    name="", direction=None, stop=None, enforce_clearance: bool = False,
                    min_alt_km: float = 0.0, verbose=False) -> OrbitFamily:
    """Pseudo-arclength continuation of a symmetric family from a corrected member.

    When ``enforce_clearance=True``, continuation terminates cleanly before
    any orbit passes inside either primary's physical radius (+ ``min_alt_km``).
    """
    sym = sym or seed.symmetry
    spec = _SYM[sym]

    def fun(X):
        return _sym_residual(model, X, sym)

    r1_lu, r2_lu = model.primary_radii_lu()
    margin_lu = float(min_alt_km) / model.lstar
    p1, p2 = model.primary_positions()

    def _stop_combined(X):
        if stop is not None and stop(X):
            return True
        if enforce_clearance and (r1_lu > 0.0 or r2_lu > 0.0):
            xs = np.zeros(6)
            xs[list(spec["free"])] = X[:3]
            T_half = float(X[3])
            if T_half <= 0.0:
                return True
            try:
                # Fast half-period sample check for physical body impact
                sol = propagate(model, xs, 0.0, T_half, t_eval=np.linspace(0.0, T_half, 80), rtol=1e-8, atol=1e-9)
                r = sol.x[:, :3]
                if r1_lu > 0.0 and float(np.min(np.linalg.norm(r - p1[None, :], axis=1))) < (r1_lu + margin_lu):
                    return True
                if r2_lu > 0.0 and float(np.min(np.linalg.norm(r - p2[None, :], axis=1))) < (r2_lu + margin_lu):
                    return True
            except Exception:
                return False
        return False

    X0 = np.append(seed.x0[list(spec["free"])], seed.period / 2)
    fam = continuation(fun, X0, n=n, ds=ds, ds_max=ds_max, direction=direction,
                       stop=_stop_combined if (stop is not None or enforce_clearance) else None,
                       verbose=verbose)
    out = OrbitFamily(model, name or seed.family)
    for X in fam.members:
        xs = np.zeros(6)
        xs[list(spec["free"])] = X[:3]
        po = PeriodicOrbit(model, xs, 2 * X[3], family=out.name, symmetry=sym)
        if enforce_clearance and len(out.orbits) >= 1:
            a1, a2 = model.min_altitudes_km(po.states(100).x)
            if a1 < min_alt_km or a2 < min_alt_km:
                break
        out.orbits.append(po)
    detect_bifurcations(out)
    return out


# ------------------------------------------------------------ seeds


def _collinear_linear(model: CR3BP, L: str):
    xL = model.lagrange_points()[L]
    A = model.A(0.0, np.r_[xL, 0, 0, 0])
    Oxx, Oyy, Ozz = A[3, 0], A[4, 1], A[5, 2]
    b = 4 - Oxx - Oyy
    lam2 = (-b - np.sqrt(b * b - 4 * Oxx * Oyy)) / 2      # oscillatory root: -omega^2
    w = np.sqrt(-lam2)
    k = (w * w + Oxx) / (2 * w)
    wz = np.sqrt(-Ozz)
    return xL, w, k, wz


def _cap(model: CR3BP, km, hills):
    """km, or `hills` Hill radii of the secondary if that is smaller (small moons)."""
    return min(km, hills * (model.mu / 3.0) ** (1.0 / 3.0) * model.lstar)


def lyapunov_seed(model: CR3BP, L="L1", ax_km=1000.0) -> PeriodicOrbit:
    """Planar Lyapunov orbit from the linearisation, corrected at fixed x0.
    ax_km is the x-offset of the start point from L (sign picks the side)."""
    xL, w, k, _ = _collinear_linear(model, L)
    A = ax_km / model.lstar
    x0 = np.array([xL[0] - A, 0, 0, 0, k * A * w, 0])
    return correct_symmetric(model, x0, np.pi / w, fix="x", family=f"{L} Lyapunov")


def vertical_seed(model: CR3BP, L="L1", az_km=1000.0) -> PeriodicOrbit:
    xL, w, k, wz = _collinear_linear(model, L)
    Az = _cap(model, az_km, 0.0163) / model.lstar
    x0 = np.array([xL[0], 0, 0, 0, 0, Az * wz])
    return correct_symmetric(model, x0, np.pi / wz, sym="x-axis", fix="vz", family=f"{L} vertical")


def dro_seed(model: CR3BP, d_km=None) -> PeriodicOrbit:
    """Distant retrograde orbit about the secondary, started on the near side,
    d_km from it (default 0.32 Hill radii: 20,000 km in the Earth-Moon system)."""
    mu = model.mu
    d = (d_km if d_km is not None else 0.3219 * (mu / 3.0) ** (1.0 / 3.0) * model.lstar) / model.lstar
    x0 = np.array([1 - mu - d, 0, 0, 0, np.sqrt(mu / d) + d, 0])
    T = 2 * np.pi * np.sqrt(d**3 / mu) / (1 + np.sqrt(d**3 / mu))
    return correct_symmetric(model, x0, T / 2, fix="x", family="DRO")


def lyapunov_family(model: CR3BP, L="L1", n=60, ax_km=2000.0, **kw) -> OrbitFamily:
    seed = lyapunov_seed(model, L, _cap(model, ax_km, 0.0326))
    # grow the amplitude: x0 moves away from L
    xL = model.lagrange_points()[L][0]
    d = np.zeros(4)
    d[0] = np.sign(seed.x0[0] - xL)
    return continue_family(model, seed, n=n, name=f"{L} Lyapunov", direction=d, **kw)


def mirror_z(o: PeriodicOrbit) -> PeriodicOrbit:
    """The mirror image of an orbit in the plane z = 0, also a solution."""
    S = np.array([1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
    q = PeriodicOrbit(o.model, S * o.x0, o.period, family=o.family, symmetry=o.symmetry)
    if o._mono is not None:
        q._mono = S[:, None] * o._mono * S[None, :]
    return q


def is_north(o: PeriodicOrbit) -> bool:
    """True when the largest excursion from the plane is towards +z."""
    z = o.states(200).x[:, 2]
    return bool(z.max() > -z.min())


def _orient(fam: "OrbitFamily", north: bool) -> "OrbitFamily":
    """The family itself, or its mirror image where it came out on the other
    side (the side reached from a kick at the first crossing differs between L1 and L2)."""
    if is_north(fam.orbits[-1]) == north:
        return fam
    fam.orbits = [mirror_z(o) for o in fam.orbits]
    fam.bifurcations = [tuple(mirror_z(v) if isinstance(v, PeriodicOrbit) else v for v in b) for b in fam.bifurcations]
    return fam


def halo_family(model: CR3BP, L="L1", from_family: OrbitFamily | None = None, branch="N", n=60,
                z_kick=1e-3, **kw) -> OrbitFamily:
    """Halo family branching from the planar Lyapunov family at the bifurcation
    where a stability index crosses +1 (out-of-plane tangent bifurcation).

    branch "N" (northern) is the class whose largest excursion from the plane is
    towards +z, "S" towards -z: the convention of the JPL catalogue, at every point."""
    fam = from_family or lyapunov_family(model, L, n=80)
    bif = [b for b in fam.bifurcations if "tangent" in b[1]]
    if not bif:
        raise RuntimeError("no tangent bifurcation found on the Lyapunov family")
    i = bif[0][0]
    o = bif[0][3] if bif[0][3] is not None else fam[i]
    sg = 1.0 if branch.upper() == "N" else -1.0
    hill = (model.mu / 3.0) ** (1.0 / 3.0)
    name, err = f"{L} halo {branch}", None
    # the given kick first; smaller ones (in Hill radii) where it does not converge (small moons).
    # A kick too small for the first step falls back on the planar family: that result is refused.
    for zk in dict.fromkeys((z_kick, *(min(z_kick, f * hill) for f in (0.1, 0.04, 0.015, 0.006)))):
        x0 = o.x0.copy()
        x0[2] = sg * zk
        try:
            seed = correct_symmetric(model, x0, o.period / 2, fix="z", family=name)
            out = continue_family(model, seed, n=n, name=name, direction=np.array([0, sg, 0, 0]), **kw)
        except RuntimeError as e:
            err = e
            continue
        if np.abs([q.x0[2] for q in out.orbits[len(out) // 4:]]).min() > 0.2 * zk:
            return _orient(out, north=sg > 0)
        err = RuntimeError("the continuation fell back on the planar family")
    raise err


def from_catalogue(model: CR3BP, sys="earth-moon", family="halo", libr=None, branch=None,
                   every: int = 1) -> OrbitFamily:
    """Load a family from the JPL Three-Body Periodic Orbits catalogue.

    The catalogue's mass ratio differs from `model`'s in some systems (by 0.5 %
    for Sun-Earth); its states are periodic only with its own value, so the
    orbits then carry a model built from the catalogue's constants."""
    from . import jpl
    d = jpl.periodic_orbits(sys, family, libr=libr, branch=branch)
    c = d.get("system") or {}
    if c.get("mass_ratio") and abs(float(c["mass_ratio"]) - model.mu) > 1e-9 * model.mu:
        model = CR3BP(mu=float(c["mass_ratio"]), lstar=float(c["lunit"]), tstar=float(c["tunit"]),
                      primaries=model.primaries)
    fam = OrbitFamily(model, f"JPL {sys} {family} L{libr or ''}{branch or ''}")
    for row in d["data"][::every]:
        v = [float(s) for s in row]
        o = PeriodicOrbit(model, np.array(v[:6]), v[7], family=fam.name)
        o.catalogue = dict(jacobi=v[6], period=v[7], stability=v[8])
        fam.orbits.append(o)
    return fam


# ------------------------------------------------------------ geometry


def zero_velocity_grid(model: CR3BP, C: float, xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), n=400):
    """2*Omega - C on a grid: forbidden where negative (planar, z = 0)."""
    x = np.linspace(*xlim, n)
    y = np.linspace(*ylim, n)
    X, Y = np.meshgrid(x, y)
    mu = model.mu
    r1 = np.hypot(X + mu, Y)
    r2 = np.hypot(X - 1 + mu, Y)
    om = 0.5 * (X**2 + Y**2) + (1 - mu) / r1 + mu / r2
    return X, Y, 2 * om - C


def zero_velocity_surface(model: CR3BP, C: float, *, reach=1.6, depth=None, n=136, layers=34, both=True):
    """The surface 2*Omega = C, and the part of the plane z = 0 that a spacecraft with this Jacobi constant cannot reach.

    Half of the surface is one mesh without seams, the other half its mirror image: marching tetrahedra on a grid that is finer near the smaller body,
    with every corner put on the surface by bisection along its edge. The plane is cut on the same grid, so that both meet on
    the zero-velocity curve. Around the bodies the surface is complete; the outer wall, which has no end, is drawn to
    |z| = depth, by default a little past the surface around the larger body. Returns dict(vertices, faces, normals,
    plane_vertices, plane_faces), with both=False only the half below the plane. Parts are None when they do not exist at this C."""
    mu = model.mu
    w = max(0.8 * (mu / 3.0) ** (1.0 / 3.0), 0.02)

    def G(X, Y, z2=0.0):
        return (X * X + Y * Y + 2 * (1 - mu) / np.sqrt(np.maximum((X + mu) ** 2 + Y * Y + z2, 1e-14))
                + 2 * mu / np.sqrt(np.maximum((X - 1 + mu) ** 2 + Y * Y + z2, 1e-14)) - C)

    def grad(P):
        X, Y, Z = P.T
        a = 2 * (1 - mu) / np.maximum((X + mu) ** 2 + Y * Y + Z * Z, 1e-14) ** 1.5
        b = 2 * mu / np.maximum((X - 1 + mu) ** 2 + Y * Y + Z * Z, 1e-14) ** 1.5
        return np.column_stack([2 * X - a * (X + mu) - b * (X - 1 + mu), 2 * Y - (a + b) * Y, -(a + b) * Z])

    def bisect(f, lo, hi, n=60):
        """The place between lo (f > 0) and hi (f < 0), elementwise."""
        lo, hi = np.array(lo, float), np.array(hi, float)
        for _ in range(n):
            mid = 0.5 * (lo + hi)
            up = f(mid) > 0
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return 0.5 * (lo + hi)

    # the grid: past the outer wall in x and y, and below the bowl of the larger body in z, with a layer at z = -depth
    wall = float(bisect(lambda r: -(r * r + 2 / r - C), 1.0, 10.0)) if C > 3 else 1.0
    reach = max(reach, 1.08 * wall)
    bowl = float(bisect(lambda z: G(-mu, 0.0, z * z), 1e-6, 10.0))
    depth = max(0.5, 1.12 * bowl) if depth is None else depth
    r, a = np.meshgrid(np.linspace(0.7, reach, 200), np.linspace(-np.pi, np.pi, 181))
    while (G(r * np.cos(a), r * np.sin(a), depth**2) >= 0).all(axis=1).any() and depth < 3.0:        # the ridge is above z = -depth
        depth += 0.05

    def axis(centre, m):
        q = np.linspace(-reach, reach, 6000)
        f = q / reach + 1.6 * np.arctan((q - centre) / w)
        return np.interp(np.linspace(f[0], f[-1], m), f, q)
    x, y = axis(1 - mu, n), axis(0.0, n | 1)
    z = -depth * np.linspace(0, 1, layers) ** 1.4
    if bowl > depth:
        z = np.concatenate([z, np.linspace(-depth, -1.03 * bowl, 2 + int(layers * (1.03 * bowl - depth) / depth))[1:]])
    shape = nx, ny, nz = len(x), len(y), len(z)
    X, Y = np.meshgrid(x, y, indexing="ij")
    g = G(X[..., None], Y[..., None], (z * z)[None, None])
    inside = g > 0
    res = dict(vertices=None, faces=None, normals=None, plane_vertices=None, plane_faces=None)

    def corners(ids):
        i, j, k = np.unravel_index(ids, shape)
        return np.column_stack([x[i], y[j], z[k]])

    def on_edges(A, B):
        """Points of the surface on the edges between the nodes A and B, each edge once: (points, number of each edge)."""
        lo, hi = np.minimum(A, B).astype(np.int64), np.maximum(A, B).astype(np.int64)       # the key needs 64 bits, also in a browser
        key, number = np.unique(lo * g.size + hi, return_inverse=True)
        lo, hi = key // g.size, key % g.size
        swap = ~inside.ravel()[lo]
        P, Q = corners(np.where(swap, hi, lo)), corners(np.where(swap, lo, hi))
        at = lambda u: P + u[:, None] * (Q - P)                                                              # noqa: E731
        u = bisect(lambda u: G(at(u)[:, 0], at(u)[:, 1], at(u)[:, 2] ** 2), np.zeros(len(P)), np.ones(len(P)))
        return at(u), number

    step = np.array([ny * nz, nz, 1])
    # the forbidden part of the plane, from two triangles in each square of the first layer
    I, J = (q.ravel() for q in np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij"))
    o = I * step[0] + J * step[1]
    tri = np.vstack([np.column_stack([o, o + step[0], o + step[0] + step[1]]), np.column_stack([o, o + step[0] + step[1], o + step[1]])])
    out = ~inside.ravel()[tri]
    c = out.sum(1)
    if c.any():
        whole = tri[c == 3]
        one, two = tri[c == 1], tri[c == 2]
        k1, k2 = out[c == 1].argmax(1), (~out[c == 2]).argmax(1)
        r1, r2 = np.arange(len(one)), np.arange(len(two))
        p, q, s = one[r1, k1], one[r1, (k1 + 1) % 3], one[r1, (k1 + 2) % 3]                              # p is forbidden
        u, v, t = two[r2, k2], two[r2, (k2 + 1) % 3], two[r2, (k2 + 2) % 3]                              # u is allowed
        A, B = np.concatenate([p, p, u, u]), np.concatenate([q, s, v, t])
        E, number = on_edges(A, B)
        number = number + g.size                                                                             # after the numbers of the nodes
        a1, a2 = number[:len(p)], number[len(p):2 * len(p)]
        b1, b2 = number[2 * len(p):2 * len(p) + len(u)], number[2 * len(p) + len(u):]
        F = np.vstack([whole, np.column_stack([p, a1, a2]), np.column_stack([v, t, b2]), np.column_stack([v, b2, b1])])
        keep, inv = np.unique(F, return_inverse=True)
        node = keep < g.size
        V = np.empty((len(keep), 3))
        V[node], V[~node] = corners(keep[node]), E[keep[~node] - g.size]
        res.update(plane_vertices=V, plane_faces=inv.reshape(F.shape))

    # the surface: six tetrahedra in each box where the sign changes
    box = np.zeros((nx - 1, ny - 1, nz - 1), int)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                box += inside[i:nx - 1 + i, j:ny - 1 + j, k:nz - 1 + k]
    I, J, L = np.nonzero((box > 0) & (box < 8))
    o = I * step[0] + J * step[1] + L
    T = np.vstack([np.column_stack([o, o + step[a], o + step[a] + step[b], o + step.sum()]) for a in range(3) for b in range(3) if a != b])
    s = inside.ravel()[T]
    T, s = T[(s.sum(1) % 4) != 0], s[(s.sum(1) % 4) != 0]
    A, B, c = [], [], s.sum(1)
    for m in (1, 3):                                                         # one corner on its own side: a triangle
        t, q = T[c == m], s[c == m]
        lone = (q if m == 1 else ~q).argmax(1)
        i = np.arange(len(t))
        A += [t[i, lone]] * 3
        B += [t[i, (lone + d) % 4] for d in (1, 2, 3)]
    t = np.take_along_axis(T[c == 2], np.argsort(~s[c == 2], axis=1, kind="stable"), axis=1)                 # two and two: a quadrilateral
    A += [t[:, 0], t[:, 0], t[:, 1], t[:, 1]]
    B += [t[:, 2], t[:, 3], t[:, 3], t[:, 2]]
    if sum(len(q) for q in A):
        V, number = on_edges(np.concatenate(A), np.concatenate(B))
        e = np.split(number, np.cumsum([len(q) for q in A])[:-1])
        F = np.vstack([np.column_stack(e[0:3]), np.column_stack(e[3:6]), np.column_stack(e[6:9]), np.column_stack([e[6], e[8], e[9]])])
        far = (V[F][:, :, 2].min(1) < -depth - 1e-12) & (np.hypot(V[F][:, :, 0], V[F][:, :, 1]).min(1) > 0.5 * (wall + 0.7))
        F, V = _used(F[~far], V)
        N = grad(V)
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
        if both:
            up = [1.0, 1.0, -1.0]
            F, V, N = np.vstack([F, F[:, ::-1] + len(V)]), np.vstack([V, V * up]), np.vstack([N, N * up])
        res.update(vertices=V, faces=F, normals=N)
    return res


def _used(F, V):
    """Faces and vertices without the vertices that no face uses."""
    keep, inv = np.unique(F, return_inverse=True)
    return inv.reshape(F.shape), V[keep]


# ------------------------------------------------------------ manifolds


@dataclass
class Manifold:
    orbit: PeriodicOrbit
    stable: bool
    branch: int
    phases: np.ndarray        # tau in [0, T)
    seeds: np.ndarray         # (n, 6)
    result: object            # BatchResult
    eps: float

    def crossings(self, k=1, event=0):
        """(phase, t, state) at the k-th crossing of the section event."""
        t, x = self.result.crossings(event, k)
        ok = np.isfinite(t)
        return self.phases[ok], t[ok], x[ok]

    def tubes(self, n_traj=40, n=300, t_max=None):
        """Dense samples of a subset of manifold arcs for 3D plotting, up to `t_max` [TU] from the orbit if it is given."""
        out = []
        for i in np.linspace(0, len(self.seeds) - 1, min(n_traj, len(self.seeds))).astype(int):
            tf = self.result.tf[i]
            if t_max is not None:
                tf = float(np.copysign(min(abs(tf), abs(t_max)), tf))
            sol = propagate(self.orbit.model, self.seeds[i], 0.0, tf, t_eval=np.linspace(0, tf, n))
            out.append(sol.x)
        return out


def manifold_directions(po: PeriodicOrbit):
    """Largest multiplier with the unstable and stable eigenvectors of the monodromy matrix. ValueError for an orbit that is
    not unstable, and for one whose largest multipliers are complex: it has no single real direction."""
    lam, V = po.eig()
    iu = int(np.argmax(np.abs(lam)))
    is_ = int(np.argmin(np.abs(lam)))
    if abs(lam[iu]) < 1 + 1e-6:
        raise ValueError("orbit is not unstable: no hyperbolic manifolds")
    if abs(np.imag(lam[iu])) > 1e-6 * abs(lam[iu]):
        raise ValueError("the largest multipliers of this orbit are complex: its manifolds have no single real direction")
    return np.real(lam[iu]), np.real(V[:, iu]), np.real(V[:, is_])


def manifold(po: PeriodicOrbit, *, stable: bool, branch: int = 1, n: int = 200, eps_km: float = 50.0,
             t_max: float = 10.0, events=None, max_events=8, rtol=1e-12, atol=1e-12) -> Manifold:
    """Globalise the stable or unstable manifold of po.

    Seeds x(tau) +/- eps v(tau)/|v_r(tau)|, with v transported by the STM, so eps
    is a physical position offset. Unstable branches run forward, stable ones
    backward, until t_max or a terminal event."""
    m = po.model
    lam, vu, vs = manifold_directions(po)
    v = vs if stable else vu
    taus = np.linspace(0.0, po.period, n, endpoint=False)
    b = propagate_batch(m, np.tile(po.x0, (n, 1)), 0.0, taus, stm=True)
    xs = b.xf.copy()
    xs[0] = po.x0
    phis = b.stm.copy()
    phis[0] = np.eye(6)
    vt = np.einsum("nij,j->ni", phis, v)
    vt /= np.linalg.norm(vt[:, :3], axis=1)[:, None]
    # keep a consistent orientation along the orbit
    for i in range(1, n):
        if np.dot(vt[i], vt[i - 1]) < 0:
            vt[i] = -vt[i]
    eps = eps_km / m.lstar
    seeds = xs + branch * eps * vt
    tf = -t_max if stable else t_max
    res = propagate_batch(m, seeds, 0.0, tf, events=events, max_events=max_events, rtol=rtol, atol=atol)
    return Manifold(po, stable, branch, taus, seeds, res, eps)


# ------------------------------------------------------- connections


def _polyline_intersections(P, Q):
    """Intersections of polylines P (n,2) and Q (m,2): list of (i, s, j, u)
    with point P[i] + s (P[i+1]-P[i]) = Q[j] + u (Q[j+1]-Q[j])."""
    out = []
    for i in range(len(P) - 1):
        p, r = P[i], P[i + 1] - P[i]
        qs, ss = Q[:-1], Q[1:] - Q[:-1]
        rxs = r[0] * ss[:, 1] - r[1] * ss[:, 0]
        qp = qs - p
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (qp[:, 0] * ss[:, 1] - qp[:, 1] * ss[:, 0]) / rxs
            u = (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / rxs
        ok = np.nonzero((rxs != 0) & (s >= 0) & (s <= 1) & (u >= 0) & (u <= 1))[0]
        for j in ok:
            out.append((i, float(s[j]), int(j), float(u[j])))
    return out


@dataclass
class Connection:
    orbit_a: PeriodicOrbit
    orbit_b: PeriodicOrbit
    tau_a: float
    tau_b: float
    t_a: float               # time from seed on A to the patch point
    t_b: float               # time (negative) from seed on B back to the patch point
    x_patch_a: np.ndarray
    x_patch_b: np.ndarray
    dv: float
    eps: float
    residual: float

    def arcs(self, n=400):
        m = self.orbit_a.model
        sa = _seed(self.orbit_a, self.tau_a, False, self.eps, self.sign_a)
        sb = _seed(self.orbit_b, self.tau_b, True, self.eps, self.sign_b)
        A = propagate(m, sa, 0, self.t_a, t_eval=np.linspace(0, self.t_a, n))
        B = propagate(m, sb, 0, self.t_b, t_eval=np.linspace(0, self.t_b, n))
        return A, B

    def to_trajectory(self):
        from .trajectory import Segment, Trajectory
        m = self.orbit_a.model
        sa = _seed(self.orbit_a, self.tau_a, False, self.eps, self.sign_a)
        sb = _seed(self.orbit_b, self.tau_b, True, self.eps, self.sign_b)
        s1 = Segment(m, 0.0, self.t_a, sa, kind="manifold", provenance=dict(manifold="unstable"))
        # stable arc stored forward in time: from patch point to the seed on B
        s2 = Segment(m, self.t_a, self.t_a - self.t_b, self.x_patch_b, kind="manifold",
                     provenance=dict(manifold="stable"))
        for s in (s1, s2):
            s.propagate()
        tr = Trajectory.chain([s1, s2], scenario="cr3bp-connection", fidelity="cr3bp")
        tr.nodes[1].events.append(dict(type="dv", vector=(self.x_patch_b[3:] - self.x_patch_a[3:]).tolist(),
                                       frame="synodic"))
        return tr


def _seed(po, tau, stable, eps, sign):
    """The start of a manifold trajectory at the time tau along the orbit. The orientation is the one of manifold(): continuous
    from tau = 0. It is kept with the orbit, and so are the last seeds, which a search asks for again and again."""
    kept = po.__dict__.setdefault("_seeds", {})
    key = (stable, float(tau), eps, sign)
    if key in kept:
        return kept[key].copy()
    if ("v", stable) not in kept:
        _, vu, vs = manifold_directions(po)
        v, n = vs if stable else vu, 401
        taus = np.linspace(0.0, po.period, n)
        w = propagate_batch(po.model, np.tile(po.x0, (n, 1)), 0.0, taus, stm=True).stm @ v
        w[0] = v
        w = w[:, :3] / np.linalg.norm(w[:, :3], axis=1)[:, None]
        turned = np.cumprod(np.r_[1.0, np.where(np.sum(w[1:] * w[:-1], axis=1) < 0, -1.0, 1.0)])
        kept["v", stable] = v, taus, w * turned[:, None]
    v, taus, w = kept["v", stable]
    if tau == 0.0:
        x, vt = po.x0, v / np.linalg.norm(v[:3])
    else:
        s = propagate(po.model, po.x0, 0.0, tau, stm=True)
        x, vt = s.xf, s.stm @ v
        vt /= np.linalg.norm(vt[:3])
        if np.dot(vt[:3], w[min(int(np.searchsorted(taus, tau)) - 1, len(w) - 1)]) < 0:
            vt = -vt
    if len(kept) > 500:
        for k in [k for k in kept if len(k) == 4]:
            del kept[k]
    kept[key] = x + sign * eps * vt
    return kept[key].copy()


def heteroclinic(Wu: Manifold, Ws: Manifold, k_u=1, k_s=1, planar=True, tol=1e-10):
    """Connections between the unstable manifold Wu of orbit A and the stable
    manifold Ws of orbit B on their common section (event 0).

    planar: curve-curve intersection in (y, vy) on x = const, then Newton on
    (tau_a, t_a, tau_b, t_b) for full-state continuity (zero Delta-v).
    spatial: closest approach in a scaled 4D metric, then position continuity
    only; the residual velocity jump is reported as Delta-v."""
    pa, ta, xa = Wu.crossings(k_u)
    pb, tb, xb = Ws.crossings(k_s)
    if len(xa) < 2 or len(xb) < 2:
        return []
    ev = Wu.result  # noqa: F841 (kept for debugging)
    m = Wu.orbit.model
    comp = (1, 4)       # (y, vy) for an x = const section
    cands = []
    if planar:
        for i, s, j, u in _polyline_intersections(xa[:, comp], xb[:, comp]):
            cands.append((pa[i] + s * (pa[i + 1] - pa[i]), ta[i] + s * (ta[i + 1] - ta[i]),
                          pb[j] + u * (pb[j + 1] - pb[j]), tb[j] + u * (tb[j + 1] - tb[j])))
    else:
        # position continuity only: the (y, z) traces of the two curves on the
        # section are planar curves, which do intersect generically; the
        # velocity jump there is the reported Delta-v
        for i, s_, j, u in _polyline_intersections(xa[:, (1, 2)], xb[:, (1, 2)]):
            cands.append((pa[i] + s_ * (pa[i + 1] - pa[i]), ta[i] + s_ * (ta[i + 1] - ta[i]),
                          pb[j] + u * (pb[j + 1] - pb[j]), tb[j] + u * (tb[j + 1] - tb[j])))
        if not cands:
            D = np.linalg.norm(xa[:, None, 1:3] - xb[None, :, 1:3], axis=2)
            i, j = np.unravel_index(np.argmin(D), D.shape)
            cands.append((pa[i], ta[i], pb[j], tb[j]))
    out = []
    Ta, Tb = Wu.orbit.period, Ws.orbit.period
    for (tau_a, t_a, tau_b, t_b) in cands:
        X = np.array([tau_a, t_a, tau_b, t_b])

        flown = {}                       # the derivative changes one number at a time: half of the arcs come back

        def arc(W, tau, t, stable):
            key = (stable, tau, t)
            if key not in flown:
                flown[key] = propagate(m, _seed(W.orbit, tau, stable, W.eps, W.branch), 0.0, t).xf
            return flown[key]

        def states(X):
            return arc(Wu, X[0] % Ta, X[1], False), arc(Ws, X[2] % Tb, X[3], True)

        sec = Wu.result  # section is event 0 of the manifolds; x = const assumed
        xsec = xa[0, 0]

        def fun(X):
            A, B = states(X)
            if planar:
                F = np.array([A[0] - xsec, B[0] - xsec, A[1] - B[1], A[4] - B[4]])
            else:
                F = np.array([A[0] - xsec, A[0] - B[0], A[1] - B[1], A[2] - B[2]])
            J = np.zeros((4, 4))
            h = 1e-7

            def res(A, B):
                if planar:
                    return np.array([A[0] - xsec, B[0] - xsec, A[1] - B[1], A[4] - B[4]])
                return np.array([A[0] - xsec, A[0] - B[0], A[1] - B[1], A[2] - B[2]])
            for c in range(4):
                Xp, Xm = X.copy(), X.copy()
                Xp[c] += h
                Xm[c] -= h
                J[:, c] = (res(*states(Xp)) - res(*states(Xm))) / (2 * h)
            return F, J

        del sec
        if planar:
            r = newton(fun, X, tol=tol, maxiter=25)
        else:
            # manifold maps amplify errors by the stability index: trust-region least squares
            from scipy.optimize import least_squares
            from .solvers import NewtonResult

            def resid(Z):
                A, B = states(Z)
                return np.array([A[0] - xsec, A[0] - B[0], A[1] - B[1], A[2] - B[2]])
            ls = least_squares(resid, X, method="trf", x_scale=0.05, xtol=1e-14, ftol=1e-14, gtol=1e-14,
                               max_nfev=400, diff_step=1e-8)
            fr = float(np.linalg.norm(ls.fun))
            r = NewtonResult(ls.x, fr < max(tol, 1e-9), int(ls.nfev), [fr])
        A, B = states(r.x)
        c = Connection(Wu.orbit, Ws.orbit, r.x[0] % Ta, r.x[2] % Tb, r.x[1], r.x[3], A, B,
                       float(np.linalg.norm((A[3:] - B[3:]) * m.vstar)), Wu.eps,
                       float(r.residuals[-1]))
        c.sign_a, c.sign_b = Wu.branch, Ws.branch
        c.converged = r.converged
        out.append(c)
    return out



def manifold_toward(po: PeriodicOrbit, *, stable: bool, point, events, **kw) -> Manifold:
    """The manifold branch whose first event crossings lie closest (median)
    to `point` (e.g. the secondary for interior L1/L2 branches)."""
    best, dbest = None, np.inf
    for br in (1, -1):
        W = manifold(po, stable=stable, branch=br, events=events, **kw)
        _, _, x = W.crossings(1)
        if len(x) < 3:
            continue
        d = float(np.median(np.linalg.norm(x[:, :3] - np.asarray(point), axis=1)))
        if d < dbest:
            best, dbest = W, d
    if best is None:
        raise RuntimeError("no branch reaches the section")
    return best


@dataclass
class Bridge:
    """Two-impulse transfer from W^u(A) to W^s(B) across a section gap."""
    x_dep: np.ndarray        # state on W^u(A) before the first impulse
    v_dep: np.ndarray        # velocity after the first impulse
    x_arr: np.ndarray        # state on W^s(B) after the second impulse
    t_transfer: float
    dv1: float               # km/s
    dv2: float               # km/s
    params: np.ndarray       # tau_a, t_a, tau_b, t_b, T

    @property
    def dv(self):
        return self.dv1 + self.dv2


def _shoot_position(m, r0, v0, T, r1, tol=1e-11, maxiter=20):
    """CR3BP single shooting: velocity at r0 reaching r1 after T."""
    v = np.asarray(v0, float).copy()
    for _ in range(maxiter):
        s = propagate(m, np.r_[r0, v], 0.0, T, stm=True)
        if s.status < 0:
            return None
        F = s.xf[:3] - r1
        if np.linalg.norm(F) < tol:
            return v
        try:
            v = v - np.linalg.solve(s.stm[:3, 3:], F)
        except np.linalg.LinAlgError:
            return None
    return v if np.linalg.norm(F) < 1e-8 else None


def bridge(Wu: Manifold, Ws: Manifold, k_u=1, k_s=1, T_guess=None, maxiter=400) -> Bridge:
    """Close a spatial connection whose section traces do not intersect with
    two impulses: start from the closest (y, z) pair of crossings, then
    minimise |dv1| + |dv2| over (tau_a, t_a, tau_b, t_b, T) with Nelder-Mead;
    the transfer arc is found by single shooting on the departure velocity.
    RuntimeError if a manifold does not reach the section or no arc is found."""
    from scipy.optimize import minimize
    m = Wu.orbit.model
    pa, ta, xa = Wu.crossings(k_u)
    pb, tb, xb = Ws.crossings(k_s)
    if not len(xa) or not len(xb):
        raise RuntimeError("bridge: a manifold does not reach the section")
    D = np.linalg.norm(xa[:, None, 1:3] - xb[None, :, 1:3], axis=2)
    i, j = np.unravel_index(np.argmin(D), D.shape)
    gap = D[i, j]
    speed = 0.5 * (np.linalg.norm(xa[i, 3:]) + np.linalg.norm(xb[j, 3:]))
    T0 = T_guess if T_guess is not None else max(2.0 * gap / max(speed, 1e-3), 0.02)
    Ta, Tb = Wu.orbit.period, Ws.orbit.period
    cache = {}

    def ends(p):
        sa = _seed(Wu.orbit, p[0] % Ta, False, Wu.eps, Wu.branch)
        sb = _seed(Ws.orbit, p[2] % Tb, True, Ws.eps, Ws.branch)
        A = propagate(m, sa, 0.0, p[1]).xf
        B = propagate(m, sb, 0.0, p[3]).xf
        return A, B

    def cost(p):
        key = tuple(np.round(p, 12))
        if key in cache:
            return cache[key][0]
        if p[4] <= 1e-4:
            return 1e3
        A, B = ends(p)
        # back the departure point off by T/2 along W^u and the arrival point forward by T/2 along W^s
        v = _shoot_position(m, A[:3], A[3:], p[4], B[:3])
        if v is None:
            cache[key] = (1e3, None)
            return 1e3
        end = propagate(m, np.r_[A[:3], v], 0.0, p[4]).xf
        c = (np.linalg.norm(v - A[3:]) + np.linalg.norm(B[3:] - end[3:])) * m.vstar
        cache[key] = (c, (A, v, B))
        return c

    p0 = np.array([pa[i], ta[i] - 0.5 * T0, pb[j], tb[j] + 0.5 * T0, T0])
    r = minimize(cost, p0, method="Nelder-Mead",
                 options=dict(maxiter=maxiter, xatol=1e-7, fatol=1e-6, initial_simplex=None))
    cost(r.x)
    found = cache.get(tuple(np.round(r.x, 12)), (None, None))[1]
    if found is None:
        raise RuntimeError("bridge: no arc between the two manifolds was found")
    A, v, B = found
    end = propagate(m, np.r_[A[:3], v], 0.0, r.x[4]).xf
    return Bridge(A, v, B, float(r.x[4]), float(np.linalg.norm(v - A[3:]) * m.vstar),
                  float(np.linalg.norm(B[3:] - end[3:]) * m.vstar), r.x)


# ---------------------------------- Homoclinic & general-section connections
def homoclinic(po: PeriodicOrbit, *, branch: int = 1, k_u: int = 1, k_s: int = 1,
               section_x: float | None = None, planar: bool = True, n: int = 160,
               eps_km: float = 50.0, t_max: float = 12.0, tol: float = 1e-10) -> list[Connection]:
    """Homoclinic connections ``po -> po`` returning to the same periodic orbit.

    Defaults to the section ``x = 1 - mu`` (around the secondary) when ``branch``
    points toward the secondary, or ``x = -mu`` (around the primary) otherwise.
    Supports multi-loop ``(k_u, k_s)`` crossings.
    """
    m = po.model
    ev_x = (1.0 - m.mu) if section_x is None else float(section_x)
    from .propagate import section
    ev = [section(0, ev_x)]
    Wu = manifold(po, stable=False, branch=branch, n=n, eps_km=eps_km, t_max=t_max, events=ev, max_events=max(4, k_u + 1))
    Ws = manifold(po, stable=True, branch=branch, n=n, eps_km=eps_km, t_max=t_max, events=ev, max_events=max(4, k_s + 1))
    return heteroclinic(Wu, Ws, k_u=k_u, k_s=k_s, planar=planar, tol=tol)


def connect_orbits(po_a: PeriodicOrbit, po_b: PeriodicOrbit, *,
                   branch_u: int = 1, branch_s: int = -1,
                   section_kind: str = "x", section_value: float | None = None,
                   k_u: int = 1, k_s: int = 1, n: int = 160, eps_km: float = 50.0,
                   t_max: float = 12.0, planar: bool = True, tol: float = 1e-10):
    """Connect arbitrary ``po_a -> po_b`` (homoclinic if ``po_a is po_b``,
    heteroclinic if same Jacobi energy, or minimum-Δv bridge if energies differ)
    on an arbitrary Poincaré section (``'x'``, ``'y'``, ``'r'``, ``'apsis'``)."""
    from .propagate import apsis, range_event, section
    m = po_a.model
    sk = section_kind.lower()
    if sk == "x":
        val = (1.0 - m.mu) if section_value is None else float(section_value)
        ev = [section(0, val)]
    elif sk == "y":
        val = 0.0 if section_value is None else float(section_value)
        ev = [section(1, val)]
    elif sk == "apsis":
        ev = [apsis((1.0 - m.mu, 0.0, 0.0), direction=1)]
    elif sk == "r":
        val = 0.1 if section_value is None else float(section_value)
        ev = [range_event((1.0 - m.mu, 0.0, 0.0), val)]
    else:
        raise ValueError(f"unsupported section_kind {section_kind!r}")
    Wu = manifold(po_a, stable=False, branch=branch_u, n=n, eps_km=eps_km, t_max=t_max, events=ev, max_events=max(4, k_u + 1))
    Ws = manifold(po_b, stable=True, branch=branch_s, n=n, eps_km=eps_km, t_max=t_max, events=ev, max_events=max(4, k_s + 1))
    same_energy = abs(po_a.jacobi - po_b.jacobi) < 1e-5
    if sk == "x" and same_energy:
        conns = heteroclinic(Wu, Ws, k_u=k_u, k_s=k_s, planar=planar, tol=tol)
        if conns:
            return dict(kind="homoclinic" if po_a is po_b else "heteroclinic", connections=conns, Wu=Wu, Ws=Ws)
    # Closest-approach section or different-energy impulsive bridge
    pa, ta, xa = Wu.crossings(k_u)
    pb, tb, xb = Ws.crossings(k_s)
    if len(xa) == 0 or len(xb) == 0:
        return dict(kind="none", connections=[], Wu=Wu, Ws=Ws)
    D = np.linalg.norm(xa[:, None, :3] - xb[None, :, :3], axis=2)
    i, j = np.unravel_index(int(np.argmin(D)), D.shape)
    dv_nd = float(np.linalg.norm(xb[j, 3:6] - xa[i, 3:6]))
    return dict(
        kind="bridge", Wu=Wu, Ws=Ws, connections=[],
        best=dict(
            tau_u=float(pa[i]), t_u=float(ta[i]), x_u=xa[i].copy(),
            tau_s=float(pb[j]), t_s=float(tb[j]), x_s=xb[j].copy(),
            pos_gap_km=float(D[i, j] * m.lstar),
            dv_ms=float(dv_nd * m.vstar * 1000.0),
        ),
    )
