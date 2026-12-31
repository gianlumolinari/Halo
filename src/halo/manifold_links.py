"""Connections between libration-point orbits along their invariant manifolds.

Same system (planar CR3BP):

* heteroclinic: orbit A about one collinear point to orbit B about the other
  at the same Jacobi constant, through the region of the smaller body;
* homoclinic: orbit A back to itself, through the region of the smaller
  body, around the larger body (L1 orbits) or around both from outside (L2
  orbits).

The unstable manifold of A and the stable manifold of B are cut on a section
(x = 1 - mu for the smaller body's region, y = 0 otherwise); in the planar
problem each cut is a closed curve in two coordinates, and at equal Jacobi
constant a crossing of the two curves is a trajectory that leaves A and
arrives at B with no manoeuvre. Each crossing is refined by Newton iteration
on (phase on A, time on the unstable arc, phase on B, time on the stable
arc).

Spatial orbits (halo, vertical Lyapunov; ``family``): each manifold is a
two-dimensional surface in the five-dimensional energy level. Two of them
meet only by exception, and choosing the energy is not enough in general. It
is enough for a homoclinic connection that is its own mirror image in the xz
plane, so these exist at isolated energies. On the section the two cuts are
curves in (position, velocity) whose position projections cross.
Each such crossing is refined to an exact position match, and the velocity
difference there is the manoeuvre of that connection (``connect``);
``scan_energy`` repeats this across the energies two families share and
returns the lowest manoeuvre; ``natural`` then varies the Jacobi constant
together with the two phases and times to reach a full-state match, which
succeeds near the energy of such a symmetric connection.

Planar orbits of different Jacobi constants cannot be joined without a
manoeuvre: at a common point the speeds differ by sqrt(2 Omega - C_A) -
sqrt(2 Omega - C_B), which bounds the manoeuvre from below. ``connect`` then
pairs points of the two cuts at the same position on the section, keeps the
local minima of the velocity difference and refines each one.

Two systems that share a body (patched three-body approximation, Koon, Lo,
Marsden and Ross, "Low energy transfer to the Moon", Celest. Mech. Dyn.
Astron. 81, 2001): the unstable tube of A in the first system and the stable
tube of B in the second are both written about the shared body. A rotation
about that body (the relative phase of the two systems) is free, so two
points can be patched when they are at the same distance from it; the
manoeuvre is the difference of their inertial radial and transverse
velocities. Out of the plane the two points must also be at the same height
above the plane of the bodies (the two planes are taken as one), and the
vertical velocity difference is added. The cheapest such pair is returned. Each tube is propagated in
its own system only: the other system's third body is ignored, which is the
approximation.
"""
from __future__ import annotations

from itertools import product

import numpy as np

from . import constants as K
from . import cr3bp
from .models import CR3BP
from .propagate import propagate, propagate_batch, section

REALMS = ("secondary", "primary", "outside")
NATURAL_DV = 1e-6          # km/s: below this a connection counts as needing no manoeuvre


# ------------------------------------------------------------------ orbits


def lyapunov(model: CR3BP, L: str, *, ax_km: float | None = None, C: float | None = None, n: int = 60):
    """Planar Lyapunov orbit about ``L`` ("L1" or "L2"): the family member with
    x-amplitude nearest ``ax_km``, or the one at Jacobi constant ``C``
    (re-corrected at that energy)."""
    fam = cr3bp.lyapunov_family(model, L, n=n)
    if C is not None:
        Cs = fam.jacobi
        if not (Cs.min() - 1e-9 <= C <= Cs.max() + 1e-9):
            raise ValueError(f"no {L} Lyapunov orbit at C = {C:.6f}: the computed family spans "
                             f"{Cs.min():.6f} to {Cs.max():.6f}")
        return fam.at_jacobi(C)
    if ax_km is None:
        return fam.orbits[0]
    amp = np.array([np.ptp(o.states(200).x[:, 0]) / 2 * model.lstar for o in fam.orbits])
    return fam.orbits[int(np.argmin(np.abs(amp - ax_km)))]


FAMILIES = ("Lyapunov", "halo (north)", "halo (south)", "vertical", "axial", "far halo (north)", "far halo (south)")
_FAMILY_CACHE: dict = {}


def _axial_family(model: CR3BP, L: str, n: int):
    """Axial family: branches from the planar Lyapunov family at its second
    tangent bifurcation, out of the plane, symmetric about the x axis."""
    ly = cr3bp.lyapunov_family(model, L, n=2 * n)
    tb = [b for b in ly.bifurcations if "tangent" in b[1]]
    if len(tb) < 2:
        raise RuntimeError(f"the {L} Lyapunov family computed does not reach the axial bifurcation")
    o = tb[1][3] if tb[1][3] is not None else ly[tb[1][0]]
    err = None
    for kick in (1e-3, 3e-3, 1e-2, 3e-4):
        x0 = o.x0.copy()
        x0[5] = kick
        try:
            seed = cr3bp.correct_symmetric(model, x0, o.period / 2, sym="x-axis", fix="vz", family=f"{L} axial")
            fam = cr3bp.continue_family(model, seed, n=n, name=f"{L} axial")
        except RuntimeError as e:
            err = e
            continue
        if np.abs([q.x0[5] for q in fam.orbits[len(fam) // 4:]]).min() > 0.2 * kick:
            return fam
        err = RuntimeError("the continuation fell back on the planar family")
    raise err


def family(model: CR3BP, L: str, kind: str = "Lyapunov", n: int = 60):
    """Orbit family about ``L`` ("L1" or "L2"): "Lyapunov" (planar), "halo
    (north)", "halo (south)", "vertical" (vertical Lyapunov), "axial", or "far
    halo (north / south)": the halo family beyond its last turning point of
    the Jacobi constant, towards the near-rectilinear orbits.

    Only a part that can carry a connection is kept: members with hyperbolic
    manifolds (largest stability index above 1.5) on one stretch where the
    Jacobi constant is monotonic, so that an energy names one orbit. Cached
    per system."""
    key = (round(model.mu, 14), L, kind, n)
    if key in _FAMILY_CACHE:
        return _FAMILY_CACHE[key]
    k = kind.lower()
    far = k.startswith("far")
    if k.startswith("lyap"):
        fam = cr3bp.lyapunov_family(model, L, n=n)
    elif "halo" in k:
        fam = cr3bp.halo_family(model, L, branch="S" if "south" in k else "N", n=140 if far else n)
    elif k.startswith("vert"):
        fam = cr3bp.continue_family(model, cr3bp.vertical_seed(model, L), n=n, name=f"{L} vertical")
    elif k.startswith("axial"):
        fam = _axial_family(model, L, n)
    else:
        raise ValueError(f"unknown family {kind!r}: choose from {FAMILIES}")
    Cs = fam.jacobi
    turns = [i for i in range(2, len(fam)) if (Cs[i] - Cs[i - 1]) * (Cs[i - 1] - Cs[i - 2]) < 0]
    if far:
        if not turns:
            raise ValueError(f"the {L} halo family computed has no turning point of the Jacobi constant")
        lo, hi = turns[-1], len(fam)
    else:
        lo = 0
        if turns and turns[0] < len(fam) // 6:        # a turn right at the branching point: start after it
            lo, turns = turns[0], turns[1:]
        hi = turns[0] if turns else len(fam)
    # longest run of unstable members on that stretch
    ok = [lo <= i < hi and fam[i].stability >= 1.5 for i in range(len(fam))]
    best, start = (0, 0), None
    for i, v in enumerate(ok + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            best, start = max(best, (i - start, start)), None
    if best[0] < 5:
        raise ValueError(f"the {L} {kind} orbits are nearly stable there: no manifolds to connect")
    fam.orbits = fam.orbits[best[1]:best[1] + best[0]]
    fam.name = f"{L} {kind}"
    _FAMILY_CACHE[key] = fam
    return fam


def member(fam, fraction: float):
    """Family member at ``fraction`` (0: smallest, 1: largest kept) of the family."""
    return fam.orbits[int(round(min(max(fraction, 0.0), 1.0) * (len(fam.orbits) - 1)))]


def common_jacobi(fam_a, fam_b, fraction: float) -> float:
    """Jacobi constant at ``fraction`` of the range where both families exist
    (0: the smallest orbits, highest constant)."""
    lo, hi = max(fam_a.jacobi.min(), fam_b.jacobi.min()), min(fam_a.jacobi.max(), fam_b.jacobi.max())
    if lo >= hi:
        raise ValueError(f"the families {fam_a.name} and {fam_b.name} have no Jacobi constant in common")
    return float(hi - min(max(fraction, 0.0), 1.0) * (hi - lo))


def is_planar(po) -> bool:
    x = po.states(60).x
    return bool(np.abs(x[:, [2, 5]]).max() < 1e-10)


def libration_point(po) -> str:
    """"L1" or "L2": the collinear point the planar orbit surrounds."""
    x = float(np.mean(po.states(200).x[:, 0]))
    return "L1" if x < 1.0 - po.model.mu else "L2"


def branch_into(po, stable: bool, realm: str) -> int:
    """Sign of the manifold branch of ``po`` that lies in ``realm``:
    "secondary" (between L1 and L2), "primary" (inside L1) or "outside"
    (beyond L2). The side is read from where short arcs of each branch go."""
    L = libration_point(po)
    if (L, realm) in (("L1", "outside"), ("L2", "primary")):
        raise ValueError(f"an {L} orbit has no manifold branch in the {realm} region")
    want_plus = (realm == "secondary") if L == "L1" else (realm == "outside")
    m = po.model
    xs = po.states(200).x[:, 0]
    pad = 0.25 * np.ptp(xs)
    # which side each branch leaves on: the first of two lines, just beyond the orbit's extent in x
    # on either side, that its arcs reach
    ev = [section(0, float(xs.max() + pad), 0, terminal=1), section(0, float(xs.min() - pad), 0, terminal=1)]
    plus = {}
    for br in (1, -1):
        W = cr3bp.manifold(po, stable=stable, branch=br, n=24, t_max=8.0 * po.period, events=ev, max_events=2)
        first = [W.result.ev_index[i, 0] for i in range(len(W.seeds)) if W.result.nev[i] > 0]
        plus[br] = float(np.mean(np.array(first) == 0)) if first else 0.5
    if abs(plus[1] - plus[-1]) < 0.5:
        raise RuntimeError("could not tell the two manifold branches apart")
    return 1 if (plus[1] > plus[-1]) == want_plus else -1


# --------------------------------------------------------------- same system


def _pieces(a, b):
    """Index pairs (i, i + 1) of consecutive finite rows of the two-column array."""
    ok = np.isfinite(a) & np.isfinite(b)
    return np.nonzero(ok[:-1] & ok[1:])[0]


def _curve_crossings(P, Q):
    """Crossings of two polylines given with NaN gaps: (i, s, j, u) such that
    P[i] + s (P[i+1] - P[i]) = Q[j] + u (Q[j+1] - Q[j]). The curves are closed
    (phase is periodic), so the last point connects to the first."""
    P = np.vstack([P, P[:1]])
    Q = np.vstack([Q, Q[:1]])
    ip, jq = _pieces(P[:, 0], P[:, 1]), _pieces(Q[:, 0], Q[:, 1])
    out = []
    if len(ip) == 0 or len(jq) == 0:
        return out
    q0, dq = Q[jq], Q[jq + 1] - Q[jq]
    # a segment far longer than the typical one joins two separate parts of the cut: skip it
    lp = np.linalg.norm(P[ip + 1] - P[ip], axis=1)
    lq = np.linalg.norm(dq, axis=1)
    okq = lq < 25.0 * np.median(lq)
    for i in ip[lp < 25.0 * np.median(lp)]:
        p, r = P[i], P[i + 1] - P[i]
        rxs = r[0] * dq[:, 1] - r[1] * dq[:, 0]
        qp = q0 - p
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (qp[:, 0] * dq[:, 1] - qp[:, 1] * dq[:, 0]) / rxs
            u = (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / rxs
        for k in np.nonzero(okq & (rxs != 0) & (s >= 0) & (s <= 1) & (u >= 0) & (u <= 1))[0]:
            out.append((int(i), float(s[k]), int(jq[k]), float(u[k])))
    return out


def _nearest_in_velocity(xu, xs, c, keep=6):
    """Pairs of points of two section cuts at the same coordinate ``c`` with
    the smallest velocity difference, as (i, s, j, u) like ``_curve_crossings``
    (s = 0: the point i of the first cut itself). One pair per local minimum
    along the first cut."""
    n, ns = len(xu), len(xs)
    best = np.full(n, np.inf)
    arg = [None] * n
    nxt = np.r_[np.arange(1, ns), 0]
    ok = np.isfinite(xs[:, c]) & np.isfinite(xs[nxt, c])
    d = xs[nxt] - xs
    jump = np.abs(d[:, c])
    ok &= jump < 25.0 * np.nanmedian(jump[ok]) if ok.any() else ok
    for i in range(n):
        if not np.isfinite(xu[i, c]):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (xu[i, c] - xs[:, c]) / d[:, c]
        for j in np.nonzero(ok & (u >= 0) & (u <= 1))[0]:
            gap = np.linalg.norm(xu[i, 3:] - xs[j, 3:] - u[j] * d[j, 3:])
            if gap < best[i]:
                best[i], arg[i] = gap, (i, 0.0, int(j), float(u[j]))
    mins = [i for i in range(n) if np.isfinite(best[i]) and best[i] <= best[i - 1] and best[i] <= best[(i + 1) % n]]
    return [arg[i] for i in sorted(mins, key=lambda i: best[i])[:keep]]


def _far_side_crossings(res, k, x_max):
    """(t, x) of the k-th crossing of the section with x < x_max for every arc
    (NaN where there is none): the crossings near the orbit itself, which
    also lie on y = 0, are left out."""
    n = res.xf.shape[0]
    t, x = np.full(n, np.nan), np.full((n, 6), np.nan)
    for i in range(n):
        idx = [j for j in range(res.nev[i]) if res.ev_index[i, j] == 0 and res.ev_x[i, j, 0] < x_max]
        if len(idx) >= k:
            t[i], x[i] = res.ev_t[i, idx[k - 1]], res.ev_x[i, idx[k - 1]]
    return t, x


def connect(po_a, po_b=None, *, realm: str = "secondary", max_crossings: int = 2, n: int = 240,
            t_max: float | None = None, eps_km: float | None = None, tol: float = 1e-10,
            max_per_pair: int = 8) -> dict:
    """Connections from ``po_a`` to ``po_b`` in one CR3BP; ``po_b=None`` (or
    the same orbit) asks for homoclinic ones. Planar orbits of one Jacobi
    constant give natural (zero-manoeuvre) connections; spatial orbits, and
    planar orbits of different Jacobi constants, give connections continuous
    in position with a manoeuvre ``dv`` at the section, smallest first.

    ``realm`` is where the trajectory travels: "secondary", "primary" or
    "outside". Every pair (k_u, k_s) of section crossings up to
    ``max_crossings`` is tried, with at most ``max_per_pair`` curve crossings
    refined for each. Returns dict(kind, connections, Wu, Ws,
    section, cuts, realm, message): ``connections`` are ``cr3bp.Connection``
    objects sorted by transfer time, each with k_u and k_s; ``cuts`` maps
    (k_u or k_s, "u" or "s") to the section points of that crossing."""
    homo = po_b is None or po_b is po_a
    po_b = po_a if homo else po_b
    m = po_a.model
    spatial = not (is_planar(po_a) and is_planar(po_b))
    # planar orbits of different energy: the cuts cannot meet in velocity; match the position (one
    # coordinate on the section) and keep the pairs with the smallest velocity difference
    unequal = not homo and not spatial and abs(po_a.jacobi - po_b.jacobi) > 1e-7
    if realm == "secondary":
        idx, val, comp, name = 0, 1.0 - m.mu, ((1, 2) if spatial else (1, 4)), "x = 1 − μ"
    else:
        idx, val, comp, name = 1, 0.0, ((0, 2) if spatial else (0, 3)), "y = 0"
    if t_max is None:
        t_max = {"secondary": 12.0, "primary": 25.0, "outside": 45.0}[realm]
    eps = eps_km if eps_km is not None else min(50.0, 1e-5 * m.lstar)
    ev = [section(idx, val)]
    bu, bs = branch_into(po_a, False, realm), branch_into(po_b, True, realm)
    far = realm != "secondary"          # y = 0 is also crossed near the orbit: keep the far side only
    nev = 80 if far else max_crossings + 1
    Wu = cr3bp.manifold(po_a, stable=False, branch=bu, n=n, eps_km=eps, t_max=t_max, events=ev, max_events=nev)
    Ws = cr3bp.manifold(po_b, stable=True, branch=bs, n=n, eps_km=eps, t_max=t_max, events=ev, max_events=nev)
    Ta, Tb = po_a.period, po_b.period
    cuts, found = {}, []
    for k in range(1, max_crossings + 1):
        if far:
            cuts[(k, "u")] = _far_side_crossings(Wu.result, k, -m.mu)
            cuts[(k, "s")] = _far_side_crossings(Ws.result, k, -m.mu)
        else:
            cuts[(k, "u")] = Wu.result.crossings(0, k)
            cuts[(k, "s")] = Ws.result.crossings(0, k)
    from scipy.optimize import least_squares
    for ku, ks in product(range(1, max_crossings + 1), repeat=2):
        (tu, xu), (ts, xs) = cuts[(ku, "u")], cuts[(ks, "s")]
        nu, ns = len(tu), len(ts)
        cand = _nearest_in_velocity(xu, xs, comp[0]) if unequal else _curve_crossings(xu[:, comp], xs[:, comp])
        if spatial:
            # the cuts cross in position only: take the crossings with the smallest velocity gap first
            gap_v = [np.linalg.norm(xu[i, 3:] + s * (xu[(i + 1) % nu, 3:] - xu[i, 3:])
                                    - xs[j, 3:] - u * (xs[(j + 1) % ns, 3:] - xs[j, 3:])) for i, s, j, u in cand]
            cand = [cand[q] for q in np.argsort(gap_v)]
        for i, s, j, u in cand[:max_per_pair]:
            i1, j1 = (i + 1) % nu, (j + 1) % ns
            dpa = Wu.phases[1] - Wu.phases[0]
            X0 = np.array([Wu.phases[i] + s * dpa, tu[i] + s * (tu[i1] - tu[i]),
                           Ws.phases[j] + u * dpa * Tb / Ta, ts[j] + u * (ts[j1] - ts[j])])

            def ends(X):
                sa = cr3bp._seed(po_a, X[0] % Ta, False, Wu.eps, bu)
                sb = cr3bp._seed(po_b, X[2] % Tb, True, Ws.eps, bs)
                return propagate(m, sa, 0.0, X[1]).xf, propagate(m, sb, 0.0, X[3]).xf

            def res(X):
                A, B = ends(X)
                return np.array([A[idx] - val, B[idx] - val, A[comp[0]] - B[comp[0]], A[comp[1]] - B[comp[1]]])

            def res_dv(X):
                # position conditions weighted far above the velocity difference that is minimised
                A, B = ends(X)
                return np.r_[1e3 * np.array([A[idx] - val, B[idx] - val, A[comp[0]] - B[comp[0]]]), A[3:] - B[3:]]

            try:
                if unequal:
                    sol = least_squares(res_dv, X0, method="trf", x_scale=0.05, xtol=1e-13, ftol=1e-13, gtol=1e-13,
                                        max_nfev=60, diff_step=1e-7)
                    # then exact position continuity with the phase on A held
                    tau0 = sol.x[0]
                    fix = least_squares(lambda Z: res_dv(np.r_[tau0, Z])[:3] / 1e3, sol.x[1:], method="lm",
                                        xtol=1e-14, ftol=1e-14, diff_step=1e-7, max_nfev=40)
                    sol.x, sol.fun = np.r_[tau0, fix.x], fix.fun
                else:
                    sol = least_squares(res, X0, method="trf", x_scale=np.array([0.05, 0.05, 0.05, 0.05]),
                                        xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=30, diff_step=1e-7)
            except Exception:      # noqa: BLE001 (a seed that cannot be propagated)
                continue
            A, B = ends(sol.x)
            gap = float(np.linalg.norm(A - B))
            if np.linalg.norm(sol.fun) > max(tol, 1e-9) or (gap > 1e-6 and not (spatial or unequal)):
                continue              # same position but opposite velocity sign, or not converged
            if homo and abs(sol.x[1]) + abs(sol.x[3]) < 0.2 * Ta:
                continue              # the orbit itself
            c = cr3bp.Connection(po_a, po_b, float(sol.x[0] % Ta), float(sol.x[2] % Tb), float(sol.x[1]),
                                 float(sol.x[3]), A, B, float(np.linalg.norm(A[3:] - B[3:]) * m.vstar), Wu.eps,
                                 float(np.linalg.norm(sol.fun)))
            c.sign_a, c.sign_b, c.converged, c.k_u, c.k_s = bu, bs, True, ku, ks
            c.tof = float(abs(sol.x[1]) + abs(sol.x[3]))
            # the same trajectory can be found twice: from neighbouring segments, or (homoclinic) cut
            # at another of its section crossings
            same = [d for d in found if abs(c.tof - d.tof) < 1e-5 and
                    (homo or abs(c.tau_a - d.tau_a) < 1e-5) and c.k_u + c.k_s == d.k_u + d.k_s]
            if spatial or unequal:
                same = [d for d in found if abs(c.tof - d.tof) < 1e-4 and abs(c.dv - d.dv) < 1e-6]
            c.natural = c.dv < NATURAL_DV
            c.section_index, c.section_value = idx, val
            if not same:
                found.append(c)
    found.sort(key=(lambda c: c.dv) if (spatial or unequal) else (lambda c: c.tof))
    x_side = None if not far else -m.mu
    msg = ""
    if not found:
        ncut = sum(int(np.isfinite(t).sum()) for (t, _) in cuts.values())
        msg = ("the manifolds do not reach the section in the time allowed" if ncut == 0 else
               "the two cuts do not cross on the section at this energy and number of crossings")
    return dict(kind="homoclinic" if homo else "heteroclinic", connections=found, Wu=Wu, Ws=Ws, spatial=spatial, unequal=unequal,
                branches=(bu, bs), section=dict(index=idx, value=val, comp=comp, name=name, x_max=x_side), cuts=cuts, realm=realm, message=msg)


def scan_energy(fam_a, fam_b=None, *, realm: str = "secondary", steps: int = 10, refine: bool = True,
                exact: bool = True, progress=None, **kw) -> dict:
    """Smallest connection manoeuvre against the Jacobi constant.

    In the spatial problem the two manifolds are surfaces in a five-dimensional
    energy level, so a connection needs a manoeuvre in general (see the module
    text for the exception). This runs ``connect`` at ``steps`` energies
    across the range both families share (``fam_b=None``: homoclinic on
    ``fam_a``), then, with ``refine``, narrows the lowest one with a bounded
    scalar minimisation. Returns dict(jacobi, dv [km/s, NaN where nothing was
    found], best [the ``connect`` result at the lowest manoeuvre], orbits
    [(A, B) there], natural [bool]). With ``exact``, ``natural`` is then tried
    from the lowest connections of the three best energies; a manoeuvre-free
    connection found that way is put first in ``best``."""
    from scipy.optimize import minimize_scalar
    fb = fam_a if fam_b is None else fam_b
    hi, lo = common_jacobi(fam_a, fb, 0.0), common_jacobi(fam_a, fb, 1.0)
    span = hi - lo
    cache = {}

    def run(C):
        if C not in cache:
            try:
                a = fam_a.at_jacobi(C)
                b = None if fam_b is None else fam_b.at_jacobi(C)
                r = connect(a, b, realm=realm, **kw)
            except (RuntimeError, ValueError):
                a = b = None
                r = dict(connections=[])
            cache[C] = (r, a, b)
        r = cache[C][0]
        return r["connections"][0].dv if r["connections"] else np.nan

    Cs = [float(c) for c in np.linspace(hi - 0.03 * span, lo + 0.03 * span, steps)]
    dv = []
    for q, C in enumerate(Cs):
        dv.append(run(C))
        if progress is not None:
            progress(f"energy {q + 1}/{steps}: C = {C:.5f}, " +
                     (f"{dv[-1] * 1e3:.1f} m/s" if np.isfinite(dv[-1]) else "no connection"))
    if not np.isfinite(dv).any():
        return dict(jacobi=np.array(Cs), dv=np.array(dv), best=None, orbits=None, natural=False)
    i = int(np.nanargmin(dv))
    if refine and steps >= 3:
        a_, b_ = Cs[min(i + 1, steps - 1)], Cs[max(i - 1, 0)]
        minimize_scalar(lambda C: (lambda v: v if np.isfinite(v) else 1e3)(run(float(C))), bounds=(a_, b_),
                        method="bounded", options=dict(xatol=1e-4 * span, maxiter=12))
    Cs = sorted(cache, reverse=True)
    dv = np.array([run(C) for C in Cs])
    C_best = Cs[int(np.nanargmin(dv))]
    r, a, b = cache[C_best]
    out = dict(jacobi=np.array(Cs), dv=dv, best=r, orbits=(a, b if b is not None else a), natural=False)
    if r["connections"][0].dv < NATURAL_DV:
        out["natural"] = True
        return out
    if exact and (r["spatial"] or fam_b is None):
        if progress is not None:
            progress("looking for a manoeuvre-free connection near the lowest ones")
        for i in np.argsort(np.where(np.isfinite(dv), dv, np.inf))[:3]:
            starts = cache[Cs[i]][0]["connections"][:1]
            q = natural(fam_a, fam_b, starts[0]) if starts else None
            if q is None:
                continue
            r2 = connect(q.orbit_a, None if fam_b is None else q.orbit_b, realm=realm, **kw)
            r2["connections"] = [q] + [c for c in r2["connections"] if c.dv >= NATURAL_DV]
            k = int(np.searchsorted(-out["jacobi"], -q.jacobi))
            out.update(jacobi=np.insert(out["jacobi"], k, q.jacobi), dv=np.insert(out["dv"], k, q.dv), best=r2,
                       orbits=(q.orbit_a, q.orbit_b), natural=True)
            break
    return out


def natural(fam_a, fam_b, start, *, tol: float = 1e-9, max_nfev: int = 60):
    """Manoeuvre-free connection near ``start`` (a connection from
    ``connect`` between members of ``fam_a`` and ``fam_b`` at one energy, with
    a manoeuvre), found by also varying the Jacobi constant.

    Unknowns: phase and time on the unstable arc, phase and time on the
    stable arc, and the Jacobi constant C of both orbits (re-corrected at C
    at every step). Conditions: both arcs end on the section of ``start`` and
    agree there in the other five coordinates; one of these seven is implied
    by the common energy. ``fam_b=None``: homoclinic. Returns the natural
    ``cr3bp.Connection`` (with jacobi, k_u, k_s, tof, natural=True), or None
    when the iteration does not reach a full-state match within the families'
    common range."""
    from scipy.optimize import least_squares
    homo = fam_b is None
    fb = fam_a if homo else fam_b
    lo, hi = common_jacobi(fam_a, fb, 1.0), common_jacobi(fam_a, fb, 0.0)
    m = start.orbit_a.model
    idx, val = start.section_index, start.section_value
    other = [i for i in range(6) if i != idx]
    eps = start.eps
    ref = {}

    def seed(po, tau, stable, which):
        # the eigenvector's sign is arbitrary for each orbit: keep the side of the starting connection
        sp, sm = cr3bp._seed(po, tau, stable, eps, 1), cr3bp._seed(po, tau, stable, eps, -1)
        d = sp - sm
        if which not in ref:
            ref[which] = d * (start.sign_a if which == "a" else start.sign_b)
        return sp if float(d @ ref[which]) > 0 else sm

    def ends(X):
        C = float(np.clip(X[4], lo, hi))
        a = fam_a.at_jacobi(C)
        b = a if homo else fam_b.at_jacobi(C)
        A = propagate(m, seed(a, X[0] % a.period, False, "a"), 0.0, X[1]).xf
        B = propagate(m, seed(b, X[2] % b.period, True, "b"), 0.0, X[3]).xf
        return A, B, a, b

    def res(X):
        try:
            A, B, _, _ = ends(X)
        except (RuntimeError, ValueError):
            return np.full(7, 1.0)
        return np.r_[A[idx] - val, B[idx] - val, (A - B)[other]]

    X0 = np.array([start.tau_a, start.t_a, start.tau_b, start.t_b, start.orbit_a.jacobi])
    res(X0)                                               # fixes the reference sides at the start
    try:
        sol = least_squares(res, X0, method="trf", x_scale=np.array([0.05, 0.05, 0.05, 0.05, 0.01]),
                            xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=max_nfev, diff_step=1e-7)
    except Exception:      # noqa: BLE001
        return None
    if np.linalg.norm(sol.fun) > tol or not (lo < sol.x[4] < hi):
        return None
    A, B, a, b = ends(sol.x)
    sa = seed(a, sol.x[0] % a.period, False, "a")
    sign_a = 1 if np.allclose(sa, cr3bp._seed(a, sol.x[0] % a.period, False, eps, 1)) else -1
    sb = seed(b, sol.x[2] % b.period, True, "b")
    sign_b = 1 if np.allclose(sb, cr3bp._seed(b, sol.x[2] % b.period, True, eps, 1)) else -1
    c = cr3bp.Connection(a, b, float(sol.x[0] % a.period), float(sol.x[2] % b.period), float(sol.x[1]),
                         float(sol.x[3]), A, B, float(np.linalg.norm(A[3:] - B[3:]) * m.vstar), eps,
                         float(np.linalg.norm(sol.fun)))
    c.sign_a, c.sign_b, c.converged, c.k_u, c.k_s = sign_a, sign_b, True, start.k_u, start.k_s
    c.tof, c.natural, c.jacobi = float(abs(sol.x[1]) + abs(sol.x[3])), True, float(a.jacobi)
    c.section_index, c.section_value = idx, val
    return c


def tube_arcs(W, n_traj: int = 40, samples: int = 200, crossing: int = 1, cut=None):
    """Trajectories of a manifold for drawing: ``n_traj`` arcs from the orbit
    to their ``crossing``-th section point (to the end of the propagation
    where there is none). ``cut``: the (t, x) of that crossing from
    ``connect``'s ``cuts``, where the section keeps only some crossings.
    List of (samples, 6) arrays."""
    m = W.orbit.model
    tk = cut[0] if cut is not None else W.result.crossings(0, crossing)[0]
    out = []
    for i in np.unique(np.linspace(0, len(W.seeds) - 1, min(n_traj, len(W.seeds))).astype(int)):
        tf = tk[i] if np.isfinite(tk[i]) else W.result.tf[i]
        if not np.isfinite(tf) or tf == 0.0:
            continue
        out.append(propagate(m, W.seeds[i], 0.0, tf, t_eval=np.linspace(0.0, tf, samples)).x)
    return out


# --------------------------------------------------------------- two systems


def shared_body(m1: CR3BP, m2: CR3BP):
    """(name, index in m1, index in m2) of the body the two systems share, or
    None. Index 0 is the larger primary, 1 the smaller."""
    for i, a in enumerate(m1.primaries):
        for j, b in enumerate(m2.primaries):
            if a == b:
                return a, i, j
    return None


def _tube_about_body(po, stable, branch, body_index, n, samples, T, eps_km):
    """March a tube and return its states about one of the primaries:
    rotating-frame position [km], distance, inertial radial and transverse
    speed [km/s] (arrays (n, samples)), and the sample times [s]."""
    m = po.model
    eps = eps_km if eps_km is not None else min(50.0, 1e-5 * m.lstar)
    W = cr3bp.manifold(po, stable=stable, branch=branch, n=n, eps_km=eps, t_max=1e-9)
    ts = np.linspace(0.0, -T if stable else T, samples)
    X = np.empty((n, samples, 6))
    X[:, 0] = W.seeds
    alive = np.ones(n, bool)
    for k in range(1, samples):
        res = propagate_batch(m, X[:, k - 1], ts[k - 1], ts[k])
        alive &= (res.status == 0) & np.all(np.isfinite(res.xf), axis=1)
        X[:, k] = np.where(alive[:, None], res.xf, np.nan)
    out = _about(m, body_index, X)
    out.update(t=ts * m.tstar, rate=1.0 / m.tstar, seeds=W.seeds, phases=W.phases, branch=branch, states=X,
               ts=ts, model=m, body_index=body_index)
    return out


def _about(m, body_index, X):
    """Rotating-frame state(s) -> position about a primary [km], distance from
    its axis normal to the plane of the bodies (r), height above that plane
    (z), and inertial radial, transverse and vertical speed relative to it
    [km/s]."""
    X = np.asarray(X, float)
    xb = -m.mu if body_index == 0 else 1.0 - m.mu
    rx, ry = X[..., 0] - xb, X[..., 1]
    vx, vy = X[..., 3] - ry, X[..., 4] + rx                  # inertial velocity relative to the body
    r = np.hypot(rx, ry)
    with np.errstate(invalid="ignore", divide="ignore"):
        vr = (rx * vx + ry * vy) / r
        vt = (rx * vy - ry * vx) / r
    return dict(x=rx * m.lstar, y=ry * m.lstar, r=r * m.lstar, vr=vr * m.vstar, vt=vt * m.vstar,
                z=X[..., 2] * m.lstar, vz=X[..., 5] * m.vstar)


def _spatial(T) -> bool:
    return bool(np.nanmax(np.abs(T["z"])) > 1e-6)


def _best_pairs(A, B, r_min, bin_width=0.004, keep=8):
    """Cheapest pair of points, one from each tube, at the same distance from
    the shared body: bins in log distance (two staggered grids), all pairs in
    a bin compared. Returns the best pair of each bin, cheapest first, as
    [(dv, (i, j), (k, l)), ...] (at most ``keep``)."""
    best = []
    with np.errstate(invalid="ignore", divide="ignore"):
        la, lb = np.log(A["r"]).ravel(), np.log(B["r"]).ravel()
        oka = np.isfinite(la) & (A["r"].ravel() > r_min)
        okb = np.isfinite(lb) & (B["r"].ravel() > r_min)
    ia, ib = np.nonzero(oka)[0], np.nonzero(okb)[0]
    if len(ia) == 0 or len(ib) == 0:
        return []
    va = np.c_[A["vr"].ravel()[ia], A["vt"].ravel()[ia], A["vz"].ravel()[ia]]
    vb = np.c_[B["vr"].ravel()[ib], B["vt"].ravel()[ib], B["vz"].ravel()[ib]]
    spatial = _spatial(A) or _spatial(B)
    if spatial:                       # the height must match too: bins in (log distance, height / distance)
        bin_width, keep = 5.0 * bin_width, 5 * keep
        ha = np.floor(A["z"].ravel()[ia] / A["r"].ravel()[ia] / bin_width).astype(np.int64)
        hb = np.floor(B["z"].ravel()[ib] / B["r"].ravel()[ib] / bin_width).astype(np.int64)
    for shift in (0.0, 0.5):
        ka = np.floor(la[ia] / bin_width + shift).astype(np.int64)
        kb = np.floor(lb[ib] / bin_width + shift).astype(np.int64)
        if spatial:
            ka, kb = ka * 100003 + ha, kb * 100003 + hb
        order = np.argsort(kb)
        kb_s = kb[order]
        for key in np.intersect1d(ka, kb):
            pa = np.nonzero(ka == key)[0]
            pb = order[np.searchsorted(kb_s, key):np.searchsorted(kb_s, key, side="right")]
            d = np.linalg.norm(va[pa][:, None, :] - vb[pb][None, :, :], axis=2)
            q = np.unravel_index(int(np.argmin(d)), d.shape)
            best.append((float(d[q]), int(ia[pa[q[0]]]), int(ib[pb[q[1]]])))
    na, nb = A["r"].shape[1], B["r"].shape[1]
    best.sort(key=lambda c: c[0])
    return [(d, divmod(a, na), divmod(b, nb)) for d, a, b in best[:keep]]


def _point(T, i, j):
    return dict(x=float(T["x"][i, j]), y=float(T["y"][i, j]), r=float(T["r"][i, j]), vr=float(T["vr"][i, j]),
                vt=float(T["vt"][i, j]), z=float(T["z"][i, j]), vz=float(T["vz"][i, j]), t=float(T["t"][j]), keep=j)


def _at_distance(T, i, j, r_target, window=25):
    """Point of trajectory ``i`` of tube ``T`` at distance ``r_target`` from
    the body, nearest sample ``j``, found by propagating between the two
    samples that bracket it; None when the distance is not crossed within
    ``window`` samples. ``keep`` is the last sample on the orbit's side."""
    from scipy.optimize import brentq
    r = T["r"][i]
    lo, hi = max(0, j - window), min(len(r) - 1, j + window)
    d = r[lo:hi + 1] - r_target
    idx = np.nonzero(np.isfinite(d[:-1]) & np.isfinite(d[1:]) & (d[:-1] * d[1:] <= 0.0) & (d[:-1] != d[1:]))[0]
    if len(idx) == 0:
        return None
    q = lo + int(idx[np.argmin(np.abs(lo + idx - j))])
    m, x0, t0, t1 = T["model"], T["states"][i, q], T["ts"][q], T["ts"][q + 1]

    def state(t):
        return x0 if t == t0 else propagate(m, x0, t0, t).xf

    def f(t):
        return float(_about(m, T["body_index"], state(t))["r"]) - r_target

    try:
        t = brentq(f, t0, t1, xtol=1e-12 * max(1.0, abs(t1)))
    except ValueError:
        return None
    out = {k: float(v) for k, v in _about(m, T["body_index"], state(t)).items()}
    out.update(t=float(t * m.tstar), keep=q)
    return out


def _refine_pair(A, i, j, B, k, l, r_min, sub=16):
    """Cheapest patch between trajectory ``i`` of tube A near sample ``j`` and
    trajectory ``k`` of tube B near sample ``l``: points of A between samples
    j - 1 and j + 1 are tried, each matched with the point of B at the same
    distance from the body's axis. Out of the plane the two points must also
    be at the same height: the time on A where the heights agree is solved
    for. Returns (dv, point on A, point on B) or None."""
    from scipy.optimize import brentq
    m = A["model"]
    spatial = _spatial(A) or _spatial(B)
    best = None
    j0, j1 = max(0, j - 1), min(A["r"].shape[1] - 1, j + 1)

    def pair(q, t):
        x0, t0 = A["states"][i, q], A["ts"][q]
        x = x0 if t == t0 else propagate(m, x0, t0, t).xf
        pa = {key: float(v) for key, v in _about(m, A["body_index"], x).items()}
        if pa["r"] < r_min:
            return None
        pa.update(t=float(t * m.tstar), keep=q)
        pb = _at_distance(B, k, l, pa["r"])
        return None if pb is None else (pa, pb)

    def cost(pa, pb):
        return float(np.linalg.norm([pa["vr"] - pb["vr"], pa["vt"] - pb["vt"], pa["vz"] - pb["vz"]]))

    for q in range(j0, j1):
        x0, t0, t1 = A["states"][i, q], A["ts"][q], A["ts"][q + 1]
        if not (np.all(np.isfinite(x0)) and np.isfinite(A["r"][i, q + 1])):
            continue
        ts = np.linspace(t0, t1, sub, endpoint=False)
        got = [pair(q, t) for t in ts]
        if not spatial:
            for pq in got:
                if pq is not None and (best is None or cost(*pq) < best[0]):
                    best = (cost(*pq), *pq)
            continue
        gap = [np.nan if pq is None else pq[1]["z"] - pq[0]["z"] for pq in got]
        for a in range(sub - 1):
            if np.isfinite(gap[a]) and np.isfinite(gap[a + 1]) and gap[a] * gap[a + 1] <= 0.0 and gap[a] != gap[a + 1]:
                def g(t, q=q):
                    pq = pair(q, t)
                    return np.nan if pq is None else pq[1]["z"] - pq[0]["z"]
                try:
                    t = brentq(g, ts[a], ts[a + 1], xtol=1e-12)
                except (ValueError, RuntimeError):
                    continue
                pq = pair(q, t)
                if pq is not None and abs(pq[1]["z"] - pq[0]["z"]) < 1.0 and (best is None or cost(*pq) < best[0]):
                    best = (cost(*pq), *pq)
    return best


def connect_systems(po_a, po_b, *, n: int = 48, samples: int = 700, revolutions: float = 1.6,
                    eps_km: float | None = None) -> dict:
    """Cheapest patch between the unstable tube of ``po_a`` and the stable
    tube of ``po_b`` when the two orbits belong to different CR3BP systems
    that share a body (see the module text for the model).

    Each tube is followed for ``revolutions`` periods of its own system; all
    four combinations of branches are tried. Returns dict(found, dv [km/s],
    body, r_patch [km], phase [rad] (angle of system B's line of primaries
    ahead of system A's at the patch), tof_a, tof_b [s], branches, tube_a,
    tube_b, i_a, j_a, i_b, j_b, message). ``tube_*`` hold x, y [km] about the
    shared body in each system's rotating frame, r, vr, vt and t."""
    ma, mb = po_a.model, po_b.model
    sb = shared_body(ma, mb)
    if sb is None:
        return dict(found=False, message="the two systems share no body: "
                    f"{' and '.join(ma.primaries)} against {' and '.join(mb.primaries)}")
    name, ia, ib = sb
    r_min = 1.02 * K.RADIUS.get(name, 0.0)
    T_a, T_b = 2.0 * np.pi * revolutions, 2.0 * np.pi * revolutions
    best = None
    for bu, bs in product((1, -1), repeat=2):
        A = _tube_about_body(po_a, False, bu, ia, n, samples, T_a, eps_km)
        B = _tube_about_body(po_b, True, bs, ib, n, samples, T_b, eps_km)
        for _, (i, j), (k, l) in _best_pairs(A, B, r_min):
            hit = _refine_pair(A, i, j, B, k, l, r_min)
            if hit is not None and (best is None or hit[0] < best[0]):
                best = (hit[0], A, B, (i, j), (k, l), bu, bs, hit[1], hit[2])
    if best is None:
        return dict(found=False, body=name, message="the two tubes do not reach a common point about "
                    f"{name.title()} within {revolutions:g} revolutions")
    dv, A, B, (i, j), (k, l) = best[:5]
    pa, pb = best[7], best[8]
    rA = pa["r"]
    th_a = np.arctan2(pa["y"], pa["x"])
    th_b = np.arctan2(pb["y"], pb["x"])
    return dict(found=True, dv=dv, body=name, r_patch=float(rA), r_gap=float(abs(rA - np.hypot(pb["x"], pb["y"]))),
                phase=float((th_a - th_b + np.pi) % (2.0 * np.pi) - np.pi), tof_a=float(abs(pa["t"])),
                tof_b=float(abs(pb["t"])), branches=(best[5], best[6]), tube_a=A, tube_b=B,
                i_a=i, j_a=j, i_b=k, j_b=l, patch_a=pa, patch_b=pb, index_a=ia, index_b=ib,
                dv_radial=float(pb["vr"] - pa["vr"]), dv_transverse=float(pb["vt"] - pa["vt"]),
                dv_vertical=float(pb["vz"] - pa["vz"]), z_patch=float(pa["z"]), z_gap=float(abs(pa["z"] - pb["z"])),
                spatial=bool(_spatial(A) or _spatial(B)), message="")


def inertial_view(res: dict) -> dict:
    """The result of ``connect_systems`` in one inertial frame centred on the
    shared body, time zero at the patch, x axis along system A's line of
    primaries at that time. Returns tube_a, tube_b ((n, samples, 3) [km]),
    arc_a, arc_b (the transfer: A to the patch, the patch to B) and patch."""
    A, B = res["tube_a"], res["tube_b"]

    def rotate(T, t0, extra):
        ang = T["rate"] * (T["t"] - t0)[None, :] + extra
        c, s = np.cos(ang), np.sin(ang)
        return np.stack([c * T["x"] - s * T["y"], s * T["x"] + c * T["y"], T["z"]], axis=2)

    pa, pb = res["patch_a"], res["patch_b"]
    Ra = rotate(A, pa["t"], 0.0)
    Rb = rotate(B, pb["t"], res["phase"])
    c, s = np.cos(res["phase"]), np.sin(res["phase"])
    end_a = np.array([pa["x"], pa["y"], pa["z"]])
    start_b = np.array([c * pb["x"] - s * pb["y"], s * pb["x"] + c * pb["y"], pb["z"]])
    arc_a = np.vstack([Ra[res["i_a"], :pa["keep"] + 1], end_a])
    arc_b = np.vstack([start_b, Rb[res["i_b"], :pb["keep"] + 1][::-1]])

    def orbit(T, t0, extra):                              # the Lyapunov orbit when its trajectory leaves or arrives
        ang = T["rate"] * (T["t"][0] - t0) + extra
        c, s = np.cos(ang), np.sin(ang)
        return np.c_[c * T["x"][:, 0] - s * T["y"][:, 0], s * T["x"][:, 0] + c * T["y"][:, 0], T["z"][:, 0]]

    return dict(tube_a=Ra, tube_b=Rb, arc_a=arc_a, arc_b=arc_b,
                patch=end_a, orbit_a=orbit(A, pa["t"], 0.0),
                orbit_b=orbit(B, pb["t"], res["phase"]))


# ------------------------------------------------------------ one-call searches


def split_name(name: str):
    """"L1 halo (north)" -> ("L1", "halo (north)")."""
    return name[:2], name[3:]


def search(system: str = "earth-moon", orbit_a: str = "L1 Lyapunov", orbit_b: str | None = "L2 Lyapunov",
           size: float = 0.15, size_b: float | None = None, realm: str = "secondary", scan: bool = False,
           n: int = 160, max_crossings: int = 2, progress=None) -> dict:
    """Connections in one system from named orbits (the page's computation).

    ``orbit_a`` / ``orbit_b``: "L1 Lyapunov", "L2 halo (north)", ... (a point
    and a name from ``FAMILIES``); ``orbit_b=None``: homoclinic. ``size`` is
    the place in the family (0: smallest, 1: largest). ``size_b=None``: orbit
    B at the Jacobi constant of orbit A, with ``size`` then the place in the
    range of constants both families share; a number gives B its own size
    (different energies). ``scan``: search that range for the lowest manoeuvre
    (and a manoeuvre-free connection) instead. Returns dict(res [``connect``
    result], po_a, po_b, scan [``scan_energy`` result or None], names)."""
    m = CR3BP.system(system)
    homo = orbit_b is None or orbit_b == orbit_a
    fam_a = family(m, *split_name(orbit_a))
    fam_b = None if homo else family(m, *split_name(orbit_b))
    kw = dict(realm=realm, max_crossings=max_crossings, n=n)
    sc = None
    if scan:
        sc = scan_energy(fam_a, fam_b, progress=progress, **kw)
        if sc["best"] is None:
            raise RuntimeError("no connection was found at any energy of the scan")
        res, (po_a, po_b) = sc["best"], sc["orbits"]
    else:
        if homo:
            po_a = po_b = member(fam_a, size)
        elif size_b is None:
            C = common_jacobi(fam_a, fam_b, size)
            po_a, po_b = fam_a.at_jacobi(C), fam_b.at_jacobi(C)
        else:
            po_a, po_b = member(fam_a, size), member(fam_b, size_b)
        if progress is not None:
            progress("computing the two manifolds and their section cuts")
        res = connect(po_a, None if homo else po_b, **kw)
    return dict(res=res, po_a=po_a, po_b=po_b, scan=sc, names=(orbit_a, orbit_a if homo else orbit_b), system=system)


def search_systems(system_a: str, system_b: str, orbit_a: str = "L2 Lyapunov", orbit_b: str = "L2 Lyapunov",
                   size: float = 0.15, size_b: float | None = None, n: int = 48, revolutions: float = 1.6,
                   progress=None) -> dict:
    """Patched connection between named orbits of two systems that share a
    body. Returns dict(res [``connect_systems`` result], po_a, po_b, names)."""
    ma, mb = CR3BP.system(system_a), CR3BP.system(system_b)
    po_a = member(family(ma, *split_name(orbit_a)), size)
    po_b = member(family(mb, *split_name(orbit_b)), size if size_b is None else size_b)
    if progress is not None:
        progress("marching the two tubes about the shared body")
    res = connect_systems(po_a, po_b, n=n, revolutions=revolutions)
    return dict(res=res, po_a=po_a, po_b=po_b, names=(orbit_a, orbit_b), systems=(system_a, system_b))
