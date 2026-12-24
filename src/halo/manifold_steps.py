"""The invariant manifold of a periodic orbit, one step at a time, with every number on the way.

    from halo import manifold_links as ML, manifold_steps as MS
    from halo.models import CR3BP
    orbit = ML.member(ML.family(CR3BP.system("earth-moon"), "L1", "Lyapunov"), 0.2)
    b = MS.build(orbit, stable=False)
    print(b["eigenvalues"], b["days_to_leave"])

The page Building a manifold of the app shows the result; `cr3bp.manifold` gives the same surface in one call.
"""
from __future__ import annotations

import numpy as np

from .cr3bp import manifold, manifold_directions
from .manifold_links import _far_side_crossings, branch_into, is_planar
from .propagate import propagate, propagate_batch, section

DAY = 86400.0
T_MAX = {"secondary": 12.0, "primary": 25.0, "outside": 45.0}       # longest time followed [TU]
OFFSETS_KM = (1.0, 10.0, 100.0, 1000.0, 10_000.0)


def _gradient(m, x):
    """Gradient of the Jacobi constant C = 2 Omega - v² with respect to the state."""
    mu = m.mu
    d1, d2 = x[:3] + [mu, 0, 0], x[:3] - [1 - mu, 0, 0]
    a, b = (1 - mu) / np.linalg.norm(d1) ** 3, mu / np.linalg.norm(d2) ** 3
    g = -a * d1 - b * d2 + [x[0], x[1], 0.0]
    return np.r_[2.0 * g, -2.0 * x[3:]]


def _distance(P, X):
    """Distance of each point of P from the polyline X."""
    a, d = X[:-1], np.diff(X, axis=0)
    w = P[:, None] - a[None]
    u = np.clip(np.einsum("pij,ij->pi", w, d) / np.einsum("ij,ij->i", d, d), 0.0, 1.0)
    return np.linalg.norm(w - u[..., None] * d[None], axis=2).min(axis=1)


def build(po, *, stable=False, realm="secondary", eps_km=None, n=72, phase=0.25, samples=240):
    """Everything between the orbit and the points of its manifold on a section.

    `realm`: "secondary" (towards the smaller body), "primary" (inside L1) or "outside" (beyond L2). `phase` is the fraction
    of the period of the point whose numbers are written out."""
    m = po.model
    T, L, day = po.period, m.lstar, m.tstar / DAY
    sign = branch_into(po, stable, realm)
    eps_km = float(eps_km) if eps_km else min(100.0, 2e-5 * L)
    eps = eps_km / L
    # 2-3: the monodromy matrix and its eigenvectors
    M = po.monodromy
    lam, V = np.linalg.eig(M)
    order = np.argsort(-np.abs(lam))
    lam, V = lam[order], V[:, order]
    lu, vu, vs = manifold_directions(po)
    v = vs if stable else vu
    v = v / np.linalg.norm(v[:3])
    value = 1.0 / lu if stable else lu
    # growth of a deviation of 1 km, in linear theory, over three periods
    t = np.linspace(0.0, 1.0, 121)
    b = propagate_batch(m, np.tile(po.x0, (121, 1)), 0.0, np.maximum(t, 1e-9) * T, stm=True)
    rng = np.random.default_rng(1)
    any_ = [np.r_[w / np.linalg.norm(w), 0.0, 0.0, 0.0] for w in rng.normal(size=(3, 3)) * ([1, 1, 0] if is_planar(po) else [1, 1, 1])]
    unit = dict(unstable=vu / np.linalg.norm(vu[:3]), stable=vs / np.linalg.norm(vs[:3]), **{f"any {k + 1}": w for k, w in enumerate(any_)})
    growth = {}
    for name, w in unit.items():
        out = []
        for _ in range(3):
            out.append(np.linalg.norm(np.einsum("nij,j->ni", b.stm[:, :3], w), axis=1))
            w = M @ w
            if name == "stable":                                 # rounding brings the unstable direction back in: the eigenvector itself
                w = unit["stable"] / lu ** (len(out))
        growth[name] = np.concatenate(out)
    # 4: the direction at every point
    W = manifold(po, stable=stable, branch=sign, n=n, eps_km=eps_km, t_max=T_MAX[realm],
                 events=[section(0, 1.0 - m.mu)] if realm == "secondary" else [section(1, 0.0)], max_events=1 if realm == "secondary" else 80)
    points = propagate_batch(m, np.tile(po.x0, (n, 1)), 0.0, np.maximum(W.phases, 1e-12)).xf
    directions = (W.seeds - points) / (sign * eps)
    at = int(round(phase * n)) % n
    s = propagate(m, po.x0, 0.0, max(at / n * T, 1e-12), stm=True)
    carried = s.stm @ v
    # 5: how good the straight line is: the full equations over one period against lambda times the offset
    x0, d0 = points[at], directions[at] * sign
    back = -T if stable else T
    grow = abs(lu)
    # offsets that end `eps` away are compared, so every size is judged where it is largest
    small = np.array(OFFSETS_KM) / L
    end = propagate_batch(m, x0 + small[:, None] / grow * d0, 0.0, back).xf
    err = np.linalg.norm(end[:, :3] - x0[:3] - small[:, None] * np.sign(value) * d0[:3], axis=1) / small
    seed = W.seeds[at]
    grad = _gradient(m, x0)
    # 6: the arcs, up to the section
    if realm == "secondary":
        tc, xc = W.result.crossings(0, 1)
        name, plane = "x = 1 - mu", (0, 1.0 - m.mu)
    else:
        tc, xc = _far_side_crossings(W.result, 1, -m.mu)
        name, plane = "y = 0", (1, 0.0)
    reach = np.abs(tc)
    t_end = float(np.nanmax(reach)) if np.isfinite(reach).any() else T_MAX[realm]
    times = np.linspace(0.0, t_end, samples)
    arcs = np.full((n, samples, 6), np.nan)
    for i in range(n):
        stop = reach[i] if np.isfinite(reach[i]) else min(t_end, abs(W.result.tf[i]))
        k = times <= stop + 1e-12
        q = propagate(m, W.seeds[i], 0.0, -stop if stable else stop, t_eval=(-times[k] if stable else times[k])).x
        arcs[i, k] = q
    X = po.states(1201).x[:, :3]
    away = np.full((n, samples), np.nan)
    for i in range(0, n, max(1, n // 12)):
        ok = np.isfinite(arcs[i, :, 0])
        away[i, ok] = _distance(arcs[i, ok, :3], X) * L
    leave = 0.1 * abs(1.0 - m.mu - float(np.mean(X[:, 0]))) * L  # a tenth of the distance to the smaller body
    return dict(orbit=po, point="L1" if float(np.mean(X[:, 0])) < 1.0 - m.mu else "L2", stable=stable, realm=realm, sign=sign, eps_km=eps_km, monodromy=M, eigenvalues=lam, eigenvectors=V, value=float(value),
                multiplier=float(lu), v=v, planar=is_planar(po), growth_days=np.concatenate([(t + k) * T * day for k in range(3)]), growth=growth,
                phases=W.phases / T, points=points, directions=directions, at=at, phi=s.stm, carried=carried,
                offsets_km=np.array(OFFSETS_KM), offset_error=err, gradient=grad, seed=seed, seeds=W.seeds,
                dC=float(m.jacobi(seed) - po.jacobi), days_to_leave=float(T * day * np.log(leave / eps_km) / np.log(abs(lu))), leave_km=leave,
                times_days=times * day, arcs=arcs, away_km=away, section=name, plane=plane, crossing_days=reach * day, crossing=xc)
