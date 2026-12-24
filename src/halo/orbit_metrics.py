"""Numbers that help to choose an orbit for a mission, the same for every periodic orbit.

    from halo.orbit_metrics import metrics
    metrics(orbit)["south_pole_percent"]

The poles are those of the smaller body with its axis normal to the plane of the two bodies. The axis of the Moon is
inclined by 6.7° to that normal, so the pole percentages are estimates for early studies.
"""
from __future__ import annotations

import numpy as np

from . import constants as C

MASK_DEG = 10.0                          # lowest elevation at which a station at the pole sees the spacecraft


def metrics(po, n: int = 6000) -> dict:
    """Period, stability, distances and visibility of a `cr3bp.PeriodicOrbit`, sampled at equal times."""
    m = po.model
    day = m.tstar / C.DAY
    X = po.states(n).x[:-1, :3]
    big, small = m.primary_positions()
    R = C.RADIUS[m.primaries[1]] / m.lstar
    d = X - small
    dist = np.linalg.norm(d, axis=1)
    out = dict(jacobi=float(po.jacobi), period_days=float(po.period * day), stability=float(po.stability),
               lowest_km=float(m.min_altitudes_km(X)[1]), highest_km=float((dist.max() - R) * m.lstar),
               height_km=float(np.abs(X[:, 2]).max() * m.lstar))
    lam = float(np.max(np.abs(np.linalg.eigvals(po.monodromy))))
    out["doubling_days"] = float(np.log(2.0) / np.log(lam) * po.period * day) if lam > 1.0 + 1e-5 else float("inf")
    for name, s in (("north", 1.0), ("south", -1.0)):
        r = X - (small + np.array([0.0, 0.0, s * R]))
        elevation = np.degrees(np.arcsin(s * r[:, 2] / np.linalg.norm(r, axis=1)))
        out[f"{name}_pole_percent"] = float(100.0 * np.mean(elevation >= MASK_DEG))
    # the smaller body hides the larger one when the line of sight to its centre passes through it
    u = big - X
    L = np.linalg.norm(u, axis=1)
    along = np.einsum("ij,ij->i", small - X, u) / L
    miss = np.sqrt(np.maximum(dist**2 - along**2, 0.0))
    out["primary_visible_percent"] = float(100.0 * np.mean(~((along > 0.0) & (along < L) & (miss < R))))
    return out
