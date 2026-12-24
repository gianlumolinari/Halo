"""Search known periodic-orbit families against mission requirements.

Given a CR3BP system and a set of requirements (period range, perigee /
perilune / primary-distance ranges, stability cap, optional
``kinds`` list to include), scan each requested family generator —
local continuation for Lyapunov / halo / vertical / DRO, JPL catalogue
for resonant / axial / butterfly / dragonfly / long-period / DPO / LPO
/ "short" — and return the members that satisfy the filters, ranked by
match score. This is a *filter* over known families; it does not
discover brand-new families.

See ``requirements_report(hits)`` for a human-readable summary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from . import cr3bp
from . import cyclers
from .models import CR3BP

R_EARTH = cyclers.R_EARTH
R_MOON = cyclers.R_MOON


def _radii(model: CR3BP) -> tuple[float, float]:
    """Body radii (km) of the two primaries, for the periapsis altitudes."""
    from .constants import RADIUS
    return tuple(RADIUS.get(p.upper(), 0.0) for p in model.primaries)


@dataclass
class OrbitRequirements:
    """Filter and ranking criteria for ``search``.

    * ``period_days`` — rotating-frame period band in days.
    * ``primary_peri_alt_km`` — altitude band above the larger body
      (e.g. Earth in Earth-Moon). Set ``(None, None)`` to disable.
    * ``secondary_peri_alt_km`` — altitude band above the smaller body
      (e.g. Moon).
    * ``jacobi`` — Jacobi constant band.
    * ``max_stability`` — reject if the stability index exceeds this.
    * ``kinds`` — which family generators to scan. Recognised names:
      ``"lyapunov", "halo-N", "halo-S", "vertical", "dro"`` for the
      local continuations; ``"axial", "butterfly", "dragonfly", "dpo",
      "lpo", "longp", "resonant", "short"`` for the JPL catalogue.
    * ``points`` — which libration points to include for the local
      continuations (default: "L1", "L2").
    * ``weights`` — linear score (lower is better).
    """
    period_days: tuple[float, float] = (0.0, 365.0)
    primary_peri_alt_km: tuple[float | None, float | None] = (None, None)
    secondary_peri_alt_km: tuple[float | None, float | None] = (None, None)
    jacobi: tuple[float, float] = (-10.0, 10.0)
    max_stability: float = 1e6
    kinds: tuple[str, ...] = ("lyapunov", "halo-N", "halo-S", "vertical", "dro")
    points: tuple[str, ...] = ("L1", "L2")
    weights: dict = field(default_factory=lambda: {"period": 0.0, "primary": 0.0,
                                                   "secondary": 0.0, "stability": 0.1})


def _band_miss(x, band):
    lo, hi = band
    if lo is None or hi is None:
        return 0.0
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    if half <= 0:
        return abs(x - mid)
    return max(0.0, abs(x - mid) - half)


def characterise(po: cr3bp.PeriodicOrbit, *, n_samples: int = 2000) -> dict:
    """Period, Jacobi, stability, primary / secondary periapsis altitudes."""
    m = po.model
    R1, R2 = _radii(m)
    pe = cyclers._periapses(po, np.array([-m.mu, 0.0, 0.0]), R1, n=n_samples) if R1 > 0 else []
    pl = cyclers._periapses(po, np.array([1.0 - m.mu, 0.0, 0.0]), R2, n=n_samples) if R2 > 0 else []
    X = po.states(n_samples).x[:, :3]
    # the lowest pass may be the start point itself, where no interior minimum exists
    low = [float(np.linalg.norm(X - [x, 0, 0], axis=1).min() * m.lstar - R) if R > 0 else float("nan")
           for x, R in ((-m.mu, R1), (1 - m.mu, R2))]
    low = [min([v] + [r["altitude_km"] for r in rows]) if np.isfinite(v) else v for v, rows in zip(low, (pe, pl))]
    return dict(
        period_days=po.period * m.tstar / 86400.0, jacobi=po.jacobi, stability=po.stability,
        closure_km=float(po.periodicity_error() * m.lstar),
        primary_peri_alt_km=low[0],
        secondary_peri_alt_km=low[1],
        primary_periapses=pe, secondary_periapses=pl,
    )


# Branches to request from the JPL catalogue per family kind (if applicable).
_CATALOGUE_BRANCHES = {
    "axial": (None,),
    "butterfly": ("N", "S"),
    "dragonfly": ("N", "S"),
    "dpo": (None,),
    "lpo": (None,),
    "longp": (None,),
    "short": (None,),
    "resonant": [f"{p}{q}" for p, q in [(1, 1), (2, 1), (3, 1), (1, 2), (3, 2), (1, 3), (2, 3)]],
}


def _iter_catalogue_families(model: CR3BP, kind: str, every: int, progress) -> Iterable[cr3bp.OrbitFamily]:
    sys_name = {("EARTH", "MOON"): "earth-moon", ("SUN", "EARTH"): "sun-earth",
                ("SUN", "MARS"): "sun-mars", ("SUN", "JUPITER"): "sun-jupiter",
                ("JUPITER", "EUROPA"): "jupiter-europa",
                ("SATURN", "TITAN"): "saturn-titan", ("SATURN", "ENCELADUS"): "saturn-enceladus"}.get(
                    tuple(p.upper() for p in model.primaries))
    if sys_name is None:
        return
    for branch in _CATALOGUE_BRANCHES.get(kind, (None,)):
        label = kind if branch is None else f"{kind} ({branch})"
        if progress:
            progress(f"JPL {sys_name}: {label}")
        try:
            fam = cr3bp.from_catalogue(model, sys=sys_name, family=kind, branch=branch,
                                       every=every)
            yield fam
        except Exception as exc:  # noqa: BLE001
            if progress:
                progress(f"  skipped {label}: {exc}")


def _lyapunov(model: CR3BP, point: str, n: int) -> cr3bp.OrbitFamily:
    """Lyapunov family long enough to contain the halo bifurcation."""
    for k in (max(60, n), 200):
        ly = cr3bp.lyapunov_family(model, point, n=k)
        if any("tangent" in b[1] for b in ly.bifurcations):
            break
    return ly


def _local_family(model: CR3BP, kind: str, point: str, n: int) -> cr3bp.OrbitFamily:
    if kind == "lyapunov":
        return cr3bp.lyapunov_family(model, point, n=n)
    if kind == "halo-N":
        return cr3bp.halo_family(model, point, from_family=_lyapunov(model, point, n), branch="N", n=n)
    if kind == "halo-S":
        return cr3bp.halo_family(model, point, from_family=_lyapunov(model, point, n), branch="S", n=n)
    if kind == "vertical":
        return cr3bp.continue_family(model, cr3bp.vertical_seed(model, point), n=n)
    if kind == "dro":
        return cr3bp.continue_family(model, cr3bp.dro_seed(model), n=n)
    raise ValueError(f"unknown local kind: {kind}")


def search(model: CR3BP, req: OrbitRequirements, *, n_local: int = 40,
           every: int = 100, limit: int = 20, progress=None) -> list[dict]:
    """Scan every family named in ``req.kinds`` (× ``req.points`` for the
    collinear families) and return the members that pass the filters.
    Members with any ``nan`` altitude are rejected when the corresponding
    band is enabled (not None/None)."""
    out: list[dict] = []
    for kind in req.kinds:
        if kind in ("lyapunov", "halo-N", "halo-S", "vertical"):
            for pt in req.points:
                try:
                    if progress:
                        progress(f"local {kind} at {pt} (n={n_local})")
                    fam = _local_family(model, kind, pt, n_local)
                except Exception as exc:  # noqa: BLE001
                    if progress:
                        progress(f"  skipped {kind} {pt}: {exc}")
                    continue
                for i, po in enumerate(fam.orbits):
                    collect(out, po, req, fam.name, f"{kind}@{pt}", i)
        elif kind == "dro":
            try:
                if progress:
                    progress(f"local DRO (n={n_local})")
                fam = _local_family(model, "dro", "L1", n_local)
            except Exception as exc:  # noqa: BLE001
                if progress:
                    progress(f"  skipped DRO: {exc}")
                continue
            for i, po in enumerate(fam.orbits):
                collect(out, po, req, fam.name, "dro", i)
        else:
            for fam in _iter_catalogue_families(model, kind, every, progress):
                for i, po in enumerate(fam.orbits):
                    collect(out, po, req, fam.name, kind, i * every)
    out.sort(key=lambda r: r["score"])
    return out[:limit]


def collect(out: list[dict], po: cr3bp.PeriodicOrbit, req: OrbitRequirements,
             family_name: str, kind_label: str, index: int) -> None:
    c = characterise(po)
    T = c["period_days"]
    if not (req.period_days[0] <= T <= req.period_days[1]):
        return
    if not (req.jacobi[0] <= c["jacobi"] <= req.jacobi[1]):
        return
    if c["stability"] > req.max_stability:
        return
    pp, sp = c["primary_peri_alt_km"], c["secondary_peri_alt_km"]
    if req.primary_peri_alt_km[0] is not None:
        if np.isnan(pp) or not (req.primary_peri_alt_km[0] <= pp <= req.primary_peri_alt_km[1]):
            return
    if req.secondary_peri_alt_km[0] is not None:
        if np.isnan(sp) or not (req.secondary_peri_alt_km[0] <= sp <= req.secondary_peri_alt_km[1]):
            return
    w = req.weights
    score = (w.get("primary", 0.0) * _band_miss(pp, req.primary_peri_alt_km)
             + w.get("secondary", 0.0) * _band_miss(sp, req.secondary_peri_alt_km)
             + w.get("period", 0.0) * _band_miss(T, req.period_days)
             + w.get("stability", 0.1) * np.log10(max(c["stability"], 1.0)))
    c["family"] = family_name
    c["kind"] = kind_label
    c["index"] = int(index)
    c["orbit"] = po
    c["score"] = float(score)
    out.append(c)
