"""Families of the Earth-Moon problem that are stored with their initial states.

    from halo import special_orbits as so
    so.names()                         # keys, in the order of the app
    so.names("L2")                     # those about L2; also "L1", "L3", "L4", "L5" and "Moon"
    r = so.orbit("butterfly")          # the member shown first
    r = so.orbit("butterfly", 0)       # another member of its family

`data/special_orbits.json` holds corrected members of each family: initial states and periods, in the units of the
problem. `tools/make_special_orbits.py` makes it. Two kinds of source:

  - families of the JPL catalogue of three-body periodic orbits, corrected again with the mass ratio of Halo;
  - branches of a known family: where a pair of eigenvalues of the monodromy matrix passes through exp(±2πi p/q), a
    family with q times the period branches off. The branch is followed by pseudo-arclength continuation.

The names are those of the JPL catalogue and of Doedel et al., Int. J. Bifurcation and Chaos 17 (2007) 2625. A branch
with m times the period is called Pm[originating family]n, after Zimovan-Spreen, Howell and Davis, Celest. Mech. Dyn.
Astron. 132 (2020) 28: P2HO1 is the first period doubling of the halo family in the order of the perilune radius.
The families of L5 are the mirror images of those of L4: (x, y, z, t) to (x, -y, z, -t).

The quasi-periodic orbits lie on invariant tori computed with `halo.tori`. They are stored as the invariant circle of
the torus; the trajectory starts again from the circle after every turn, so it stays on the torus although the motion
about L1 and L2 is unstable.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import constants as C
from .models import CR3BP
from .propagate import propagate

DATA = Path(__file__).resolve().parent / "data" / "special_orbits.json"


PLACES = ("L1", "L2", "L3", "L4", "L5", "Moon")
RENAMED = {"fan6": "p6ho1", "cage6": "p6dro", "cage7": "p7dro", "cage8": "p8dro", "rings": "p8v"}      # keys of 0.12.0


def _mirror(e):
    """The family of L5 that corresponds to one of L4."""
    s = (1, -1, 1, -1, 1, -1)
    return dict(e, key=e["key"].replace("4", "5"), point="L5", name=e["name"].replace("W4", "W5"), note=e["note"].replace("L4", "L5").replace("W4", "W5"),
                members=[dict(q, x0=[a * b for a, b in zip(s, q["x0"])]) for q in e["members"]])


@lru_cache(maxsize=1)
def load() -> dict:
    """{key: entry}, by the point that the families belong to."""
    d = json.loads(DATA.read_text(encoding="utf-8"))["orbits"]
    d += [_mirror(e) for e in d if e["point"] == "L4"]
    return {e["key"]: e for p in PLACES for e in d if e["point"] == p}


def entry(key: str) -> dict:
    """What is stored of a family: name, point, origin, source and members. A key of an earlier version finds its family."""
    d, key = load(), RENAMED.get(key, key)
    if key not in d:
        raise KeyError(f"There is no family “{key}”. The families are {', '.join(d)}.")
    return d[key]


def names(point: str | None = None, *, periodic: bool = False) -> list[str]:
    """Keys of the families, all of them or those about one point."""
    return [k for k, e in load().items() if point in (None, e["point"]) and not (periodic and e["kind"] != "periodic")]


def title(key: str) -> str:
    """Name with the point: “L2 butterfly (P2HO1)”."""
    e = entry(key)
    n = e["name"]
    if e["point"] == "Moon":
        return n
    return f"{e['point']} {n if n == 'Lissajous' else n[0].lower() + n[1:]}"


def model() -> CR3BP:
    return CR3BP.system("earth-moon")


def _torus(m, circle, turns, n):
    """Trajectory on a torus: `turns` arcs of the stroboscopic time, each started from the invariant circle."""
    from .tori import InvariantCircle
    c = InvariantCircle(m, np.array(circle["U"]), circle["T"], circle["rho"])
    X0 = c.evaluate(circle["rho"] * np.arange(turns))
    t = np.linspace(0.0, c.T, n + 1)
    arcs = [propagate(m, x, 0.0, c.T, t_eval=t, rtol=1e-12, atol=1e-12).x for x in X0]
    gap = max(np.linalg.norm(a[-1, :3] - b[0, :3]) for a, b in zip(arcs, arcs[1:]))
    return (np.concatenate([k * c.T + t[:-1] for k in range(turns)]), np.vstack([a[:-1] for a in arcs]),
            float(gap * m.lstar), c)


def orbit(key: str, member: int | None = None, *, n: int = 1600) -> dict:
    """One member of a family, propagated over its period (or over some turns of a torus)."""
    e = entry(key)
    m = model()
    k = e["show"] if member is None else int(np.clip(member, 0, len(e["members"]) - 1))
    q = e["members"][k]
    out = dict(key=e["key"], name=title(key), note=e["note"], point=e["point"], model=m, member=k, n_members=len(e["members"]),
               quasi_periodic=e["kind"] == "torus")
    if out["quasi_periodic"]:
        t, X, gap, c = _torus(m, q, e["turns"], 120)
        out.update(x0=X[0], period_tu=c.T, nu=float("nan"), closure_km=gap, frequencies=c.frequencies())
    else:
        x0, T = np.array(q["x0"]), float(q["T"])
        sol = propagate(m, x0, 0.0, T, stm=True, t_eval=np.linspace(0.0, T, n), rtol=1e-13, atol=1e-13)
        lam = np.linalg.eigvals(sol.stm)
        t, X = sol.t, sol.x
        out.update(x0=x0, period_tu=T, nu=float(0.5 * np.max(np.abs(lam + 1.0 / lam))),
                   closure_km=float(np.linalg.norm(X[-1, :3] - x0[:3]) * m.lstar))
    cj = m.jacobi(X)
    a1, a2 = m.min_altitudes_km(X)
    out.update(t_days=t * m.tstar / C.DAY, states=X, period_days=out["period_tu"] * m.tstar / C.DAY, C_J=float(np.mean(cj)),
               jacobi_drift=float(np.ptp(cj)), min_alt_primary_km=a1, min_alt_secondary_km=a2,
               max_z_km=float(np.abs(X[:, 2]).max() * m.lstar))
    return out


def family_curve(key: str) -> tuple[np.ndarray, np.ndarray]:
    """Jacobi constant and period [days] of the members."""
    e, m = entry(key), model()
    if e["kind"] == "torus":
        return np.array([q["C"] for q in e["members"]]), np.array([q["T"] for q in e["members"]]) * m.tstar / C.DAY
    return (np.array([float(m.jacobi(np.array(q["x0"]))) for q in e["members"]]),
            np.array([q["T"] for q in e["members"]]) * m.tstar / C.DAY)


def family(key: str):
    """The stored members of a family as a `cr3bp.OrbitFamily`: manifolds, stability and the ephemeris model work on it."""
    from .cr3bp import OrbitFamily, PeriodicOrbit
    e, m = entry(key), model()
    if e["kind"] != "periodic":
        raise ValueError(f"{title(key)} is quasi-periodic: it is not a family of periodic orbits")
    out = OrbitFamily(m, title(key))
    out.key = e["key"]
    for q in e["members"]:
        x = np.array(q["x0"])
        sym = "xz" if np.abs(x[[1, 3, 5]]).max() < 1e-9 else "x-axis" if np.abs(x[[1, 2, 3]]).max() < 1e-9 else "none"
        out.orbits.append(PeriodicOrbit(m, x, float(q["T"]), family=out.name, symmetry=sym))
    return out
