"""Compare Halo's propagation with NASA GMAT's stored answers.

    python tools/gmat_compare/compare_gmat.py

GMAT is not needed: tests/data/gmat_reference.json holds what it wrote, and
src/halo/data/spk/de421_excerpt.bsp the planets both programs used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"


def load():
    return tuple(json.loads((DATA / f"gmat_{k}.json").read_text(encoding="utf-8")) for k in ("cases", "reference"))


def halo_states(case, t, rtol=1e-13, figure=False, shadow=None):
    """Halo's states at the times t [s]. figure=False leaves out the pull of
    the third bodies on the central body's J2 field, as GMAT does."""
    from halo import gmat
    from halo.models import EphemerisNBody, TwoBody
    from halo.propagate import propagate
    x0, t = np.asarray(case["x0"], float), np.asarray(t, float)
    if not case["bodies"] and not case.get("j2") and not case.get("field"):
        m = TwoBody(mu=case["gm"][case["center"]], center=case["center"], frame="J2000")
        return propagate(m, x0, 0.0, t[-1], t_eval=t, rtol=rtol, atol=rtol).x
    kw = {}
    if case.get("j2"):
        kw = dict(j2=case["j2"]["value"], j2_radius=case["j2"]["radius"], pole=(0.0, 0.0, 1.0), figure=figure)
    kw |= gmat.force_terms(case)
    if "srp_shadow" in kw and shadow:
        kw["srp_shadow"] = shadow
    bodies = tuple(case["bodies"])
    gm = dict(case["gm"]) | ({} if bodies else {"SUN": 1.0})
    m = EphemerisNBody(center=case["center"], bodies=bodies or ("SUN",), eps=1.0 if bodies else 0.0, et_ref=float(case["et0"]),
                       lstar=float(np.linalg.norm(x0[:3])), span=(-1.0, case["days"] + 1.0), gm=gm, slot=6, **kw)
    s = propagate(m, m.from_dim(x0), 0.0, float(m.tau(case["et0"] + t[-1])), t_eval=m.tau(case["et0"] + t), rtol=rtol, atol=rtol)
    return np.array([m.to_dim(q) for q in s.x])


def differences(case, ref, **kw):
    """(times [s], position difference [m], velocity difference [mm/s], Halo's states, GMAT's states)."""
    r = ref["cases"][case["name"]]
    G = np.asarray(r["x"], float)
    from halo.checks import de421
    with de421():
        X = halo_states(case, r["t"], **kw)
    return (np.asarray(r["t"]), 1e3 * np.linalg.norm(X[:, :3] - G[:, :3], axis=1),
            1e6 * np.linalg.norm(X[:, 3:] - G[:, 3:], axis=1), X, G)


def main():
    cases, ref = load()
    print(f"GMAT {ref['gmat_version']}, {ref['propagator']}, accuracy {ref['accuracy']:g}, {ref['ephemeris']}")
    for c in cases["cases"]:
        t, dr, dv, X, G = differences(c, ref)
        path = 1e3 * np.sum(np.linalg.norm(np.diff(X[:, :3], axis=0), axis=1))
        print(f"{c['name']:18s} {c['days']:6.1f} d  largest {dr.max():12.6f} m, {dv.max():10.6f} mm/s   end {dr[-1]:12.6f} m   "
              f"{dr.max() / path:.1e} of the path")


if __name__ == "__main__":
    main()
