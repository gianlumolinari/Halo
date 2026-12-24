"""Compare halo's propagators with ESA GODOT on the stored cases.

    python tools/godot_compare/compare.py            (halo environment)

Propagates every case of tests/data/godot_cases.json with halo (two-body
model for the Kepler case, the DE440 ephemeris model otherwise), reads GODOT's
states from tests/data/godot_reference.json and reports the largest position
and velocity differences. Writes docs/figures/godot_comparison.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"


def load():
    cases = json.loads((DATA / "godot_cases.json").read_text())
    ref = json.loads((DATA / "godot_reference.json").read_text())
    return cases, ref


def halo_states(case, rtol=1e-13, figure=True):
    """halo states (km, km/s) at the case's output times; figure=False drops
    the third bodies' pull on the central body's J2 field."""
    from halo.models import EphemerisNBody, TwoBody
    from halo.propagate import propagate
    x0 = np.asarray(case["x0"], float)
    t = np.arange(0.0, case["days"] * 86400.0 + 0.5, case["step"])
    if not case["bodies"] and not case.get("j2"):
        m = TwoBody(mu=case["gm"][case["center"]], center=case["center"], frame="J2000")
        s = propagate(m, x0, 0.0, t[-1], t_eval=t, rtol=rtol, atol=rtol)
        return t, s.x
    kw = {}
    if case.get("j2"):
        kw = dict(j2=case["j2"]["value"], j2_radius=case["j2"]["radius"], pole=(0.0, 0.0, 1.0), figure=figure)
    bodies = tuple(case["bodies"])
    m = EphemerisNBody(center=case["center"], bodies=bodies or ("SUN",), eps=1.0 if bodies else 0.0,
                       et_ref=float(case["et0"]), lstar=float(np.linalg.norm(x0[:3])),
                       span=(-1.0, case["days"] + 1.0), gm={k: float(v) for k, v in case["gm"].items()} |
                       ({"SUN": 1.0} if not bodies else {}), slot=6, **kw)
    s = propagate(m, m.from_dim(x0), 0.0, float(m.tau(case["et0"] + t[-1])), t_eval=m.tau(case["et0"] + t),
                  rtol=rtol, atol=rtol)
    return t, np.array([m.to_dim(q) for q in s.x])


def differences(case, ref_case, rtol=1e-13, figure=True):
    t, X = halo_states(case, rtol, figure)
    G = np.asarray(ref_case["x"], float)
    n = min(len(X), len(G))
    dr = np.linalg.norm(X[:n, :3] - G[:n, :3], axis=1)
    dv = np.linalg.norm(X[:n, 3:] - G[:n, 3:], axis=1)
    return t[:n], dr, dv, X[:n], G[:n]


def kepler_reference(case, t):
    from halo.propagate import kepler
    x0 = np.asarray(case["x0"], float)
    r, v = kepler(x0[:3], x0[3:], t, case["gm"][case["center"]])
    return np.hstack([r, v])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases, ref = load()
    rows = []
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for case in cases["cases"]:
        t, dr, dv, X, G = differences(case, ref["cases"][case["name"]])
        extra = ""
        if case["name"] == "kepler_leo":
            K = kepler_reference(case, t)
            extra = (f"  vs Kepler: halo {1e6 * np.max(np.linalg.norm(X[:, :3] - K[:, :3], axis=1)):.3f} mm, "
                     f"GODOT {1e6 * np.max(np.linalg.norm(G[:, :3] - K[:, :3], axis=1)):.3f} mm")
        rows.append((case["name"], case["title"], dr.max(), dv.max(), dr[-1]))
        print(f"{case['name']:18s} max |Δr| {1e3 * dr.max():12.6f} m   max |Δv| {1e6 * dv.max():10.6f} mm/s   "
              f"end {1e3 * dr[-1]:12.6f} m{extra}")
        ax.semilogy(t / t[-1], np.maximum(dr * 1e3, 1e-9), lw=1.4, label=f"{case['title']}")
    ax.set_xlabel("fraction of the propagation span")
    ax.set_ylabel("|r_Halo − r_GODOT| [m]")
    ax.set_title(f"halo against ESA GODOT {ref['godot_version']} (same DE440s file and GMs; tolerances 1e-13 / 1e-12)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="lower right")
    # the figure term, with an independent SciPy reference
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import reference_scipy as RS
    case = next(c for c in cases["cases"] if c["name"] == "geo_full")
    t, dr1, _, X1, G = differences(case, ref["cases"]["geo_full"], figure=True)
    _, dr0, _, X0, _ = differences(case, ref["cases"]["geo_full"], figure=False)
    _, P1 = RS.propagate(case, figure_term=True)
    d = lambda A, B: np.maximum(np.linalg.norm(A[:, :3] - B[:, :3], axis=1) * 1e3, 1e-9)    # noqa: E731
    ax2.semilogy(t / 86400, d(X0, G), lw=1.4, color="#d62728", label="halo without the figure term − GODOT")
    ax2.semilogy(t / 86400, d(X1, G), lw=1.6, color="#2ca02c", label="halo (figure term on) − GODOT")
    ax2.semilogy(t / 86400, d(X1, P1), lw=1.1, label="halo − independent SciPy reference with the term")
    ax2.set_xlabel("days")
    ax2.set_ylabel("position difference [m]")
    ax2.set_title("GEO with J2, Moon and Sun: the third bodies' pull on the Earth's J2\nfield (acceleration of the "
                  "Earth's centre), now in halo as in GODOT", fontsize=9.5)
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=7.5, loc="lower right")
    print(f"geo_full: without the figure term {d(X0, G).max():.4f} m from GODOT, with it {d(X1, G).max():.4f} m; "
          f"halo vs SciPy with the term {d(X1, P1).max():.4f} m")
    fig.tight_layout()
    out = ROOT / "docs" / "figures" / "godot_comparison.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
