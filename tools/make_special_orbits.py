"""Make src/halo/data/special_orbits.json: python tools/make_special_orbits.py [--only KEY ...]

Each entry is a family of three-dimensional orbits of the Earth-Moon problem. JPL families are read from the JPL
three-body periodic orbit catalogue and corrected again; branches are followed from the point where a family of Halo
has the multipliers exp(±2πi p/q). Every member is checked: closed after one period, clear of both bodies, and close
in shape to its neighbours, so that no family is mixed with another one.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo import cr3bp, tori
from halo.models import CR3BP
from halo.propagate import propagate
from halo.solvers import continuation, newton

OUT = Path(__file__).resolve().parents[1] / "src" / "halo" / "data" / "special_orbits.json"
M = CR3BP.system("earth-moon")
FREE = {"xz": [0, 2, 4], "x-axis": [0, 4, 5]}
FLOWERS, CAGES, LARGE, POINTS, QUASI = ("Loops over a pole of the Moon", "Around the Moon", "Around the Earth and the Moon",
                                        "About a libration point", "Quasi-periodic")

# key, group, name, how (see make), member shown first (0 to 1), note
ENTRIES = [
    ("butterfly", FLOWERS, "Butterfly", dict(jpl=("butterfly", None, "N"), T=(2.0, 9.0)), 0.75,
     "Two wings, two low passes over the Moon per period. It branches from the L2 halo family where the period doubles."),
    ("dragonfly", FLOWERS, "Dragonfly", dict(jpl=("dragonfly", None, "N"), T=(5.5, 7.2)), 0.5,
     "A family of the JPL catalogue with high loops on one side of the Moon."),
    ("fan5", FLOWERS, "Fan of five", dict(parent="halo_L1", q=5, p=1, C=2.94120, side="a", sign=-1), 0.7,
     "Five loops spread like a hand, one low pass over the Moon after each."),
    ("fan6", FLOWERS, "Fan of six", dict(parent="halo_L2", q=6, p=1, C=3.03399, side="b", sign=-1), 0.75,
     "Branches from the L2 halo family at six times its period."),
    ("crown", FLOWERS, "Crown", dict(parent="halo_L1", q=5, p=1, C=2.93126, side="a", sign=-1, skip=17), 0.9,
     "Eight loops stand in a ring over one side of the Moon."),
    ("trefoil", CAGES, "Trefoil", dict(parent="lyap_L1", q=6, p=1, C=2.98693, side="a", sign=-1), 0.3,
     "Three broad loops. Along the family they close around the Moon."),
    ("cage6", CAGES, "Cage, six turns", dict(parent="dro", q=6, p=1, C=3.02344, side="b", sign=1), 0.95,
     "Branches from the distant retrograde orbits at six times their period. The first members are nearly flat; the last ones "
     "wrap the Moon on all sides."),
    ("cage7", CAGES, "Cage, seven turns", dict(parent="dro", q=7, p=1, C=3.04985, side="b", sign=1), 0.95,
     "The same kind of branch at seven times the period of the distant retrograde orbit."),
    ("cage8", CAGES, "Cage, eight turns", dict(parent="dro", q=8, p=1, C=3.07336, side="a", sign=1), 0.95,
     "The same kind of branch at eight times the period of the distant retrograde orbit."),
    ("knot", CAGES, "Knot", dict(parent="halo_L2", q=7, p=3, C=3.01716, side="a", sign=-1), 0.7,
     "Turns in many planes about the Moon in one orbit."),
    ("spiral", LARGE, "Spiral", dict(parent="halo_L1", q=6, p=1, C=3.11308, side="a", sign=1), 0.97,
     "Winds down from the Earth-Moon plane and back, in the rotating frame. The members have periods of three months."),
    ("bowl", LARGE, "Bowl", dict(parent="halo_L2", q=8, p=1, C=3.11293, side="a", sign=1), 0.97,
     "Many turns about the Earth and the Moon that draw the shape of a bowl in the rotating frame."),
    ("rings", LARGE, "Stacked rings", dict(parent="vert_L3", q=8, p=1, C=-1.28954, side="a", sign=1), 0.97,
     "Branches from the vertical family of L3 at eight times its period."),
    ("shell", LARGE, "Shell", dict(parent="vert_L3", q=8, p=1, C=-1.28954, side="a", sign=-1, skip=53), 0.8,
     "Turns wound on a surface shaped like a shell, through the Earth-Moon plane and back."),
    ("axial2", POINTS, "Axial, L2", dict(jpl=("axial", 2, None), T=(0, 99)), 0.6,
     "Joins the planar Lyapunov orbits of L2 to its vertical orbits. It is symmetric about the x axis."),
    ("axial4", POINTS, "Axial, L4", dict(jpl=("axial", 4, None), T=(0, 99)), 0.45,
     "An orbit about L4 without the symmetries of the other families."),
    ("vertical4", POINTS, "Vertical, L4", dict(jpl=("vertical", 4, None), T=(0, 99)), 0.35,
     "A figure of eight across the Earth-Moon plane at L4, 60° ahead of the Moon."),
    ("quasihalo", QUASI, "Quasi-halo, L2", dict(torus="halo", L="L2"), 1.0,
     "Never closes: it winds on a torus around a halo orbit."),
    ("lissajous1", QUASI, "Lissajous, L1", dict(torus="vertical", L="L1"), 1.0,
     "Never closes: it winds on a torus around a vertical orbit of L1."),
    ("lissajous2", QUASI, "Lissajous, L2", dict(torus="vertical", L="L2"), 1.0,
     "Never closes: it winds on a torus around a vertical orbit of L2. Gaia and Planck flew orbits of this kind about L2 of "
     "the Sun and the Earth."),
]


# ------------------------------------------------------------------ branches
def parent_family(name):
    kind, _, L = name.partition("_")
    if kind == "halo":
        return cr3bp.halo_family(M, L, branch="N", n=220, ds_max=0.02)
    if kind == "lyap":
        return cr3bp.lyapunov_family(M, L, n=160)
    if kind == "vert":
        return cr3bp.continue_family(M, cr3bp.vertical_seed(M, L, az_km=3000), n=260, ds=2e-3, ds_max=0.03, name="vertical")
    return cr3bp.continue_family(M, cr3bp.dro_seed(M), n=260, ds=1e-3, ds_max=0.03, name="dro")


def _start(X, sym):
    x = np.zeros(6)
    x[FREE[sym]] = X[:3]
    return x


def _other_crossing(po, sym):
    """The state of the same orbit half a period later, where it is also perpendicular to the plane or the axis."""
    x = propagate(M, po.x0, 0.0, po.period / 2).xf
    return cr3bp.PeriodicOrbit(M, _start(x[FREE[sym]], sym), po.period, symmetry=sym)


def branch(parent, q, p, C, side, sign, n=70, skip=0):
    """Members of the family that leaves `parent` at Jacobi constant C with q times its period."""
    fam = parent_family(parent)
    sym, nu, target = fam[0].symmetry, fam.indices(), np.cos(2 * np.pi * p / q)
    f0 = f1 = None
    for i in range(1, len(fam)):
        for j in range(2):
            a, b = nu[i - 1, j] - target, nu[i, j] - target
            if np.isfinite(a * b) and a * b < 0 and min(fam[i - 1].jacobi, fam[i].jacobi) - 1e-4 < C < max(fam[i - 1].jacobi, fam[i].jacobi) + 1e-4:
                f0, f1, col, sa = fam[i - 1], fam[i], j, a
                break
        if f0 is not None:
            break
    if f0 is None:
        raise RuntimeError(f"{parent}: no multiplier {p}/{q} at C = {C}")
    X0, X1 = (np.append(f.x0[FREE[sym]], f.period / 2) for f in (f0, f1))
    fix = {"xz": ["x", "z", "vy"], "x-axis": ["x", "vy", "vz"]}[sym][int(np.argmax(np.abs(X1 - X0)[:3]))]
    lo, hi = 0.0, 1.0
    for _ in range(34):                                       # bisection to the member with that multiplier
        s = 0.5 * (lo + hi)
        X = X0 + s * (X1 - X0)
        po = cr3bp.correct_symmetric(M, _start(X, sym), X[3], sym=sym, fix=fix)
        if (np.real(po.stability_indices())[col] - target) * sa > 0:
            lo = s
        else:
            hi = s
    if side == "b":
        po, f0, f1 = (_other_crossing(o, sym) for o in (po, f0, f1))
    X = np.append(po.x0[FREE[sym]], q * po.period / 2)
    along = np.append(f1.x0[FREE[sym]] - f0.x0[FREE[sym]], q * (f1.period - f0.period) / 2)
    # q periods of the parent: the 3 x 4 Jacobian has a second null vector, the direction of the branch
    null = np.linalg.svd(cr3bp._sym_residual(M, X, sym)[1])[2][2:]
    c = null @ along
    c /= np.linalg.norm(c)
    out = np.array([-c[1], c[0]]) @ null

    def step(Y):
        F, D = cr3bp._sym_residual(M, Y, sym)
        return np.append(F, out @ (Y - X) - sign * 2e-3), np.vstack([D, out])
    r = newton(step, X + sign * 2e-3 * out, tol=1e-11, maxiter=20)
    if not r.converged:
        raise RuntimeError(f"{parent} {q}:{p}: the first step on the branch did not converge")
    mem = continuation(lambda Y: cr3bp._sym_residual(M, Y, sym), r.x, n=n, ds=3e-3, ds_max=0.03, direction=sign * out).members
    return [(_start(Y, sym), 2 * Y[3]) for Y in mem][skip:]


# ------------------------------------------------------------------ JPL
def catalogue(query, T):
    fam = cr3bp.from_catalogue(M, "earth-moon", query[0], libr=query[1], branch=query[2])
    rows = [o for o in fam.orbits if T[0] <= o.period <= T[1]]
    out = []
    for o in rows[::max(1, len(rows) // 240)]:
        try:
            out.append(_periodic(o.x0, o.period))
        except RuntimeError:
            pass
    return out


def _periodic(x0, T):
    """The orbit at the Jacobi constant of x0: x(T) = x(0), started in the plane through x0 normal to the motion."""
    po = cr3bp.correct_at_jacobi(M, x0, T)
    x = po.x0.copy()
    if abs(x[2]) < 1e-9 and x[5] < 0:                          # the catalogue mixes an orbit with its mirror image
        x[[2, 5]] *= -1
    return x, po.period


# ------------------------------------------------------------------ tori
def torus(kind, L):
    if kind == "halo":
        fam = cr3bp.halo_family(M, L, branch="N", n=60)
        po = fam[int(np.argmin(np.abs(fam.jacobi - 3.08)))]
    else:
        fam = cr3bp.continue_family(M, cr3bp.vertical_seed(M, L, az_km=3000), n=60, ds=2e-3, ds_max=0.02, name="vertical")
        z = np.array([np.abs(o.states(200).x[:, 2]).max() for o in fam.orbits]) * M.lstar
        po = fam[int(np.argmin(np.abs(z - 22000)))]
    top, N = {"halo": 12000.0, "vertical": 20000.0}[kind] / M.lstar, 45
    U, T, rho = tori.circle_guess(po, 60.0 / M.lstar, N)
    mem, step = [tori.solve_circle(M, U, T, rho, condition="amplitude")], 60.0 / M.lstar
    while mem[-1].amplitude < top and step > 5.0 / M.lstar:
        A = np.array([c.amplitude for c in mem[-3:]])
        a = min(A[-1] + step, 1.001 * top)
        # extrapolated in the amplitude from the last members; the first one scales about the periodic orbit
        if len(A) == 1:
            U, rho = po.x0 + (mem[-1].U - po.x0) * a / A[-1], mem[-1].rho
        else:
            w = [np.prod([(a - A[j]) / (A[i] - A[j]) for j in range(len(A)) if j != i]) for i in range(len(A))]
            U, rho = sum(v * c.U for v, c in zip(w, mem[-3:])), sum(v * c.rho for v, c in zip(w, mem[-3:]))
        try:
            c = tori.solve_circle(M, U, po.period, rho, condition="amplitude", maxiter=8)
            if not 0.5 * step < c.amplitude - A[-1] < 2.0 * step:
                raise RuntimeError("off the family")
            mem.append(c)
            step *= 1.4
        except RuntimeError:
            step *= 0.5
    pick = [mem[int(np.argmin([abs(c.amplitude - v * mem[-1].amplitude) for c in mem]))] for v in np.linspace(0.12, 1.0, 9)]
    err = max(c.invariance_error() for c in pick) * M.lstar
    print(f"  {kind} {L}: C = {po.jacobi:.4f}, amplitude to {mem[-1].amplitude * M.lstar:.0f} km in {len(mem)} steps, largest invariance error {err:.1e} km")
    if err > 1e-2:
        raise RuntimeError("the circle is not invariant")
    return [dict(U=c.U.tolist(), T=float(c.T), rho=float(c.rho), C=c.jacobi) for c in pick]


# ------------------------------------------------------------------ checks and output
def altitudes(x, T, n=1500):
    """Lowest altitudes [km] over the Earth and the Moon: every close pass is sampled again, a hundred times finer."""
    t = np.linspace(0, T, n)
    X = propagate(M, x, 0.0, T, t_eval=t, rtol=1e-13, atol=1e-13).x
    out = list(M.min_altitudes_km(X))
    for b, c in enumerate(M.primary_positions()):
        d = np.linalg.norm(X[:, :3] - c, axis=1)
        for i in np.where((d[1:-1] <= d[:-2]) & (d[1:-1] <= d[2:]))[0] + 1:
            fine = propagate(M, X[i - 1], 0.0, t[2], t_eval=np.linspace(0, t[2], 200), rtol=1e-12, atol=1e-12).x
            out[b] = min(out[b], M.min_altitudes_km(fine)[b])
    return X, out


def check(members, keep=26):
    """The longest run of members that are closed, clear of the bodies and continuous, thinned to `keep` of them."""
    runs, last = [[]], None
    for x, T in members:
        X, (a1, a2) = altitudes(x, T)
        shape = X[::5, :3]
        ok = np.linalg.norm(X[-1] - x) < 1e-6 and a1 > 100.0 and a2 > 20.0
        jump = 0.0 if last is None or not runs[-1] else np.abs(shape - last).max() / np.ptp(shape, axis=0).max()
        if not ok or jump > 0.25:
            runs.append([])
            jump = 0.0
        if ok:
            runs[-1].append((x, T, jump))
        last = shape
    good = max(runs, key=len)
    if len(good) < 8:
        raise RuntimeError(f"only {len(good)} members in a row are usable")
    pick = np.unique(np.linspace(0, len(good) - 1, min(keep, len(good))).round().astype(int))
    return [good[i][:2] for i in pick], max(g[2] for g in good), len(members) - len(good)


def make(entry):
    key, group, name, how, show, note = entry
    if "torus" in how:
        mem = torus(how["torus"], how["L"])
        kind, info = "torus", f"{len(mem)} tori"
    else:
        raw = catalogue(how["jpl"], how["T"]) if "jpl" in how else branch(**how)
        mem, jump, left = check(raw)
        mem = [dict(x0=[float(v) for v in x], T=float(T)) for x, T in mem]
        kind, info = "periodic", f"{len(mem)} members, {left} left out, largest step {jump:.3f}"
    print(f"{key}: {info}", flush=True)
    src = "JPL three-body periodic orbit catalogue" if "jpl" in how else "computed with Halo"
    return dict(key=key, group=group, name=name, note=note, kind=kind, source=src, show=round(show * (len(mem) - 1)),
                **({"turns": 26} if kind == "torus" else {}), members=mem)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    todo = [e for e in ENTRIES if not a.only or e[0] in a.only]
    with ProcessPoolExecutor(max_workers=8) as ex:
        jobs = {e[0]: ex.submit(make, e) for e in todo}
        done, bad = {}, []
        for k, f in jobs.items():
            try:
                done[k] = f.result()
            except Exception as err:  # noqa: BLE001
                bad.append(f"{k}: {type(err).__name__}: {err}")
    old = {e["key"]: e for e in json.loads(OUT.read_text(encoding="utf-8"))["orbits"]} if a.only and OUT.exists() else {}
    old.update(done)
    orbits = [old[e[0]] for e in ENTRIES if e[0] in old]
    OUT.write_text(json.dumps(dict(system="earth-moon", mu=M.mu, orbits=orbits), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(orbits)} families, {OUT.stat().st_size / 1e3:.0f} kB")
    print("\n".join(bad))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
