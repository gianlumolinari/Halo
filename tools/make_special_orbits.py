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
# Names: the JPL catalogue and Doedel et al. (2007); for families that leave another family where its period is multiplied,
# the convention Pm[originating family]n of Zimovan-Spreen, Howell and Davis (2020): m times the period, n counts such
# bifurcations of the halo family in the order of the perilune radius.
# key, point, name, how (see make), member shown first (0 to 1), note
MOON = "Moon"
ENTRIES = [
    ("axial1", "L1", "Axial", dict(jpl=("axial", 1, None)), 0.5,
     "Connects the planar Lyapunov family of L1 to the vertical family of L1."),
    ("axial2", "L2", "Axial", dict(jpl=("axial", 2, None)), 0.6,
     "Connects the planar Lyapunov family of L2 to the vertical family of L2."),
    ("axial3", "L3", "Axial", dict(jpl=("axial", 3, None)), 0.5,
     "Connects the planar Lyapunov family of L3 to the vertical family of L3."),
    ("butterfly", "L2", "Butterfly (P2HO1)", dict(jpl=("butterfly", None, "N"), T=(2.0, 9.0), origin=("halo", "L2", 2, 3.05802, 1.3743)), 0.75,
     "Leaves the halo family of L2 at a period doubling. Two lobes, one on each side of the Moon."),
    ("p4ho1", "L2", "Period-4 halo (P4HO1)", dict(parent="halo_L2", q=4, p=1, C=3.01902, side="b", sign=-1, n=160), 0.6,
     "Leaves the halo family of L2 where the period is multiplied by four."),
    ("p2ho2", "L2", "Period-2 halo (P2HO2)", dict(parent="halo_L2", q=2, p=1, C=3.01714, side="a", sign=-1, n=500), 0.6,
     "Leaves the halo family of L2 at its second period doubling, in the order of the perilune radius."),
    ("p4ho2", "L2", "Period-4 halo (P4HO2)", dict(parent="halo_L2", q=4, p=1, C=3.01590, side="b", sign=-1, n=160), 0.6,
     "Leaves the halo family of L2 where the period is multiplied by four, at a larger perilune radius than P4HO1."),
    ("p6ho1", "L2", "Period-6 halo (P6HO1)", dict(parent="halo_L2", q=6, p=1, C=3.03399, side="b", sign=-1), 0.75,
     "Leaves the halo family of L2 where the period is multiplied by six."),
    ("dragonfly", "L2", "Dragonfly", dict(jpl=("dragonfly", None, "N"), T=(5.4, 7.2), origin=("halo", "L2", 2, 3.02313, 2.7581)), 0.5,
     "A family of the JPL catalogue. Leaves the halo family of L2 at a period doubling."),
    ("p8v", "L3", "Period-8 vertical (P8V)", dict(parent="vert_L3", q=8, p=1, C=-1.28954, side="a", sign=1), 0.97,
     "Leaves the vertical family of L3 where the period is multiplied by eight."),
    ("short4", "L4", "Short-period", dict(jpl=("short", 4, None)), 0.25,
     "Planar orbits about L4 that approach the linear motion of the shorter period at the libration point."),
    ("long4", "L4", "Long-period", dict(jpl=("longp", 4, None)), 0.3,
     "Planar orbits about L4 that approach the linear motion of the longer period at the libration point."),
    ("vertical4", "L4", "Vertical", dict(jpl=("vertical", 4, None)), 0.35,
     "Emanates from L4 perpendicular to the plane of the primaries."),
    ("axial4", "L4", "Axial (W4)", dict(jpl=("axial", 4, None)), 0.45,
     "Axial in the JPL catalogue, W4 in Doedel et al. (2007). Connects the vertical family of L4 to the halo family of L1."),
    ("dpo", MOON, "Distant prograde (DPO)", dict(jpl=("dpo", None, None), T=(0.6, 99)), 0.45,
     "Planar prograde orbits about the Moon."),
    ("lpo_east", MOON, "Low prograde, eastern (LoPO)", dict(jpl=("lpo", None, "E")), 0.5,
     "Planar prograde orbits about the Moon, eastern branch of the JPL catalogue."),
    ("lpo_west", MOON, "Low prograde, western (LoPO)", dict(jpl=("lpo", None, "W"), T=(0.5, 99)), 0.4,
     "Planar prograde orbits about the Moon, western branch of the JPL catalogue."),
    ("p6dro", MOON, "Period-6 DRO (P6DRO)", dict(parent="dro", q=6, p=1, C=3.02344, side="b", sign=1), 0.95,
     "Leaves the distant retrograde orbits where the period is multiplied by six."),
    ("p7dro", MOON, "Period-7 DRO (P7DRO)", dict(parent="dro", q=7, p=1, C=3.04985, side="b", sign=1), 0.95,
     "Leaves the distant retrograde orbits where the period is multiplied by seven."),
    ("p8dro", MOON, "Period-8 DRO (P8DRO)", dict(parent="dro", q=8, p=1, C=3.07336, side="a", sign=1), 0.95,
     "Leaves the distant retrograde orbits where the period is multiplied by eight."),
    ("quasihalo", "L2", "Quasi-halo", dict(torus="halo", L="L2"), 1.0,
     "Quasi-periodic orbits on tori about a halo orbit of L2."),
    ("lissajous1", "L1", "Lissajous", dict(torus="vertical", L="L1"), 1.0,
     "Quasi-periodic orbits on tori about a vertical orbit of L1."),
    ("lissajous2", "L2", "Lissajous", dict(torus="vertical", L="L2"), 1.0,
     "Quasi-periodic orbits on tori about a vertical orbit of L2."),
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


def branch(parent, q, p, C, side, sign, n=70):
    """Members of the family that leaves `parent` at Jacobi constant C with q times its period, and the orbit it leaves."""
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
    if not r.converged or np.linalg.norm(r.x - X) > 0.01:     # a distant solution belongs to another family
        raise RuntimeError(f"{parent} {q}:{p}: the first step on the branch did not converge")
    mem = continuation(lambda Y: cr3bp._sym_residual(M, Y, sym), r.x, n=n, ds=3e-3, ds_max=0.03, direction=sign * out).members
    return [(_start(Y, sym), 2 * Y[3]) for Y in mem], po


# ------------------------------------------------------------------ JPL
def catalogue(query, T):
    fam = cr3bp.from_catalogue(M, "earth-moon", query[0], libr=query[1], branch=query[2])
    rows = [o for o in fam.orbits if T[0] <= o.period <= T[1]]
    rows = rows[::max(1, len(rows) // 400)]
    # the catalogue lists the members by Jacobi constant, which has extrema along a family: follow the curve in (C, T) instead
    P = np.array([[float(o.catalogue["jacobi"]), o.period] for o in rows])
    P = (P - P.min(0)) / np.ptp(P, axis=0)
    left, k, order = np.ones(len(rows), bool), 0, []
    while left.any():
        left[k] = False
        order.append(rows[k])
        k = int(np.argmin(np.where(left, np.linalg.norm(P - P[k], axis=1), np.inf)))
    out = []
    for o in order:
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
    h = propagate(M, x, 0.0, po.period / 2).xf
    if max(np.abs(x[1:4]).max(), np.abs(h[1:4]).max()) < 1e-9 and h[0] < x[0]:
        x = np.array([h[0], 0.0, 0.0, 0.0, h[4], abs(h[5])])    # of the two crossings of the x axis the one at the smaller x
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
    key, point, name, how, show, note = entry
    out = dict(key=key, point=point, name=name, note=note, kind="periodic", source="computed with Halo")
    if "torus" in how:
        mem = torus(how["torus"], how["L"])
        out.update(kind="torus", turns=26)
        info = f"{len(mem)} tori"
    else:
        if "jpl" in how:
            raw = catalogue(how["jpl"], how.get("T", (0, 99)))
            out["source"] = "JPL three-body periodic orbit catalogue"
            if "origin" in how:
                kind, L, q, C, T = how["origin"]
                fam = parent_family(f"{kind}_{L}")
                po = fam.at_jacobi(C, seed_index=int(np.argmin(np.abs(fam.jacobi - C) + np.abs(fam.period - T))))
                out["origin"] = dict(family=kind, point=L, multiple=q, C=po.jacobi, T=po.period)
        else:
            raw, po = branch(**how)
            kind, _, L = how["parent"].partition("_")
            out["origin"] = dict(family={"vert": "vertical"}.get(kind, kind), point=L or MOON, multiple=how["q"], C=po.jacobi, T=po.period)
        mem, jump, left = check(raw)
        mem = [dict(x0=[float(v) for v in x], T=float(T)) for x, T in mem]
        C = [float(M.jacobi(np.array(q["x0"]))) for q in mem]
        info = (f"{len(mem)} members, {left} left out, largest step {jump:.3f}, C {C[0]:.4f} to {C[-1]:.4f}, T {mem[0]['T']:.3f} to {mem[-1]['T']:.3f}, "
                f"origin {out.get('origin')}")
    print(f"{key}: {info}", flush=True)
    return dict(out, show=round(show * (len(mem) - 1)), members=mem)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    todo = [e for e in ENTRIES if not a.only or e[0] in a.only]
    print(f"{len(todo)} of {len(ENTRIES)} families", flush=True)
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
