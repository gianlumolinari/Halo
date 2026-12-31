"""Natural spatial heteroclinic connection between Earth-Moon L1 and L2
quasi-halo tori at C = 3.10.

1. L1/L2 halos at C = 3.10 and their Delta-v-patched connection (209 m/s).
2. Tori of that energy (Jacobi + amplitude condition, T free), continued by
   pseudo-arclength (N = 25, resampled to N = 45 at 12,000 km); members with
   invariance error > 1e-8 (resonance zones) are skipped.
3. Minimum-Delta-v position-continuous connection between the torus
   manifolds, started at the halo connection's phases, then continued in the
   two torus sizes: by default greedily (grow both, L1 only or L2 only,
   whichever keeps the branch with the lowest Delta-v) until the patched
   Delta-v is below 10 mm/s; with --target KA KB, toward the given sizes.
   Crossings are tracked by time and the hyperbolic bundles are oriented by
   the previous member. The greedy descent stops near 0.1 m/s (about 24,948 /
   18,400 km).
3b. With --follow KB, the valley of near-natural connections is followed
   from there: the L2 torus steps member by member toward KB and the L1
   member with the lowest patched Delta-v is re-picked at each step.
   Along the valley the Delta-v is a few mm/s or less for several L1 members,
   so round-off decides which one is picked. With --follow 21591 the stored
   connection was found at 21,446 / 21,591 km; another run ended at 24,948 /
   21,646 km, with the same transfer time to 0.01 days.
4. At Delta-v ~ 0, the full (y, z, vy, vz) match by least squares; the result
   is compared with the stored fixture (sizes, patch state, transfer time).

Without options the script rebuilds the stored connection
(tests/data/torus_connection_c310.npz) in a few seconds and writes
torus_connection.png. --search does the steps above: about 50 minutes the first
time; the torus families and the greedy end state are cached under
~/.cache/halo, so reruns with --follow take about 20 minutes. --fixture also
overwrites the stored connection.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from halo import cr3bp, tori
from halo.models import CR3BP
from halo.propagate import propagate, section

EM = CR3BP.system("earth-moon")
C = 3.10
ROOT = Path(__file__).resolve().parents[1]
MOON = (1 - EM.mu, 0, 0)
SA = section(0, 1 - EM.mu, 1, terminal=1)        # L1 unstable branch, forward, x increasing
SB = section(0, 1 - EM.mu, -1, terminal=1)       # L2 stable branch, backward (physical x increasing)
FIXTURE = ROOT / "tests" / "data" / "torus_connection_c310.npz"
GREEDY = Path.home() / ".cache" / "halo" / "torus_greedy_c310.npz"     # end of the greedy stage (reruns)


def family_cached(po, name):
    """family(po), stored under ~/.cache/halo (members' U, T, rho) so that reruns skip the continuation."""
    path = Path.home() / ".cache" / "halo" / f"torus_family_c310_{name}.npz"
    if path.exists():
        d = np.load(path)
        fam = [tori.InvariantCircle(EM, d[f"U{k}"], float(d["T"][k]), float(d["rho"][k])) for k in range(len(d["T"]))]
        return fam, np.array([m.amplitude * EM.lstar for m in fam])
    fam, amps = family(po)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, T=np.array([m.T for m in fam]), rho=np.array([m.rho for m in fam]),
             **{f"U{k}": m.U for k, m in enumerate(fam)})
    return fam, amps


def family(po):
    c0 = tori.torus_family(po, list(np.geomspace(1e-4, 1.2e-3, 10)), N=25, fix_T=False,
                           condition="jacobi+amplitude", C=C)[-1]
    f1 = tori.torus_continuation(c0, n=400, ds=2e-3, ds_max=0.02, amplitude_max=12000 / EM.lstar)
    c = f1[-1]
    U = tori._interp(c.N, c.U, 2 * np.pi * np.arange(45) / 45)
    c2 = tori.solve_circle(EM, U, c.T, c.rho, C=C, fix_T=False, condition="jacobi+amplitude")
    f2 = tori.torus_continuation(c2, n=500, ds=2e-3, ds_max=0.02, amplitude_max=0.09)
    fam = [m for m in f1 + f2 if m.invariance_error() < 1e-8]
    return fam, np.array([m.amplitude * EM.lstar for m in fam])


def main(write_fixture=False, target=None, follow_kb=None):
    pa = cr3bp.halo_family(EM, "L1", n=40).at_jacobi(C)
    pb = cr3bp.halo_family(EM, "L2", branch="S", n=40).at_jacobi(C)
    Wu = cr3bp.manifold_toward(pa, stable=False, point=MOON, events=[section(0, 1 - EM.mu, 0, terminal=1)], n=300,
                               eps_km=30, t_max=8)
    Ws = cr3bp.manifold_toward(pb, stable=True, point=MOON, events=[section(0, 1 - EM.mu, 0, terminal=1)], n=300,
                               eps_km=30, t_max=8)
    hc = min([c for c in cr3bp.heteroclinic(Wu, Ws, planar=False) if c.converged], key=lambda c: c.dv)
    print(f"halo connection: {hc.dv * 1e3:.1f} m/s")
    fa, aa = family_cached(pa, "L1")
    fb, ab = family_cached(pb, "L2")
    W = {"a": None, "b": None}

    def solve(ka, kb, p0, tn, natural=False):
        ca, cb = fa[int(np.argmin(abs(aa - ka)))], fb[int(np.argmin(abs(ab - kb)))]
        ma = tori.torus_manifold(ca, stable=False, eps=1e-4, n_theta=4, n_s=2, events=[SA], t_max=12.0, W_ref=W["a"])
        mb = tori.torus_manifold(cb, stable=True, eps=1e-4, n_theta=4, n_s=2, events=[SB], t_max=12.0, W_ref=W["b"])
        r = tori.patched_connection(ma, mb, p0, [SA], t_max=12.0, events_b=[SB], t_near=tn, natural=natural)
        for _ in range(4):        # polish near-converged solutions
            if not natural and 1e-3 < r["gap"] * EM.lstar < 50 and np.isfinite(r["dv"]):
                r = tori.patched_connection(ma, mb, r["p"], [SA], t_max=12.0, events_b=[SB],
                                            t_near=(r["t_a"], r["t_b"]))
        r.update(ka=ca.amplitude * EM.lstar, kb=cb.amplitude * EM.lstar, ca=ca, cb=cb, ma=ma, mb=mb,
                 dv_ms=r["dv"] * EM.vstar * 1e3)
        return r

    r = solve(1200, 1200, [0.0, hc.tau_a / pa.period, 0.0, hc.tau_b / pb.period], None)
    W["a"], W["b"] = r["ma"].W, r["mb"].W
    st = r
    print(f"{st['ka']:.0f}/{st['kb']:.0f} km: {st['dv_ms']:.2f} m/s")
    step = 300.0
    if follow_kb is not None and GREEDY.exists():
        step = 0.0                                            # greedy stage cached
    while (target is not None or st["dv_ms"] > 0.01) and step >= 5:
        best = None
        moves = ((step, step), (step, 0.0), (0.0, step))
        if target is not None:          # march toward the given sizes, lowest Delta-v move first
            ra, rb = max(target[0] - st["ka"], 0.0), max(target[1] - st["kb"], 0.0)
            moves = [m for m in ((min(step, ra), min(step, rb)), (min(step, ra), 0.0), (0.0, min(step, rb)))
                     if m != (0.0, 0.0)]
            if not moves:
                break
        for da, db in moves:
            r = solve(st["ka"] + da, st["kb"] + db, st["p"], (st["t_a"], st["t_b"]))
            # small increases are accepted while Delta-v is large (to pass bumps), none near zero;
            # toward a target, any increase is accepted
            ok = (r["gap"] * EM.lstar < 1e-2 and np.isfinite(r["dv_ms"])
                  and (target is not None or r["dv_ms"] < st["dv_ms"] + min(5.0, 0.25 * st["dv_ms"]))
                  and abs(r["t_a"] - st["t_a"]) < 0.5 and abs(r["t_b"] - st["t_b"]) < 0.5
                  and (r["ka"], r["kb"]) != (st["ka"], st["kb"]))
            if ok and (best is None or r["dv_ms"] < best["dv_ms"]):
                best = r
        if best is None:
            step /= 2
            continue
        st = best
        W["a"], W["b"] = st["ma"].W, st["mb"].W
        step = min(step * 1.3, 1200.0)
        print(f"{st['ka']:.0f}/{st['kb']:.0f} km: {st['dv_ms']:.3f} m/s")
    if follow_kb is not None and not GREEDY.exists():
        np.savez(GREEDY, ka=st["ka"], kb=st["kb"], p=st["p"], t=np.array([st["t_a"], st["t_b"]]), Wa=W["a"], Wb=W["b"])
    if follow_kb is not None:
        if GREEDY.exists():                                   # resume after the greedy descent
            g = np.load(GREEDY)
            W["a"], W["b"] = g["Wa"], g["Wb"]
            st = solve(float(g["ka"]), float(g["kb"]), g["p"], tuple(g["t"]))
            print(f"greedy end from cache: {st['ka']:.0f}/{st['kb']:.0f} km: {st['dv_ms']:.3f} m/s")
        st = follow(st, follow_kb, solve, W, aa, ab)
    rn = solve(st["ka"], st["kb"], st["p"], (st["t_a"], st["t_b"]), natural=True)
    if rn["dv_ms"] > 1e-3 and follow_kb is not None:      # natural match along the followed valley's last members
        print(f"natural at the end of the valley: {rn['dv_ms']:.4f} m/s")
    print(f"natural: {rn['dv_ms'] * 1e3:.3f} mm/s, gap {rn['gap'] * EM.lstar * 1e6:.1f} mm")
    if rn["dv_ms"] > 1e-3:
        raise SystemExit("no natural connection at the last sizes (the traces do not intersect yet); nothing written")
    ca, cb, ma, mb = rn["ca"], rn["cb"], rn["ma"], rn["mb"]
    compare_with_fixture(rn)
    if write_fixture:
        np.savez(FIXTURE, Ua=ca.U, Ta=ca.T, rhoa=ca.rho, Ub=cb.U, Tb=cb.T,
                 rhob=cb.rho, Wa=ma.W, Wb=mb.W, p=rn["p"], t=np.array([rn["t_a"], rn["t_b"]]), C=C)
    figure(ca, cb, ma, mb, rn)


def follow(st, kb_goal, solve, W, aa, ab):
    """Stage 2: follow the valley of (nearly) natural connections in the two
    torus sizes. Each step moves the L2 torus to the next member of its family
    (skipping up to three members if needed) and picks, among the six L1
    members nearest the current one, the lowest patched Delta-v that keeps the
    branch (crossing times within 0.5 TU, gap below 1 cm). Ends at the L2
    member nearest kb_goal."""
    import time
    ob, oa = np.argsort(ab), np.argsort(aa)
    sb, sa = ab[ob], aa[oa]
    while st["kb"] < kb_goal - 1.0:
        jb = int(np.searchsorted(sb, st["kb"] + 1.0))
        ia = int(np.argmin(abs(sa - st["ka"])))
        best, t0 = None, time.perf_counter()
        for skip in range(4):
            if jb + skip >= len(sb) or sb[jb + skip] > kb_goal + 60.0:
                break
            for ja in range(max(ia - 4, 0), min(ia + 2, len(sa))):
                r = solve(sa[ja], sb[jb + skip], st["p"], (st["t_a"], st["t_b"]))
                ok = (r["gap"] * EM.lstar < 1e-2 and np.isfinite(r["dv_ms"])
                      and abs(r["t_a"] - st["t_a"]) < 0.5 and abs(r["t_b"] - st["t_b"]) < 0.5)
                if ok and (best is None or r["dv_ms"] < best["dv_ms"]):
                    best = r
                if not ok:
                    print(f"   rejected {r['ka']:.0f}/{r['kb']:.0f}: gap {r['gap'] * EM.lstar:.1e} km, dv {r['dv_ms']:.3f}, "
                          f"dt {r['t_a'] - st['t_a']:+.2f}/{r['t_b'] - st['t_b']:+.2f}")
            if best is not None and best["dv_ms"] <= max(1.0, 3.0 * st["dv_ms"] + 0.3):
                break
            best = None
        if best is None:
            print(f"follow stopped at {st['ka']:.0f}/{st['kb']:.0f} km: no L2 member ahead keeps the branch")
            break
        st = best
        W["a"], W["b"] = st["ma"].W, st["mb"].W
        print(f"follow: {st['ka']:.0f}/{st['kb']:.0f} km: {st['dv_ms']:.3f} m/s ({time.perf_counter() - t0:.0f} s)")
    return st


def compare_with_fixture(rn):
    """The connection found here against the stored one (sizes, Delta-v, gap,
    the patch state of the L1 side)."""
    if not FIXTURE.exists():
        return
    d = np.load(FIXTURE)
    ca = tori.InvariantCircle(EM, d["Ua"], float(d["Ta"]), float(d["rhoa"]))
    cb = tori.InvariantCircle(EM, d["Ub"], float(d["Tb"]), float(d["rhob"]))
    ma = tori.torus_manifold(ca, stable=False, eps=1e-4, n_theta=4, n_s=2, events=[SA], t_max=12.0, W_ref=d["Wa"])
    xs = ma.seeds(np.array([d["p"][0]]), np.array([d["p"][1]]))[0]
    xf = propagate(EM, xs, 0.0, float(d["t"][0])).xf
    xa = rn["ma"].seeds(np.array([rn["p"][0]]), np.array([rn["p"][1]]))[0]
    xn = propagate(EM, xa, 0.0, rn["t_a"]).xf
    print(f"fixture: tori {ca.amplitude * EM.lstar:.0f} / {cb.amplitude * EM.lstar:.0f} km; here "
          f"{rn['ca'].amplitude * EM.lstar:.0f} / {rn['cb'].amplitude * EM.lstar:.0f} km; patch state difference "
          f"{np.linalg.norm(xn[:3] - xf[:3]) * EM.lstar:.1f} km, {np.linalg.norm(xn[3:] - xf[3:]) * EM.vstar * 1e3:.2f} m/s; "
          f"transfer {(rn['t_a'] - rn['t_b']) * EM.tstar / 86400:.2f} d against "
          f"{(float(d['t'][0]) - float(d['t'][1])) * EM.tstar / 86400:.2f} d")


def from_fixture():
    """Rebuild the stored connection (tests/data) and solve the natural match again."""
    d = np.load(FIXTURE)
    ca = tori.InvariantCircle(EM, d["Ua"], float(d["Ta"]), float(d["rhoa"]))
    cb = tori.InvariantCircle(EM, d["Ub"], float(d["Tb"]), float(d["rhob"]))
    ma = tori.torus_manifold(ca, stable=False, eps=1e-4, n_theta=4, n_s=2, events=[SA], t_max=12.0, W_ref=d["Wa"])
    mb = tori.torus_manifold(cb, stable=True, eps=1e-4, n_theta=4, n_s=2, events=[SB], t_max=12.0, W_ref=d["Wb"])
    rn = tori.patched_connection(ma, mb, d["p"], [SA], t_max=12.0, events_b=[SB], t_near=tuple(d["t"]), natural=True)
    print(f"natural: {rn['dv'] * EM.vstar * 1e6:.3f} mm/s, gap {rn['gap'] * EM.lstar * 1e6:.1f} mm")
    figure(ca, cb, ma, mb, rn)


def figure(ca, cb, ma, mb, rn):
    """The connection (L1 side forward, L2 side backward to the patch) and the two tori."""
    xa = ma.seeds(np.array([rn["p"][0]]), np.array([rn["p"][1]]))[0]
    xb = mb.seeds(np.array([rn["p"][2]]), np.array([rn["p"][3]]))[0]
    ta = np.linspace(0, rn["t_a"], 600)
    tb = np.linspace(0, rn["t_b"], 600)
    A = propagate(EM, xa, 0.0, rn["t_a"], t_eval=ta).x
    B = propagate(EM, xb, 0.0, rn["t_b"], t_eval=tb).x
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for k, (i, j, lab) in enumerate(((0, 1, "y"), (0, 2, "z"))):
        for c, col in ((ca, "tab:blue"), (cb, "tab:green")):
            S = c.surface(20, 40)
            for row in S[::2]:
                ax[k].plot(row[:, i], row[:, j], color=col, lw=0.3, alpha=0.4)
        ax[k].plot(A[:, i], A[:, j], "tab:red", lw=1.5, label="L1 unstable side")
        ax[k].plot(B[:, i], B[:, j], "tab:purple", lw=1.5, label="L2 stable side")
        ax[k].plot(*np.array(MOON)[[i, j]], "ko", ms=4)
        ax[k].set_xlabel("x [LU]")
        ax[k].set_ylabel(f"{lab} [LU]")
        ax[k].set_aspect("equal")
    ax[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Natural L1-L2 quasi-halo connection, Earth-Moon C = {C:.2f} "
                 f"(tori {ca.amplitude * EM.lstar:.0f} / {cb.amplitude * EM.lstar:.0f} km)")
    fig.tight_layout()
    fig.savefig("torus_connection.png", dpi=130)
    print("wrote torus_connection.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true", help="also overwrite the test fixture")
    ap.add_argument("--target", type=float, nargs=2, metavar=("KA", "KB"),
                    help="march the torus sizes (km) to these values instead of the greedy Delta-v descent")
    ap.add_argument("--follow", type=float, metavar="KB", default=None,
                    help="after the greedy descent, follow the near-natural connections to this L2 torus size (km); "
                         "21591 ends near the size of the stored connection")
    ap.add_argument("--search", action="store_true", help="search the connection from the start (about 50 minutes)")
    a = ap.parse_args()
    if a.search or a.fixture or a.target or a.follow:
        main(a.fixture, a.target, a.follow)
    else:
        from_fixture()
