"""Population-based global optimisers with vectorised fitness, plus local polish.

Any problem exposing `bounds() -> (lb, ub)` and `fitness(X) -> f` (X is
(npop, ndim), f is (npop,)) can use them; the fitness is one batched Fortran
call per generation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OptResult:
    x: np.ndarray
    f: float
    nfev: int
    history: list = field(default_factory=list)     # best f per generation
    population: np.ndarray | None = None
    fitness: np.ndarray | None = None


def _donors(rng, pop, k=3):
    """k distinct donor indices per individual, excluding the individual."""
    r = rng.random((pop, pop))
    np.fill_diagonal(r, np.inf)
    return np.argpartition(r, k, axis=1)[:, :k]


def _clip_reflect(X, lb, ub, rng):
    bad = (X < lb) | (X > ub)
    if bad.any():
        R = lb + rng.random(X.shape) * (ub - lb)
        X = np.where(bad, R, X)
    return X


def de(fun, lb, ub, pop=40, gens=500, F=0.7, CR=0.9, seed=None, x0=None, tol=0.0, callback=None):
    """Differential evolution, rand/1/bin."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    D = lb.size
    X = lb + rng.random((pop, D)) * (ub - lb)
    if x0 is not None:
        X[: len(np.atleast_2d(x0))] = np.atleast_2d(x0)
    f = fun(X)
    hist, nfev = [float(f.min())], pop
    for _ in range(gens):
        idx = _donors(rng, pop)
        V = X[idx[:, 0]] + F * (X[idx[:, 1]] - X[idx[:, 2]])
        mask = rng.random((pop, D)) < CR
        mask[np.arange(pop), rng.integers(0, D, pop)] = True
        U = _clip_reflect(np.where(mask, V, X), lb, ub, rng)
        fu = fun(U)
        nfev += pop
        better = fu <= f
        X[better], f[better] = U[better], fu[better]
        hist.append(float(f.min()))
        if tol and np.ptp(f) < tol:
            break
        if callback is not None and callback(len(hist) - 1, hist[-1]):
            break
    i = int(np.argmin(f))
    return OptResult(X[i].copy(), float(f[i]), nfev, hist, X, f)


def jde(fun, lb, ub, pop=40, gens=500, seed=None, x0=None, tau1=0.1, tau2=0.1, variant="rand/1",
        tol=0.0, callback=None):
    """Self-adaptive DE (Brest et al. 2006): F and CR evolve per individual.
    variant 'rand/1' or 'best/1' (faster convergence on smooth landscapes)."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    D = lb.size
    X = lb + rng.random((pop, D)) * (ub - lb)
    if x0 is not None:
        X[: len(np.atleast_2d(x0))] = np.atleast_2d(x0)
    Fi = np.full(pop, 0.5)
    CRi = np.full(pop, 0.9)
    f = fun(X)
    hist, nfev = [float(f.min())], pop
    for _ in range(gens):
        Fn = np.where(rng.random(pop) < tau1, 0.1 + 0.9 * rng.random(pop), Fi)
        CRn = np.where(rng.random(pop) < tau2, rng.random(pop), CRi)
        idx = _donors(rng, pop)
        base = X[idx[:, 0]] if variant == "rand/1" else np.tile(X[np.argmin(f)], (pop, 1))
        V = base + Fn[:, None] * (X[idx[:, 1]] - X[idx[:, 2]])
        mask = rng.random((pop, D)) < CRn[:, None]
        mask[np.arange(pop), rng.integers(0, D, pop)] = True
        U = _clip_reflect(np.where(mask, V, X), lb, ub, rng)
        fu = fun(U)
        nfev += pop
        better = fu <= f
        X[better], f[better] = U[better], fu[better]
        Fi[better], CRi[better] = Fn[better], CRn[better]
        hist.append(float(f.min()))
        if tol and np.ptp(f) < tol:
            break
        if callback is not None and callback(len(hist) - 1, hist[-1]):
            break
    i = int(np.argmin(f))
    return OptResult(X[i].copy(), float(f[i]), nfev, hist, X, f)


def pso(fun, lb, ub, pop=40, gens=500, w=0.7298, c1=1.49618, c2=1.49618, seed=None, callback=None):
    """Particle swarm with constriction coefficients."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    D = lb.size
    X = lb + rng.random((pop, D)) * (ub - lb)
    V = (rng.random((pop, D)) - 0.5) * (ub - lb) * 0.2
    f = fun(X)
    P, fp = X.copy(), f.copy()
    g = int(np.argmin(fp))
    hist, nfev = [float(fp[g])], pop
    vmax = 0.5 * (ub - lb)
    for _ in range(gens):
        r1, r2 = rng.random((pop, D)), rng.random((pop, D))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (P[g] - X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        f = fun(X)
        nfev += pop
        b = f < fp
        P[b], fp[b] = X[b], f[b]
        g = int(np.argmin(fp))
        hist.append(float(fp[g]))
        if callback is not None and callback(len(hist) - 1, hist[-1]):
            break
    return OptResult(P[g].copy(), float(fp[g]), nfev, hist, P, fp)


def cmaes(fun, lb, ub, x0=None, sigma0=0.3, pop=None, gens=500, seed=None, tol=1e-12):
    """(mu/mu_w, lambda)-CMA-ES in normalised [0, 1] coordinates (Hansen's
    tutorial algorithm), bounds handled by clipping."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    D = lb.size
    lam = pop or 4 + int(3 * np.log(D))
    mu = lam // 2
    wts = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    wts /= wts.sum()
    mueff = 1 / np.sum(wts**2)
    cc = (4 + mueff / D) / (D + 4 + 2 * mueff / D)
    cs = (mueff + 2) / (D + mueff + 5)
    c1 = 2 / ((D + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((D + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (D + 1)) - 1) + cs
    chiN = np.sqrt(D) * (1 - 1 / (4 * D) + 1 / (21 * D * D))
    m = rng.random(D) if x0 is None else (np.asarray(x0) - lb) / (ub - lb)
    sigma = sigma0
    pc, ps = np.zeros(D), np.zeros(D)
    Cm = np.eye(D)
    B, Dd = np.eye(D), np.ones(D)
    hist, nfev = [], 0
    best_x, best_f = None, np.inf
    for g in range(gens):
        Z = rng.standard_normal((lam, D))
        Y = Z @ (B * Dd).T
        Xn = np.clip(m + sigma * Y, 0, 1)
        f = fun(lb + Xn * (ub - lb))
        nfev += lam
        order = np.argsort(f)
        if f[order[0]] < best_f:
            best_f, best_x = float(f[order[0]]), lb + Xn[order[0]] * (ub - lb)
        hist.append(best_f)
        Ysel = (Xn[order[:mu]] - m) / sigma
        yw = wts @ Ysel
        m = m + sigma * yw
        invsq = B @ np.diag(1 / Dd) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsq @ yw
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chiN < 1.4 + 2 / (D + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        Cm = ((1 - c1 - cmu) * Cm + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * Cm)
              + cmu * (Ysel.T * wts) @ Ysel)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        Cm = np.triu(Cm) + np.triu(Cm, 1).T
        ev, B = np.linalg.eigh(Cm)
        Dd = np.sqrt(np.maximum(ev, 1e-30))
        if sigma * Dd.max() < tol:
            break
    return OptResult(best_x, best_f, nfev, hist)


def polish(fun, x, lb, ub, method="L-BFGS-B", maxiter=500, eps=1e-8):
    """Local refinement of a single candidate (finite-difference gradients)."""
    from scipy.optimize import minimize
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    scale = ub - lb

    def f1(z):
        return float(fun((lb + z * scale)[None, :])[0])

    z0 = (np.asarray(x, float) - lb) / scale
    r = minimize(f1, z0, method=method, bounds=[(0, 1)] * len(lb),
                 options=dict(maxiter=maxiter, eps=eps) if method == "L-BFGS-B" else dict(maxiter=maxiter))
    return OptResult(lb + r.x * scale, float(r.fun), int(r.nfev))


# ------------------------------------------------------------ several searches side by side
def jde_many(fun, lb, ub, runs, pop=40, gens=500, seed=0, tau=0.1, slices=1, step=None, who=None):
    """`runs` independent populations of `jde`, evaluated together so that all cores have work.

    slices: population k only looks at slice k mod `slices` of the first variable (the launch date), so that no part of
    the launch window is left out. step(share done, best cost so far) is called after each generation. With `who`, a number
    for each population, the cost is called as fun(X, k) with the number k of each row. Returns the best point of each
    population and its cost."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    D, L = lb.size, ub - lb
    cut = (np.arange(runs) % slices)[:, None]

    def place(Z):                                              # unit box -> variables, each population in its slice
        Z = Z.copy()
        Z[..., 0] = (cut + Z[..., 0]) / slices
        return lb + Z * L

    def ev(Z):
        return _finite(_call(fun, place(Z).reshape(-1, D), who, pop)).reshape(runs, pop)
    X = rng.random((runs, pop, D))
    f = ev(X)
    Fi, CRi = np.full((runs, pop), 0.5), np.full((runs, pop), 0.9)
    r, c = np.arange(runs)[:, None], np.arange(pop)[None, :]
    for g in range(gens):
        Fn = np.where(rng.random(Fi.shape) < tau, 0.1 + 0.9 * rng.random(Fi.shape), Fi)
        CRn = np.where(rng.random(Fi.shape) < tau, rng.random(Fi.shape), CRi)
        order = np.argsort(rng.random((runs, pop)), axis=1)    # three donors that differ from the member and each other
        a, b, d = (np.empty((runs, pop), int) for _ in range(3))
        for donor, shift in zip((a, b, d), rng.choice(np.arange(1, pop), 3, replace=False)):
            donor[r, order] = np.roll(order, shift, axis=1)
        V = X[r, a] + Fn[..., None] * (X[r, b] - X[r, d])
        mask = rng.random(V.shape) < CRn[..., None]
        mask[r, c, rng.integers(0, D, (runs, pop))] = True
        U = np.where(mask, V, X)
        U = np.where(U < 0, -U, np.where(U > 1, 2.0 - U, U))
        U = np.where((U < 0) | (U > 1), rng.random(U.shape), U)
        fu = ev(U)
        better = fu <= f
        X[better], f[better], Fi[better], CRi[better] = U[better], fu[better], Fn[better], CRn[better]
        if step is not None:
            step((g + 1) / gens, float(f.min()))
    i = f.argmin(axis=1)
    return place(X[np.arange(runs), i][:, None])[:, 0], f[np.arange(runs), i]


def _call(fun, X, who, times):
    """The cost of the rows of X; where each row belongs to one of several problems, their numbers go with them."""
    return fun(X) if who is None else fun(X, np.repeat(who, times))


def _finite(f):
    return np.nan_to_num(np.asarray(f, float), nan=1e9, posinf=1e9)


def descend(fun, X, lb, ub, iters=60, h=1e-7, tol=1e-7, who=None):
    """Local minimum near each row of X: BFGS in the box, all rows at once. Gradients are finite differences, and ten step
    lengths are tried together in place of a line search. `who`: see `jde_many`. Returns (points, costs)."""
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    L = ub - lb
    Z = np.clip((np.atleast_2d(X) - lb) / L, 0.0, 1.0)
    n, D = Z.shape
    eye, steps = np.eye(D), 3.0 ** -np.arange(-1.0, 9.0)

    def ev(Q, rows):
        return _finite(_call(fun, lb + Q.reshape(-1, D) * L, None if who is None else who[rows], Q.shape[1])).reshape(len(Q), -1)

    def grad(z, fz, rows):
        s = np.where(z + h <= 1.0, h, -h)
        Q = np.repeat(z[:, None], D, axis=1)
        Q[:, np.arange(D), np.arange(D)] += s
        return (ev(Q, rows) - fz[:, None]) / s

    def first(g, size):                                        # inverse Hessian that makes the first step `size` long
        return eye * (size / np.maximum(np.abs(g).max(axis=1), 1e-12))[:, None, None]
    f = ev(Z[:, None], np.arange(n))[:, 0]
    G = grad(Z, f, np.arange(n))
    H = first(G, 0.02)
    act, slow = np.arange(n), np.zeros(n, int)
    for _ in range(iters):
        z, g = Z[act], G[act]
        gf = np.where(((z <= 0.0) & (g > 0.0)) | ((z >= 1.0) & (g < 0.0)), 0.0, g)       # variables held at a bound
        d = np.where(gf == 0.0, 0.0, -np.einsum("cij,cj->ci", H[act], gf))
        up = np.einsum("ci,ci->c", d, gf) >= 0.0
        if up.any():
            H[act[up]] = first(gf[up], 0.02)
            d[up] = -np.einsum("cij,cj->ci", H[act[up]], gf[up])
        Q = np.clip(z[:, None] + steps[None, :, None] * d[:, None], 0.0, 1.0)
        q = ev(Q, act)
        row, j = np.arange(len(act)), q.argmin(axis=1)
        ok = q[row, j] < f[act]
        zn, fn = np.where(ok[:, None], Q[row, j], z), np.where(ok, q[row, j], f[act])
        gn = grad(zn, fn, act)
        s, y = zn - z, gn - g
        sy = np.einsum("ci,ci->c", s, y)
        k = np.flatnonzero(ok & (sy > 1e-14))
        if len(k):                                             # BFGS update of the inverse Hessian
            Hk, sk, yk, rho = H[act[k]], s[k], y[k], 1.0 / sy[k]
            Hy = np.einsum("cij,cj->ci", Hk, yk)
            both = np.einsum("ci,cj->cij", Hy, sk)
            Hk = Hk + ((1.0 + rho * np.einsum("ci,ci->c", yk, Hy)) * rho)[:, None, None] * np.einsum("ci,cj->cij", sk, sk) \
                - rho[:, None, None] * (both + both.transpose(0, 2, 1))
            H[act[k]] = Hk
        if (~ok).any():
            H[act[~ok]] = first(gn[~ok], 0.001)
        slow[act] = np.where(f[act] - fn < tol * np.maximum(1.0, np.abs(fn)), slow[act] + 1, 0)
        Z[act], f[act], G[act] = zn, fn, gn
        act = act[slow[act] < 2]
        if not len(act):
            break
    return lb + Z * L, f


def basin_hopping(fun, X, f, lb, ub, hops=60, tries=4, seed=0, sizes=(0.003, 0.2), step=None, who=None):
    """Monotonic basin hopping from each row of X (Wales and Doye 1997): jump away from the best point known, slide down
    into the nearest minimum with `descend`, and stay there only if it is cheaper. Each hop makes `tries` jumps; a jump
    changes some of the variables, by Cauchy-distributed amounts, mostly small and now and then large."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    L = ub - lb
    X, f = np.array(X, float), np.array(f, float)
    n, D = X.shape
    m, row = n * tries, np.arange(n)
    for k in range(hops):
        size = np.exp(rng.uniform(*np.log(sizes), (m, 1)))
        which = rng.random((m, D)) < rng.uniform(1.0 / D, 1.0, (m, 1))
        which[np.arange(m), rng.integers(0, D, m)] = True
        Y = np.repeat((X - lb) / L, tries, axis=0) + which * np.clip(size * rng.standard_cauchy((m, D)), -1.0, 1.0)
        Y = np.where((Y < 0.0) | (Y > 1.0), rng.random((m, D)), Y)
        Y, g = descend(fun, lb + Y * L, lb, ub, iters=40, who=None if who is None else np.repeat(who, tries))
        g = g.reshape(n, tries)
        j = g.argmin(axis=1)
        better = g[row, j] < f - 1e-9
        X[better], f[better] = Y.reshape(n, tries, D)[row, j][better], g[row, j][better]
        if step is not None:
            step((k + 1) / hops, float(f.min()))
    return X, f


@dataclass
class SearchResult:
    x: np.ndarray            # the best point
    f: float                 # its cost
    runs: np.ndarray         # cost reached by each independent search, cheapest first
    points: np.ndarray       # every minimum kept, cheapest first
    costs: np.ndarray

    def agree(self, within=0.01) -> int:
        """How many of the independent searches ended within `within` of the best cost."""
        return int(np.sum(self.runs <= self.f + within))


def search(fun, lb, ub, runs=4, starts=6, gens=1200, hops=60, pop=None, seed=0, step=None):
    """Global search of a cost with many minima, repeated `runs` times independently.

    Each search evolves `starts` populations (`jde_many`), each in its own slice of the first variable, takes their best
    points down to the nearest minimum (`descend`), and improves first all of them and then the best two by basin hopping.
    Searches that end at the same cost are a good sign and no proof: all of them can miss a narrow valley.
    """
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    short = max(1, hops // 3) if hops else 0
    say = (lambda a, b: (lambda s, f: step(a + (b - a) * s, f))) if step is not None else (lambda a, b: None)
    X, f = jde_many(fun, lb, ub, runs * starts, pop or max(30, 8 * lb.size), gens, seed, slices=starts, step=say(0.0, 0.45))
    X, f = descend(fun, X, lb, ub)
    if short:
        X, f = basin_hopping(fun, X, f, lb, ub, short, tries=2, seed=seed + 1, step=say(0.45, 0.7))
        keep = (np.argsort(f.reshape(runs, starts), axis=1)[:, :2] + np.arange(runs)[:, None] * starts)
        Y, g = basin_hopping(fun, X[keep.ravel()], f[keep.ravel()], lb, ub, hops, seed=seed + 2, step=say(0.7, 1.0))
        X[keep.ravel()], f[keep.ravel()] = Y, g
    each = np.sort(f.reshape(runs, starts).min(axis=1))
    o = np.argsort(f, kind="stable")
    return SearchResult(X[o[0]].copy(), float(f[o[0]]), each, X[o], f[o])


def search_each(fun, lb, ub, starts=6, gens=1200, hops=60, pop=None, seed=0, step=None, share=False):
    """`search` once for each of several problems that have the same variables, all together, so that all cores have work.

    lb, ub: one row for each problem. fun(X, k) is the cost of the rows of X, which belong to the problems k. step(share done)
    is called on the way. With `share`, for problems with the same bounds, each one also starts from the points found for the
    others. Returns (best points, costs), one row for each problem."""
    lb, ub = np.atleast_2d(np.asarray(lb, float)), np.atleast_2d(np.asarray(ub, float))
    n, D = lb.shape
    zero, one, who, row = np.zeros(D), np.ones(D), np.repeat(np.arange(n), starts), np.arange(n)[:, None]
    unit = lambda Z, k: fun(lb[k] + Z * (ub[k] - lb[k]), k)                                                     # noqa: E731
    say = (lambda a, b: (lambda s, f: step(a + (b - a) * s))) if step is not None else (lambda a, b: None)
    short = max(1, hops // 3) if hops else 0

    def exchange(Z, f):                                        # the worst start of a problem makes room for a better point of another
        k, j = np.repeat(np.arange(n), len(Z)), np.tile(np.arange(len(Z)), n)
        g = _finite(unit(Z[j], k)).reshape(n, -1)
        best, worst = g.argmin(axis=1), f.reshape(n, starts).argmax(axis=1) + np.arange(n) * starts
        new = g.min(axis=1) < f.reshape(n, starts).min(axis=1) - 1e-9
        Z, f = Z.copy(), f.copy()
        Y = Z[best]
        Z[worst[new]], f[worst[new]] = Y[new], g.min(axis=1)[new]
        return Z, f
    Z, f = jde_many(unit, zero, one, n * starts, pop or max(30, 8 * D), gens, seed, slices=starts, step=say(0.0, 0.45), who=who)
    Z, f = descend(unit, Z, zero, one, who=who)
    if short:
        Z, f = basin_hopping(unit, Z, f, zero, one, short, tries=2, seed=seed + 1, step=say(0.45, 0.7), who=who)
        Z, f = exchange(Z, f) if share else (Z, f)
        keep = (np.argsort(f.reshape(n, starts), axis=1)[:, :2] + row * starts).ravel()
        Z[keep], f[keep] = basin_hopping(unit, Z[keep], f[keep], zero, one, hops, seed=seed + 2, step=say(0.7, 1.0), who=who[keep])
    if share:
        for _ in range(2):
            Z, f = descend(unit, exchange(Z, f)[0], zero, one, who=who)
        Z, f = exchange(Z, f)
    best = f.reshape(n, starts).argmin(axis=1) + np.arange(n) * starts
    return lb + Z[best] * (ub - lb), f[best]


def optimise(problem, algo="jde", pop=None, gens=1000, restarts=1, seed=0, polish_best=True, **kw):
    """Run `algo` with restarts on problem.fitness; polish the best locally."""
    lb, ub = problem.bounds()
    algos = dict(de=de, jde=jde, pso=pso, cmaes=cmaes)
    best = None
    total = 0
    for r in range(restarts):
        s = None if seed is None else seed + r
        if algo == "cmaes":
            res = cmaes(problem.fitness, lb, ub, gens=gens, seed=s, pop=pop, **kw)
        else:
            res = algos[algo](problem.fitness, lb, ub, pop=pop or max(20, 10 * len(lb)), gens=gens, seed=s, **kw)
        total += res.nfev
        if best is None or res.f < best.f:
            best = res
    if polish_best:
        p = polish(problem.fitness, best.x, lb, ub)
        total += p.nfev
        if p.f < best.f:
            best = OptResult(p.x, p.f, total, best.history, best.population, best.fitness)
    best.nfev = total
    return best
