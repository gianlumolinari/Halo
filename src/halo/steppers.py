"""Fixed-step integrators, symplectic ones included, and their comparison with DOP853.

The motion of a light body near one or two heavy ones has the energy (Hamiltonian)

    H(q, p) = p^2/2 - w (x p_y - y p_x) - gm1/|q| - gm2/|q - (1, 0, 0)| + gm2 x,    p = dq/dt + w x q,

with body 1 at the origin. gm2 = w = 0: two bodies. gm1 = 1 - mu, gm2 = mu, w = 1: the circular restricted
three-body problem, moved by mu so that the larger body is at the origin; the Jacobi constant is C = -2 H + mu^2.
H is a sum of parts whose motion is known exactly, and a symplectic integrator applies these motions in turn.

Sources of the methods: Yoshida, Phys. Lett. A 150 (1990) 262 (orders 4 and 6, solution A); Kahan and Li, Math. Comp. 66
(1997) 1089 (order 8, 17 stages); Wisdom and Holman, Astron. J. 102 (1991) 1528; Hairer, Lubich and Wanner,
Geometric Numerical Integration (2006).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import _kernels as K
from .models import CR3BP, TwoBody

_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_Y6 = (0.784513610477560, 0.235573213359357, -1.17767998417887)
_KL8 = (0.13020248308889008087881763, 0.56116298177510838456196441, -0.38947496264484728640807860, 0.15884190655515560089621075,
        -0.39590389413323757733623154, 0.18453964097831570709183254, 0.25837438768632204729397911, 0.29501172360931029887096624)


def _mirror(half):
    return (*half, 1.0 - 2.0 * sum(half), *half[::-1])


@dataclass(frozen=True)
class Method:
    key: str
    name: str
    order: int
    symplectic: bool
    kernel: int                              # method number in md_fixed; 0: DOP853 with an adaptive step
    weights: tuple = (1.0,)

    @property
    def evaluations(self) -> int:
        """Of the force, per step."""
        return 4 if self.kernel == 4 else len(self.weights)


METHODS = {m.key: m for m in (
    Method("euler", "Euler", 1, False, 1),
    Method("symplectic_euler", "Symplectic Euler", 1, True, 2),
    Method("leapfrog", "Leapfrog (Störmer–Verlet)", 2, True, 3),
    Method("rk4", "Runge–Kutta 4", 4, False, 4),
    Method("yoshida4", "Yoshida 4", 4, True, 3, _mirror((_W1,))),
    Method("yoshida6", "Yoshida 6", 6, True, 3, _mirror(_Y6)),
    Method("kahan_li8", "Kahan–Li 8", 8, True, 3, _mirror(_KL8)),
    Method("wisdom_holman", "Wisdom–Holman", 2, True, 5),
    Method("dop853", "DOP853, adaptive", 8, False, 0),
)}


@dataclass(frozen=True)
class Problem:
    """x0 = (q, dq/dt) about body 1, in units in which the period of the problem is `period`."""
    name: str
    gm1: float
    gm2: float
    w: float
    x0: np.ndarray
    period: float
    system: str = ""

    def energy(self, x):
        x = np.atleast_2d(x)
        q, v = x[:, :3], x[:, 3:]
        p = v + self.w * np.c_[-q[:, 1], q[:, 0], np.zeros(len(q))]
        H = 0.5 * np.sum(p * p, 1) - self.w * (q[:, 0] * p[:, 1] - q[:, 1] * p[:, 0]) - self.gm1 / np.linalg.norm(q, axis=1)
        return H - (self.gm2 / np.linalg.norm(q - [1.0, 0, 0], axis=1) - self.gm2 * q[:, 0] if self.gm2 else 0.0)

    @property
    def model(self):
        return CR3BP.system(self.system) if self.system else TwoBody(self.gm1)

    def shift(self, x, sign=1.0):
        """To the coordinates of `model` (barycentre at the origin); sign = -1: back."""
        x = np.array(x, float)
        x[..., 0] -= sign * self.gm2
        return x


def kepler(e: float = 0.5) -> Problem:
    """An orbit with a = 1 and mu = 1, so its period is 2 pi. It starts at the closest point."""
    return Problem(f"Two bodies, e = {e:g}", 1.0, 0.0, 0.0, np.array([1 - e, 0, 0, 0, np.sqrt((1 + e) / (1 - e)), 0.0]), 2 * np.pi)


def three_body(system: str, x0, period: float, name: str) -> Problem:
    """A state of the CR3BP (barycentric, as everywhere in Halo)."""
    mu = CR3BP.system(system).mu
    x = np.array(x0, float)[:6]
    x[0] += mu
    return Problem(name, 1.0 - mu, mu, 1.0, x, float(period), system)


def hilda(e: float = 0.15) -> Problem:
    """An asteroid that goes round the Sun three times while Jupiter does so twice, like the Hilda group. It starts at its closest
    point to the Sun with Jupiter in the same direction, where the resonance keeps it safe from Jupiter."""
    mu, a = CR3BP.system("sun-jupiter").mu, (2.0 / 3.0) ** (2.0 / 3.0)
    q = a * (1.0 - e)
    v = np.sqrt((1.0 - mu) * (1.0 + e) / q)
    return Problem("Asteroid in the 3:2 resonance with Jupiter", 1.0 - mu, mu, 1.0, np.array([q, 0, 0, 0, v - q, 0.0]), 2 * np.pi * 2 / 3, "sun-jupiter")


def dro() -> Problem:
    from . import cr3bp
    o = cr3bp.dro_seed(CR3BP.system("earth-moon"))
    return three_body("earth-moon", o.x0, o.period, "Distant retrograde orbit about the Moon")


def halo_orbit() -> Problem:
    from . import manifold_links as ML
    m = CR3BP.system("earth-moon")
    o = ML.member(ML.family(m, "L2", "halo (south)"), 0.3)
    return three_body("earth-moon", o.x0, o.period, "Halo orbit about the Earth–Moon point L2")


PROBLEMS = {"kepler": kepler, "hilda": hilda, "dro": dro, "halo": halo_orbit}


@dataclass
class Run:
    method: Method
    revolutions: np.ndarray                  # at the stored states
    x: np.ndarray                            # (n, 6), as Problem.x0
    energy_error: np.ndarray                 # largest |H - H0| / |H0| since the state before
    evaluations: float                       # of the force, per revolution
    step: float                              # in revolutions; the mean one for DOP853
    seconds: float
    failed: bool = False


def run(problem: Problem, key: str | Method, revolutions: int = 100, evaluations: float = 500.0, records: int = 400, tol: float = 1e-12) -> Run:
    """Integrate over whole revolutions. `evaluations` of the force per revolution set the step, so that methods with
    several evaluations per step get a longer one. DOP853 ignores it and uses the tolerance `tol`."""
    m, h0 = METHODS[key] if isinstance(key, str) else key, float(problem.energy(problem.x0)[0])
    if m.kernel == 0:
        from .propagate import propagate
        t = np.linspace(0, revolutions * problem.period, min(records, 50 * revolutions) + 1)[1:]
        clock = time.perf_counter()
        s = propagate(problem.model, problem.shift(problem.x0), 0.0, float(t[-1]), t_eval=t, rtol=tol, atol=tol)
        clock = time.perf_counter() - clock
        x = problem.shift(s.x, -1.0)
        return Run(m, t[:len(x)] / problem.period, x, np.abs(problem.energy(x) - h0) / abs(h0), s.nfev / revolutions, 12.0 * revolutions / max(s.nfev, 1), clock, s.status < 0)
    n = max(1, round(evaluations / m.evaluations))                     # steps per revolution
    total = n * int(revolutions)
    every = max(1, total // records)
    while total % every:                                               # so that the last state is the one at the end
        every -= 1
    nrec = total // every
    clock = time.perf_counter()
    x, e, status = K.md_fixed_run(m.kernel, np.array(m.weights), problem.gm1, problem.gm2, problem.w, problem.x0, problem.period / n, every, nrec)
    clock = time.perf_counter() - clock
    x, e = x.T, e.copy()
    if status:
        good = np.flatnonzero(~x.any(axis=1))                           # the records after the failure are empty
        k = int(good[0]) if len(good) else nrec
        x, e = x[:k], e[:k]
    return Run(m, np.arange(1, len(x) + 1) * every / n, x, e / abs(h0), n * m.evaluations, 1.0 / n, clock, bool(status))


def reference(problem: Problem, revolutions):
    """States at these times (in revolutions): from Kepler's equation, or from Taylor series of high order for three bodies."""
    t = np.asarray(revolutions, float) * problem.period
    if problem.gm2 == 0.0:
        a = 1.0 / (2.0 / np.linalg.norm(problem.x0[:3]) - problem.x0[3:] @ problem.x0[3:] / problem.gm1)
        r0, v0 = problem.x0[:3], problem.x0[3:]
        r = np.linalg.norm(r0)
        n, s0 = np.sqrt(problem.gm1 / a**3), r0 @ v0 / np.sqrt(problem.gm1 * a)
        M = np.remainder(n * t + np.pi, 2 * np.pi) - np.pi              # whole revolutions change nothing
        E = M.copy()
        for _ in range(60):
            f = E - (1 - r / a) * np.sin(E) + s0 * (1 - np.cos(E)) - M
            E -= f / (1 - (1 - r / a) * np.cos(E) + s0 * np.sin(E))
        rr = a * (1 - (1 - r / a) * np.cos(E) + s0 * np.sin(E))
        F, G = 1 - a / r * (1 - np.cos(E)), (M / n) + (np.sin(E) - E) / n
        Fd, Gd = -np.sqrt(problem.gm1 * a) / (rr * r) * np.sin(E), 1 - a / rr * (1 - np.cos(E))
        return np.c_[F[:, None] * r0 + G[:, None] * v0, Fd[:, None] * r0 + Gd[:, None] * v0]
    from .propagate import propagate_taylor
    x, out, now = problem.shift(problem.x0), np.empty((len(t), 6)), 0.0
    for i, q in enumerate(t):
        if q > now:
            x, _ = propagate_taylor(problem.model, x, now, float(q), eps=1e-18)
            now = float(q)
        out[i] = x
    return problem.shift(out, -1.0)


def position_error(problem: Problem, r: Run, ref=None):
    """Distance from the reference at the stored states, in units of the size of the problem."""
    ref = reference(problem, r.revolutions) if ref is None else ref
    return np.linalg.norm(r.x[:, :3] - ref[:, :3], axis=1)


def precision(problem: Problem, key: str, revolutions: int = 20, costs=(60, 120, 250, 500, 1000, 2000, 4000)):
    """[(evaluations per revolution, largest position error in the last revolution)] for one method, from coarse to fine steps."""
    out = []
    settings = [dict(tol=t) for t in (1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13)] if METHODS[key].kernel == 0 else [dict(evaluations=c) for c in costs]
    for s in settings:
        r = run(problem, key, revolutions, records=10 * revolutions, **s)
        if not r.failed:
            k = r.revolutions > revolutions - 1
            out.append((r.evaluations, float(np.linalg.norm(r.x[k, :3] - reference(problem, r.revolutions[k])[:, :3], axis=1).max())))
    return out


def one_step(problem: Problem, key: str, x, h: float):
    """The state after one step of length h; the function to differentiate for the test of symplecticity."""
    m = METHODS[key]
    y, _, status = K.md_fixed_run(m.kernel, np.array(m.weights), problem.gm1, problem.gm2, problem.w, np.asarray(x, float), h, 1, 1)
    if status:
        raise RuntimeError("the step failed")
    return y[:, 0]
