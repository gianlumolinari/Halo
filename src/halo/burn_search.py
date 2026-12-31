"""The cheapest burn that raises an orbit: a small trajectory optimisation with two answers to find, when and how much.

    from halo import burn_search as B
    p = B.Problem()                                  # the example of ESA's GODOT tutorial on burn epoch and delta-v
    p.delta_v(0.2)                                   # burn needed after 0.2 periods, along a fixed direction [km/s]
    p.search("descent", start=(0.35,))               # the steps of steepest descent from an initial guess

One impulsive burn takes the spacecraft from an orbit to one with a given semi-major axis. The semi-major axis after the
burn depends on the speed alone, so for every time and direction the size of the burn follows from an equation of second
degree. What is left is to choose the time, and the direction if it is free, so that the burn is smallest.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MU = 398600.4418
METHODS = {"descent": "Steepest descent", "newton": "Newton's method", "population": "Differential evolution"}


@dataclass
class Problem:
    a: float = 7000.0                             # first orbit: semi-major axis [km], eccentricity, angles [rad]
    e: float = 0.02
    i: float = np.radians(50.0)
    raan: float = 0.2
    argp: float = 0.3
    nu: float = 0.1                               # true anomaly at the time zero
    a_target: float = 7200.0                      # semi-major axis after the manoeuvre [km]
    free: bool = False                            # False: burn along `fixed`; True: any direction in the plane of the orbit
    fixed: tuple = (1.0, 0.0, 0.0)
    mu: float = MU
    dv_max: float = field(default=np.nan)         # not a limit: only for the pictures

    # ---- the first orbit
    @property
    def period(self) -> float:
        return 2 * np.pi * np.sqrt(self.a**3 / self.mu)

    @property
    def n_vars(self) -> int:
        return 2 if self.free else 1

    def axes(self):
        """Unit vectors to the closest point of the orbit and 90° ahead of it, in the orbit plane."""
        cO, sO, ci, si, co, so = np.cos(self.raan), np.sin(self.raan), np.cos(self.i), np.sin(self.i), np.cos(self.argp), np.sin(self.argp)
        return (np.array([cO * co - sO * so * ci, sO * co + cO * so * ci, so * si]),
                np.array([-cO * so - sO * co * ci, -sO * so + cO * co * ci, co * si]))

    def anomaly(self, tau):
        """Eccentric anomaly after `tau` periods, from Kepler's equation."""
        E0 = 2 * np.arctan(np.sqrt((1 - self.e) / (1 + self.e)) * np.tan(self.nu / 2))
        M = E0 - self.e * np.sin(E0) + 2 * np.pi * np.asarray(tau, float)
        E = M + self.e * np.sin(M)
        for _ in range(50):
            d = (E - self.e * np.sin(E) - M) / (1 - self.e * np.cos(E))
            E = E - d
            if np.max(np.abs(d)) < 1e-15:
                break
        return E

    def state(self, tau):
        """Position [km] and velocity [km/s] after `tau` periods, arrays (..., 3)."""
        E, (P, Q) = self.anomaly(tau)[..., None], self.axes()
        b, n = np.sqrt(1 - self.e**2), np.sqrt(self.mu / self.a**3)
        r = self.a * ((np.cos(E) - self.e) * P + b * np.sin(E) * Q)
        v = self.a * n / (1 - self.e * np.cos(E)) * (-np.sin(E) * P + b * np.cos(E) * Q)
        return r, v

    # ---- the burn
    def direction(self, r, v, alpha=0.0):
        """Unit vector of the burn. In the free case alpha [rad] is measured from the velocity, positive away from the Earth."""
        if not self.free:
            u = np.asarray(self.fixed, float)
            return np.broadcast_to(u / np.linalg.norm(u), np.shape(v))
        T = v / np.linalg.norm(v, axis=-1, keepdims=True)
        h = np.cross(r, v)
        N = np.cross(T, h / np.linalg.norm(h, axis=-1, keepdims=True))
        alpha = np.asarray(alpha, float)[..., None]
        return np.cos(alpha) * T + np.sin(alpha) * N

    def delta_v(self, tau, alpha=0.0):
        """Size of the burn [km/s], negative when it points against `direction`: the smaller root of |v + Δv u| = v₂."""
        tau, alpha = np.broadcast_arrays(np.asarray(tau, float), np.asarray(alpha, float))
        r, v = self.state(tau)
        u = self.direction(r, v, alpha)
        vu, v1 = np.sum(v * u, axis=-1), np.sum(v * v, axis=-1)
        v2 = self.mu * (2 / np.linalg.norm(r, axis=-1) - 1 / self.a_target)               # square of the speed needed
        root = np.sqrt(vu**2 + v2 - v1)
        dv = np.where(vu >= 0, (v2 - v1) / (vu + root), -(v2 - v1) / (root - vu))          # without loss of digits
        return dv[()] if dv.ndim == 0 else dv

    def cost(self, x):
        """|Δv| at x = (time in periods, angle in quarter turns); the last axis of x holds the variables."""
        x = np.asarray(x, float)
        return np.abs(self.delta_v(x[..., 0], x[..., 1] * np.pi / 2 if self.free else 0.0))

    def after(self, tau, alpha=0.0):
        """State after the manoeuvre and the manoeuvre vector."""
        r, v = self.state(tau)
        dv = self.delta_v(tau, alpha) * self.direction(r, v, alpha)
        return r, v + dv, dv

    # ---- the best answer
    def best(self):
        """The smallest burn of all: a fine grid over the time, then Newton's method; the angle is zero if it is free."""
        t = np.linspace(0, 1, 2001)
        x = np.column_stack([t, 0 * t]) if self.free else t[:, None]
        k = int(np.argmin(self.cost(x)))
        s = self.search("newton", x[k], steps=30)
        return s[-1]

    # ---- methods
    def slope(self, x, h=1e-5):
        """Gradient and matrix of second derivatives of the cost, from differences."""
        x = np.asarray(x, float)
        n = len(x)
        I = np.eye(n) * h  # noqa: E741
        f0 = float(self.cost(x))
        g = np.array([self.cost(x + d) - self.cost(x - d) for d in I]) / (2 * h)
        H = np.array([[(self.cost(x + p + q) - self.cost(x + p - q) - self.cost(x - p + q) + self.cost(x - p - q)) / (4 * h * h) for q in 10 * I] for p in 10 * I]) / 100
        return f0, g, H

    def search(self, method="descent", start=(0.35,), *, steps=40, tol=1e-6, seed=1, members=24):
        """The steps of a method from an initial guess: a list of dicts with x, cost and slope, for the population also all its members."""
        if method == "population":
            return self._evolve(steps, seed, members)
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        x = np.array(start, float)[: self.n_vars]
        out, step = [], 0.05
        for _ in range(steps + 1):
            f, g, H = self.slope(x)
            out.append(dict(x=x.copy(), cost=f, slope=float(np.linalg.norm(g)), members=None))
            if np.linalg.norm(g) < tol:
                break
            if method == "newton" and np.all(np.linalg.eigvalsh(H) > 0):
                d = -np.linalg.solve(H, g)
                t = 1.0
            else:                                          # downhill; Newton's method does it too where the cost is not a valley
                d = -g / np.linalg.norm(g)
                t = step
            size = np.linalg.norm(t * d)
            if size > 0.15:                                # no jumps across the orbit
                t *= 0.15 / size
            while self.cost(x + t * d) > f + 1e-4 * t * float(g @ d) and t > 1e-12:
                t /= 2
            if t <= 1e-12:
                break
            step = min(0.15, 2 * t) if method == "descent" or t != 1.0 else step
            x = self.inside(x + t * d)
        return out

    def inside(self, x):
        """The same burn with the time in [0, 1) and the angle between -90° and 90°."""
        x = np.array(x, float)
        x[..., 0] %= 1.0
        if self.free:
            x[..., 1] = (x[..., 1] + 1.0) % 2.0 - 1.0
        return x

    def _evolve(self, steps, seed, n):
        """Differential evolution: each member tries the sum of one member and the scaled difference of two others."""
        rng = np.random.default_rng(seed)
        X = rng.uniform(size=(n, self.n_vars))
        if self.free:
            X[:, 1] = 2 * X[:, 1] - 1
        F = self.cost(X)
        out = []
        for k in range(steps + 1):
            j = int(np.argmin(F))
            out.append(dict(x=X[j].copy(), cost=float(F[j]), slope=np.nan, members=X.copy()))
            if np.ptp(F) < 1e-9 or k == steps:
                break
            idx = np.array([rng.choice(np.delete(np.arange(n), m), 3, replace=False) for m in range(n)])
            trial = X[idx[:, 0]] + 0.6 * (X[idx[:, 1]] - X[idx[:, 2]])
            keep = rng.uniform(size=X.shape) > 0.9
            keep[np.arange(n), rng.integers(self.n_vars, size=n)] = False
            trial = self.inside(np.where(keep, X, trial))
            f = self.cost(trial)
            X, F = np.where((f <= F)[:, None], trial, X), np.minimum(f, F)
        return out
