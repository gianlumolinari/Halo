"""Comet 39P/Oterma: its passages from outside Jupiter's orbit to the inside (1937) and back (1963), real and in the three-body problem.

`real(years)` is the path computed by JPL (Horizons), put into the frame that turns with the Sun and Jupiter.
`three_body(years)` is one trajectory of the circular restricted three-body problem that stays close to it. Its
state at `EPOCH` was fitted by tools/fit_oterma.py.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import constants as C
from . import spice
from .mission_kernels import cubic, cubic_rate, load_mission_kernel
from .models import CR3BP

JUPITER = "JUPITER_BARYCENTER"
YEAR = 365.25 * C.DAY
SPAN = (1912.0, 1986.0)


def et_of(year):
    """TDB seconds past J2000 of a decimal (Julian) year."""
    return (np.asarray(year, float) - 2000.0) * YEAR


def date_of(year) -> str:
    """A decimal year as year and month."""
    return spice.et2utc(float(et_of(year)), "C", 0)[:8]


@lru_cache(maxsize=1)
def model() -> CR3BP:
    return CR3BP.system("sun-jupiter")


def _heliocentric(year):
    p = load_mission_kernel("oterma").phases[0]
    et = np.atleast_1d(et_of(year))
    t, r, v = p.states
    return et, np.c_[cubic(t, r, v, et), cubic_rate(t, r, v, et)], spice.state(JUPITER, et, "SUN", "ECLIPJ2000").reshape(-1, 6)


def to_rotating(X, J, mu):
    """Heliocentric states X [km, km/s] in units of the Sun-Jupiter problem, with the distance and the turning rate of
    Jupiter's state J at the same date. Then Jupiter is always at (1 - mu, 0, 0), although its real distance changes."""
    R, V = J[:, :3], J[:, 3:]
    L = np.linalg.norm(R, axis=1)[:, None]
    h = np.cross(R, V)
    w = h / L**2
    x, z = R / L, h / np.linalg.norm(h, axis=1)[:, None]
    Q = np.stack([x, np.cross(z, x), z], axis=1)
    rate = np.einsum("ij,ij->i", R, V)[:, None] / L                     # change of the distance
    r = np.einsum("nij,nj->ni", Q, X[:, :3]) / L
    v = np.einsum("nij,nj->ni", Q, X[:, 3:] - np.cross(w, X[:, :3]) - rate / L * X[:, :3]) / (L * np.linalg.norm(w, axis=1)[:, None])
    r[:, 0] -= mu
    return np.c_[r, v]


def real(year):
    """States of the comet in the rotating frame, in the units of the three-body problem."""
    _, X, J = _heliocentric(year)
    return to_rotating(X, J, model().mu)


@lru_cache(maxsize=1)
def fit() -> dict:
    return json.loads((Path(__file__).parent / "data" / "oterma.json").read_text(encoding="utf-8"))


def three_body(year, x0=None, epoch=None):
    """States of the three-body trajectory at these years."""
    from .propagate import propagate
    m, y = model(), np.atleast_1d(np.asarray(year, float))
    x0 = np.asarray(fit()["x0"] if x0 is None else x0, float)
    tau = et_of(y) / m.tstar - et_of(fit()["epoch"] if epoch is None else epoch) / m.tstar
    out = np.empty((len(y), 6))
    for side in (tau < 0, tau >= 0):
        if side.any():
            k = np.argsort(np.abs(tau[side]))
            t = tau[side][k]
            tr = propagate(m, x0, 0.0, float(t[-1]) if t[-1] != 0 else 1e-9, t_eval=t)
            back = np.empty((len(k), 6))
            back[k] = tr.x
            out[side] = back
    return out


def period_ratio(x):
    """Period of the orbit about the Sun divided by that of Jupiter, from rotating states: P/P_J = a^(3/2) with the
    distance of Jupiter as unit (and the mass of the Sun, 1 - mu, instead of the total). Infinite when the orbit is open."""
    mu = model().mu
    x = np.atleast_2d(x)
    r = x[:, :3] + [mu, 0.0, 0.0]
    v = x[:, 3:] + np.c_[-r[:, 1], r[:, 0], np.zeros(len(r))]
    a = 1.0 / (2.0 / np.linalg.norm(r, axis=1) - np.sum(v * v, axis=1) / (1.0 - mu))
    return np.where(a > 0, np.abs(a) ** 1.5 / np.sqrt(1.0 - mu), np.inf)


def real_period_ratio(year):
    """The same for the real comet, from its velocity about the Sun and the mean period of Jupiter."""
    _, X, _ = _heliocentric(year)
    a = 1.0 / (2.0 / np.linalg.norm(X[:, :3], axis=1) - np.sum(X[:, 3:] ** 2, axis=1) / C.GM["SUN"])
    return np.where(a > 0, np.sqrt(np.abs(a) ** 3 / C.GM["SUN"]) / model().tstar, np.inf)


def about_the_sun(year, x):
    """Rotating states seen from the Sun in axes that do not turn: positions in the ecliptic, in units of the Sun-Jupiter distance."""
    _, _, J = _heliocentric(year)
    h = np.cross(J[:, :3], J[:, 3:])
    e, z = J[:, :3] / np.linalg.norm(J[:, :3], axis=1)[:, None], h / np.linalg.norm(h, axis=1)[:, None]
    Q = np.stack([e, np.cross(z, e), z], axis=1)
    return np.einsum("nji,nj->ni", Q, np.asarray(x)[:, :3] + [model().mu, 0.0, 0.0])


@lru_cache(maxsize=1)
def gates():
    """The Lyapunov orbits about L1 and L2 with the Jacobi constant of `three_body`, and arcs of their tubes:
    dict L1, L2 -> dict(orbit (n, 6), stable [arcs], unstable [arcs]) on the side away from Jupiter."""
    from . import manifold_links as ML
    m, C_, out = model(), fit()["jacobi"], {}
    for L, realm in (("L1", "primary"), ("L2", "outside")):
        po = ML.lyapunov(m, L, C=C_)
        q = dict(orbit=po.states(241).x)
        for name, stable in (("stable", True), ("unstable", False)):
            W = _tube(po, stable, ML.branch_into(po, stable, realm))
            q[name] = W
        out[L] = q
    return out


def _tube(po, stable, branch, n=36, revolutions=3.0):
    from .cr3bp import manifold
    from .propagate import propagate
    W = manifold(po, stable=stable, branch=branch, n=n, eps_km=2e4, t_max=revolutions * po.period)
    return [propagate(po.model, s, 0.0, t, t_eval=np.linspace(0.0, t, 260)).x for s, t in zip(W.seeds, W.result.tf)]


def distance_to_jupiter(x):
    """In units of the distance between the Sun and Jupiter."""
    return np.linalg.norm(np.atleast_2d(x)[:, :3] - [1.0 - model().mu, 0.0, 0.0], axis=1)


def approaches(x, years, below=0.12):
    """[(year, distance)] of the close passages by Jupiter; distance in units of the Sun-Jupiter distance."""
    d = distance_to_jupiter(x)
    k = np.flatnonzero((d[1:-1] < d[:-2]) & (d[1:-1] <= d[2:]) & (d[1:-1] < below)) + 1
    return [(float(years[i]), float(d[i])) for i in k]


def summary() -> dict:
    """The numbers of the page: both passages, period ratios before, between and after, Jacobi constants."""
    m = model()
    y = np.arange(SPAN[0], SPAN[1], 0.01)
    out = dict(lagrange={L: float(m.jacobi(np.r_[p, 0, 0, 0])) for L, p in m.lagrange_points().items() if L in ("L1", "L2", "L3")})
    for name, x in (("real", real(y)), ("model", three_body(y))):
        P, C_ = real_period_ratio(y) if name == "real" else period_ratio(x), m.jacobi(x)
        near = sorted(sorted(approaches(x, y), key=lambda q: q[1])[:2])
        part = lambda a, b: float(np.median(P[(y >= a) & (y <= b)]))                                  # noqa: E731
        t1, t2 = near[0][0], near[1][0]
        out[name] = dict(passages=near, before=part(SPAN[0], t1 - 4), between=part(t1 + 3, t2 - 3), after=part(t2 + 4, SPAN[1]),
                         C=(float(C_.min()), float(np.median(C_)), float(C_.max())))
    au = np.linalg.norm(spice.state(JUPITER, et_of(np.array([q[0] for q in out["real"]["passages"]])), "SUN", "ECLIPJ2000").reshape(-1, 6)[:, :3], axis=1) / C.AU
    out["real"]["distance_au"] = [float(d * a) for (_, d), a in zip(out["real"]["passages"], au)]
    out["model"]["distance_au"] = [float(d * m.lstar / C.AU) for _, d in out["model"]["passages"]]
    gap = np.linalg.norm(real(y)[:, :3] - three_body(y)[:, :3], axis=1)
    out["gap"] = dict(rms=float(np.sqrt(np.mean(gap**2))), largest=float(gap.max()), year=float(y[gap.argmax()]))
    return out


def elements(year):
    """Real orbit about the Sun at one date, as the Tisserand parameter needs it: a in units of Jupiter's a, e, and the inclination to Jupiter's orbit [rad]."""
    _, X, J = _heliocentric(year)
    r, v, mu = X[0, :3], X[0, 3:], C.GM["SUN"]
    h, hj = np.cross(r, v), np.cross(J[0, :3], J[0, 3:])
    a = 1.0 / (2.0 / np.linalg.norm(r) - v @ v / mu)
    e = float(np.sqrt(max(0.0, 1.0 - h @ h / (mu * a))))
    i = float(np.arccos(np.clip(h @ hj / np.linalg.norm(h) / np.linalg.norm(hj), -1, 1)))
    a = float(a / model().lstar)
    return dict(a=a, e=e, i=i, T=1.0 / a + 2.0 * np.sqrt(a * (1.0 - e * e)) * np.cos(i))
