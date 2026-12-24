"""Synodic frames of two bodies: from and to inertial axes on a date, and from one synodic frame to another.

    from halo import spice, synodic
    et = spice.utc2et("2028-03-01")
    synodic.convert([1.12, 0, 0.02, 0, 0.15, 0], et, "EM", "SE")          # Earth–Moon units in, Sun–Earth units out
    synodic.convert(x_km, et, "ECLIPJ2000/EARTH", "EM")                   # km and km/s in, Earth–Moon units out

A synodic frame has its origin at the barycentre of two bodies P1 and P2, x from P1 to P2, z along the angular momentum
of P2 about P1, and y = z cross x. With R, V, A the position, velocity and acceleration of P2 relative to P1 in inertial axes,

    x = R/L,  z = R x V/h,  y = z cross x,       L = |R|,  h = |R x V|
    omega = (L A.z/h, 0, h/L^2)                  angular velocity of the axes, components along x, y, z
    L' = V.x                                     rate of the distance

The unit of length is the distance L of the moment and the unit of time is 1/omega_z, so P1 and P2 stand still at
(-mu, 0, 0) and (1 - mu, 0, 0) although their real distance changes (rotating and pulsating axes). In the circular
problem A.z and L' are zero and L, h are constant; what remains is one turn about z at a constant rate.

Sources: D. A. Dei Tos and F. Topputo, Adv. Space Res. 59 (2017) 2117, eqs. (1), (2), (4); T. A. Pavlak, PhD thesis,
Purdue University (2013), eqs. (2.53)-(2.62), without the term A.z; W. S. Koon et al., Dynamical Systems, the
Three-Body Problem and Space Mission Design, eqs. (5.3.15)-(5.3.21), and K. K. Boudad, PhD thesis, Purdue University
(2022), eqs. (2.13)-(2.15), for two synodic frames on circular orbits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import spice


@dataclass(frozen=True)
class Frame:
    key: str
    name: str
    axes: str = ""                       # inertial frames: ECLIPJ2000 or J2000
    centre: str = ""                     # inertial frames: the body at the origin
    pair: tuple = ()                     # synodic frames: (P1, P2), SPICE names

    @property
    def synodic(self):
        return bool(self.pair)


FRAMES = {f.key: f for f in (
    Frame("ECLIPJ2000/EARTH", "ECLIPJ2000 at the Earth", "ECLIPJ2000", "EARTH"),
    Frame("ECLIPJ2000/SUN", "ECLIPJ2000 at the Sun", "ECLIPJ2000", "SUN"),
    Frame("J2000/EARTH", "J2000 at the Earth", "J2000", "EARTH"),
    Frame("J2000/SUN", "J2000 at the Sun", "J2000", "SUN"),
    Frame("EM", "Earth–Moon synodic", pair=("EARTH", "MOON")),
    Frame("SE", "Sun–Earth synodic", pair=("SUN", "EARTH_BARYCENTER")),
    Frame("SE*", "Sun–Earth alone, synodic", pair=("SUN", "EARTH")),
    Frame("SM", "Sun–Mars synodic", pair=("SUN", "MARS_BARYCENTER")),
    Frame("SJ", "Sun–Jupiter synodic", pair=("SUN", "JUPITER_BARYCENTER")),
)}


def frame(f) -> Frame:
    return f if isinstance(f, Frame) else FRAMES[f]


# ------------------------------------------------------------------ the axes of a pair
@dataclass
class Axes:
    """The synodic axes of one moment, from R, V [km, km/s] and A [km/s^2] of P2 relative to P1."""
    R: np.ndarray
    V: np.ndarray
    A: np.ndarray
    mu: float

    def __post_init__(self):
        self.R, self.V, self.A = (np.asarray(q, float) for q in (self.R, self.V, self.A))
        self.L = float(np.linalg.norm(self.R))
        self.h_vec = np.cross(self.R, self.V)
        self.h = float(np.linalg.norm(self.h_vec))
        x, z = self.R / self.L, self.h_vec / self.h
        self.C = np.array([x, np.cross(z, x), z])                      # rows: the new axes in inertial components
        self.omega = np.array([self.L * float(self.A @ z) / self.h, 0.0, self.h / self.L**2])
        self.Ldot = float(self.V @ x)
        self.tu = 1.0 / self.omega[2]                                  # unit of time [s]; the unit of length is L

    def turn(self, r, v):
        """Inertial position and velocity relative to the barycentre -> components along the turning axes [km, km/s]."""
        q = self.C @ np.asarray(r, float)
        return q, self.C @ np.asarray(v, float) - np.cross(self.omega, q)

    def turn_back(self, q, qdot):
        q = np.asarray(q, float)
        return self.C.T @ q, self.C.T @ (np.asarray(qdot, float) + np.cross(self.omega, q))

    def scale(self, q, qdot):
        """km and km/s along the turning axes -> units of the frame."""
        return q / self.L, self.tu * (qdot / self.L - self.Ldot * q / self.L**2)

    def scale_back(self, x, xp):
        x = np.asarray(x, float)
        return self.L * x, self.L / self.tu * np.asarray(xp, float) + self.Ldot * x


def pair_state(f, et, axes="ECLIPJ2000", step=60.0):
    """(R, V, A) of P2 relative to P1. SPICE gives R and V; A is the central difference of V over +- step seconds."""
    p1, p2 = frame(f).pair
    s = spice.state(p2, et, p1, axes)
    A = (spice.state(p2, et + step, p1, axes)[3:] - spice.state(p2, et - step, p1, axes)[3:]) / (2.0 * step)
    return s[:3], s[3:], A


def pair_mu(f) -> float:
    g1, g2 = (spice.gm(q) for q in frame(f).pair)
    return g2 / (g1 + g2)


def axes_of(f, et, axes="ECLIPJ2000") -> Axes:
    return Axes(*pair_state(f, et, axes), pair_mu(f))


# ------------------------------------------------------------------ one state
@dataclass
class Conversion:
    """Every intermediate number of a conversion. Positions in km and velocities in km/s unless a name says units."""
    old: Frame
    new: Frame
    et: float
    axes: str                            # the inertial axes in between
    centre: str                          # their origin
    state: np.ndarray                    # what goes in
    a: Axes | None = None                # axes of the old frame, if synodic
    b: Axes | None = None                # axes of the new frame, if synodic
    qa: tuple | None = None              # old frame: along the turning axes
    ra: tuple | None = None              # relative to the barycentre of the old pair, inertial axes
    first_a: np.ndarray | None = None    # state of P1 of the old pair relative to the centre
    x: np.ndarray | None = None          # inertial state relative to the centre
    first_b: np.ndarray | None = None    # state of P1 of the new pair relative to the centre
    rb: tuple | None = None              # relative to the barycentre of the new pair, inertial axes
    qb: tuple | None = None              # new frame: along the turning axes
    result: np.ndarray | None = None     # what comes out
    C: np.ndarray | None = None          # direction cosine matrix from the old to the new axes


def conversion(state, et, old, new) -> Conversion:
    old, new, state = frame(old), frame(new), np.asarray(state, float)
    et = float(et)
    # inertial axes in between: those of the inertial frame that takes part, if there is one
    between = old if not old.synodic else new if not new.synodic else Frame("", "", "ECLIPJ2000", new.pair[0])
    c = Conversion(old, new, et, between.axes, between.centre, state)
    zero = np.zeros(6)
    at = lambda body: zero if body == c.centre else spice.state(body, et, c.centre, c.axes)  # noqa: E731
    Ca = Cb = np.eye(3)
    if old.synodic:
        c.a = axes_of(old, et, c.axes)
        c.qa = c.a.scale_back(state[:3], state[3:])
        c.ra = c.a.turn_back(*c.qa)
        c.first_a = at(old.pair[0])
        c.x = c.first_a + c.a.mu * np.r_[c.a.R, c.a.V] + np.r_[c.ra]
        Ca = c.a.C
    else:
        c.x = state
    if new.synodic:
        c.b = axes_of(new, et, c.axes)
        c.first_b = at(new.pair[0])
        d = c.x - c.first_b - c.b.mu * np.r_[c.b.R, c.b.V]
        c.rb = d[:3], d[3:]
        c.qb = c.b.turn(*c.rb)
        c.result = np.r_[c.b.scale(*c.qb)]
        Cb = c.b.C
    elif old.synodic:
        c.result = c.x
    else:                                                              # both inertial: other axes, other origin
        c.first_b = at(new.centre)
        Cb = spice.xform(c.axes, new.axes, et)[:3, :3]
        d = c.x - c.first_b
        c.rb = d[:3], d[3:]
        c.result = np.r_[Cb @ d[:3], Cb @ d[3:]]
    c.C = Cb @ Ca.T
    return c


def convert(state, et, old, new) -> np.ndarray:
    """One state in another frame. Synodic frames: units of the pair; inertial frames: km and km/s."""
    return conversion(state, et, old, new).result


def _axes_many(f, et, axes, step=60.0):
    """R, V, the matrices, rates and units of the synodic axes at many moments."""
    p1, p2 = f.pair
    s = spice.state(p2, et, p1, axes)
    A = (spice.state(p2, et + step, p1, axes)[:, 3:] - spice.state(p2, et - step, p1, axes)[:, 3:]) / (2.0 * step)
    R, V = s[:, :3], s[:, 3:]
    L = np.linalg.norm(R, axis=1)
    H = np.cross(R, V)
    h = np.linalg.norm(H, axis=1)
    x, z = R / L[:, None], H / h[:, None]
    M = np.stack([x, np.cross(z, x), z], axis=1)
    w = np.stack([L * np.einsum("ij,ij->i", A, z) / h, np.zeros(len(L)), h / L**2], axis=1)
    return s, M, w, L[:, None], np.einsum("ij,ij->i", V, x)[:, None], (1.0 / w[:, 2])[:, None]


class Turned:
    """The angle by which a pair has turned since et0, tau(t) = integral of omega_z dt, and its inverse. In a synodic frame this is the
    time in units of the frame when the unit 1/omega_z changes; on a circular orbit it is (t - et0)/T*."""

    def __init__(self, f, et0, et1, per_turn=800):
        from scipy.interpolate import CubicSpline
        f = frame(f)
        p1, p2 = f.pair
        s = spice.state(p2, float(et0), p1)
        L = np.linalg.norm(s[:3])
        turn = 2 * np.pi * L**2 / np.linalg.norm(np.cross(s[:3], s[3:]))          # about one revolution [s]
        a, b = min(et0, et1), max(et0, et1)
        t = np.linspace(a - 0.01 * turn, b + 0.01 * turn, max(12, int(np.ceil((b - a) / turn * per_turn)) + 12))
        s = spice.state(p2, t, p1)
        w = np.linalg.norm(np.cross(s[:, :3], s[:, 3:]), axis=1) / np.einsum("ij,ij->i", s[:, :3], s[:, :3])
        self.et0, self.a = float(et0), float(a)
        self.w = CubicSpline(t - a, w)
        self.W = self.w.antiderivative()
        self.zero = float(self.W(et0 - a))

    def angle(self, et):
        return self.W(np.asarray(et, float) - self.a) - self.zero

    def time(self, tau):
        """The moment at which the pair has turned by tau [rad]."""
        t = self.et0 + np.asarray(tau, float) / float(self.w(self.et0 - self.a))
        for _ in range(12):
            d = (self.angle(t) - tau) / self.w(t - self.a)
            t = t - d
            if np.max(np.abs(d), initial=0.0) < 1e-6:
                break
        return t


def convert_many(states, et, old, new) -> np.ndarray:
    """`convert` for the states (n, 6) at the times et (n,), all at once."""
    old, new = frame(old), frame(new)
    X, et = np.atleast_2d(np.asarray(states, float))[:, :6], np.atleast_1d(np.asarray(et, float))
    if old == new or not len(X):
        return X.copy()
    between = old if not old.synodic else new if not new.synodic else Frame("", "", "ECLIPJ2000", new.pair[0])
    axes, centre = between.axes, between.centre
    at = lambda body: np.zeros_like(X) if body == centre else spice.state(body, et, centre, axes)  # noqa: E731
    if old.synodic:
        s, M, w, L, Ld, tu = _axes_many(old, et, axes)
        q = L * X[:, :3]
        qd = L / tu * X[:, 3:] + Ld * X[:, :3]
        X = at(old.pair[0]) + pair_mu(old) * s + np.hstack([np.einsum("nji,nj->ni", M, q), np.einsum("nji,nj->ni", M, qd + np.cross(w, q))])
    if new.synodic:
        s, M, w, L, Ld, tu = _axes_many(new, et, axes)
        d = X - at(new.pair[0]) - pair_mu(new) * s
        q = np.einsum("nij,nj->ni", M, d[:, :3])
        qd = np.einsum("nij,nj->ni", M, d[:, 3:]) - np.cross(w, q)
        return np.hstack([q / L, tu * (qd / L - Ld * q / L**2)])
    if new.centre != centre or new.axes != axes:
        B = spice.xform(axes, new.axes, 0.0)[:3, :3]                    # both do not turn
        d = X - at(new.centre)
        return np.hstack([d[:, :3] @ B.T, d[:, 3:] @ B.T])
    return X


# ------------------------------------------------------------------ two circular, coplanar orbits
@dataclass(frozen=True)
class Circular:
    """From the synodic frame of a small pair (Earth–Moon) to that of the large pair (Sun–Earth), whose second body is the
    barycentre of the small pair. All orbits are circular and in one plane. theta: angle of the small pair's x-axis,
    measured from the large pair's x-axis [rad]."""
    l1: float                            # small pair: distance [km]
    t1: float                            # small pair: 1/mean motion [s]
    mu2: float                           # large pair: mass ratio
    l2: float
    t2: float

    @property
    def k(self):
        return self.l1 / self.l2

    @property
    def g(self):
        return self.t2 / self.t1

    @staticmethod
    def _turn(theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def forward(self, state, theta):
        state = np.asarray(state, float)
        p = self._turn(theta) @ state[:3]
        w = self._turn(theta) @ state[3:]
        spin = (self.g - 1.0) * np.array([-p[1], p[0], 0.0])           # the two frames turn at different rates
        return np.r_[self.k * p + [1.0 - self.mu2, 0.0, 0.0], self.k * (self.g * w + spin)]

    def back(self, state, theta):
        state = np.asarray(state, float)
        p = (state[:3] - [1.0 - self.mu2, 0.0, 0.0]) / self.k
        w = (state[3:] / self.k - (self.g - 1.0) * np.array([-p[1], p[0], 0.0])) / self.g
        return np.r_[self._turn(theta).T @ p, self._turn(theta).T @ w]


def circular(small="earth-moon", large="sun-earth") -> Circular:
    from .models import CR3BP
    a, b = CR3BP.system(small), CR3BP.system(large)
    return Circular(a.lstar, a.tstar, b.mu, b.lstar, b.tstar)
