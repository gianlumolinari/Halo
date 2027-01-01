"""Gravity fields in spherical harmonics, for low orbits.

    field = GravityField.from_file("eigen-6s.gfc", degree=8, body="EARTH", et_ref=et0)
    model = EphemerisNBody(center="EARTH", bodies=("MOON", "SUN"), et_ref=et0, gm={...}, gravity_field=field)

The coefficients are fully normalised, as in ICGEM (.gfc) and GMAT (.cof) files. The acceleration and its gradient come from
Pines' formulation, which has no singularity at the poles (Pines, AIAA J. 11 (1973) 1508; Lundberg and Schutz, J. Guid.
Control Dyn. 11 (1988) 31), in fortran/md_gravity.f90. The body turns at a constant rate about a fixed axis; tides, precession
and the motion of the pole are left out. For the Earth and Mars the axes are right to 3e-6 rad after ten days, for the Moon,
which rocks a little, to 1e-3 rad. The field is that of the central body.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import _kernels as K


_FLOAT = re.compile(r"[-+]?\d*\.\d*(?:[EeDd][-+]?\d+)?")


def _number(s: str) -> float:
    return float(s.replace("D", "E").replace("d", "e"))


def read_field(path, degree: int | None = None, order: int | None = None) -> dict:
    """An ICGEM (.gfc) or GMAT (.cof) file up to this degree and order: dict(name, mu [km^3/s^2], radius [km], C, S)."""
    path, rows, name, mu, radius = Path(path), [], Path(path).stem, None, None
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            w = line.split()
            if not w:
                continue
            key = w[0].lower()
            if key == "modelname" and len(w) > 1:
                name = w[1]
            elif key == "earth_gravity_constant":
                mu = _number(w[1]) * 1e-9
            elif key == "radius":
                radius = _number(w[1]) * 1e-3
            elif key == "norm" and w[1].lower() != "fully_normalized":
                raise ValueError(f"{path.name}: the coefficients are {w[1]}; Halo reads fully normalised ones")
            elif key.startswith("potfield"):
                mu, radius = (_number(q) * k for q, k in zip(_FLOAT.findall(line[14:])[:2], (1e-9, 1e-3)))
            elif key in ("gfc", "gfct") or key.startswith("recoef"):
                if key[0] == "g":
                    n, m, values = int(w[1]), int(w[2]), w[3:5]
                else:                                                          # fixed columns: two numbers may touch
                    n, m, values = int(line[8:11]), int(line[11:14]), _FLOAT.findall(line[14:])
                if (degree is None or n <= degree) and (order is None or m <= order):
                    rows.append((n, m, _number(values[0]), _number(values[1]) if len(values) > 1 and m else 0.0))
    if not rows or not mu or not radius:
        raise ValueError(f"{path.name} is not a gravity field that Halo can read (.gfc or .cof)")
    N = max(2, max(r[0] for r in rows))
    C, S = np.zeros((N + 1, N + 1)), np.zeros((N + 1, N + 1))
    for n, m, c, s in rows:
        C[n, m], S[n, m] = c, s
    return dict(name=name, mu=mu, radius=radius, C=C, S=S)


def pole_axes(pole) -> np.ndarray:
    """Matrix from inertial axes to axes with z along the pole and x along the node of the equator on the inertial xy plane."""
    k = np.asarray(pole, float) / np.linalg.norm(pole)
    if np.hypot(k[0], k[1]) < 1e-14:
        return np.eye(3) if k[2] > 0 else np.diag([1.0, -1.0, -1.0])
    x = np.array([-k[1], k[0], 0.0]) / np.hypot(k[0], k[1])
    return np.vstack([x, np.cross(k, x), k])


def rotation(body: str, et_ref: float, frame: str = "J2000"):
    """(matrix to the axes of the pole, angle of the prime meridian at et_ref [rad], its rate [rad/s]) from `halo.earth.body_fixed`.
    The body-fixed axes at et_ref + t are Rz(angle + rate t) after the matrix."""
    from .earth import body_fixed
    dt = 60.0
    R0, R1 = body_fixed(body, float(et_ref) + np.array([0.0, dt]), frame)
    Q = pole_axes(R0[2])
    w0, w1 = (float(np.arctan2(Rz[0, 1], Rz[0, 0])) for Rz in (R0 @ Q.T, R1 @ Q.T))
    return Q, w0, float(np.angle(np.exp(1j * (w1 - w0)))) / dt


@dataclass
class GravityField:
    name: str
    mu: float                       # km^3/s^2
    radius: float                   # km, reference radius of the coefficients
    C: np.ndarray                   # C[n, m], fully normalised
    S: np.ndarray
    rpole: np.ndarray = field(default_factory=lambda: np.eye(3))        # inertial axes to the axes of the pole
    w0: float = 0.0                 # rad, prime meridian at et_ref of the model
    wdot: float = 0.0               # rad/s
    slot: int = 1                   # 1 to 8: place in the Fortran table; models used at the same time need different ones

    def __post_init__(self):
        if self.slot not in range(1, 9):
            raise ValueError(f"slot must be from 1 to 8, not {self.slot}")

    @property
    def degree(self) -> int:
        return len(self.C) - 1

    @property
    def order(self) -> int:
        used = np.flatnonzero(np.any((self.C != 0) | (self.S != 0), axis=0))
        return int(used[-1]) if len(used) else 0

    @classmethod
    def zonal(cls, mu, radius, j2=0.0, j3=0.0, j4=0.0, pole=(0.0, 0.0, 1.0), slot=1):
        """From J2, J3 and J4 as they are usually given (not normalised): C[n, 0] = -Jn / sqrt(2 n + 1)."""
        C = np.zeros((5, 5))
        for n, j in ((2, j2), (3, j3), (4, j4)):
            C[n, 0] = -j / np.sqrt(2 * n + 1)
        return cls("zonal", float(mu), float(radius), C, np.zeros((5, 5)), pole_axes(pole), slot=slot)

    @classmethod
    def from_file(cls, path, degree=None, order=None, body: str | None = None, et_ref: float = 0.0, frame: str = "J2000", slot: int = 1):
        """`body` names the body whose IAU rotation the field follows; without it the field keeps its axes along `frame`."""
        d = read_field(path, degree, order)
        turn = rotation(body, et_ref, frame) if body else (np.eye(3), 0.0, 0.0)
        return cls(d["name"], d["mu"], d["radius"], d["C"], d["S"], *turn, slot=slot)

    def upload(self, lstar: float = 1.0, tstar: float = 1.0) -> int:
        """Into the Fortran table, in the units of a model."""
        F = np.asfortranarray
        K.md_grav_set(int(self.slot), self.order, self.mu * tstar**2 / lstar**3, self.radius / lstar, F(self.rpole), float(self.w0), float(self.wdot * tstar),
                      F(self.C, dtype=float), F(self.S, dtype=float))
        return int(self.slot)

    def acceleration(self, r_km, t: float = 0.0):
        """(acceleration [km/s^2], its gradient [1/s^2]) at an inertial position, t seconds after et_ref, without the point mass."""
        self.upload()
        a, G = K.md_grav_eval(int(self.slot), float(t), np.asarray(r_km, float))
        return np.asarray(a), np.asarray(G)

    def to_dict(self) -> dict:
        return dict(name=self.name, mu=self.mu, radius=self.radius, C=np.asarray(self.C).tolist(), S=np.asarray(self.S).tolist(), rpole=np.asarray(self.rpole).tolist(),
                    w0=self.w0, wdot=self.wdot, slot=self.slot)

    @classmethod
    def from_dict(cls, d: dict) -> "GravityField":
        return cls(**{**d, **{k: np.array(d[k], float) for k in ("C", "S", "rpole")}})
