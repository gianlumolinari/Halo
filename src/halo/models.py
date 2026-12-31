"""Dynamical models behind one interface.

Every model exposes the vector field f(t, x), its Jacobian A(t, x), its native
frame, its characteristic length L* [km] and time T* [s], and its first
integral when it has one. Scenarios never call model-specific kernels; they
ask the model.

Integration happens in model units; `to_dim`/`from_dim` convert at the edges.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from . import _kernels as K
from . import constants as C

MODEL_TWOBODY, MODEL_CR3BP, MODEL_BCP, MODEL_NBODY, MODEL_BCP_SB1, MODEL_ER3BP, MODEL_ER4BP, MODEL_HILL = 1, 2, 3, 4, 5, 6, 7, 8


class Model:
    kernel_id: int = 0
    name: str = "model"
    frame: str = ""
    epoch_dependent: bool = False
    lstar: float = 1.0
    tstar: float = 1.0

    @property
    def vstar(self) -> float:
        return self.lstar / self.tstar

    def params(self) -> np.ndarray:
        raise NotImplementedError

    def f(self, t: float, x) -> np.ndarray:
        x = np.asarray(x, float)
        return K.md_rhs(self.kernel_id, self.params(), float(t), x)

    def A(self, t: float, x) -> np.ndarray:
        """Jacobian df/dx (6x6), from the variational equations with Phi = I."""
        y = np.concatenate([np.asarray(x, float)[:6], np.eye(6).ravel(order="F")])
        d = K.md_rhs(self.kernel_id, self.params(), float(t), y)
        return d[6:42].reshape(6, 6, order="F")

    def integral(self, x) -> float | None:
        return None

    # -- units
    def to_dim(self, x) -> np.ndarray:
        x = np.array(x, float)
        x[..., :3] *= self.lstar
        x[..., 3:6] *= self.vstar
        return x

    def from_dim(self, x) -> np.ndarray:
        x = np.array(x, float)
        x[..., :3] /= self.lstar
        x[..., 3:6] /= self.vstar
        return x

    def to_dict(self) -> dict:
        raise NotImplementedError

    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class TwoBody(Model):
    """Keplerian motion about one body. Default units km and s."""
    mu: float = C.GM["SUN"]
    lstar: float = 1.0
    tstar: float = 1.0
    center: str = "SUN"
    frame: str = "ECLIPJ2000"
    kernel_id = MODEL_TWOBODY
    name = "two-body"

    def params(self):
        return np.array([self.mu * self.tstar**2 / self.lstar**3])

    def integral(self, x):
        x = np.asarray(x)
        mu = self.params()[0]
        return 0.5 * np.dot(x[3:6], x[3:6]) - mu / np.linalg.norm(x[:3])

    def to_dict(self):
        return dict(kind="two-body", mu=self.mu, lstar=self.lstar, tstar=self.tstar,
                    center=self.center, frame=self.frame)


@dataclass
class CR3BP(Model):
    """Circular restricted three-body problem, barycentric rotating frame,
    nondimensional units (L* = primaries' distance, T* = 1/mean motion)."""
    mu: float = C.CR3BP_SYSTEMS["earth-moon"]["mu"]
    lstar: float = C.CR3BP_SYSTEMS["earth-moon"]["lstar"]
    tstar: float = C.CR3BP_SYSTEMS["earth-moon"]["tstar"]
    primaries: tuple = ("EARTH", "MOON")
    kernel_id = MODEL_CR3BP
    name = "cr3bp"
    frame = "synodic"

    @classmethod
    def system(cls, name: str) -> "CR3BP":
        name = name.lower()
        if name in C.CR3BP_SYSTEMS:
            return cls(**C.CR3BP_SYSTEMS[name])
        p1, p2 = [s.strip().upper() for s in name.split("-")]
        return cls.from_bodies(p1, p2)

    @classmethod
    def from_bodies(cls, p1: str, p2: str, distance: float | None = None) -> "CR3BP":
        g1, g2 = C.GM[p1], C.GM[p2]
        if p1 == "SUN" and p2 + "_BARYCENTER" in C.GM:
            g2 = C.GM[p2 + "_BARYCENTER"]
        a = distance or C.SMA[p2]
        return cls(mu=g2 / (g1 + g2), lstar=a, tstar=np.sqrt(a**3 / (g1 + g2)), primaries=(p1, p2))

    def params(self):
        return np.array([self.mu])

    def jacobi(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        r, v = x[..., :3], x[..., 3:6]
        mu = self.mu
        r1 = np.linalg.norm(r - np.array([-mu, 0, 0]), axis=-1)
        r2 = np.linalg.norm(r - np.array([1 - mu, 0, 0]), axis=-1)
        om = 0.5 * (r[..., 0]**2 + r[..., 1]**2) + (1 - mu) / r1 + mu / r2
        return 2 * om - np.sum(v * v, axis=-1)

    integral = jacobi

    def primary_positions(self):
        return np.array([-self.mu, 0, 0]), np.array([1 - self.mu, 0, 0])

    def primary_radii_km(self) -> tuple[float, float]:
        """Equatorial physical radii (R1_km, R2_km) of the two primaries."""
        r1 = float(C.RADIUS.get(self.primaries[0], 0.0))
        r2 = float(C.RADIUS.get(self.primaries[1], 0.0))
        return r1, r2

    def primary_radii_lu(self) -> tuple[float, float]:
        """Physical radii of the two primaries in CR3BP nondimensional length units (LU)."""
        r1, r2 = self.primary_radii_km()
        return r1 / self.lstar, r2 / self.lstar

    def min_altitudes_km(self, pts_nd) -> tuple[float, float]:
        """Minimum surface altitudes (alt_primary_km, alt_secondary_km) along a trajectory.
        Negative values indicate penetration beneath the physical body surface."""
        pts = np.asarray(pts_nd, float)
        if pts.ndim == 1:
            pts = pts[None, :]
        r = pts[:, :3]
        p1, p2 = self.primary_positions()
        d1_km = float(np.min(np.linalg.norm(r - p1[None, :], axis=1))) * self.lstar
        d2_km = float(np.min(np.linalg.norm(r - p2[None, :], axis=1))) * self.lstar
        r1_km, r2_km = self.primary_radii_km()
        return d1_km - r1_km, d2_km - r2_km

    def klmr_to_halo_jacobi(self, c_klmr: float) -> float:
        """Convert Koon–Lo–Marsden–Ross Jacobi constant (which adds mu*(1-mu)) to Halo's convention."""
        return float(c_klmr) - self.mu * (1.0 - self.mu)

    def halo_to_klmr_jacobi(self, c_halo: float) -> float:
        """Convert Halo's Jacobi constant to Koon–Lo–Marsden–Ross convention (+ mu*(1-mu))."""
        return float(c_halo) + self.mu * (1.0 - self.mu)

    def lagrange_points(self) -> dict:
        mu = self.mu

        def fx(x):
            return x - (1 - mu) * (x + mu) / abs(x + mu)**3 - mu * (x - 1 + mu) / abs(x - 1 + mu)**3

        from scipy.optimize import brentq
        xs = {}
        xs["L1"] = brentq(fx, -mu + 1e-6, 1 - mu - 1e-9)
        xs["L2"] = brentq(fx, 1 - mu + 1e-9, 2.0)
        xs["L3"] = brentq(fx, -2.0, -mu - 1e-9)
        pts = {k: np.array([v, 0.0, 0.0]) for k, v in xs.items()}
        pts["L4"] = np.array([0.5 - mu, np.sqrt(3) / 2, 0.0])
        pts["L5"] = np.array([0.5 - mu, -np.sqrt(3) / 2, 0.0])
        return pts

    def to_dict(self):
        return dict(kind="cr3bp", mu=self.mu, lstar=self.lstar, tstar=self.tstar,
                    primaries=list(self.primaries))


@dataclass
class ER3BP(Model):
    """Elliptic Restricted Three-Body Problem in Szebehely pulsating–rotating
    coordinates (xi, eta, zeta, xi', eta', zeta') with primary true anomaly
    ``nu`` as independent variable (primes denote d/dnu).

    Reduces identically to ``CR3BP`` when ``e = 0`` (where nu == tau).
    Characteristic scales ``lstar`` = semi-major axis ``a`` [km] and
    ``tstar`` = 1 / mean motion ``n`` [s] match ``CR3BP.system(name)`` so states
    convert directly via ``pulsating_to_synodic`` / ``synodic_to_pulsating``.
    """
    mu: float = C.CR3BP_SYSTEMS["earth-moon"]["mu"]
    e: float = C.SYSTEM_ECCENTRICITY["earth-moon"]
    nu0: float = 0.0
    lstar: float = C.CR3BP_SYSTEMS["earth-moon"]["lstar"]
    tstar: float = C.CR3BP_SYSTEMS["earth-moon"]["tstar"]
    primaries: tuple = ("EARTH", "MOON")
    kernel_id = MODEL_ER3BP
    name = "er3bp"
    frame = "pulsating-synodic"
    epoch_dependent = True

    @classmethod
    def system(cls, name: str, *, e: float | None = None, nu0: float = 0.0) -> "ER3BP":
        key = name.lower()
        base = CR3BP.system(key)
        ecc = C.SYSTEM_ECCENTRICITY.get(key, 0.0) if e is None else float(e)
        return cls(mu=base.mu, e=ecc, nu0=float(nu0), lstar=base.lstar, tstar=base.tstar,
                   primaries=base.primaries)

    def params(self):
        return np.array([self.mu, self.e], float)

    def f(self, nu: float, x) -> np.ndarray:
        px, py, pz, vx, vy, vz = (float(v) for v in np.asarray(x, float)[:6])
        mu, e = self.mu, self.e
        dx1 = px + mu
        dx2 = px - 1.0 + mu
        r1 = float(np.sqrt(dx1 * dx1 + py * py + pz * pz))
        r2 = float(np.sqrt(dx2 * dx2 + py * py + pz * pz))
        r1_3 = max(r1 * r1 * r1, 1e-30)
        r2_3 = max(r2 * r2 * r2, 1e-30)
        om_x = px - (1.0 - mu) * dx1 / r1_3 - mu * dx2 / r2_3
        om_y = py - (1.0 - mu) * py / r1_3 - mu * py / r2_3
        om_z = -(1.0 - mu) * pz / r1_3 - mu * pz / r2_3
        ec = e * float(np.cos(nu))
        fac = 1.0 / (1.0 + ec)
        return np.array([
            vx, vy, vz,
            2.0 * vy + fac * om_x,
            -2.0 * vx + fac * om_y,
            fac * (om_z - ec * pz),
        ], float)

    def A(self, nu: float, x) -> np.ndarray:
        """Exact analytical 6x6 Jacobian df/dx in pulsating–rotating coordinates."""
        px, py, pz = (float(v) for v in np.asarray(x, float)[:3])
        mu, e = self.mu, self.e
        dx1, dx2 = px + mu, px - 1.0 + mu
        r1_2 = dx1 * dx1 + py * py + pz * pz
        r2_2 = dx2 * dx2 + py * py + pz * pz
        r1 = max(float(np.sqrt(r1_2)), 1e-12)
        r2 = max(float(np.sqrt(r2_2)), 1e-12)
        m1_r13, m2_r23 = (1.0 - mu) / (r1_2 * r1), mu / (r2_2 * r2)
        m1_r15, m2_r25 = 3.0 * m1_r13 / r1_2, 3.0 * m2_r23 / r2_2
        s3 = m1_r13 + m2_r23
        oxx = 1.0 - s3 + m1_r15 * dx1 * dx1 + m2_r25 * dx2 * dx2
        oyy = 1.0 - s3 + (m1_r15 + m2_r25) * py * py
        ozz = -s3 + (m1_r15 + m2_r25) * pz * pz
        oxy = (m1_r15 * dx1 + m2_r25 * dx2) * py
        oxz = (m1_r15 * dx1 + m2_r25 * dx2) * pz
        oyz = (m1_r15 + m2_r25) * py * pz
        ec = e * float(np.cos(nu))
        fac = 1.0 / (1.0 + ec)
        J = np.zeros((6, 6), float)
        J[0, 3] = J[1, 4] = J[2, 5] = 1.0
        J[3, 0], J[3, 1], J[3, 2] = fac * oxx, fac * oxy, fac * oxz
        J[4, 0], J[4, 1], J[4, 2] = fac * oxy, fac * oyy, fac * oyz
        J[5, 0], J[5, 1], J[5, 2] = fac * oxz, fac * oyz, fac * (ozz - ec)
        J[3, 4], J[4, 3] = 2.0, -2.0
        return J

    def scale(self, nu):
        """Instantaneous pulsating scale ``rho(nu) = (1 - e^2) / (1 + e cos nu)``,
        derivative ``d rho / d nu``, and true-anomaly rate ``d nu / d tau`` [rad/TU]."""
        nu = np.asarray(nu, float)
        e = self.e
        one_e2 = 1.0 - e * e
        denom = 1.0 + e * np.cos(nu)
        rho = one_e2 / denom
        drho_dnu = e * one_e2 * np.sin(nu) / (denom * denom)
        nudot = (denom * denom) / (one_e2 ** 1.5)
        return rho, drho_dnu, nudot

    def nu_to_mean_anomaly(self, nu):
        """Unwrapped mean anomaly M(nu) for arbitrary real true anomaly ``nu``."""
        nu = np.asarray(nu, float)
        e = self.e
        if abs(e) < 1e-15:
            return nu.copy()
        turns = np.floor((nu + np.pi) / (2.0 * np.pi))
        nu_wrap = nu - 2.0 * np.pi * turns
        E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * nu_wrap),
                             np.sqrt(1.0 + e) * np.cos(0.5 * nu_wrap))
        return 2.0 * np.pi * turns + (E - e * np.sin(E))

    def mean_anomaly_to_nu(self, M):
        """Unwrapped true anomaly ``nu(M)`` via Newton–Raphson Kepler solver."""
        M = np.asarray(M, float)
        e = self.e
        if abs(e) < 1e-15:
            return M.copy()
        turns = np.floor((M + np.pi) / (2.0 * np.pi))
        Mw = M - 2.0 * np.pi * turns
        E = Mw + e * np.sin(Mw) + 0.5 * e * e * np.sin(2.0 * Mw)
        for _ in range(14):
            f = E - e * np.sin(E) - Mw
            df = 1.0 - e * np.cos(E)
            dE = f / df
            E = E - dE
            if np.max(np.abs(dE)) < 1e-14:
                break
        nu_w = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(0.5 * E),
                                np.sqrt(1.0 - e) * np.cos(0.5 * E))
        return 2.0 * np.pi * turns + nu_w

    def nu_to_time(self, nu, *, nu0: float | None = None):
        """Nondimensional time ``tau`` [TU] elapsed from ``nu0`` to ``nu`` (n = 1 rad/TU)."""
        n0 = self.nu0 if nu0 is None else float(nu0)
        return self.nu_to_mean_anomaly(nu) - self.nu_to_mean_anomaly(n0)

    def time_to_nu(self, tau, *, nu0: float | None = None):
        """True anomaly ``nu`` reached after nondimensional time ``tau`` [TU] from ``nu0``."""
        n0 = self.nu0 if nu0 is None else float(nu0)
        return self.mean_anomaly_to_nu(self.nu_to_mean_anomaly(n0) + np.asarray(tau, float))

    def pulsating_to_synodic(self, x_puls, nu):
        """Convert pulsating–rotating state ``(xi, xi')`` to standard fixed-scale
        synodic nondimensional state ``(r_rot / a, dr_rot / dtau)``."""
        x = np.asarray(x_puls, float)
        rho, drho, nudot = self.scale(nu)
        r_p = x[..., :3]
        v_p = x[..., 3:6]
        if x.ndim > 1 and np.ndim(rho) > 0:
            rho, drho, nudot = rho[..., None], drho[..., None], nudot[..., None]
        r_syn = rho * r_p
        v_syn = nudot * (drho * r_p + rho * v_p)
        return np.concatenate([r_syn, v_syn], axis=-1)

    def synodic_to_pulsating(self, x_syn, nu):
        """Inverse of ``pulsating_to_synodic``: fixed-scale synodic state to ``(xi, xi')``."""
        x = np.asarray(x_syn, float)
        rho, drho, nudot = self.scale(nu)
        r_s = x[..., :3]
        v_s = x[..., 3:6]
        if x.ndim > 1 and np.ndim(rho) > 0:
            rho, drho, nudot = rho[..., None], drho[..., None], nudot[..., None]
        r_p = r_s / rho
        v_p = (v_s / nudot - drho * r_p) / rho
        return np.concatenate([r_p, v_p], axis=-1)

    def pulsating_to_synodic_dim(self, x_puls, nu):
        """Convert pulsating state ``(xi, xi')`` to dimensional synodic state [km, km/s]."""
        return self.to_dim(self.pulsating_to_synodic(x_puls, nu))

    def synodic_dim_to_pulsating(self, x_dim, nu):
        """Convert dimensional synodic state [km, km/s] to pulsating state ``(xi, xi')``."""
        return self.synodic_to_pulsating(self.from_dim(x_dim), nu)

    def jacobi(self, x_puls, nu=None):
        """Instantaneous CR3BP-equivalent Jacobi value. If ``nu`` is given, converts
        to fixed-scale synodic coordinates first; otherwise evaluates in pulsating units."""
        x = self.pulsating_to_synodic(x_puls, nu) if nu is not None else np.asarray(x_puls, float)
        return CR3BP(mu=self.mu, lstar=self.lstar, tstar=self.tstar, primaries=self.primaries).jacobi(x)

    def primary_positions(self):
        return np.array([-self.mu, 0.0, 0.0]), np.array([1.0 - self.mu, 0.0, 0.0])

    def to_dict(self):
        return dict(kind="er3bp", mu=self.mu, e=self.e, nu0=self.nu0, lstar=self.lstar,
                    tstar=self.tstar, primaries=list(self.primaries))


@dataclass
class BCP(Model):
    """Bicircular Restricted Four-Body Problem (BCR4BP) in the P1–P2 rotating frame:
    a fourth body (Sun for planet–moon pairs, or Jupiter for Sun–planet pairs) moves
    on a circle of radius ``a_s`` about the P1–P2 barycentre with phase
    ``theta_s(t) = theta_s0 + omega_s * t``. ``eps`` scales the 4th-body mass
    (homotopy from CR3BP at ``eps = 0`` to full BCR4BP at ``eps = 1``)."""
    mu: float = C.CR3BP_SYSTEMS["earth-moon"]["mu"]
    lstar: float = C.CR3BP_SYSTEMS["earth-moon"]["lstar"]
    tstar: float = C.CR3BP_SYSTEMS["earth-moon"]["tstar"]
    ms: float = C.BCP_EARTH_MOON["ms"]
    a_s: float = C.BCP_EARTH_MOON["a_s"]
    omega_s: float = C.BCP_EARTH_MOON["omega_s"]
    theta_s0: float = 0.0
    eps: float = 1.0
    primaries: tuple = ("EARTH", "MOON")
    fourth_body: str = "SUN"
    kernel_id = MODEL_BCP
    name = "bcp"
    frame = "synodic"
    epoch_dependent = True

    @classmethod
    def system(cls, name: str, *, theta_s0: float = 0.0, eps: float = 1.0,
               fourth_body: str | None = None) -> "BCP":
        """Build a BCR4BP model for any supported CR3BP system.
        Planet–moon pairs use the Sun as the 4th body; Sun–planet pairs use Jupiter
        (or Saturn for Sun–Jupiter)."""
        key = name.lower()
        if key == "earth-moon" and fourth_body is None:
            return cls(theta_s0=float(theta_s0), eps=float(eps))
        base = CR3BP.system(key)
        p1, p2 = base.primaries
        gm_pair = C.GM[p1] + C.GM.get(p2 + "_BARYCENTER", C.GM[p2]) if p1 == "SUN" else C.GM[p1] + C.GM[p2]
        if p1 != "SUN":
            fb = (fourth_body or "SUN").upper()
            gm_fb = C.GM[fb]
            a_fb_km = C.SMA.get(p1, C.AU)
            n_fb = float(np.sqrt((gm_fb + gm_pair) / (a_fb_km ** 3)))
        else:
            fb = (fourth_body or ("SATURN" if p2 == "JUPITER" else "JUPITER")).upper()
            gm_fb = C.GM.get(fb + "_BARYCENTER", C.GM[fb])
            a_fb_km = C.SMA[fb]
            n_fb = float(np.sqrt((C.GM["SUN"] + gm_fb) / (a_fb_km ** 3)))
        ms = float(gm_fb / gm_pair)
        a_s = float(a_fb_km / base.lstar)
        omega_s = float(n_fb * base.tstar - 1.0)
        return cls(mu=base.mu, lstar=base.lstar, tstar=base.tstar, ms=ms, a_s=a_s,
                   omega_s=omega_s, theta_s0=float(theta_s0), eps=float(eps),
                   primaries=base.primaries, fourth_body=fb)

    def params(self):
        return np.array([self.mu, self.eps * self.ms, self.a_s, self.omega_s, self.theta_s0])

    def jacobi(self, x):
        return CR3BP(mu=self.mu).jacobi(x)

    def to_dict(self):
        return dict(kind="bcp", mu=self.mu, lstar=self.lstar, tstar=self.tstar, ms=self.ms,
                    a_s=self.a_s, omega_s=self.omega_s, theta_s0=self.theta_s0, eps=self.eps,
                    primaries=list(self.primaries), fourth_body=self.fourth_body)


BCR4BP = BCP


@dataclass
class BCP_SB1(Model):
    """Bicircular problem in the Sun-B1 rotating frame (B1 = Earth-Moon
    barycentre). The Sun (1 - mu) sits at (-mu, 0, 0); the Earth and the Moon
    move on a circle of radius a_em about B1 = (1 - mu, 0, 0) with phase
    theta(t) = theta0 + omega_em t (Moon at angle theta from B1). Units:
    L* = Sun-B1 distance, T* = 1/mean motion of B1. With a_em -> 0 it reduces to
    the Sun-(Earth+Moon) CR3BP."""
    mu: float = C.GM["EARTH_BARYCENTER"] / (C.GM["SUN"] + C.GM["EARTH_BARYCENTER"])
    lstar: float = C.SMA["EARTH"]
    tstar: float = float(np.sqrt(C.SMA["EARTH"] ** 3 / (C.GM["SUN"] + C.GM["EARTH_BARYCENTER"])))
    moon_fraction: float = C.GM["MOON"] / (C.GM["EARTH"] + C.GM["MOON"])
    a_em: float = 384400.0 / C.SMA["EARTH"]
    omega_em: float = 0.0          # set in __post_init__ from the synodic month
    theta0: float = 0.0
    kernel_id = MODEL_BCP_SB1
    name = "bcp-sb1"
    frame = "synodic-SB1"
    epoch_dependent = True

    def __post_init__(self):
        if self.omega_em == 0.0:
            # Earth-Moon mean motion relative to the Sun-B1 frame (synodic rate)
            n_em = np.sqrt((C.GM["EARTH"] + C.GM["MOON"]) / 384400.0**3) * self.tstar
            self.omega_em = float(n_em - 1.0)

    def params(self):
        mM = self.mu * self.moon_fraction
        return np.array([self.mu, self.mu - mM, mM, self.a_em, self.omega_em, self.theta0])

    def body_positions(self, t):
        th = self.theta0 + self.omega_em * np.asarray(t, float)
        u = np.stack([np.cos(th), np.sin(th), 0 * th], -1)
        b1 = np.array([1 - self.mu, 0, 0])
        return b1 - self.moon_fraction * self.a_em * u, b1 + (1 - self.moon_fraction) * self.a_em * u

    def jacobi(self, x):
        return CR3BP(mu=self.mu).jacobi(x)

    def to_dict(self):
        return dict(kind="bcp-sb1", mu=self.mu, lstar=self.lstar, tstar=self.tstar,
                    moon_fraction=self.moon_fraction, a_em=self.a_em, omega_em=self.omega_em, theta0=self.theta0)


@dataclass
class Hill(Model):
    """Hill's problem: the motion near the smaller of two bodies, which go round each other on circles.

        x'' - 2 y' = 3 x - x/r^3,    y'' + 2 x' = -y/r^3,    z'' = -z - z/r^3

    It is the circular restricted problem in the limit mu -> 0, with the origin at the smaller body, the unit of length
    mu^(1/3) times the distance of the bodies and the same unit of time. No parameter is left in the equations. The larger
    body is on the side of negative x. Source: G. Gomez, M. Marcote and J. M. Mondelo, Dynamical Systems 20 (2005) 115, eqs. (1)-(6)."""
    mu: float = C.CR3BP_SYSTEMS["earth-moon"]["mu"]                  # used only by `from_pair` and `to_pair`
    lstar: float = C.CR3BP_SYSTEMS["earth-moon"]["lstar"] * C.CR3BP_SYSTEMS["earth-moon"]["mu"] ** (1 / 3)
    tstar: float = C.CR3BP_SYSTEMS["earth-moon"]["tstar"]
    primaries: tuple = ("EARTH", "MOON")
    kernel_id = MODEL_HILL
    name = "hill"
    frame = "synodic"

    @classmethod
    def system(cls, name: str) -> "Hill":
        return cls.of(CR3BP.system(name))

    @classmethod
    def of(cls, m: CR3BP) -> "Hill":
        return cls(mu=m.mu, lstar=m.lstar * m.mu ** (1 / 3), tstar=m.tstar, primaries=m.primaries)

    def params(self):
        return np.zeros(1)

    def from_pair(self, x) -> np.ndarray:
        """States of the circular problem (barycentre, unit of length L) -> states of Hill's problem."""
        x = np.array(x, float)
        x[..., 0] -= 1.0 - self.mu
        return x / self.mu ** (1 / 3)

    def to_pair(self, x) -> np.ndarray:
        x = np.array(x, float) * self.mu ** (1 / 3)
        x[..., 0] += 1.0 - self.mu
        return x

    def jacobi(self, x) -> np.ndarray:
        """The integral 3 x^2 - z^2 + 2/r - v^2."""
        x = np.asarray(x, float)
        r, v = x[..., :3], x[..., 3:6]
        return 3.0 * r[..., 0] ** 2 - r[..., 2] ** 2 + 2.0 / np.linalg.norm(r, axis=-1) - np.sum(v * v, axis=-1)

    integral = jacobi

    def lagrange_points(self) -> dict:
        d = 3.0 ** (-1 / 3)                                          # 3 x = 1/x^2
        return dict(L1=np.array([-d, 0.0, 0.0]), L2=np.array([d, 0.0, 0.0]))

    def to_dict(self):
        return dict(kind="hill", mu=self.mu, lstar=self.lstar, tstar=self.tstar, primaries=list(self.primaries))


def _ellipse(R, V, gm):
    """(a, e, M, P, Q, W) of the two-body orbit through R, V: semi-major axis, eccentricity, mean anomaly, and the unit vectors to
    the periapsis, 90 degrees ahead of it in the orbit, and normal to the orbit."""
    R, V = np.asarray(R, float), np.asarray(V, float)
    r, h = np.linalg.norm(R), np.cross(R, V)
    a = 1.0 / (2.0 / r - V @ V / gm)
    ev = np.cross(V, h) / gm - R / r
    e, W = float(np.linalg.norm(ev)), h / np.linalg.norm(h)
    if not a > 0.0:
        raise ValueError("the orbit is not an ellipse")
    P = ev / e if e > 1e-10 else R / r
    Q = np.cross(W, P)
    E = np.arctan2(R @ Q / np.sqrt(1.0 - e * e), R @ P + a * e)      # R = a (cos E - e) P + a sqrt(1 - e^2) sin E Q
    return float(a), e, float(E - e * np.sin(E)), P, Q, W


@dataclass
class ER4BP(ER3BP):
    """The elliptic problem with a further body on an ellipse of any inclination, in the same pulsating-rotating axes; the
    independent variable is the true anomaly nu of the pair.

        xi'' + 2 k x xi' = 1/(1 + e cos nu) [grad Omega - e cos nu zeta k + m4 ((X4 - xi)/|X4 - xi|^3 - X4/|X4|^3)]

    X4(nu) is the place of the further body in these axes. With `split` the further orbit is instead that of the two bodies
    of which the second primary consists (the Earth and the Moon next to the Sun): X4 is then their distance vector, m4 the
    part of their mass in the smaller one, and both attract the spacecraft from their own places.

    Source of the form in these axes: S. Carletta, M. Pontani and P. Teofilatto, Aerospace 9 (2022) 175, eq. (3), without the last
    term, the acceleration of the barycentre of the pair by the further body, which is taken as in the bicircular problem.

    All orbits are Kepler ellipses that do not change each other. `on_date` takes the ones that the bodies have on a date, and
    `system` takes given elements. For e = e4 = 0 and no inclination this is the bicircular problem."""
    e: float = 0.0
    m4: float = 0.0
    a4: float = 1.0                       # semi-major axis of the further orbit, in units of that of the pair
    e4: float = 0.0
    n4: float = 1.0                       # its mean motion, in units of that of the pair
    M4: float = 0.0                       # its mean anomaly when the pair is at nu = 0
    P4: tuple = (1.0, 0.0, 0.0)           # to its periapsis, along the axes (periapsis, 90 degrees ahead, normal) of the pair's orbit
    Q4: tuple = (0.0, 1.0, 0.0)           # 90 degrees ahead of P4 in its orbit
    split: bool = False
    fourth_body: str = "SUN"
    kernel_id = MODEL_ER4BP
    name = "er4bp"

    @classmethod
    def system(cls, name="earth-moon", *, e=None, nu0=0.0, e4=None, inclination=0.0, node=0.0, periapsis=0.0, M4=0.0) -> "ER4BP":
        """The bodies and distances of `BCP.system` (Earth and Moon with the Sun, a planet and the Sun with Jupiter), with given
        eccentricities and angles [rad]. The inclination of the further orbit is relative to the orbit of the pair, its node is
        measured from the periapsis of the pair, and its periapsis from the node."""
        b = BCP.system(name)
        cw, sw, cn, sn, ci, si = np.cos(periapsis), np.sin(periapsis), np.cos(node), np.sin(node), np.cos(inclination), np.sin(inclination)
        P = (cn * cw - sn * sw * ci, sn * cw + cn * sw * ci, sw * si)
        Q = (-cn * sw - sn * cw * ci, -sn * sw + cn * cw * ci, cw * si)
        ecc = lambda key, given: C.SYSTEM_ECCENTRICITY.get(key, 0.0) if given is None else float(given)  # noqa: E731
        far = f"sun-{b.primaries[0].lower()}" if b.fourth_body == "SUN" else f"sun-{b.fourth_body.lower()}"
        return cls(mu=b.mu, e=ecc(name.lower(), e), nu0=float(nu0), lstar=b.lstar, tstar=b.tstar, primaries=b.primaries, m4=b.ms, a4=b.a_s,
                   e4=ecc(far, e4), n4=b.omega_s + 1.0, M4=float(M4), P4=tuple(map(float, P)), Q4=tuple(map(float, Q)), fourth_body=b.fourth_body)

    @classmethod
    def on_date(cls, primaries, et, fourth=None, split=False) -> "ER4BP":
        """The ellipses that the bodies have at the moment et (TDB seconds past J2000), from their positions and velocities in the
        ephemeris. `primaries` are two SPICE names; `fourth` is the further body, or with `split` the smaller one of the two bodies
        of which the second primary, a barycentre, consists. nu0 is the true anomaly of the pair at et."""
        from . import spice
        p1, p2 = primaries
        g1, g2 = spice.gm(p1), spice.gm(p2)
        s = spice.state(p2, et, p1, "J2000")
        a, e, M, P, Q, W = _ellipse(s[:3], s[3:], g1 + g2)
        nu = float(np.arctan2(s[:3] @ Q, s[:3] @ P))
        kw = dict(mu=g2 / (g1 + g2), e=e, nu0=nu, lstar=a, tstar=float(np.sqrt(a**3 / (g1 + g2))), primaries=(p1, p2))
        if fourth is None:
            return cls(m4=0.0, fourth_body="", **kw)
        if split:
            big = p2.replace("_BARYCENTER", "")
            g, gs = spice.gm(big), spice.gm(fourth)
            d, m4, g4 = spice.state(fourth, et, big, "J2000"), gs / (g + gs), g + gs
        else:
            g4 = spice.gm(fourth) + g1 + g2
            d, m4 = spice.state(fourth, et, p1, "J2000") - g2 / (g1 + g2) * s, spice.gm(fourth) / (g1 + g2)
        a4, e4, M4, P4, Q4, _W4 = _ellipse(d[:3], d[3:], g4)
        n4 = float(np.sqrt(g4 / a4**3) * kw["tstar"])
        turn = np.array([P, Q, W])
        return cls(m4=float(m4), a4=a4 / a, e4=e4, n4=n4, M4=M4 - n4 * M, P4=tuple(map(float, turn @ P4)), Q4=tuple(map(float, turn @ Q4)),
                   split=bool(split), fourth_body=fourth, **kw)

    @property
    def inclination(self) -> float:
        """Angle between the two orbits [rad]."""
        return float(np.arccos(np.clip(np.cross(self.P4, self.Q4)[2], -1.0, 1.0)))

    def params(self):
        return np.array([self.mu, self.e, float(self.split), self.m4, self.a4, self.e4, self.n4, self.M4, *self.P4, *self.Q4], float)

    def f(self, nu, x):
        return Model.f(self, nu, x)

    def A(self, nu, x):
        return Model.A(self, nu, x)

    def fourth_position(self, nu) -> np.ndarray:
        """X4 at the true anomalies nu, in the pulsating-rotating axes."""
        nu = np.asarray(nu, float)
        M = self.M4 + self.n4 * self.nu_to_mean_anomaly(nu)
        other = ER3BP(mu=self.mu, e=self.e4)
        E = 2.0 * np.arctan(np.sqrt((1.0 - self.e4) / (1.0 + self.e4)) * np.tan(0.5 * other.mean_anomaly_to_nu(M)))
        X = self.a4 * ((np.cos(E) - self.e4)[..., None] * np.asarray(self.P4) + (np.sqrt(1.0 - self.e4**2) * np.sin(E))[..., None] * np.asarray(self.Q4))
        c, s = np.cos(nu), np.sin(nu)
        rho = self.scale(nu)[0]
        return np.stack([c * X[..., 0] + s * X[..., 1], -s * X[..., 0] + c * X[..., 1], X[..., 2]], axis=-1) / rho[..., None]

    def to_dict(self):
        return dict(kind="er4bp", mu=self.mu, e=self.e, nu0=self.nu0, lstar=self.lstar, tstar=self.tstar, primaries=list(self.primaries), m4=self.m4,
                    a4=self.a4, e4=self.e4, n4=self.n4, M4=self.M4, P4=list(self.P4), Q4=list(self.Q4), split=self.split, fourth_body=self.fourth_body)


@dataclass
class EphemerisNBody(Model):
    """Point-mass N-body model from SPICE ephemerides, inertial frame centred
    on `center`. Time is tau = (et - et_ref) / T*. Perturber positions come
    from Chebyshev tables fitted once per run (see halo.spice.EphemerisTable),
    never from SPICE inside the integration step.

    eps scales the GM of the bodies in eps_bodies (all perturbers if empty),
    for model homotopies; srp_k is the cannonball SRP constant
    Cr*A/m*P_1AU*AU^2 in km^3/s^2 (0 disables it).
    """
    center: str = "EARTH"
    bodies: tuple = ("MOON", "SUN")
    et_ref: float = 0.0
    lstar: float = 384400.0
    tstar: float = 0.0
    frame: str = "J2000"
    span: tuple = (-30.0, 30.0)        # days around et_ref covered by the table
    seg_days: float = 1.0
    ncoef: int = 12
    slot: int = 1
    eps: float = 1.0
    eps_bodies: tuple = ()
    srp_k: float = 0.0
    j2: float = 0.0                       # central-body J2 (0 disables)
    j2_radius: float = 0.0                # km
    pole: tuple = (0.0, 0.0, 1.0)         # central-body pole in `frame` (fixed)
    figure: bool = True                   # with J2: the perturbers' pull on the central body's J2 field
                                          # (acceleration of the centre); as in ESA GODOT
    srp_shadow: str = "none"              # shadow of the central body on the sunlight: "none", "cylindrical" or "conical"
                                          # (umbra and penumbra; Montenbruck and Gill, Satellite Orbits (2000), Sec. 3.4)
    shadow_radius: float = 0.0            # km; 0: C.RADIUS of the central body
    gravity_field: object = None          # halo.gravity.GravityField of the central body; then leave j2 at 0
    gm: dict = field(default_factory=dict)
    kernel_id = MODEL_NBODY
    name = "ephemeris"
    epoch_dependent = True

    def __post_init__(self):
        if not self.gm:
            from . import spice
            # the perturbing planets are at the barycentres of their systems: with the mass of their moons
            self.gm = {b: C.gm_of_system(b) if f"{b.upper()}_BARYCENTER" in C.GM else spice.gm(b) for b in self.bodies}
            self.gm[self.center] = spice.gm(self.center)
        if self.tstar == 0.0:
            self.tstar = float(np.sqrt(self.lstar**3 / self.gm[self.center]))
        self._table = None

    def build_table(self):
        from .spice import EphemerisTable
        bodies = list(self.bodies)
        if self.srp_k and "SUN" not in bodies:
            bodies.append("SUN")
        et0 = self.et_ref + self.span[0] * C.DAY
        et1 = self.et_ref + self.span[1] * C.DAY
        self._table = EphemerisTable(bodies, self.center, et0, et1, self.seg_days * C.DAY,
                                     self.ncoef, frame=self.frame, lstar=self.lstar,
                                     tstar=self.tstar, et_ref=self.et_ref, slot=self.slot)
        self._table.upload()
        self._bodies_tab = bodies
        return self._table

    @property
    def table(self):
        if self._table is None:
            self.build_table()
        return self._table

    def ensure(self):
        self.table.upload()
        if self.gravity_field is not None:
            self.gravity_field.upload(lstar=self.lstar, tstar=self.tstar)

    def params(self):
        tab = self.table
        s = self.tstar**2 / self.lstar**3
        def scale(b):
            return self.eps if (not self.eps_bodies or b in self.eps_bodies) else 1.0
        mus = [scale(b) * self.gm[b] * s if b in self.bodies else 0.0 for b in self._bodies_tab]
        p = [self.gm[self.center] * s, float(tab.slot), float(len(mus)), *mus]
        shadow = {"none": 0, "cylindrical": 1, "conical": 2}[self.srp_shadow] if self.srp_k else 0
        gslot = int(self.gravity_field.slot) if self.gravity_field is not None else 0
        if self.srp_k or self.j2 or gslot:
            isun = float(self._bodies_tab.index("SUN") + 1) if self.srp_k else 0.0
            srp_scale = self.eps if (not self.eps_bodies or "SRP" in self.eps_bodies) else 1.0
            p += [isun, srp_scale * self.srp_k * s if self.srp_k else 0.0]
        if self.j2 or shadow or gslot:
            k = np.asarray(self.pole, float)
            p += [self.j2, self.j2_radius / self.lstar, *(k / np.linalg.norm(k)), 1.0 if self.figure else 0.0]
        if shadow or gslot:
            p += [float(shadow), (self.shadow_radius or C.RADIUS[self.center.upper()]) / self.lstar, C.RADIUS["SUN"] / self.lstar, float(gslot)]
        return np.array(p)

    def tau(self, et):
        return (np.asarray(et, float) - self.et_ref) / self.tstar

    def et(self, tau):
        return self.et_ref + np.asarray(tau, float) * self.tstar

    def body_state(self, body: str, tau):
        """Body state relative to the centre, model units, from the table."""
        tab = self.table
        tab.upload()
        j = self._bodies_tab.index(body) + 1
        tau = np.atleast_1d(np.asarray(tau, float))
        return K.md_ephem_eval(tab.slot, j, tau).T

    def to_dict(self):
        return dict(kind="ephemeris", center=self.center, bodies=list(self.bodies),
                    et_ref=self.et_ref, lstar=self.lstar, tstar=self.tstar, frame=self.frame,
                    eps=self.eps, eps_bodies=list(self.eps_bodies), srp_k=self.srp_k, gm=self.gm,
                    j2=self.j2, j2_radius=self.j2_radius, pole=list(self.pole), figure=self.figure,
                    srp_shadow=self.srp_shadow, shadow_radius=self.shadow_radius,
                    gravity_field=None if self.gravity_field is None else self.gravity_field.to_dict(),
                    span=list(self.span), seg_days=self.seg_days, ncoef=self.ncoef, slot=self.slot)


def model_from_dict(d: dict) -> Model:
    d = dict(d)
    kind = d.pop("kind")
    if kind == "two-body":
        return TwoBody(**d)
    if kind == "cr3bp":
        d["primaries"] = tuple(d.get("primaries", ("EARTH", "MOON")))
        return CR3BP(**d)
    if kind in ("hill", "er3bp", "er4bp"):
        d["primaries"] = tuple(d.get("primaries", ("EARTH", "MOON")))
        for q in ("P4", "Q4"):
            if q in d:
                d[q] = tuple(d[q])
        return {"hill": Hill, "er3bp": ER3BP, "er4bp": ER4BP}[kind](**d)
    if kind == "bcp":
        return BCP(**d)
    if kind == "bcp-sb1":
        return BCP_SB1(**d)
    if kind == "ephemeris":
        d["bodies"] = tuple(d["bodies"])
        d["eps_bodies"] = tuple(d.get("eps_bodies", ()))
        d["span"] = tuple(d.get("span", (-30.0, 30.0)))
        d["pole"] = tuple(d.get("pole", (0.0, 0.0, 1.0)))
        if d.get("gravity_field"):
            from .gravity import GravityField
            d["gravity_field"] = GravityField.from_dict(d["gravity_field"])
        return EphemerisNBody(**d)
    raise ValueError(kind)
