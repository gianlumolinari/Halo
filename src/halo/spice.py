"""SPICE as the single source of truth for time, frames and ephemerides.

* kernel management (default set, hash for cache keys)
* time: TDB seconds past J2000 internally, UTC for display and I/O
* states of bodies, frame transforms, synodic (two-body rotating) frames
  defined from two SPICE bodies at a given epoch
* Chebyshev ephemeris tables for the Fortran kernels (SPICELIB is not
  thread-safe, so OpenMP workers read these tables instead)
"""
from __future__ import annotations

from functools import lru_cache
import datetime
import hashlib
import itertools
import os
import re
import sys
from pathlib import Path

import numpy as np
import spiceypy as sp

from . import _kernels as K
from . import constants as C

def _default_kernel_dir() -> Path:
    env = os.environ.get("HALO_KERNELS") or os.environ.get("MDAPP_KERNELS")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[2] / "kernels"
    if repo.is_dir():
        return repo
    try:
        from platformdirs import user_data_dir
        return Path(user_data_dir("halo")) / "kernels"
    except Exception:  # noqa: BLE001
        return Path.home() / ".cache" / "halo" / "kernels"


KERNEL_DIR = _default_kernel_dir()
# an installed application carries the default kernels in its own folder, which may be read-only
BUNDLED_DIR = Path(getattr(sys, "_MEIPASS", "")) / "kernels" if getattr(sys, "frozen", False) else None
DEFAULT_KERNELS = ["naif0012.tls", "pck00011.tpc", "de440s.bsp"]
_loaded: list[str] = []

# NAIF names for bodies that only exist as barycentres in de440s
_ALIASES = {"MARS": "MARS BARYCENTER", "JUPITER": "JUPITER BARYCENTER", "SATURN": "SATURN BARYCENTER",
            "URANUS": "URANUS BARYCENTER", "NEPTUNE": "NEPTUNE BARYCENTER", "PLUTO": "PLUTO BARYCENTER",
            "EARTH_BARYCENTER": "EARTH BARYCENTER", "JUPITER_BARYCENTER": "JUPITER BARYCENTER",
            "SATURN_BARYCENTER": "SATURN BARYCENTER", "MARS_BARYCENTER": "MARS BARYCENTER"}


def naif(name: str) -> str:
    return _ALIASES.get(name.upper(), name.upper())


def kernel_path(name) -> Path:
    """Where a kernel is: in KERNEL_DIR or, if it is not there, in the installed application."""
    if BUNDLED_DIR is not None and not (KERNEL_DIR / name).is_file() and (BUNDLED_DIR / name).is_file():
        return BUNDLED_DIR / name
    return KERNEL_DIR / name


def load(*paths) -> None:
    for p in paths:
        p = Path(p)
        if not p.is_absolute():
            p = kernel_path(p)
        sp_ = str(p)
        if sp_ not in _loaded:
            sp.furnsh(sp_)
            _loaded.append(sp_)


_active = {}                     # body id -> kernel path with precedence in this process


def activate(path, body: int | None = None) -> None:
    """Load an SPK and give it precedence for `body`: when another kernel with
    the same body id was loaded later (a different orbit solution), this one
    is unloaded and loaded again so that SPICE reads it first."""
    p = str(Path(path))
    if body is not None and _active.get(body) == p:
        return
    load_default()
    if p in _loaded:
        sp.unload(p)
        _loaded.remove(p)
    sp.furnsh(p)
    _loaded.append(p)
    if body is not None:
        _active[body] = p


def ensure_default_kernels(auto_fetch: bool = True) -> list[Path]:
    """Paths of the default kernels; missing ones are downloaded when auto_fetch is set."""
    missing = [n for n in DEFAULT_KERNELS if not kernel_path(n).is_file()]
    if missing:
        if not auto_fetch:
            raise FileNotFoundError(f"The ephemeris files {', '.join(missing)} are not in {KERNEL_DIR}. Download them once (32 MB, from NAIF) with:  halo kernels fetch")
        from .cli import fetch_kernels
        fetch_kernels(missing, KERNEL_DIR)
    return [kernel_path(n) for n in DEFAULT_KERNELS]


def load_default() -> None:
    if not all(any(k in l for l in _loaded) for k in DEFAULT_KERNELS):
        ensure_default_kernels(auto_fetch=os.environ.get("HALO_AUTO_FETCH_KERNELS", "0") == "1")
        load(*DEFAULT_KERNELS)


def loaded() -> list[str]:
    return list(_loaded)


@lru_cache(maxsize=64)
def _file_sha256(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kernel_hash() -> str:
    """Content SHA-256 hash of loaded kernels (cached by path/size/mtime_ns)."""
    h = hashlib.sha256()
    for k in _loaded:
        p = Path(k)
        st = p.stat()
        if st.st_size < 250_000_000:
            digest = _file_sha256(str(p), st.st_size, st.st_mtime_ns)
            h.update(f"{p.name}:{st.st_size}:{digest}".encode())
        else:
            h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def clear() -> None:
    sp.kclear()
    _loaded.clear()
    _active.clear()


# ---------------------------------------------------------------- time
def utc2et(utc) -> float | np.ndarray:
    load_default()
    if isinstance(utc, (list, tuple, np.ndarray)):
        return np.array([sp.str2et(u) for u in utc])
    return sp.str2et(utc)


_DATE = re.compile(r"(\d{4})-(?:(\d{2})-(\d{2})|(\d{3}))(?:[T ]+(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d*)?))?)?\s*Z?")


def epoch(text, scale="UTC") -> float:
    """TDB seconds past J2000 of a date in one of the time scales UTC, TDB (ET), TT (TDT), TAI or GPS.

    Dates are 2028-03-01, 2028-03-01T12:00:00.5, the same with a space or with the day of the year (2028-061T12:00:00), as in
    CCSDS files. Other forms, such as 01 Mar 2028 12:00:00, are read by SPICE."""
    load_default()
    scale = {"ET": "TDB", "TDT": "TT"}.get(scale.upper(), scale.upper())
    if scale not in ("UTC", "TDB", "TT", "TAI", "GPS"):
        raise ValueError(f"time scale {scale} is not known: use UTC, TDB, TT, TAI or GPS")
    m = _DATE.fullmatch(text.strip())
    if m is None:
        try:
            et = float(sp.str2et(text.strip()))                      # as UTC
        except Exception as e:
            raise ValueError(f"{text.strip()!r} is not a date") from e
        if scale == "UTC":
            return et
        return epoch(sp.et2utc(et, "ISOC", 9), scale)
    y, mo, d, doy, h, mi, s = m.groups()
    try:
        day = datetime.date(int(y), 1, 1) + datetime.timedelta(int(doy) - 1) if doy else datetime.date(int(y), int(mo), int(d))
    except (ValueError, OverflowError) as e:
        raise ValueError(f"{text.strip()!r} is not a date") from e
    h, mi, s = int(h or 0), int(mi or 0), float(s or 0.0)
    if h > 24 or mi > 59 or s >= 61.0 or (doy and int(doy) not in range(1, 367)):
        raise ValueError(f"{text.strip()!r} is not a date")
    if scale == "UTC":
        return float(sp.str2et(f"{day.isoformat()} {h:02d}:{mi:02d}:{s:012.9f}"))
    t = (day.toordinal() - datetime.date(2000, 1, 1).toordinal()) * C.DAY - 43200.0 + 3600.0 * h + 60.0 * mi + s
    if scale == "TDB":
        return t
    return float(sp.unitim(t + (19.0 if scale == "GPS" else 0.0), "TDT" if scale == "TT" else "TAI", "TDB"))


def et2utc(et, fmt="ISOC", prec=3):
    load_default()
    if np.ndim(et):
        return [sp.et2utc(float(e), fmt, prec) for e in et]
    return sp.et2utc(float(et), fmt, prec)


def mjd2000_to_et(mjd):
    """MJD2000 (days from 2000-01-01 00:00, read as TDB) to TDB seconds past J2000."""
    return (np.asarray(mjd, float) - 0.5) * C.DAY


def et_to_mjd2000(et):
    return np.asarray(et, float) / C.DAY + 0.5


# -------------------------------------------------------------- bodies
def gm(body: str, *, source: str = "spice") -> float:
    """Gravitational parameter [km^3/s^2]. Reads the SPICE kernel pool first
    when `source='spice'` (the default), falling back to `constants.GM`."""
    b = body.upper()
    if source == "spice":
        load_default()
        try:
            key = b.replace("_", " ")
            return float(sp.bodvrd(key, "GM", 1)[1][0])
        except Exception:  # noqa: BLE001
            pass
    if b in C.GM:
        return C.GM[b]
    load_default()
    return float(sp.bodvrd(naif(b).split()[0], "GM", 1)[1][0])


def radius(body: str, *, source: str = "spice") -> float:
    """Equatorial radius [km]. Reads the SPICE kernel pool first when
    `source='spice'` (the default), falling back to `constants.RADIUS`."""
    b = body.upper()
    if source == "spice":
        load_default()
        try:
            return float(sp.bodvrd(b.replace("_", " "), "RADII", 3)[1][0])
        except Exception:  # noqa: BLE001
            pass
    if b in C.RADIUS:
        return C.RADIUS[b]
    load_default()
    return float(sp.bodvrd(b, "RADII", 3)[1][0])


def state(target: str, et, center: str = "SUN", frame: str = "ECLIPJ2000", abcorr="NONE") -> np.ndarray:
    """Geometric state(s) [km, km/s]; et scalar -> (6,), array -> (n, 6)."""
    load_default()
    t, c = naif(target), naif(center)
    if np.ndim(et) == 0:
        return np.array(sp.spkezr(t, float(et), frame, abcorr, c)[0])
    out, _ = sp.spkezr(t, list(np.asarray(et, float)), frame, abcorr, c)
    return np.array(out)


def position(target, et, center="SUN", frame="ECLIPJ2000"):
    load_default()
    t, c = naif(target), naif(center)
    if np.ndim(et) == 0:
        return np.array(sp.spkpos(t, float(et), frame, "NONE", c)[0])
    return np.array(sp.spkpos(t, list(np.asarray(et, float)), frame, "NONE", c)[0])


def xform(frame_from: str, frame_to: str, et) -> np.ndarray:
    """6x6 state transformation matrix."""
    load_default()
    return np.array(sp.sxform(frame_from, frame_to, float(et)))


# --------------------------------------------------------- synodic frames
def synodic_basis(p1: str, p2: str, et: float, frame="J2000", dt=None):
    """Instantaneous rotating basis of the p1-p2 pair at et.

    Returns dict with C (3x3, columns x, y, z in `frame`), Cdot, barycentre
    state relative to p1 (6,), distance l, ldot and theta_dot, using the
    instantaneous positions of the primaries (no circular-orbit assumption)."""
    mu = gm(p2) / (gm(p1) + gm(p2))

    def basis(t):
        s = state(p2, t, p1, frame)
        r, v = s[:3], s[3:]
        x = r / np.linalg.norm(r)
        h = np.cross(r, v)
        z = h / np.linalg.norm(h)
        y = np.cross(z, x)
        return np.column_stack([x, y, z]), s

    Cm, s = basis(et)
    r, v = s[:3], s[3:]
    l = np.linalg.norm(r)
    ldot = np.dot(r, v) / l
    thdot = np.linalg.norm(np.cross(r, v)) / l**2
    if dt is None:
        dt = float(np.clip(1e-4 / max(thdot, 1e-12), 1.0, 3600.0))
    Cp, _ = basis(et + dt)
    Cn, _ = basis(et - dt)
    Cdot = (Cp - Cn) / (2 * dt)
    return dict(C=Cm, Cdot=Cdot, bary=mu * s, l=l, ldot=ldot, thdot=thdot, mu=mu)


def synodic_to_inertial(x, et, p1="EARTH", p2="MOON", frame="J2000", center=None, basis=None):
    """Nondimensional synodic state(s) (barycentric, CR3BP units with the
    instantaneous distance as length unit and 1/theta_dot as time unit) to a
    dimensional inertial state relative to `center` (default p1)."""
    b = basis or synodic_basis(p1, p2, et, frame)
    x = np.atleast_2d(np.asarray(x, float))
    l, ld, w = b["l"], b["ldot"], b["thdot"]
    Cm, Cd = b["C"], b["Cdot"]
    rho, rhop = x[:, :3], x[:, 3:6]
    r = b["bary"][:3] + l * rho @ Cm.T
    v = b["bary"][3:] + ld * rho @ Cm.T + l * rho @ Cd.T + l * w * rhop @ Cm.T
    out = np.hstack([r, v])
    if center is not None and center.upper() != p1.upper():
        out = out + state(p1, et, center, frame)
    return out[0] if out.shape[0] == 1 else out


def inertial_to_synodic(X, et, p1="EARTH", p2="MOON", frame="J2000", center=None, basis=None):
    """Inverse of synodic_to_inertial."""
    b = basis or synodic_basis(p1, p2, et, frame)
    X = np.atleast_2d(np.asarray(X, float))
    if center is not None and center.upper() != p1.upper():
        X = X - state(p1, et, center, frame)
    l, ld, w = b["l"], b["ldot"], b["thdot"]
    Cm, Cd = b["C"], b["Cdot"]
    rr = X[:, :3] - b["bary"][:3]
    vv = X[:, 3:] - b["bary"][3:]
    rho = rr @ Cm / l
    rhop = (vv - ld * rho @ Cm.T - l * rho @ Cd.T) @ Cm / (l * w)
    out = np.hstack([rho, rhop])
    return out[0] if out.shape[0] == 1 else out


# ------------------------------------------------------ Chebyshev tables
MAX_SLOTS = 8                     # fortran/md_ephem.f90: MAXSLOT
_NEXT_TOKEN = itertools.count(1)
_SLOT_TOKENS: dict[int, int] = {}


class EphemerisTable:
    """Chebyshev fit of body positions relative to a centre, uploaded to a
    Fortran table slot. Positions are stored in L* units with time
    tau = (et - et_ref) / T*. Velocities come from the derivative of the
    position fit, unless the source returns (n, 6) states and
    fit_velocity=True, in which case velocities are fitted separately (for
    sources whose velocity is not d(position)/dt, such as osculating-element
    approximations)."""

    def __init__(self, bodies, center, et0, et1, seg, ncoef=12, frame="J2000", lstar=1.0,
                 tstar=1.0, et_ref=0.0, slot=1, source=None, fit_velocity=False):
        self.bodies = list(bodies)
        self.center, self.frame = center, frame
        if not (1 <= int(slot) <= MAX_SLOTS):
            # the Fortran kernels keep MAX_SLOTS tables; an out-of-range slot used to crash the process
            raise ValueError(f"ephemeris table slot {slot} outside 1..{MAX_SLOTS}")
        self.lstar, self.tstar, self.et_ref, self.slot = lstar, tstar, et_ref, int(slot)
        self.ncoef = ncoef
        nseg = max(1, int(np.ceil((et1 - et0) / seg)))
        self.et0, self.seg, self.nseg = et0, seg, nseg
        N = ncoef
        k = np.arange(N)
        s = np.cos(np.pi * (k + 0.5) / N)                  # Chebyshev nodes
        T = np.cos(np.outer(np.arange(N), np.pi * (k + 0.5) / N))   # T_n(s_k)
        # sample times (nseg, N)
        tk = et0 + (np.arange(nseg)[:, None] + (s[None, :] + 1) / 2) * seg
        ncomp = 6 if fit_velocity else 3
        coef = np.zeros((N, ncomp, nseg, len(self.bodies)), order="F")
        for j, b in enumerate(self.bodies):
            if source is None:
                vals = (state(b, tk.ravel(), center, frame) if fit_velocity
                        else position(b, tk.ravel(), center, frame))
            else:
                vals = np.asarray(source(b, tk.ravel()))
            vals = vals[:, :ncomp].reshape(nseg, N, ncomp) / lstar
            if ncomp == 6:
                vals[..., 3:] *= tstar
            c = 2.0 / N * np.einsum("nk,skd->snd", T, vals)    # (nseg, N, ncomp)
            c[:, 0, :] *= 0.5
            coef[:, :, :, j] = np.transpose(c, (1, 2, 0))
        self.coef = coef
        self.t0 = (et0 - et_ref) / tstar
        self.h = seg / tstar
        self._source = source
        self._token = next(_NEXT_TOKEN)

    def upload(self, *, force: bool = False):
        if force or _SLOT_TOKENS.get(self.slot) != self._token:
            K.md_ephem_set(self.slot, self.t0, self.h, self.coef)
            _SLOT_TOKENS[self.slot] = self._token
        return self

    def eval(self, body, et):
        """State(s) of body from the table (dimensional, relative to centre)."""
        j = self.bodies.index(body) + 1
        tau = (np.atleast_1d(np.asarray(et, float)) - self.et_ref) / self.tstar
        self.upload()
        rv = K.md_ephem_eval(self.slot, j, tau).T
        rv[:, :3] *= self.lstar
        rv[:, 3:] *= self.lstar / self.tstar
        return rv

    def fit_error(self, n=200):
        """Max position error [km] against the source sampled across all segments."""
        idx = np.unique(np.linspace(0, self.nseg - 1, min(n, self.nseg), dtype=int))
        et = self.et0 + (idx + 0.37) * self.seg
        err = 0.0
        for b in self.bodies:
            ref = (position(b, et, self.center, self.frame) if self._source is None
                   else np.asarray(self._source(b, et))[:, :3])
            err = max(err, float(np.abs(self.eval(b, et)[:, :3] - ref).max()))
        return err
