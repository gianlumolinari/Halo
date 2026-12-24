"""Split-precision time systems, epochs, durations, and Earth orientation (EOP).

Supports TAI, TT (TDT), UTC, UT1, TDB, TCB, TCG, GPS, and GST with an internal
split representation ``(mjd_day: int, sec: float)`` (where ``mjd_day`` is the
integer Modified Julian Date and ``sec`` is seconds in ``[0, 86400)``), avoiding
single-double roundoff (~1.2e-7 s at 2026) over long propagations.

Exact constants (IAU 2000 / IAU 2006 / BIPM):
  * ``TT - TAI  = 32.184 s``
  * ``TAI - GPS = 19.0 s`` (GST matches GPS scale offset)
  * ``L_G       = 6.969290134e-10`` (TCG vs TT)
  * ``L_B       = 1.550519768e-8``  (TCB vs TDB)
  * ``T_0_MJD   = 43144.0003725``   (1977-01-01 00:00:32.184 TT = JD 2443144.5003725)
  * ``TDB_0     = -6.55e-5 s``
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import constants as C

DAY = C.DAY
JD_MJD0 = 2400000.5
MJD_J2000 = 51544.5
MJD2000_MJD0 = 51544.0
TT_MINUS_TAI = 32.184
TAI_MINUS_GPS = 19.0
L_G = 6.969290134e-10
L_B = 1.550519768e-8
T0_MJD = 43144.0003725          # JD 2443144.5003725
TDB_0 = -6.55e-5

SCALES = ("TAI", "TT", "UTC", "UT1", "TDB", "TCB", "TCG", "GPS", "GST")
_SCALE_ALIASES = {"TDT": "TT", "ET": "TDB", "GPST": "GPS"}

# Historical TAI - UTC leap seconds (effective MJD_UTC, leap_seconds)
LEAP_SECONDS: tuple[tuple[int, float], ...] = (
    (41317, 10.0), (41499, 11.0), (41683, 12.0), (42048, 13.0), (42413, 14.0),
    (42778, 15.0), (43144, 16.0), (43509, 17.0), (43874, 18.0), (44239, 19.0),
    (44786, 20.0), (45151, 21.0), (45516, 22.0), (46247, 23.0), (47161, 24.0),
    (47892, 25.0), (48257, 26.0), (48804, 27.0), (49169, 28.0), (49534, 29.0),
    (50083, 30.0), (50630, 31.0), (51179, 32.0), (53736, 33.0), (54832, 34.0),
    (56109, 35.0), (57204, 36.0), (57754, 37.0),
)


def tai_minus_utc(mjd_utc: float) -> float:
    """TAI - UTC [s] from loaded SPICE LSK (falling back to built-in table)."""
    try:
        import spiceypy as sp
        from . import spice
        spice.load_default()
        _, vals = sp.gdpool("DELTET/DELTA_AT", 0, 200)
        # pairs: (delta_at, et_epoch_str_converted_to_seconds_past_j2000)
        t_j2000 = (mjd_utc - MJD_J2000) * DAY
        dat = float(vals[0])
        for i in range(0, len(vals), 2):
            if t_j2000 >= float(vals[i + 1]) - 1e-6:
                dat = float(vals[i])
        return dat
    except Exception:  # noqa: BLE001
        pass
    dat = 10.0
    for mjd, val in LEAP_SECONDS:
        if mjd_utc >= mjd:
            dat = val
    return dat


def _norm_scale(scale: str) -> str:
    s = scale.strip().upper()
    s = _SCALE_ALIASES.get(s, s)
    if s not in SCALES:
        raise ValueError(f"unknown time scale {scale!r}; expected one of {SCALES}")
    return s


def _normalize_split(day: int, sec: float) -> tuple[int, float]:
    extra = int(np.floor(sec / DAY))
    day = int(day) + extra
    sec = float(sec - extra * DAY)
    if sec >= DAY:
        day += 1
        sec -= DAY
    elif sec < 0.0:
        day -= 1
        sec += DAY
    return day, sec


def _tdb_minus_tt_moyer(mjd_tt: float) -> float:
    """Moyer (1981) / SPICE DELTET periodic approximation of TDB - TT [s].
    Matches SPICE ``unitim(t, 'TDT', 'TDB')`` to ~1e-14 s."""
    try:
        import spiceypy as sp
        from . import spice
        spice.load_default()
        tdt = (mjd_tt - MJD_J2000) * DAY
        return float(sp.unitim(tdt, "TDT", "TDB") - tdt)
    except Exception:  # noqa: BLE001
        t = (mjd_tt - MJD_J2000) * DAY
        k = 1.657e-3
        eb = 1.671e-2
        m = 6.239996 + 1.99096871e-7 * t
        return float(k * np.sin(m + eb * np.sin(m)))


@dataclass
class EOPRecord:
    mjd: float
    xp_rad: float       # polar motion x [rad]
    yp_rad: float       # polar motion y [rad]
    ut1_utc: float      # UT1 - UTC [s]
    dx_rad: float = 0.0  # CIP offset dX [rad] (IAU 2006/2000A)
    dy_rad: float = 0.0  # CIP offset dY [rad]


class EOPTable:
    """Earth Orientation Parameters table with linear interpolation."""

    def __init__(self, mjd, xp_rad, yp_rad, ut1_utc, dx_rad=None, dy_rad=None):
        o = np.argsort(mjd)
        self.mjd = np.asarray(mjd, float)[o]
        self.xp = np.asarray(xp_rad, float)[o]
        self.yp = np.asarray(yp_rad, float)[o]
        self.ut1_utc = np.asarray(ut1_utc, float)[o]
        self.dx = np.zeros_like(self.mjd) if dx_rad is None else np.asarray(dx_rad, float)[o]
        self.dy = np.zeros_like(self.mjd) if dy_rad is None else np.asarray(dy_rad, float)[o]

    def at(self, mjd_utc: float) -> EOPRecord:
        if len(self.mjd) == 0:
            return EOPRecord(mjd_utc, 0.0, 0.0, 0.0, 0.0, 0.0)
        m = float(mjd_utc)
        return EOPRecord(
            mjd=m,
            xp_rad=float(np.interp(m, self.mjd, self.xp)),
            yp_rad=float(np.interp(m, self.mjd, self.yp)),
            ut1_utc=float(np.interp(m, self.mjd, self.ut1_utc)),
            dx_rad=float(np.interp(m, self.mjd, self.dx)),
            dy_rad=float(np.interp(m, self.mjd, self.dy)),
        )

    @classmethod
    def from_finals2000a(cls, path: str | Path) -> "EOPTable":
        """Parse an IERS finals2000A.all / finals2000A.data fixed-width file."""
        arcsec = np.pi / (180.0 * 3600.0)
        mas = arcsec * 1e-3
        mjds, xps, yps, duts, dxs, dys = [], [], [], [], [], []
        for ln in Path(path).read_text(errors="ignore", encoding="utf-8").splitlines():
            if len(ln) < 68 or ln[7:15].strip() == "":
                continue
            try:
                mjd = float(ln[7:15])
                xp = float(ln[18:27]) * arcsec
                yp = float(ln[37:46]) * arcsec
                dut = float(ln[58:68])
            except ValueError:
                continue
            dx = dy = 0.0
            if len(ln) >= 125 and ln[97:106].strip() and ln[116:125].strip():
                try:
                    dx = float(ln[97:106]) * mas
                    dy = float(ln[116:125]) * mas
                except ValueError:
                    pass
            mjds.append(mjd); xps.append(xp); yps.append(yp); duts.append(dut); dxs.append(dx); dys.append(dy)
        return cls(mjds, xps, yps, duts, dxs, dys)


_DEFAULT_EOP: Optional[EOPTable] = None


def set_default_eop(table: Optional[EOPTable]) -> None:
    global _DEFAULT_EOP
    _DEFAULT_EOP = table


def default_eop() -> Optional[EOPTable]:
    return _DEFAULT_EOP


@dataclass(frozen=True)
class Epoch:
    """Split-precision epoch ``(mjd_day, sec)`` in a declared time scale."""
    mjd_day: int
    sec: float
    scale: str = "TDB"

    def __post_init__(self):
        d, s = _normalize_split(self.mjd_day, self.sec)
        object.__setattr__(self, "mjd_day", d)
        object.__setattr__(self, "sec", s)
        object.__setattr__(self, "scale", _norm_scale(self.scale))

    # -- constructors
    @classmethod
    def from_mjd(cls, mjd: float, scale: str = "TDB") -> "Epoch":
        day = int(np.floor(mjd))
        sec = (float(mjd) - day) * DAY
        return cls(day, sec, scale)

    @classmethod
    def from_mjd2000(cls, mjd2000: float, scale: str = "TDB") -> "Epoch":
        day = int(np.floor(mjd2000)) + 51544
        sec = (float(mjd2000) - np.floor(mjd2000)) * DAY
        return cls(day, sec, scale)

    @classmethod
    def from_jd(cls, jd: float, scale: str = "TDB") -> "Epoch":
        return cls.from_mjd(float(jd) - JD_MJD0, scale)

    @classmethod
    def from_et(cls, et: float) -> "Epoch":
        """From SPICE ET (TDB seconds past J2000 = 2000-01-01 12:00:00 TDB)."""
        return cls(51544, 43200.0 + float(et), "TDB")

    @classmethod
    def parse(cls, text: str, default_scale: str = "UTC") -> "Epoch":
        """Parse ISO-8601 / CCSDS / SPICE epoch strings, e.g. '2030-01-01T00:00:00 TDB'."""
        s = text.strip()
        scale = default_scale
        if s.endswith("Z"):
            s = s[:-1]
            scale = "UTC"
        else:
            parts = s.split()
            if len(parts) >= 2 and parts[-1].upper() in (*SCALES, *_SCALE_ALIASES):
                scale = parts[-1]
                s = " ".join(parts[:-1])
        scale = _norm_scale(scale)
        # Parse YYYY-MM-DD[T ]HH:MM:SS[.fff] losslessly without losing sub-microsecond seconds
        import re
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2}):(\d+(?:\.\d+)?))?$", s)
        if m:
            import datetime as _dt
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            hh = int(m.group(4) or 0)
            mm = int(m.group(5) or 0)
            ss = float(m.group(6) or 0.0)
            mjd_day = (_dt.date(y, mo, d) - _dt.date(1858, 11, 17)).days
            return cls(mjd_day, hh * 3600.0 + mm * 60.0 + ss, scale)
        import spiceypy as sp
        from . import spice
        spice.load_default()
        et = float(sp.str2et(f"{s} {scale}"))
        return cls.from_et(et).to_scale(scale)

    # -- conversions
    @property
    def mjd(self) -> float:
        return self.mjd_day + self.sec / DAY

    @property
    def mjd2000(self) -> float:
        return (self.mjd_day - 51544) + self.sec / DAY

    @property
    def jd(self) -> float:
        return self.mjd + JD_MJD0

    @property
    def et(self) -> float:
        """TDB seconds past J2000."""
        e = self if self.scale == "TDB" else self.to_scale("TDB")
        return (e.mjd_day - 51544) * DAY + (e.sec - 43200.0)

    def _to_tt(self, eop: Optional[EOPTable] = None) -> "Epoch":
        sc = self.scale
        if sc == "TT":
            return self
        if sc == "TAI":
            return Epoch(self.mjd_day, self.sec + TT_MINUS_TAI, "TT")
        if sc in ("GPS", "GST"):
            return Epoch(self.mjd_day, self.sec + TAI_MINUS_GPS + TT_MINUS_TAI, "TT")
        if sc == "UTC":
            dat = tai_minus_utc(self.mjd)
            return Epoch(self.mjd_day, self.sec + dat + TT_MINUS_TAI, "TT")
        if sc == "UT1":
            tbl = eop or _DEFAULT_EOP
            dut = tbl.at(self.mjd).ut1_utc if tbl is not None else 0.0
            utc = Epoch(self.mjd_day, self.sec - dut, "UTC")
            return utc._to_tt(eop)
        if sc == "TCG":
            dt = (self.mjd - T0_MJD) * DAY
            return Epoch(self.mjd_day, self.sec - L_G * dt, "TT")
        if sc == "TDB":
            # Fixed-point invert TDB = TT + dt(TT)
            m_tt = self.mjd
            for _ in range(3):
                corr = _tdb_minus_tt_moyer(m_tt)
                m_tt = self.mjd - corr / DAY
            return Epoch(self.mjd_day, self.sec - corr, "TT")
        if sc == "TCB":
            dt = (self.mjd - T0_MJD) * DAY
            tdb = Epoch(self.mjd_day, self.sec - L_B * dt + TDB_0, "TDB")
            return tdb._to_tt(eop)
        raise ValueError(sc)

    def to_scale(self, scale: str, eop: Optional[EOPTable] = None) -> "Epoch":
        dst = _norm_scale(scale)
        if dst == self.scale:
            return self
        tt = self._to_tt(eop)
        if dst == "TT":
            return tt
        if dst == "TAI":
            return Epoch(tt.mjd_day, tt.sec - TT_MINUS_TAI, "TAI")
        if dst in ("GPS", "GST"):
            return Epoch(tt.mjd_day, tt.sec - TT_MINUS_TAI - TAI_MINUS_GPS, dst)
        if dst == "UTC":
            tai = Epoch(tt.mjd_day, tt.sec - TT_MINUS_TAI, "TAI")
            dat = tai_minus_utc(tai.mjd - 37.0 / DAY)
            dat2 = tai_minus_utc(tai.mjd - dat / DAY)
            return Epoch(tai.mjd_day, tai.sec - dat2, "UTC")
        if dst == "UT1":
            utc = tt.to_scale("UTC", eop)
            tbl = eop or _DEFAULT_EOP
            dut = tbl.at(utc.mjd).ut1_utc if tbl is not None else 0.0
            return Epoch(utc.mjd_day, utc.sec + dut, "UT1")
        if dst == "TCG":
            dt = (tt.mjd - T0_MJD) * DAY
            return Epoch(tt.mjd_day, tt.sec + (L_G / (1.0 - L_G)) * dt, "TCG")
        if dst == "TDB":
            corr = _tdb_minus_tt_moyer(tt.mjd)
            return Epoch(tt.mjd_day, tt.sec + corr, "TDB")
        if dst == "TCB":
            tdb = tt.to_scale("TDB", eop)
            dt = (tdb.mjd - T0_MJD) * DAY
            return Epoch(tdb.mjd_day, tdb.sec + (L_B * dt - TDB_0) / (1.0 - L_B), "TCB")
        raise ValueError(dst)

    # -- arithmetic
    def __add__(self, seconds: float) -> "Epoch":
        return Epoch(self.mjd_day, self.sec + float(seconds), self.scale)

    def __sub__(self, other):
        if isinstance(other, Epoch):
            a = self._to_tt()
            b = other._to_tt()
            return (a.mjd_day - b.mjd_day) * DAY + (a.sec - b.sec)
        return Epoch(self.mjd_day, self.sec - float(other), self.scale)

    def __lt__(self, other: "Epoch") -> bool:
        return (self - other) < 0.0

    def __le__(self, other: "Epoch") -> bool:
        return (self - other) <= 0.0

    # -- Earth rotation angles
    def era(self, eop: Optional[EOPTable] = None) -> float:
        """IAU 2000 Earth Rotation Angle [rad] in [0, 2π)."""
        ut1 = self.to_scale("UT1", eop)
        du = (ut1.mjd_day - 51544) + (ut1.sec - 43200.0) / DAY
        f = (ut1.sec / DAY) % 1.0
        # Split precision form (Capitaine et al. 2000 / SOFA iauEra00)
        theta = 2.0 * np.pi * (f + 0.5 + 0.7790572732640 + 0.00273781191135448 * du)
        return float(theta % (2.0 * np.pi))

    def gmst(self, eop: Optional[EOPTable] = None) -> float:
        """IAU 2006 Greenwich Mean Sidereal Time [rad] in [0, 2π)."""
        tt = self.to_scale("TT", eop)
        t = ((tt.mjd_day - 51544) + (tt.sec - 43200.0) / DAY) / 36525.0
        arcsec = np.pi / (180.0 * 3600.0)
        poly = (0.014506 + (4612.156534 + (1.3915817 + (-0.00000044 + (-0.000029956 - 0.0000000368 * t) * t) * t) * t) * t) * arcsec
        return float((self.era(eop) + poly) % (2.0 * np.pi))

    def iso(self, prec: int = 6, with_scale: bool = True) -> str:
        import datetime as _dt
        d = _dt.date(1858, 11, 17) + _dt.timedelta(days=self.mjd_day)
        hh = int(self.sec // 3600.0)
        rem = self.sec - hh * 3600.0
        mm = int(rem // 60.0)
        ss = rem - mm * 60.0
        fmt_s = f"{ss:0{3 + prec}.{prec}f}" if prec > 0 else f"{int(round(ss)):02d}"
        base = f"{d.isoformat()}T{hh:02d}:{mm:02d}:{fmt_s}"
        return f"{base} {self.scale}" if with_scale else base

    def __str__(self) -> str:
        return self.iso()

    def to_dict(self) -> dict:
        return dict(mjd_day=self.mjd_day, sec=self.sec, scale=self.scale)

    @classmethod
    def from_dict(cls, d: dict) -> "Epoch":
        return cls(int(d["mjd_day"]), float(d["sec"]), str(d.get("scale", "TDB")))


def offset_series(t_start: Epoch, t_end: Epoch, n: int = 400, eop: Optional[EOPTable] = None) -> dict:
    """Time-scale differences relative to TT over ``[t_start, t_end]`` [s],
    for the educational Time-Scale & EOP Explorer."""
    span = t_end - t_start
    dt = np.linspace(0.0, span, n)
    mjd = np.empty(n)
    tai_utc = np.empty(n)
    tdb_tt = np.empty(n)
    tcg_tt = np.empty(n)
    tcb_tdb = np.empty(n)
    ut1_utc = np.empty(n)
    xp = np.empty(n)
    yp = np.empty(n)
    tbl = eop or _DEFAULT_EOP
    for i, s in enumerate(dt):
        ep = t_start + float(s)
        tt = ep.to_scale("TT", tbl)
        utc = tt.to_scale("UTC", tbl)
        tdb = tt.to_scale("TDB", tbl)
        mjd[i] = utc.mjd
        tai_utc[i] = tai_minus_utc(utc.mjd)
        tdb_tt[i] = (tdb.mjd_day - tt.mjd_day) * DAY + (tdb.sec - tt.sec)
        tcg_tt[i] = (L_G / (1.0 - L_G)) * (tt.mjd - T0_MJD) * DAY
        tcb_tdb[i] = (L_B * (tdb.mjd - T0_MJD) * DAY - TDB_0) / (1.0 - L_B)
        if tbl is not None:
            r = tbl.at(utc.mjd)
            ut1_utc[i], xp[i], yp[i] = r.ut1_utc, r.xp_rad, r.yp_rad
        else:
            ut1_utc[i] = xp[i] = yp[i] = 0.0
    return dict(mjd=mjd, days=dt / DAY, tai_minus_utc=tai_utc, tt_minus_tai=np.full(n, TT_MINUS_TAI),
                tdb_minus_tt=tdb_tt, tcg_minus_tt=tcg_tt, tcb_minus_tdb=tcb_tdb,
                ut1_minus_utc=ut1_utc, xp_rad=xp, yp_rad=yp)
