"""A trajectory from a file: a CCSDS OEM or a table of states, in any frame, against Halo's models.

    from halo import own_trajectory as OWN
    own = OWN.read_oem("flight.oem")
    own = OWN.read_table("flight.csv", frame="EM", length="LU", time="TU", epoch="2028-03-01")
    own.view("SE")                               # the states in the Sun–Earth synodic frame, units of that pair
    r = OWN.compare(own)                         # the same start flown with Halo's models
    OWN.intervals(own)                           # from each point to the next: where the file does not follow gravity

A table is a text file with one state per line: the time, x, y, z and vx, vy, vz. Without velocities they are taken from a
cubic spline through the positions. Inside, every trajectory is kept in km and km/s along the axes of J2000 (the ICRF) or
ECLIPJ2000, relative to a body, at times in TDB seconds past J2000.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import constants as C
from . import export, spice, synodic
from .models import CR3BP, EphemerisNBody, TwoBody
from .propagate import propagate, propagate_batch
from .synodic import Frame

DAY = 86400.0
VIEWS = {**synodic.FRAMES, "J2000/MOON": Frame("J2000/MOON", "J2000 at the Moon", "J2000", "MOON"),
         "ECLIPJ2000/MOON": Frame("ECLIPJ2000/MOON", "ECLIPJ2000 at the Moon", "ECLIPJ2000", "MOON")}
SYSTEMS = {"EM": "earth-moon", "SE": "sun-earth", "SM": "sun-mars", "SJ": "sun-jupiter"}
# REF_FRAME of an OEM: axes that do not turn. Halo takes EME2000, ICRF and GCRF as the same axes; they differ by 0.02 arcseconds.
OEM_AXES = {"EME2000": "J2000", "J2000": "J2000", "ICRF": "J2000", "ICRF2": "J2000", "ICRF3": "J2000", "GCRF": "J2000", "ECLIPJ2000": "ECLIPJ2000"}
CENTRES = {"LUNA": "MOON", "EARTH-MOON BARYCENTER": "EARTH_BARYCENTER", "EARTH-MOON BARYCENTRE": "EARTH_BARYCENTER", "EMB": "EARTH_BARYCENTER",
           "SSB": "SOLAR_SYSTEM_BARYCENTER"}
PLANETS = ("MERCURY", "VENUS", "EARTH", "MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE")
TIMES = {"date": "a date", "s": "seconds", "h": "hours", "d": "days", "TU": "units of the frame", "ET": "seconds past J2000 (TDB)", "JD": "Julian date",
         "MJD": "modified Julian date"}
LENGTHS = {"km": "km and km/s", "m": "m and m/s", "au": "au and au/day", "LU": "units of the frame"}


@dataclass
class Own:
    """A trajectory read from a file: states x (n, 6) [km, km/s] at et (n,), relative to frame.centre."""
    et: np.ndarray
    x: np.ndarray
    frame: Frame                                  # inertial
    name: str = ""
    source: Frame | None = None                   # the frame of the file
    starts: list = field(default_factory=lambda: [0])       # first point of each segment of the file
    notes: list = field(default_factory=list)     # what Halo assumed

    @property
    def days(self):
        return (self.et - self.et[0]) / DAY

    def __len__(self):
        return len(self.et)

    def view(self, frame):
        """The states in another frame: units of the pair for a synodic one, km and km/s otherwise."""
        return synodic.convert_many(self.x, self.et, self.frame, VIEWS.get(frame, frame))

    def thin(self, n=3000):
        """At most about n points, with the ends of the segments."""
        if len(self) <= n:
            return self
        ends = [*self.starts, *(s - 1 for s in self.starts[1:]), len(self) - 1]
        k = np.unique(np.r_[np.linspace(0, len(self) - 1, n).astype(int), ends])
        return replace(self, et=self.et[k], x=self.x[k], starts=[int(np.searchsorted(k, s)) for s in self.starts])


def _finish(own: Own) -> Own:
    """The checks every file has to pass."""
    if len(own) < 2:
        raise ValueError("the file has fewer than two states")
    if not (np.isfinite(own.et).all() and np.isfinite(own.x).all()):
        raise ValueError(f"state {int(np.nonzero(~np.isfinite(np.c_[own.et, own.x]).all(axis=1))[0][0]) + 1} is not a number")
    if own.et[-1] < own.et[0] and len(own.starts) == 1:
        own = replace(own, et=own.et[::-1].copy(), x=own.x[::-1].copy(), notes=[*own.notes, "The times decrease in the file; Halo reads it from the end."])
    d = np.diff(own.et)
    if (d < 0).any():
        raise ValueError(f"the times go back after state {int(np.argmax(d < 0)) + 1}")
    same = (d == 0) & ~np.isin(np.arange(1, len(own)), own.starts)
    if same.any():
        jump = np.linalg.norm(np.diff(own.x, axis=0), axis=1)
        k = np.nonzero(same)[0]
        drop = k[jump[k] == 0.0]
        starts = sorted({*own.starts, *(int(i) + 1 for i in k if jump[i] > 0.0)})      # one moment, two velocities: a burn
        keep = np.setdiff1d(np.arange(len(own)), drop + 1)
        own = replace(own, et=own.et[keep], x=own.x[keep], starts=[int(np.searchsorted(keep, s)) for s in starts])
    lo, hi = spice.epoch("1849-12-27"), spice.epoch("2150-01-21")
    if own.et[0] < lo or own.et[-1] > hi:
        raise ValueError(f"the dates, {spice.et2utc(own.et[0], 'ISOC', 0)[:10]} to {spice.et2utc(own.et[-1], 'ISOC', 0)[:10]}, are outside the ephemeris DE440s (1850 to 2150)")
    if own.frame.centre in ("SOLAR_SYSTEM_BARYCENTER", "EARTH_BARYCENTER"):       # there is no mass there
        home = "EARTH" if own.frame.centre == "EARTH_BARYCENTER" else "SUN"
        new = Frame(f"{own.frame.axes}/{home}", f"{own.frame.axes} at the {home.capitalize()}", own.frame.axes, home)
        own = replace(own, x=synodic.convert_many(own.x, own.et, own.frame, new), frame=new)
    return own


# ------------------------------------------------------------------ files
def read_oem(path) -> Own:
    """All segments of a CCSDS OEM (text form), relative to the centre of the first one."""
    parts, first, starts, notes = [], None, [], []
    for seg in export.read_oem(path):
        if not len(seg["et"]):
            continue
        axes = OEM_AXES.get(seg["frame"].upper())
        if axes is None:
            raise ValueError(f"the file is in the frame {seg['frame']}; Halo reads {', '.join(OEM_AXES)}, axes that do not turn")
        name = seg["center"].upper().strip()
        name = CENTRES.get(name, name.replace(" ", "_"))
        try:
            spice.state(name, float(seg["et"][0]), "SUN")
        except Exception as e:
            raise ValueError(f"the centre {seg['center']} is not in the ephemeris DE440s") from e
        f = Frame(f"{axes}/{name}", f"{axes} at {_the(name)}", axes, name)
        first = first or f
        starts.append(sum(len(p[0]) for p in parts))
        parts.append((seg["et"], synodic.convert_many(seg["x"], seg["et"], f, first)))
    if not parts:
        raise ValueError("the file has no states")
    if len(parts) > 1:
        notes.append(f"The file has {len(parts)} segments.")
    return _finish(Own(np.concatenate([p[0] for p in parts]), np.vstack([p[1] for p in parts]), first, Path(path).name, first, starts, notes))


def _the(body):
    b = body.replace("_BARYCENTER", "").replace("_", " ")
    return f"the {b.capitalize()}" if b in ("EARTH", "MOON", "SUN") else b.title()


@dataclass
class Table:
    """The numbers of a text file and what its header says about them."""
    name: str
    columns: list                                 # names in the file, [] without a header
    times: list                                   # text of the time column
    x: np.ndarray                                 # (n, 3) or (n, 6), as in the file
    time: str = "s"                               # what the times look like: a key of TIMES
    length: str = "km"                            # what the lengths look like: a key of LENGTHS
    frame: str = "J2000/EARTH"
    scale: str = "UTC"                            # time scale of dates

    @property
    def velocities(self):
        return self.x.shape[1] == 6


_NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?")
_ISO = re.compile(r"\d{4}-\d{2,3}(-\d{2})?([T ].*)?|\d{1,2} [A-Za-z]{3} \d{4}( .*)?")
_SPLIT = re.compile(r"(\d{4}-\d{2}-\d{2})\s+(\d{1,2}:\d{2})")
_AXIS = {"x": 0, "y": 1, "z": 2}


def _role(name):
    """What a column holds: 't', 0..5, or None. Units and the name of the spacecraft are left out."""
    s = re.sub(r"[\[(].*?[\])]", "", name.lower()).strip().split(".")[-1]
    s = re.sub(r"\b(eme2000|j2000|icrf|gcrf|eclipj2000)\b", "", s)
    s = re.sub(r"[\s_\-]*(km/s|km_s|kmps|km|m/s|m_s|mps|m|lu/tu|lu_tu|lu|tu|nd|au/day|au/d|au_day|au_d|au)$", "", s).strip(" _-")
    if re.fullmatch(r"(t|time|epoch|date|utc|et|tdb|tt|tau|m?jd([\s_]*(utc|tdb|tt|tai))?|days?|d|sec(onds)?|s|hours?|h|time[\s_]*(utc|tdb|s|sec|d|days?|h)|t[\s_]*(utc|tdb|s|sec|d|days?|h)|elapsed.*|(a1|utc|tai|tt|tdb)(gregorian|modjulian)|date[\s_]*utc|epoch[\s_]*utc)", s):
        return "t"
    m = re.fullmatch(r"(?:r|pos(?:ition)?)?[\s_]*([xyz])", s)
    if m:
        return _AXIS[m.group(1)]
    m = re.fullmatch(r"(?:(?:v|vel(?:ocity)?|d)[\s_]*([xyz])(?:dt)?|([xyz])[\s_]*(?:dot|prime|')|r([xyz])[\s_]*dot)", s)
    if m:
        return 3 + _AXIS[next(q for q in m.groups() if q)]
    return None


def look(path) -> Table:
    """The columns of a table of states (.csv, .txt), and an initial guess of its units from the header."""
    lines = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    rows = [(k, s.strip()) for k, s in enumerate(lines, 1) if s.strip()]
    body = [(k, s) for k, s in rows if s[0] not in "#%"]
    if not body:
        raise ValueError("the file has no numbers")
    sample = body[min(1, len(body) - 1)][1]
    sep = ";" if ";" in sample else "\t" if "\t" in sample else "," if "," in sample else None

    def split(s):
        if sep is None:
            wide = re.split(r"\s{2,}|\t", s)                          # GMAT: dates hold single spaces
            return wide if len(wide) >= 4 else _SPLIT.sub(r"\1T\2", s).split()
        q = [p.strip().strip('"').strip() for p in s.split(sep)]
        return [p.replace(",", ".") for p in q] if sep == ";" else q
    is_value = lambda q: bool(_NUMBER.fullmatch(q) or _ISO.fullmatch(q))  # noqa: E731
    heads = [split(s.lstrip("#% ")) for k, s in rows[:rows.index(body[0]) + 1][-2:] if sum(map(is_value, split(s.lstrip("#% ")))) < 2]
    head = next((h for h in reversed(heads) if len(h) >= 4), [])
    if body and sum(map(is_value, split(body[0][1]))) < 2:
        top = body[0][1]
        body = [q for q in body if q[1] != top]                       # GMAT writes the header again with every Report command
    n = len(split(body[0][1])) if body else 0
    roles = {}
    if head and len(head) == n:
        for j, q in enumerate(head):
            r = _role(q)
            if r is not None and r not in roles:
                roles[r] = j
        if not {"t", 0, 1, 2} <= roles.keys():
            raise ValueError(f"the columns are {', '.join(head)}: a time and x, y, z are needed")
    elif n in (4, 7):
        roles = {r: j for j, r in enumerate(["t", 0, 1, 2, 3, 4, 5][:n])}
    else:
        raise ValueError(f"the lines have {n} columns and no header: 7 are expected (time, x, y, z, vx, vy, vz), or 4 without the velocities")
    use = [roles[k] for k in range(6)] if {3, 4, 5} <= roles.keys() else [roles[k] for k in range(3)]
    times, X = [], np.empty((len(body), len(use)))
    for i, (k, s) in enumerate(body):
        q = split(s)
        if len(q) <= max(*use, roles["t"]):
            raise ValueError(f"line {k} has {len(q)} columns, the first one {n}")
        times.append(q[roles["t"]])
        try:
            X[i] = [float(q[j].replace("D", "E").replace("d", "e")) for j in use]
        except ValueError:
            raise ValueError(f"line {k}: a number is expected, not {next((q[j] for j in use if not _NUMBER.fullmatch(q[j])), '')!r}") from None
    t = Table(Path(path).name, [head[j] for j in [roles["t"], *use]] if roles and head and len(head) == n else [], times, X)
    return _guess(t)


def _guess(t: Table) -> Table:
    h_t, h_x = (t.columns[0].lower(), t.columns[1].lower()) if t.columns else ("", "")
    big = float(np.abs(t.x[:, :3]).max())
    if not _NUMBER.fullmatch(t.times[0]):
        t.time = "date"
    elif "modjulian" in h_t or re.search(r"(\b|_)mjd(\b|_)", h_t):
        t.time = "MJD"
    elif re.search(r"(\b|_)jd(\b|_)|julian", h_t):
        t.time = "JD"
    elif re.search(r"(\b|_)tu(\b|_)|tau|\bnd\b", h_t):
        t.time = "TU"
    elif re.search(r"day|(\b|_)d(\b|_)", h_t):
        t.time = "d"
    elif re.search(r"hour|(\b|_)h(\b|_)", h_t):
        t.time = "h"
    elif big < 20.0:
        t.time = "TU"
    elif 2_400_000 < float(t.times[0].replace("D", "E")) < 2_500_000:
        t.time = "JD"
    elif re.fullmatch(r"et\b.*", h_t) or abs(float(t.times[0].replace("D", "E"))) > 1e8:       # SPICE
        t.time = "ET"
    if re.search(r"(\b|_|\[)km(\b|_|\])", h_x):
        t.length = "km"
    elif re.search(r"(\b|_|\[)m(\b|_|\])", h_x):
        t.length = "m"
    elif re.search(r"(\b|_|\[)au(\b|_|\])", h_x):
        t.length = "au"
    elif big < 20.0:
        t.length = "LU"
    if t.length == "LU":
        t.frame = _which_pair(t) if t.time == "TU" else "EM"
    g = re.search(r"(earth|luna|moon|sun)mj2000(eq|ec)", h_x)               # GMAT: Sat.EarthMJ2000Eq.X
    if g:
        t.frame = f"{'J2000' if g.group(2) == 'eq' else 'ECLIPJ2000'}/{'MOON' if g.group(1) in ('luna', 'moon') else g.group(1).upper()}"
    g = re.search(r"(a1|utc|tai|tt|tdb)(?:gregorian|modjulian)", h_t) or re.search(r"(?:^|[\s_\[(])(utc|tai|tt|tdb)(?:$|[\s_\])])", h_t)
    if g:
        t.scale = g.group(1).upper()
    return t


def _which_pair(t: Table) -> str:
    """The pair whose circular problem the states follow from one to the next, for a table in units of a pair."""
    X = t.x
    if X.shape[1] < 6 or len(X) < 3:
        return "EM"
    tau = np.array([float(s.replace("D", "E").replace("d", "e")) for s in t.times])
    k = np.unique(np.linspace(0, len(X) - 2, 200).astype(int))
    k = k[tau[k + 1] != tau[k]]
    miss = {}
    for key, name in SYSTEMS.items():
        r = propagate_batch(CR3BP.system(name), X[k], tau[k], tau[k + 1])
        miss[key] = float(np.median(np.where(r.status >= 0, np.linalg.norm(r.xf[:, :3] - X[k + 1, :3], axis=1), np.inf))) if len(k) else np.inf
    best = min(miss, key=miss.get)
    return best if miss[best] < 0.1 * miss["EM"] else "EM"


def _of_scale(sec, scale):
    """Seconds past J2000 counted in a uniform time scale -> TDB."""
    import spiceypy as sp
    spice.load_default()
    if scale == "TDB":
        return sec
    sec = sec + {"GPS": 19.0, "A1": -0.0343817}.get(scale, 0.0)          # TAI - GPS; TAI - A.1 (GMAT Mathematical Specification)
    return np.array([sp.unitim(float(q), "TDT" if scale == "TT" else "TAI", "TDB") for q in sec])


def _date(n):
    """Calendar date of the day that starts at GMAT's modified Julian date n + 0.5 (0.0 is noon of 1941-01-05)."""
    import datetime
    return (datetime.date(1941, 1, 6) + datetime.timedelta(n)).isoformat()


def _seconds(table, time, epoch, tstar, scale, pair=None):
    if time == "date":
        t = np.array([spice.epoch(s, "TAI" if scale == "A1" else scale) for s in table.times])
        return t - 0.0343817 if scale == "A1" else t
    try:
        v = np.array([float(s.replace("D", "E").replace("d", "e")) for s in table.times])
    except ValueError:
        raise ValueError("the time column holds dates, not numbers" if _ISO.fullmatch(table.times[0]) else "the time column is not made of numbers") from None
    if time == "JD":
        return (v - 2451545.0) * DAY                                 # TDB
    if time == "ET":
        return v
    if time == "MJD":                                                # GMAT: JD - 2,430,000, at most 45,000 until 2064
        v = v - 29_999.5 if np.median(v) > 45_000 else v             # usual: JD - 2,400,000.5
        if scale == "UTC":
            day = np.floor(v - 0.5)
            return np.array([spice.epoch(f"{_date(int(d))}T00:00:00") + q for d, q in zip(day, (v - 0.5 - day) * DAY)])
        return _of_scale((v - 21545.0) * DAY, scale)
    et0, v = spice.epoch(epoch, scale), v * {"s": 1.0, "h": 3600.0, "d": DAY, "TU": tstar}[time]
    if pair is None:
        return et0 + v
    tau = v / tstar
    room = 1.2 * tstar
    return synodic.Turned(pair, et0, et0 + room * (tau.max() if tau.max() > -tau.min() else tau.min())).time(tau)


def read_table(path, *, frame=None, time=None, length=None, epoch="2028-03-01", scale=None) -> Own:
    """A trajectory from a table of states. What is not given is taken from the header (`look`).

    frame   key of VIEWS, or a synodic.Frame
    time    key of TIMES; "s", "h", "d" and "TU" count from `epoch`
    length  key of LENGTHS. "LU" are the units of a synodic frame. Kilometres in a synodic frame are divided by the mean distance of
            the two bodies, as for the output of a circular three-body program. Modified Julian dates count from JD 2,400,000.5, or from
            JD 2,430,000 as GMAT's do; which one it is follows from the size, for dates from 1983 to 2063.
    scale   time scale of dates: UTC, TDB, TT, TAI, GPS or A1 (GMAT). Julian dates are in TDB.

    Times that count from `epoch` in a synodic frame are taken as the output of a circular three-body program: divided by its constant
    unit of time T* they are the angle by which the two bodies have turned, and each state gets the date at which the real pair has
    turned by this angle. Positions and velocities then still belong together, which they do not with t = epoch + tau T*."""
    t = path if isinstance(path, Table) else look(path)
    time, length, scale = time or t.time, length or t.length, scale or t.scale
    f = VIEWS[frame or t.frame] if not isinstance(frame, Frame) else frame
    notes, X = [], t.x.copy()
    if not f.synodic and "LU" in (length, "LU" if time == "TU" else ""):
        raise ValueError("units of the frame exist only in a synodic frame: choose one, or choose km and seconds")
    m = _circular(f) if f.synodic else None
    et = _seconds(t, time, epoch, m.tstar if m else 1.0, scale, f if f.synodic else None)
    if length == "m":
        X /= 1000.0
    if length == "au":
        X *= np.r_[[C.AU] * 3, [C.AU / DAY] * 3][:X.shape[1]]
    order = np.argsort(et, kind="stable")
    if X.shape[1] == 3:
        if len(X) < 4 or (np.diff(et[order]) <= 0).any():
            raise ValueError("without velocities at least four states at different times are needed")
        from scipy.interpolate import CubicSpline
        sp3 = CubicSpline(et[order] - et[order][0], X[order])
        et, X = et[order], np.hstack([X[order], sp3(et[order] - et[order][0], 1)])
        if f.synodic:                                                 # slope per unit of the time of the frame
            tau = synodic.Turned(f, et[0], et[-1]).angle(et)
            X[:, 3:] = CubicSpline(tau, X[:, :3])(tau, 1) * (m.vstar / m.lstar if length != "LU" else 1.0)
        notes.append("The file has no velocities; they are the slopes of a cubic spline through the positions.")
    if not f.synodic:
        return _finish(Own(et, X, f, t.name, f, [0], notes))
    if length != "LU":
        X = m.from_dim(X)
        notes.append(f"Kilometres in this frame are divided by the mean distance, {m.lstar:,.0f} km.")
    if time in ("s", "h", "d", "TU"):
        notes.append("Each state has the date at which the two bodies have turned by its time in units of the frame.")
    g = VIEWS[f"J2000/{'EARTH' if 'EARTH' in f.pair or 'EARTH_BARYCENTER' in f.pair else 'SUN'}"]
    return _finish(Own(et, synodic.convert_many(X, et, f, g), g, t.name, f, [0], notes))


def read(path, **options) -> Own:
    """An OEM or a table, whichever the file is."""
    return read_oem(path) if is_oem(path) else read_table(path, **options)


def is_oem(path) -> bool:
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        head = f.read(4000)
    return "CCSDS_OEM_VERS" in head or "META_START" in head or head.lstrip().startswith("<?xml")


def write(own: Own, path, frame=None):
    """The trajectory in another frame: a CCSDS OEM when the name ends in .oem (axes that do not turn), otherwise a table."""
    f = VIEWS.get(frame, frame) or own.frame
    X, path = own.view(f), Path(path)
    if path.suffix.lower() == ".oem":
        if f.synodic:
            raise ValueError("a CCSDS OEM needs axes that do not turn; save a table (.csv) or choose another frame")
        return export.write_oem(path, own.et, X, center=f.centre, frame="EME2000" if f.axes == "J2000" else f.axes, object_name=Path(own.name).stem or "HALO-SC")
    u = ("LU", "LU/TU") if f.synodic else ("km", "km/s")
    rows = [f"# {f.name}", "date (UTC)," + ",".join([*(f"{q} [{u[0]}]" for q in "xyz"), *(f"v{q} [{u[1]}]" for q in "xyz")])]
    rows += [d + "," + ",".join(f"{v:.15g}" for v in x) for d, x in zip(spice.et2utc(own.et, "ISOC", 6), X)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def bodies_near(own: Own, frame, reach=1.5) -> dict:
    """Positions (n, 3) in another frame of the Sun, the Moon and the planets that come close to the trajectory, or belong to the frame.
    `reach` is in half sizes of the trajectory."""
    f = VIEWS.get(frame, frame)
    X = own.view(f)[:, :3]
    size = float(np.ptp(X, axis=0).max()) / 2
    out = {}
    for b in ("SUN", "MOON", *PLANETS):
        name = b if b in ("SUN", "MOON", "EARTH", "MERCURY", "VENUS") else f"{b}_BARYCENTER"
        P = synodic.convert_many(spice.state(name, own.et, own.frame.centre, own.frame.axes), own.et, own.frame, f)[:, :3]
        mine = b in {q.replace("_BARYCENTER", "") for q in (*f.pair, f.centre)}
        if np.linalg.norm(P - X, axis=1).min() < reach * size * (1.6 if mine else 1.0):
            out[b] = P
    return out


def length_unit(own: Own, frame) -> float:
    """Kilometres in one unit of length of a frame, in the middle of the trajectory."""
    f = VIEWS.get(frame, frame)
    return 1.0 if not f.synodic else float(np.linalg.norm(spice.state(f.pair[1], float(own.et[len(own) // 2]), f.pair[0])[:3]))


# ------------------------------------------------------------------ Halo's models
def _circular(f: Frame) -> CR3BP:
    return CR3BP.system(SYSTEMS["SE" if f.key == "SE*" else f.key])


def _nbody(own: Own, *, j2, slot=6) -> EphemerisNBody:
    """Point masses on the paths of DE440, relative to the centre of the file; with the oblateness of the Earth at the Earth."""
    c = own.frame.centre.replace("_BARYCENTER", "")
    bodies = tuple(b for b in ("SUN", "MOON", *PLANETS) if b != c)
    if c != own.frame.centre:                                       # a planet given by its barycentre
        c = own.frame.centre
    days = float(own.days[-1])
    size = float(np.median(np.linalg.norm(own.x[:, :3], axis=1)))
    earth = c == "EARTH" and j2
    return EphemerisNBody(center=c, bodies=bodies, et_ref=float(own.et[0]), lstar=max(size, 1000.0), frame=own.frame.axes, span=(-1.0, days + 1.0),
                          j2=1.08262668e-3 if earth else 0.0, j2_radius=C.RADIUS["EARTH"] if earth else 0.0,
                          pole=(0.0, 0.0, 1.0) if own.frame.axes == "J2000" else tuple(spice.xform("J2000", own.frame.axes, 0.0)[:3, 2]), slot=slot)


@dataclass
class Flight:
    """The start of the file flown with one of Halo's models, at the times of the file."""
    key: str
    name: str
    x: np.ndarray                                 # states in the frame of the file [km, km/s], NaN after a collision
    km: np.ndarray                                # distance from the file
    ms: np.ndarray                                # difference of the velocities [m/s]


def models_for(own: Own, j2=None) -> list:
    """[(key, name)] of the models that suit the file; the pair of the circular problem comes from where the trajectory is.
    The oblateness J2 of the Earth is used when it makes the last model follow the file better (j2=None), always, or never."""
    c = own.frame.centre.replace("_BARYCENTER", "")
    out = [("two", f"Two bodies: {_the(c)} alone")]
    pair = pair_for(own)
    if pair:
        a, b = (_the(q) for q in VIEWS[pair].pair)
        out.append(("circular", f"Circular three-body problem: {a} and {b}"))
    j2 = c == "EARTH" and not (own.source is not None and own.source.synodic) and (has_j2(own) if j2 is None else bool(j2))
    out.append(("nbody+j2" if j2 else "nbody", "The Sun, the Moon and the planets on the paths of DE440" + (", and the oblateness of the Earth" if j2 else "")))
    return out


def _pieces(own):
    """First and last points of about 200 pieces of the file."""
    n = len(own)
    g = max(1, (n - 1) // 200)
    a = np.arange(0, n - 1, g)
    b = np.minimum(a + g, n - 1)
    ok = own.et[b] > own.et[a]
    return a[ok], b[ok]


def has_j2(own: Own) -> bool:
    """Whether the file was flown with the oblateness of the Earth: the pieces on which it makes the largest difference decide."""
    if own.frame.centre != "EARTH":
        return False
    a, b = _pieces(own)
    t = np.stack([own.et[a], own.et[b]], axis=1)
    X = [_onward(own, key, own.x[a], t)[:, :3] for key in ("nbody", "nbody+j2")]
    miss = [np.linalg.norm(q - own.x[b, :3], axis=1) for q in X]
    top = np.argsort(-np.nan_to_num(np.linalg.norm(X[1] - X[0], axis=1)))[:15]
    return bool(np.median(miss[1][top] / np.maximum(miss[0][top], 1e-12)) < 1.0)


def pair_for(own: Own):
    c = own.frame.centre.replace("_BARYCENTER", "")
    if own.source is not None and own.source.synodic:
        return "SE" if own.source.key == "SE*" else own.source.key
    if c in ("EARTH", "MOON"):
        far = np.linalg.norm(own.view("J2000/EARTH")[:, :3], axis=1).max()
        return "EM" if far < 700_000.0 else "SE"
    if c == "SUN":
        near = [(np.linalg.norm(own.x[:, :3] - spice.state(b, own.et, "SUN", own.frame.axes)[:, :3], axis=1).min(), k)
                for b, k in (("EARTH", "SE"), ("MARS", "SM"), ("JUPITER", "SJ"))]
        return min(near)[1]
    return {"MARS": "SM", "JUPITER": "SJ"}.get(c)


def _two(own: Own) -> TwoBody:
    c = own.frame.centre
    return TwoBody(mu=spice.gm(c), center=c, frame=own.frame.axes)


def _flown(m, x0, tau, kicks=()):
    """States at the times tau from x0 at tau[0], with the velocity changes kicks = [(tau, dv)]; NaN where the model could not go
    on (into a body)."""
    out = np.full((len(tau), 6), np.nan)
    x, now, k = np.asarray(x0, float), float(tau[0]), 0
    out[0] = x
    for at, dv in [*((t, d) for t, d in sorted(kicks, key=lambda q: q[0]) if tau[0] <= t < tau[-1]), (float(tau[-1]), None)]:
        n = int(np.searchsorted(tau, at, side="right"))
        if at > now:
            want = np.append(tau[k + 1:n], at)
            s = propagate(m, x, now, at, t_eval=want)
            if s.status < 0 or len(s.x) < len(want):
                g = min(len(s.x), n - k - 1)
                out[k + 1:k + 1 + g] = s.x[:g]
                return out
            out[k + 1:n] = s.x[:n - k - 1]
            x = s.x[-1].copy()
        if dv is not None:
            x = x + np.r_[0.0, 0.0, 0.0, dv]
        now, k = at, n - 1
    return out


class _Circular:
    """The circular problem of a pair, and the way in and out of it for the states of a file.

    A file in a synodic frame came from there: the states go into this frame, and the time is the angle by which the real pair has
    turned. For any other file the second body goes on along a circle, from its place on the date, at its distance L of that moment
    and with T = sqrt(L^3/GM), GM of both bodies together. Position and velocity relative to the body `base` are kept, so the
    attraction of both bodies is the true one at the start."""

    def __init__(self, own: Own):
        self.own, self.f = own, VIEWS[pair_for(own)]
        self.m = _circular(self.f)
        self.on_date = not (own.source is not None and own.source.synodic)
        if self.on_date:
            p1, p2 = self.f.pair
            self.mu, self.gm = synodic.pair_mu(self.f), spice.gm(p1) + spice.gm(p2)
            self.m = CR3BP(mu=self.mu, lstar=self.m.lstar, tstar=self.m.tstar, primaries=self.m.primaries)
            c = own.frame.centre
            self.second = c == "MOON" if self.f.key == "EM" else c != "SUN"
            self.base = p2 if self.second else p1
        else:
            self.turned = synodic.Turned(self.f, own.et[0], own.et[-1])

    def _offset(self, et):
        o = self.own.frame
        return 0.0 if self.base == o.centre else spice.state(self.base, et, o.centre, o.axes)

    def kick(self, et, et0, dv):
        """A velocity change [km/s] at et in the axes and units of the model that started at et0."""
        p1, p2 = self.f.pair
        s = spice.state(p2, et0 if self.on_date else et, p1, self.own.frame.axes)
        L, h = np.linalg.norm(s[:3]), np.cross(s[:3], s[3:])
        i, k = s[:3] / L, h / np.linalg.norm(h)
        w = np.array([i, np.cross(k, i), k]) @ dv / L
        if not self.on_date:
            return w * L**2 / np.linalg.norm(h)
        T = np.sqrt(L**3 / self.gm)
        a = (et - et0) / T
        return T * np.array([np.cos(a) * w[0] + np.sin(a) * w[1], -np.sin(a) * w[0] + np.cos(a) * w[1], w[2]])

    def fly(self, x, et, onward):
        """x (n, 6) at et (n,) -> the states onward(X, tau) gives, back in the frame of the file; tau(t) goes with it."""
        x, et = np.atleast_2d(x), np.atleast_1d(np.asarray(et, float))
        if not self.on_date:
            a = self.turned.angle(et)
            X, t = onward(synodic.convert_many(x, et, self.own.frame, self.f), lambda t: self.turned.angle(t) - a)
            return _where(X, lambda ok: synodic.convert_many(X[ok], t[ok], self.f, self.own.frame))
        p1, p2 = self.f.pair
        s = spice.state(p2, et, p1, self.own.frame.axes)
        L = np.linalg.norm(s[:, :3], axis=1)[:, None]
        h = np.cross(s[:, :3], s[:, 3:])
        i, k = s[:, :3] / L, h / np.linalg.norm(h, axis=1)[:, None]
        C_ = np.stack([i, np.cross(k, i), k], axis=1)                  # rows: axes of the pair on the date
        T = np.sqrt(L**3 / self.gm)
        d = x - self._offset(et)
        q, v = np.einsum("nij,nj->ni", C_, d[:, :3]) / L, np.einsum("nij,nj->ni", C_, d[:, 3:]) * T / L
        z = np.array([0.0, 0.0, 1.0])
        at = np.array([(1.0 if self.second else 0.0) - self.mu, 0.0, 0.0])
        tau = lambda t: (t - et) / T[:, 0]  # noqa: E731
        X, t = onward(np.hstack([q + at, v - np.cross(z, q)]), tau)
        a = tau(t)
        q = X[:, :3] - at
        v = X[:, 3:] + np.cross(z, q)
        c, n = np.cos(a), np.sin(a)
        turn = lambda w: np.stack([c * w[:, 0] - n * w[:, 1], n * w[:, 0] + c * w[:, 1], w[:, 2]], axis=1)  # noqa: E731
        if len(C_) == 1:
            C_ = np.broadcast_to(C_, (len(X), 3, 3))
        back = lambda w: np.einsum("nji,nj->ni", C_, turn(w))  # noqa: E731
        return np.hstack([back(q) * L, back(v) * L / T]) + self._offset(t)


def _where(X, fn):
    out, ok = np.full_like(X, np.nan), np.isfinite(X[:, 0])
    if ok.any():
        out[ok] = fn(ok)
    return out


def _onward(own: Own, key, x, et):
    """Each state x (n, 6) at et (n, 2)[:, 0] flown to et[:, 1] with a model; the frame of the file, km and km/s."""
    if key == "circular":
        p = _Circular(own)

        def go(X, tau):
            r = propagate_batch(p.m, X, 0.0, tau(et[:, 1]))
            return np.where((r.status >= 0)[:, None], r.xf, np.nan), et[:, 1]
        return p.fly(x, et[:, 0], go)
    m = _two(own) if key == "two" else _nbody(own, j2=key == "nbody+j2")
    zero = float(own.et[0])
    r = propagate_batch(m, m.from_dim(x), (et[:, 0] - zero) / m.tstar, (et[:, 1] - zero) / m.tstar)
    return np.where((r.status >= 0)[:, None], m.to_dim(r.xf), np.nan)


def compare(own: Own, *, start=0, days=None, j2=None, burns=()) -> list[Flight]:
    """The state number `start` of the file flown with each model of `models_for`, for `days` (None: to the end).

    Where the file has two states at one moment (a burn), the flight starts with the second one. `burns` are flown too: those of
    `intervals`, each as one change of the velocity."""
    et0 = float(own.et[start])
    start = int(np.searchsorted(own.et, et0, side="right")) - 1
    last = len(own) if days is None else int(np.searchsorted(own.et, et0 + days * DAY + 1e-6))
    part = replace(own, et=own.et[start:last], x=own.x[start:last], starts=[0])
    if len(part) < 2:
        raise ValueError("no other state of the file is in this time")
    times, back = np.unique(part.et, return_inverse=True)
    later = [(b.et, np.asarray(b.dv, float) / 1e3) for b in burns if et0 < b.et < times[-1]]
    out = []
    for key, name in models_for(own, j2):
        if key == "circular":
            p = _Circular(part)
            Y = p.fly(part.x[0], et0, lambda X, tau: (_flown(p.m, X[0], tau(times), [(float(np.ravel(tau(np.array([t])))[0]), p.kick(t, et0, dv)) for t, dv in later]), times))
        else:
            m = _two(own) if key == "two" else _nbody(part, j2=key == "nbody+j2")
            Y = m.to_dim(_flown(m, m.from_dim(part.x[0]), (times - et0) / m.tstar, [((t - et0) / m.tstar, dv / m.vstar) for t, dv in later]))
        X = Y[back]
        d = X - part.x
        out.append(Flight(key, name, X, np.linalg.norm(d[:, :3], axis=1), 1e3 * np.linalg.norm(d[:, 3:], axis=1)))
    return out


@dataclass
class Burn:
    et: float
    dv: np.ndarray                                # [m/s], axes of the frame of the file
    first: int                                    # the burn is between the points `first` and `last` of the file
    last: int
    gap_km: float                                 # distance left between the two paths where they are closest; NaN for a long burn

    @property
    def size(self):
        return float(np.linalg.norm(self.dv))


def intervals(own: Own, *, j2=None) -> dict:
    """From each point of the file to the next with every model: how well the file follows gravity, and its burns.

    For the interval k the state x_k is flown to t_(k+1); file - model there is dr, dv. Where dv stands out there is a burn. The path
    from x_k forwards and the path from x_(k+1) backwards meet at the moment of the burn, and their velocities differ by it. A burn
    over several intervals is the sum of their dv, at the mean time.

    Returns dict(best, models): for each model `ms` = |dv| [m/s], `km` = |dr| and `unexplained`. For this the file is cut into about
    200 pieces, and |dr| at the end of a piece is divided by the distance from a straight line, |x_end - x_start - v_start dt|; the
    median is 0 if the model bends the path exactly as the file does, and about 1 or more if the units, the scale of the time or the
    central body are wrong. Wrong axes or a wrong date show less where one body dominates (1e-5 on a geostationary orbit). `best` is the key of the model with the smallest value; `burns` are found with it."""
    n = len(own)
    et = np.stack([own.et[:-1], own.et[1:]], axis=1)
    dt = et[:, 1] - et[:, 0]
    far, to = _pieces(own)                                          # longer than an interval: over a short one the rounding of the times is larger
    line = np.linalg.norm(own.x[to, :3] - own.x[far, :3] - own.x[far, 3:] * (own.et[to] - own.et[far])[:, None], axis=1)
    go = dt > 0
    out = {}
    for key, name in models_for(own, j2):
        d = np.empty((n - 1, 6))
        d[~go] = own.x[1:][~go] - own.x[:-1][~go]
        if go.any():
            d[go] = own.x[1:][go] - _onward(own, key, own.x[:-1][go], et[go])
        km = np.linalg.norm(d[:, :3], axis=1)
        miss = np.linalg.norm(own.x[to, :3] - _onward(own, key, own.x[far], np.stack([own.et[far], own.et[to]], axis=1))[:, :3], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(line > 0, np.where(np.isfinite(miss), miss / line, np.inf), np.nan)      # inf: the model ends in a body
        q = q[~np.isnan(q)]
        out[key] = dict(name=name, d=d, km=km, ms=1e3 * np.linalg.norm(d[:, 3:], axis=1), unexplained=float(np.median(q)) if len(q) else np.nan)
    best = min(out, key=lambda k: (np.inf if np.isnan(out[k]["unexplained"]) else out[k]["unexplained"]))
    return dict(best=best, models=out, burns=_burns(own, best, out[best]) if out[best]["unexplained"] < WRONG else [])


WRONG = 0.3                                        # more than this part of the bending unexplained: something in the inputs is wrong
DOUBTFUL = 3e-3                                    # more than this: other axes or time scale than given, or other forces


def _burns(own, key, m, least_ms=0.02):
    """Intervals whose velocity change stands out from the others; neighbours are one burn."""
    ms = m["ms"]
    mid = np.nanmedian(ms)
    spread = 1.4826 * np.nanmedian(np.abs(ms - mid))
    hit = np.nonzero(ms > max(least_ms, 5.0 * mid, mid + 12.0 * spread))[0]
    out = []
    for run in np.split(hit, np.nonzero(np.diff(hit) > 1)[0] + 1) if len(hit) else []:
        k, end = int(run[0]), int(run[-1]) + 1
        if own.et[k] == own.et[end]:
            out.append(Burn(float(own.et[k]), 1e3 * m["d"][k, 3:], k, end, 0.0))
        elif len(run) == 1:
            out.append(_meeting(own, key, k))
        else:
            out.append(Burn(float(np.average(own.et[run + 1], weights=ms[run])), 1e3 * m["d"][run, 3:].sum(axis=0), k, end, np.nan))
    return out


def _meeting(own, key, k, n=41):
    """The moment between the points k and k + 1 at which the path forwards and the path backwards are closest."""
    a, b = own.et[k], own.et[k + 1]
    lo, hi = a, b
    for _ in range(5):
        t = np.linspace(lo, hi, n)
        ahead = _onward(own, key, np.tile(own.x[k], (n, 1)), np.stack([np.full(n, a), t], axis=1))
        back = _onward(own, key, np.tile(own.x[k + 1], (n, 1)), np.stack([np.full(n, b), t], axis=1))
        d = back - ahead
        gap = np.linalg.norm(d[:, :3], axis=1)
        i = int(np.nanargmin(gap))
        lo, hi = t[max(i - 1, 0)], t[min(i + 1, n - 1)]
    return Burn(float(t[i]), 1e3 * d[i, 3:], k, k + 1, float(gap[i]))
