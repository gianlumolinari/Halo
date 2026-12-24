"""Export trajectories for checking in other tools: SPK (type 13, Hermite) and
CCSDS OEM. halo.gmat writes scripts for GMAT."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import spiceypy as sp

from . import spice


def write_spk(path, body: int, center: int, frame: str, et, states, degree: int = 7, segid="halo",
              comment: str = ""):
    """Write states (n, 6) km, km/s at TDB epochs et (n,) as an SPK type 13."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    et = np.asarray(et, float)
    states = np.asarray(states, float)
    h = sp.spkopn(str(path), "halo", 4000 if comment else 0)
    if comment:
        sp.dafac(h, [c[:80] for c in comment.splitlines()])
    sp.spkw13(h, body, center, frame, float(et[0]), float(et[-1]), segid[:40], degree, len(et), states.tolist(), et.tolist())
    sp.spkcls(h)
    return path


def write_oem(path, et, states, object_name="HALO-SC", object_id="0000-000A", center="EARTH", frame="EME2000",
              originator="halo", *, version="2.0", time_system="TDB", interpolation="HERMITE",
              interpolation_degree=7):
    """CCSDS OEM 2.0/3.0 (KVN). states (n, 6) km, km/s; et TDB seconds."""
    spice.load_default()
    ts = time_system.upper()
    fmt = f"YYYY-MM-DDTHR:MN:SC.###### ::{ts}"
    t_start = sp.timout(float(et[0]), fmt)
    t_stop = sp.timout(float(et[-1]), fmt)
    deg = min(int(interpolation_degree), max(1, len(et) - 1))
    lines = [f"CCSDS_OEM_VERS = {version}",
             f"CREATION_DATE = {_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')}",
             f"ORIGINATOR = {originator}", "", "META_START", f"OBJECT_NAME = {object_name}",
             f"OBJECT_ID = {object_id}", f"CENTER_NAME = {center}", f"REF_FRAME = {frame}", f"TIME_SYSTEM = {ts}",
             f"START_TIME = {t_start}", f"USEABLE_START_TIME = {t_start}",
             f"USEABLE_STOP_TIME = {t_stop}", f"STOP_TIME = {t_stop}",
             f"INTERPOLATION = {interpolation}", f"INTERPOLATION_DEGREE = {deg}", "META_STOP", ""]
    for t, x in zip(et, states):
        ts_str = sp.timout(float(t), fmt)
        lines.append(ts_str + " " + " ".join(f"{v: .16e}" for v in x))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)


def read_oem(path):
    """Segments of a CCSDS OEM in its text (KVN) form: a list of dict(center, frame, time_system, et, x), et in TDB seconds past
    J2000 and x in km and km/s. Accelerations and covariances are not read."""
    out, cur, where = [], None, ""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    if text.lstrip().startswith("<"):
        raise ValueError("this is the XML form of an OEM; Halo reads the text form (KVN)")
    for k, ln in enumerate(text.splitlines(), 1):
        s = ln.strip()
        if not s or s.startswith("COMMENT"):
            continue
        if s.startswith("META_START"):
            cur, where = dict(et=[], x=[]), "meta"
        elif s.startswith("META_STOP"):
            where = "data"
            missing = [a for a, b in (("CENTER_NAME", "center"), ("REF_FRAME", "frame"), ("TIME_SYSTEM", "time_system")) if b not in (cur or {})]
            if missing:
                raise ValueError(f"line {k}: the metadata have no {' and no '.join(missing)}")
            out.append(cur)
        elif s.startswith("COVARIANCE_START"):
            where = "covariance"
        elif s.startswith("COVARIANCE_STOP"):
            where = "data"
        elif where == "meta" and "=" in s:
            key, v = [q.strip() for q in s.split("=", 1)]
            cur[{"CENTER_NAME": "center", "REF_FRAME": "frame"}.get(key, key.lower())] = v
        elif where == "data":
            p = s.split()
            if len(p) not in (7, 10):
                raise ValueError(f"line {k}: a date and six numbers are expected, or nine with the acceleration")
            try:
                cur["et"].append(spice.epoch(p[0], cur["time_system"]))
                cur["x"].append([float(q) for q in p[1:7]])
            except ValueError as e:
                raise ValueError(f"line {k}: {e}") from None
    if not out:
        raise ValueError("no META_START and META_STOP: this is not a CCSDS OEM in text form")
    for c in out:
        c["et"], c["x"] = np.array(c["et"]), np.array(c["x"]).reshape(-1, 6)
    return out


def trajectory_to_spk(traj, path, body=-999, frame=None, center_id=None, degree: int = 7):
    """Write every segment of a dimensional (ephemeris or two-body km/s) trajectory
    as its own SPK type 13 segment so velocity discontinuities (burns) are preserved."""
    import warnings
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    segs = traj.ordered() if traj.is_chain() else traj.segments
    spice.load_default()
    h = sp.spkopn(str(path), "halo", 0)
    try:
        for i, s in enumerate(sorted(segs, key=lambda q: q.t0)):
            smp = s.samples
            if smp is None or len(smp) < 2:
                warnings.warn(f"trajectory_to_spk: skipping segment {s.id} with < 2 samples", RuntimeWarning, stacklevel=2)
                continue
            m = s.model
            et = np.asarray(m.et(smp[:, 0]) if hasattr(m, "et") else smp[:, 0], float)
            X = np.asarray(m.to_dim(smp[:, 1:7]), float)
            keep = np.r_[True, np.diff(et) > 1e-6]
            et, X = et[keep], X[keep]
            if len(et) < 2:
                continue
            deg = min(int(degree), 2 * len(et) - 1)
            if deg % 2 == 0:
                deg = max(1, deg - 1)
            cid = center_id or int(sp.bods2c(spice.naif(getattr(m, "center", "SUN"))))
            fr = frame or s.frame or getattr(m, "frame", "J2000")
            sp.spkw13(h, body, cid, fr, float(et[0]), float(et[-1]), f"halo-{i}"[:40], deg, len(et),
                      X.tolist(), et.tolist())
    finally:
        sp.spkcls(h)
    return path
