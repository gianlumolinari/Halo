"""Trajectories of flown missions for display: catalogue (manifest written by
tools/fetch_mission_kernels.py), kernel loading, sampling in three frames and
automatic detection of planetary encounters.

Frames: 'sun' (heliocentric ecliptic J2000), 'earth' (geocentric ecliptic
J2000), 'sun-earth' (rotating: Earth at the origin, x away from the Sun, z
along the Earth's orbital angular momentum). States are km and km/s.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import constants as C
from . import spice

ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIR = ROOT / "kernels" / "missions"
MANIFEST = Path(__file__).resolve().parent / "data" / "missions.json"
PLANETS = ("MERCURY", "VENUS", "EARTH", "MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE")
FLYBY_KM = {"MERCURY": 2e5, "VENUS": 6e5, "EARTH": 1e6, "MARS": 6e5, "JUPITER": 5e7, "SATURN": 5e7,
            "URANUS": 2e7, "NEPTUNE": 3e7, "MOON": 1e5}


def catalogue() -> list:
    """Missions with their kernel provenance.

    Fields added here (not stored in the manifest):
      ``available`` — kernel file is on disk.
      ``coverage_days_remaining`` — ``coverage[1] - now`` in days;
        negative when the recorded kernel coverage ends in the past.
      ``stale`` — True when the kernel's coverage ends before today; the
        Missions page surfaces this so the user can refresh.
    """
    import time
    if not MANIFEST.exists():
        return []
    out = json.loads(MANIFEST.read_text(encoding="utf-8"))
    # Seconds past J2000 of "now" (TAI/TDB offsets below 70 s; days-level check is fine).
    now_et = (time.time() - 946727935.0)                      # 2000-01-01 12:00 UTC ≈ J2000 TDB
    for e in out:
        e["available"] = (KERNEL_DIR / e["file"]).exists()
        remaining_s = float(e.get("coverage", [0.0, 0.0])[1]) - now_et
        e["coverage_days_remaining"] = remaining_s / 86400.0
        # Only ongoing missions can be stale: if the mission has ended, the kernel
        # ending in the past is expected, not a problem to refresh.
        e["stale"] = (e["coverage_days_remaining"] < 0.0) and not bool(e.get("ended", False))
    return out


def entry(name):
    return next((e for e in catalogue() if e["name"] == name), None)


def load(e):
    spice.activate(KERNEL_DIR / e["file"], int(e["id"]))


def trajectory(name, n=3000, frame="sun", span=None):
    """Sampled trajectory over the kernel coverage (or span = (et0, et1)):
    times [MJD2000], positions [km] and speeds [km/s] in the frame, encounters,
    and the planets to draw."""
    e = entry(name)
    if e is None or not e["available"]:
        raise FileNotFoundError(f"{name}: kernel not downloaded (python tools/fetch_mission_kernels.py)")
    load(e)
    et0, et1 = span or e["coverage"]
    et = np.linspace(et0 + 60.0, et1 - 60.0, n)
    X = np.array(spice.state(str(e["id"]), list(et), "SUN", "ECLIPJ2000"))
    # encounters on a denser grid (flybys last hours to days)
    nd = int(min(60000, max(n, (et1 - et0) / (0.25 * C.DAY))))
    etd = np.linspace(et0 + 60.0, et1 - 60.0, nd)
    enc = encounters(e, etd, np.array(spice.state(str(e["id"]), list(etd), "SUN", "ECLIPJ2000")))
    E = np.array(spice.state("EARTH", list(et), "SUN", "ECLIPJ2000"))
    pos = to_frame(X, E, frame)
    rmax = float(np.max(np.linalg.norm(X[:, :3], axis=1))) / C.AU
    show = [p for p in PLANETS if C.SMA.get(p, 0) / C.AU <= 1.3 * rmax or p == "EARTH"]
    return dict(name=name, id=e["id"], t=spice.et_to_mjd2000(et), x=pos, helio=X, speed=np.linalg.norm(X[:, 3:], axis=1),
                encounters=enc, planets=show, frame=frame, source=e["source"], note=e["note"])


def to_frame(X, E, frame):
    if frame == "sun":
        return X[:, :3]
    rel = X[:, :3] - E[:, :3]
    if frame == "earth":
        return rel
    xh = E[:, :3] / np.linalg.norm(E[:, :3], axis=1)[:, None]               # Sun -> Earth (x away from the Sun)
    h = np.cross(E[:, :3], E[:, 3:])
    zh = h / np.linalg.norm(h, axis=1)[:, None]
    yh = np.cross(zh, xh)
    return np.c_[np.sum(rel * xh, 1), np.sum(rel * yh, 1), np.sum(rel * zh, 1)]


def encounters(e, et, X):
    """Closest approaches to the planets and the Moon below a body-specific
    distance, refined on a fine grid around each sampled minimum. A pass
    bound to the body (negative two-body energy) is an orbit, not a flyby:
    only the first periapsis of an orbit phase is kept (kind 'orbit')."""
    out = []
    for body in (*PLANETS, "MOON"):
        in_orbit = False
        P = np.array(spice.state(body, list(et), "SUN", "ECLIPJ2000"))
        d = np.linalg.norm(X[:, :3] - P[:, :3], axis=1)
        idx = [i for i in range(1, len(d) - 1) if d[i] <= d[i - 1] and d[i] <= d[i + 1] and d[i] < FLYBY_KM[body]]
        for i in idx:
            tt = np.linspace(et[i - 1], et[i + 1], 400)
            xs = np.array(spice.state(str(e["id"]), list(tt), "SUN", "ECLIPJ2000"))
            ps = np.array(spice.state(body, list(tt), "SUN", "ECLIPJ2000"))
            dd = np.linalg.norm(xs[:, :3] - ps[:, :3], axis=1)
            k = int(np.argmin(dd))
            R = C.RADIUS.get(body, 0.0)
            vr = float(np.linalg.norm(xs[k, 3:] - ps[k, 3:]))
            bound = 0.5 * vr**2 - C.GM[body] / dd[k] < 0
            if bound and in_orbit:
                continue
            in_orbit = bound
            out.append(dict(body=body, kind="orbit" if bound else "flyby", et=float(tt[k]),
                            date=spice.et2utc(float(tt[k]), "ISOC", 0)[:16],
                            distance_km=float(dd[k]), altitude_km=float(dd[k] - R), speed_rel=vr))
    return sorted(out, key=lambda q: q["et"])
