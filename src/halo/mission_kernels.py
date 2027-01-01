"""Mission trajectories bundled with Halo, read by the Missions tab of the atlas.

Every state in the files comes from JPL Horizons or from kernels of NAIF and ESA
(`tools/build_mission_data.py`). The files hold only as many states as a cubic
through positions and velocities needs to follow the source; `load_mission_kernel`
puts points on this cubic so close together that the path looks smooth. The
largest difference from the source, measured at other dates, is `check_km`.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .time import LEAP_SECONDS, TT_MINUS_TAI

KERNELS_DIR = Path(__file__).resolve().parent / "data" / "kernels"
_J2000_UTC = _dt.datetime(2000, 1, 1, 12, 0, 0, tzinfo=_dt.timezone.utc)


def et_to_utc_str(et_s: float, seconds: bool = False) -> str:
    """SPICE TDB seconds past J2000 -> ISO UTC string, with the leap seconds of its date (TDB is taken as TT: below 2 ms)."""
    at = 51544.5 + float(et_s) / 86400.0
    behind = TT_MINUS_TAI + max((s for mjd, s in LEAP_SECONDS if at >= mjd + (s + TT_MINUS_TAI) / 86400.0), default=10.0)
    dt = _J2000_UTC + _dt.timedelta(seconds=float(et_s) - behind + 0.5)          # to the nearest second: strftime cuts
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC" if seconds else "%Y-%m-%d %H:%M UTC")


MAX_TURN = 2.0          # between two points of the path that is drawn [deg]
MAX_POINTS = 120_000


def cubic(t, r, v, at):
    """Cubic Hermite interpolation: positions at the times `at` from times `t` (n,), positions `r` (n, 3) and velocities `v` (n, 3)."""
    t, at = np.asarray(t, float), np.asarray(at, float)
    i = np.clip(np.searchsorted(t, at, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    s = ((at - t[i])[:, None]) / h
    r, v = np.asarray(r, float), np.asarray(v, float)
    return ((1 + 2 * s) * (1 - s) ** 2 * r[i] + s * (1 - s) ** 2 * h * v[i] + s * s * (3 - 2 * s) * r[i + 1]
            + s * s * (s - 1) * h * v[i + 1])


def cubic_rate(t, r, v, at):
    """The velocity of the same cubic."""
    t, at = np.asarray(t, float), np.asarray(at, float)
    i = np.clip(np.searchsorted(t, at, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    s = ((at - t[i])[:, None]) / h
    r, v = np.asarray(r, float), np.asarray(v, float)
    return (6 * s * (1 - s) * (r[i + 1] - r[i]) / h + (1 - s) * (1 - 3 * s) * v[i] + s * (3 * s - 2) * v[i + 1])


def fine_times(t, v, max_turn=MAX_TURN, max_points=MAX_POINTS):
    """The times `t` and others between them, so that the velocity turns by `max_turn` degrees at most from one to the next."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    n = np.linalg.norm(v, axis=1)
    c = np.einsum("ij,ij->i", v[1:], v[:-1]) / np.maximum(n[1:] * n[:-1], 1e-30)
    a = np.degrees(np.arccos(np.clip(c, -1, 1)))
    a = np.minimum(a, 40.0)                                # a burn, not a curve
    k = np.maximum(1, np.ceil(a / max(max_turn, a.sum() / max_points))).astype(int)
    if k.sum() < 600:                                      # nearly straight: enough frames to play it
        k = np.maximum(k, int(np.ceil(600 / len(k))))
    j = np.repeat(np.arange(len(k)), k)
    m = np.concatenate([np.arange(q) for q in k])
    return np.r_[t[j] + m / k[j] * (t[j + 1] - t[j]), t[-1]]


@dataclass
class MissionKernelPhase:
    phase_id: str
    title: str
    central_body: str
    frame_label: str
    ets: np.ndarray                             # (N,) float64 seconds past J2000
    sc_r_km: np.ndarray                         # (N, 3) float32
    sc_v_km_s: np.ndarray                       # (N, 3) float32
    bodies_r_km: dict[str, np.ndarray]          # body_name -> (N, 3) float32
    extra_curves_km: dict[str, np.ndarray]      # label -> (M, 3) float32
    events: list[dict]
    summary: str
    is_impact_view: bool = False
    sc_r_rot_km: Optional[np.ndarray] = None
    extra_rot_curves_km: dict[str, np.ndarray] = field(default_factory=dict)
    rot_frame_label: str = ""
    burn_markers: list[dict] = field(default_factory=list)
    states: Optional[tuple] = None              # (times, positions, velocities) as they are in the file, from the source
    check_km: Optional[float] = None            # largest distance of the drawn path from the source at `check_dates` other dates
    check_dates: int = 0
    extent_km: Optional[float] = None           # half the width of the picture, when it is not the whole path
    source: str = ""                            # when it differs from that of the mission


@dataclass
class MissionKernelBundle:
    mission_key: str
    title: str
    source: str
    phases: list[MissionKernelPhase]
    visits: list[str] = field(default_factory=list)      # atlas keys of the bodies visited


# The day after which a trajectory is a prediction or a plan, from the header that JPL Horizons gives for the spacecraft
# (read on 23 December 2026) or from the source of the ESA kernels. Missions without an entry ended before.
KNOWN_UNTIL = {"apophis2029": "2026-12-23", "bepicolombo": "2026-12-14", "euclid": "2026-12-15", "europa_clipper": "2026-12-09", "hera": "2026-11-04", "juice": "2023-04-14",
               "lucy": "2026-11-22", "mmx": "2026-12-06", "osiris": "2025-01-27", "psyche": "2026-12-10", "roman": "2026-12-13", "solar_orbiter": "2026-12-06"}
PLANNED = ("hera", "juice")                     # the mission's plan, not an extrapolation of the tracking


def predicted_from(key: str) -> float:
    """Time (s past J2000) from which the trajectory of the mission is predicted or planned; inf if all of it was measured."""
    import datetime
    day = KNOWN_UNTIL.get(str(key).lower())
    return float("inf") if day is None else (datetime.date.fromisoformat(day) - datetime.date(2000, 1, 1)).days * 86400.0 + 43200.0


_BUNDLE_CACHE: dict[str, Optional[MissionKernelBundle]] = {}


def list_mission_kernels() -> list[str]:
    """Return all mission keys that have a bundled ``*_mission_kernel.npz`` file."""
    if not KERNELS_DIR.is_dir():
        return []
    keys = []
    for p in sorted(KERNELS_DIR.glob("*_mission_kernel.npz")):
        keys.append(p.name.replace("_mission_kernel.npz", ""))
    return keys


def has_mission_kernel(key: str) -> bool:
    return (KERNELS_DIR / f"{str(key).lower()}_mission_kernel.npz").is_file()


def load_mission_kernel(key: str) -> Optional[MissionKernelBundle]:
    k = str(key).lower()
    if k in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[k]
    path = KERNELS_DIR / f"{k}_mission_kernel.npz"
    if not path.is_file():
        _BUNDLE_CACHE[k] = None
        return None
    d = np.load(path, allow_pickle=False)

    if "format_version" in d and int(d["format_version"].reshape(-1)[0]) >= 2:
        title = str(d["title"].item())
        src = str(d["source"].item())
        n_ph = int(d["n_phases"].reshape(-1)[0])
        phases: list[MissionKernelPhase] = []
        for i in range(n_ph):
            meta = json.loads(str(d[f"p{i}_meta"].item()))
            ets, r, v = d[f"p{i}_ets"], d[f"p{i}_r"], d[f"p{i}_v"]
            states = (ets, r, v)
            if f"p{i}_bt0" in d or "check_km" in meta:       # format 3
                if not meta.get("is_impact_view"):
                    ets = fine_times(*states[::2])
                    r, v = cubic(*states, ets).astype(np.float32), cubic_rate(*states, ets).astype(np.float32)
                bodies = {bn: cubic(d[f"p{i}_bt{j}"], d[f"p{i}_b{j}"], d[f"p{i}_bv{j}"], ets).astype(np.float32)
                          for j, bn in enumerate(meta.get("body_names", []))}
            else:
                bodies = {bn: d[f"p{i}_b{j}"] for j, bn in enumerate(meta.get("body_names", []))}
            extras = {en: d[f"p{i}_e{j}"] for j, en in enumerate(meta.get("extra_names", []))}
            r_rot = d[f"p{i}_r_rot"] if f"p{i}_r_rot" in d else None
            phases.append(MissionKernelPhase(
                phase_id=meta["phase_id"],
                title=meta["title"],
                central_body=meta["central_body"],
                frame_label=meta["frame_label"],
                ets=ets,
                sc_r_km=r,
                sc_v_km_s=v,
                bodies_r_km=bodies,
                extra_curves_km=extras,
                events=meta.get("events", []),
                summary=meta.get("summary", ""),
                is_impact_view=bool(meta.get("is_impact_view", False)),
                sc_r_rot_km=r_rot,
                rot_frame_label=meta.get("rot_frame_label", ""),
                burn_markers=meta.get("burn_markers", []),
                states=states,
                check_km=meta.get("check_km"),
                check_dates=int(meta.get("check_dates", 0)),
                extent_km=meta.get("extent_km"),
                source=meta.get("source", ""),
            ))
        bundle = MissionKernelBundle(k, title, src, phases, json.loads(str(d["visits"].item())))
        _BUNDLE_CACHE[k] = bundle
        return bundle
    _BUNDLE_CACHE[k] = None
    return None


def missions_visiting(body: str) -> list[str]:
    """Keys of the bundled missions that went to this body, in alphabetical order of title."""
    b = str(body).lower()
    hit = [m for m in map(load_mission_kernel, list_mission_kernels()) if m and b in m.visits]
    return [m.mission_key for m in sorted(hit, key=lambda m: m.title.lower())]
