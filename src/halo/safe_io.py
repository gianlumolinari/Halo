"""Safe, pickle-free serialization for cache and GUI result payloads.

Payloads are stored as a single ZIP/NPZ archive containing:
  * ``__manifest__.json`` — recursive JSON tree with compact type tags
  * ``arr_0``, ``arr_1``, ... — raw NumPy arrays (loaded with ``allow_pickle=False``)

Only explicitly allowlisted astrodynamics classes are reconstructed; loading an
untrusted file can never execute arbitrary code.
"""
from __future__ import annotations

import datetime as _dt
import io
import json
import zipfile
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _encode_dataclass(obj, enc) -> dict:
    return {f.name: enc(getattr(obj, f.name)) for f in fields(obj)}


def _encode(obj: Any, arrays: list[np.ndarray]) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float):
            if np.isnan(obj):
                return {"__t__": "nan"}
            if np.isinf(obj):
                return {"__t__": "inf" if obj > 0 else "-inf"}
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return _encode(float(obj), arrays)
    if isinstance(obj, (complex, np.complexfloating)):
        return {"__t__": "complex", "r": _encode(float(obj.real), arrays), "i": _encode(float(obj.imag), arrays)}
    if isinstance(obj, bytes):
        import base64
        return {"__t__": "bytes", "v": base64.b64encode(obj).decode("ascii")}
    if isinstance(obj, Path):
        return {"__t__": "path", "v": str(obj)}
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return {"__t__": "datetime" if isinstance(obj, _dt.datetime) else "date", "v": obj.isoformat()}
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            return {"__t__": "objarr", "shape": list(obj.shape), "v": [_encode(x, arrays) for x in obj.ravel().tolist()]}
        idx = len(arrays)
        arrays.append(np.ascontiguousarray(obj))
        return {"__t__": "arr", "i": idx}
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            if "__t__" in obj:
                return {"__t__": "dict", "v": [[_encode(k, arrays), _encode(v, arrays)] for k, v in obj.items()]}
            return {k: _encode(v, arrays) for k, v in obj.items()}
        return {"__t__": "dict", "v": [[_encode(k, arrays), _encode(v, arrays)] for k, v in obj.items()]}
    if isinstance(obj, list):
        return [_encode(x, arrays) for x in obj]
    if isinstance(obj, tuple):
        return {"__t__": "tuple", "v": [_encode(x, arrays) for x in obj]}
    if isinstance(obj, set):
        return {"__t__": "set", "v": [_encode(x, arrays) for x in obj]}
    if isinstance(obj, slice):
        return {"__t__": "slice", "v": [obj.start, obj.stop, obj.step]}

    # Allowlisted halo types
    cls = type(obj)
    mod, name = cls.__module__, cls.__name__
    if mod.startswith("halo.models") and hasattr(obj, "to_dict"):
        return {"__t__": "halo.model", "v": _encode(obj.to_dict(), arrays)}
    qual = f"{mod}.{name}"
    if qual in _ALLOWLIST_DATACLASSES and is_dataclass(obj):
        extra = {k: v for k, v in getattr(obj, "__dict__", {}).items()
                 if k not in {f.name for f in fields(obj)} and not k.startswith("_")}
        rec = {"__t__": "halo.dc", "c": qual, "v": _encode_dataclass(obj, lambda x: _encode(x, arrays))}
        if extra:
            rec["e"] = _encode(extra, arrays)
        return rec
    if qual == "halo.trajectory.Trajectory":
        segs = []
        for s in obj.segments:
            segs.append(dict(meta=s.meta(), x0=_encode(s.x0, arrays), samples=_encode(s.samples, arrays),
                             stm=_encode(s.stm, arrays)))
        return {"__t__": "halo.traj", "meta": _encode(obj.to_dict(), arrays), "segs": segs}
    if qual == "halo.analysis.LaunchVehicle":
        return {"__t__": "halo.lv", "name": obj.name, "c3": _encode(obj.c3, arrays), "mass": _encode(obj.mass, arrays)}
    if hasattr(obj, "to_dict") and mod.startswith("halo."):
        return {"__t__": "halo.todict", "c": qual, "v": _encode(obj.to_dict(), arrays)}
    raise TypeError(f"safe_io: unsupported type {qual!r}")


# Explicitly allowlisted dataclasses that can appear in cached service payloads.
_ALLOWLIST_DATACLASSES: set[str] = {
    "halo.cr3bp.PeriodicOrbit",
    "halo.cr3bp.OrbitFamily",
    "halo.cr3bp.Manifold",
    "halo.cr3bp.Connection",
    "halo.cr3bp.Bridge",
    "halo.tori.InvariantCircle",
    "halo.tori.TorusManifold",
    "halo.discovery.SymOrbit",
    "halo.discovery.SymFamily",
    "halo.discovery.System",
    "halo.mga.Body",
    "halo.mga.MGAProblem",
    "halo.orbit.Body",
    "halo.orbit.Elements",
    "halo.orbit.Eclipse",
    "halo.orbit.EclipseEvent",
    "halo.orbit.Pass",
    "halo.bodies.BodyData",
    "halo.time.Epoch",
    "halo.time.EOPRecord",
    "halo.attitude.WheelBudget",
    "halo.frames.TransformStep",
    "halo.workspace.WorkspaceItem",
    "halo.lowthrust.Spacecraft",
    "halo.lowthrust.SimsFlanaganLeg",
    "halo.propagate.Event",
    "halo.propagate.EventHit",
    "halo.propagate.Solution",
    "halo.propagate.BatchResult",
    "halo.integrators.RKResult",
    "halo.integrators.AdamsResult",
    "halo.optimise.OptResult",
    "halo.shooting.ShootingResult",
    "halo.refine.Terminal",
    "halo.analysis.PeriapsisMap",
    "halo.solvers.NewtonResult",
    "halo.solvers.Family",
    "halo.trajectory.Segment",
    "halo.trajectory.Node",
    "halo.smallbody.SmallBody",
    "halo.coverage.GroundTarget",
    "halo.cyclers.CyclerRequirements",
    "halo.families.OrbitRequirements",
    "halo.campaign.CampaignConfig",
    "halo.campaign.TargetResult",
    "halo.transit.TransitSetup",
    "halo.transit.TransitSeed",
    "halo.transit.Crossing",
    "halo.transit.TransitSet",
    "halo.transit.LambertLeg",
    "halo.transit.TransitCandidate",
    "halo.workflows.Target",
    "halo.workflows.BodySet",
    "halo.workflows.MGASpec",
    "halo.gui.services.Target",                    # the name of the same classes in sessions saved before 0.7
    "halo.gui.services.BodySet",
    "halo.gui.services.MGASpec",
    "halo.gui.tray.StateItem",
    "halo.mcs.StoppingCondition",
    "halo.mcs.PropagateStep",
    "halo.mcs.ImpulsiveBurnStep",
    "halo.mcs.FiniteBurnStep",
    "halo.mcs.ControlVar",
    "halo.mcs.TargetGoal",
    "halo.mcs.TargetSequence",
    "halo.mcs.OptimizeSequence",
    "halo.mcs.MCSSegment",
    "halo.mcs.MCSResult",
}


def register_dataclass(qual: str) -> None:
    """Register an additional ``halo.*`` dataclass for safe serialization."""
    if not qual.startswith("halo."):
        raise ValueError(f"safe_io: only halo.* dataclasses may be registered (got {qual!r})")
    _ALLOWLIST_DATACLASSES.add(qual)


def _resolve_dc(qual: str):
    if qual.startswith("mdapp."):
        qual = "halo." + qual[6:]
    if qual not in _ALLOWLIST_DATACLASSES:
        raise ValueError(f"safe_io: disallowed class {qual!r}")
    import importlib
    mod_name, cls_name = qual.rsplit(".", 1)
    return getattr(importlib.import_module(mod_name), cls_name)


def _decode(obj: Any, zf: zipfile.ZipFile) -> Any:
    if isinstance(obj, list):
        return [_decode(x, zf) for x in obj]
    if not isinstance(obj, dict):
        return obj
    tag = obj.get("__t__")
    if isinstance(tag, str) and tag.startswith("mdapp."):
        tag = "halo." + tag[6:]
    if tag is None:
        return {k: _decode(v, zf) for k, v in obj.items()}
    if tag == "nan":
        return float("nan")
    if tag == "inf":
        return float("inf")
    if tag == "-inf":
        return float("-inf")
    if tag == "complex":
        return complex(_decode(obj["r"], zf), _decode(obj["i"], zf))
    if tag == "bytes":
        import base64
        return base64.b64decode(obj["v"])
    if tag == "path":
        return Path(obj["v"])
    if tag == "datetime":
        return _dt.datetime.fromisoformat(obj["v"])
    if tag == "date":
        return _dt.date.fromisoformat(obj["v"])
    if tag == "arr":
        with zf.open(f"arr_{int(obj['i'])}.npy") as f:
            return np.load(io.BytesIO(f.read()), allow_pickle=False)
    if tag == "objarr":
        arr = np.empty(len(obj["v"]), dtype=object)
        for i, v in enumerate(obj["v"]):
            arr[i] = _decode(v, zf)
        return arr.reshape(obj["shape"])
    if tag == "dict":
        return {_decode(k, zf): _decode(v, zf) for k, v in obj["v"]}
    if tag == "tuple":
        return tuple(_decode(x, zf) for x in obj["v"])
    if tag == "set":
        return {_decode(x, zf) for x in obj["v"]}
    if tag == "slice":
        return slice(*obj["v"])
    if tag == "halo.model":
        from .models import model_from_dict
        return model_from_dict(_decode(obj["v"], zf))
    if tag == "halo.dc":
        cls = _resolve_dc(obj["c"])
        kw = {k: _decode(v, zf) for k, v in obj["v"].items()}
        init_names = {f.name for f in fields(cls) if f.init}
        inst = cls(**{k: v for k, v in kw.items() if k in init_names})
        for k, v in kw.items():
            if k not in init_names:
                object.__setattr__(inst, k, v)
        for k, v in _decode(obj.get("e", {}), zf).items():
            object.__setattr__(inst, k, v)
        return inst
    if tag == "halo.traj":
        from .models import model_from_dict
        from .trajectory import Node, Segment, Trajectory
        d = _decode(obj["meta"], zf)
        segs = []
        for s in obj["segs"]:
            sm = s["meta"]
            segs.append(Segment(model=model_from_dict(sm["model"]), t0=sm["t0"], tf=sm["tf"],
                                x0=_decode(s["x0"], zf), kind=sm["kind"], frame=sm["frame"],
                                samples=_decode(s["samples"], zf), stm=_decode(s["stm"], zf),
                                provenance=sm["provenance"], id=sm["id"]))
        nodes = [Node(**n) for n in d["nodes"]]
        return Trajectory(segments=segs, nodes=nodes, scenario=d["scenario"], objective=d["objective"],
                          fidelity=d["fidelity"], created=d["created"], code_version=d["code_version"],
                          meta=d["meta"])
    if tag == "halo.lv":
        from .analysis import LaunchVehicle
        return LaunchVehicle(obj["name"], _decode(obj["c3"], zf), _decode(obj["mass"], zf))
    if tag == "halo.todict":
        return _decode(obj["v"], zf)
    raise ValueError(f"safe_io: unknown tag {tag!r}")


def dumps(obj: Any, *, compress: bool = False) -> bytes:
    """Serialize `obj` to a safe ZIP-archive byte string (no pickle)."""
    arrays: list[np.ndarray] = []
    manifest = _encode(obj, arrays)
    buf = io.BytesIO()
    comp = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(buf, "w", compression=comp) as zf:
        zf.writestr("__manifest__.json", json.dumps(manifest, separators=(",", ":")).encode("utf-8"))
        for i, arr in enumerate(arrays):
            abuf = io.BytesIO()
            np.save(abuf, arr, allow_pickle=False)
            zf.writestr(f"arr_{i}.npy", abuf.getvalue())
    return buf.getvalue()


def loads(data: bytes) -> Any:
    """Deserialize bytes written by `dumps`."""
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        manifest = json.loads(zf.read("__manifest__.json").decode("utf-8"))
        return _decode(manifest, zf)


def save(path: str | Path, obj: Any, *, compress: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = dumps(obj, compress=compress)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return path


def load(path: str | Path) -> Any:
    with zipfile.ZipFile(path, "r") as zf:
        manifest = json.loads(zf.read("__manifest__.json").decode("utf-8"))
        return _decode(manifest, zf)
