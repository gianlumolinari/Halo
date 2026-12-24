"""Common trajectory representation: segments (arcs) joined at nodes.

A trajectory is a directed graph. An MGA chain, a manifold arc from a
periodic orbit and an ephemeris arc are all segments, so any solution maps
directly onto a multiple-shooting problem (halo.shooting).

Serialisation: one HDF5 file per trajectory, metadata as a JSON attribute and
arrays as datasets.
"""
from __future__ import annotations

import datetime as _dt
import json
import uuid
from dataclasses import asdict, dataclass, field

import numpy as np

from . import __version__
from .models import Model, model_from_dict

SEGMENT_KINDS = ("lambert", "kepler", "numerical", "manifold", "periodic-orbit", "coast")


def _id(prefix):
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


@dataclass
class Segment:
    """One continuous arc in one model."""
    model: Model
    t0: float
    tf: float
    x0: np.ndarray
    kind: str = "numerical"
    frame: str = ""
    samples: np.ndarray | None = None      # (N, 7): t, state
    stm: np.ndarray | None = None          # Phi(tf, t0)
    provenance: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: _id("seg"))

    def __post_init__(self):
        self.x0 = np.asarray(self.x0, float)
        if not self.frame:
            self.frame = getattr(self.model, "frame", "")
        if self.kind not in SEGMENT_KINDS:
            raise ValueError(f"unknown segment kind {self.kind}")

    @property
    def duration(self):
        return self.tf - self.t0

    def propagate(self, stm=False, n=400, **kw):
        from .propagate import propagate
        tev = np.linspace(self.t0, self.tf, n)
        sol = propagate(self.model, self.x0, self.t0, self.tf, stm=stm, t_eval=tev, **kw)
        self.samples = sol.samples
        if stm:
            self.stm = sol.stm
        return sol

    @property
    def xf(self):
        if self.samples is None:
            self.propagate()
        return self.samples[-1, 1:7]

    def meta(self):
        return dict(id=self.id, model=self.model.to_dict(), t0=self.t0, tf=self.tf,
                    kind=self.kind, frame=self.frame, provenance=self.provenance)


@dataclass
class Node:
    """Where segments meet, and the constraints that hold there.

    constraints: list of dicts, e.g. {"type": "position"}, {"type": "velocity"},
      {"type": "vinf_match"}, {"type": "rp_min", "value": 6578.0},
      {"type": "on_section", "component": 1, "value": 0.0}, {"type": "jacobi", "value": 3.1}
    events: impulsive Delta-v {"type": "dv", "vector": [...], "frame": "J2000"},
      DSM, flyby parameters {"type": "flyby", "rp": ..., "beta": ...}
    """
    epoch: float
    body: str | None = None
    incoming: list = field(default_factory=list)
    outgoing: list = field(default_factory=list)
    constraints: list = field(default_factory=list)
    events: list = field(default_factory=list)
    id: str = field(default_factory=lambda: _id("node"))

    def dv(self) -> float:
        return float(sum(np.linalg.norm(e["vector"]) for e in self.events if e.get("type") in ("dv", "dsm")))


@dataclass
class Trajectory:
    segments: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    scenario: str = ""
    objective: float | None = None
    fidelity: str = ""
    created: str = field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
    code_version: str = __version__
    meta: dict = field(default_factory=dict)

    # -- construction
    def add_segment(self, seg: Segment, start: Node | None = None, end: Node | None = None) -> Segment:
        self.segments.append(seg)
        for node, lst in ((start, "outgoing"), (end, "incoming")):
            if node is not None:
                if node not in self.nodes:
                    self.nodes.append(node)
                getattr(node, lst).append(seg.id)
        return seg

    @classmethod
    def chain(cls, segments, bodies=None, **kw) -> "Trajectory":
        """Linear chain: node_i -> seg_i -> node_{i+1}."""
        tr = cls(**kw)
        bodies = bodies or [None] * (len(segments) + 1)
        nodes = [Node(epoch=segments[0].t0, body=bodies[0])]
        for i, s in enumerate(segments):
            nodes.append(Node(epoch=s.tf, body=bodies[i + 1]))
            tr.add_segment(s, nodes[i], nodes[i + 1])
        return tr

    def segment(self, sid) -> Segment:
        return next(s for s in self.segments if s.id == sid)

    def node(self, nid) -> Node:
        return next(n for n in self.nodes if n.id == nid)

    def is_chain(self) -> bool:
        return all(len(n.incoming) <= 1 and len(n.outgoing) <= 1 for n in self.nodes)

    def ordered(self):
        """Segments in chain order (for chains)."""
        start = [n for n in self.nodes if not n.incoming]
        out, node = [], start[0] if start else None
        while node is not None and node.outgoing:
            seg = self.segment(node.outgoing[0])
            out.append(seg)
            nxt = [n for n in self.nodes if seg.id in n.incoming]
            node = nxt[0] if nxt else None
        return out

    def total_dv(self) -> float:
        return float(sum(n.dv() for n in self.nodes))

    # -- serialisation
    def to_dict(self):
        return dict(scenario=self.scenario, objective=self.objective, fidelity=self.fidelity,
                    created=self.created, code_version=self.code_version, meta=self.meta,
                    segments=[s.meta() for s in self.segments],
                    nodes=[_jsonable(asdict(n)) for n in self.nodes])

    def save(self, path):
        import h5py
        with h5py.File(path, "w") as h:
            self.save_group(h)
        return path

    def save_group(self, h):
        """Write into an open HDF5 file or group (several trajectories per file)."""
        h.attrs["meta"] = json.dumps(_jsonable(self.to_dict()))
        for s in self.segments:
            g = h.create_group(s.id)
            g["x0"] = s.x0
            if s.samples is not None:
                g.create_dataset("samples", data=s.samples, compression="gzip")
            if s.stm is not None:
                g["stm"] = s.stm
        return h

    @classmethod
    def load(cls, path) -> "Trajectory":
        import h5py
        with h5py.File(path, "r") as h:
            return cls.load_group(h)

    @classmethod
    def load_group(cls, h) -> "Trajectory":
        d = json.loads(h.attrs["meta"])
        segs = []
        for sm in d["segments"]:
            g = h[sm["id"]]
            segs.append(Segment(model=model_from_dict(sm["model"]), t0=sm["t0"], tf=sm["tf"],
                                x0=g["x0"][()], kind=sm["kind"], frame=sm["frame"],
                                samples=g["samples"][()] if "samples" in g else None,
                                stm=g["stm"][()] if "stm" in g else None,
                                provenance=sm["provenance"], id=sm["id"]))
        nodes = [Node(**n) for n in d["nodes"]]
        return cls(segments=segs, nodes=nodes, scenario=d["scenario"], objective=d["objective"],
                   fidelity=d["fidelity"], created=d["created"], code_version=d["code_version"],
                   meta=d["meta"])


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o
