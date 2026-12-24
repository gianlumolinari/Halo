"""The selected mission candidate as one trajectory: summary, Delta-v budget,
export preview, OEM/SPK export and save/reopen all read the same object.

build_trajectory(sol, state_fn, fidelity) assembles, in time order,
  * the heliocentric arcs of the selected fidelity (patched-conic Kepler and
    Lambert arcs, or the multiple-shooting arcs in the DE440 point-mass model),
    split wherever an impulse makes the velocity discontinuous;
  * a stay at the target between rendezvous and return departure, sampled
    from the target ephemeris;
  * geocentric lunar-flyby segments when they were modelled.
Nodes carry the events (launch, injection, deep-space manoeuvre, flyby,
rendezvous burn, departure burn, Earth entry). Intervals without a modelled
trajectory are listed in traj.meta["gaps"]. States are km and km/s, epochs TDB
seconds, frame ECLIPJ2000 (the OEM is written in EME2000).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

import numpy as np

from . import constants as C
from . import spice
from .export import read_oem  # noqa: F401  (the reader of the files written here)
from .models import EphemerisNBody, TwoBody
from .trajectory import Node, Segment, Trajectory

R_PARK = C.RADIUS["EARTH"] + 200.0
R_ENTRY = C.RADIUS["EARTH"] + 125.0
BODY_ID = -999


def candidate_id(sol) -> str:
    """Stable identifier of a candidate: sequence and decision vectors."""
    h = hashlib.sha256("-".join(sol["sequence"]).encode())
    h.update(np.asarray(sol["x"], float).tobytes())
    if sol.get("x_return") is not None:
        h.update(np.asarray(sol["x_return"], float).tobytes())
    return "cand-" + h.hexdigest()[:12]


def injection_dv(vinf, r_park=R_PARK, mu=C.GM["EARTH"]):
    """Impulse from a circular parking orbit to a hyperbolic excess speed vinf."""
    return float(np.sqrt(vinf**2 + 2 * mu / r_park) - np.sqrt(mu / r_park))


def _utc(et):
    return spice.et2utc(float(et), "ISOC", 0)


def build_trajectory(sol, state_fn, *, fidelity="patched", n_stay=150, names=None, sources=None) -> Trajectory:
    """state_fn(key, et array) -> (n, 6) heliocentric ECLIPJ2000 states of a
    body (planet or small body). names: display names by key; sources:
    ephemeris descriptions by key (recorded on the stay segments and in meta)."""
    sources = sources or {}
    names = names or {}
    nm = lambda k: names.get(k, k.capitalize())  # noqa: E731
    seq = sol["sequence"]
    sun = TwoBody(mu=C.GM["SUN"], center="SUN", frame="ECLIPJ2000")
    earth = TwoBody(mu=C.GM["EARTH"], center="EARTH", frame="ECLIPJ2000")
    if fidelity == "patched":
        arcs = [dict(et=a["et"], x=a["x"], kind=a["kind"], force="Sun point mass (patched conics)")
                for a in sol["arcs"]]
    elif fidelity == "ephemeris":
        R = sol.get("refined")
        if not R or not all(p.get("ok") for p in R["parts"]):
            raise ValueError("no converged ephemeris-model refinement for this candidate")
        arcs = [dict(et=et, x=x, kind="numerical", force="DE440 point masses: Sun, " + ", ".join(p["perturbers"]),
                     perturbers=tuple(p["perturbers"]))
                for p in R["parts"] for et, x in zip(p["arc_et"], p["arc_x"])]
    else:
        raise ValueError(fidelity)
    arcs.sort(key=lambda a: a["et"][0])
    nodes_sol = sol["nodes"]
    et_nodes = [float(spice.mjd2000_to_et(n["mjd"])) for n in nodes_sol]
    tr = Trajectory(scenario=f"mission:{'-'.join(seq)}", objective=float(sol["dv_total"]), fidelity=fidelity,
                    meta=dict(candidate=candidate_id(sol), sequence=list(seq), mission=sol.get("mission", "one way"),
                              gaps=[], target_ephemeris={k: sources.get(k, "") for k in dict.fromkeys(seq)}))
    gaps = tr.meta["gaps"]
    # ---- heliocentric chain with stays
    segs = []
    for a in arcs:
        segs.append(dict(et=np.asarray(a["et"], float), x=np.asarray(a["x"], float), kind=a["kind"], center="SUN",
                         force=a["force"], label="transfer arc", perturbers=a.get("perturbers")))
    chain = []
    for i, s in enumerate(segs):
        if chain:
            prev = chain[-1]
            gap = s["et"][0] - prev["et"][-1]
            if gap > 3600.0:
                k_arr = int(np.argmin([abs(t - prev["et"][-1]) for t in et_nodes]))
                k_dep = int(np.argmin([abs(t - s["et"][0]) for t in et_nodes]))
                body = nodes_sol[k_arr]["body"]
                if nodes_sol[k_arr]["kind"] == "rendezvous" and nodes_sol[k_dep]["body"] == body:
                    et = np.linspace(prev["et"][-1], s["et"][0], n_stay)
                    chain.append(dict(et=et, x=np.asarray(state_fn(body, et), float)[:, :6], kind="coast", center="SUN",
                                      force=f"target ephemeris of {nm(body)}" + (f" ({sources[body]})" if body in sources
                                                                                  else ""),
                                      label=f"stay at {nm(body)}"))
                else:
                    gaps.append(dict(start=float(prev["et"][-1]), stop=float(s["et"][0]),
                                     reason="no modelled trajectory between these arcs"))
        chain.append(s)
    # ---- not modelled at the ends (patched conics start at the planet's centre; refined arcs start on the asymptote)
    first, last = chain[0], chain[-1]
    if first["et"][0] - et_nodes[0] > 60.0:
        gaps.append(dict(start=et_nodes[0], stop=float(first["et"][0]),
                         reason="Earth escape not modelled: the first arc starts on the departure asymptote"))
    for k, n in enumerate(nodes_sol):
        if n["kind"] == "target departure":
            k_seg = next(j for j, c in enumerate(chain) if c["et"][0] >= et_nodes[k] - 60.0)
            st = chain[k_seg - 1] if k_seg > 0 else None
            if st is not None and st["label"].startswith("stay"):
                off = np.linalg.norm(chain[k_seg]["x"][0, :3] - st["x"][-1, :3])
                if off > 1.0:
                    gaps.append(dict(start=float(st["et"][-1]), stop=float(chain[k_seg]["et"][0]),
                                     reason=f"target departure: the return arc starts {off:,.0f} km from the target "
                                            "on its asymptote"))
    if et_nodes[-1] - last["et"][-1] > 60.0:
        gaps.append(dict(start=float(last["et"][-1]), stop=et_nodes[-1], reason="final approach not modelled"))
    # ---- lunar segments (geocentric)
    lunar = sol.get("lunar", {})
    geo = []
    for mode in ("departure", "return"):
        L = lunar.get(mode)
        if L and L.get("ok"):
            et = np.asarray(spice.mjd2000_to_et(L["path_t"]), float)
            geo.append(dict(et=et, x=np.c_[L["path"], L["path_v"]], kind="kepler", center="EARTH",
                            force="Earth point mass with a patched lunar flyby", label=f"lunar flyby ({mode})"))
    # ---- segments and nodes with events
    end_node = None
    for j, c in enumerate(chain + geo):
        if c["center"] == "SUN" and c.get("perturbers"):
            t0_d = float(c["et"][0]) / C.DAY
            t1_d = float(c["et"][-1]) / C.DAY
            model = EphemerisNBody(center="SUN", bodies=tuple(c["perturbers"]), et_ref=0.0, lstar=1.0, tstar=1.0,
                                   frame="ECLIPJ2000", span=(t0_d - 2.0, t1_d + 2.0), seg_days=2.0, slot=8)
        else:
            model = sun if c["center"] == "SUN" else earth
        smp = np.c_[c["et"], c["x"]]
        seg = Segment(model=model, t0=float(c["et"][0]), tf=float(c["et"][-1]), x0=c["x"][0], kind=c["kind"],
                      frame="ECLIPJ2000", samples=smp, provenance=dict(force_model=c["force"], label=c["label"],
                                                                       center=c["center"]))
        joined = end_node is not None and j < len(chain) and abs(end_node.epoch - seg.t0) <= 1.0
        n0 = end_node if joined else Node(epoch=seg.t0)
        end_node = Node(epoch=seg.tf)
        tr.add_segment(seg, n0, end_node)
    _events(tr, sol, chain, et_nodes, state_fn, fidelity, nm)
    tr.meta["budget"] = budget(tr, sol, fidelity)
    return tr


def _node_at(tr, et, tol=60.0):
    """Node of the heliocentric chain nearest to et (lunar segments excluded)."""
    helio_ids = {s.id for s in tr.segments if s.provenance.get("center") == "SUN"}
    cand = [n for n in tr.nodes if set(n.incoming + n.outgoing) & helio_ids]
    best = min(cand, key=lambda n: abs(n.epoch - et))
    return best if abs(best.epoch - et) <= tol else None


def _events(tr, sol, chain, et_nodes, state_fn, fidelity, nm):
    """Events on the nodes: one entry per manoeuvre (counted once)."""
    nodes_sol = sol["nodes"]
    helio = sorted([s for s in tr.segments if s.provenance.get("center") == "SUN"], key=lambda q: q.t0)
    # velocity discontinuities between consecutive heliocentric segments
    for a, b in zip(helio[:-1], helio[1:]):
        if abs(b.t0 - a.tf) > 1.0:
            continue
        dv = b.samples[0, 4:7] - a.samples[-1, 4:7]
        node = _node_at(tr, b.t0, 1.0)
        if np.linalg.norm(dv) < 1e-9 or node is None:
            continue
        k = int(np.argmin([abs(t - b.t0) for t in et_nodes]))
        nd = nodes_sol[k] if abs(et_nodes[k] - b.t0) < 3600.0 else None
        if nd is not None and nd["kind"] == "flyby":
            continue                                       # gravity assist, not a burn (powered part below)
        if nd is not None and nd["kind"] == "rendezvous":
            kind = f"rendezvous burn at {nm(nd['body'])}"
        elif nd is not None and nd["kind"] == "target departure":
            kind = f"departure burn from {nm(nd['body'])}"
        else:
            kind = "deep-space manoeuvre"
        node.events.append(dict(type="dsm" if kind.startswith("deep") else "dv", label=kind, vector=dv.tolist(),
                                frame="ECLIPJ2000", onboard=True))
    for k, nd in enumerate(nodes_sol):
        node = _node_at(tr, et_nodes[k], 5 * 86400.0)
        if node is None:
            continue
        if nd["kind"] == "launch":
            vinf = float(nd.get("vinf_out", 0.0))
            if fidelity == "ephemeris":
                vinf = float(sol["refined"]["parts"][0]["vinf_dep"])
            node.events.append(dict(type="launch", label="launch (upper stage from the parking orbit)", vinf=vinf,
                                    c3=vinf**2, injection_dv=injection_dv(vinf), onboard=False))
            exc = (float(sol["refined"]["parts"][0].get("launch_excess", 0.0))
                   if fidelity == "ephemeris" else float(nd.get("dv", 0.0)))
            if exc > 1e-9:
                node.events.append(dict(type="dv", label="launch v∞ above the limit (onboard)",
                                        vector=[exc, 0.0, 0.0], frame="magnitude", onboard=True))
        elif nd["kind"] == "flyby":
            # In ephemeris refinement, flybys are integrated (any powered jump is recorded from arc velocities above)
            dv_fb = 0.0 if fidelity == "ephemeris" else float(nd.get("dv", 0.0))
            node.events.append(dict(type="flyby", label=f"{nm(nd['body'])} flyby", rp=nd.get("rp"),
                                    altitude=nd.get("altitude"), onboard=True,
                                    vector=[dv_fb, 0.0, 0.0], frame="magnitude"))
        elif nd["kind"] == "arrival":
            arr = sol.get("arrival_kind", "rendezvous")
            if fidelity == "ephemeris":
                p0 = sol["refined"]["parts"][0]
                if sol.get("mission") != "sample return" and float(p0.get("dv_arr", 0.0)) > 1e-9:
                    node.events.append(dict(type="dv", label=f"arrival burn ({p0.get('arrival', arr)}), ephemeris model",
                                            vector=[float(p0["dv_arr"]), 0.0, 0.0], frame="magnitude", onboard=True,
                                            arrival=p0.get("arrival", arr), note=p0.get("note", "")))
            elif nd.get("dv", 0.0) > 1e-9:
                node.events.append(dict(type="dv", label=f"arrival burn at {nm(nd['body'])}",
                                        vector=[float(nd["dv"]), 0.0, 0.0], frame="magnitude", onboard=True,
                                        arrival=arr))
        elif nd["kind"] == "earth return":
            vinf = float(nd["vinf_in"])
            node.events.append(dict(type="entry", label="Earth entry (direct)", vinf=vinf,
                                    entry_speed=float(np.sqrt(vinf**2 + 2 * C.GM["EARTH"] / R_ENTRY)), onboard=False))


def budget(tr, sol, fidelity):
    """Launcher and onboard items from the trajectory's node events; the
    ephemeris fidelity takes the launch and arrival values of the refinement."""
    items, onboard = [], 0.0
    lunar = sol.get("lunar", {})
    for n in sorted(tr.nodes, key=lambda q: q.epoch):
        for e in n.events:
            if e["type"] == "launch":
                vinf = e["vinf"]
                if fidelity == "ephemeris":
                    vinf = sol["refined"]["parts"][0]["vinf_dep"]
                L = lunar.get("departure")
                if L and L.get("ok"):
                    items.append(dict(item="parking-orbit injection with lunar flyby (launcher)",
                                      epoch=L.get("timeline", {}).get("perigee_epoch", n.epoch),
                                      dv=L["total_dv"], onboard=False, note=f"C3 {L['c3_tli']:.2f} km²/s², "
                                      f"direct {L['direct_dv']:.3f} km/s"))
                else:
                    items.append(dict(item="parking-orbit injection, 200 km circular (launcher)", epoch=n.epoch,
                                      dv=injection_dv(vinf), onboard=False, note=f"v∞ {vinf:.3f} km/s, "
                                      f"C3 {vinf**2:.2f} km²/s²"))
            elif e["type"] in ("dv", "dsm", "flyby"):
                d = float(np.linalg.norm(e["vector"]))
                if d < 1e-6:                                   # below 1 mm/s: not listed (kept on the node)
                    continue
                note = f"altitude {e['altitude']:,.0f} km" if e["type"] == "flyby" else e.get("note", "")
                items.append(dict(item=e["label"], epoch=n.epoch, dv=d, onboard=True, note=note))
                onboard += d
            elif e["type"] == "entry":
                items.append(dict(item=e["label"], epoch=n.epoch, dv=0.0, onboard=False,
                                  note=f"v∞ {e['vinf']:.3f} km/s, {e['entry_speed']:.2f} km/s at 125 km"))
    L = lunar.get("return")
    if L and L.get("ok"):
        items.append(dict(item="capture into LEO with lunar flyby (instead of entry)", epoch=tr.segments[-1].tf,
                          dv=L["total_dv"], onboard=True, note=f"direct capture {L['direct_dv']:.3f} km/s"))
    items.sort(key=lambda q: q["epoch"])
    return dict(items=items, onboard_total=float(onboard), fidelity=fidelity,
                starting_orbit="Earth, circular parking orbit at 200 km",
                launcher_total=float(sum(q["dv"] for q in items if not q["onboard"])))


# ----------------------------------------------------------------- export
def export_preview(tr) -> dict:
    segs = sorted(tr.segments, key=lambda s: (s.provenance.get("center") != "SUN", s.t0))
    return dict(candidate=tr.meta.get("candidate"), fidelity=tr.fidelity, object_id=BODY_ID, time_scale="TDB",
                frame_oem="EME2000", frame_spk="ECLIPJ2000",
                segments=[dict(label=s.provenance.get("label", ""), center=s.provenance.get("center", "SUN"),
                               start=_utc(s.t0), stop=_utc(s.tf), samples=len(s.samples),
                               force=s.provenance.get("force_model", "")) for s in segs],
                gaps=[dict(g, start=_utc(g["start"]), stop=_utc(g["stop"])) for g in tr.meta.get("gaps", [])],
                start=_utc(min(s.t0 for s in segs)), stop=_utc(max(s.tf for s in segs)))


def write_oem(tr, path, originator="halo", *, version="2.0", time_system="TDB",
              object_name="HALO-SC", object_id="0000-000A", interpolation="HERMITE", interpolation_degree=7):
    """CCSDS OEM 2.0/3.0 (KVN), one segment (META block) per trajectory segment
    in strictly chronological order, rotated from ECLIPJ2000 to EME2000."""
    import spiceypy as sp
    spice.load_default()
    ts = time_system.upper()
    R = np.asarray(sp.pxform("ECLIPJ2000", "J2000", 0.0))
    fmt = f"YYYY-MM-DDTHR:MN:SC.###### ::{ts}" if ts != "UTC" else "YYYY-MM-DDTHR:MN:SC.###### ::UTC"
    lines = [f"CCSDS_OEM_VERS = {version}",
             f"CREATION_DATE = {_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')}",
             f"ORIGINATOR = {originator}", ""]
    for s in sorted(tr.segments, key=lambda q: (float(q.t0), float(q.tf))):
        if s.samples is None or len(s.samples) == 0:
            continue
        X = s.samples[:, 1:7]
        f_in = (s.frame or getattr(s.model, "frame", "ECLIPJ2000") or "ECLIPJ2000").upper()
        if f_in == "ECLIPJ2000":
            X = np.c_[X[:, :3] @ R.T, X[:, 3:] @ R.T]
        elif f_in not in ("J2000", "EME2000", "ICRF"):
            X = np.array([spice.xform(f_in, "J2000", float(t)) @ x for t, x in zip(s.samples[:, 0], X)])
        t_start = sp.timout(float(s.t0), fmt)
        t_stop = sp.timout(float(s.tf), fmt)
        lines += ["META_START", f"OBJECT_NAME = {object_name}", f"OBJECT_ID = {object_id}",
                  f"CENTER_NAME = {s.provenance.get('center', 'SUN')}", "REF_FRAME = EME2000", f"TIME_SYSTEM = {ts}",
                  f"START_TIME = {t_start}", f"USEABLE_START_TIME = {t_start}",
                  f"USEABLE_STOP_TIME = {t_stop}", f"STOP_TIME = {t_stop}",
                  f"INTERPOLATION = {interpolation}",
                  f"INTERPOLATION_DEGREE = {min(int(interpolation_degree), max(1, len(s.samples) - 1))}",
                  "META_STOP", f"COMMENT {s.provenance.get('label', '')}; {s.provenance.get('force_model', '')}; "
                  f"candidate {tr.meta.get('candidate')}; fidelity {tr.fidelity}"]
        for t, x in zip(s.samples[:, 0], X):
            lines.append(sp.timout(float(t), fmt) + " " + " ".join(f"{v: .16e}" for v in x))
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)


def write_spk(tr, path, body=BODY_ID, degree=7):
    """SPK type 13 with one segment per trajectory segment (ECLIPJ2000;
    centre Sun or Earth or any SPICE body)."""
    import warnings
    import spiceypy as sp
    spice.load_default()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    h = sp.spkopn(str(path), "halo", 0)
    try:
        for i, s in enumerate(sorted(tr.segments, key=lambda q: q.t0)):
            if s.samples is None or len(s.samples) < 2:
                warnings.warn(f"write_spk: skipping segment {s.id} with < 2 samples", RuntimeWarning, stacklevel=2)
                continue
            et, X = s.samples[:, 0], s.samples[:, 1:7]
            keep = np.r_[True, np.diff(et) > 1e-6]
            et, X = et[keep], X[keep]
            if len(et) < 2:
                warnings.warn(f"write_spk: skipping segment {s.id} with < 2 unique epochs", RuntimeWarning, stacklevel=2)
                continue
            deg = min(int(degree), 2 * len(et) - 1)
            if deg % 2 == 0:
                deg = max(1, deg - 1)
            cname = spice.naif(s.provenance.get("center", getattr(s.model, "center", "SUN")))
            cid = int(sp.bods2c(cname))
            sp.spkw13(h, body, cid, "ECLIPJ2000", float(et[0]), float(et[-1]),
                      f"{tr.meta.get('candidate', 'halo')} {i}"[:40], deg, len(et), X.tolist(), et.tolist())
    finally:
        sp.spkcls(h)
    return path


# ---------------------------------------------------------------- save/load
def save_mission(path, trajectories: dict, meta: dict):
    """One HDF5 file: mission metadata (JSON) and one group per fidelity."""
    import h5py
    with h5py.File(path, "w") as h:
        h.attrs["mission"] = json.dumps(_jsonable(meta))
        for name, tr in trajectories.items():
            tr.save_group(h.create_group(name))
    return Path(path)


def load_mission(path):
    import h5py
    with h5py.File(path, "r") as h:
        meta = json.loads(h.attrs["mission"])
        trs = {k: Trajectory.load_group(h[k]) for k in h.keys()}
    return meta, trs


def _jsonable(o):
    from .trajectory import _jsonable as j
    return j(o)
