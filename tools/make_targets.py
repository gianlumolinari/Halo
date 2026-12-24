"""Targets of the atlas for the design pages: src/halo/data/targets.json and src/halo/data/spk/.

    python tools/make_targets.py fetch [key ...]     # JPL: orbit record and Horizons ephemeris (network)
    python tools/make_targets.py design [key ...]    # Halo: launch window, sequence and arrival to start from

fetch: every minor body of the atlas, by its JPL designation. Horizons state
vectors (TDB, ecliptic J2000, Sun-centred) are thinned where a degree 7 Hermite
interpolation of the kept samples reproduces the dropped ones to 1 km, and
written as an SPK type 13. The ten near-Earth objects of neo_catalog.json keep
the kernels made by make_neo_catalog.py.

design: a Lambert grid gives the best direct launch window (rendezvous when
both speeds are small enough, otherwise flyby); beyond Saturn the route goes by
way of Jupiter. Each preset is then run once with Halo's own search, and the
result is kept so that the presets can be tested.
"""
from __future__ import annotations

import json
from dataclasses import replace
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from halo import constants as C
from halo import export, jpl, spice
from halo.atlas_data import ATLAS_BY_KEY, JPL_ID
from halo.mga import porkchop
from halo.smallbody import JD_J2000, SmallBody

DATA = Path(__file__).resolve().parents[1] / "src" / "halo" / "data"
OUT, SPK = DATA / "targets.json", DATA / "spk"
WORK = Path.home() / ".cache" / "halo" / "targets"          # one JSON per body between the two steps
# start, stop, step [days], launch window searched [years]
SPAN = {"oumuamua": ("2016-06-01", "2032-01-01", 1, (2016.5, 2017.7)), "borisov": ("2017-06-01", "2034-01-01", 1, (2017.5, 2019.9)),
        "3i_atlas": ("2024-01-01", "2040-01-01", 1, (2024.2, 2025.6)), "halebopp": ("1994-06-01", "2010-01-01", 1, (1994.6, 1997.2)),
        "neowise": ("2018-06-01", "2032-01-01", 1, (2018.5, 2020.5)), "halley": ("2050-01-01", "2069-01-01", 1, (2057.0, 2061.5))}
PAST = {"oumuamua", "borisov", "3i_atlas", "halebopp", "neowise"}
FAR = {"arrokoth", "eris", "haumea", "makemake", "sedna", "quaoar", "pluto", "2001_qr322", "pholus", "nessus", "chariklo", "chiron"}


def span(key):
    if key in SPAN:
        return SPAN[key]
    far = ATLAS_BY_KEY[key].a_km > 4.5 * C.AU
    return ("2026-12-01", "2075-01-01", 10, (2028.0, 2045.0)) if far else ("2026-12-01", "2062-01-01", 2, (2028.0, 2045.0))


def hermite_error(t, X, keep):
    """Largest position error [km] at the samples left out, degree 7 Hermite on the four nearest kept nodes."""
    from scipy.interpolate import KroghInterpolator
    k = np.flatnonzero(keep)
    err = np.zeros(len(t))
    for a in range(len(k) - 1):
        out = np.arange(k[a] + 1, k[a + 1])
        if not len(out):
            continue
        i = np.clip(a - 1, 0, max(len(k) - 4, 0))
        nd = k[i:i + 4]
        s = (t[nd] - t[nd[0]]) / 86400.0
        xi = np.repeat(s, 2)
        yi = np.empty((2 * len(nd), 3))
        yi[0::2], yi[1::2] = X[nd, :3] - X[nd[0], :3], X[nd, 3:] * 86400.0
        err[out] = np.linalg.norm(KroghInterpolator(xi, yi)((t[out] - t[nd[0]]) / 86400.0) + X[nd[0], :3] - X[out, :3], axis=1)
    return err


def thin(t, X, tol=1.0):
    """Keep every 2^n-th sample, n chosen block by block (blocks of 64) so that the error stays below tol."""
    n = len(t)
    keep = np.ones(n, bool)
    for step in (32, 16, 8, 4, 2):
        trial = np.zeros(n, bool)
        trial[::step] = trial[-1] = True
        err = hermite_error(t, X, trial)
        for b in range(0, n, 64):
            blk = slice(b, min(b + 64, n))
            lo, hi = max(b - 64, 0), min(b + 128, n)
            if keep[blk].all() and err[lo:hi].max() < 0.3 * tol:
                keep[blk] = trial[blk]
    keep[0] = keep[-1] = True
    while True:                                                 # blocks of different density meet: check what is really kept
        bad = np.flatnonzero(hermite_error(t, X, keep) > tol)
        if not len(bad):
            return keep
        keep[np.unique(np.clip(bad[:, None] + np.arange(-2, 3), 0, n - 1))] = True


def fetch(key):
    import hashlib
    des = JPL_ID[key]
    sb = SmallBody.from_sbdb(des)
    start, stop, step, _w = span(key)
    if key == "pluto":
        jd, X = jpl.horizons_vectors("9", start, stop, f"{step} d")
    else:
        jd, X = jpl.horizons_vectors(sb._command(), start, stop, f"{step} d")
    et = (jd - JD_J2000) * C.DAY
    keep = thin(et, X)
    err = float(hermite_error(et, X, keep).max())
    out = SPK / f"{sb.spkid}.bsp"
    export.write_spk(out, int(sb.spkid), 10, "ECLIPJ2000", et[keep], X[keep], degree=7,
                     comment=f"JPL Horizons state vectors for {sb.name}, {start} to {stop} TDB\nSun-centred, ecliptic J2000, "
                             f"interpolation error below 1 km at the samples left out")
    orbit = sb.raw.get("orbit", {})
    eph = dict(source="JPL Horizons state vectors (SPK type 13 written by halo)", kernel=out.name, frame="ECLIPJ2000",
               center="SUN", time_scale="TDB", coverage=[float(et[0]), float(et[-1])], coverage_utc=[start, stop],
               samples=int(keep.sum()), interpolation_km=round(err, 3), retrieved=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
               sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
               solution=dict(orbit_id=orbit.get("orbit_id"), soln_date=orbit.get("soln_date"), source=orbit.get("source")))
    phys = {k: sb.phys.get(k) for k in ("H", "diameter", "rot_per", "albedo", "GM") if sb.phys.get(k) is not None}
    rec = dict(key=key, query=des, name=ATLAS_BY_KEY[key].name.split(" (")[0], fullname=sb.name, spkid=sb.spkid, des=sb.des,
               kind=sb.kind, elements=sb.elements, condition_code=sb.condition_code, data_arc=sb.data_arc, phys=phys, ephemeris=eph,
               screening=dict(source="SBDB osculating elements (two-body)", orbit_id=orbit.get("orbit_id"),
                              soln_date=orbit.get("soln_date"), epoch_jd=sb.elements["epoch"]))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{key}.json").write_text(json.dumps(rec, indent=1))
    print(f"{key:18s} {sb.name[:34]:34s} {keep.sum():6d} of {len(et)} samples, {out.stat().st_size / 1024:5.0f} KB, "
          f"error {err:.3f} km", flush=True)


def _year(y):
    return (y - 2000.0) * 365.25


def direct(key, state, years):
    """Best direct window: rendezvous when the speeds allow it, else flyby."""
    a = abs(ATLAS_BY_KEY[key].a_km) / C.AU
    past = key in PAST
    dep = np.arange(_year(years[0]), _year(years[1]), 5.0)
    tmax = 900.0 if past or a < 2.2 else 1500.0 if a < 4.5 else 3000.0
    if ATLAS_BY_KEY[key].category == "Comets" and not past:
        tmax = 2200.0
    tof = np.arange(60.0, tmax, 10.0 if tmax < 2000 else 20.0)
    pc = porkchop("EARTH", state, dep, tof, maxrev=1)
    vd, va = pc["vinf_dep"], pc["vinf_arr"]
    rv = np.where(vd <= 6.5, 0.06 * vd**2 + va, np.nan)               # launch energy at the price of services.mga_cost
    if np.isfinite(rv).any() and not past:
        i, j = np.unravel_index(np.nanargmin(rv), rv.shape)
        if va[i, j] <= 5.0:
            return "Rendezvous", dep[i], tof[j], vd[i, j], va[i, j]
    fb = 0.06 * vd**2 + 0.02 * va + tof[None, :] / 4000.0
    i, j = np.unravel_index(np.nanargmin(fb), fb.shape)
    return "Flyby", dep[i], tof[j], vd[i, j], va[i, j]


def design(key):
    """Preset of one body, checked by one run of the search the app uses."""
    from halo import workflows as S
    spice.load_default()
    bodies = S.BodySet()
    planet = key in PLANET_ROUTES
    if planet:
        best = None
        for fl, years, tofs, vmax in PLANET_ROUTES[key]:
            tgt = key.upper()
            spec = S.MGASpec("EARTH", list(fl), tgt, (_year(years[0]), _year(years[1])), tofs, arrival="orbit", vinf_max=vmax,
                             rp_target=RP[key] * C.RADIUS[tgt], e_target=ECC.get(key, 0.9), gens=2000, restarts=4 + 8 * len(fl))
            s = S.design_mga(spec, bodies, progress=lambda *_: None)["solutions"][0]
            cost = s["dv_total"] + spec.c3_price * s["c3"]
            if best is None or cost < best[0]:
                best = (cost, spec, s, fl)
        _c, spec, s, fl = best
        if fl:                                                  # with flybys the wide window is only needed to find the dates
            spec.launch = (s["launch_mjd"] - 45.0, s["launch_mjd"] + 45.0)
            spec.tof = [(float(np.floor(0.85 * b)), float(np.ceil(1.15 * b))) for b in np.diff(s["epochs"])]
            q = S.design_mga(replace(spec, gens=800, restarts=3), bodies, progress=lambda *_: None)["solutions"][0]      # as the page runs it
            print(f"{key:18s} page settings: C3 {q['c3']:.2f}, dv {q['dv_total']:.3f}", flush=True)
            if q["dv_total"] + spec.c3_price * q["c3"] < _c:
                s = q
        rec, arrival, extra = {}, "Orbit insertion", dict(rp=round(spec.rp_target), ecc=spec.e_target)
    else:
        rec = json.loads((WORK / f"{key}.json").read_text()) if (WORK / f"{key}.json").exists() else dict(neo=True, query=JPL_ID[key])
        t = S.catalog_target(rec) if "ephemeris" in rec else S.resolve_target(JPL_ID[key])
        bodies.add(t)
        extra = {}
        if key in FAR:
            fl, arrival = ("JUPITER",), "Flyby"
            a = abs(ATLAS_BY_KEY[key].a_km) / C.AU
            tofs = [(350.0, 1100.0), (800.0, float(np.clip(260 * a, 4000, 10400)))]
            launch, vmax = (_year(2028), _year(2043)), 10.0
        else:
            arrival, d0, tf, vd, va = direct(key, t.small.state, span(key)[3] if key in SPAN or "ephemeris" in rec else (2028.0, 2037.0))
            fl, tofs = (), [(max(30.0, round(0.7 * tf, -1)), round(1.3 * tf, -1))]
            launch, vmax = (d0 - 60.0, d0 + 60.0), float(np.ceil(2 * (vd + 0.5)) / 2)
        spec = S.MGASpec("EARTH", list(fl), t.key, launch, tofs, arrival=arrival.lower(), vinf_max=vmax, gens=700, restarts=2)
        s = S.design_mga(spec, bodies, progress=lambda *_: None)["solutions"][0]
        if key in FAR:                                          # a 15-year window is only needed to find the date
            launch = (s["launch_mjd"] - 90.0, s["launch_mjd"] + 90.0)
            tofs = [(round(0.8 * b, -1), round(1.2 * b, -1)) for b in np.diff(s["epochs"])]
    rec["preset"] = dict(launch=[float(v) for v in (launch if not planet else spec.launch)], tof=[[float(a), float(b)] for a, b in
                         (tofs if not planet else spec.tof)], flybys=[f.capitalize() for f in fl], arrival=arrival,
                         vinf_max=float(spec.vinf_max), x=[float(f"{v:.12g}") for v in s["x"]], **extra)
    if key in PAST:
        rec["preset"]["note"] = PAST_NOTE[key]
    rec["found"] = dict(launch=s["launch_date"], arrival=s["arrival_date"], tof_days=round(s["tof_days"]), c3=round(s["c3"], 2),
                        dv_kms=round(s["dv_total"], 3),
                        arrival_vinf=round(s["arrival_vinf"], 2))
    print(f"{key:18s} {'-'.join(spec.sequence):34s} {arrival:15s} {rec['found']}", flush=True)
    return key, rec


ECC = {"jupiter": 0.95}
RP = {"mercury": 1.1, "venus": 1.1, "mars": 1.1, "jupiter": 12.0, "saturn": 3.0, "uranus": 2.0, "neptune": 1.5}
V, E, M, J = "VENUS", "EARTH", "MARS", "JUPITER"
PLANET_ROUTES = {                                               # flybys, launch years, time of flight per leg, launch v-infinity limit
    "mercury": [((V,), (2028, 2034), [(60, 250), (60, 400)], 4.5), ((V, V), (2028, 2034), [(60, 250), (200, 500), (60, 400)], 4.5)],
    "venus": [((), (2028, 2031), [(80, 220)], 4.0)],
    "mars": [((), (2028, 2031), [(150, 380)], 4.0)],
    "jupiter": [((V, E), (2028, 2031), [(80, 400), (200, 900), (600, 1300)], 4.0)],
    "saturn": [((V, E, E, J), (2030, 2035), [(80, 300), (200, 500), (500, 1000), (500, 1100), (600, 2500)], 4.5)],
    "uranus": [((V, E, J), (2030, 2036), [(80, 400), (200, 700), (400, 1200), (1500, 4500)], 4.5),
               ((J,), (2030, 2036), [(400, 1000), (2000, 5000)], 9.5)],
    "neptune": [((V, E, J), (2028, 2034), [(80, 400), (200, 700), (400, 1200), (2500, 6500)], 4.5),
                ((J,), (2028, 2034), [(400, 1000), (2500, 6500)], 9.5)],
}
PAST_NOTE = {
    "oumuamua": "1I/ʻOumuamua has left. The window shown is the one before its closest approach to the Sun in September 2017.",
    "borisov": "2I/Borisov has left. The window shown is the one before its closest approach to the Sun in December 2019.",
    "3i_atlas": "3I/ATLAS is leaving at 58 km/s. The window shown is the one before its closest approach to the Sun in October 2025.",
    "halebopp": "Comet Hale–Bopp has left the inner Solar System. The window shown is the one before its perihelion in April 1997.",
    "neowise": "Comet NEOWISE has left the inner Solar System. The window shown is the one before its perihelion in July 2020."}


def main():
    step, keys = sys.argv[1], sys.argv[2:]
    neo = {t["query"] for t in json.loads((DATA / "neo_catalog.json").read_text())["targets"]}
    if step == "fetch":
        for k in keys or [k for k in JPL_ID if k != "dimorphos" and JPL_ID[k] not in neo]:
            for n in range(3):
                try:
                    fetch(k)
                    break
                except Exception as e:  # noqa: BLE001
                    print(k, "attempt", n + 1, type(e).__name__, str(e)[:120].replace("\n", " "), flush=True)
                    time.sleep(20)
        return
    from concurrent.futures import ProcessPoolExecutor
    old = json.loads(OUT.read_text())["targets"] if OUT.exists() else {}
    todo = keys or [*PLANET_ROUTES, *(k for k in JPL_ID if k != "dimorphos")]
    with ProcessPoolExecutor(5) as ex:
        runs = {k: ex.submit(design, k) for k in todo}
        for k, f in runs.items():
            try:
                old[k] = f.result()[1]
            except Exception as e:  # noqa: BLE001
                print(k, "FAILED", type(e).__name__, str(e)[:160], flush=True)
                continue
            OUT.write_text(json.dumps(dict(created=datetime.now(timezone.utc).strftime("%Y-%m-%d"), targets=old), indent=1))


if __name__ == "__main__":
    main()
