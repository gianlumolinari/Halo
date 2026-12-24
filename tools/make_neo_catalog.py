"""Build the bundled near-Earth object catalogue: src/halo/data/neo_catalog.json
and one SPK per target in src/halo/data/spk/.

    python tools/make_neo_catalog.py

For each target: SBDB orbit (osculating elements for screening, orbit
solution id and date, condition code, data arc), physical parameters, Earth
close approaches 2025-2045 closer than 0.05 au, and a Horizons ephemeris
2027-2040 (state vectors, TDB, ecliptic J2000, Sun-centred; daily, hourly
within 5 days of an Earth approach closer than 0.005 au) written as an SPK
type 13 with its provenance (source, solution, retrieval date, coverage,
SHA-256 digest). Launch windows 2027-2036 come from a Lambert grid on that
ephemeris (rendezvous: launch v_inf + arrival v_inf, launch v_inf <= 6 km/s;
flyby: launch v_inf with TOF <= 700 d). The app reads these files and needs
no network for these targets. Requests go through halo.jpl (cached, generic
User-Agent).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from halo import constants as C
from halo import export, jpl, spice
from halo.mga import porkchop
from halo.smallbody import JD_J2000, SmallBody

OUT = Path(__file__).resolve().parents[1] / "src" / "halo" / "data" / "neo_catalog.json"
SPK_DIR = OUT.parent / "spk"
EPH_START, EPH_STOP = "2026-12-01", "2041-01-01"


def horizons_kernel(sb, close_approaches):
    """Horizons vectors -> SPK type 13 (daily; hourly near close approaches)."""
    import hashlib
    jd, X = jpl.horizons_vectors(sb._command(), EPH_START, EPH_STOP, "1 d")
    fine = []
    for c in close_approaches:
        if c["dist_km"] < 0.005 * C.AU:
            t = datetime.strptime(c["date"], "%Y-%m-%d %H:%M")
            a = (t - timedelta(days=5)).strftime("%Y-%m-%d %H:%M")
            b = (t + timedelta(days=5)).strftime("%Y-%m-%d %H:%M")
            fine.append(jpl.horizons_vectors(sb._command(), a, b, "1 h"))
    for jf, Xf in fine:
        jd, X = np.r_[jd, jf], np.vstack([X, Xf])
    jd, idx = np.unique(np.round(jd, 9), return_index=True)
    X = X[idx]
    et = (jd - JD_J2000) * C.DAY
    SPK_DIR.mkdir(parents=True, exist_ok=True)
    out = SPK_DIR / f"{sb.spkid}.bsp"
    export.write_spk(out, int(sb.spkid), 10, "ECLIPJ2000", et, X, degree=7,
                     comment=f"Horizons state vectors for {sb.name}, {EPH_START} to {EPH_STOP} TDB, "
                             f"Sun-centred, ecliptic J2000; daily, hourly near Earth approaches < 0.005 au")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    return out, dict(source="JPL Horizons state vectors (SPK type 13 written by halo)", kernel=out.name,
                     frame="ECLIPJ2000", center="SUN", time_scale="TDB", coverage=[float(et[0]), float(et[-1])],
                     coverage_utc=[EPH_START, EPH_STOP], samples=int(len(et)),
                     fine_sampling=[c["date"] for c in close_approaches if c["dist_km"] < 0.005 * C.AU],
                     retrieved=datetime.now(timezone.utc).strftime("%Y-%m-%d"), sha256=digest)

# (query string, display name, note[, latest arrival MJD2000])
TARGETS = [
    ("99942", "Apophis", "Earth close approach on 13 April 2029 at about 38,000 km from the Earth's centre; "
     "OSIRIS-APEX is planned to arrive in 2029. The SBDB two-body elements do not hold across the 2029 encounter; "
     "the bundled Horizons ephemeris does (hourly samples around it)."),
    ("101955", "Bennu", "OSIRIS-REx: sample collected 2020, returned to Earth September 2023."),
    ("162173", "Ryugu", "Hayabusa2: samples returned to Earth December 2020."),
    ("65803", "Didymos", "Binary system; DART impacted the moon Dimorphos in September 2022; ESA Hera follow-up."),
    ("25143", "Itokawa", "Hayabusa: samples returned to Earth June 2010."),
    ("433", "Eros", "NEAR Shoemaker: orbit 2000-2001, landing February 2001."),
    ("469219", "Kamo'oalewa", "Quasi-satellite of the Earth; target of the Tianwen-2 sample-return mission (launched 2025)."),
    ("1998 KY26", "1998 KY26", "Small fast rotator (period about 11 minutes); Hayabusa2 extended-mission target (arrival planned 2031)."),
    ("341843", "2008 EV5", "Low-Delta-v target studied for sample-return and asteroid-redirect concepts."),
    ("2000 SG344", "2000 SG344", "Earth-like orbit; among the lowest-Delta-v NHATS targets."),
]

DEP = np.arange(9862.0, 13515.0, 6.0)          # 2027-01-01 .. 2036-12-31 (MJD2000)
TOF = np.arange(60.0, 1001.0, 15.0)


def windows(sb, cost, n=3, sep=200.0):
    """Best cells separated by `sep` days in departure date."""
    out = []
    order = np.argsort(np.where(np.isfinite(cost), cost, np.inf), axis=None)
    for k in order:
        i, j = np.unravel_index(k, cost.shape)
        if not np.isfinite(cost[i, j]):
            break
        if any(abs(DEP[i] - w["dep_mjd"]) < sep for w in out):
            continue
        out.append(dict(dep_mjd=float(DEP[i]), tof=float(TOF[j])))
        if len(out) == n:
            break
    return out


def main():
    cat = []
    for sstr, name, note, *last in TARGETS:
        sb = SmallBody.from_sbdb(sstr)
        orbit = sb.raw.get("orbit", {})
        d = jpl.sbdb(sstr, **{"ca-data": 1, "ca-body": "Earth"})
        ca = []
        for c in d.get("ca_data", []):
            date = datetime.strptime(c["cd"], "%Y-%b-%d %H:%M")
            if 2025 <= date.year <= 2045 and float(c["dist"]) < 0.05:
                ca.append(dict(date=date.strftime("%Y-%m-%d %H:%M"), dist_km=float(c["dist"]) * 149597870.7,
                               v_rel=float(c["v_rel"])))
        kernel, eph = horizons_kernel(sb, ca)
        eph["solution"] = dict(orbit_id=orbit.get("orbit_id"), soln_date=orbit.get("soln_date"),
                               source=orbit.get("source"))
        spice.load(str(kernel))
        last = []                       # the Horizons ephemeris holds across close approaches
        pc = porkchop("EARTH", lambda et: spice.state(str(sb.spkid), et, "SUN", "ECLIPJ2000"), DEP, TOF, maxrev=1)
        vd, va = pc["vinf_dep"], pc["vinf_arr"]
        ok = vd <= 6.0
        if last:                         # arrival before a close encounter
            ok &= DEP[:, None] + TOF[None, :] <= last[0]
        rv = np.where(ok, vd + va, np.nan)
        fb = np.where(ok & (TOF[None, :] <= 700), vd, np.nan)
        wr = windows(sb, rv)
        wf = windows(sb, fb, n=2)
        for w in wr + wf:
            i, j = list(DEP).index(w["dep_mjd"]), list(TOF).index(w["tof"])
            w.update(vinf_dep=float(vd[i, j]), vinf_arr=float(va[i, j]))
        phys = {k: sb.phys.get(k) for k in ("H", "diameter", "rot_per", "albedo", "GM") if sb.phys.get(k) is not None}
        cat.append(dict(query=sstr, name=name, fullname=sb.name, spkid=sb.spkid, des=sb.des, kind=sb.kind,
                        elements=sb.elements, condition_code=sb.condition_code, data_arc=sb.data_arc, phys=phys,
                        note=note, close_approaches=ca, rendezvous_windows=wr, flyby_windows=wf,
                        valid_until=None, ephemeris=eph,
                        screening=dict(source="SBDB osculating elements (two-body)", orbit_id=orbit.get("orbit_id"),
                                       soln_date=orbit.get("soln_date"), epoch_jd=sb.elements["epoch"])))
        print(f"{name:12s} a={sb.elements['a']:.3f} e={sb.elements['e']:.3f} i={sb.elements['i']:.2f}  "
              f"rendezvous {wr[0]['dep_mjd']:.0f}+{wr[0]['tof']:.0f} d: {wr[0]['vinf_dep']:.2f}+{wr[0]['vinf_arr']:.2f} km/s; "
              f"{len(ca)} close approaches")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(created=datetime.now(timezone.utc).strftime("%Y-%m-%d"), source="JPL SBDB API",
                                   targets=cat), indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
