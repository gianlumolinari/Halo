"""Download the trajectory kernels of the missions shown on the Missions page.

    python tools/fetch_mission_kernels.py [--only NAME ...] [--refresh]

Mission SPKs come from the NAIF (JPL) and ESA SPICE servers, as listed in the
missions' operational meta-kernels; missions without a downloaded SPK get a
local SPK type 13 written from JPL Horizons state vectors (Sun-centred,
ecliptic J2000). Files go to kernels/missions/ (not in git); the manifest
src/halo/data/missions.json records source, size, SHA-256 and coverage.

--refresh refetches every selected mission. Without it:
  - mission SPKs are refetched when the configured URL filename does not
    match what is on disk (newer ESA kernel), otherwise reused;
  - Horizons-derived SPKs are rebuilt when the configured time window does
    not match what the manifest recorded, otherwise reused.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import requests
import spiceypy as sp

from halo import constants as C
from halo import export, jpl, spice
from halo.smallbody import JD_J2000

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kernels" / "missions"
MANIFEST = ROOT / "src" / "halo" / "data" / "missions.json"
NAIF, ESA = "https://naif.jpl.nasa.gov/pub/naif", "https://spiftp.esac.esa.int/data/SPICE"
MISSIONS = [
    # the NAIF reconstructed kernel (jwst_rec.bsp, 145 MB) downloaded at about 11 kB/s on 4 Dec 2026: Horizons instead
    dict(name="James Webb Space Telescope", id=-170, horizons=("2021-12-26", "2030-01-01", "6 h"),
         note="Launched 25 Dec 2021; transfer to and halo orbit about Sun-Earth L2."),
    dict(name="JUICE", id=-28, url=f"{ESA}/JUICE/kernels/spk/juice_orbc_000120_230414_310721_v01.bsp",
         note="Launched 14 Apr 2023; Earth-Moon flyby 2024, Venus 2025, Earth 2026 and 2029, Jupiter arrival 2031."),
    # Hera: fcp (Flight Control Plan) only covered to the DART-impact crossing (2026-11-04); flp (long-term plan)
    # extends through the Didymos encounter to 2027-04-30.
    dict(name="Hera", id=-91, url=f"{ESA}/HERA/kernels/spk/hera_flp_000007_241007_270430_v02.bsp",
         note="Launched 7 Oct 2024; Mars flyby March 2025; arrival at Didymos-Dimorphos (DART impact site) early 2027."),
    dict(name="BepiColombo", id=-121, url=f"{ESA}/BEPICOLOMBO/kernels/spk/bc_mpo_fcp_00250_20181020_20270411_v02.bsp",
         note="Launched 20 Oct 2018; Earth, Venus and six Mercury flybys before Mercury orbit insertion."),
    dict(name="Voyager 1", id=-31, horizons=("1977-09-06", "2030-01-01", "2 d"),
         note="Launched 5 Sep 1977; Jupiter 1979, Saturn 1980; in interstellar space since 2012."),
    dict(name="New Horizons", id=-98, horizons=("2006-01-20", "2030-01-01", "1 d"),
         note="Launched 19 Jan 2006; Jupiter flyby 2007, Pluto 2015, Arrokoth 2019."),
    dict(name="Parker Solar Probe", id=-96, horizons=("2018-08-13", "2030-01-01", "12 h"),
         note="Launched 12 Aug 2018; seven Venus flybys lowering perihelion to 9.86 solar radii."),
    dict(name="Lucy", id=-49, horizons=("2021-10-17", "2033-03-01", "1 d"),
         note="Launched 16 Oct 2021; Earth flybys, Dinkinesh 2023, Donaldjohanson 2025, Jupiter Trojans 2027-2033."),
    dict(name="OSIRIS-REx / OSIRIS-APEX", id=-64, horizons=("2016-09-09", "2029-12-31", "1 d"),
         note="Launched 8 Sep 2016; Bennu 2018-2021; sample return Sep 2023; to Apophis in 2029 as OSIRIS-APEX."),
    # CR3BP showcases: libration-point halo and Lissajous missions and a near-rectilinear halo.
    dict(name="Genesis", id=-47, horizons=("2001-08-12", "2004-09-09", "6 h"), ended=True,
         note="Launched 8 Aug 2001; Sun-Earth L1 halo with heteroclinic return via L2 (Koon-Lo-Marsden-Ross dynamical "
              "systems design); sample return 8 Sep 2004."),
    dict(name="Gaia", id=-123,
         url=f"{ESA}/GAIA/kernels/spk/gaia_flp_20131219_21250328_v01.bsp",
         note="Launched 19 Dec 2013; Lissajous orbit about Sun-Earth L2 (ESA astrometry mission)."),
    dict(name="CAPSTONE", id=-1176, horizons=("2022-06-29", "2026-07-28", "3 h"), ended=True,
         note="Launched 28 Jun 2022; Earth-Moon near-rectilinear halo orbit (9:2 synodic resonance; Gateway pathfinder; "
              "mission ended Jul 2026)."),
]


def coverage(path, body):
    cov = sp.wnfetd(sp.spkcov(str(path), int(body)), 0)
    return [float(cov[0]), float(cov[1])]


def refine_encounters(m, jd, X):
    """Coarse Horizons samples smear fast flybys in the Hermite interpolation:
    around each sampled close approach (below three times the Missions page
    threshold) fetch 10 min steps within 2 days (inner planets, Moon) or 1 h
    steps within 6 days (outer planets) and merge them."""
    from halo.missions import FLYBY_KM, PLANETS
    spice.load_default()
    et = (jd - JD_J2000) * C.DAY
    near, fine = [], []
    for body in (*PLANETS, "MOON"):
        P = np.array(spice.state(body, list(et), "SUN", "ECLIPJ2000"))
        d = np.linalg.norm(X[:, :3] - P[:, :3], axis=1)
        outer = body in ("JUPITER", "SATURN", "URANUS", "NEPTUNE")
        half, step = (6.0, "1 h") if outer else (2.0, "10 m")
        for i in range(1, len(d) - 1):
            if d[i] <= d[i - 1] and d[i] <= d[i + 1] and d[i] < 3 * FLYBY_KM[body]:
                lo, hi = max(jd[i] - half, jd[0]), min(jd[i] + half, jd[-1])
                fine.append(jpl.horizons_vectors(str(m["id"]), f"JD{lo:.6f}", f"JD{hi:.6f}", step))
                near.append(f"{body.title()} {spice.et2utc(float(et[i]), 'ISOC', 0)[:10]}")
    for jf, Xf in fine:
        jd, X = np.r_[jd, jf], np.vstack([X, Xf])
    jd, idx = np.unique(np.round(jd, 7), return_index=True)
    return jd, X[idx], near


def _horizons_window_covers(prev, horizons):
    """True if the manifest's recorded config matches the requested window
    (compared by configured dates/step; the SPK on disk is accepted as-is)."""
    if not prev or "horizons" not in prev:
        return False
    return tuple(prev["horizons"]) == tuple(horizons)


def fetch(m, prev=None, refresh=False):
    OUT.mkdir(parents=True, exist_ok=True)
    note_reused = ""
    if "url" in m:
        path = OUT / Path(m["url"]).name
        prev_file = (prev or {}).get("file")
        same_url = (prev or {}).get("url") == m["url"] or prev_file == path.name
        reusable = path.exists() and same_url and not refresh
        if not reusable:
            with requests.get(m["url"], stream=True, timeout=600, headers={"User-Agent": "halo"}) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
        else:
            note_reused = " [reused]"
        source = f"mission SPK ({'NAIF' if 'naif' in m['url'] else 'ESA SPICE service'}): {m['url']}"
        meta_extras = dict(url=m["url"])
    else:
        a, b, step = m["horizons"]
        path = OUT / f"horizons_{abs(m['id'])}.bsp"
        reusable = (path.exists() and not refresh and _horizons_window_covers(prev, m["horizons"]))
        if not reusable:
            jd, X = jpl.horizons_vectors(str(m["id"]), a, b, step)
            jd, X, near = refine_encounters(m, jd, X)
            if path.exists():
                path.unlink()
            export.write_spk(path, int(m["id"]), 10, "ECLIPJ2000", (jd - JD_J2000) * C.DAY, X,
                             comment=f"JPL Horizons vectors of {m['name']} ({m['id']}), step {step}; "
                                     f"finer steps around {', '.join(near) or 'no'} encounters")
        else:
            note_reused = " [reused]"
        source = (f"JPL Horizons state vectors written to a local SPK type 13 ({m['horizons'][2]} steps; "
                  f"10 min within 2 d of inner-planet and lunar encounters, 1 h within 6 d of outer-planet ones)")
        meta_extras = dict(horizons=list(m["horizons"]))
    spice.load_default()
    return dict(name=m["name"], id=m["id"], file=path.name, source=source, note=m["note"],
                size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                coverage=coverage(path, m["id"]), reused=bool(note_reused),
                ended=bool(m.get("ended", False)), **meta_extras)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="limit to these mission names (exact match)")
    ap.add_argument("--refresh", action="store_true", help="refetch even when the local kernel is up to date")
    a = ap.parse_args()
    old = {e["name"]: e for e in json.loads(MANIFEST.read_text())} if MANIFEST.exists() else {}
    for m in MISSIONS:
        if a.only and m["name"] not in a.only:
            continue
        try:
            entry = fetch(m, prev=old.get(m["name"]), refresh=a.refresh)
            old[m["name"]] = entry
            tag = " [reused]" if entry.pop("reused", False) else ""
            print(f"{m['name']:28s} {entry['size'] / 1e6:7.1f} MB  "
                  f"{spice.et2utc(entry['coverage'][0], 'ISOC', 0)[:10]} to "
                  f"{spice.et2utc(entry['coverage'][1], 'ISOC', 0)[:10]}{tag}")
        except Exception as ex:  # noqa: BLE001
            print(f"{m['name']}: not fetched ({ex})")
    MANIFEST.write_text(json.dumps([old[m["name"]] for m in MISSIONS if m["name"] in old], indent=1))
    print(f"wrote {MANIFEST}")
    referenced = {old[m["name"]]["file"] for m in MISSIONS if m["name"] in old}
    orphans = sorted(p.name for p in OUT.glob("*.bsp") if p.name not in referenced)
    if orphans:
        print("orphan kernels (no longer referenced; remove manually to save space):")
        for n in orphans:
            print(f"  kernels/missions/{n}")
