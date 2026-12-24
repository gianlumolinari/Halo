"""Build the mission trajectories of the Missions page from JPL Horizons and SPICE kernels.

    python tools/build_mission_data.py [--events] [KEY ...]      # all, or the missions named

Every state is one that JPL, NAIF or ESA publishes for that spacecraft
(reconstructed where it has flown, predicted for the future). Most come from
JPL Horizons; the two Voyagers, DART's last seconds, JUICE, Hera and SMART-1
come from kernels (KERNELS below). Hiten has no published ephemeris; its path is
computed (see `hiten`). Kernels are looked up by name in the folder
$HALO_MISSION_KERNELS or kernels/missions.

Sampling. States are asked for more and more densely until the path turns by a
few degrees at most from one to the next. Then only those are kept that a cubic
through positions and velocities needs to give back all the others within
TOL of the size of the picture (`thin`). Halo draws this cubic. The largest
difference from the source at other, independent dates is written to the file.

The closest approaches listed with each mission are found in the same data: a
coarse search on the sampled path, then a one-minute grid around each minimum.
They are kept from the existing file unless --events is given.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from halo import constants as C
from halo import jpl, spice
from halo.mission_kernels import cubic

OUT = Path(__file__).resolve().parents[1] / "src" / "halo" / "data" / "kernels"
JD0 = 2451545.0
# name -> (Horizons target, radius [km], search distance [km])
BODY = {
    "mercury": ("199", 2439.4, 2e6), "venus": ("299", 6051.8, 3e6), "earth": ("399", 6378.1, 3e6),
    "moon": ("301", 1737.4, 1e5), "mars": ("499", 3396.2, 3e6), "phobos": ("401", 11.1, 1500.0),
    "deimos": ("402", 6.3, 0.0),
    "jupiter": ("599", 71492.0, 5e7), "io": ("501", 1821.5, 0.0), "europa": ("502", 1560.8, 1e4),
    "ganymede": ("503", 2631.2, 1e4), "callisto": ("504", 2410.3, 1e4),
    "saturn": ("699", 60268.0, 3e7), "titan": ("606", 2574.8, 1.5e4), "enceladus": ("602", 252.1, 5e3),
    "miranda": ("705", 235.8, 0.0), "ariel": ("701", 578.9, 0.0), "umbriel": ("702", 584.7, 0.0), "titania": ("703", 788.9, 0.0),
    "oberon": ("704", 761.4, 0.0), "charon": ("901", 606.0, 1e5), "rhea": ("605", 763.8, 0.0), "dione": ("604", 561.4, 0.0),
    "uranus": ("799", 25559.0, 3e7), "neptune": ("899", 24764.0, 3e7), "triton": ("801", 1353.4, 3e5),
    "pluto": ("999", 1188.3, 3e6),
    "ceres": ("1;", 469.7, 0.0), "vesta": ("4;", 262.7, 0.0), "lutetia": ("21;", 49.0, 1e6), "steins": ("2867;", 2.6, 1e6),
    "bennu": ("101955;", 0.245, 0.0), "ryugu": ("162173;", 0.448, 0.0), "apophis": ("99942;", 0.17, 1e6),
    "67p": ("DES=67P;CAP", 2.0, 0.0), "arrokoth": ("486958;", 9.0, 1e6),
    "dinkinesh": ("152830;", 0.36, 1e6), "donaldjohanson": ("52246;", 1.95, 1e6), "eurybates": ("3548;", 32.0, 1e6),
    "polymele": ("15094;", 10.5, 1e6), "leucus": ("11351;", 17.0, 1e6), "orus": ("21900;", 25.0, 1e6),
    "patroclus": ("617;", 56.0, 1e6), "eros": ("433;", 8.4, 0.0), "mathilde": ("253;", 26.4, 1e6),
    "itokawa": ("25143;", 0.16, 0.0), "didymos": ("65803;", 0.39, 0.0), "16 psyche": ("16;", 111.0, 0.0),
    "wild 2": ("DES=81P;CAP", 2.0, 1e6), "tempel 1": ("DES=9P;CAP", 3.0, 1e6), "hartley 2": ("DES=103P;CAP", 0.6, 1e6),
}
# Flybys of small bodies: the orbit solution JPL serves today differs from the one the
# spacecraft was flown with by up to thousands of km, so only the date is given for these.
SMALL = {k for k, v in BODY.items() if not v[0].isdigit()}
# phase = kind, title, start, stop, step, bodies drawn, bodies searched for close approaches
# kind: "sun" heliocentric; "@body" body-centred; "rot:P1-P2:centre" rotating with P2 about P1
GALILEAN, SATURNIAN = ["io", "europa", "ganymede", "callisto"], ["enceladus", "dione", "rhea", "titan"]
MISSIONS = {
    "europa_clipper": (-159, "Europa Clipper", ["europa", "jupiter"], [
        ("sun", "Cruise to Jupiter", "2024-10-16", "2030-04-10", "2 d", ["earth", "mars", "jupiter"], ["mars", "earth"]),
        ("@jupiter", "Tour of Jupiter's moons", "2030-04-12", "2034-08-25", "2 h",
         ["europa", "ganymede", "callisto"], ["europa", "ganymede", "callisto"])]),
    "capstone": (-1176, "CAPSTONE", ["moon"], [
        ("@earth", "Ballistic transfer to the Moon", "2022-07-05", "2022-11-13", "3 h", ["moon"], []),
        ("rot:EARTH-MOON:moon", "Near-rectilinear halo orbit", "2022-11-20", "2023-02-20", "1 h", [], ["moon"])]),
    "genesis": (-47, "Genesis", ["sun"], [
        ("rot:SUN-EARTH:earth", "L1 halo orbit and return by way of L2", "2001-08-12", "2004-09-07", "12 h", ["moon"], [])]),
    "gaia": (-139479, "Gaia", ["earth"], [
        ("rot:SUN-EARTH:earth", "Orbit about Sun–Earth L2", "2014-01-10", "2019-12-31", "1 d", ["moon"], [])]),
    "jwst": (-170, "James Webb Space Telescope", ["earth"], [
        ("rot:SUN-EARTH:earth", "Halo orbit about Sun–Earth L2", "2021-12-26", "2025-12-31", "1 d", ["moon"], [])]),
    "mars_express": (-41, "Mars Express", ["mars", "phobos"], [
        ("@mars", "Orbits around the Phobos flyby of March 2010", "2010-03-01", "2010-03-06", "5 m",
         ["phobos", "deimos"], ["phobos"])]),
    "equuleus": (-101, "EQUULEUS", ["moon"], [
        ("@earth", "Lunar flyby and low-energy cruise", "2022-11-17", "2023-05-18", "3 h", ["moon"], ["moon"])]),
    "hayabusa2": (-37, "Hayabusa2", ["ryugu"], [
        ("sun", "Earth to Ryugu and back", "2014-12-04", "2020-12-05", "2 d", ["earth", "ryugu"], ["earth", "ryugu"])]),
    "artemis_themis": (-192, "ARTEMIS-P1 (THEMIS-B)", ["moon"], [
        ("rot:EARTH-MOON:moon", "Orbits about the Earth–Moon L2 and L1 points", "2010-08-25", "2011-06-27", "3 h", [], [])]),
    "bepicolombo": (-121, "BepiColombo", ["mercury", "venus"], [
        ("sun", "Cruise to Mercury", "2018-10-21", "2026-11-20", "2 d", ["earth", "venus", "mercury"],
         ["earth", "venus", "mercury"])]),
    "voyager1": (-31, "Voyager 1", ["jupiter", "saturn", "titan"], [
        ("sun", "Jupiter and Saturn", "1977-09-06", "1981-12-31", "2 d", ["earth", "jupiter", "saturn"],
         ["jupiter", "saturn", "titan"]),
        ("@jupiter", "Flyby of Jupiter, March 1979", "1979-03-01", "1979-03-10", "30 m", GALILEAN, ["jupiter"]),
        ("@saturn", "Flyby of Titan and Saturn, November 1980", "1980-11-10", "1980-11-16", "30 m", SATURNIAN, ["titan", "saturn"])]),
    "voyager2": (-32, "Voyager 2", ["jupiter", "saturn", "uranus", "neptune", "triton"], [
        ("sun", "The four giant planets", "1977-08-21", "1990-06-30", "5 d",
         ["earth", "jupiter", "saturn", "uranus", "neptune"], ["jupiter", "saturn", "uranus", "neptune", "triton"]),
        ("@jupiter", "Flyby of Jupiter, July 1979", "1979-07-05", "1979-07-15", "30 m", GALILEAN, ["jupiter"]),
        ("@saturn", "Flyby of Saturn, August 1981", "1981-08-23", "1981-08-30", "30 m", SATURNIAN, ["saturn"]),
        ("@uranus", "Flyby of Uranus, January 1986", "1986-01-23", "1986-01-26 12:00", "10 m",
         ["miranda", "ariel", "umbriel", "titania", "oberon"], ["uranus"]),
        ("@neptune", "Flyby of Neptune and Triton, August 1989", "1989-08-24", "1989-08-27", "10 m", ["triton"], ["neptune", "triton"])]),
    "new_horizons": (-98, "New Horizons", ["pluto", "arrokoth", "charon"], [
        ("sun", "Jupiter, Pluto and Arrokoth", "2006-01-20", "2019-06-30", "5 d", ["earth", "jupiter", "pluto", "arrokoth"],
         ["jupiter", "pluto", "arrokoth"]),
        ("@jupiter", "Flyby of Jupiter, February 2007", "2007-02-20", "2007-03-08", "1 h", GALILEAN, ["jupiter"]),
        ("@pluto", "Flyby of Pluto, July 2015", "2015-07-14 04:00", "2015-07-14 20:00", "2 m", ["charon"], ["pluto", "charon"])]),
    "cassini": (-82, "Cassini", ["saturn", "titan", "enceladus", "venus"], [
        ("sun", "Cruise to Saturn", "1997-10-16", "2004-06-30", "3 d", ["venus", "earth", "jupiter", "saturn"],
         ["venus", "earth", "jupiter"]),
        ("@saturn", "Saturn tour, first two years", "2004-07-03", "2006-07-01", "2 h", ["titan", "enceladus"],
         ["titan", "enceladus"])]),
    "juno": (-61, "Juno", ["jupiter"], [
        ("sun", "Cruise to Jupiter", "2011-08-06", "2016-07-04", "2 d", ["earth", "mars", "jupiter"], ["earth"]),
        ("@jupiter", "53-day polar orbits", "2016-07-06", "2017-12-31", "1 h", ["io", "europa", "ganymede", "callisto"], [])]),
    "rosetta": (-226, "Rosetta", ["67p", "lutetia", "steins", "mars"], [
        ("sun", "Ten years to comet 67P", "2004-03-03", "2016-09-29", "4 d", ["earth", "mars", "jupiter", "67p"],
         ["earth", "mars", "steins", "lutetia", "67p"])]),
    "dawn": (-203, "Dawn", ["vesta", "ceres"], [
        ("sun", "Vesta, then Ceres", "2007-09-28", "2018-10-30", "4 d", ["earth", "mars", "vesta", "ceres"],
         ["mars", "vesta", "ceres"])]),
    "osiris": (-64, "OSIRIS-REx and OSIRIS-APEX", ["bennu", "apophis"], [
        ("sun", "Bennu, sample return, then Apophis", "2016-09-10", "2029-06-30", "4 d", ["earth", "bennu", "apophis"],
         ["earth", "bennu", "apophis"])]),
    "lucy": (-49, "Lucy", ["eurybates", "polymele", "leucus", "orus", "patroclus", "donaldjohanson"], [
        ("sun", "To the Jupiter Trojans", "2021-10-18", "2033-03-10", "4 d", ["earth", "jupiter", "eurybates", "patroclus"],
         ["earth", "dinkinesh", "donaldjohanson", "eurybates", "polymele", "leucus", "orus", "patroclus"])]),
    "parker": (-96, "Parker Solar Probe", ["sun", "venus"], [
        ("sun", "Venus flybys towards the Sun", "2018-08-13", "2025-06-30", "1 d", ["venus", "earth"], ["venus"])]),
    "messenger": (-236, "MESSENGER", ["mercury", "venus"], [
        ("sun", "Cruise to Mercury orbit", "2004-08-04", "2011-03-16", "2 d", ["earth", "venus", "mercury"],
         ["earth", "venus", "mercury"])]),
    "galileo": (-77, "Galileo", ["jupiter", "io", "europa", "ganymede", "callisto", "venus"], [
        ("sun", "Cruise to Jupiter", "1989-10-20", "1995-12-05", "3 d", ["venus", "earth", "jupiter"], ["venus", "earth"]),
        ("@jupiter", "Prime mission at Jupiter", "1995-12-10", "1997-12-15", "2 h", ["io", "europa", "ganymede", "callisto"],
         ["europa", "ganymede", "callisto"])]),
    "near": (-93, "NEAR Shoemaker", ["eros"], [
        ("sun", "To Eros", "1996-02-20", "2001-02-11", "3 d", ["earth", "eros"], ["mathilde", "earth", "eros"])]),
    "pioneer10": (-23, "Pioneer 10", ["jupiter"], [
        ("sun", "First flight to Jupiter", "1972-03-05", "1976-01-01", "3 d", ["earth", "jupiter"], ["jupiter"]),
        ("@jupiter", "Flyby of Jupiter, December 1973", "1973-11-30", "1973-12-08", "30 m", GALILEAN, ["jupiter"])]),
    "stardust": (-29, "Stardust", ["wild2", "tempel1"], [
        ("sun", "Comets Wild 2 and Tempel 1", "1999-02-09", "2011-03-01", "4 d", ["earth", "wild 2", "tempel 1"],
         ["earth", "wild 2", "tempel 1"])]),
    "deep_impact": (-140, "Deep Impact (EPOXI)", ["tempel1", "hartley2"], [
        ("sun", "Comets Tempel 1 and Hartley 2", "2005-01-14", "2010-12-31", "3 d", ["earth", "tempel 1", "hartley 2"],
         ["earth", "tempel 1", "hartley 2"])]),
    "ulysses": (-55, "Ulysses", ["sun", "jupiter"], [
        ("sun", "Over the poles of the Sun by way of Jupiter", "1990-10-08", "1998-06-01", "4 d", ["earth", "jupiter"],
         ["jupiter"]),
        ("@jupiter", "Flyby of Jupiter, February 1992", "1992-02-02", "1992-02-15", "30 m", GALILEAN, ["jupiter"])]),
    "hayabusa": (-130, "Hayabusa", ["itokawa"], [
        ("sun", "Return to Earth with the Itokawa sample", "2009-01-28", "2010-06-12", "2 d", ["earth", "itokawa"], [])]),
    "mmx": (-239, "Martian Moons eXploration (MMX)", ["phobos", "mars", "deimos"], [
        ("sun", "Early cruise to Mars", "2026-10-21", "2027-01-15", "1 d", ["earth", "mars"], [])]),
    "dart": (-135, "DART", ["didymos", "dimorphos"], [
        ("sun", "Earth to the Didymos system", "2021-11-25", "2022-09-26", "1 d", ["earth", "didymos"], []),
        ("dart_impact",)]),
    "psyche": (-255, "Psyche", ["psyche", "mars"], [
        ("sun", "To asteroid 16 Psyche by way of Mars", "2023-10-14", "2029-02-25", "4 d", ["earth", "mars", "16 psyche"],
         ["mars", "16 psyche"])]),
    "artemis2": (-1024, "Artemis II", ["moon"], [
        ("@earth", "Free return around the Moon", "2026-04-02 04:00", "2026-04-10 06:00", "20 m", ["moon"], ["moon"])]),
    "apophis2029": ("99942;", "Apophis, Earth flyby of 13 April 2029", ["apophis"], [
        ("@earth", "Inside the geostationary ring", "2029-04-11", "2029-04-16", "10 m", ["moon"], ["earth"])]),
    "oterma": ("DES=39P;CAP;NOFRAG", "Comet 39P/Oterma", ["oterma", "jupiter"], [
        ("sun", "Outside Jupiter's orbit, inside, and out again", "1910-01-01", "1990-01-01", "20 d", ["earth", "jupiter"], ["jupiter"]),
        ("rot:SUN-JUPITER:sun", "The same path in the frame that turns with Jupiter", "1910-01-01", "1990-01-01", "20 d", ["jupiter"], [])]),
    "juice": (-28, "JUICE", ["ganymede", "callisto", "europa", "jupiter", "venus"], [
        ("sun", "Cruise to Jupiter", 734788869.0, 995716869.0, "1 d", ["venus", "earth", "mars", "jupiter"], []),
        ("@jupiter", "Tour of Jupiter's moons", 995112069.0, 1102248070.0, "1 h", ["io", "europa", "ganymede", "callisto"], []),
        ("@ganymede", "Orbit about Ganymede", 1101816070.0, 1129256890.0, "10 m", [], [])]),
    "hera": (-91, "Hera", ["didymos", "dimorphos", "mars", "deimos"], [
        ("sun", "Cruise to Didymos", "2024-10-08", "2026-11-23", "1 d", ["earth", "mars", "didymos"], []),
        ("@didymos", "Around Didymos", "2027-01-31", "2027-04-30", "20 m", ["dimorphos"], []),
        ("@didymos", "The cubesats Milani and Juventas", "2027-02-01", "2027-03-23", "20 m", ["dimorphos", "juventas"], [])]),
    "hiten": (None, "Hiten", ["moon"], [("hiten",)]),
    "soho": (-21, "SOHO", ["sun", "earth"], [
        ("rot:SUN-EARTH:earth", "Transfer and halo orbit about Sun–Earth L1", "1995-12-03", "1998-06-20", "12 h", ["moon"], [])]),
    "lisa_pathfinder": (-141043, "LISA Pathfinder", ["earth"], [
        ("rot:SUN-EARTH:earth", "Raising the orbit, then to Sun–Earth L1", "2015-12-04", "2016-04-01", "2 h", ["moon"], [])]),
    "solar_orbiter": (-144, "Solar Orbiter", ["sun", "venus"], [
        ("sun", "Venus tilts the orbit", "2020-02-11", "2030-10-01", "2 d", ["venus", "earth"], ["venus", "earth"])]),
    "smart_1": (-238, "SMART-1", ["moon"], [
        ("@earth", "Spiral with an ion engine", "2003-09-28", "2004-11-15", "10 m", ["moon"], []),
        ("@moon", "Down to the science orbit", "2004-11-15", "2005-03-01", "10 m", [], [])]),
    "euclid": (-680, "Euclid", ["earth"], [
        ("rot:SUN-EARTH:earth", "Orbit about Sun–Earth L2", "2023-07-02", "2026-12-14", "12 h", ["moon"], [])]),
    "roman": (-211, "Nancy Grace Roman Space Telescope", ["earth"], [
        ("rot:SUN-EARTH:earth", "Transfer to Sun–Earth L2", "2026-08-31", "2028-12-05", "12 h", ["moon"], [])]),
    "tess": (-95, "TESS", ["earth", "moon"], [
        ("@earth", "Phasing loops, flyby of the Moon, 2:1 resonance", "2018-04-19", "2018-09-01", "1 h", ["moon"], ["moon"]),
        ("rot:EARTH-MOON:earth", "The 2:1 resonance in the rotating frame", "2018-06-15", "2018-12-01", "2 h", ["moon"], [])]),
    "lro": (-85, "Lunar Reconnaissance Orbiter", ["moon"], [
        ("@earth", "To the Moon in under five days", "2009-06-19 00:00", "2009-06-23 09:40", "20 m", ["moon"], []),
        ("@moon", "Into a polar orbit", "2009-06-22 00:00", "2009-06-29 00:00", "5 m", [], [])]),
    "mro": (-74, "Mars Reconnaissance Orbiter", ["mars"], [
        ("sun", "Cruise to Mars", "2005-08-13", "2006-03-10", "1 d", ["earth", "mars"], []),
        ("@mars", "Braking in the atmosphere", "2006-04-06", "2006-09-13", "10 m", ["phobos", "deimos"], [])]),
    "hubble": (-48, "Hubble Space Telescope", ["earth"], [
        ("@earth", "One day in orbit", "2026-12-01 00:00", "2026-12-02 00:00", "2 m", [], [])]),
    "iss": (-125544, "International Space Station", ["earth"], [
        ("@earth", "One day in orbit", "2026-12-01 00:00", "2026-12-02 00:00", "2 m", [], [])]),
}
PARENT = {"titan": "saturn", "triton": "neptune", "charon": "pluto"}
CRAFT = {"The cubesats Milani and Juventas": "-9102"}         # a path of another spacecraft of the mission
CENTRE = {"sun": "500@10", "ganymede": "500@503", "earth": "500@399", "moon": "500@301", "venus": "500@299", "mars": "500@499", "jupiter": "500@599", "saturn": "500@699",
          "uranus": "500@799", "neptune": "500@899", "pluto": "500@999"}


# Horizons serves a patched-conic path for the Voyagers up to 1990 ("rough accuracy", its own notes say).
# NAIF has the encounters as reconstructed by R. A. Jacobson; the cruise between them is the older merged file.
NAIF = "https://naif.jpl.nasa.gov/pub/naif/VOYAGER/kernels/spk/"
VOYAGER = {"-31": ["voyager_1.ST+1991_a54418u.merged.bsp", "vgr1_jup230.bsp", "vgr1_sat337.bsp"],
           "-32": ["voyager_2.ST+1992_m05208u.merged.bsp", "vgr2_jup230.bsp", "vgr2_sat337.bsp", "vgr2.ura182.bsp",
                   "vgr2_nep097.bsp"]}
VOYAGER_DIR = Path.home() / ".cache" / "halo" / "voyager"


def _voyager_spk(target):
    """One SPK with the spacecraft segments only: cruise first, encounters on top."""
    import urllib.request
    import spiceypy as sp
    out = VOYAGER_DIR / f"voyager{target[-1]}.bsp"
    if out.exists():
        return out
    VOYAGER_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    h = sp.spkopn(str(tmp), "Voyager, NAIF segments", 0)
    for n in VOYAGER[target]:
        f = VOYAGER_DIR / n
        if not f.exists():
            f.write_bytes(urllib.request.urlopen(NAIF + n, timeout=120).read())
        g, todo = sp.spklef(str(f)), []
        sp.dafbfs(g)
        while sp.daffna():
            d = sp.dafgs()
            dc, ic = sp.dafus(d, 2, 6)
            if int(ic[0]) == int(target):
                todo.append((np.array(d[:5]), sp.dafgn(), dc[0], dc[1]))
        for d, name, a, b in todo:
            sp.spksub(g, d, name, a, b, h)
        sp.spkuef(g)
    sp.spkcls(h)
    tmp.rename(out)
    return out


def _voyager(target, start, stop, step, centre):
    import spiceypy as sp
    sp.furnsh(str(_voyager_spk(target)))
    a, b = (float(x[2:]) if x.startswith("JD") else JD0 + sp.str2et(x + " TDB") / C.DAY for x in (start, stop))
    if " " in step:
        n, u = step.split()
        h = float(n) * {"d": 1.0, "h": 1 / 24, "m": 1 / 1440}[u[0]]
        jd = a + h * np.arange(int((b - a) / h + 1e-6) + 1)
    else:
        jd = np.linspace(a, b, int(step) + 1)
    et, cid = (jd - JD0) * C.DAY, centre.split("@")[1]
    about = 10 if cid in ("10", "399") else int(cid[0]) if len(cid) == 3 else int(cid)
    X = np.array([sp.spkgeo(int(target), float(t), "ECLIPJ2000", about)[0] for t in et])
    if int(cid) != about:                                # a planet's centre or a moon, from Horizons
        X = X - jpl.horizons_vectors(cid, start, stop, step, center=f"500@{about}")[1]
    return et, X


# ---- kernels that Horizons does not have, or has with less detail
KERNEL_DIR = Path(os.environ.get("HALO_MISSION_KERNELS", OUT.parents[3] / "kernels" / "missions"))
ESA, PDS = "https://spiftp.esac.esa.int/data/SPICE/", "https://naif.jpl.nasa.gov/pub/naif/pds/pds4/dart/dart_spice/spice_kernels/spk/"
KERNELS = {
    "juice": (ESA + "JUICE/kernels/spk/", ["juice_crema_5_2_v01.bsp", "noe-5-2023_20200101_20500101.bsp"],
              "ESA SPICE kernel juice_crema_5_2_v01.bsp (planned trajectory, CReMA 5.2)"),
    "hera": (ESA + "HERA/kernels/spk/", ["didymos_hor_200101_400101_v02.bsp", "didymos_flp_000007_260701_270701_v01.bsp",
              "dimorphos_flp_000007_260701_270701_v01.bsp", "hera_flp_000007_241007_270430_v02.bsp", "hera_fcp_000102_241007_261104_v01.bsp",
              "hera_milani_mlp_270130_270417_v01.bsp", "hera_milani_V6_270326_270627_v02.bsp", "hera_juventas_mlp_270116_270324_v02.bsp",
              "hera_juventas_V0_270323_270604_v02.bsp"],
             "ESA SPICE kernels hera_fcp_000102 and hera_flp_000007 (planned after November 2026)"),
    "smart_1": (ESA + "SMART-1/kernels/spk/", ["ORMS__041111020517_00206.BSP", "ORES_______________00125.BSP"],
                "ESA SPICE kernels ORES 125 and ORMS 206"),
    "dart_impact": (PDS, ["didymos_barycenter_s205_v01.bsp", "didymos_system_s542_v01.bsp", "dart_2022_269_2022_269_spc_v04.bsp",
                          "licia_2022_269_2022_269_tlf_v01.bsp"], ""),
}
NAIF_ID = {"sun": "10", "mercury": "199", "venus": "299", "earth": "399", "moon": "301", "mars": "4", "jupiter": "5",
           "io": "501", "europa": "502", "ganymede": "503", "callisto": "504"}


def furnish(key):
    """Load the kernels of one mission and nothing else but the general ones."""
    import spiceypy as sp
    sp.kclear()
    spice._loaded.clear()
    spice.load_default()
    for n in KERNELS[key][1]:
        f = next(iter(KERNEL_DIR.rglob(n)), None)
        if f is None:
            raise FileNotFoundError(f"{n}: not in {KERNEL_DIR}; ESA and NAIF publish it at {KERNELS[key][0]}")
        sp.furnsh(str(f))


def spk(target, et, centre, frame="ECLIPJ2000"):
    import spiceypy as sp
    one = np.ndim(et) == 0
    return np.array(sp.spkezr(str(target), float(et) if one else np.asarray(et, float), frame, "NONE", str(centre))[0])


def vec(target, start, stop, step, centre="500@10"):
    if str(target) in VOYAGER:
        return _voyager(str(target), start, stop, step, centre)
    jd, X = jpl.horizons_vectors(str(target), start, stop, step, center=centre)
    return (jd - JD0) * C.DAY, X


DE440 = {"sun": 10, "mercury": 199, "venus": 299, "earth": 399, "moon": 301, "mars": 4, "jupiter": 5, "saturn": 6, "uranus": 7,
         "neptune": 8}


def planet(body, centre):
    """A planet or the Moon from DE440, the planetary ephemeris of JPL. From Mars on it is the barycentre with the moons."""
    def fetch(a, b, n):
        et = np.linspace(a, b, n + 1)
        return et, spk(DE440[body], et, DE440[centre])
    return fetch


def horizons(target, centre):
    """fetch(et0, et1, n) -> n + 1 states at equal steps."""
    def fetch(a, b, n):
        et = np.linspace(a, b, n + 1)
        out = []
        for k in range(0, n + 1, 40000):                  # Horizons answers with 90,024 lines at most
            q = et[k: k + 40001]
            if len(q) == 1:
                break
            a_, b_ = (f"JD{JD0 + x / C.DAY:.9f}" for x in (q[0], q[-1]))
            out.append(vec(target, a_, b_, str(len(q) - 1), CENTRE[centre])[1][0 if k == 0 else 1:])
        X = np.concatenate(out)
        if len(X) != len(et):
            raise ValueError(f"{target}: {len(X)} states for {len(et)} dates")
        return et, X
    return fetch


def kernel(target, centre, frame):
    def fetch(a, b, n):
        et = np.linspace(a, b, n + 1)
        return et, spk(target, et, centre, frame)
    return fetch


# ---- sampling
TOL = 3e-6           # of the largest side of the box round the path
TURN = 12.0          # largest turn of the velocity between two states that are kept [deg]


def turn(v):
    """Angle between the velocities at the two ends of each piece [deg]."""
    n = np.linalg.norm(v, axis=1)
    c = np.einsum("ij,ij->i", v[1:], v[:-1]) / np.maximum(n[1:] * n[:-1], 1e-30)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def dense(fetch, a, b, n, ext=None, rounds=14):
    """States so dense that the path turns by TURN / 2 at most between two, or that the piece is too short to be seen."""
    et, X = fetch(a, b, n)
    if ext is None:
        ext = np.ptp(X[:, :3], axis=0).max()
    for _ in range(rounds):
        L, h = np.linalg.norm(np.diff(X[:, :3], axis=0), axis=1), np.diff(et)
        bad = (turn(X[:, 3:]) > TURN / 2) & (L > 3e-4 * ext) & (h > 2.0)
        # leave out every other state: does the cubic through its neighbours find it?
        off = np.linalg.norm(cubic(et[::2], X[::2, :3], X[::2, 3:], et[1:-1:2]) - X[1:-1:2, :3], axis=1) > 3 * TOL * ext
        for k in (0, 1):                                  # the pieces before and after the state
            q = 2 * np.flatnonzero(off) + k
            bad[q[h[q] > 120.0]] = True
        if not bad.any():
            break
        i = np.flatnonzero(bad)
        groups = np.split(i, np.flatnonzero(np.diff(i) > 50) + 1)
        if len(groups) > 12 and len(et) < 150_000:        # few large requests, not many small ones
            groups, fac = [np.arange(len(et) - 1)], 2
        else:
            fac = 8
        for g in reversed(groups):
            p, q = g[0], g[-1] + 1
            e2, X2 = fetch(et[p], et[q], fac * (q - p))
            et, X = np.concatenate([et[:p], e2, et[q + 1:]]), np.concatenate([X[:p], X2, X[q + 1:]])
    return et, X, ext


def thin(et, X, tol):
    """Indices of the states that are kept (see the text at the top)."""
    r, v = X[:, :3], X[:, 3:]
    keep, i, last, jump = [0], 0, len(et) - 1, 4

    def good(i, j):
        if j <= i + 1:
            return True
        n = np.linalg.norm(v[i: j + 1], axis=1)
        if (v[i: j + 1] @ v[i] < np.cos(np.radians(TURN)) * n * n[0]).any():
            return False
        k = slice(i + 1, j)
        return np.abs(cubic(et[[i, j]], r[[i, j]], v[[i, j]], et[k]) - r[k]).max() <= tol
    while i < last:
        lo, hi = i + 1, min(i + max(jump, 2), last)
        while hi < last and good(i, hi):
            lo, hi = hi, min(i + 2 * (hi - i), last)
        if good(i, hi):
            lo = hi
        while hi - lo > 1:
            m = (lo + hi) // 2
            lo, hi = (m, hi) if good(i, m) else (lo, m)
        jump = lo - i
        i = lo
        keep.append(i)
    return np.array(keep)


def path(fetch, a, b, n, tol=TOL, ext=None):
    """(et, r, v, largest difference [km] of the cubic from the source at 1,999 other dates)."""
    et, X, ext = dense(fetch, a, b, n, ext)
    k = thin(et, X, tol * ext)
    et, X = et[k], X[k]
    r, v = X[:, :3].astype(np.float32), X[:, 3:].astype(np.float32)
    e2, X2 = fetch(a, b, 1999)
    return et, r, v, float(np.linalg.norm(cubic(et, r, v, e2) - X2[:, :3], axis=1).max()), ext


def close_approaches(target, name, start, stop, step):
    """[(et, distance km, relative speed km/s)] of the sampled minima below the
    body's search distance; for a body the mission stayed at, the arrival."""
    tid, R, lim = BODY[name]
    et, S = vec(target, start, stop, step)
    _, B = vec(tid, start, stop, step)
    d = np.linalg.norm(S[:, :3] - B[:, :3], axis=1)
    if lim == 0.0:                                       # rendezvous: the first day within 20,000 km
        i = np.flatnonzero(d < 2e4)
        return [dict(et=float(et[i[0]]), rendezvous=True)] if len(i) else []
    h = et[1] - et[0]
    vmax = np.linalg.norm(S[:, 3:] - B[:, 3:], axis=1)
    out = []
    for i in range(1, len(d) - 1):
        if d[i] <= d[i - 1] and d[i] < d[i + 1] and d[i] < lim + vmax[i] * h:
            # straight-line time of closest approach, then a one-minute grid around it
            r, v = S[i, :3] - B[i, :3], S[i, 3:] - B[i, 3:]
            tc = et[i] + float(np.clip(-np.dot(r, v) / np.dot(v, v), -h, h))
            if np.linalg.norm(r + (tc - et[i]) * v) > 3 * lim + 0.05 * vmax[i] * h:
                continue                                 # passes far outside the search distance
            for half, dt in ((min(h, 2 * C.DAY), "10 m"), (3600.0, "1 m")):
                a, b = (f"JD{JD0 + (tc + s * half) / C.DAY:.7f}" for s in (-1, 1))
                if tid.isdigit():                        # about the body itself, as its navigation solution is
                    tf, D = vec(target, a, b, dt, f"500@{tid}")
                else:
                    tf, Sf = vec(target, a, b, dt)
                    D = Sf - vec(tid, a, b, dt)[1]
                k = int(np.argmin(np.linalg.norm(D[:, :3], axis=1)))
                tc = tf[k]
            r, v = D[k, :3], D[k, 3:]
            u = float(np.clip(-np.dot(r, v) / np.dot(v, v), -60, 60))
            rc = float(np.linalg.norm(r + u * v))
            if rc < lim:
                out.append(dict(et=float(tc + u), alt_km=rc - R, v_rel_km_s=float(np.linalg.norm(v))))
    return out


def frame_of(p1, p2, et):
    """Rotation from ecliptic J2000 to the frame that turns with p2 about p1: x from p1 to p2, z along their angular momentum."""
    S = spice.state(p2, et, p1, "ECLIPJ2000")
    x = S[:, :3] / np.linalg.norm(S[:, :3], axis=1)[:, None]
    z = np.cross(S[:, :3], S[:, 3:])
    z /= np.linalg.norm(z, axis=1)[:, None]
    return np.stack([x, np.cross(z, x), z], axis=1)


def rotating(p1, p2, fetch):
    """The same states in the rotating frame; velocities as seen in it."""
    def g(a, b, n):
        et, X = fetch(a, b, n)
        R = frame_of(p1, p2, et)
        dR = (frame_of(p1, p2, et + 30.0) - frame_of(p1, p2, et - 30.0)) / 60.0
        return et, np.c_[np.einsum("nij,nj->ni", R, X[:, :3]),
                         np.einsum("nij,nj->ni", R, X[:, 3:]) + np.einsum("nij,nj->ni", dR, X[:, :3])]
    return g


def dart_impact():
    """The last 48 seconds, about Didymos, from the kernel made with the pictures of the approach.

    The reconstruction that covers the cruise differs from it by 2 to 7 km here, more than the size of the orbit of
    Dimorphos, so the two are not joined."""
    import spiceypy as sp
    furnish("dart_impact")
    c = sp.spkcov(str(next(KERNEL_DIR.rglob("dart_2022_269_2022_269_spc_v04.bsp"))), -135)
    t0, t1 = sp.wnfetd(c, 0)
    did, dim = "920065803", "120065803"
    left = np.geomspace(t1 - t0, 0.02, 360)              # each picture a fixed part closer than the one before
    et = np.r_[t1 - left, t1]
    X, D = spk(-135, et, did), spk(dim, et, did)
    rel = spk(-135, t1, dim)

    def period(t, sign):
        """One revolution from t, by the angle."""
        e = np.linspace(t, t + sign * 13.0 * 3600, 6001)
        r = spk(dim, e, did)[:, :3]
        n = np.cross(r[0], r[400])
        x, y = r[0] / np.linalg.norm(r[0]), np.cross(n, r[0]) / np.linalg.norm(np.cross(n, r[0]))
        th = np.abs(np.unwrap(np.arctan2(r @ y, r @ x)))
        k = int(np.argmax(th > 2 * np.pi))
        return abs(float(np.interp(2 * np.pi, th[: k + 1], np.abs(e[: k + 1] - t)))), r[: k + 1: 20]
    P0, before = period(t1 - 1.0, -1)
    P1, after = period(t1 + 1.0, 1)
    vd = spk(dim, t1, did)[3:]
    ang = float(np.degrees(np.arccos(rel[3:] @ vd / np.linalg.norm(rel[3:]) / np.linalg.norm(vd))))
    print(f"  last state {np.linalg.norm(rel[:3]) * 1e3:.0f} m from the centre of Dimorphos, {np.linalg.norm(rel[3:]):.3f} km/s, "
          f"{ang:.1f} deg from its motion; period {P0 / 3600:.3f} h -> {P1 / 3600:.3f} h")
    ev = [dict(et=float(t1), body="Dimorphos", alt_km=0.0, v_rel_km_s=float(np.linalg.norm(rel[3:])), note="impact",
               utc=sp.et2utc(t1, "ISOC", 0)[:16].replace("T", " "))]
    meta = dict(phase_id="impact", title="The impact on Dimorphos", central_body="didymos", frame_label="Didymos-centred, ecliptic J2000",
                is_impact_view=True, events=ev, body_names=["dimorphos"],
                extra_names=[f"Orbit before, {P0 / 3600:.2f} h", f"Orbit after, {P1 / 3600:.2f} h"], extent_km=1.75,
                facts=dict(period_before_h=P0 / 3600, period_after_h=P1 / 3600, impact_angle_deg=ang, last_m=float(np.linalg.norm(rel[:3]) * 1e3)),
                source="NAIF kernels dart_2022_269_2022_269_spc_v04.bsp and didymos_system_s542_v01.bsp",
                summary=f"The last 48 seconds, slower and slower. DART came in against the motion of Dimorphos ({ang:.0f}° between the two) at "
                        f"{np.linalg.norm(rel[3:]):.2f} km/s. The orbit of the moon became smaller, and {60 * (P0 - P1) / 3600:.0f} minutes shorter.")
    return meta, dict(ets=et, r=X[:, :3], v=X[:, 3:], b=[(et, D[:, :3], D[:, 3:])], e=[before, after])


def hiten():
    """Hiten in March 1990. No ephemeris of it is published, so this path is computed, not measured.

    Published (Wikipedia and JAXA's page): the first orbit had its perigee 262 km up and an inclination of 31 degrees, and the
    first flyby of the Moon was on 18 March 1990 at 20:04:09 UTC at 16,472.4 km (taken here from the centre). Of the paths with
    these numbers at the perigee 3.4 days before the flyby, this is the one that the Moon raises most. It is computed with
    the Earth (with J2), the Moon and the Sun of DE440, without burns. The tracking of JAXA's archive (DARTS) was
    tried: its Doppler and range of 14 March 1990 contradict each other, so nothing here is fitted to it."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import least_squares
    MU, MUM, MUS, RE, J2 = C.GM["EARTH"], C.GM["MOON"], C.GM["SUN"], 6378.1363, 1.08262668e-3
    tf, rp = spice.utc2et("1990-03-18T20:04:09"), 16472.4
    tab = np.arange(tf - 20 * C.DAY, tf + 40 * C.DAY, 1800.0)
    from scipy.interpolate import CubicHermiteSpline
    eph = [CubicHermiteSpline(tab, S[:, :3], S[:, 3:]) for S in (spice.state(b, tab, "EARTH", "J2000") for b in ("MOON", "SUN"))]

    def rhs(t, y):
        r, q = y[:3], np.linalg.norm(y[:3])
        z = 5 * y[2] ** 2 / q ** 2
        a = -MU * r / q ** 3 + 1.5 * J2 * MU * RE ** 2 / q ** 5 * r * np.array([z - 1, z - 1, z - 3])
        for e, mu in zip(eph, (MUM, MUS)):
            b = e(t)
            a = a + mu * ((b - r) / np.linalg.norm(b - r) ** 3 - b / np.linalg.norm(b) ** 3)
        return np.r_[y[3:], a]

    def start(p):
        vinf, i, O, w = p
        cO, sO, ci, si, cw, sw = np.cos(O), np.sin(O), np.cos(i), np.sin(i), np.cos(w), np.sin(w)
        P = np.array([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si])
        Q = np.array([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si])
        return np.r_[eph[0](tf), eph[0](tf, 1)] + np.r_[rp * P, np.sqrt(vinf ** 2 + 2 * MUM / rp) * Q]

    def go(y, t1, **k):
        return solve_ivp(rhs, (tf, t1), y, method="DOP853", rtol=1e-11, atol=1e-9, **k)

    def orbit(X):
        """Perigee radius [km], apogee radius [km], inclination [deg], days since the perigee, of the ellipse at X."""
        r, v = X[:3], X[3:]
        h, E = np.cross(r, v), v @ v / 2 - MU / np.linalg.norm(r)
        a = -MU / 2 / E
        e = np.sqrt(1 - h @ h / MU / a)
        u = np.arccos(np.clip((1 - np.linalg.norm(r) / a) / e, -1, 1))
        return a * (1 - e), a * (1 + e), np.degrees(np.arccos(h[2] / np.linalg.norm(h))), (u - e * np.sin(u)) * np.sqrt(a ** 3 / MU) / C.DAY

    def perigee(q):
        """At 3.4 days before the flyby: height [km], radial speed [km/s] and inclination [deg]."""
        X = go(start(q), tf - 3.4 * C.DAY).y[:, -1]
        h = np.cross(X[:3], X[3:])
        return np.linalg.norm(X[:3]) - RE, X[:3] @ X[3:] / np.linalg.norm(X[:3]), np.degrees(np.arccos(h[2] / np.linalg.norm(h)))

    w = 2.375851826                                      # the angle that gives the largest apogee; the other three follow from the conditions
    p = least_squares(lambda x: (np.array(perigee(np.r_[x, w])) - [262.0, 0.0, 31.0]) / [100, 1, 1], [0.92698, 0.54402, 6.12225],
                      x_scale=[1e-3, 1e-2, 1e-3], xtol=1e-14, ftol=1e-14).x
    y0 = start(np.r_[p, w])
    before, after = orbit(go(y0, tf - 2 * C.DAY).y[:, -1]), orbit(go(y0, tf + 2 * C.DAY).y[:, -1])
    t0, t1 = tf - 6.7 * C.DAY, tf + 21.8 * C.DAY         # from the apogee before
    A, B = go(y0, t0, dense_output=True).sol, go(y0, t1, dense_output=True).sol
    ob = np.radians(23.4392911)
    M = np.array([[1, 0, 0], [0, np.cos(ob), np.sin(ob)], [0, -np.sin(ob), np.cos(ob)]])

    def fetch(a, b, n):
        et = np.linspace(a, b, n + 1)
        X = np.array([(A if t < tf else B)(t) for t in et])
        return et, np.c_[X[:, :3] @ M.T, X[:, 3:] @ M.T]
    et, r, v, err, ext = path(fetch, t0, t1, 20000)
    bt, br, bv, _, _ = path(planet("moon", "earth"), t0, t1, 4000, 1e-5, ext)
    print(f"  Hiten computed: orbit before the flyby {before[0]:,.0f} x {before[1]:,.0f} km, {before[2]:.1f} deg; after it {after[0]:,.0f} x "
          f"{after[1]:,.0f} km, {after[2]:.1f} deg; cubic within {err:.2f} km")
    ev = [dict(et=float(tf), body="Moon", alt_km=rp - 1737.4, v_rel_km_s=float(np.linalg.norm((y0 - np.r_[eph[0](tf), eph[0](tf, 1)])[3:])),
               note="closest approach", utc="1990-03-18 20:04")]
    meta = dict(phase_id="earth", title="First flyby of the Moon, March 1990 (computed by Halo)", central_body="earth", frame_label="Earth-centred, ecliptic J2000",
                is_impact_view=False, events=ev, body_names=["moon"], extra_names=[], check_km=round(err, 3), check_dates=2000,
                source="computed by Halo with DE440 from the published perigee, inclination and flyby; not measured",
                summary=f"Computed, not measured: no ephemeris of Hiten is published. The path has the published perigee (262 km) and inclination (31°) "
                        f"and passes the Moon at the published time and distance. The flyby raises the apogee from {before[1] / 1e3:,.0f} to {after[1] / 1e3:,.0f} thousand km.")
    return meta, dict(ets=et, r=r, v=v, b=[(bt, br, bv)], e=[])


def burns(fetch, t0, t1):
    """Dates, positions and sizes of the burns in a path about a very weak body: changes of the velocity by more than 5 cm/s within an hour or less."""
    et, X = fetch(t0, t1, int((t1 - t0) / 60.0))
    i = np.flatnonzero(np.linalg.norm(np.diff(X[:, 3:], axis=0), axis=1) > 1e-5)
    out = []
    for g in np.split(i, np.flatnonzero(np.diff(i) > 60) + 1):
        dv = float(np.linalg.norm(X[g[-1] + 1, 3:] - X[g[0], 3:]))
        if dv > 5e-5:
            out.append(dict(et=float(et[g[len(g) // 2]]), r=[round(float(q), 4) for q in X[g[len(g) // 2], :3]], dv_m_s=round(dv * 1e3, 4)))
    return out


def seconds(x):
    """TDB seconds past J2000 of a date, which is TDB as in the requests to Horizons."""
    return float(x) if isinstance(x, float) else (datetime.fromisoformat(x) - datetime(2000, 1, 1, 12)).total_seconds()


def build(key, events=False):
    target, title, visits, specs = MISSIONS[key]
    path_ = OUT / f"{key}_mission_kernel.npz"
    old = {}
    if path_.exists() and not events:
        with np.load(path_) as d:
            for i in range(int(d["n_phases"][0])):
                m = json.loads(str(d[f"p{i}_meta"].item()))
                old[m["title"]] = m
    local = key in KERNELS
    source = "computed by Halo from published figures" if key == "hiten" else KERNELS[key][2] if local else ("NAIF, reconstructed encounters (R. A. Jacobson)" if str(target) in VOYAGER else
                                            f"JPL Horizons, target {target}")
    arr = dict(format_version=np.array([3], np.int32), mission_key=np.array(key), title=np.array(title), source=np.array(source),
               n_phases=np.array([len(specs)], np.int32), visits=np.array(json.dumps(visits)))
    for i, spec in enumerate(specs):
        if len(spec) == 1:
            meta, d = {"dart_impact": dart_impact, "hiten": hiten}[spec[0]]()
            spice.load_default()
            arr[f"p{i}_meta"] = np.array(json.dumps(meta))
            arr[f"p{i}_ets"] = d["ets"]
            for q, w in (("r", d["r"]), ("v", d["v"])):
                arr[f"p{i}_{q}"] = w.astype(np.float32)
            store_bodies(arr, i, d["b"], d["e"])
            continue
        kind, name, a, b, step, drawn, searched = spec
        rot = kind.startswith("rot:")
        centre = "sun" if kind == "sun" else kind[1:] if kind[0] == "@" else kind.split(":")[2]
        plane = "J2000" if key in ("juice", "hera") and kind != "sun" else "ECLIPJ2000"
        num, unit = step.split()
        h = float(num) * {"d": 86400.0, "h": 3600.0, "m": 60.0}[unit[0]]
        t0, t1 = seconds(a), seconds(b)
        n = max(int(round((t1 - t0) / h)), 40)
        if local:
            furnish(key)
            ids = dict(NAIF_ID, didymos="-658030", dimorphos="-658031", juventas="-9101")

            def src(body):
                return kernel(CRAFT.get(name, target) if body is None else ids[body], ids[centre], plane)
        else:
            def src(body):
                if body in DE440 and centre in ("sun", "earth", "moon"):
                    return planet(body, centre)
                return horizons(target if body is None else BODY[body][0], centre)
        wrap = (lambda f: rotating(*kind.split(":")[1].split("-"), f)) if rot else (lambda f: f)
        et, r, v, err, ext = path(wrap(src(None)), t0, t1, max(n, 20000))
        B = [path(wrap(src(q)), t0, t1, max(n // 4, 2000), 1e-5, ext) for q in drawn]
        extra = {}
        if key == "apophis2029":
            th = np.linspace(0, 2 * np.pi, 361)
            ob = np.radians(23.4393)                     # the equator in ecliptic axes
            extra["Geostationary ring (42,164 km)"] = 42164.0 * np.c_[np.cos(th), np.sin(th) * np.cos(ob), -np.sin(th) * np.sin(ob)]
        marks = burns(src(None), t0, t1) if key == "hera" and centre == "didymos" else []
        frame = ("Sun-centred, ecliptic J2000" if kind == "sun" else f"{centre.title()}-centred, {'J2000' if plane == 'J2000' else 'ecliptic J2000'}" if not rot else
                 f"{kind.split(':')[1].title().replace('-', '–')} rotating frame, centred on the {centre.title()}")
        was = old.get(name, {})
        if local and not was:
            spice.load_default()
        ev = was["events"] if "events" in was else find_events(target, a, b, step, kind, searched)
        phase_id = "moon_tour" if kind in ("@jupiter", "@saturn") and t1 - t0 > 30 * C.DAY else kind.split(":")[0].strip("@")
        meta = dict(phase_id=phase_id, title=name, central_body=centre, frame_label=frame, is_impact_view=False, events=ev,
                    summary=SUMMARY.get((key, i)) or was.get("summary") or f"{str(a)[:10]} to {str(b)[:10]}. {frame}.",
                    body_names=list(drawn), extra_names=list(extra), burn_markers=marks, check_km=round(err, 3), check_dates=2000)
        arr[f"p{i}_meta"] = np.array(json.dumps(meta))
        arr[f"p{i}_ets"], arr[f"p{i}_r"], arr[f"p{i}_v"] = et, r, v
        store_bodies(arr, i, [b_[:3] for b_ in B], list(extra.values()))
        print(f"  {key} / {name}: {len(et)} states kept; cubic within {err:,.3g} km of the source ({err / ext * 1e5:.1f}e-5 of the picture); bodies "
              + (", ".join(f"{q} {len(b_[0])}" for q, b_ in zip(drawn, B)) or "none"), flush=True)
    np.savez_compressed(path_, **arr)
    print(f"{path_.name}: {path_.stat().st_size / 1024:.0f} KB", flush=True)


def store_bodies(arr, i, bodies, extras):
    for j, (t, r, v) in enumerate(bodies):
        arr[f"p{i}_bt{j}"], arr[f"p{i}_b{j}"], arr[f"p{i}_bv{j}"] = np.asarray(t), np.float32(r), np.float32(v)
    for j, e in enumerate(extras):
        arr[f"p{i}_e{j}"] = np.float32(e)


SUMMARY = {
    ("hayabusa2", 0): "2014-12-04 to 2020-12-05. The ephemeris of JPL is in four pieces that do not meet exactly: in Dece"
                      "mber 2016 they are 840,000 km apart, a small step in the line.",
    ("oterma", 0): "1910 to 1990. In 1937 Jupiter pulls the comet from an orbit outside its own to one inside, in 1963 out again.",
    ("oterma", 1): "The frame turns with Jupiter, so Jupiter only moves in and out a little. The comet passes from the outside to the inside and back "
                   "through the gaps on both sides of Jupiter, near L1 and L2.",
    ("hera", 1): "Didymos attracts so weakly that an orbit 20 km away would take weeks. Hera flies slow open arcs instead, and turns back with a small burn "
                 "every three or four days: 25 planned burns of 19 to 31 cm/s, the white dots. The corners of the path are these burns.",
    ("hera", 2): "The two cubesats that Hera releases fly in the same way, each with its own small burns (white dots: those of Milani). Planned paths; "
                 "they end on 23 March 2027, where ESA's plan for the next part starts from another place.",
    ("smart_1", 0): "2003-09-28 to 2004-11-15. The engine pushed for months with the weight of a postcard: each revolution is a little larger than the one before. "
                    "Earth-centred, ecliptic J2000.",
}


def find_events(target, a, b, step, kind, searched):
    ev = []
    if not searched:
        return ev
    a, b = (x if isinstance(x, str) else f"JD{JD0 + x / C.DAY:.6f}" for x in (a, b))
    for n in searched:
        if n in PARENT and kind == "sun":            # a moon passed during a planet flyby: finer steps, three days
            found = [c for e in ev if e["body"].lower() == PARENT[n] and "alt_km" in e for c in close_approaches(
                target, n, *(f"JD{JD0 + e['et'] / C.DAY + d:.5f}" for d in (-1.5, 1.5)), "10 m")]
        else:
            found = close_approaches(target, n, a, b, step)
        for c in found:
            c.update(utc=spice.et2utc(c["et"], "ISOC", 0)[:16].replace("T", " "), body=n.title() if n != "67p" else "67P",
                     note="arrival (within 20,000 km)" if c.pop("rendezvous", False) else "closest approach")
            if n in SMALL and "alt_km" in c:
                c.pop("alt_km")
                c["note"] = "flyby"
            ev.append(c)
    return sorted(ev, key=lambda c: c["et"])


if __name__ == "__main__":
    spice.load_default()
    bad = []
    for k in [a for a in sys.argv[1:] if a != "--events"] or MISSIONS:
        try:
            build(k, "--events" in sys.argv)
        except Exception as e:  # noqa: BLE001  (one mission failing must not stop the others)
            bad.append(k)
            print(f"{k} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
        spice.load_default()
    print("failed:", bad or "none")
