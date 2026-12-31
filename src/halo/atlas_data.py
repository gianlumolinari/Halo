"""Bodies of the Solar System atlas: physical data, orbit about the parent, and text.

Orbital elements of minor bodies are osculating elements from JPL's Small-Body
Database; design pages never use them, they look the body up by its JPL number
(`JPL_ID`) and use JPL Horizons data.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import constants as C

@dataclass(frozen=True)
class AtlasBody:
    key: str
    name: str
    category: str          # "Sun & Planets" | "Dwarf Planets" | "Planetary Moons" | "Asteroids & Comets"
    kind: str              # e.g. "Terrestrial planet", "Galilean icy moon", "NEO (Apollo)"
    parent: str            # "Milky Way" | "Sun" | "Earth" | "Mars" | "Jupiter" | "Saturn" | "Uranus" | "Neptune" | "Pluto" | "Didymos"
    render_kind: str       # "planet" | "minor"
    radius_km: float       # mean radius [km]; equatorial for the giant planets
    gm_km3s2: float        # gravitational parameter μ [km^3/s^2]
    density_gcm3: float    # bulk density [g/cm^3]
    rot_hr: float          # sidereal rotation period [hours] (negative = retrograde)
    obliquity_deg: float   # axial tilt [deg]
    albedo: float          # geometric/Bond albedo
    temp_k: str            # mean / range surface or cloud-top temperature
    # Classical orbital elements around parent (J2000 ecliptic or parent Laplace plane)
    a_km: float            # semi-major axis [km] (0 for Sun)
    e: float               # eccentricity
    inc_deg: float         # inclination [deg]
    raan_deg: float        # longitude of ascending node Ω [deg]
    argp_deg: float        # argument of periapsis ω [deg]
    period_days: float     # orbital period [days]
    # Scientific dossier
    comp_title: str        # e.g. "Atmosphere (by volume)" or "Bulk Composition (est.)"
    composition: tuple[tuple[str, float, tuple[int, int, int]], ...]
    structure: str
    missions: str
    fun_facts: tuple[str, ...]
    provenance: str = "NASA / JPL / ESA"


_AU = C.AU

# Sibling reference rings shown in dashed grey on the Orbit tab for instant scale context
_PARENT_GM = {
    "Sun": C.GM["SUN"],
    "Earth": C.GM["EARTH"],
    "Mars": C.GM["MARS"],
    "Jupiter": C.GM["JUPITER"],
    "Saturn": C.GM["SATURN"],
    "Uranus": C.GM["URANUS"],
    "Neptune": C.GM["NEPTUNE"],
    "Pluto": C.GM["PLUTO"],
    "Didymos": 3.52e-8,
}

_PARENT_RADIUS = {
    "Sun": C.RADIUS["SUN"],
    "Earth": C.RADIUS["EARTH"],
    "Mars": C.RADIUS["MARS"],
    "Jupiter": C.RADIUS["JUPITER"],
    "Saturn": C.RADIUS["SATURN"],
    "Uranus": C.RADIUS["URANUS"],
    "Neptune": C.RADIUS["NEPTUNE"],
    "Pluto": C.RADIUS["PLUTO"],
    "Didymos": 0.39,
}

_PARENT_COLOR = {
    "Sun": (255, 215, 95),
    "Earth": (85, 165, 255),
    "Mars": (225, 125, 80),
    "Jupiter": (225, 190, 145),
    "Saturn": (232, 208, 155),
    "Uranus": (150, 220, 232),
    "Neptune": (95, 145, 245),
    "Pluto": (205, 178, 150),
    "Didymos": (165, 158, 145),
}


def _build_catalog() -> list[AtlasBody]:
    """Assemble the complete 53-body Solar System Atlas."""
    # Optional live enrichment from bundled JPL SBDB neo_catalog.json
    neo_json: dict[str, dict] = {}
    p_neo = Path(__file__).resolve().parent / "data" / "neo_catalog.json"
    if p_neo.is_file():
        try:
            raw = json.loads(p_neo.read_text(encoding="utf-8"))
            for t in raw.get("targets", []):
                neo_json[t.get("name", "").lower()] = t
        except Exception:
            pass

    def _neo_el(name: str, default_a_au: float, default_e: float, default_i: float,
                default_om: float, default_w: float, default_per: float):
        rec = neo_json.get(name.lower())
        if rec and "elements" in rec:
            el = rec["elements"]
            return (
                float(el.get("a", default_a_au)) * _AU,
                float(el.get("e", default_e)),
                float(el.get("i", default_i)),
                float(el.get("om", default_om)),
                float(el.get("w", default_w)),
                float(el.get("per", default_per)),
            )
        return (default_a_au * _AU, default_e, default_i, default_om, default_w, default_per)

    bodies: list[AtlasBody] = [
        # ---------------- SUN & PLANETS (9) ----------------
        AtlasBody(
            "sun", "Sun", "Sun & Planets", "G2V main-sequence star", "Milky Way", "planet",
            C.RADIUS["SUN"], C.GM["SUN"], 1.408, 609.12, 7.25, 0.0, "5,778 K (photosphere) / 1.5×10⁷ K (core)",
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            "Photospheric Mass Fraction",
            (("Hydrogen (H)", 73.5, (255, 198, 92)), ("Helium (He)", 24.8, (240, 140, 72)),
             ("Oxygen / Carbon / Fe", 1.7, (120, 185, 255))),
            "Radiative zone out to 0.7 R☉ surrounded by a boiling convective plasma envelope, photosphere, chromosphere, and million-kelvin corona driving the solar wind.",
            "SOHO, SDO, Parker Solar Probe (closest pass 6.1 million km), ESA Solar Orbiter.",
            (
                "Contains 99.86% of the entire mass of the Solar System — every planet, moon, and asteroid combined is just 0.14%.",
                "Rotates differentially: the equator spins once every ~25 days while the poles take ~34 days.",
                "Fuses ~600 million tonnes of hydrogen into helium every second, converting ~4.3 million tonnes directly into radiant energy (E = mc²).",
                "Light born in the solar core takes ~100,000 years to random-walk to the surface, then only 8 min 20 s to reach Earth.",
            ),
            "NASA SDO / Solar System Scope 2K equirectangular map",
        ),
        AtlasBody(
            "mercury", "Mercury", "Sun & Planets", "Terrestrial planet", "Sun", "planet",
            C.RADIUS["MERCURY"], C.GM["MERCURY"], 5.427, 1407.6, 0.03, 0.142, "100 – 700 K (extreme day/night)",
            57909227.0, 0.20563, 7.005, 48.331, 29.124, 87.969,
            "Bulk Interior Composition (by mass)",
            (("Iron-Nickel Core", 70.0, (190, 140, 115)), ("Silicate Mantle & Crust", 30.0, (155, 160, 170))),
            "Oversized metallic core spanning ~85% of the planet's radius (partially molten outer core generating a weak 1% Earth dipole magnetosphere) beneath a thin, heavily cratered silicate crust.",
            "Mariner 10 (1974–75), NASA MESSENGER (2011–15 orbiter), ESA/JAXA BepiColombo (arriving late 2026).",
            (
                "Locked in a 3:2 spin–orbit resonance: Mercury spins three times for every two orbits around the Sun, so one solar day lasts 176 Earth days (two Mercurian years).",
                "Despite being closest to the Sun, permanently shadowed craters at its poles harbor water ice shielded by its 0.03° axial tilt.",
                "Reaching Mercury orbit requires more Δv than reaching Pluto because you must brake deeply into the Sun's gravity well — BepiColombo uses 9 planetary flybys.",
            ),
            "NASA MESSENGER MDIS global mosaic",
        ),
        AtlasBody(
            "venus", "Venus", "Sun & Planets", "Terrestrial planet", "Sun", "planet",
            C.RADIUS["VENUS"], C.GM["VENUS"], 5.243, -5832.5, 177.36, 0.689, "737 K (464 °C, hottest planet)",
            108209475.0, 0.00677, 3.395, 76.680, 54.884, 224.701,
            "Atmosphere (92 bar surface pressure)",
            (("Carbon Dioxide (CO₂)", 96.5, (238, 178, 95)), ("Nitrogen (N₂)", 3.5, (118, 172, 238)),
             ("SO₂ / Sulfuric Cloud Trace", 0.02, (230, 225, 120))),
            "Earth-sized iron core and rocky mantle with extensive volcanic basalt plains, Maxwell Montes (11 km high), and runaway greenhouse CO₂ atmosphere topped by H₂SO₄ clouds at 50–70 km.",
            "Venera 7–14 (first surface photos), Magellan (radar mapping), Venus Express, Akatsuki, upcoming VERITAS, DAVINCI & ESA EnVision.",
            (
                "Rotates backwards (retrograde) so slowly that a sidereal day (243 Earth days) is longer than a Venusian year (224.7 days).",
                "Has the most circular orbit of any major planet in the Solar System (eccentricity e = 0.0068).",
                "At 53 km altitude inside the cloud deck, temperature (~300 K) and pressure (~1 bar) are the most Earth-like environment anywhere off Earth.",
            ),
            "NASA Magellan / Pioneer Venus cloud mosaic",
        ),
        AtlasBody(
            "earth", "Earth", "Sun & Planets", "Terrestrial ocean world", "Sun", "planet",
            C.RADIUS["EARTH"], C.GM["EARTH"], 5.514, 23.9345, 23.44, 0.367, "288 K (15 °C global mean)",
            149598023.0, 0.01671, 0.000, -11.261, 114.208, 365.256,
            "Dry Atmosphere (by volume)",
            (("Nitrogen (N₂)", 78.08, (92, 162, 245)), ("Oxygen (O₂)", 20.95, (80, 218, 152)),
             ("Argon (Ar)", 0.93, (175, 140, 235)), ("CO₂ & Trace Gases", 0.04, (245, 185, 90))),
            "Solid Fe-Ni inner core, convecting liquid outer core driving a protective geodynamo magnetosphere, active plate-tectonic silicate mantle, and 71% liquid-water ocean cover.",
            "Hub of all human spaceflight, ISS, GPS/Galileo, Landsat, Sentinel/Copernicus, SWOT, NISAR.",
            (
                "Highest bulk density of any planet in the Solar System (5.514 g/cm³).",
                "Earth's oblateness (J₂ = 1.0826×10⁻³) precesses inclined LEO orbital planes — the exact physics that enables Sun-Synchronous Orbits (~98° inclination).",
                "Its large Moon stabilizes Earth's 23.4° axial tilt, keeping long-term climate oscillations mild.",
            ),
            "NASA Blue Marble Next Generation + Day/Night City Lights + Live Clouds",
        ),
        AtlasBody(
            "mars", "Mars", "Sun & Planets", "Terrestrial planet", "Sun", "planet",
            C.RADIUS["MARS"], C.GM["MARS"], 3.933, 24.6229, 25.19, 0.170, "210 K (−63 °C mean; 130–308 K)",
            227943824.0, 0.09340, 1.850, 49.558, 286.502, 686.980,
            "Thin Atmosphere (0.006 bar)",
            (("Carbon Dioxide (CO₂)", 95.3, (232, 128, 86)), ("Nitrogen (N₂)", 2.6, (108, 168, 238)),
             ("Argon (Ar)", 1.9, (175, 145, 235)), ("O₂ / CO / H₂O", 0.2, (110, 220, 165))),
            "Liquid iron-nickel-sulfur core (~1,830 km radius, measured by InSight seismology), silicate mantle, iron-oxide regolith, CO₂/water-ice polar caps, and ancient dried river deltas.",
            "Viking 1 & 2, MRO, Mars Express, Curiosity, InSight, Perseverance & Ingenuity helicopter, Tianwen-1, Hope, upcoming Mars Sample Return / ESCAPADE.",
            (
                "Home to Olympus Mons (21.9 km tall — nearly 2.5× Mount Everest) and Valles Marineris (4,000 km canyon spanning the width of the USA).",
                "A Martian solar day ('sol') is 24 h 39 m 35 s — close to an Earth day, making human surface ops circadian-friendly.",
                "Because Mars's orbit has notable eccentricity (e = 0.0934), Earth→Mars launch opportunities every 26 months vary dramatically in Δv and C3.",
            ),
            "NASA Viking / MRO Mars Color Imager global map",
        ),
        AtlasBody(
            "jupiter", "Jupiter", "Sun & Planets", "Gas giant", "Sun", "planet",
            C.RADIUS["JUPITER"], C.GM["JUPITER"], 1.326, 9.925, 3.13, 0.538, "165 K (1-bar cloud tops)",
            778340821.0, 0.04890, 1.303, 100.464, 273.867, 4332.59,
            "Upper Atmosphere (by volume)",
            (("Hydrogen (H₂)", 89.8, (232, 186, 134)), ("Helium (He)", 10.2, (130, 186, 242)),
             ("CH₄ / NH₃ / H₂O Trace", 0.3, (215, 135, 115))),
            "Deep molecular hydrogen envelope transitioning into electrically conducting liquid metallic hydrogen around a fuzzy, diluted heavy-element core (discovered by Juno gravity science).",
            "Pioneer 10/11, Voyager 1/2, Galileo, Cassini/New Horizons flybys, NASA Juno (in orbit), ESA JUICE & NASA Europa Clipper (en route).",
            (
                "Spins faster than any other planet (9 h 55 m), flattening its poles by 6.5% so its equatorial diameter is 9,275 km wider than its polar diameter.",
                "More than 2.5× as massive as all other planets combined — Jupiter is the primary gravitational slingshot 'interchange' of the outer Solar System.",
                "Its magnetosphere is the largest coherent structure in the Solar System besides the heliosphere, trapping lethal radiation belts requiring ≥9 R_J safe flybys.",
            ),
            "NASA Juno / Cassini cylindrical global mosaic",
        ),
        AtlasBody(
            "saturn", "Saturn", "Sun & Planets", "Ringed gas giant", "Sun", "planet",
            C.RADIUS["SATURN"], C.GM["SATURN"], 0.687, 10.656, 26.73, 0.499, "134 K (1-bar cloud tops)",
            1426666422.0, 0.05650, 2.485, 113.665, 339.392, 10759.22,
            "Upper Atmosphere (by volume)",
            (("Hydrogen (H₂)", 96.3, (236, 212, 152)), ("Helium (He)", 3.25, (132, 188, 242)),
             ("Methane / Ammonia / Trace", 0.45, (190, 165, 225))),
            "Lowest-density planet (0.687 g/cm³ — less dense than liquid water), with a liquid metallic hydrogen dynamo, persistent hexagonal north-polar jet stream, and icy ring system spanning 282,000 km yet only ~10–30 m thick.",
            "Pioneer 11, Voyager 1/2, NASA/ESA/ASI Cassini–Huygens (13-year orbital tour, 2004–2017), NASA Dragonfly (to Titan, 2028).",
            (
                "Saturn's main rings are >99% pure crystalline water ice and may be surprisingly young (100–400 million years old).",
                "Its extreme oblateness (flattening 9.8%) makes Saturn visibly oval even in small telescopes.",
                "Cassini used repeated Titan gravity assists ('Titan moon tours') to crank orbital inclination up to 62° for almost zero propellant — the exact technique modeled in Halo's Moon Tours page.",
            ),
            "NASA/JPL Cassini global mosaic + backlit RGBA ring texture",
        ),
        AtlasBody(
            "uranus", "Uranus", "Sun & Planets", "Ice giant", "Sun", "planet",
            C.RADIUS["URANUS"], C.GM["URANUS"], 1.270, -17.24, 97.77, 0.488, "76 K (coldest planetary tropopause: 49 K)",
            2870658186.0, 0.04717, 0.773, 74.006, 96.999, 30688.5,
            "Upper Atmosphere (by volume)",
            (("Hydrogen (H₂)", 82.5, (148, 220, 232)), ("Helium (He)", 15.2, (118, 178, 236)),
             ("Methane (CH₄ — cyan tint)", 2.3, (78, 204, 192))),
            "Dense supercritical 'icy' mantle of water, ammonia, and methane ices surrounding a small silicate-iron core, topped by a H₂/He/CH₄ atmosphere and 13 dark narrow rings.",
            "Voyager 2 (1986 flyby — only spacecraft visit so far); Uranus Orbiter & Probe is NASA's #1 Planetary Decadal flagship priority.",
            (
                "Rolls nearly sideways on its orbit with a 97.8° axial tilt — each pole experiences 42 continuous years of sunlight followed by 42 years of darkness.",
                "Its magnetic dipole is tilted 59° from the spin axis and offset by a third of the planet's radius.",
                "All 28 known moons are named after characters from William Shakespeare and Alexander Pope.",
            ),
            "NASA Voyager 2 / Hubble global map",
        ),
        AtlasBody(
            "neptune", "Neptune", "Sun & Planets", "Ice giant", "Sun", "planet",
            C.RADIUS["NEPTUNE"], C.GM["NEPTUNE"], 1.638, 16.11, 28.32, 0.442, "72 K (1-bar cloud tops)",
            4498396441.0, 0.00859, 1.770, 131.784, 276.336, 60195.0,
            "Upper Atmosphere (by volume)",
            (("Hydrogen (H₂)", 80.0, (92, 146, 245)), ("Helium (He)", 19.0, (132, 185, 242)),
             ("Methane (CH₄)", 1.5, (72, 210, 205))),
            "High-pressure mantle of water, ammonia, and methane ('diamond rain' predicted in deep interior) radiating 2.6× more internal heat than it receives from the Sun.",
            "Voyager 2 (1989 flyby — discovered Triton's nitrogen geysers and six new moons).",
            (
                "First planet discovered by pure astrodynamics math (Le Verrier & Adams, 1846) before being spotted in a telescope.",
                "Sustains the fastest supersonic winds in the Solar System: up to 2,100 km/h (580 m/s).",
                "Completed its very first full 165-year orbit since discovery in July 2011.",
            ),
            "NASA Voyager 2 global map",
        ),

        # ---------------- DWARF PLANETS (2) ----------------
        AtlasBody(
            "ceres", "1 Ceres", "Dwarf Planets", "Main-belt dwarf planet", "Sun", "planet",
            469.7, 62.6284, 2.162, 9.074, 4.0, 0.090, "168 K (mean; up to 235 K)",
            2.7675 * _AU, 0.0758, 10.593, 80.305, 73.597, 1681.63,
            "Bulk Composition (Dawn gravity)",
            (("Hydrated Silicates / Rock", 70.0, (158, 152, 146)), ("Water Ice & Brine Mantle", 25.0, (112, 188, 242)),
             ("Carbonates / Salts / Organics", 5.0, (220, 224, 232))),
            "Partially differentiated rocky core overlain by an ice-rich brine mantle; bright sodium carbonate faculae in Occator Crater (Cerealia Facula) are geologically recent cryovolcanic salt deposits.",
            "NASA Dawn (2015–2018 — first spacecraft to orbit two extraterrestrial bodies: Vesta & Ceres using ion propulsion).",
            (
                "Accounts for roughly one-third of the total mass of the entire main asteroid belt.",
                "NASA's Dawn reached Ceres using xenon Hall/ion thrusters — a textbook benchmark for Halo's Low-Thrust Sims–Flanagan solver.",
                "Bright white spots in Occator Crater are salty crust left behind by subterranean brine erupting onto the surface.",
            ),
            "NASA Dawn Framing Camera global mosaic",
        ),
        AtlasBody(
            "pluto", "134340 Pluto", "Dwarf Planets", "Kuiper Belt dwarf planet", "Sun", "planet",
            C.RADIUS["PLUTO"], C.GM["PLUTO"], 1.854, -153.29, 122.53, 0.52, "44 K (−229 °C)",
            39.482 * _AU, 0.2488, 17.16, 110.299, 113.834, 90560.0,
            "Bulk Interior & Surface Ices",
            (("Silicate Rock Core", 68.0, (162, 142, 128)), ("Water-Ice Mantle", 29.0, (124, 186, 238)),
             ("N₂ / CH₄ / CO Glaciers", 3.0, (238, 212, 185))),
            "Large rocky core, water-ice shell (possibly harboring a deep ammonia-water ocean), and actively convecting nitrogen-ice glacier plain (Sputnik Planitia — the left lobe of Pluto's heart).",
            "NASA New Horizons (July 2015 close flyby at 12,500 km after a 9.5-year Jupiter-assisted cruise).",
            (
                "Locked in a 3:2 mean-motion resonance with Neptune, preventing the two from ever colliding despite Pluto crossing inside Neptune's orbital radius.",
                "Pluto and Charon form a true binary system whose shared barycenter lies in empty space outside Pluto's surface.",
                "Its thin blue-hazed nitrogen atmosphere expands when near perihelion and partially freezes onto the surface near aphelion.",
            ),
            "NASA New Horizons LORRI/MVIC global mosaic",
        ),

        # ---------------- PLANETARY MOONS (21) ----------------
        AtlasBody(
            "moon", "Moon (Luna)", "Planetary Moons", "Terrestrial natural satellite", "Earth", "planet",
            C.RADIUS["MOON"], C.GM["MOON"], 3.344, 655.72, 6.68, 0.136, "100 – 390 K (day/night)",
            384400.0, 0.0549, 5.145, 125.08, 318.15, 27.3217,
            "Crustal & Bulk Composition",
            (("Silicate Mantle & Crust", 96.5, (186, 190, 198)), ("Iron-Rich Small Core", 3.0, (185, 130, 108)),
             ("Polar Water Ice / Volatiles", 0.5, (108, 192, 248))),
            "Anorthositic highland crust, dark flood-basalt maria, deep olivine-pyroxene mantle, and small ~350 km metallic core; mass concentrations ('mascons') strongly perturb low lunar orbits.",
            "Luna, Apollo 11–17, LRO, GRAIL, Chang'e 3/4/5/6, Chandrayaan-3, SLIM, CAPSTONE (9:2 L2 NRHO), Artemis.",
            (
                "Tidally locked so the same face always turns toward Earth, while orbital eccentricity produces ±8° libration exposing 59% of the surface over time.",
                "The Earth–Moon mass ratio (μ = 0.01215) makes three-body CR3BP orbits (NRHO, DRO, L1/L2 Halos) extraordinarily practical for cislunar logistics.",
                "Receding from Earth by 3.8 cm every year due to tidal angular momentum transfer (measured to millimeter precision by Apollo laser retroreflectors).",
            ),
            "NASA LRO WAC global mosaic",
        ),
        AtlasBody(
            "phobos", "Phobos (Mars I)", "Planetary Moons", "Irregular Martian moon", "Mars", "minor",
            11.27, 7.087e-4, 1.876, 7.654, 0.0, 0.071, "233 K (−40 °C)",
            9376.0, 0.0151, 1.093, 47.0, 150.0, 0.3189,
            "Bulk Composition (porosity ~30%)",
            (("Carbonaceous / D-type Silicates", 70.0, (148, 134, 120)), ("Internal Porosity / Voids", 30.0, (78, 86, 102))),
            "Heavily grooved, porous rubble-pile body dominated by the 9 km Stickney crater (nearly half its diameter).",
            "Viking, Mars Express (repeated close flybys), upcoming JAXA MMX (Martian Moons eXploration sample return).",
            (
                "Orbits Mars faster than Mars rotates (7 h 39 m vs 24 h 37 m), so from the Martian surface Phobos rises in the WEST and sets in the EAST twice a day.",
                "Because it orbits below Mars's synchronous altitude, tidal drag pulls Phobos inward ~1.8 m/century — in ~50 million years it will shatter into a Martian ring or impact Mars.",
                "Surface gravity is just 0.0057 m/s² — a 70 kg astronaut weighs 40 grams, and a pitched baseball could nearly reach escape velocity (~11.4 m/s).",
            ),
            "ESA Mars Express / Viking 3D shape model",
        ),
        AtlasBody(
            "deimos", "Deimos (Mars II)", "Planetary Moons", "Irregular Martian moon", "Mars", "minor",
            6.2, 9.62e-5, 1.471, 30.30, 0.93, 0.068, "233 K (−40 °C)",
            23463.0, 0.00033, 0.93, 25.0, 260.0, 1.263,
            "Bulk Composition (porosity ~40%)",
            (("Dark Silicate Regolith", 60.0, (156, 144, 132)), ("Internal Porosity / Voids", 40.0, (78, 86, 102))),
            "Smooth, regolith-blanketed irregular moon whose craters are partially filled by fine ejecta retained in its microgravity.",
            "Viking, MRO, Emirates Mars Mission (Hope 100 km flyby in 2023), JAXA MMX (flybys).",
            (
                "Possesses one of the most nearly circular orbits in the Solar System (e = 0.00033).",
                "Unlike Phobos, Deimos sits above Mars-stationary altitude, so tidal forces slowly push it outward.",
                "Escape speed is just 5.6 m/s (20 km/h) — you could literally jump into a multi-minute suborbital hop.",
            ),
            "NASA Viking / MRO 3D shape model",
        ),
        AtlasBody(
            "io", "Io (Jupiter I)", "Planetary Moons", "Galilean volcanic moon", "Jupiter", "planet",
            C.RADIUS["IO"], C.GM["IO"], 3.528, 42.459, 0.05, 0.63, "110 K (lava vents > 1,600 K)",
            421800.0, 0.0041, 0.050, 43.98, 84.13, 1.7691,
            "Bulk Interior Composition",
            (("Silicate Mantle & Sulfur Crust", 80.0, (232, 206, 98)), ("Iron / FeS Core", 20.0, (186, 128, 102))),
            "Most volcanically active body in the Solar System (>400 active volcanoes), powered by forced eccentricity from the 1:2:4 Laplace orbital resonance with Europa and Ganymede.",
            "Voyager 1/2, Galileo, New Horizons (captured Tvashtar plume), NASA Juno (1,500 km flybys in 2023–24).",
            (
                "Tidal flexing raises solid-rock tides up to 100 meters tall every 42 hours, pumping ~100 terawatts of geothermal heat into its mantle.",
                "Volcanic plumes like Pele shoot sulfur dioxide 300–500 km into space, feeding a glowing plasma torus encircling Jupiter.",
                "Because Io's orbit sits deep in Jupiter's radiation belts, a spacecraft receives lethal radiation doses within hours.",
            ),
            "NASA Galileo / Voyager global mosaic",
        ),
        AtlasBody(
            "europa", "Europa (Jupiter II)", "Planetary Moons", "Galilean ocean world", "Jupiter", "planet",
            C.RADIUS["EUROPA"], C.GM["EUROPA"], 3.013, 85.228, 0.1, 0.67, "102 K (−171 °C)",
            671100.0, 0.0094, 0.470, 219.1, 88.97, 3.5512,
            "Bulk Interior Layers",
            (("Silicate Mantle & Iron Core", 88.0, (170, 152, 138)), ("Subsurface Salty Ocean + Ice Shell", 12.0, (108, 188, 245))),
            "Smooth, fractured water-ice crust (15–25 km thick) floating over a global ~100 km-deep liquid saltwater ocean in direct contact with a rocky seafloor.",
            "Voyager 1/2, Galileo (induced magnetic field proving ocean), NASA Europa Clipper (launched Oct 2024, arriving 2030), ESA JUICE.",
            (
                "Europa's subsurface ocean holds roughly TWICE the total volume of all of Earth's oceans combined.",
                "Its icy surface is only 40–90 million years old — almost crater-free due to ongoing tectonic ice recycling.",
                "Europa Clipper will perform 49 resonant flybys around Jupiter rather than orbiting Europa directly to survive the intense Jovian radiation belts.",
            ),
            "NASA Galileo SSI global mosaic",
        ),
        AtlasBody(
            "ganymede", "Ganymede (Jupiter III)", "Planetary Moons", "Largest moon in Solar System", "Jupiter", "planet",
            C.RADIUS["GANYMEDE"], C.GM["GANYMEDE"], 1.936, 171.71, 0.2, 0.43, "110 K (−163 °C)",
            1070400.0, 0.0013, 0.20, 63.55, 192.4, 7.1546,
            "Bulk Interior Composition",
            (("Silicate Rock & Iron Core", 52.0, (158, 146, 132)), ("Water Ice & Deep Brine Oceans", 48.0, (112, 182, 238))),
            "Fully differentiated interior with a liquid iron core generating an intrinsic magnetic field, silicate mantle, and multi-layered high-pressure ice / liquid ocean sandwich.",
            "Voyager 1/2, Galileo, Juno (close flyby 2021), ESA JUICE (will enter Ganymede orbit in 2034 — first orbiter of a moon other than Earth's).",
            (
                "Larger in diameter than the planet Mercury (5,268 km vs 4,879 km) — if it orbited the Sun it would be classified as a planet.",
                "The ONLY moon in the Solar System known to generate its own intrinsic dipole magnetic field (creating aurorae around its poles).",
                "Participates in the 4:2:1 Laplace resonance with Europa and Io.",
            ),
            "NASA Galileo / Voyager global mosaic",
        ),
        AtlasBody(
            "callisto", "Callisto (Jupiter IV)", "Planetary Moons", "Ancient cratered icy moon", "Jupiter", "planet",
            C.RADIUS["CALLISTO"], C.GM["CALLISTO"], 1.834, 400.54, 0.2, 0.22, "134 K (−139 °C)",
            1882700.0, 0.0074, 0.192, 298.8, 52.64, 16.689,
            "Bulk Composition",
            (("Rock & Silicates", 55.0, (132, 120, 108)), ("Water Ice & Possible Deep Ocean", 45.0, (115, 178, 228))),
            "Partially differentiated ice-rock mixture beneath the oldest, most heavily cratered surface in the Solar System (Valhalla multi-ring basin spans 3,800 km).",
            "Voyager 1/2, Galileo, ESA JUICE (21 gravity-assist flybys to tilt orbital inclination).",
            (
                "Orbits outside Jupiter's worst radiation belts, making Callisto the most favorable base for future human exploration of the Jovian system.",
                "Because it sits outside the Io–Europa–Ganymede resonance, Callisto experienced far less tidal heating and stayed largely undifferentiated.",
                "ESA's JUICE mission uses Callisto as a gravitational 'crank' to raise its inclination to 30° for high-latitude Jupiter observations.",
            ),
            "NASA Galileo / Voyager global mosaic",
        ),
        AtlasBody(
            "mimas", "Mimas (Saturn I)", "Planetary Moons", "Saturnian icy moon", "Saturn", "planet",
            198.2, 2.5026, 1.148, 22.62, 0.0, 0.96, "64 K (−209 °C)",
            185539.0, 0.0196, 1.574, 173.0, 332.0, 0.9424,
            "Bulk Composition",
            (("Water Ice", 92.0, (152, 210, 248)), ("Silicate Rock", 8.0, (150, 148, 146))),
            "Smallest astronomical body known to be rounded by self-gravity; Cassini libration data published in 2024 strongly point to a young, hidden subsurface liquid ocean 20–30 km down.",
            "Voyager 1/2, Cassini (discovered its 'Pac-Man' thermal anomaly).",
            (
                "Dominated by the 130 km Herschel Crater — a third of Mimas's diameter, giving it an uncanny 'Death Star' silhouette.",
                "Mimas's 2:1 orbital resonance gravitationally clears the 4,800 km Cassini Division gap in Saturn's rings.",
                "Despite looking completely dead and frozen, subtle orbital libration reveals an internal ocean formed less than 25 million years ago.",
            ),
            "NASA/JPL Cassini ISS global map",
        ),
        AtlasBody(
            "enceladus", "Enceladus (Saturn II)", "Planetary Moons", "Cryovolcanic ocean moon", "Saturn", "planet",
            C.RADIUS["ENCELADUS"], C.GM["ENCELADUS"], 1.609, 32.885, 0.0, 0.99, "75 K (−198 °C; plumes ~190 K)",
            238020.0, 0.0047, 0.019, 0.0, 0.0, 1.3702,
            "Plume & Interior Composition",
            (("Water Ice & Liquid Ocean", 55.0, (124, 210, 255)), ("Porous Hydrothermal Rock Core", 45.0, (154, 146, 138))),
            "Dazzlingly bright ice shell overlying a warm, global salty ocean heated by tidal friction in a porous silicate core, venting >200 kg/s of water vapor, H₂, organics, and silica nanograins through south-polar 'Tiger Stripe' fissures.",
            "Voyager 2, NASA/ESA Cassini (flew directly through the water plumes in 2008 & 2015), proposed ESA L4 Enceladus Orbilander.",
            (
                "Highest reflectivity (Bond albedo ~0.81, geometric ~1.38) of any body in the Solar System — fresh ice snow constantly resurfaces it.",
                "Enceladus's south-polar geysers directly feed Saturn's diffuse E-ring.",
                "Cassini detected molecular hydrogen (H₂) and complex organic macromolecules in the plumes — direct chemical signatures of seafloor hydrothermal vents.",
            ),
            "NASA/JPL Cassini ISS global map",
        ),
        AtlasBody(
            "tethys", "Tethys (Saturn III)", "Planetary Moons", "Saturnian icy moon", "Saturn", "planet",
            531.1, 41.207, 0.984, 45.307, 0.0, 1.23, "86 K (−187 °C)",
            294619.0, 0.0001, 1.12, 0.0, 0.0, 1.8878,
            "Bulk Composition",
            (("Pure Water Ice", 94.0, (158, 212, 248)), ("Silicate Rock", 6.0, (152, 148, 144))),
            "Nearly pure water-ice sphere (density 0.984 g/cm³) scarred by the 450 km Odysseus impact basin and Ithaca Chasma — a 2,000 km canyon wrapping three-quarters of the moon.",
            "Voyager 1/2, Cassini.",
            (
                "Shares its orbit with TWO Trojan moons: Telesto sits at Tethys's leading L4 Lagrange point and Calypso at its trailing L5 point.",
                "Odysseus crater is so huge (42% of Tethys's diameter) that the impact nearly shattered the entire moon.",
                "Has a density lower than liquid water — confirming it is almost pure water ice with very little rock.",
            ),
            "NASA/JPL Cassini ISS global map",
        ),
        AtlasBody(
            "dione", "Dione (Saturn IV)", "Planetary Moons", "Saturnian icy moon", "Saturn", "planet",
            561.4, 73.115, 1.478, 65.686, 0.0, 0.998, "87 K (−186 °C)",
            377396.0, 0.0022, 0.019, 0.0, 0.0, 2.7369,
            "Bulk Composition",
            (("Water Ice Shell", 54.0, (148, 206, 246)), ("Dense Silicate Core", 46.0, (154, 146, 140))),
            "Dense rocky core beneath an icy mantle criss-crossed by bright tectonic ice cliffs ('chasmata') hundreds of meters high on its trailing hemisphere.",
            "Voyager 1/2, Cassini (closest flyby 99 km).",
            (
                "Locks Enceladus in a 2:1 orbital resonance — Dione is the gravitational engine keeping Enceladus's ocean molten.",
                "Also hosts two co-orbital Trojan moons: Helene (L4) and Polydeuces (L5).",
                "Bright wispy streaks seen by Voyager turned out under Cassini's lens to be gleaming fresh-ice tectonic fracture cliffs.",
            ),
            "NASA/JPL Cassini ISS global map",
        ),
        AtlasBody(
            "rhea", "Rhea (Saturn V)", "Planetary Moons", "Second-largest Saturnian moon", "Saturn", "planet",
            763.8, 153.94, 1.236, 108.43, 0.0, 0.95, "76 K (53 – 99 K)",
            527108.0, 0.00126, 0.345, 0.0, 0.0, 4.5182,
            "Bulk Composition",
            (("Water Ice", 75.0, (152, 208, 245)), ("Silicate Rock", 25.0, (150, 146, 142))),
            "Heavily cratered dirty-snowball mixture of three-quarters ice and one-quarter rock, carrying a tenuous oxygen–CO₂ exosphere sputtered by Saturn's magnetosphere.",
            "Voyager 1, Cassini.",
            (
                "Second-largest moon of Saturn and ninth-largest moon in the entire Solar System.",
                "Cassini detected an extremely thin oxygen and carbon dioxide exosphere produced by high-energy ions striking its icy surface.",
                "Its trailing hemisphere is darkened by organic tholins and carved by bright icy chasmata.",
            ),
            "NASA/JPL Cassini ISS global map",
        ),
        AtlasBody(
            "titan", "Titan (Saturn VI)", "Planetary Moons", "Atmosphere-bearing ocean moon", "Saturn", "planet",
            C.RADIUS["TITAN"], C.GM["TITAN"], 1.880, 382.68, 0.3, 0.22, "93.7 K (−179.5 °C)",
            1221870.0, 0.0288, 0.349, 28.06, 180.5, 15.945,
            "Dense Atmosphere (1.45 bar surface)",
            (("Nitrogen (N₂)", 94.2, (112, 174, 242)), ("Methane (CH₄)", 5.65, (238, 178, 86)),
             ("Hydrogen / Organics / Tholins", 0.15, (212, 128, 72))),
            "Only moon with a thick atmosphere (1.45 bar — denser than Earth's) and active liquid hydrocarbon cycle (methane/ethane clouds, rain, rivers, and polar seas like Kraken Mare), atop a water-ice crust and deep subsurface water ocean.",
            "Voyager 1/2, Cassini orbiter (127 flybys) & ESA Huygens lander (2005 — farthest landing in history), NASA Dragonfly nuclear octocopter (launching 2028).",
            (
                "Only place beyond Earth with stable liquid seas, rivers, and rain on its surface — except the liquid is chilled methane & ethane and the 'bedrock' is rock-hard water ice.",
                "Low gravity (0.14 g) + dense 1.45 bar atmosphere makes flying extraordinarily easy: NASA's Dragonfly rotorcraft will hop tens of kilometers across Titan's dunes.",
                "Makes up over 96% of all mass orbiting Saturn outside the planet itself — Cassini's workhorse gravity-assist engine.",
            ),
            "NASA/JPL Cassini ISS/VIMS mosaic + golden orange atmosphere haze",
        ),
        AtlasBody(
            "iapetus", "Iapetus (Saturn VIII)", "Planetary Moons", "Two-tone ridge moon", "Saturn", "planet",
            734.5, 120.50, 1.088, 1903.7, 0.0, 0.30, "90 – 130 K (bright vs dark side)",
            3560820.0, 0.0286, 15.47, 139.0, 271.0, 79.3215,
            "Bulk Composition",
            (("Water Ice", 80.0, (152, 206, 242)), ("Rock & Dark Carbonaceous Dust", 20.0, (124, 108, 96))),
            "Walnut-shaped icy moon girdled by a colossal 20 km-high equatorial mountain ridge running 1,300 km, with stark charcoal-dark leading hemisphere (Cassini Regio) and snow-bright trailing side.",
            "Voyager 2, Cassini (2007 close flyby).",
            (
                "Its leading face is as dark as coal (albedo 0.04) while its trailing face is nearly as bright as snow (albedo 0.6) — caused by dark dust from retrograde Phoebe triggering runaway thermal ice sublimation.",
                "Its 20 km-high equatorial ridge is more than twice the height of Mount Everest.",
                "Orbits far out on a 15.5° inclined plane, making Iapetus the only large Saturnian moon with a striking bird's-eye view of Saturn's rings.",
            ),
            "NASA/JPL Cassini ISS global map",
        ),
        AtlasBody(
            "miranda", "Miranda (Uranus V)", "Planetary Moons", "Icy moon with a patchwork surface", "Uranus", "planet",
            235.8, 4.4, 1.20, 33.92, 0.0, 0.32, "60 K (−213 °C)",
            129390.0, 0.0013, 4.232, 0.0, 0.0, 1.4135,
            "Bulk Composition",
            (("Water Ice", 60.0, (148, 208, 246)), ("Silicate Rock & Organics", 40.0, (148, 146, 150))),
            "Wild patchwork of ancient cratered plains, grooved racetrack-like 'coronae', and Verona Rupes — the tallest known cliff in the Solar System (~20 km sheer drop).",
            "Voyager 2 (1986 close flyby at 29,000 km).",
            (
                "Home to Verona Rupes, a ~20 km-tall fault scarp — in Miranda's 0.008 g gravity, dropping a rock off the rim would take ~12 minutes to hit the bottom.",
                "Its bizarre 'jigsaw' terrain likely reflects past tidal heating during an ancient resonance with Umbriel.",
                "Recent 2024 models suggest Miranda may even have harbored (or still retains) a thin remnant ocean beneath its crust.",
            ),
            "NASA Voyager 2 global mosaic",
        ),
        AtlasBody(
            "ariel", "Ariel (Uranus I)", "Planetary Moons", "Tectonic Uranian moon", "Uranus", "planet",
            578.9, 83.5, 1.592, 60.48, 0.0, 0.39, "60 K (−213 °C)",
            191020.0, 0.0012, 0.26, 0.0, 0.0, 2.5204,
            "Bulk Composition",
            (("Rock & Silicates", 50.0, (152, 148, 146)), ("Water & CO₂ Ice", 50.0, (142, 202, 242))),
            "Brightest and youngest surface among Uranus's major moons, sliced by deep graben canyons (Kachina Chasmata) flooded by smooth cryovolcanic plains.",
            "Voyager 2 (1986), JWST (2024 CO/CO₂ ice spectroscopy).",
            (
                "Displays the highest concentration of carbon dioxide ice on any Uranian moon — JWST data hint it may be replenished from a subsurface ocean.",
                "Canyons up to 10 km deep wrap around the globe from ancient crustal expansion as interior water froze.",
                "Orbits in Uranus's equatorial plane, sharing the planet's extreme 98° sideways seasonal cycle.",
            ),
            "NASA Voyager 2 global mosaic",
        ),
        AtlasBody(
            "umbriel", "Umbriel (Uranus II)", "Planetary Moons", "Dark Uranian moon", "Uranus", "planet",
            584.7, 85.1, 1.39, 99.46, 0.0, 0.21, "75 K (−198 °C)",
            266000.0, 0.0039, 0.128, 0.0, 0.0, 4.144,
            "Bulk Composition",
            (("Water Ice", 60.0, (132, 182, 224)), ("Dark Rock & Organics", 40.0, (112, 112, 118))),
            "Darkest and most ancient-looking of Uranus's large moons, punctuated mysteriously by Wunda — a gleaming bright ring of fresh ice inside an equatorial crater.",
            "Voyager 2 (1986).",
            (
                "Reflects only half as much light as its near-twin Ariel despite having nearly the exact same diameter.",
                "Named after the 'dusky melancholy sprite' in Alexander Pope's poem The Rape of the Lock.",
                "Its bright 'Fluorescent Cheerio' (Wunda crater) stands out dramatically against its soot-dark cratered plains.",
            ),
            "NASA Voyager 2 global mosaic",
        ),
        AtlasBody(
            "titania", "Titania (Uranus III)", "Planetary Moons", "Largest Uranian moon", "Uranus", "planet",
            788.4, 226.9, 1.711, 208.94, 0.0, 0.27, "70 K (−203 °C)",
            435910.0, 0.0011, 0.34, 0.0, 0.0, 8.706,
            "Bulk Composition",
            (("Silicate Rock Core", 52.0, (152, 146, 140)), ("Water & CO₂ Ice Mantle", 48.0, (140, 198, 240))),
            "Differentiated rocky core surrounded by an icy mantle split by Messina Chasmata, a 1,500 km fault canyon testifying to global crustal stretching.",
            "Voyager 2 (1986); top science target of the proposed Uranus Orbiter & Probe flagship.",
            (
                "Largest moon of Uranus and 8th largest moon in the Solar System.",
                "Models show Titania is large enough that radiogenic heat plus ammonia antifreeze could sustain a ~50 km residual liquid ocean today.",
                "Named after the Queen of the Fairies in Shakespeare's A Midsummer Night's Dream.",
            ),
            "NASA Voyager 2 global mosaic",
        ),
        AtlasBody(
            "oberon", "Oberon (Uranus IV)", "Planetary Moons", "Outermost major Uranian moon", "Uranus", "planet",
            761.4, 205.3, 1.63, 323.12, 0.0, 0.23, "75 K (−198 °C)",
            583520.0, 0.0014, 0.058, 0.0, 0.0, 13.463,
            "Bulk Composition",
            (("Silicate Rock", 50.0, (148, 140, 136)), ("Water Ice & Dark Carbonaceous Material", 50.0, (136, 188, 232))),
            "Heavily cratered icy-rocky globe featuring dark-floored craters (Hamlet, Othello) and an 11 km-tall limb mountain spotted by Voyager 2.",
            "Voyager 2 (1986).",
            (
                "Orbits partly outside Uranus's magnetosphere, exposing its surface directly to the solar wind.",
                "Slightly reddish in color — likely dusted by dark infalling debris from Uranus's irregular outer moons.",
                "Like Titania, it is a prime candidate for retaining a thin salty subsurface ocean.",
            ),
            "NASA Voyager 2 global mosaic",
        ),
        AtlasBody(
            "triton", "Triton (Neptune I)", "Planetary Moons", "Captured Kuiper-Belt moon", "Neptune", "planet",
            C.RADIUS["TRITON"], C.GM["TRITON"], 2.061, -141.05, 0.0, 0.76, "38 K (−235 °C — coldest measured surface)",
            354759.0, 0.000016, 156.885, 177.6, 220.5, 5.8769,
            "Bulk Interior & Surface Ices",
            (("Silicate / Metallic Core", 68.0, (160, 146, 138)), ("Water Ice & Possible Ocean", 29.0, (132, 196, 244)),
             ("Frozen N₂ / CH₄ / CO₂ Crust", 3.0, (226, 206, 200))),
            "Captured Kuiper Belt sibling of Pluto with young 'cantaloupe' cryovolcanic terrain, active dark nitrogen geysers erupting 8 km high, and a thin nitrogen atmosphere.",
            "Voyager 2 (1989 — captured active geysers in stereo), proposed NASA Trident discovery mission.",
            (
                "The ONLY large moon in the Solar System that orbits RETROGRADE (inclination 156.9° — opposite Neptune's spin), proving it was gravitationally captured from the Kuiper Belt.",
                "Has an almost perfectly circular orbit (e = 0.000016) circularized by intense tidal dissipation after capture.",
                "Because its orbit is retrograde, tidal drag is pulling Triton slowly inward — in ~3.6 billion years it will cross Neptune's Roche limit and form a ring system.",
            ),
            "NASA Voyager 2 global mosaic",
        ),
        AtlasBody(
            "charon", "Charon (Pluto I)", "Planetary Moons", "Binary dwarf-planet moon", "Pluto", "planet",
            C.RADIUS["CHARON"], C.GM["CHARON"], 1.702, 153.29, 0.0, 0.35, "53 K (−220 °C)",
            19596.0, 0.0002, 0.08, 223.0, 0.0, 6.3872,
            "Bulk Composition",
            (("Silicate Rock", 55.0, (150, 146, 144)), ("Water & Ammonia Ice", 45.0, (132, 190, 238))),
            "Canyon-belt-girdled icy world (Serenity Chasma runs >1,000 km) capped by Mordor Macula — a dark rust-red polar stain made of escaping methane from Pluto polymerized by UV light.",
            "NASA New Horizons (July 2015).",
            (
                "Charon is half Pluto's diameter and 12% of its mass — Pluto and Charon are mutually tidally locked, forever staring at each other in the sky from one hemisphere.",
                "Its red north polar cap ('Mordor Macula') is literally painted by gas stolen from Pluto's escaping atmosphere.",
                "Its giant equatorial chasms likely formed when an ancient subsurface ocean froze and expanded, cracking the entire moon open.",
            ),
            "NASA New Horizons LORRI/MVIC global mosaic",
        ),

        # ---------------- ASTEROIDS & COMETS (22) ----------------
        AtlasBody(
            "67p", "67P / Churyumov–Gerasimenko", "Asteroids & Comets", "Jupiter-family comet", "Sun", "minor",
            1.70, 6.662e-7, 0.533, 12.404, 52.0, 0.06, "180 – 260 K (perihelion)",
            3.4628 * _AU, 0.64097, 7.040, 50.135, 12.796, 2352.0,
            "Bulk Nucleus Composition (Rosetta)",
            (("Internal Porosity (Voids)", 72.0, (78, 92, 118)), ("Refractory Dust & Organics", 20.0, (136, 122, 112)),
             ("Water / CO₂ / CO Ices", 8.0, (110, 206, 255))),
            "Rubber-duck-shaped contact binary formed by a gentle ~1 m/s collision of two primordial icy planetesimals; of very low density (density 0.53 g/cm³ — half that of water) and charcoal-black.",
            "ESA Rosetta orbiter (2014–2016, first comet orbit) & Philae lander (first comet touchdown).",
            (
                "Its rubber-duck bilobed nucleus is 70–75% empty pore space and covered in organics including glycine (an amino acid) and phosphorus.",
                "As it sweeps toward its 1.24 AU perihelion, sunlight sublimates buried ices into glowing jets forming a sweeping dust tail and straight blue ion tail.",
                "ESA's Rosetta needed a 10-year 4-flyby trajectory (3× Earth, 1× Mars) to match 67P's 0.64-eccentricity orbit.",
            ),
            "ESA Rosetta OSIRIS 3D shape model + live coma/tails",
        ),
        AtlasBody(
            "bennu", "101955 Bennu", "Asteroids & Comets", "NEO (Apollo, B-type)", "Sun", "minor",
            0.245, 4.8904e-9, 1.190, 4.296, 177.6, 0.044, "280 K (up to 390 K)",
            *_neo_el("Bennu", 1.1264, 0.2037, 6.035, 2.061, 66.223, 436.65),
            "Bulk Rubble-Pile Composition",
            (("Hydrated Clay Silicates", 56.0, (118, 124, 134)), ("Macroporosity (Voids)", 35.0, (74, 82, 98)),
             ("Carbonates / Magnetite / Organics", 9.0, (198, 152, 96))),
            "Spinning-top diamond-shaped carbonaceous rubble pile loosely held together by microgravity, packed with boulders and hydrated clay minerals rich in prebiotic carbon compounds.",
            "NASA OSIRIS-REx (orbited 2018–2021; returned 121.6 g of pristine regolith to Earth in Sept 2023).",
            (
                "When OSIRIS-REx touched Bennu's surface, the regolith behaved almost like a fluid — the sampling arm sank 48 cm effortlessly without resistance.",
                "Spontaneously ejects pebble plumes from its surface, discovered as 'active asteroid' particles orbiting Bennu.",
                "Undergoes measurable Yarkovsky thermal drift (~280 m/yr semi-major axis shift), critical to predicting its 2182 Earth encounter.",
            ),
            "NASA OSIRIS-REx OLA laser altimeter 3D shape model + bundled Horizons SPK",
        ),
        AtlasBody(
            "ryugu", "162173 Ryugu", "Asteroids & Comets", "NEO (Apollo, cg-type)", "Sun", "minor",
            0.448, 3.00e-8, 1.19, 7.6326, 171.6, 0.045, "300 – 370 K",
            *_neo_el("Ryugu", 1.1896, 0.1903, 5.884, 251.62, 211.43, 473.9),
            "Bulk Rubble-Pile Composition",
            (("CI-Chondrite Clays & Silicates", 50.0, (112, 114, 118)), ("Internal Porosity / Voids", 45.0, (74, 82, 98)),
             ("Carbon, Water-bearing Minerals & Organics", 5.0, (196, 152, 98))),
            "Diamond-shaped carbonaceous rubble pile with a prominent equatorial ridge ('Ryujin Dorsum') and boulder-strewn surface; returned samples match pristine Ivuna-type (CI) chondrites.",
            "JAXA Hayabusa2 (2018–2019: deployed 3 rovers + MASCOT, fired an artificial crater impactor, returned 5.4 g in Dec 2020).",
            (
                "Laboratory analysis of Ryugu samples revealed over 20 amino acids and uracil (an RNA nucleobase) preserved since the dawn of the Solar System.",
                "One of the darkest objects in the Solar System, reflecting only ~4.5% of incoming sunlight (darker than charcoal).",
                "Hayabusa2 is still flying in its extended mission toward tiny 30 m fast-rotator 1998 KY26 (arriving 2031).",
            ),
            "JAXA Hayabusa2 ONC/LIDAR 3D shape model + bundled Horizons SPK",
        ),
        AtlasBody(
            "didymos", "65803 Didymos", "Asteroids & Comets", "NEO binary primary (S-type)", "Sun", "minor",
            0.39, 3.52e-8, 2.17, 2.260, 170.0, 0.15, "250 K",
            *_neo_el("Didymos", 1.6443, 0.3837, 3.408, 73.19, 319.32, 770.2),
            "S-Type Stony Composition",
            (("Silicate Rock (Olivine/Pyroxene)", 65.0, (164, 154, 138)), ("Internal Porosity", 28.0, (80, 88, 104)),
             ("Iron-Nickel Metal Grains", 7.0, (176, 178, 188))),
            "Rapidly spinning top-shaped stony asteroid spinning right at the structural breakup limit (2.26 hr period), orbited at 1.15 km by its 160 m moonlet Dimorphos (1.19 km before the DART impact).",
            "NASA DART (2022 kinetic impactor) & LICIACube, ESA Hera (launched Oct 2024, arriving late 2026 for post-impact survey).",
            (
                "Rotates so fast (2 h 15 m) that centrifugal force at its equator nearly cancels gravity — likely how its moon Dimorphos originally spun off.",
                "Together with Dimorphos, it became humanity's first planetary-defense deflection test range in September 2022.",
                "Toggle 'Show Dimorphos companion' in the 3D view to inspect the true binary pair side by side.",
            ),
            "NASA DART / ESA Hera 3D shape model + bundled Horizons SPK",
        ),
        AtlasBody(
            "dimorphos", "Dimorphos (Didymos I)", "Asteroids & Comets", "NEO binary moonlet (S-type)", "Didymos", "minor",
            0.080, 3.2e-10, 2.1, 11.37, 0.0, 0.15, "250 K",
            1.152, 0.027, 0.0, 0.0, 0.0, 0.47364,             # after the DART impact: Naidu et al., Planet. Sci. J. 5, 74 (2024), and JPL, 19 March 2024
            "S-Type Rubble-Pile Composition",
            (("Silicate Boulders & Cobbles", 62.0, (158, 150, 138)), ("Internal Voids", 32.0, (78, 86, 102)),
             ("Fe-Ni Grains", 6.0, (174, 176, 186))),
            "Weakly bound stony rubble-pile moonlet reshaped globally by the 6.1 km/s DART spacecraft impact, which ejected >1,000 tonnes of debris and shortened its orbit by 33 minutes.",
            "NASA DART (impacted 26 Sept 2022), ASI LICIACube, ESA Hera + Juventas & Milani CubeSats (2026).",
            (
                "First celestial body in human history whose orbit was deliberately altered by a spacecraft — period shortened from 11 h 55 m to 11 h 22 m.",
                "Ejecta recoil amplified the momentum transfer by β ≈ 3.6× over a pure inelastic hit.",
                "ESA's Hera mission will measure Dimorphos's exact reshaped mass, interior radar structure, and crater in 2026.",
            ),
            "NASA DART DRACO 3D shape model",
        ),
        AtlasBody(
            "itokawa", "25143 Itokawa", "Asteroids & Comets", "NEO (Apollo, S-type)", "Sun", "minor",
            0.165, 2.34e-9, 1.90, 12.132, 178.5, 0.27, "260 K",
            *_neo_el("Itokawa", 1.3241, 0.2802, 1.621, 69.08, 162.82, 556.38),
            "LL-Chondrite Rubble Pile",
            (("Olivine / Pyroxene Silicates", 55.0, (168, 156, 138)), ("Internal Porosity (Voids)", 41.0, (78, 86, 102)),
             ("Fe-Ni Metal", 4.0, (178, 180, 188))),
            "Sea-otter-shaped stony rubble pile composed of two loosely joined boulder lobes connected by a smooth gravel 'neck' (Muses Sea), with ~41% empty interior space.",
            "JAXA Hayabusa (2005 rendezvous — FIRST mission in history to return asteroid samples to Earth in 2010).",
            (
                "First asteroid definitively proven to be a loose rubble pile rather than a solid monolith.",
                "Small pebbles migrate into low-gravity basins ('Muses Sea') via seismic shaking from micrometeorite impacts ('Brazil-nut effect').",
                "Its returned microscopic grains directly linked S-type asteroids to ordinary chondrite meteorites found on Earth.",
            ),
            "JAXA Hayabusa AMICA 3D shape model + bundled Horizons SPK",
        ),
        AtlasBody(
            "eros", "433 Eros", "Asteroids & Comets", "NEO (Amor, S-type)", "Sun", "minor",
            8.42, 4.463e-4, 2.67, 5.270, 89.0, 0.25, "227 K (up to 373 K)",
            *_neo_el("Eros", 1.4581, 0.2228, 10.828, 304.30, 178.90, 643.2),
            "Coherent Fractured S-Type Rock",
            (("Ordinary Chondrite Silicates", 74.0, (172, 156, 136)), ("Fracture Porosity", 20.0, (82, 90, 106)),
             ("Iron-Nickel Metal", 6.0, (182, 184, 190))),
            "34 km-long peanut-shaped coherent fractured rock body (second-largest near-Earth asteroid) blanketed in regolith ponds and >100,000 boulders.",
            "NASA NEAR Shoemaker (2000–2001 — first spacecraft to orbit an asteroid and make a soft touchdown on an asteroid).",
            (
                "First near-Earth asteroid ever discovered (1898) and historically used via parallax to refine the Astronomical Unit.",
                "NEAR Shoemaker wasn't even designed to land, yet controllers gently touched it down at 1.6 m/s and collected 16 days of gamma-ray data from the surface.",
                "Eros's strongly irregular gravitational field (J₂, C₂₂ harmonics) makes low orbits dynamically chaotic — a classic astrodynamics textbook case (Scheeres).",
            ),
            "NASA NEAR Shoemaker NLR 3D shape model + bundled Horizons SPK",
        ),
        AtlasBody(
            "vesta", "4 Vesta", "Asteroids & Comets", "Main-belt protoplanet (V-type)", "Sun", "minor",
            262.7, 17.2882, 3.456, 5.342, 29.0, 0.423, "180 K (85 – 270 K)",
            2.3618 * _AU, 0.0887, 7.140, 103.85, 151.20, 1325.75,
            "Differentiated Protoplanet Interior",
            (("Basaltic Crust & Ultramafic Mantle", 82.0, (178, 174, 166)), ("Iron-Nickel Metallic Core", 18.0, (184, 134, 114))),
            "Intact rocky protoplanet with a ~220 km metallic core, silicate mantle, basaltic crust, and colossal 505 km south-polar impact basin (Rheasilvia) with a 22 km central peak.",
            "NASA Dawn (orbited 2011–2012 before spiraling out via ion thrust to Ceres).",
            (
                "Rheasilvia's central peak rises ~22 km above the basin floor — rivaling Olympus Mons as the tallest mountain in the Solar System.",
                "The giant Rheasilvia impact excavated ~1% of Vesta's volume, launching the HED meteorites (roughly 6% of all meteorites falling on Earth).",
                "Brightest asteroid in Earth's sky — the only main-belt asteroid occasionally visible to the unaided eye.",
            ),
            "NASA Dawn Framing Camera 3D shape model",
        ),
        AtlasBody(
            "psyche", "16 Psyche", "Asteroids & Comets", "Main-belt metallic (M-type)", "Sun", "minor",
            111.0, 1.53, 3.9, 4.196, 95.0, 0.12, "160 K (up to 280 K)",
            2.923 * _AU, 0.1339, 3.096, 150.04, 228.05, 1825.5,
            "Estimated Metal-Silicate Bulk",
            (("Iron-Nickel Metal", 45.0, (176, 182, 194)), ("Low-Fe Silicate Rock", 40.0, (150, 144, 136)),
             ("Porosity / Voids", 15.0, (78, 86, 104))),
            "Potato-shaped metal-rich world (~280 × 232 × 189 km), possibly the exposed core or metal-enriched mantle of a shattered planetesimal from the early Solar System.",
            "NASA Psyche (launched Oct 2023 on Falcon Heavy; Mars gravity assist May 2026; arriving Aug 2029 using Hall-effect thrusters).",
            (
                "Most massive M-type (metallic) asteroid known, containing ~1% of the entire asteroid belt's mass.",
                "NASA's Psyche spacecraft is also testing Deep Space Optical Communications (DSOC) — streaming HD laser video across >30 million km.",
                "Radar albedo is nearly twice that of rocky asteroids, confirming abundant surface metal.",
            ),
            "VLT/SPHERE + Arecibo radar 3D shape model",
        ),
        AtlasBody(
            "lutetia", "21 Lutetia", "Asteroids & Comets", "Main-belt planetesimal", "Sun", "minor",
            49.0, 0.113, 3.4, 8.165, 96.0, 0.19, "170 – 245 K",
            2.435 * _AU, 0.1634, 3.064, 80.87, 250.2, 1388.0,
            "High-Density Enstatite / Metal-Rich Rock",
            (("Enstatite-Chondrite Silicates", 72.0, (156, 152, 146)), ("Iron-Nickel Metal (Core?)", 20.0, (176, 180, 190)),
             ("Regolith & Fracture Porosity", 8.0, (82, 90, 104))),
            "Surprisingly dense (3.4 g/cm³) ancient planetesimal scarred by the 55 km Massilia crater and sculpted landslides, possibly hosting a partially differentiated iron core.",
            "ESA Rosetta (July 2010 close flyby at 3,168 km en route to Comet 67P).",
            (
                "Its high 3.4 g/cm³ density is far higher than typical rubble piles, suggesting Lutetia is a primordial surviving building block of terrestrial planets.",
                "Named after Lutetia, the ancient Roman name of Paris.",
                "Rosetta's flyby gave mission planners their first ultra-sharp close-up of a ~100 km-class main-belt asteroid.",
            ),
            "ESA Rosetta OSIRIS 3D shape model",
        ),
        AtlasBody(
            "steins", "2867 Steins", "Asteroids & Comets", "Main-belt diamond (E-type)", "Sun", "minor",
            2.65, 1.2e-5, 1.8, 6.047, 175.0, 0.40, "180 K",
            2.364 * _AU, 0.1453, 9.932, 55.39, 250.9, 1327.7,
            "High-Albedo E-Type Composition",
            (("Fe-Free Enstatite Silicates", 75.0, (192, 188, 178)), ("Internal Porosity", 25.0, (80, 88, 102))),
            "Brilliant cut-diamond-shaped enstatite asteroid topped by the 2.1 km 'Diamond' crater and a chain of 7 aligned pits stretching down its side.",
            "ESA Rosetta (Sept 2008 flyby at 800 km).",
            (
                "One of the brightest asteroids ever visited by a spacecraft (albedo 0.40 — nearly as bright as Vesta).",
                "Its dramatic faceted diamond shape was likely sculpted by the YORP solar-radiation spin-up effect shifting loose regolith toward the equator.",
                "First E-type asteroid ever imaged up close by a spacecraft.",
            ),
            "ESA Rosetta OSIRIS 3D shape model",
        ),
        AtlasBody(
            "kleopatra", "216 Kleopatra", "Asteroids & Comets", "Dog-bone metallic asteroid", "Sun", "minor",
            67.5, 0.20, 3.38, 5.385, 70.0, 0.116, "170 K",
            2.794 * _AU, 0.2512, 13.11, 215.5, 179.4, 1706.0,
            "Porous Metallic Rubble Pile",
            (("Iron-Nickel Metal", 48.0, (176, 180, 190)), ("Silicates", 22.0, (154, 148, 140)),
             ("Internal Porosity", 30.0, (78, 86, 104))),
            "Iconic 276 km-long 'dog-bone' metal-rich asteroid spinning near critical breakup speed and accompanied by two tiny moons — Alexhelios and Cleoselene.",
            "Arecibo radar delay-Doppler imaging & ESO Very Large Telescope (VLT/SPHERE).",
            (
                "Its elongated dog-bone shape is ~276 km long — roughly the length of New Jersey — yet only ~60 km wide at the handle.",
                "Its two tiny moons (Alexhelios and Cleoselene, named after Cleopatra's twins) probably formed from pebbles flung off its rapidly spinning lobes.",
                "Despite being metal-rich, its 3.38 g/cm³ density proves Kleopatra is a porous metallic rubble pile rather than solid steel.",
            ),
            "Arecibo radar + VLT/SPHERE 3D shape model",
        ),
        AtlasBody(
            "toutatis", "4179 Toutatis", "Asteroids & Comets", "NEO tumbling contact binary", "Sun", "minor",
            1.22, 1.2e-6, 2.1, 176.0, 45.0, 0.13, "210 K",
            2.533 * _AU, 0.629, 0.447, 124.3, 278.8, 1472.0,
            "L-Chondrite Silicate Rubble",
            (("Stony Silicates", 68.0, (164, 150, 134)), ("Internal Porosity", 27.0, (80, 88, 104)),
             ("Fe-Ni Grains", 5.0, (178, 180, 188))),
            "Ginger-root-shaped 4.6 km contact binary locked in non-principal-axis chaotic tumbling (combining 5.4-day and 7.3-day wobble periods).",
            "CNSA Chang'e 2 (December 2012 ultra-close 770 m flyby after departing Sun–Earth L2), Goldstone & Arecibo radar.",
            (
                "Experiences true non-principal-axis tumbling: an observer standing on Toutatis would see the Sun and stars trace wild, non-repeating paths.",
                "China's Chang'e 2 spacecraft reached Toutatis after completing lunar mapping and a Sun–Earth L2 halo orbit.",
                "Has an extraordinarily low inclination (0.45°), bringing it close to Earth's orbit every ~4 years.",
            ),
            "Goldstone radar / Chang'e 2 3D shape model",
        ),
        AtlasBody(
            "geographos", "1620 Geographos", "Asteroids & Comets", "NEO ultra-elongated (S-type)", "Sun", "minor",
            1.28, 1.5e-6, 2.0, 5.223, 150.0, 0.26, "250 K",
            1.245 * _AU, 0.3355, 13.34, 337.2, 276.9, 507.6,
            "Stony Silicate Composition",
            (("Olivine/Pyroxene Silicates", 70.0, (162, 148, 132)), ("Porosity", 25.0, (80, 88, 102)),
             ("Fe-Ni Metal", 5.0, (178, 180, 188))),
            "One of the most elongated objects in the entire Solar System (~5.0 × 2.0 × 1.8 km) — likely stretched by a close tidal encounter with Earth or Venus.",
            "Goldstone Deep Space Network radar (1994 close approach); original target of the Clementine spacecraft.",
            (
                "Its length-to-width ratio of ~2.5:1 creates an extreme gravity gradient from its narrow waist to its pointed tips.",
                "Named in 1951 to honor the National Geographic Society's Palomar Sky Survey.",
                "Exhibits measurable YORP rotational acceleration driven by uneven sunlight reflecting off its asymmetric ends.",
            ),
            "NASA Goldstone radar 3D shape model",
        ),
        AtlasBody(
            "golevka", "6489 Golevka", "Asteroids & Comets", "NEO angular (Q-type)", "Sun", "minor",
            0.265, 1.4e-8, 2.7, 6.026, 135.0, 0.15, "220 K",
            2.496 * _AU, 0.605, 2.277, 210.8, 66.9, 1440.0,
            "Ordinary Chondrite Rock",
            (("Unweathered Silicates", 78.0, (168, 162, 154)), ("Fracture Porosity", 16.0, (82, 90, 104)),
             ("Fe-Ni Metal", 6.0, (180, 182, 190))),
            "Faceted, angular 530 m rocky asteroid with flat planar faces resembling a chipped block of granite.",
            "Tri-continent radar campaign (GOldstone, EVpatoria, KAshima — giving it the name 'GOLEVKA').",
            (
                "FIRST asteroid on which the Yarkovsky thermal recoil effect was directly measured (shifted 15 km off its pure-gravity orbit between 1991 and 2003).",
                "Its name is an international acronym honoring the three radar dishes that discovered its shape: Goldstone (USA), Evpatoria (Ukraine), Kashima (Japan).",
                "Q-type spectrum closely matches fresh, unweathered ordinary chondrite meteorites.",
            ),
            "Goldstone/Arecibo radar 3D shape model",
        ),
        AtlasBody(
            "mithra", "4486 Mithra", "Asteroids & Comets", "NEO contact binary (S-type)", "Sun", "minor",
            0.92, 6.0e-7, 2.0, 67.5, 40.0, 0.18, "215 K",
            2.203 * _AU, 0.661, 3.034, 82.2, 168.8, 1194.0,
            "Stony Silicate Rubble",
            (("Stony Silicates", 66.0, (158, 146, 132)), ("Porosity", 29.0, (80, 88, 104)),
             ("Fe-Ni Metal", 5.0, (178, 180, 188))),
            "Strongly bifurcated 1.85 km slow-tumbling contact binary whose two distinct lobes meet at a pronounced narrow saddle.",
            "Arecibo & Goldstone radar delay-Doppler campaigns (2000).",
            (
                "One of the most dramatically bilobed contact binaries imaged among near-Earth asteroids.",
                "Rotates very slowly (~67.5 hours), a telltale signature of past tidal or YORP spin-down.",
                "High orbital eccentricity (e = 0.661) carries it from inside Venus's orbit all the way out past the main asteroid belt.",
            ),
            "Arecibo & Goldstone radar 3D shape model",
        ),
        AtlasBody(
            "castalia", "4769 Castalia", "Asteroids & Comets", "First radar-imaged contact binary", "Sun", "minor",
            0.70, 2.8e-7, 2.1, 4.095, 55.0, 0.14, "265 K",
            1.063 * _AU, 0.483, 8.886, 325.6, 121.4, 400.4,
            "Stony Silicate Composition",
            (("Stony Silicates", 68.0, (160, 150, 138)), ("Porosity", 27.0, (80, 88, 102)),
             ("Fe-Ni Metal", 5.0, (178, 180, 188))),
            "Classic 1.8 × 0.8 km peanut-shaped contact binary made of two sub-kilometer rocky lobes resting against each other under mutual microgravity.",
            "Arecibo Observatory (1989 — FIRST asteroid ever spatially resolved by radar).",
            (
                "Made history in 1989 when Scott Hudson & Steven Ostro reconstructed the first-ever 3D radar shape model of an asteroid — launching the field of radar asteroid tomography.",
                "Its two ~800 m lobes probably merged gently after a tidal disruption or YORP fission event.",
                "Its 1.06 AU semi-major axis makes it an Apollo Earth-crosser with a 400-day year.",
            ),
            "Arecibo radar 3D shape model",
        ),
        AtlasBody(
            "apophis", "99942 Apophis", "Asteroids & Comets", "NEO (Aten, 2029 Earth flyby)", "Sun", "minor",
            0.185, 2.7e-9, 2.6, 30.56, 35.0, 0.35, "285 K",
            *_neo_el("Apophis", 0.9224, 0.1911, 3.341, 203.89, 126.68, 323.56),
            "Sq-Type LL-Chondrite Silicates",
            (("Silicate Rock (LL-Chondrite)", 72.0, (164, 154, 140)), ("Internal Porosity", 22.0, (80, 88, 104)),
             ("Fe-Ni Metal", 6.0, (180, 182, 190))),
            "370 m-wide bilobed stony asteroid that will fly past Earth on Friday 13 April 2029 at just ~38,000 km from Earth's center — closer than geostationary TV satellites.",
            "NASA OSIRIS-APEX (repurposed OSIRIS-REx arriving right after the 2029 flyby), proposed ESA Ramses (arriving BEFORE the flyby to watch tidal quakes live).",
            (
                "On 13 April 2029, Apophis will glide INSIDE the GEO satellite ring (31,600 km altitude), shining at magnitude 3.1 — visible to the naked eye across Europe and Africa.",
                "Earth's gravity during the 2029 pass will violently bend Apophis's orbit from an Aten (a = 0.92 AU) into an Apollo (a = 1.10 AU) and trigger surface landslides & spin changes.",
                "Halo bundles a full high-resolution JPL Horizons SPK kernel for Apophis with hourly sampling across the 2029 flyby.",
            ),
            "Illustrative shape, not a measured model. Orbit: JPL Horizons, bundled.",
        ),
        AtlasBody(
            "kamo'oalewa", "469219 Kamo'oalewa", "Asteroids & Comets", "Earth quasi-satellite (lunar ejecta?)", "Sun", "minor",
            0.025, 1.0e-11, 2.4, 0.467, 25.0, 0.15, "278 K",
            *_neo_el("Kamo'oalewa", 1.001, 0.104, 7.77, 66.5, 306.8, 365.9),
            "Lunar-Like Silicate Monolith",
            (("Space-Weathered Lunar Silicates", 88.0, (160, 156, 152)), ("Micro-Fractures / Iron", 12.0, (130, 134, 146))),
            "Rapidly spinning ~50 m coherent rock fragment (28-minute rotation period) whose reddish reflectance spectrum matches Apollo lunar samples — likely blasted from the Moon's Giordano Bruno crater.",
            "CNSA Tianwen-2 (sample-return mission launching 2025 to touch-and-go Kamo'oalewa before cruising to main-belt comet 311P).",
            (
                "Loops around Earth as a 'quasi-satellite' in a 1:1 orbital resonance — staying between 38 and 100 lunar distances from Earth for centuries.",
                "Spins once every 28 minutes, far too fast for a loose rubble pile — proving it must be a solid chunk of rock.",
                "Its name comes from a Hawaiian chant referencing an oscillating celestial fragment.",
            ),
            "Illustrative shape, not a measured model. Orbit: JPL Horizons, bundled.",
        ),
        AtlasBody(
            "1998 ky26", "1998 KY26", "Asteroids & Comets", "Ultra-fast micro-rotator NEO", "Sun", "minor",
            0.015, 1.5e-12, 1.8, 0.178, 20.0, 0.08, "250 K",
            *_neo_el("1998 KY26", 1.232, 0.201, 1.48, 84.4, 209.2, 499.7),
            "Water-Rich Carbonaceous Monolith",
            (("Hydrated Carbonaceous Rock", 85.0, (112, 116, 122)), ("Volatile-Bearing Minerals", 15.0, (108, 178, 224))),
            "Tiny ~30 m near-spherical body spinning once every 10.7 minutes — centrifugal force exceeds its surface gravity by over 100×.",
            "JAXA Hayabusa2# extended mission (scheduled rendezvous in July 2031).",
            (
                "Spins once every 10.7 minutes — if you placed a pebble on its equator, it would immediately fly off into space.",
                "Will be the smallest celestial body ever closely explored by a spacecraft when Hayabusa2 arrives in 2031.",
                "Its cohesive strength provides vital clues for planetary defense against Chelyabinsk-sized (20–30 m) airburst impactors.",
            ),
            "Illustrative shape, not a measured model. Orbit: JPL Horizons, bundled.",
        ),
        AtlasBody(
            "2008 ev5", "341843 (2008 EV5)", "Asteroids & Comets", "NEO oblate top-shape (C-type)", "Sun", "minor",
            0.20, 4.0e-9, 1.6, 3.725, 175.0, 0.10, "280 K",
            *_neo_el("2008 EV5", 0.958, 0.083, 7.437, 93.39, 234.8, 342.6),
            "Carbonaceous C-Type Rubble Pile",
            (("Hydrated C-Type Silicates", 58.0, (104, 106, 112)), ("Porosity / Voids", 34.0, (74, 82, 98)),
             ("Organics & Water Clays", 8.0, (186, 148, 98))),
            "Oblate ~400 m carbonaceous top-shaped asteroid with an equatorial ridge and a distinctive 150 m concavity, long studied as an accessible human/robotic target.",
            "Arecibo & Goldstone radar (2008); reference target for NASA's Asteroid Redirect Mission (ARM) and ESA's MarcoPolo-R studies.",
            (
                "One of the lowest-Δv carbonaceous NEOs in the inner Solar System thanks to its small eccentricity (e = 0.083).",
                "Shares the classic 'spinning-top equatorial ridge' silhouette seen on Bennu and Ryugu.",
                "High water-bearing clay content makes it a benchmark candidate for in-situ propellant extraction (ISRU).",
            ),
            "Illustrative shape, not a measured model. Orbit: JPL Horizons, bundled.",
        ),
        AtlasBody(
            "2000 sg344", "2000 SG344", "Asteroids & Comets", "Ultra-low-Δv Earth-like NEO", "Sun", "minor",
            0.019, 3.0e-12, 2.0, 1.2, 10.0, 0.18, "280 K",
            *_neo_el("2000 SG344", 0.977, 0.067, 0.112, 191.9, 275.3, 353.0),
            "Estimated Silicate / Unknown Object",
            (("Stony Silicates (or spent stage?)", 75.0, (154, 148, 140)), ("Porosity / Unconstrained", 25.0, (82, 90, 104))),
            "Tiny ~37 m object in an Earth-like orbit (a = 0.977 AU, e = 0.067, i = 0.11°), making it one of the easiest interplanetary targets to reach from LEO.",
            "Prime target for low-cost CubeSat/human-exploration precursor mission studies; bundled in Halo's NEO SPK suite.",
            (
                "Its orbital inclination is just 0.11° relative to Earth's ecliptic — requiring less rendezvous Δv than landing on the Moon.",
                "Briefly suspected in 2000 of being a spent Apollo S-IVB upper stage before brightness & orbit history pointed more likely toward a small natural asteroid.",
                "Close encounters occur roughly every ~30 years as it slowly laps Earth around the Sun.",
            ),
            "Illustrative shape, not a measured model. Orbit: JPL Horizons, bundled.",
        ),

        # ---------------- COMETS (9 new + 67P) ----------------
        AtlasBody(
            "halley", "1P/Halley", "Comets", "Halley-type retrograde comet", "Sun", "minor",
            5.5, 1.47e-5, 0.60, 52.8, 0.0, 0.04, "170 – 360 K",
            17.834 * _AU, 0.96714, 162.26, 58.42, 111.33, 27510.0,
            "Nucleus Composition (Giotto / Vega)",
            (("Water Ice (H₂O)", 80.0, (110, 206, 255)), ("CO / CO₂ / CH₄ / NH₃ Ices", 12.0, (155, 185, 245)),
             ("Refractory Dark Organics & Dust", 8.0, (118, 108, 102))),
            "Peanut-shaped 15×8 km charcoal-black nucleus (albedo 0.04) ejecting sunlit gas & dust jets that form dual tails stretching >100 million km.",
            "ESA Giotto (1986, 596 km flyby), Vega 1 & 2, Suisei, Sakigake, ICE.",
            (
                "Orbits RETROGRADE (i = 162.3°) every ~75.3 years — next perihelion is 28 July 2061.",
                "Giotto passed just 596 km from Halley at 68.4 km/s relative speed, capturing the first close-up images of a comet nucleus.",
                "Halley's debris stream creates two annual Earth meteor showers: the Eta Aquariids (May) and Orionids (October).",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "tempel1", "9P/Tempel 1", "Comets", "Jupiter-family comet", "Sun", "minor",
            3.0, 4.8e-6, 0.45, 40.7, 0.0, 0.056, "200 – 330 K",
            3.146 * _AU, 0.5097, 10.47, 68.76, 179.22, 2038.0,
            "Nucleus Composition (Deep Impact / Stardust)",
            (("Porous Voids", 65.0, (78, 92, 118)), ("Silicate Dust & Organics", 23.0, (138, 126, 114)),
             ("Water & CO₂ Ice", 12.0, (110, 206, 255))),
            "Layered, heavily cratered ~7.6×4.9 km porous comet nucleus excavated by NASA's 370 kg copper Deep Impact probe in 2005.",
            "NASA Deep Impact (2005 impactor) & Stardust-NExT (2011 crater re-imaging).",
            (
                "First comet ever intentionally impacted by a spacecraft (4 July 2005, 10.3 km/s), excavating a ~150 m crater.",
                "Confirmed that comet nuclei are fluffier than fresh snow (bulk density ~0.45 g/cm³).",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "wild2", "81P/Wild 2", "Comets", "Jupiter-family comet", "Sun", "minor",
            2.1, 1.5e-6, 0.60, 13.5, 0.0, 0.03, "210 – 300 K",
            3.442 * _AU, 0.5400, 3.24, 136.15, 41.69, 2333.0,
            "Sampled Coma Dust (Stardust Aerogel)",
            (("Porous Ice-Dust Matrix", 70.0, (98, 134, 178)), ("High-Temp Crystalline Silicates", 22.0, (175, 152, 124)),
             ("Glycine & Organics", 8.0, (198, 145, 105))),
            "5.5×4.0×3.3 km hamburger-shaped nucleus covered in flat-floored depressions and spires; migrated into the inner Solar System after a 1974 Jupiter encounter.",
            "NASA Stardust (2004 flyby at 236 km; returned comet coma samples in aerogel to Utah in Jan 2006).",
            (
                "First mission to return physical samples from a comet and revealed high-temperature minerals forged near the young Sun.",
                "Jupiter's 1974 gravity assist slashed Wild 2's perihelion from 4.9 AU to 1.59 AU.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "hartley2", "103P/Hartley 2", "Comets", "Hyperactive Jupiter-family comet", "Sun", "minor",
            0.58, 2.0e-8, 0.30, 18.3, 0.0, 0.04, "240 – 340 K",
            3.473 * _AU, 0.6951, 13.62, 219.76, 181.20, 2364.0,
            "Hyperactive Nucleus (EPOXI)",
            (("Porosity & Fluffy Voids", 75.0, (78, 92, 118)), ("CO₂ & H₂O Ice Jets", 15.0, (110, 206, 255)),
             ("Refractory Dust", 10.0, (132, 120, 112))),
            "2.3 km bowling-pin-shaped contact binary with a smooth waist and hyperactive CO₂ jets shooting golf-ball-sized snowballs into space.",
            "NASA EPOXI (Deep Impact extended mission, Nov 2010 flyby at 700 km).",
            (
                "Its water has the exact same deuterium-to-hydrogen (D/H) ratio as Earth's oceans.",
                "Surrounded by a literal snowstorm of fluffy water-ice chunks blasted off by CO₂ geysers.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "borrelly", "19P/Borrelly", "Comets", "Jupiter-family comet", "Sun", "minor",
            2.4, 2.2e-6, 0.49, 25.0, 0.0, 0.03, "230 – 345 K",
            3.611 * _AU, 0.6242, 30.32, 75.42, 353.37, 2507.0,
            "Nucleus Composition (Deep Space 1)",
            (("Porous Voids", 68.0, (78, 92, 118)), ("Ultra-Dark Carbonaceous Crust", 22.0, (98, 92, 92)),
             ("Subsurface H₂O / CO₂ Ice", 10.0, (110, 206, 255))),
            "8×4 km bowling-pin nucleus with dark mesas and collimated sunward gas jets, visited by NASA's ion-propelled Deep Space 1.",
            "NASA Deep Space 1 (Sept 2001 flyby at 2,171 km).",
            (
                "Deep Space 1 proved autonomous optical navigation (AutoNav) and NSTAR Xenon ion propulsion on its way to Borrelly.",
                "Surface temperatures on its pitch-black crust reach 345 K (+72 °C) at perihelion while buried ice stays frozen centimeters below.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "wirtanen", "46P/Wirtanen", "Comets", "Hyperactive Jupiter-family comet", "Sun", "minor",
            0.60, 2.5e-8, 0.40, 9.0, 0.0, 0.04, "240 – 320 K",
            3.093 * _AU, 0.6588, 11.75, 82.16, 356.34, 1986.0,
            "Coma Composition",
            (("Porous Ice-Dust Matrix", 72.0, (86, 108, 142)), ("Water & Alcohol/Organics", 18.0, (110, 206, 255)),
             ("Silicate Dust", 10.0, (138, 126, 114))),
            "1.2 km hyperactive comet — original target of ESA's Rosetta mission before launch delay shifted Rosetta to 67P.",
            "Ground/radar/JWST campaigns; 2018 close Earth pass at 0.077 AU (30 lunar distances).",
            (
                "Original mission target of ESA Rosetta. Famous for unusually high ethanol-to-methanol ratios in its coma.",
                "Passed just 11.6 million km from Earth in Dec 2018, becoming naked-eye visible.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "giacobini_zinner", "21P/Giacobini–Zinner", "Comets", "Jupiter-family comet", "Sun", "minor",
            1.0, 1.0e-7, 0.50, 9.5, 0.0, 0.05, "220 – 320 K",
            3.516 * _AU, 0.7105, 31.91, 195.40, 172.51, 2408.0,
            "Plasma Tail Composition (ICE)",
            (("Porous Voids & Dust", 70.0, (88, 102, 128)), ("H₂O⁺ / CO⁺ / H₃O⁺ Plasma", 20.0, (92, 195, 255)),
             ("Organics", 10.0, (165, 130, 102))),
            "2 km comet nucleus whose magnetic plasma tail was pierced by NASA's repurposed ISEE-3 / ICE spacecraft in 1985.",
            "NASA ICE (formerly ISEE-3) — 11 Sept 1985 tail crossing at 7,800 km.",
            (
                "First comet EVER visited by a spacecraft (beating Halley's armada by 6 months via ISEE-3's five lunar swingbys).",
                "Parent body of the Draconid meteor shower.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "oterma", "39P/Oterma", "Comets", "Jupiter-family comet, today between Jupiter and Saturn", "Sun", "minor",
            2.3, 1.7e-6, 0.50, 0.0, 0.0, 0.05, "90 – 130 K",
            6.9951 * _AU, 0.16064, 1.707, 288.91, 121.52, 6757.6,
            "Comet nucleus (assumed, never measured)",
            (("Porous dust and voids", 70.0, (88, 102, 128)), ("Ices", 30.0, (110, 206, 255))),
            "Nucleus of about 2.3 km radius, from the light it sends back. Its shape and its rotation are unknown: no spacecraft has been there, and there is no radar or shape model.",
            "None. Its path is a textbook case of the three-body problem.",
            (
                "Jupiter moved it from an orbit outside its own to one inside in 1937, and out again in 1963. The page Manifolds & connections explains how.",
                "Discovered in 1943 by Liisi Oterma in Turku, Finland.",
            ),
            "Illustrative shape, not a measured model. Orbit of December 2026: JPL Horizons. Size: Harrington Pinto et al. (2023). Mass from an assumed density.",
        ),
        AtlasBody(
            "halebopp", "C/1995 O1 (Hale–Bopp)", "Comets", "Long-period Oort Cloud comet", "Sun", "minor",
            30.0, 2.0e-3, 0.60, 11.46, 0.0, 0.04, "160 – 330 K",
            186.0 * _AU, 0.99508, 89.43, 282.47, 130.59, 926000.0,
            "Giant Oort-Cloud Nucleus",
            (("Water, CO & CO₂ Ices", 55.0, (110, 206, 255)), ("Silicate Dust (Olivine)", 35.0, (165, 148, 128)),
             ("Sodium & Complex Organics", 10.0, (245, 196, 92))),
            "Colossal ~60 km Oort-Cloud comet nucleus (~1,000× the volume of Halley) known for a third bright yellow sodium tail in 1997.",
            "Observed by Hubble, ISO, Ulysses (ion-tail crossing), and naked-eye worldwide for 18 months.",
            (
                "One of the brightest comets in recorded history — remained visible to the naked eye for a record 18 months (1996–1997).",
                "Orbits nearly perpendicular to the ecliptic (i = 89.4°) with a ~2,530-year period.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "neowise", "C/2020 F3 (NEOWISE)", "Comets", "Long-period retrograde comet", "Sun", "minor",
            2.5, 2.0e-6, 0.55, 7.6, 0.0, 0.04, "180 – 550 K (0.29 AU perihelion)",
            358.0 * _AU, 0.99918, 128.94, 61.01, 37.28, 2475000.0,
            "Nucleus Composition",
            (("Porous Ice-Dust Matrix", 68.0, (88, 108, 142)), ("Refractory Dust & Sodium", 22.0, (215, 178, 118)),
             ("H₂O / CO Ices", 10.0, (110, 206, 255))),
            "5 km retrograde comet that survived a scorching 0.295 AU perihelion inside Mercury's orbit in July 2020, unfurling dramatic striated dust and blue ion tails.",
            "Discovered by NASA NEOWISE IR telescope; imaged by Parker Solar Probe (WISPR) & ISS astronauts.",
            (
                "Brightest northern-hemisphere comet since Hale–Bopp, sweeping past perihelion at 0.295 AU.",
                "Its retrograde orbit (i = 128.9°) has a post-perihelion period of ~6,800 years.",
            ),
            "Illustrative shape, not a measured model.",
        ),

        # ---------------- TROJANS & CO-ORBITALS (12 — Lucy Targets + Earth/Mars/Neptune) ----------------
        AtlasBody(
            "eurybates", "3548 Eurybates & Queta (Lucy L4)", "Trojans & Co-Orbitals", "Jupiter Trojan (L4, C-type)", "Sun", "minor",
            31.9, 1.5e-2, 1.5, 8.71, 0.0, 0.052, "120 K",
            5.199 * _AU, 0.0887, 8.05, 43.57, 27.60, 4329.0,
            "C-Type Collisional Family Member",
            (("Carbonaceous Silicates & Organics", 62.0, (124, 122, 118)), ("Water Ice / Hydrated Minerals", 23.0, (112, 178, 224)),
             ("Internal Porosity", 15.0, (76, 84, 98))),
            "64 km C-type Jupiter Trojan librating around Sun–Jupiter L4 (+60° ahead of Jupiter), orbited by its tiny 1 km satellite Queta.",
            "NASA Lucy (Aug 2027 flyby — first Jupiter Trojan spacecraft encounter in history).",
            (
                "Primary target of NASA's Lucy mission (Aug 2027), representing the largest disruptive collisional family among Jupiter Trojans.",
                "Hubble discovered its tiny moon Queta in 2018, named after Mexican hurdler Enriqueta Basilio.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "polymele", "15094 Polymele (Lucy L4)", "Trojans & Co-Orbitals", "Jupiter Trojan (L4, P-type)", "Sun", "minor",
            10.5, 4.5e-4, 1.2, 5.86, 0.0, 0.091, "120 K",
            5.191 * _AU, 0.0967, 12.99, 50.32, 4.10, 4319.0,
            "P-Type Primitive Trojan",
            (("Primitive Carbonaceous Dust", 60.0, (132, 112, 102)), ("Water / Organic Ices", 25.0, (112, 176, 222)),
             ("Porosity", 15.0, (76, 84, 98))),
            "21 km red P-type Trojan around Sun–Jupiter L4 accompanied by a ~5 km satellite ('Shaun') discovered via stellar occultation in 2022.",
            "NASA Lucy (Sept 2027 flyby).",
            (
                "Smallest of NASA Lucy's primary Jupiter Trojan targets — visited just one month after Eurybates.",
                "Stellar occultation revealed an unexpected 5 km moon orbiting ~200 km away.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "leucus", "11351 Leucus (Lucy L4)", "Trojans & Co-Orbitals", "Jupiter Trojan (L4, D-type)", "Sun", "minor",
            17.3, 2.0e-3, 1.3, 445.7, 0.0, 0.079, "118 K",
            5.291 * _AU, 0.0652, 11.55, 55.20, 152.1, 4445.0,
            "D-Type Ultra-Red Trojan",
            (("Organic-Rich Tholins & Silicates", 64.0, (152, 106, 92)), ("Buried Volatiles / Ice", 24.0, (110, 172, 220)),
             ("Porosity", 12.0, (78, 86, 100))),
            "Elongated ~40 km D-type dark-red Trojan spinning extraordinarily slowly — one rotation takes 18.6 Earth days.",
            "NASA Lucy (Apr 2028 flyby).",
            (
                "A 'slow rotator': one Leucus day lasts 445.7 hours (18.6 Earth days), letting Lucy study extreme thermal inertia.",
                "Shares the Sun–Jupiter L4 tadpole swarm 60° ahead of Jupiter.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "orus", "21900 Orus (Lucy L4)", "Trojans & Co-Orbitals", "Jupiter Trojan (L4, D-type)", "Sun", "minor",
            25.4, 7.0e-3, 1.4, 13.49, 0.0, 0.075, "120 K",
            5.125 * _AU, 0.0359, 8.47, 232.10, 181.2, 4237.0,
            "D-Type Trojan",
            (("Organic-Rich Silicates", 62.0, (152, 108, 94)), ("Water & Volatile Ices", 25.0, (112, 176, 224)),
             ("Porosity", 13.0, (78, 86, 100))),
            "51 km dark-red D-type Trojan in Sun–Jupiter L4 with an almost circular orbit (e = 0.036).",
            "NASA Lucy (Nov 2028 flyby — final L4 encounter before Lucy swings back past Earth to L5).",
            (
                "Often called the spectral twin of Patroclus, allowing Lucy to compare L4 vs L5 populations directly.",
                "After Orus, Lucy returns to Earth for a 2030 gravity assist that flips it across the Solar System to L5.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "patroclus", "617 Patroclus–Menoetius (Lucy L5)", "Trojans & Co-Orbitals", "Binary Jupiter Trojan (L5, P-type)", "Sun", "minor",
            56.5, 8.1e-2, 1.08, 102.8, 0.0, 0.047, "115 K",
            5.217 * _AU, 0.1394, 22.05, 44.36, 307.5, 4352.0,
            "Low-Density Icy Binary (Keck / Spitzer)",
            (("Water Ice & Volatiles", 55.0, (120, 186, 232)), ("Dark Carbonaceous Dust", 30.0, (124, 108, 100)),
             ("Internal Porosity", 15.0, (78, 86, 100))),
            "Nearly equal-sized double Trojan binary (113 km Patroclus & 105 km Menoetius) orbiting their shared barycenter every 4.28 days at 680 km separation.",
            "NASA Lucy (Mar 2033 grand finale flyby in the Sun–Jupiter L5 swarm).",
            (
                "One of the only known large near-equal-mass binary Trojans — its 1.08 g/cm³ density proves it is mostly water ice beneath a dark crust.",
                "Its survival intact constrains the violent giant-planet migration epoch (Nice Model) 4 billion years ago.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "hektor", "624 Hektor (Jupiter L4)", "Trojans & Co-Orbitals", "Largest Jupiter Trojan (L4, D-type)", "Sun", "minor",
            112.5, 5.3e-1, 1.0, 6.92, 0.0, 0.025, "120 K",
            5.235 * _AU, 0.024, 18.18, 342.8, 183.7, 4374.0,
            "Contact-Binary Bilobed Trojan",
            (("Water Ice & Porous Matrix", 60.0, (118, 182, 228)), ("Ultra-Dark D-Type Organics", 40.0, (132, 96, 86))),
            "Colossal 250 km bilobed peanut-shaped contact binary (largest Trojan in the Solar System) orbited by a 12 km moonlet Skamandrios.",
            "Observed by Keck adaptive optics & Hubble.",
            (
                "Largest Jupiter Trojan known (~250 km long) — named after the Trojan prince Hector, yet ironically sits in the 'Greek camp' (L4).",
                "Its tiny moon Skamandrios orbits on a wild 45° inclined path.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "achilles", "588 Achilles (Jupiter L4)", "Trojans & Co-Orbitals", "First discovered Trojan (L4)", "Sun", "minor",
            65.0, 1.3e-1, 1.3, 7.31, 0.0, 0.033, "120 K",
            5.192 * _AU, 0.1476, 10.32, 316.6, 133.4, 4321.0,
            "D-Type Trojan",
            (("Organic-Rich Silicates", 62.0, (148, 106, 92)), ("Subsurface Ice & Porosity", 38.0, (112, 174, 220))),
            "130 km dark D-type asteroid — the very first Trojan asteroid ever discovered (Max Wolf, 1906), confirming Lagrange's 1772 equilateral stability prediction.",
            "Ground/IR telescopes (WISE, Spitzer).",
            (
                "Discovered in 1906 — 134 years after Joseph-Louis Lagrange mathematically predicted stable triangular equilibrium points L4 and L5.",
                "Started the naming convention: L4 hosts the 'Greek camp' and L5 hosts the 'Trojan camp'.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "2010_tk7", "2010 TK7 (Earth L4 Trojan)", "Trojans & Co-Orbitals", "Earth Trojan (L4 tadpole)", "Sun", "minor",
            0.15, 2.0e-9, 2.0, 4.0, 0.0, 0.10, "280 K",
            1.0004 * _AU, 0.1908, 20.88, 96.54, 45.85, 365.4,
            "Estimated Stony Silicate",
            (("Silicate Rock", 72.0, (162, 152, 138)), ("Porosity", 28.0, (82, 90, 104))),
            "300 m asteroid — the very first Earth Trojan ever discovered (WISE, 2010), tracing a gigantic 390-year tadpole loop sweeping from near Earth almost to L3.",
            "Discovered by NASA WISE; confirmed by CFHT.",
            (
                "First confirmed Earth Trojan (librating around Sun–Earth L4 in a huge chaotic tadpole orbit).",
                "Its 20.9° inclination makes rendezvous much more expensive in Δv than low-inclination NEOs despite sharing Earth's 1 AU semi-major axis.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "2020_xl5", "2020 XL5 (Earth L4 Trojan)", "Trojans & Co-Orbitals", "Earth Trojan (L4, C-type)", "Sun", "minor",
            0.59, 8.0e-8, 1.5, 6.0, 0.0, 0.06, "280 K",
            1.0009 * _AU, 0.3879, 13.85, 153.6, 89.2, 365.7,
            "C-Type Carbonaceous",
            (("Carbonaceous Silicates", 65.0, (118, 118, 122)), ("Porosity", 35.0, (78, 86, 100))),
            "1.18 km dark carbonaceous asteroid — the second and largest known Earth Trojan, stable in its Sun–Earth L4 tadpole orbit for at least ~4,000 years.",
            "Discovered by Pan-STARRS1 (2020); characterized by SOAR & Lowell Discovery Telescope.",
            (
                "Nearly four times wider than 2010 TK7 (~1.2 km diameter) and orbits at lower inclination (13.8°).",
                "Will remain trapped around Sun–Earth L4 for ~4,000 years before planetary perturbations nudge it out.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "cruithne", "3753 Cruithne (Earth Horseshoe)", "Trojans & Co-Orbitals", "Earth 1:1 co-orbital (horseshoe)", "Sun", "minor",
            2.5, 8.0e-6, 2.2, 27.4, 0.0, 0.15, "275 K",
            0.9977 * _AU, 0.5149, 19.81, 126.2, 43.8, 364.0,
            "Q-Type / Stony Silicate",
            (("Silicate Rock", 76.0, (166, 154, 138)), ("Porosity", 24.0, (82, 90, 104))),
            "5 km asteroid in a famous 1:1 mean-motion resonance with Earth whose bean-shaped path in the Sun–Earth rotating frame traces a 770-year horseshoe.",
            "Ground optical & radar astrometry (Wiegert, Innanen & Mikkola 1997).",
            (
                "Often nicknamed 'Earth's second moon' in popular press — though it orbits the Sun, NOT Earth, tracing a kidney-bean loop in the rotating frame.",
                "Its high eccentricity (e = 0.515) carries it from inside Venus's orbit out past Mars while keeping a 364-day period.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "eureka", "5261 Eureka (Mars L5 Trojan)", "Trojans & Co-Orbitals", "Mars Trojan (L5, A-type olivine)", "Sun", "minor",
            0.95, 5.0e-7, 2.7, 2.69, 0.0, 0.39, "220 K",
            1.5235 * _AU, 0.0648, 20.28, 245.1, 95.4, 686.8,
            "A-Type Pure Mantle Olivine",
            (("Olivine-Rich Mantle Rock", 82.0, (148, 178, 118)), ("Porosity / Metal", 18.0, (140, 146, 154))),
            "1.9 km bright olivine-rich binary asteroid (with a 460 m moon) — the first Mars Trojan ever discovered (1990), possibly a fragment of ancient Martian mantle.",
            "Hubble (discovered its moon in 2011), Palomar, VLT spectroscopy.",
            (
                "Parent body of the Eureka Mars L5 Trojan family — spectroscopy shows pure olivine, hinting it may be ancient ejecta blasted off Mars itself.",
                "Spins rapidly (2.69 hr), likely shedding its companion via YORP spin-up.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "2001_qr322", "2001 QR322 (Neptune L4 Trojan)", "Trojans & Co-Orbitals", "First Neptune Trojan (L4)", "Sun", "minor",
            70.0, 1.5e-1, 1.2, 10.0, 0.0, 0.058, "45 K",
            30.22 * _AU, 0.0277, 1.32, 151.6, 160.8, 60670.0,
            "Kuiper-Belt Ice/Rock Mix",
            (("Water & Methane Ices", 65.0, (120, 186, 238)), ("Silicate Rock & Tholins", 35.0, (148, 126, 116))),
            "140 km icy object — the very first Neptune Trojan discovered (Deep Ecliptic Survey, 2001), proving Neptune harbors a vast Trojan population rivaling Jupiter's.",
            "Deep Ecliptic Survey (CTIO 4 m); studied for Kuiper-Belt capture dynamics.",
            (
                "First Neptune Trojan ever found (2001) — orbits 60° ahead of Neptune at 30.2 AU with a 166-year period.",
                "Dynamical studies show it sits near the edge of long-term stability in Sun–Neptune L4.",
            ),
            "Illustrative shape, not a measured model.",
        ),

        # ---------------- CENTAURS (5 — Chariklo & Chiron with Rings) ----------------
        AtlasBody(
            "chariklo", "10199 Chariklo (Ringed Centaur)", "Centaurs", "Ringed Centaur (Saturn–Uranus)", "Sun", "minor",
            124.0, 4.7e-1, 0.86, 7.004, 0.0, 0.037, "70 K",
            15.87 * _AU, 0.1721, 23.38, 300.4, 242.0, 23090.0,
            "Icy Centaur + Twin Dense Water-Ice Rings",
            (("Water Ice (Body & Rings)", 60.0, (124, 198, 245)), ("Dark Organics & Silicates", 40.0, (126, 116, 110))),
            "Largest known Centaur (~250 km) orbiting between Saturn and Uranus — known for possessing TWO narrow, razor-sharp rings (Oiapoque & Chuí, 391 km & 405 km radius).",
            "Stellar occultations (2013 discovery by Braga-Ribas et al.) & JWST (2022–2023 water-ice ring spectroscopy).",
            (
                "First non-planet (smallest object in the Solar System) EVER discovered with a ring system (2013).",
                "Its two narrow water-ice rings (7 km and 3 km wide, separated by a 9 km gap) are likely shepherded by tiny unseen moonlets.",
                "Toggle 'Coma / rings / companion' in 3D view to inspect Chariklo's twin ring system.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "chiron", "2060 Chiron / 95P (Active Ringed Centaur)", "Centaurs", "Active Centaur & comet", "Sun", "minor",
            105.0, 3.0e-1, 1.1, 5.918, 0.0, 0.16, "75 K",
            13.65 * _AU, 0.3791, 6.93, 209.2, 339.5, 18420.0,
            "Active Ice-Rock Centaur (JWST 2024)",
            (("Water, CO & CO₂ Ices", 62.0, (118, 196, 246)), ("Carbonaceous Dust & Organics", 38.0, (132, 122, 114))),
            "First Centaur ever discovered (Charles Kowal, 1977) — exhibits BOTH cometary outgassing (dual designation 95P/Chiron) AND evolving circum-Chiron ring arcs.",
            "JWST (2023–2024 CO/CO₂/CH₄ ice detection), occultation campaigns, proposed Centaur orbiter concepts.",
            (
                "Holds a rare dual classification as BOTH minor planet (2060 Chiron) AND periodic comet (95P/Chiron).",
                "Crosses Saturn's orbit at perihelion (8.47 AU) and reaches out to Uranus (18.9 AU) — a dynamically chaotic giant-planet-crossing orbit.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "pholus", "5145 Pholus (Red Centaur)", "Centaurs", "Ultra-red Centaur", "Sun", "minor",
            50.0, 4.0e-2, 1.0, 9.98, 0.0, 0.15, "60 K",
            20.32 * _AU, 0.5714, 24.69, 119.4, 354.8, 33450.0,
            "Tholin-Coated Ice/Rock",
            (("Irradiated Organic Tholins & Silicates", 52.0, (186, 86, 68)), ("Water & Methanol Ice", 48.0, (124, 192, 240))),
            "One of the reddest objects in the entire Solar System — nicknamed 'Big Red' due to cosmic-ray-irradiated methanol and organic tholins on its unheated crust.",
            "Discovered by Spacewatch (1992); studied by Spitzer, Herschel & VLT.",
            (
                "Its eccentric orbit (e = 0.57) stretches all the way from Saturn (8.7 AU) out past Neptune (31.9 AU).",
                "Unlike Chiron, Pholus has never shown cometary activity — likely a fresh escapee from the Kuiper Belt.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "nessus", "7066 Nessus", "Centaurs", "Outer Centaur", "Sun", "minor",
            29.0, 1.0e-2, 1.0, 10.0, 0.0, 0.086, "55 K",
            24.59 * _AU, 0.5208, 15.65, 31.2, 170.5, 44530.0,
            "Red Icy-Organic Centaur",
            (("Water Ice & Volatiles", 55.0, (122, 190, 238)), ("Red Tholins & Silicates", 45.0, (172, 96, 78))),
            "~58 km reddish Centaur crossing both Uranus's and Neptune's orbits on a 122-year chaotic path.",
            "Discovered by Spacewatch (1993).",
            (
                "Unstable on ~10-million-year timescales due to repeated gravitational scattering by Saturn, Uranus, and Neptune.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "29p", "29P/Schwassmann–Wachmann 1", "Centaurs", "Cryovolcanic Gateway Centaur", "Sun", "minor",
            32.3, 1.5e-2, 0.70, 58.0, 0.0, 0.04, "115 K",
            6.026 * _AU, 0.0434, 9.37, 312.4, 51.9, 5402.0,
            "Cryovolcanic CO-Driven Nucleus (JWST)",
            (("Porous Water/CO/CO₂ Ice", 65.0, (112, 204, 255)), ("Dark Refractory Crust", 35.0, (118, 110, 106))),
            "64 km 'gateway' Centaur orbiting just outside Jupiter on a nearly circular path (e = 0.043) that erupts in violent cryovolcanic outbursts every ~50 days.",
            "JWST (2023 CO/CO₂ jet maps), Spitzer, Hubble; prime target for proposed Centaur missions.",
            (
                "Sits inside the dynamical 'Centaur Gateway' just beyond Jupiter where outer-system objects transition into Jupiter-Family Comets.",
                "Erupts repeatedly even at 6 AU (where water ice cannot sublimate), powered by CO/CO₂ cryovolcanism.",
            ),
            "Illustrative shape, not a measured model.",
        ),

        # ---------------- DWARF PLANETS & TNOs (6 new: Eris, Haumea, Makemake, Sedna, Arrokoth, Quaoar) ----------------
        AtlasBody(
            "arrokoth", "486958 Arrokoth (New Horizons KBO)", "Dwarf Planets & TNOs", "Cold-classical Kuiper Belt contact binary", "Sun", "minor",
            9.1, 4.0e-4, 0.235, 15.92, 99.0, 0.21, "40 K (−233 °C)",
            44.58 * _AU, 0.0417, 2.45, 158.9, 174.4, 108730.0,
            "Pristine Cold-Classical KBO (New Horizons)",
            (("Methanol & Water Ices + Porosity", 62.0, (132, 182, 224)), ("Red Organic Tholins", 38.0, (176, 98, 76))),
            "36 km flattened snowman-shaped contact binary ('Ultima' + 'Thule' lobes) gently merged at ~3 m/s 4.5 billion years ago — the farthest object ever explored by a spacecraft.",
            "NASA New Horizons (1 Jan 2019 flyby at 3,538 km, 43.4 AU from the Sun).",
            (
                "Farthest world ever visited up close by humanity (6.6 billion km from Earth — 6 hours one-way light time).",
                "Its pristine gently-joined lobes proved planetesimals form via local pebble-cloud collapse rather than violent collisions.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "eris", "136199 Eris (Scattered-Disk Dwarf Planet)", "Dwarf Planets & TNOs", "Massive TNO dwarf planet", "Sun", "planet",
            1163.0, 1108.0, 2.43, 378.9, 78.0, 0.96, "30 – 55 K",
            67.86 * _AU, 0.4361, 44.04, 35.95, 151.64, 204199.0,
            "Differentiated Rocky-Icy Interior",
            (("Rocky Silicate Core", 80.0, (152, 146, 142)), ("Frozen Methane/Nitrogen Ice Shell", 20.0, (220, 232, 245))),
            "27% more massive than Pluto despite nearly identical diameter — wrapped in an ultra-bright frozen nitrogen-methane frost (albedo 0.96) and orbited by moon Dysnomia.",
            "Discovered 2005 (triggering the 2006 IAU 'dwarf planet' definition); observed by Hubble, ALMA & JWST.",
            (
                "Its discovery in 2005 directly led to the redefinition of 'planet' and creation of the Dwarf Planet class.",
                "Its 559-year, 44°-inclined orbit stretches out to 97.5 AU — nearly 3× farther than Neptune.",
            ),
            "Illustrative globe: no telescope has resolved its surface",
        ),
        AtlasBody(
            "haumea", "136108 Haumea (Fast-Spinning Ringed Dwarf Planet)", "Dwarf Planets & TNOs", "Ringed triaxial dwarf planet", "Sun", "minor",
            780.0, 267.4, 2.02, 3.915, 126.0, 0.51, "32 K",
            43.12 * _AU, 0.1964, 28.21, 122.17, 239.04, 103410.0,
            "Crystalline Water-Ice Mantle + Ring",
            (("Rocky Core", 70.0, (152, 146, 142)), ("Crystalline Water Ice + Ring", 30.0, (162, 218, 250))),
            "Egg-shaped triaxial dwarf planet spinning every 3.915 hours — so fast centrifugal force stretches it to 2,100 × 1,680 × 1,074 km — girdled by a 70 km-wide ring and two moons (Hiʻiaka & Namaka).",
            "Discovered 2004; ring discovered via 2017 stellar occultation (Ortiz et al.); JWST spectroscopy.",
            (
                "Fastest-spinning large body in the Solar System (3.9 hours), deformed into a rugby-ball Jacobi ellipsoid.",
                "First trans-Neptunian dwarf planet discovered with a ring system (2,287 km radius, 3:1 spin-orbit resonance).",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "makemake", "136472 Makemake", "Dwarf Planets & TNOs", "Classical Kuiper Belt dwarf planet", "Sun", "planet",
            715.0, 207.0, 1.7, 22.83, 0.0, 0.81, "35 K",
            45.43 * _AU, 0.1613, 28.98, 79.62, 294.83, 111845.0,
            "Methane-Frosted Icy Globe",
            (("Rock & Water Ice Interior", 75.0, (158, 134, 122)), ("Frozen Methane / Ethane Crust", 25.0, (222, 196, 174))),
            "Second-brightest Kuiper Belt object after Pluto, covered in reddish methane-ethane frost with a tiny dark companion moon MK2.",
            "Hubble (discovered MK2 in 2016), Spitzer, JWST (2024 geothermal methane isotope hints).",
            (
                "JWST 2024 spectra of Makemake's methane isotopes hinted at possible warm subsurface geochemical activity.",
                "Completes one orbit around the Sun every 306 Earth years.",
            ),
            "Illustrative globe: no telescope has resolved its surface",
        ),
        AtlasBody(
            "sedna", "90377 Sedna (Inner Oort Cloud)", "Dwarf Planets & TNOs", "Detached sednoid (extreme TNO)", "Sun", "planet",
            498.0, 65.0, 1.8, 10.27, 0.0, 0.32, "12 – 33 K",
            506.0 * _AU, 0.8496, 11.93, 144.25, 311.35, 4158000.0,
            "Ultra-Red Detached World",
            (("Silicate Rock & Water Ice", 70.0, (162, 108, 92)), ("Red Tholins & Methane/N₂ Frost", 30.0, (204, 102, 78))),
            "One of the reddest and most distant known worlds in the Solar System — its perihelion (76 AU) is completely detached from Neptune's gravity, stretching out to ~937 AU aphelion.",
            "Discovered 2003 (Brown, Trujillo, Rabinowitz); prime target for 2030s Jupiter-assisted flyby mission studies before its 2076 perihelion.",
            (
                "Reaches perihelion at 76.2 AU in July 2076 — a rare launch window in the 2029–2037 window uses Jupiter gravity assist to arrive near closest approach.",
                "One Sednian year lasts ~11,400 Earth years — the last time it was near perihelion was the end of the last Ice Age.",
            ),
            "Illustrative globe: no telescope has resolved its surface",
        ),
        AtlasBody(
            "quaoar", "50000 Quaoar (Ringed KBO)", "Dwarf Planets & TNOs", "Ringed Kuiper Belt object", "Sun", "minor",
            555.0, 80.0, 1.99, 17.68, 0.0, 0.11, "44 K",
            43.69 * _AU, 0.0411, 7.99, 188.93, 147.5, 105490.0,
            "Dense Rocky-Icy KBO + Beyond-Roche Ring",
            (("Silicate Rock Core", 72.0, (152, 134, 126)), ("Water Ice + Beyond-Roche Rings", 28.0, (152, 206, 245))),
            "1,110 km classical Kuiper Belt dwarf-planet candidate orbited by moon Weywot — shocked astronomers in 2023 when occultations revealed TWO rings orbiting FAR OUTSIDE its classical Roche limit.",
            "ESA CHEOPS + HiPERCAM 2023 occultation discovery of beyond-Roche rings.",
            (
                "Broke textbook orbital mechanics in 2023: its main ring orbits at 7.4 radii — more than TWICE its classical Roche limit — where rings were thought impossible.",
                "The ring sits right at a 1:3 spin-orbit resonance with Quaoar's rotation.",
            ),
            "Illustrative shape, not a measured model.",
        ),

        # ---------------- INTERSTELLAR OBJECTS (3 — Hyperbolic e > 1) ----------------
        AtlasBody(
            "oumuamua", "1I/ʻOumuamua (First Interstellar Object)", "Interstellar Objects", "Hyperbolic interstellar visitor (e = 1.20)", "Sun", "minor",
            0.115, 5.0e-11, 1.0, 8.14, 0.0, 0.10, "200 – 550 K (0.255 AU perihelion)",
            -1.2723 * _AU, 1.20113, 122.74, 24.597, 241.81, 0.0,
            "Inferred Interstellar Composition",
            (("Volatile-Rich Ice / Refractory Matrix", 65.0, (176, 118, 98)), ("Unknown / Unconstrained", 35.0, (96, 112, 138))),
            "First confirmed interstellar object ever detected passing through our Solar System (Oct 2017): extreme ~6:1 elongated pancake/cigar tumbler displaying subtle non-gravitational outgassing acceleration without a visible dust coma.",
            "Discovered by Pan-STARRS1 (Hawaii); tracked by VLT, Hubble & Spitzer. Target of Project Lyra chase studies.",
            (
                "Entered from the direction of Vega at hyperbolic excess speed v_∞ = 26.33 km/s (eccentricity e = 1.201 — unbound to the Sun).",
                "Whipped past the Sun at 87.7 km/s (0.255 AU perihelion) and is now racing outward toward Pegasus, never to return.",
                "Non-gravitational Δa ∝ r⁻² is consistent with radiolytically trapped H₂ outgassing from a water-ice interstellar body.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "borisov", "2I/Borisov (Interstellar Comet)", "Interstellar Objects", "Hyperbolic interstellar comet (e = 3.36)", "Sun", "minor",
            0.45, 2.0e-9, 0.50, 10.0, 0.0, 0.04, "160 – 250 K",
            -0.8515 * _AU, 3.3565, 44.05, 308.15, 209.13, 0.0,
            "CO-Rich Interstellar Coma (Hubble / ALMA)",
            (("Carbon Monoxide (CO) & H₂O Ice", 60.0, (112, 208, 255)), ("Pristine Dust & Organics", 40.0, (142, 126, 114))),
            "First confirmed active interstellar comet (discovered by amateur astronomer Gennadiy Borisov in Aug 2019), extraordinarily rich in carbon monoxide (CO/H₂O ≈ 35–155%) — forged in a cold protoplanetary disk around another star.",
            "Observed by Hubble, ALMA, VLT, Gemini & Swift; prime reference case for ESA's upcoming Comet Interceptor mission.",
            (
                "Hyperbolic eccentricity e = 3.357 and asymptotic speed v_∞ = 32.3 km/s — unequivocally unbound from another star system.",
                "Its extreme CO abundance suggests it formed beyond the CO snowline of an M-dwarf or cold outer exoplanet disk.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "3i_atlas", "3I/ATLAS (C/2025 N1 · Third Interstellar Object)", "Interstellar Objects", "High-speed interstellar comet (e = 6.14)", "Sun", "minor",
            1.2, 5.0e-8, 0.55, 12.0, 0.0, 0.05, "150 – 280 K",
            -0.2640 * _AU, 6.1400, 175.11, 322.15, 128.01, 0.0,
            "Interstellar Active Nucleus (2025)",
            (("Water, CO₂ & CO Ices", 58.0, (108, 206, 255)), ("Interstellar Refractory Dust", 42.0, (148, 132, 118))),
            "Third confirmed interstellar visitor ever discovered (ATLAS Chile, July 2025) — hurtling nearly retrograde through the ecliptic (i = 175.1°) at v_∞ ≈ 58 km/s (e ≈ 6.14, perihelion 1.36 AU inside Mars's orbit).",
            "Discovered by ATLAS (July 2025); tracked globally by VLT, Rubin/LSST, Hubble, JWST & Mars orbiters during its Oct 2025 Mars pass.",
            (
                "Fastest interstellar object ever observed (v_∞ ≈ 58 km/s, e ≈ 6.14) — nearly twice as fast as 1I/ʻOumuamua and 2I/Borisov.",
                "Its high galactic velocity suggests an ancient origin (~7–10 Gyr old thick-disk star system) predating our Solar System.",
                "Swept within 0.19 AU of Mars in Oct 2025, making it an extraordinary test case for rapid-response interstellar interceptors.",
            ),
            "Illustrative shape, not a measured model.",
        ),

        # ---------------- ADDITIONAL IRREGULAR MOONS (4: Amalthea, Hyperion, Proteus, Nereid) ----------------
        AtlasBody(
            "amalthea", "Amalthea (Jupiter V)", "Planetary Moons", "Irregular inner Jovian moon", "Jupiter", "minor",
            83.5, 0.139, 0.857, 11.956, 0.0, 0.09, "120 K",
            181365.0, 0.0032, 0.374, 113.0, 156.0, 0.4982,
            "Porous Rubble-Pile Moon (Galileo)",
            (("Water Ice & Porous Voids", 68.0, (132, 178, 218)), ("Sulfur-Stained Red Dust (from Io)", 32.0, (198, 92, 72))),
            "Brick-red 250×146×128 km potato-shaped inner moon orbiting inside Io inside Jupiter's gossamer ring — surprisingly less dense than water (0.857 g/cm³).",
            "Voyager 1 & 2, NASA Galileo (2002 close flyby at 160 km measuring its low density).",
            (
                "Radiates MORE heat than it receives from the Sun — heated by electrical eddy currents induced by Jupiter's rotating magnetic field.",
                "Deep red color comes from volcanic sulfur blown off nearby Io.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "hyperion", "Hyperion (Saturn VII)", "Planetary Moons", "Chaotic sponge moon", "Saturn", "minor",
            135.0, 0.373, 0.544, 0.0, 0.0, 0.30, "93 K",
            1481010.0, 0.1230, 0.43, 0.0, 0.0, 21.2766,
            "Ultra-Porous Sponge Interior (Cassini)",
            (("Water Ice", 56.0, (148, 206, 244)), ("Empty Pore Space (Voids)", 40.0, (78, 90, 112)),
             ("Dark Organics", 4.0, (120, 108, 100))),
            "Wasp-nest/sea-sponge-textured 360×266×205 km porous icy moon locked in a 4:3 orbital resonance with Titan that drives CHAOTIC tumbling rotation.",
            "Voyager 2, NASA/ESA Cassini (2005 flyby at 505 km — imaged its sponge-like craters & static electric beam).",
            (
                "The ONLY large moon in the Solar System with genuinely CHAOTIC rotation (Lyapunov time ~30 days — you cannot predict which way it will face a year from now).",
                "Over 40% empty space inside, so impacts compress the porous ice instead of throwing ejecta blankets, creating bizarre deep 'sponge' holes.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "proteus", "Proteus (Neptune VIII)", "Planetary Moons", "Largest irregular boxy moon", "Neptune", "minor",
            210.0, 2.9, 1.30, 26.93, 0.0, 0.096, "51 K",
            117647.0, 0.0005, 0.52, 0.0, 0.0, 1.1223,
            "Dark Ice-Rock Polyhedron",
            (("Water Ice", 55.0, (132, 186, 228)), ("Dark Carbonaceous Rock", 45.0, (112, 112, 118))),
            "420 km dark boxy polyhedron sitting right at the hydrostatic-equilibrium limit — largest non-spherical moon in the entire Solar System, scarred by the huge 255 km Pharos crater.",
            "NASA Voyager 2 (1989 discovery — missed from Earth despite being larger than Nereid because it hides in Neptune's glare).",
            (
                "Right on the mass threshold where self-gravity starts pulling rocky-icy worlds into spheres.",
                "Its giant Pharos crater nearly shattered the entire moon.",
            ),
            "Illustrative shape, not a measured model.",
        ),
        AtlasBody(
            "nereid", "Nereid (Neptune II)", "Planetary Moons", "Extreme-eccentricity outer moon", "Neptune", "minor",
            178.5, 2.06, 1.5, 11.59, 0.0, 0.24, "50 K",
            5513818.0, 0.7507, 7.09, 326.0, 290.0, 360.136,
            "Icy Outer Neptunian Moon",
            (("Water Ice", 60.0, (142, 202, 242)), ("Silicate Rock", 40.0, (144, 142, 146))),
            "357 km icy moon flung onto the MOST ECCENTRIC orbit of any large moon in the Solar System (e = 0.751) during Triton's violent capture by Neptune.",
            "Discovered 1949 (Gerard Kuiper); imaged from afar by Voyager 2 (1989).",
            (
                "Distance from Neptune swings wildly from 1.37 million km to 9.65 million km over its 360-day orbit (e = 0.751).",
                "Its wild orbit is forensic evidence of the chaotic disruption caused when Neptune captured retrograde Triton from the Kuiper Belt.",
            ),
            "Illustrative shape, not a measured model.",
        ),
    ]
    # Normalize Dwarf Planets & Asteroids/Comets categories cleanly so every body sits in an intuitive filter!
    remapped: list[AtlasBody] = []
    for b in bodies:
        cat = b.category
        if cat == "Dwarf Planets":
            cat = "Dwarf Planets & TNOs"
        elif b.key == "67p":
            cat = "Comets"
        elif cat == "Asteroids & Comets":
            cat = "Asteroids & NEOs"
        if cat != b.category:
            from dataclasses import replace
            b = replace(b, category=cat)
        remapped.append(b)
    return remapped


ATLAS_BODIES: list[AtlasBody] = _build_catalog()
ATLAS_BY_KEY: dict[str, AtlasBody] = {b.key: b for b in ATLAS_BODIES}
# Designation that identifies a minor body at JPL (number, or provisional or comet designation).
JPL_ID = {
    "ceres": "1", "pluto": "134340", "67p": "67P", "bennu": "101955", "ryugu": "162173", "didymos": "65803",
    "dimorphos": "65803", "itokawa": "25143", "eros": "433", "vesta": "4", "psyche": "16", "lutetia": "21", "steins": "2867",
    "kleopatra": "216", "toutatis": "4179", "geographos": "1620", "golevka": "6489", "mithra": "4486", "castalia": "4769",
    "apophis": "99942", "kamo'oalewa": "469219", "1998 ky26": "1998 KY26", "2008 ev5": "341843", "2000 sg344": "2000 SG344",
    "halley": "1P", "tempel1": "9P", "wild2": "81P", "hartley2": "103P", "borrelly": "19P", "wirtanen": "46P", "oterma": "39P",
    "giacobini_zinner": "21P", "halebopp": "C/1995 O1", "neowise": "C/2020 F3", "eurybates": "3548", "polymele": "15094",
    "leucus": "11351", "orus": "21900", "patroclus": "617", "hektor": "624", "achilles": "588", "2010_tk7": "2010 TK7",
    "2020_xl5": "2020 XL5", "cruithne": "3753", "eureka": "5261", "2001_qr322": "2001 QR322", "chariklo": "10199",
    "chiron": "2060", "pholus": "5145", "nessus": "7066", "29p": "29P", "arrokoth": "486958", "eris": "136199",
    "haumea": "136108", "makemake": "136472", "sedna": "90377", "quaoar": "50000", "oumuamua": "1I", "borisov": "2I",
    "3i_atlas": "3I",
}
ATLAS_CATEGORIES = [
    "All bodies",
    "Sun & Planets",
    "Dwarf Planets & TNOs",
    "Planetary Moons",
    "Asteroids & NEOs",
    "Comets",
    "Trojans & Co-Orbitals",
    "Centaurs",
    "Interstellar Objects",
]


def _kepler_orbit_points(a: float, e: float, inc_deg: float, raan_deg: float, argp_deg: float, n: int = 240):
    """Sample 3D conic orbit coordinates in parent-centered inertial frame (supports BOTH elliptic e < 1 AND hyperbolic e >= 1)."""
    if e >= 1.0:
        # Hyperbolic orbit: a < 0 (or take |a|), p = |a| * (e^2 - 1), q = |a| * (e - 1)
        a_abs = abs(float(a))
        p = a_abs * (e * e - 1.0)
        q = a_abs * (e - 1.0)
        r_cap = max(8.0, min(14.0, 7.0 * q))
        cos_lim = (p / max(r_cap, q * 1.1) - 1.0) / e
        cos_lim = max(-1.0 / e + 1e-3, min(0.99, cos_lim))
        nu_max = math.acos(max(-0.999, min(0.999, cos_lim)))
        nu = np.linspace(-nu_max, nu_max, n)
        r = p / (1.0 + e * np.cos(nu))
    else:
        nu = np.linspace(0.0, 2.0 * math.pi, n)
        p = a * (1.0 - e * e)
        r = p / (1.0 + e * np.cos(nu))
    x_p = r * np.cos(nu)
    y_p = r * np.sin(nu)
    ci, si = math.cos(math.radians(inc_deg)), math.sin(math.radians(inc_deg))
    cO, sO = math.cos(math.radians(raan_deg)), math.sin(math.radians(raan_deg))
    cw, sw = math.cos(math.radians(argp_deg)), math.sin(math.radians(argp_deg))
    Px = cO * cw - sO * sw * ci
    Py = sO * cw + cO * sw * ci
    Pz = sw * si
    Qx = -cO * sw - sO * cw * ci
    Qy = -sO * sw + cO * cw * ci
    Qz = cw * si
    X = x_p * Px + y_p * Qx
    Y = x_p * Py + y_p * Qy
    Z = x_p * Pz + y_p * Qz
    return np.column_stack([X, Y, Z]), nu, r
