"""Rockets: published payload against launch energy, fairing size, and which can launch a given spacecraft.

Every payload figure is a published one, with its source in the entry. Between
two published energies the payload is interpolated linearly; beyond the last
one there is no figure and none is invented. At lower energies than the first
published one, that value is used: it is a lower bound.

The documents do not define payload in the same way (with or without the
adapter, with different reserves), so differences of a few percent between
rockets mean nothing. A real offer comes from the launch provider. The fairing
sizes are rounded and only meant for a first check.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import constants as C

MU_EARTH, R_EARTH = C.GM["EARTH"], C.RADIUS["EARTH"]


@dataclass(frozen=True)
class LaunchSite:
    name: str
    lat_deg: float
    lon_deg: float
    country: str
    note: str = ""


LAUNCH_SITES: dict[str, LaunchSite] = {
    "Cape Canaveral (CCSFS)": LaunchSite("Cape Canaveral (CCSFS)", 28.5, -80.6, "USA", "Eastward & interplanetary"),
    "Kourou (CSG)": LaunchSite("Kourou (CSG)", 5.2, -52.8, "French Guiana", "Equatorial advantage (GTO/escape)"),
    "Vandenberg (VSFB)": LaunchSite("Vandenberg (VSFB)", 34.7, -120.6, "USA", "Polar & SSO"),
    "Starbase (Boca Chica)": LaunchSite("Starbase (Boca Chica)", 26.0, -97.2, "USA", "Starship test/orbital pad"),
    "Mahia (LC-1)": LaunchSite("Mahia (LC-1)", -39.3, 177.9, "New Zealand", "Wide azimuth range (Electron)"),
    "Wallops (MARS)": LaunchSite("Wallops (MARS)", 37.8, -75.5, "USA", "Mid-inclination / lunar"),
    "Tanegashima": LaunchSite("Tanegashima", 30.4, 131.0, "Japan", "H3 pad"),
    "Sriharikota (SDSC)": LaunchSite("Sriharikota (SDSC)", 13.7, 80.2, "India", "ISRO pad"),
}

def hohmann_c3(a_au):
    """Launch energy [km²/s²] of the Hohmann transfer from the Earth's orbit to a circular orbit of radius a_au."""
    v = math.sqrt(C.GM["SUN"] / C.AU)
    return (v * (math.sqrt(2.0 * a_au / (1.0 + a_au)) - 1.0)) ** 2


# destination -> (C3 [km²/s²], how it is obtained)
DESTINATION_C3: dict[str, tuple[float, str]] = {
    "Low Earth orbit, 400 km": (-MU_EARTH / (R_EARTH + 400.0), "Circular orbit"),
    "Geostationary transfer orbit": (-2.0 * MU_EARTH / (2 * R_EARTH + 250.0 + 35786.0), "Ellipse from 250 km to the geostationary altitude"),
    "Moon": (-2.0, "Direct transfer in about four days"),
    "Earth escape": (0.0, "Parabola; the transfers to the Sun–Earth L1 and L2 points need slightly less"),
}
DESTINATION_C3 |= {name: (hohmann_c3(a), "Hohmann transfer between circular coplanar orbits; real dates need more or less, see Interplanetary")
                   for name, a in (("Venus", 0.7233), ("Mars", 1.5237), ("Ceres", 2.766), ("Jupiter", 5.203), ("Saturn", 9.537))}

LEO_C3 = -55.0                                # payloads "to low Earth orbit" are used up to this energy
GTO_C3 = -16.0


@dataclass(frozen=True)
class LaunchVehicleSpec:
    name: str
    provider: str
    status: str                               # Operational, Sold out, Retired or In development
    curve: tuple[tuple[float, float], ...]    # published (C3 [km²/s²], payload [kg]), increasing C3
    leo_kg: float | None
    gto_kg: float | None
    fairing_diam_m: float                     # usable diameter
    fairing_cyl_h_m: float                    # height of the cylindrical part
    fairing_total_h_m: float                  # height including the cone
    height_m: float
    stages: int
    propellants: str
    default_site: str
    color: tuple[int, int, int]
    source: str
    url: str
    source_short: str
    notes: str = ""

    @property
    def c3_km2s2(self):
        return tuple(c for c, _ in self.curve)

    @property
    def mass_kg(self):
        return tuple(m for _, m in self.curve)

    def payload(self, c3: float) -> tuple[float, str]:
        """(payload [kg], remark) at `c3` [km²/s²]; nan with the reason when nothing is published."""
        if c3 <= LEO_C3 and self.leo_kg:
            return float(self.leo_kg), "to low Earth orbit"
        first = self.curve[0][0] if self.curve else math.inf
        if c3 <= GTO_C3 and self.gto_kg and c3 < first:
            return float(self.gto_kg), "to geostationary transfer orbit"
        if not self.curve:
            return math.nan, "no figure for this energy"
        if c3 > self.curve[-1][0] + 1e-9:
            return math.nan, f"nothing published above C3 = {self.curve[-1][0]:g}"
        if c3 < first:
            return float(self.curve[0][1]), f"at least: value for C3 = {first:g}"
        return float(np.interp(c3, self.c3_km2s2, self.mass_kg)), ""

    def payload_at_c3(self, c3: float) -> float:
        return self.payload(c3)[0]

    def fairing_radius_at_z(self, z_m: float) -> float:
        """Usable inner radius [m] at height ``z_m`` above payload attach fitting."""
        if z_m < 0.0 or z_m > self.fairing_total_h_m:
            return 0.0
        r0 = 0.5 * self.fairing_diam_m
        if z_m <= self.fairing_cyl_h_m:
            return r0
        cone_h = max(self.fairing_total_h_m - self.fairing_cyl_h_m, 1e-3)
        t = (z_m - self.fairing_cyl_h_m) / cone_h
        # Tangent-ogive-like smooth taper to ~0.18 * r0 tip cap
        return float(r0 * (1.0 - 0.82 * (t ** 1.35)))

    def fairing_fits(self, sc_diam_m: float, sc_height_m: float) -> tuple[bool, float]:
        """Check whether a stowed cylinder ``(sc_diam_m, sc_height_m)`` fits.

        Returns ``(fits, min_radial_or_axial_clearance_m)``.
        """
        ax_clear = self.fairing_total_h_m - sc_height_m
        if sc_height_m <= 0 or ax_clear < 0:
            return False, float(ax_clear)
        zs = np.linspace(0.0, sc_height_m, 25)
        r_req = 0.5 * sc_diam_m
        min_rad = min(self.fairing_radius_at_z(float(z)) - r_req for z in zs)
        clear = min(min_rad, ax_clear)
        return (clear >= 0.0), float(clear)


LSP = ("Bedell, Launch Vehicle Market and Future State, NASA Launch Services Program, 2021, slide 9",
       "https://www.nationalacademies.org/cdn/materials/9fba0b9e-71c1-41b1-bf6d-7fe23f7c54b2")
GIR = "Girija, Launch Vehicle High-Energy Performance Dataset, arXiv:2310.05994, 2023"
CAPE, CSG = "Cape Canaveral (CCSFS)", "Kourou (CSG)"
F5 = (4.6, 6.7, 11.4)                         # Falcon fairing

_SPECS: list[LaunchVehicleSpec] = [
    LaunchVehicleSpec(
        "Electron", "Rocket Lab", "Operational", (), 300, None, 1.07, 1.15, 1.9, 18.0, 2, "RP-1 / LOX", "Mahia (LC-1)", (165, 180, 205),
        "Electron Payload User's Guide 7.0, Rocket Lab, 2022, p. 35",
        "https://rocketlabusa.com/assets/Electron-Payload-User-Guide-7.0-v6.pdf", "Rocket Lab 2022",
        "Launched CAPSTONE to the Moon in 2022 with a Photon stage; no payload table for escape is published."),
    LaunchVehicleSpec(
        "Vega C", "Avio", "Operational", (), 2250, None, 3.0, 3.4, 6.9, 35.0, 4, "Solid / UDMH-NTO", CSG, (110, 210, 210),
        "Vega-C User's Manual, issue 0, Arianespace, 2018, Table 2.4.2.a (500 km, 88°)",
        "https://ariane.group/app/uploads/sites/4/2024/10/Vega-C-users-manual-Issue-0-Revision-0.pdf", "Arianespace 2018"),
    LaunchVehicleSpec(
        "Falcon 9 (booster recovered)", "SpaceX", "Operational", ((0, 3310), (10, 2220)), None, None, *F5, 70.0, 2, "RP-1 / LOX", CAPE,
        (90, 216, 255), *LSP, "NASA LSP 2021", "The source gives no value at C3 = 20 or more."),
    LaunchVehicleSpec(
        "Falcon 9", "SpaceX", "Operational", (), 22800, 8300, *F5, 70.0, 2, "RP-1 / LOX", CAPE, (52, 148, 245),
        "SpaceX web page, read on 22 December 2026", "https://www.spacex.com/vehicles/falcon-9/", "SpaceX 2026",
        "The page also gives 4,020 kg to Mars, without the launch energy."),
    LaunchVehicleSpec(
        "Falcon Heavy (boosters recovered)", "SpaceX", "Operational", ((0, 6690), (10, 5130), (20, 3845), (40, 1805), (55, 660)),
        None, None, *F5, 70.0, 2, "RP-1 / LOX", CAPE, (68, 208, 123), *LSP, "NASA LSP 2021"),
    LaunchVehicleSpec(
        "Falcon Heavy", "SpaceX", "Operational",
        ((0, 15010), (10, 12345), (20, 10115), (40, 6640), (55, 4690), (60, 4099), (70, 3080), (80, 2233), (90, 1467), (100, 731)),
        63800, 26700, *F5, 70.0, 2, "RP-1 / LOX", CAPE, (38, 182, 110), LSP[0] + "; above C3 = 55: " + GIR + ". Low orbits: SpaceX web page",
        LSP[1], "NASA LSP 2021"),
    LaunchVehicleSpec(
        "Falcon Heavy with Star 48 stage", "SpaceX", "Operational",
        ((1, 12187), (10, 10586), (20, 9022), (30, 7641), (40, 6445), (50, 5430), (60, 4536), (70, 3777), (80, 3149), (90, 2609), (100, 2196)),
        None, None, *F5, 70.0, 3, "RP-1 / LOX, solid", CAPE, (30, 150, 130), GIR, "https://arxiv.org/abs/2310.05994", "Girija 2023",
        "A solid upper stage takes over at high energies: more payload than the plain rocket from about C3 = 45."),
    LaunchVehicleSpec(
        "Vulcan VC2", "ULA", "Operational", ((-2, 6200), (0, 5900), (10, 4700), (20, 3700), (40, 1900), (55, 900)), 19000, 8300,
        4.57, 6.2, 13.0, 61.6, 2, "CH4/LOX + LH2/LOX, 2 solid boosters", CAPE, (255, 195, 95),
        LSP[0] + "; C3 = −2 and GTO: Vulcan User's Guide, ULA, 2023, p. 2-7", LSP[1], "NASA LSP 2021"),
    LaunchVehicleSpec(
        "Vulcan VC4", "ULA", "Operational", ((-2, 9100), (20, 6000)), 24600, 11600,
        4.57, 6.2, 13.0, 61.6, 2, "CH4/LOX + LH2/LOX, 4 solid boosters", CAPE, (250, 178, 78),
        "Vulcan Launch Systems User's Guide, ULA, 2023, pp. 2-7 and 2-8",
        "https://www.ulalaunch.com/docs/default-source/rockets/2023_vulcan_user_guide.pdf", "ULA 2023"),
    LaunchVehicleSpec(
        "Vulcan VC6", "ULA", "Operational",
        ((-2, 11300), (0, 10800), (10, 9100), (20, 7600), (40, 5100), (55, 3600), (60, 3158), (70, 2380), (80, 1653), (90, 984), (100, 388)),
        27200, 14400, 4.57, 11.7, 18.5, 67.3, 2, "CH4/LOX + LH2/LOX, 6 solid boosters", CAPE, (245, 160, 60),
        LSP[0] + "; C3 = −2 and GTO: Vulcan User's Guide, ULA, 2023; above C3 = 55: " + GIR, LSP[1], "NASA LSP 2021"),
    LaunchVehicleSpec(
        "Ariane 62", "ArianeGroup", "Operational", ((-1.93, 3500), (-0.53, 3300), (1, 3236), (5.29, 2688), (6.76, 2558), (9, 2383)), 10000, 4500,
        4.57, 6.3, 12.2, 56.0, 2, "LH2 / LOX, 2 solid boosters", CSG, (95, 165, 255),
        "ESA, M7/F2 Call Technical Annex, 2021, Table 1; low orbit: Ariane 6 User's Manual, issue 2, 2021",
        "https://cosmos.esa.int/documents/7423467/7423486/M7andF2_call_technical_annex_211211_final.pdf", "ESA 2021",
        "Values for departure declinations of −1° to −4°, with the adapter; other declinations cost payload."),
    LaunchVehicleSpec(
        "Ariane 64", "ArianeGroup", "Operational", ((-1.93, 8600), (-0.53, 8000), (6.25, 6900)), 20000, 11500,
        4.57, 11.2, 17.1, 63.0, 2, "LH2 / LOX, 4 solid boosters", CSG, (72, 132, 235),
        "Ariane 6 User's Manual, issue 2, Arianespace, 2021, pp. 2-7 to 2-11",
        "https://ariane.group/app/uploads/sites/4/2024/10/Mua-6_Issue-2_Revision-0_March-2021.pdf", "Arianespace 2021",
        "The manual gives a single escape energy, v∞ = 2.5 km/s."),
    LaunchVehicleSpec(
        "H3", "MHI / JAXA", "Operational", (), None, 6500, 4.6, 6.2, 12.6, 63.0, 2, "LH2 / LOX, solid boosters", "Tanegashima", (255, 130, 160),
        "Mitsubishi Heavy Industries web page", "https://www.mhi.com/business/products-services/space-defense/launch-service/launch-vehicles",
        "MHI", "6.5 t to a transfer orbit 1.5 km/s short of geostationary; no escape figures are published."),
    LaunchVehicleSpec(
        "New Glenn", "Blue Origin", "Operational", ((0, 7100), (10, 4900), (20, 2300)), 45000, 13000,
        6.35, 12.2, 19.6, 98.0, 2, "CH4/LOX + LH2/LOX", CAPE, (120, 215, 140), LSP[0] + ". Low orbits: Blue Origin web page", LSP[1], "NASA LSP 2021",
        "Booster recovered. The source calls its figures conservative."),
    LaunchVehicleSpec(
        "SLS Block 1", "NASA", "Operational",
        ((-0.99, 27200), (0, 26600), (10, 21800), (20, 17900), (30, 14800), (40, 12300), (50, 10200), (60, 8400), (70, 6900), (80, 5600),
         (90, 4500), (100, 3600), (110, 2700), (120, 2000), (130, 1400), (140, 800)), None, None,
        7.6, 10.0, 19.0, 98.0, 2, "LH2 / LOX, 2 solid boosters", CAPE, (255, 112, 102),
        "SLS Mission Planner's Guide, NASA ESD 30000 rev. A, 2018, Table 4-1", "https://ntrs.nasa.gov/citations/20170005323", "NASA 2018",
        "Built for the Artemis flights with crew; not on the market."),
    LaunchVehicleSpec(
        "Neutron", "Rocket Lab", "In development", (), 13000, None, 4.5, 4.5, 9.0, 43.0, 2, "CH4 / LOX", "Wallops (MARS)", (195, 150, 255),
        "Rocket Lab web page, read on 22 December 2026", "https://rocketlabcorp.com/launch/neutron/", "Rocket Lab 2026",
        "The page also gives 1,500 kg to Mars or Venus, without the launch energy."),
    LaunchVehicleSpec(
        "Starship", "SpaceX", "In development", (), 100000, 21000, 8.0, 12.0, 17.2, 121.0, 2, "CH4 / LOX", "Starbase (Boca Chica)", (225, 232, 245),
        "Starship Users Guide 1.0, SpaceX, 2020, p. 5", "https://spacex.relayto.com/e/starship-users-guide-37uiuuepbks0x", "SpaceX 2020",
        "Single launch, both stages recovered. Beyond these orbits it needs refuelling in orbit; no figures by launch energy."),
    LaunchVehicleSpec(
        "Atlas V 401", "ULA", "Sold out", ((0, 3035), (10, 2425), (20, 1880), (40, 985), (55, 490)), 9797, 4750,
        3.75, 5.3, 10.2, 57.3, 2, "RP-1/LOX + LH2/LOX", CAPE, (200, 170, 130),
        LSP[0] + ". Low orbits: Atlas V User's Guide, ULA, 2010, Table 2.6-1", LSP[1], "NASA LSP 2021", "Launched MRO, LRO, MAVEN and InSight."),
    LaunchVehicleSpec(
        "Atlas V 551", "ULA", "Sold out", ((0, 6105), (10, 5060), (20, 4140), (40, 2670), (55, 1910), (60, 1660), (70, 1238), (80, 860), (90, 535), (100, 232)),
        18814, 8900, 4.57, 7.6, 12.9, 62.2, 2, "RP-1/LOX + LH2/LOX, 5 solid boosters", CAPE, (215, 150, 95),
        LSP[0] + "; above C3 = 55: " + GIR + ". Low orbits: Atlas V User's Guide, ULA, 2010", LSP[1], "NASA LSP 2021",
        "Launched New Horizons (with a Star 48 stage) and Juno."),
    LaunchVehicleSpec(
        "Delta IV Heavy", "ULA", "Retired", ((0, 10185), (10, 8460), (20, 6995), (40, 4700), (55, 3395), (60.72, 2957), (72.98, 2140), (84.81, 1460), (96.46, 876)),
        28790, 14220, 4.57, 9.0, 16.5, 71.6, 2, "LH2 / LOX", CAPE, (235, 140, 70),
        LSP[0] + "; above C3 = 55: " + GIR + ". Low orbits: Delta IV User's Guide, ULA, 2013, Fig. 2-9", LSP[1], "NASA LSP 2021",
        "Launched Parker Solar Probe in 2018 with a Star 48 stage."),
    LaunchVehicleSpec(
        "Ariane 5 ECA", "Arianespace", "Retired", ((0.25, 6191), (1, 6059), (2.25, 5844), (4, 5549), (6.25, 5180), (9, 4744), (12.25, 4251), (16, 3714)),
        None, 9500, 4.57, 9.7, 15.6, 53.0, 2, "LH2 / LOX, 2 solid boosters", CSG, (150, 185, 235),
        "ESA, M5 Call Technical Annex, 2016, Table 6 (departure in the equator plane)",
        "https://www.cosmos.esa.int/documents/960972/961021/Call+for+M5+Annex.pdf/41250c38-3d9b-44f6-8eaa-5c73b9668237", "ESA 2016", "Launched BepiColombo, Webb and JUICE; Rosetta flew on the earlier G+ version."),
    LaunchVehicleSpec(
        "Soyuz-Fregat (Kourou)", "Arianespace", "Retired",
        ((1, 2121), (2, 2064), (4, 1948), (6, 1851), (8, 1754), (10, 1662), (12, 1576), (14, 1491), (16, 1403), (18, 1327), (20, 1251), (22, 1174), (25, 1061)),
        None, 3250, 3.8, 5.1, 9.5, 46.2, 4, "RP-1 / LOX", CSG, (170, 200, 150),
        "Soyuz CSG User's Manual, issue 2, Arianespace, 2018, Fig. 2.4.5a (read from the plot, ±15 kg)",
        "https://sky-brokers.com/wp-content/uploads/2025/04/Soyuz-Users-Manual-2018.pdf", "Arianespace 2018", "Launched Gaia."),
    LaunchVehicleSpec(
        "Titan IIIE–Centaur", "NASA", "Retired",
        ((-20, 7650), (-10, 6446), (-2, 5590), (0, 5395), (10, 4500), (20, 3629), (30, 3099), (40, 2584), (50, 2052), (60, 1669), (70, 1330), (80, 1047), (90, 775), (100, 528)),
        15422, 7031, 3.8, 8.0, 14.0, 48.8, 4, "UDMH/N2O4 + LH2/LOX, 2 solid boosters", CAPE, (205, 205, 160),
        "Titan/Centaur, NASA's Newest Launch Vehicle, NASA TM X-68249, 1973, Fig. 13 (read from the plot, ±5 %)",
        "https://ntrs.nasa.gov/citations/19730016150", "NASA 1973", "Launched Viking, Helios and, with a further solid stage, Voyager."),
    LaunchVehicleSpec(
        "Space Shuttle with IUS stage", "NASA", "Retired",
        ((1, 4561), (5, 4085), (10, 3543), (15, 3063), (20, 2655), (25, 2309), (30, 1984), (35, 1708), (40, 1473), (45, 1257), (50, 1071), (55, 914)),
        None, None, 4.6, 18.3, 18.3, 56.1, 4, "LH2/LOX, solid", CAPE, (255, 146, 72),
        "IUS User's Guide, Boeing, 1984, Fig. 3-14 (read from the plot, ±45 kg)",
        "https://ibiblio.org/apollo/Shuttle/IUS%20Users%20Guide%201984.pdf", "Boeing 1984", "Launched Magellan, Galileo and Ulysses (the last with one more stage)."),
    LaunchVehicleSpec(
        "Saturn V", "NASA", "Retired",
        ((-40, 82551), (-20, 60199), (-10, 52204), (-2, 46152), (0, 44942), (10, 38675), (20, 33302), (30, 28504), (40, 24367), (50, 20656), (60, 17327),
         (70, 14441), (80, 11910), (90, 9706), (100, 7658), (110, 5916)), 129248, None,
        6.6, 12.0, 22.0, 110.6, 3, "RP-1/LOX + LH2/LOX", CAPE, (236, 240, 248),
        "Launch Vehicle Estimating Factors, NASA OSSA, 1971, Fig. IV-A-2 (read from the plot, ±3 %); low orbit: NASA SP-4012, vol. III",
        "https://ntrs.nasa.gov/citations/20190002235", "NASA 1971", "Launched the Apollo flights to the Moon and Skylab."),
]
LAUNCH_VEHICLE_SPECS: dict[str, LaunchVehicleSpec] = {s.name: s for s in _SPECS}


def rank_vehicles(c3_km2s2: float, wet_mass_kg: float, *, sc_diam_m: float = 2.0, sc_height_m: float = 3.0, status=None) -> list[dict]:
    """The rockets for a launch energy, a launch mass and a stowed size: first those that can launch it, the
    tightest fit first; then the others. `status`: only rockets with one of these states."""
    rows = []
    for spec in _SPECS:
        if status and spec.status not in status:
            continue
        cap, why = spec.payload(c3_km2s2)
        fits, clear = spec.fairing_fits(sc_diam_m, sc_height_m)
        margin = cap - wet_mass_kg
        rows.append(dict(spec=spec, name=spec.name, capacity_kg=cap, why=why, margin_kg=margin, margin_pct=100.0 * margin / wet_mass_kg,
                         fits_fairing=fits, clearance_m=clear, qualifies=bool(margin >= 0.0 and fits)))
    known = lambda r: math.isfinite(r["capacity_kg"])           # noqa: E731
    rows.sort(key=lambda r: (0, r["margin_kg"]) if r["qualifies"] else (1, -r["margin_kg"]) if known(r) else (2, 0.0))
    return rows
