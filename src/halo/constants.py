"""Physical constants (km, s, kg) and three-body system presets.

GM values follow DE440 (gm_de440.tpc); radii follow the IAU 2015 report
(pck00011.tpc). When SPICE kernels are loaded, `halo.spice.gm()` and
`halo.spice.radius()` read the kernel pool instead.
"""
from __future__ import annotations

DAY = 86400.0
JULIAN_YEAR = 365.25 * DAY
AU = 149597870.700          # km (IAU 2012)
G0 = 9.80665e-3             # km/s^2
C_LIGHT = 299792.458        # km/s (exact, SI)
P_SUN_1AU = 4.560e-6        # N/m^2 (nominal solar radiation pressure at 1 AU; 1367 W/m^2 / c)
SRP_FLUX_1AU = 4.560e-9 * AU * AU  # km^3/s^2 per (m^2/kg) -> multiply by Cr * A/m

# Geometric flattening (a - b) / a (WGS-84 for Earth, IAU 2015 for others)
FLATTENING = {
    "EARTH": 1.0 / 298.257223563,
    "MOON": 0.0012,
    "MARS": 0.00589,
    "VENUS": 0.0,
    "MERCURY": 0.0009,
    "JUPITER": 0.06487,
    "SATURN": 0.09796,
    "URANUS": 0.02293,
    "NEPTUNE": 0.01708,
}

GM = {  # km^3/s^2
    "SUN": 132712440041.279419,
    "MERCURY": 22031.868551,
    "VENUS": 324858.592000,
    "EARTH": 398600.435507,
    "MOON": 4902.800118,
    "EARTH_BARYCENTER": 403503.235625,
    "MARS": 42828.375816,
    "MARS_BARYCENTER": 42828.375816,
    "JUPITER": 126686531.900,
    "JUPITER_BARYCENTER": 126712764.100,
    "SATURN": 37931206.234,
    "SATURN_BARYCENTER": 37940584.841800,
    "URANUS": 5793951.256,
    "URANUS_BARYCENTER": 5794556.400,
    "NEPTUNE": 6835099.97,
    "NEPTUNE_BARYCENTER": 6836527.100580,
    "IO": 5959.916,
    "EUROPA": 3202.739,
    "GANYMEDE": 9887.834,
    "CALLISTO": 7179.289,
    "TITAN": 8978.1382,
    "ENCELADUS": 7.2027,
    "DIONE": 73.1162,
    "TRITON": 1428.495463,
    "PLUTO": 869.339038,
    "CHARON": 105.879989,
}

def gm_of_system(body: str) -> float:
    """GM of what sits at the position Halo uses for `body`: for Mars and the giant planets that is the barycentre of the
    planet and its moons, so their mass is included."""
    b = body.upper()
    return GM[b] if b == "EARTH" else GM.get(f"{b}_BARYCENTER", GM[b])


RADIUS = {  # mean equatorial radius, km
    "SUN": 695700.0, "MERCURY": 2440.53, "VENUS": 6051.8, "EARTH": 6378.1366,
    "MOON": 1737.4, "MARS": 3396.19, "JUPITER": 71492.0, "SATURN": 60268.0,
    "URANUS": 25559.0, "NEPTUNE": 24764.0, "IO": 1821.49, "EUROPA": 1560.8,
    "GANYMEDE": 2631.2, "CALLISTO": 2410.3, "TITAN": 2575.0, "ENCELADUS": 252.1, "DIONE": 561.4,
    "TRITON": 1352.6, "PLUTO": 1188.3, "CHARON": 606.0,
}

# Minimum flyby altitude used as the default safe radius = RADIUS * SAFE_FACTOR
SAFE_FACTOR = {"MERCURY": 1.1, "VENUS": 1.05, "EARTH": 1.05, "MARS": 1.1,
               "JUPITER": 9.0, "SATURN": 1.1, "URANUS": 1.1, "NEPTUNE": 1.1}

# Mean semi-major axes (km) for planetary systems; used for CR3BP presets
SMA = {"MERCURY": 57909227.0, "VENUS": 108209475.0, "EARTH": 149598023.0,
       "MARS": 227943824.0, "JUPITER": 778340821.0, "SATURN": 1426666422.0,
       "URANUS": 2870658186.0, "NEPTUNE": 4498396441.0, "MOON": 384400.0,
       "IO": 421800.0, "EUROPA": 671100.0, "GANYMEDE": 1070400.0, "CALLISTO": 1882700.0,
       "TITAN": 1221870.0, "ENCELADUS": 238020.0,
       "TRITON": 354759.0, "CHARON": 19596.0}

# CR3BP systems. Earth-Moon uses the values of the JPL Three-Body Periodic
# Orbits catalogue so that catalogue states can be compared digit for digit.
CR3BP_SYSTEMS = {
    "earth-moon": dict(mu=1.215058560962404e-2, lstar=389703.264829278, tstar=382981.289129055,
                       primaries=("EARTH", "MOON")),
}

# Mean sidereal month [days of 86400 s] (K. F. Wakker, Fundamentals of Astrodynamics, TU Delft (2015), p. 257)
SIDEREAL_MONTH = 27.321661

# Bicircular problem, Earth-Moon rotating frame (Simo et al. 1995 values)
BCP_EARTH_MOON = dict(ms=328900.5614, a_s=388.811143, omega_s=-0.925195985520347)

# Mean orbital eccentricities of the secondary about the primary (JPL Horizons / NASA Fact Sheets)
SYSTEM_ECCENTRICITY = {
    "earth-moon": 0.05490,
    "sun-mercury": 0.20563,
    "sun-venus": 0.00677,
    "sun-earth": 0.01671,
    "sun-mars": 0.09341,
    "sun-jupiter": 0.04849,
    "sun-saturn": 0.05555,
    "sun-uranus": 0.04717,
    "sun-neptune": 0.00859,
    "jupiter-io": 0.0041,
    "jupiter-europa": 0.0094,
    "jupiter-ganymede": 0.0013,
    "jupiter-callisto": 0.0074,
    "saturn-titan": 0.0288,
    "saturn-enceladus": 0.0047,
    "neptune-triton": 0.000016,
    "pluto-charon": 0.0002,
}
