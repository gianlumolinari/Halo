"""When a launch site lies in the plane of an orbit, in which direction to launch, and what the climb looks like.

`compute_launch_windows` finds the times at which the Earth carries the site through the plane of the target orbit, the
azimuth of the orbit there, and the cost of the plane change when the site never reaches the plane.

`illustrate_ascent` draws a climb from the pad into that plane for the 3D view. It is an illustration: a smooth curve
between the pad and the orbit, with assumed times for the stages. It gives no speeds, loads or payloads. After the
insertion the path is the Kepler orbit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import constants as C
from .time import Epoch

OMEGA_EARTH = 7.2921150e-5  # rad/s (WGS-84)
R_EARTH = C.RADIUS["EARTH"]  # 6378.1366 km
MU_EARTH = C.GM["EARTH"]     # 398600.435507 km^3/s^2
SIDEREAL_DAY_S = 86164.0905  # s


@dataclass(frozen=True)
class LaunchSite:
    name: str
    lat_deg: float
    lon_deg: float
    alt_km: float
    az_range_deg: tuple[float, float]
    country: str


LAUNCH_SITES: dict[str, LaunchSite] = {
    "Kennedy Space Center / LC-39A (USA)": LaunchSite(
        "Kennedy Space Center / LC-39A (USA)", 28.6083, -80.6041, 0.005, (35.0, 120.0), "USA",
    ),
    "Guiana Space Centre / Kourou ELA-4 (FR)": LaunchSite(
        "Guiana Space Centre / Kourou ELA-4 (FR)", 5.2360, -52.7686, 0.015, (0.0, 93.0), "France / ESA",
    ),
    "Vandenberg SFB / SLC-4E (USA)": LaunchSite(
        "Vandenberg SFB / SLC-4E (USA)", 34.6321, -120.6106, 0.110, (140.0, 205.0), "USA",
    ),
    "Starbase Boca Chica / OLP-A (USA)": LaunchSite(
        "Starbase Boca Chica / OLP-A (USA)", 25.9972, -97.1566, 0.004, (80.0, 108.0), "USA",
    ),
    "Baikonur Cosmodrome / Site 31 (KZ)": LaunchSite(
        "Baikonur Cosmodrome / Site 31 (KZ)", 45.9960, 63.5640, 0.090, (35.0, 75.0), "Kazakhstan",
    ),
    "Tanegashima Space Center / LA-Y (JP)": LaunchSite(
        "Tanegashima Space Center / LA-Y (JP)", 30.4009, 130.9777, 0.025, (80.0, 140.0), "Japan",
    ),
    "Rocket Lab LC-1 / Mahia (NZ)": LaunchSite(
        "Rocket Lab LC-1 / Mahia (NZ)", -39.2615, 177.8649, 0.104, (105.0, 210.0), "New Zealand",
    ),
    "Satish Dhawan / Sriharikota (IN)": LaunchSite(
        "Satish Dhawan / Sriharikota (IN)", 13.7199, 80.2304, 0.010, (85.0, 145.0), "India",
    ),
    "Wenchang Space Launch Site (CN)": LaunchSite(
        "Wenchang Space Launch Site (CN)", 19.6145, 110.9511, 0.015, (90.0, 175.0), "China",
    ),
    "Wallops Flight Facility / MARS 0A (USA)": LaunchSite(
        "Wallops Flight Facility / MARS 0A (USA)", 37.8337, -75.4882, 0.003, (90.0, 160.0), "USA",
    ),
}

TARGET_ORBIT_PRESETS: dict[str, dict] = {
    "ISS Rendezvous (420 km, 51.6°)":       dict(hp_km=420.0, ha_km=420.0, inc_deg=51.64, raan_deg=115.0),
    "Sun-Synchronous LEO (600 km, 97.8°)":  dict(hp_km=600.0, ha_km=600.0, inc_deg=97.79, raan_deg=75.0),
    "GTO Transfer (200 × 35,786 km, 28.5°)": dict(hp_km=200.0, ha_km=35786.0, inc_deg=28.50, raan_deg=140.0),
    "Lunar TLI / Artemis (200 × 384,400 km, 28.6°)": dict(hp_km=200.0, ha_km=384400.0, inc_deg=28.61, raan_deg=165.0),
    "Equatorial LEO (500 km, 5.2°)":        dict(hp_km=500.0, ha_km=500.0, inc_deg=5.24, raan_deg=90.0),
    "Polar Science Orbit (700 km, 90.0°)":  dict(hp_km=700.0, ha_km=700.0, inc_deg=90.00, raan_deg=45.0),
    "Mars Escape Parking (250 km, 28.5°)":  dict(hp_km=250.0, ha_km=250.0, inc_deg=28.50, raan_deg=210.0),
}


def geocentric_latitude(lat_deg: float) -> float:
    """Latitude of the position vector of a site [deg], from its latitude on the map (WGS-84)."""
    return math.degrees(math.atan((1.0 - 1.0 / 298.257223563) ** 2 * math.tan(math.radians(lat_deg))))


def _site_ecef(lat_rad: float, lon_rad: float, alt_km: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(r_ecef_km, R_ecef_to_enu)`` on a sphere with the radius of the equator."""
    r = R_EARTH + alt_km
    sl, cl = math.sin(lat_rad), math.cos(lat_rad)
    so, co = math.sin(lon_rad), math.cos(lon_rad)
    r_ecef = np.array([r * cl * co, r * cl * so, r * sl])
    east = np.array([-so, co, 0.0])
    north = np.array([-sl * co, -sl * so, cl])
    up = np.array([cl * co, cl * so, sl])
    R_e2enu = np.vstack([east, north, up])
    return r_ecef, R_e2enu


def _rz(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def launch_azimuth(lat_deg: float, inc_deg: float, *, v_orb_kms: float = 7.75,
                   node: str = "ascending") -> dict:
    """Azimuth of the orbit over a site of geocentric latitude `lat_deg`: in inertial axes, sin Az = cos i / cos φ, and
    relative to the turning Earth; the longitude Δλ between the node and the site, sin Δλ = tan φ / tan i; and the
    change of plane at the speed `v_orb_kms` when the latitude is higher than the inclination."""
    phi = math.radians(lat_deg)
    inc = math.radians(np.clip(inc_deg, 0.01, 179.99))
    eff_inc = min(inc, math.pi - inc)
    dogleg_dv_ms = 0.0
    in_plane = eff_inc >= abs(phi) - 1e-6

    if in_plane:
        ratio = float(np.clip(math.cos(inc) / max(math.cos(phi), 1e-9), -1.0, 1.0))
        az_in = math.asin(ratio)  # in [-pi/2, +pi/2]
        if node.lower().startswith("desc"):
            az_in = math.pi - az_in
        az_in = az_in % (2.0 * math.pi)
        if abs(math.cos(inc)) < 1e-9:
            dlam = 0.0
        else:
            dlam_arg = float(np.clip(math.tan(phi) / math.tan(inc), -1.0, 1.0))
            dlam = math.asin(dlam_arg)
    else:
        # Site latitude exceeds target inclination: launch due east (prograde) or west (retro) + dogleg
        prograde = inc <= 0.5 * math.pi
        az_in = 0.5 * math.pi if prograde else 1.5 * math.pi
        dlam = 0.5 * math.pi if (phi >= 0) == prograde else -0.5 * math.pi
        di = abs(phi) - eff_inc
        dogleg_dv_ms = float(2.0 * v_orb_kms * math.sin(0.5 * di) * 1000.0)

    # Earth surface rotational velocity (eastward) at launch site
    v_earth = OMEGA_EARTH * R_EARTH * math.cos(phi)
    vx_rot = v_orb_kms * math.sin(az_in) - v_earth  # East component
    vy_rot = v_orb_kms * math.cos(az_in)            # North component
    az_rot = math.atan2(vx_rot, vy_rot) % (2.0 * math.pi)
    v_rot_req = math.hypot(vx_rot, vy_rot)

    return dict(
        az_inertial_deg=math.degrees(az_in),
        az_rot_deg=math.degrees(az_rot),
        dlam_deg=math.degrees(dlam),
        v_earth_kms=v_earth,
        v_rot_req_kms=v_rot_req,
        dogleg_dv_ms=dogleg_dv_ms,
        in_plane=in_plane,
    )


def compute_launch_windows(
    site_lat_deg: float,
    site_lon_deg: float,
    target_inc_deg: float,
    target_raan_deg: float,
    start_utc: str = "2028-10-01T00:00:00",
    *,
    n_days: int = 5,
    target_hp_km: float = 400.0,
    target_ha_km: float = 400.0,
    az_range_deg: tuple[float, float] | None = None,
) -> list[dict]:
    """Launch times into the plane (inclination, right ascension of the node, J2000 axes): one ascending and one
    descending pass per day. The estimate from spherical trigonometry is corrected with the direction of the site from
    `halo.earth`, until the site lies in the plane; where it never does, the time of the closest approach is given."""
    from scipy.optimize import brentq, minimize_scalar

    from .orbit import Body, station_vectors
    earth = Body.get("EARTH")
    lat = geocentric_latitude(site_lat_deg)
    rp = R_EARTH + float(target_hp_km)
    ra = max(rp, R_EARTH + float(target_ha_km))
    v_orb = math.sqrt(MU_EARTH * (2.0 / rp - 2.0 / (rp + ra)))
    inc, raan = math.radians(np.clip(target_inc_deg, 0.01, 179.99)), math.radians(target_raan_deg)
    h_hat = np.array([math.sin(raan) * math.sin(inc), -math.cos(raan) * math.sin(inc), math.cos(inc)])
    ep0 = Epoch.parse(start_utc)
    et0, gmst0_deg = float(ep0.et), math.degrees(ep0.gmst())

    def out_of_plane(t):                                     # sine of the angle between the site and the plane
        return float(station_vectors(lat, site_lon_deg, 0.0, earth, [et0 + t])[1][0] @ h_hat)

    out: list[dict] = []
    for node in ("ascending", "descending"):
        az = launch_azimuth(lat, target_inc_deg, v_orb_kms=v_orb, node=node)
        lst = target_raan_deg + (az["dlam_deg"] if node == "ascending" else 180.0 - az["dlam_deg"])
        first = ((lst - site_lon_deg - gmst0_deg) % 360.0) / 360.0 * SIDEREAL_DAY_S
        for d in range(int(max(1, n_days))):
            t = first + d * SIDEREAL_DAY_S
            lo, hi = t - 1200.0, t + 1200.0
            if out_of_plane(lo) * out_of_plane(hi) < 0.0:
                t = brentq(out_of_plane, lo, hi, xtol=1e-3)
            else:                                            # near the highest latitude of the orbit, or never in the plane
                t = float(minimize_scalar(lambda q: abs(out_of_plane(q)), bounds=(lo, hi), method="bounded", options=dict(xatol=1e-2)).x)
            ep_win = ep0 + t
            in_corridor = az_range_deg is None or az_range_deg[0] <= az["az_rot_deg"] <= az_range_deg[1]
            out.append(dict(
                utc=ep_win.to_scale("UTC").iso(0, with_scale=False) + " UTC",
                et=float(ep_win.et),
                gmst_deg=float(math.degrees(ep_win.gmst()) % 360.0),
                node=node,
                az_inertial_deg=az["az_inertial_deg"],
                az_rot_deg=az["az_rot_deg"],
                dogleg_dv_ms=az["dogleg_dv_ms"],
                in_plane=az["in_plane"],
                in_corridor=in_corridor,
                v_orb_kms=v_orb,
            ))
    out.sort(key=lambda r: r["et"])
    return out


def _stage_times(vehicle_name: str) -> tuple[float, float, float]:
    """Assumed times [s] of the end of the first stage, the fairing and the insertion, for the kind of rocket."""
    n = vehicle_name.lower()
    for names, times in ((("starship",), (162.0, 210.0, 515.0)), (("sls",), (480.0, 205.0, 535.0)), (("electron",), (152.0, 185.0, 545.0)),
                         (("ariane", "vulcan", "h3"), (135.0, 205.0, 530.0)), (("falcon heavy",), (185.0, 220.0, 520.0))):
        if any(q in n for q in names):
            return times
    return 158.0, 205.0, 525.0


def illustrate_ascent(
    vehicle_name: str,
    site_lat_deg: float,
    site_lon_deg: float,
    site_alt_km: float,
    launch_utc: str,
    target_hp_km: float,
    target_ha_km: float,
    target_inc_deg: float,
    target_raan_deg: float,
    *,
    node: str = "ascending",
    n_samples: int = 320,
    coast_s: float = 240.0,
) -> dict:
    """A climb from the pad into the target plane, for the 3D view: a smooth curve with assumed stage times, not a
    simulation of the rocket. Returns positions (inertial, Earth-fixed, seen from the pad), the angles from the pad,
    the direction of the nose and the marks. After the insertion the path is the Kepler orbit."""
    from .propagate import kepler

    ep0 = Epoch.parse(launch_utc)
    gmst0 = float(ep0.gmst())
    lat = geocentric_latitude(site_lat_deg)
    lat_r = math.radians(lat)
    lon_r = math.radians(site_lon_deg)
    t_meco, t_fair, t_seco = _stage_times(vehicle_name)
    t_total = t_seco + float(coast_s)

    rp = R_EARTH + float(target_hp_km)
    ra = max(rp, R_EARTH + float(target_ha_km))
    a = 0.5 * (rp + ra)
    inc = math.radians(np.clip(target_inc_deg, 0.01, 179.99))
    raan = math.radians(target_raan_deg % 360.0)
    v_inj = math.sqrt(MU_EARTH * (2.0 / rp - 1.0 / a))

    az_info = launch_azimuth(lat, target_inc_deg, v_orb_kms=v_inj, node=node)

    # Launch pad ECI state at liftoff t = 0
    r_pad_ecef, R_ecef_to_enu = _site_ecef(lat_r, lon_r, site_alt_km)
    R_ecef_to_eci0 = _rz(gmst0)
    r_pad_eci0 = R_ecef_to_eci0 @ r_pad_ecef
    u_up0 = r_pad_eci0 / np.linalg.norm(r_pad_eci0)

    # normal of the target plane
    h_hat = np.array([math.sin(raan) * math.sin(inc), -math.cos(raan) * math.sin(inc), math.cos(inc)])
    h_hat /= np.linalg.norm(h_hat)

    # the direction of the pad, projected on the plane, and the direction of flight
    p_proj = u_up0 - float(np.dot(u_up0, h_hat)) * h_hat
    if np.linalg.norm(p_proj) < 1e-6:
        p_proj = np.array([math.cos(raan), math.sin(raan), 0.0])
    e_r0 = p_proj / np.linalg.norm(p_proj)
    e_t0 = np.cross(h_hat, e_r0)
    e_t0 /= np.linalg.norm(e_t0)

    # Downrange central angle swept during powered ascent (~1,800–2,100 km -> ~17–20 deg)
    dtheta_seco = math.radians(17.5 if target_hp_km < 500 else 19.5)
    # state at the insertion: the perigee of the target orbit
    u_r_seco = math.cos(dtheta_seco) * e_r0 + math.sin(dtheta_seco) * e_t0
    u_t_seco = -math.sin(dtheta_seco) * e_r0 + math.cos(dtheta_seco) * e_t0
    r_seco_eci = rp * u_r_seco
    v_seco_eci = v_inj * u_t_seco

    # the climb: a smooth curve that starts with the velocity of the pad, so that the rocket rises vertically
    v_pad_eci0 = np.cross(np.array([0.0, 0.0, OMEGA_EARTH]), r_pad_eci0)
    t_arr = np.linspace(0.0, t_total, int(max(120, n_samples)))
    n_pow = int(np.sum(t_arr <= t_seco))
    t_pow = t_arr[:n_pow]
    tau = t_pow / t_seco  # 0..1

    # Altitude profile: vertical clear -> steep Stage 1 climb -> graceful Stage 2 horizontal insertion
    h_shape = 1.0 - (1.0 - tau) ** 2.6 * (1.0 + 2.6 * tau)
    h_pow = site_alt_km + (target_hp_km - site_alt_km) * np.clip(h_shape, 0.0, 1.0)
    # Initial ECI angular rate along e_t0 inherited from Earth's rotation at the pad!
    omega_t0 = float(np.dot(v_pad_eci0, e_t0)) / max(float(np.linalg.norm(r_pad_eci0)), 1.0)
    th_lin = omega_t0 * t_seco * tau
    th_pow = th_lin + (dtheta_seco - omega_t0 * t_seco) * (tau ** 2.05)

    # Out-of-plane coordinate: starts at pad's out-of-plane offset with pad's out-of-plane
    # Earth-rotation speed (zero initial drift relative to pad!), then smoothly zeroes into plane by SECO
    oop0 = float(np.dot(r_pad_eci0, h_hat))
    voop0 = float(np.dot(v_pad_eci0, h_hat))
    # Cubic Hermite vanishing at tau=1: H00(tau)*oop0 + H10(tau)*(voop0*t_seco)
    h00 = 2 * tau**3 - 3 * tau**2 + 1
    h10 = tau**3 - 2 * tau**2 + tau
    oop_pow = h00 * oop0 + h10 * (voop0 * t_seco)

    # Combine radial, downrange, and out-of-plane components in ECI
    r_mag_pow = R_EARTH + h_pow
    r_pow_eci = (
        (r_mag_pow * np.cos(th_pow))[:, None] * e_r0[None, :]
        + (r_mag_pow * np.sin(th_pow))[:, None] * e_t0[None, :]
        + oop_pow[:, None] * h_hat[None, :]
    )
    r_pow_eci[0] = r_pad_eci0
    r_pow_eci[-1] = r_seco_eci
    # Guarantee EVERY powered point stays strictly above Earth's surface (matching 3D oblate Earth mesh!)
    for k in range(1, n_pow - 1):
        rk = float(np.linalg.norm(r_pow_eci[k]))
        sin_lat = float(np.clip(r_pow_eci[k, 2] / max(rk, 1.0), -1.0, 1.0))
        cos_lat = math.sqrt(max(0.0, 1.0 - sin_lat * sin_lat))
        r_surf_k = R_EARTH / math.sqrt(cos_lat * cos_lat + (sin_lat / (1.0 - 0.0033528)) ** 2)
        r_want = max(r_surf_k + max(float(h_pow[k]), 0.0), rk)
        r_pow_eci[k] *= (r_want / max(rk, 1.0))

    # after the insertion: the Kepler orbit
    t_coast = t_arr[n_pow:] - t_seco
    if len(t_coast) > 0:
        r_cst, v_cst = kepler(r_seco_eci, v_seco_eci, t_coast, MU_EARTH)
        r_eci = np.vstack([r_pow_eci, r_cst])
    else:
        r_eci = r_pow_eci

    # Smooth inertial velocity & acceleration along full ascent + coast
    dt = float(t_arr[1] - t_arr[0])
    v_eci = np.gradient(r_eci, dt, axis=0)
    v_eci[0] = v_pad_eci0 + 0.015 * u_up0
    if len(t_coast) > 0:
        v_eci[n_pow:] = v_cst
        v_eci[n_pow - 1] = v_seco_eci

    v_rel_raw = v_eci - np.cross(np.array([0.0, 0.0, OMEGA_EARTH])[None, :], r_eci)     # only its direction is used, for the nose

    # direction of the nose: vertical on the pad, then turning into the direction of the path
    u_nose_eci = np.zeros_like(r_eci)
    for k, tk in enumerate(t_arr):
        u_rad = r_eci[k] / max(float(np.linalg.norm(r_eci[k])), 1e-6)
        v_dir = v_rel_raw[k] if tk < t_meco else v_eci[k]
        vn = float(np.linalg.norm(v_dir))
        u_vel = v_dir / vn if vn > 1e-6 else u_rad
        if tk < 12.0:
            blend = (tk / 12.0) ** 2 * 0.12
            d = (1.0 - blend) * u_rad + blend * u_vel
        elif tk <= t_seco:
            # Smooth pitchover: blends from near-vertical at T+12s to velocity-aligned by T+65s
            alpha = min(1.0, (tk - 12.0) / 55.0)
            d = (1.0 - (1.0 - alpha) ** 2 * 0.85) * u_vel + ((1.0 - alpha) ** 2 * 0.85) * u_rad
        else:
            d = u_vel
        u_nose_eci[k] = d / max(float(np.linalg.norm(d)), 1e-9)

    # Earth-fixed axes, then east, north, up at the pad: azimuth, elevation and range
    N = len(t_arr)
    r_ecef = np.empty((N, 3), float)
    enu_km = np.empty((N, 3), float)
    az_deg = np.empty(N, float)
    el_deg = np.empty(N, float)
    range_km = np.empty(N, float)
    alt_km = np.linalg.norm(r_eci, axis=1) - R_EARTH
    phases: list[str] = []

    for k, tk in enumerate(t_arr):
        gmst_k = gmst0 + OMEGA_EARTH * tk
        # ECI -> ECEF rotation is R_z(-gmst_k)
        rk_ecef = _rz(-gmst_k) @ r_eci[k]
        r_ecef[k] = rk_ecef
        dr_ecef = rk_ecef - r_pad_ecef
        enu = R_ecef_to_enu @ dr_ecef
        enu_km[k] = enu
        rng = float(np.linalg.norm(enu))
        range_km[k] = rng
        horiz = math.hypot(enu[0], enu[1])
        if rng < 1e-4:
            az_deg[k] = az_info["az_rot_deg"]
            el_deg[k] = 90.0
        else:
            az_deg[k] = math.degrees(math.atan2(enu[0], enu[1])) % 360.0 if horiz > 1e-4 else az_info["az_rot_deg"]
            el_deg[k] = math.degrees(math.atan2(enu[2], horiz))

        phases.append("First stage" if tk < t_meco else "Second stage" if tk <= t_seco else "In orbit")

    # Full 3D target orbital ring in ECI (1 full revolution)
    T_orb = 2.0 * math.pi * math.sqrt(a ** 3 / MU_EARTH)
    ts_orb = np.linspace(0.0, T_orb, 360)
    orb_eci, _ = kepler(r_seco_eci, v_seco_eci, ts_orb, MU_EARTH)

    def _ev(t_mark: float, name: str):
        idx = int(np.argmin(np.abs(t_arr - t_mark)))
        return dict(t_s=float(t_arr[idx]), name=name, alt_km=float(alt_km[idx]), az_deg=float(az_deg[idx]), el_deg=float(el_deg[idx]),
                    range_km=float(range_km[idx]), r_eci_km=r_eci[idx].copy())
    events = [_ev(0.0, "Liftoff"), _ev(t_meco, "First stage ends"), _ev(t_fair, "Fairing"), _ev(t_seco, "Orbit")]

    # the pad turns with the Earth
    pad_eci = np.array([_rz(gmst0 + OMEGA_EARTH * tk) @ r_pad_ecef for tk in t_arr])

    return dict(
        vehicle_name=vehicle_name,
        launch_utc=launch_utc,
        gmst0_rad=gmst0,
        site_lat_deg=site_lat_deg,
        site_lon_deg=site_lon_deg,
        target_hp_km=target_hp_km,
        target_ha_km=target_ha_km,
        target_inc_deg=target_inc_deg,
        target_raan_deg=target_raan_deg,
        node=node,
        az_info=az_info,
        t_s=t_arr,
        t_meco=t_meco,
        t_seco=t_seco,
        r_eci_km=r_eci,
        r_ecef_km=r_ecef,
        pad_eci_km=pad_eci,
        u_nose_eci=u_nose_eci,
        enu_km=enu_km,
        az_deg=az_deg,
        el_deg=el_deg,
        range_km=range_km,
        alt_km=alt_km,
        phases=phases,
        target_orbit_eci_km=orb_eci,
        events=events,
        n_pow=n_pow,
    )
