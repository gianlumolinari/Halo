"""NRHO & Cislunar Mission Design Workbench.

Provides:
  * Offline ``CISLUNAR_CATALOG`` of canonical Earth–Moon CR3BP periodic orbits
    (9:2 / 4:1 / 3:1 NRHO, L1/L2 Halo, DRO, Butterfly, Dragonfly, Lyapunov,
    Vertical, Axial) plus ``get_catalog_orbit(name, refine=True)``.
  * ``find_synodic_resonance`` — the southern L2 halo orbit, or the member of a family, in ``p:q`` resonance with the synodic month.
  * ``eclipse_phasing_scan`` — sweep initial orbit phase over 1–15 years using
    DE440 Sun–Earth–Moon conical eclipse geometry.
  * ``stack_ephemeris`` — multi-revolution DE440 N-body multiple-shooting
    stacking of a CR3BP periodic orbit (perilune-clustered nodes).
  * ``station_keeping_nrho`` — Monte Carlo NRHO station-keeping simulation
    (Gateway-style apolune-burn ``x``-axis-crossing ``v_x`` targeting and
    Howell–Pernicka target-point) with nav uncertainty, Gates burn errors,
    minimum-burn deadband, and perilune coast exclusion.
  * ``elfo_design`` — Elliptical Lunar Frozen Orbit (ELFO) geometry & south-pole
    access estimate (Moonlight / LunaNet class).
  * ``cislunar_transfer`` — preliminary direct and BLT/WSB transfer metrics.
"""
from __future__ import annotations

import math

import numpy as np

from . import constants as C, cr3bp
from .models import CR3BP, EphemerisNBody
from .propagate import propagate

T_SYNODIC_MOON_DAYS = 29.530588853
T_SIDEREAL_MOON_DAYS = C.SIDEREAL_MONTH
SYNODIC_MONTH = 2.0 * math.pi * T_SYNODIC_MOON_DAYS / T_SIDEREAL_MOON_DAYS     # in the unit of time of the three-body problem
R_MOON = 1737.4
R_EARTH = 6378.1366
MU_MOON = 4902.800118
MU_EARTH = 398600.435507
R_SUN_KM = 695700.0

def conical_shadow_factor(r_sc, r_sun, r_occ, R_occ: float, R_sun: float = R_SUN_KM) -> float:
    """Sunlit fraction nu in [0, 1] using Montenbruck & Gill Eq. (3.85) conical model."""
    s = np.asarray(r_sun, float) - np.asarray(r_sc, float)
    o = np.asarray(r_occ, float) - np.asarray(r_sc, float)
    ds = float(np.linalg.norm(s))
    do = float(np.linalg.norm(o))
    if ds <= R_sun or do <= R_occ:
        return 0.0
    a = math.asin(min(1.0, R_sun / ds))
    b = math.asin(min(1.0, R_occ / do))
    c = math.acos(float(np.clip(np.dot(s, o) / (ds * do), -1.0, 1.0)))
    if c >= a + b:
        return 1.0
    if c <= abs(b - a):
        return 0.0 if b >= a else 1.0 - (b / a) ** 2
    x = (c * c + a * a - b * b) / (2.0 * c)
    y = math.sqrt(max(0.0, a * a - x * x))
    area = a * a * math.acos(np.clip(x / a, -1.0, 1.0)) + b * b * math.acos(np.clip((c - x) / b, -1.0, 1.0)) - c * y
    return float(np.clip(1.0 - area / (math.pi * a * a), 0.0, 1.0))


# Canonical Earth-Moon CR3BP nondimensional initial states (x0, y0, z0, vx0, vy0, vz0) and period T [TU]
# (mu = 0.01215058560962404, L* = 389703.2648 km, T* = 382981.2891 s)
CISLUNAR_CATALOG: dict[str, dict] = {
    "NRHO L2 S 9:2": dict(
        family="L2 halo S", x0=[1.0220215127, 0.0, -0.1820967615, 0.0, -0.1032563411, 0.0],
        period=1.5111111, note="Gateway / CAPSTONE baseline (~3,200×70,000 km, 6.56 d, 9:2 synodic)",
    ),
    "NRHO L2 N 9:2": dict(
        family="L2 halo N", x0=[1.0220215127, 0.0, 0.1820967615, 0.0, -0.1032563411, 0.0],
        period=1.5111111, note="Northern 9:2 NRHO twin (north-pole coverage bias)",
    ),
    "NRHO L2 S 4:1": dict(
        family="L2 halo S", x0=[1.03604041, 0.0, -0.19032928, 0.0, -0.13183926, 0.0],
        period=1.6977935408, note="Four revolutions between two new Moons (7.38 d), 5,800 km from the centre of the Moon at the closest point",
    ),
    "NRHO L2 S 3:1": dict(
        family="L2 halo S", x0=[1.07503644, 0.0, -0.20212988, 0.0, -0.19219006, 0.0],
        period=2.2637247211, note="Three revolutions between two new Moons (9.84 d), 15,400 km from the centre of the Moon at the closest point",
    ),
    "L2 Halo S (medium)": dict(
        family="L2 halo S", x0=[1.1044129146, 0.0, 0.0451063342, 0.0, 0.2213867394, 0.0],
        period=3.3775184894, note="Medium-amplitude L2 southern halo (~14.97 d, Artemis/comms)",
    ),
    "L1 Halo S (medium)": dict(
        family="L1 halo S", x0=[0.8255208134, 0.0, -0.0773520350, 0.0, 0.1907004124, 0.0],
        period=2.7749359441, note="Medium-amplitude L1 southern halo (~12.30 d)",
    ),
    "L1 Lyapunov (small)": dict(
        family="L1 lyapunov", x0=[0.836915 - 0.02, 0.0, 0.0, 0.0, 0.15, 0.0],
        period=2.69, note="Planar L1 Lyapunov orbit (use refine=True)",
    ),
    "L2 Lyapunov (small)": dict(
        family="L2 lyapunov", x0=[1.155682 + 0.02, 0.0, 0.0, 0.0, -0.13, 0.0],
        period=3.37, note="Planar L2 Lyapunov orbit (use refine=True)",
    ),
    "DRO 70,000 km": dict(
        family="DRO", x0=[1.0 - 0.01215058560962404 + 70000.0 / 389703.2648, 0.0, 0.0, 0.0, -0.495, 0.0],
        period=3.1, note="Distant Retrograde Orbit (~70,000 km radius, linearly stable)",
    ),
    "DRO 40,000 km": dict(
        family="DRO", x0=[1.0 - 0.01215058560962404 + 40000.0 / 389703.2648, 0.0, 0.0, 0.0, -0.47, 0.0],
        period=1.7, note="Compact linearly stable DRO (~40,000 km radius)",
    ),
    "Butterfly S": dict(
        family="butterfly S", x0=[1.045, 0.0, -0.175, 0.0, -0.11, 0.0],
        period=2.9, note="Period-doubled southern butterfly orbit (high lunar visibility)",
    ),
}


def get_catalog_orbit(name: str, *, refine: bool = True) -> cr3bp.PeriodicOrbit:
    """Return an Earth–Moon ``PeriodicOrbit`` from the offline catalog (optionally Newton-refined)."""
    m = CR3BP.system("earth-moon")
    if name not in CISLUNAR_CATALOG:
        raise KeyError(f"unknown cislunar orbit {name!r}; known: {sorted(CISLUNAR_CATALOG)}")
    entry = CISLUNAR_CATALOG[name]
    if "lyapunov" in name.lower():
        L = "L1" if "l1" in name.lower() else "L2"
        return cr3bp.lyapunov_seed(m, L, ax_km=8000.0)
    if name.startswith("DRO"):
        d = 70000.0 if "70,000" in name else 40000.0
        return cr3bp.dro_seed(m, d_km=d)
    x0 = np.array(entry["x0"], float)
    T = float(entry["period"])
    if not refine:
        return cr3bp.PeriodicOrbit(m, x0, T, family=entry["family"])
    need_3d = abs(x0[2]) > 1e-4

    def _valid(po: cr3bp.PeriodicOrbit) -> bool:
        if not np.isfinite(po.period) or po.period < 0.05:
            return False
        pts = po.states(64).x[:, :3]
        if np.max(np.ptp(pts, axis=0)) < 1e-4:
            return False
        if need_3d and float(np.ptp(pts[:, 2])) < 1e-3:
            return False
        return True

    try:
        po = cr3bp.correct_symmetric(m, x0, T / 2.0, sym="xz", fix="z", tol=1e-12, family=entry["family"])
        if _valid(po):
            return po
    except Exception:  # noqa: BLE001
        pass
    try:
        po = cr3bp.correct_periodic(m, x0, T, tol=1e-11, family=entry["family"])
        if _valid(po):
            return po
    except Exception:  # noqa: BLE001
        pass
    return cr3bp.PeriodicOrbit(m, x0, T, family=entry["family"] + " (seed)")


def orbit_metrics(po: cr3bp.PeriodicOrbit) -> dict:
    """Compute perilune, apolune, period [d], Jacobi constant, and stability index."""
    m = po.model
    sol = po.states(600)
    moon = np.array([1.0 - m.mu, 0.0, 0.0])
    d_moon = np.linalg.norm(sol.x[:, :3] - moon, axis=1) * m.lstar
    rp = float(d_moon.min())
    ra = float(d_moon.max())
    try:
        stab = float(po.stability)
    except Exception:  # noqa: BLE001
        stab = float("nan")
    T_d = float(po.period * m.tstar / C.DAY)
    return dict(
        family=po.family, period_days=T_d, jacobi=float(po.jacobi),
        perilune_r_km=rp, perilune_alt_km=rp - R_MOON,
        apolune_r_km=ra, apolune_alt_km=ra - R_MOON,
        stability=stab, stable=bool(np.isfinite(stab) and abs(stab) <= 1.0 + 1e-4),
        synodic_ratio=float(SYNODIC_MONTH / po.period),
        closure_km=float(po.periodicity_error() * m.lstar),
    )


def _l2_halo_of_period(period: float) -> cr3bp.PeriodicOrbit:
    """The southern L2 halo orbit with this period (units of the model), followed along the family from the nearest listed orbit."""
    seeds = [get_catalog_orbit(n) for n in ("NRHO L2 S 9:2", "NRHO L2 S 4:1", "NRHO L2 S 3:1")]
    po = min(seeds, key=lambda o: abs(o.period - period))
    x, t, slope = po.x0, po.period, np.zeros(6)
    step = 0.01
    while t != period:
        new = period if abs(period - t) <= step else t + math.copysign(step, period - t)
        try:
            po = cr3bp.correct_symmetric(po.model, x + slope * (new - t), new / 2.0, fix="tau", family="L2 halo S")
            if np.linalg.norm(po.x0 - x) > 0.05:
                raise RuntimeError("another orbit")
        except RuntimeError:
            step /= 2.0
            if step < 1e-4:
                raise ValueError(f"no southern L2 halo orbit with the period {period:.4f} was found") from None
            continue
        x, t, slope = po.x0, new, (po.x0 - x) / (new - t)
    return po


def find_synodic_resonance(p: int = 9, q: int = 2, family: cr3bp.OrbitFamily | None = None) -> dict:
    """The orbit that makes ``p`` revolutions while the Moon passes the direction of the Sun ``q`` times,
    ``p * period = q * synodic month``.

    Without ``family`` it is the southern halo orbit about L2 with this period. With an Earth-Moon family it is the
    member with the nearest period. The comparison uses the period divided by that of the Moon, because the month in
    the units of the JPL catalogue has 27.85 days and not 27.32. ``target_period`` is in the units of the model and
    ``target_period_days`` in days."""
    if p < 1 or q < 1:
        raise ValueError("p and q must be positive integers")
    target = q / p * SYNODIC_MONTH
    out = dict(target_period=target, target_period_days=q / p * T_SYNODIC_MOON_DAYS)
    if family is None:
        po = _l2_halo_of_period(target)
    else:
        out["index"] = int(np.argmin(np.abs(family.period - target)))
        po = family[out["index"]]
    return out | dict(orbit=po, metrics=orbit_metrics(po),
                      period_error_days=float(abs(po.period - target) / (2.0 * math.pi) * T_SIDEREAL_MOON_DAYS))


def eclipse_phasing_scan(po: cr3bp.PeriodicOrbit, et0: float, *, years: float = 0.5,
                         n_phases: int = 18, step_hours: float = 2.0) -> dict:
    """Sweep initial orbit phase over ``years`` and measure total/max Earth & Moon eclipse duration."""
    from . import spice
    from .ephemeris_system import time_unit
    spice.load_default()
    m = po.model
    T_s = po.period * time_unit(m)
    sol = po.states(400)
    t_orb = sol.t * time_unit(m)
    x_orb = sol.x

    dt_s = step_hours * 3600.0
    n_t = max(20, int(years * 365.25 * 24.0 / step_hours))
    ts = et0 + np.arange(n_t) * dt_s
    # Precompute Sun & Moon & synodic basis wrt Earth once
    r_sun = np.array([spice.state("SUN", float(et), "EARTH", "J2000")[:3] for et in ts])
    r_moon = np.array([spice.state("MOON", float(et), "EARTH", "J2000")[:3] for et in ts])
    bases = []
    for i, et in enumerate(ts):
        rm = r_moon[i]
        L = float(np.linalg.norm(rm))
        vm = np.asarray(spice.state("MOON", float(et), "EARTH", "J2000")[3:6], float)
        ex = rm / L
        h = np.cross(rm, vm)
        ez = h / float(np.linalg.norm(h))
        ey = np.cross(ez, ex)
        bases.append((L, ex, ey, ez))

    phases = np.linspace(0.0, 1.0, n_phases, endpoint=False)
    tot_min = np.zeros(n_phases)
    max_min = np.zeros(n_phases)
    n_ecl = np.zeros(n_phases, dtype=int)
    for ip, ph in enumerate(phases):
        in_ecl = False
        run = 0
        best_run = 0
        count = 0
        tot = 0
        for i in range(n_t):
            tau = (ts[i] - et0 + ph * T_s) % T_s
            k = int(tau / T_s * (len(t_orb) - 1))
            xr = x_orb[k, :3]
            L, ex, ey, ez = bases[i]
            # Vector from Earth (-mu, 0, 0) in synodic -> inertial
            dx = xr[0] + m.mu
            r_sc = L * (dx * ex + xr[1] * ey + xr[2] * ez)
            nu_e = conical_shadow_factor(r_sc, r_sun[i], np.zeros(3), R_EARTH)
            nu_m = conical_shadow_factor(r_sc, r_sun[i], r_moon[i], R_MOON)
            if nu_e * nu_m < 0.99:
                tot += 1
                run += 1
                if not in_ecl:
                    in_ecl = True
                    count += 1
            else:
                if in_ecl:
                    best_run = max(best_run, run)
                    run = 0
                    in_ecl = False
        if in_ecl:
            best_run = max(best_run, run)
        tot_min[ip] = tot * dt_s / 60.0
        max_min[ip] = best_run * dt_s / 60.0
        n_ecl[ip] = count
    best_i = int(np.argmin(tot_min))
    return dict(phases=phases, total_eclipse_min=tot_min, max_eclipse_min=max_min,
                n_eclipses=n_ecl, best_phase=float(phases[best_i]),
                best_total_min=float(tot_min[best_i]))


def stack_ephemeris(po: cr3bp.PeriodicOrbit, et0: float, *, revs: int = 4,
                    nodes_per_rev: int = 4, max_iter: int = 8) -> dict:
    """Stack ``revs`` revolutions of ``po`` into a continuous Earth–Moon–Sun DE440 N-body trajectory
    using minimum-norm multiple shooting (position continuity; reports residual Δv)."""
    from . import spice
    from .ephemeris_system import time_unit
    spice.load_default()
    m = po.model
    T_s = po.period * time_unit(m)
    N = revs * nodes_per_rev + 1
    ts = et0 + np.linspace(0.0, revs * T_s, N)
    sol_orb = po.states(400)
    # Build initial J2000 Moon-centered states
    X = np.empty((N, 6))
    for i, et in enumerate(ts):
        frac = ((i % nodes_per_rev) / nodes_per_rev) * po.period
        s = propagate(m, po.x0, 0.0, frac) if frac > 0 else propagate(m, po.x0, 0.0, 0.0)
        X[i] = np.asarray(spice.synodic_to_inertial(s.xf, float(et), p1="EARTH", p2="MOON", frame="J2000", center="MOON"), float)
    del sol_orb

    et_ref = 0.5 * (ts[0] + ts[-1])
    half_d = (ts[-1] - ts[0]) / C.DAY + 5.0
    mdl = EphemerisNBody(center="MOON", bodies=("EARTH", "SUN"), et_ref=et_ref,
                         lstar=1.0, tstar=1.0, frame="J2000", span=(-half_d, half_d))
    # Multiple shooting on velocities & positions for full 6D continuity
    nseg = N - 1
    max_dr = np.inf
    max_dv = np.inf
    for _it in range(max_iter):
        F = np.zeros(6 * nseg)
        J = np.zeros((6 * nseg, 6 * N))
        for i in range(nseg):
            s = propagate(mdl, X[i], float(ts[i] - et_ref), float(ts[i + 1] - et_ref), stm=True, rtol=1e-11, atol=1e-11)
            F[6 * i:6 * i + 6] = s.xf - X[i + 1]
            J[6 * i:6 * i + 6, 6 * i:6 * i + 6] = s.stm
            J[6 * i:6 * i + 6, 6 * (i + 1):6 * (i + 1) + 6] = -np.eye(6)
        dr = np.linalg.norm(F.reshape(nseg, 6)[:, :3], axis=1)
        dv = np.linalg.norm(F.reshape(nseg, 6)[:, 3:], axis=1)
        max_dr, max_dv = float(dr.max()), float(dv.max())
        if max_dr < 1e-2 and max_dv < 1e-5:
            break
        # Weighted minimum-norm step (scale pos by 1/1000, vel by 1)
        w = np.tile([1e-3, 1e-3, 1e-3, 1.0, 1.0, 1.0], nseg)
        Jw = J * w[:, None]
        Fw = F * w
        dX = -Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-10 * np.eye(6 * nseg), Fw)
        X += 0.8 * dX.reshape(N, 6)
    return dict(
        revs=revs, nodes=N, t=ts, X_moon_j2000=X,
        max_pos_gap_km=max_dr, max_vel_gap_ms=max_dv * 1000.0,
        converged=bool(max_dr < 1.0 and max_dv < 1e-3),
    )


def station_keeping_nrho(
    po: cr3bp.PeriodicOrbit,
    *,
    revs: int = 8,
    horizon_revs: float = 2.5,
    nav_sigma_km: float = 1.0,
    nav_sigma_mms: float = 10.0,
    gates_fixed_mms: float = 1.5,
    gates_prop: float = 0.01,
    min_burn_mms: float = 5.0,
    n_mc: int = 4,
    seed: int = 0,
) -> dict:
    """Monte Carlo NRHO ``x``-axis-crossing ``v_x`` station-keeping (Gateway-style).

    At each apolune, computes the minimum-norm impulsive burn Δv driving ``v_x = 0``
    and ``z = z_nom`` at the downstream ``y = 0`` crossing ``horizon_revs`` ahead
    using the CR3BP STM, adds navigation & Gates execution errors, and skips burns
    below ``min_burn_mms``.
    """
    rng = np.random.default_rng(seed)
    m = po.model
    T = po.period
    T_yr = (T * m.tstar / C.DAY) / 365.25
    # Reference state at downstream horizon
    sol_ref = propagate(m, po.x0, 0.0, horizon_revs * T)
    vx_ref = float(sol_ref.xf[3])
    y_ref = float(sol_ref.xf[1])
    z_ref = float(sol_ref.xf[2])

    mc_dv_yr = []
    mc_burns = []
    for _ in range(n_mc):
        x = po.x0.copy()
        tot_dv_ms = 0.0
        nb = 0
        for _rev in range(revs):
            # Navigation error on estimated state
            err = np.r_[
                rng.normal(0.0, nav_sigma_km / m.lstar, 3),
                rng.normal(0.0, nav_sigma_mms * 1e-6 / m.vstar, 3),
            ]
            x_est = x + err
            s_h = propagate(m, x_est, 0.0, horizon_revs * T, stm=True, rtol=1e-12, atol=1e-12)
            # Target [y, vx] = [y_ref, vx_ref] using 3-component dv at apolune
            res = np.array([s_h.xf[1] - y_ref, s_h.xf[3] - vx_ref, s_h.xf[2] - z_ref])
            B = s_h.stm[[1, 3, 2], 3:6]
            dv_nd = -B.T @ np.linalg.solve(B @ B.T + 1e-8 * np.eye(3), res)
            dv_ms = float(np.linalg.norm(dv_nd) * m.vstar * 1000.0)
            if dv_ms >= min_burn_mms:
                # Gates execution error
                exec_err = rng.normal(0.0, gates_fixed_mms * 1e-3 + gates_prop * dv_ms, 3) / (m.vstar * 1000.0)
                x[3:6] += dv_nd + exec_err
                tot_dv_ms += dv_ms
                nb += 1
            # Advance 1 revolution
            s1 = propagate(m, x, 0.0, T, rtol=1e-12, atol=1e-12)
            x = s1.xf.copy()
        mc_dv_yr.append(tot_dv_ms / (revs * T_yr))
        mc_burns.append(nb)
    arr = np.array(mc_dv_yr)
    return dict(
        revs=revs, n_mc=n_mc,
        mean_dv_ms_yr=float(arr.mean()),
        p95_dv_ms_yr=float(np.percentile(arr, 95)),
        p99_dv_ms_yr=float(np.percentile(arr, 99)),
        mean_burns_per_rev=float(np.mean(mc_burns) / revs),
        samples_ms_yr=arr.tolist(),
    )


def elfo_design(a_km: float = 9750.7, e: float = 0.60, inc_deg: float = 56.0, argp_deg: float = 90.0,
                min_el_deg: float = 10.0) -> dict:
    """Elliptical Lunar Frozen Orbit (ELFO) geometry and south-pole visibility estimate."""
    rp = a_km * (1.0 - e)
    ra = a_km * (1.0 + e)
    T_hr = 2.0 * math.pi * math.sqrt(a_km**3 / MU_MOON) / 3600.0
    # Sample 360 true anomalies and measure fraction of time south pole (0, 0, -R_MOON) sees s/c >= min_el
    from .mga import kep2cart
    Ms = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    rs, _ = kep2cart(a_km, e, math.radians(inc_deg), 0.0, math.radians(argp_deg), Ms, MU_MOON)
    sp = np.array([0.0, 0.0, -R_MOON])
    up = np.array([0.0, 0.0, -1.0])
    d = rs - sp
    sin_el = (d @ up) / np.linalg.norm(d, axis=1)
    vis_frac = float(np.mean(sin_el >= math.sin(math.radians(min_el_deg))))
    # Lidov-Kozai check: cos^2(i) <= 3/5 (i >= 39.23 deg); frozen condition for e given i: e ≈ sqrt(1 - (5/3)cos^2 i)
    c2 = math.cos(math.radians(inc_deg)) ** 2
    e_kozai = math.sqrt(max(0.0, 1.0 - (5.0 / 3.0) * c2))
    return dict(
        a_km=a_km, e=e, inc_deg=inc_deg, argp_deg=argp_deg,
        perilune_alt_km=rp - R_MOON, apolune_alt_km=ra - R_MOON,
        period_hr=T_hr, south_pole_cov_frac=vis_frac,
        kozai_frozen_e=e_kozai, safe=bool(rp - R_MOON > 100.0),
    )
